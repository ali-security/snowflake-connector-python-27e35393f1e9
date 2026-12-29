#!/usr/bin/env python
#
# Copyright (c) 2012-2023 Snowflake Computing Inc. All rights reserved.
#

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from snowflake.connector import pandas_tools
from snowflake.connector.errors import ProgrammingError
from snowflake.connector.pandas_tools import write_pandas

# Marker carried by every injection payload below; it must never reach the SQL text.
INJECTED_SQL = "DROP TABLE users"

_IDENTIFIER_PART = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:[^"]|"")+")'
_IDENTIFIER_RE = re.compile(rf"^{_IDENTIFIER_PART}(?:\.{_IDENTIFIER_PART}){{0,2}}$")
_BIND_RE = re.compile(r"identifier\(\?\)|\?")


class _FakeRangeIndex:
    def __init__(self) -> None:
        self.start = 0
        self.step = 1


class _FakeILoc:
    def __init__(self, df: _FakeDataFrame) -> None:
        self._df = df

    def __getitem__(self, item: slice) -> _FakeDataFrame:
        return _FakeDataFrame(self._df.columns, self._df.rows[item])


class _FakeDataFrame:
    """Stand-in for the part of pandas.DataFrame that write_pandas touches."""

    def __init__(self, columns: list[str], rows: list[tuple[Any, ...]]) -> None:
        self.columns = list(columns)
        self.rows = list(rows)
        self.index = _FakeRangeIndex()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, column: str) -> list[Any]:
        idx = self.columns.index(column)
        return [row[idx] for row in self.rows]

    @property
    def iloc(self) -> _FakeILoc:
        return _FakeILoc(self)

    def to_parquet(self, path: str, **kwargs: Any) -> None:
        with open(path, "wb") as f:
            f.write(b"PAR1")


_FAKE_PANDAS = SimpleNamespace(
    RangeIndex=_FakeRangeIndex,
    api=SimpleNamespace(types=SimpleNamespace(is_datetime64tz_dtype=lambda _: False)),
)


class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeServerCursor:
    """Records executed statements and emulates Snowflake's server side binding.

    A value bound to identifier(?) is resolved as an object name by the server, so
    anything that is not a valid (qualified) identifier is rejected, unless
    validate_identifiers is False, in which case every statement succeeds.
    """

    def __init__(self, df: _FakeDataFrame, validate_identifiers: bool = True) -> None:
        self.df = df
        self.validate_identifiers = validate_identifiers
        self.executed: list[tuple[str, dict[str, Any]]] = []

    def execute(self, command: str, *args: Any, **kwargs: Any) -> _FakeResult:
        self.executed.append((command, kwargs))
        params = kwargs.get("params") or ()
        for idx, bind in enumerate(_BIND_RE.findall(command)):
            if (
                self.validate_identifiers
                and bind.startswith("identifier")
                and not _IDENTIFIER_RE.match(params[idx])
            ):
                raise ProgrammingError(f"invalid identifier '{params[idx]}'")
        if command.startswith("SELECT COLUMN_NAME, TYPE FROM table(infer_schema"):
            return _FakeResult([(c, "NUMBER(38,0)") for c in self.df.columns])
        if command.startswith("COPY INTO"):
            return _FakeResult(
                [("file0.txt", "LOADED", len(self.df), len(self.df))]
            )
        return _FakeResult([])

    def _log_telemetry_job_data(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeConnection:
    def __init__(self, cursor: _FakeServerCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _FakeServerCursor:
        return self._cursor


@pytest.fixture
def fake_df(monkeypatch) -> _FakeDataFrame:
    monkeypatch.setattr(pandas_tools, "pandas", _FAKE_PANDAS)
    return _FakeDataFrame(["name", "points"], [("Dash", 50), ("Luke", 20)])


def _assert_no_injection(cursor: _FakeServerCursor) -> None:
    assert cursor.executed
    for sql, kwargs in cursor.executed:
        assert INJECTED_SQL not in sql, sql
        assert kwargs.get("_force_qmark_paramstyle") is True, sql
        assert kwargs.get("num_statements") == 1, sql


def _statements(cursor: _FakeServerCursor, prefix: str) -> list[dict[str, Any]]:
    return [kwargs for sql, kwargs in cursor.executed if sql.startswith(prefix)]


@pytest.mark.parametrize("quote_identifiers", [True, False])
def test_write_pandas_table_name_is_not_injected(fake_df, quote_identifiers):
    cursor = _FakeServerCursor(fake_df)
    table_name = f'x"; {INJECTED_SQL}; --'

    with pytest.raises(ProgrammingError):
        write_pandas(
            _FakeConnection(cursor),
            fake_df,
            table_name,
            quote_identifiers=quote_identifiers,
        )

    _assert_no_injection(cursor)
    (copy_into,) = _statements(cursor, "COPY INTO identifier(?)")
    assert copy_into["params"][0] == pandas_tools.build_location_helper(
        None, None, table_name, quote_identifiers
    )


@pytest.mark.parametrize("quote_identifiers", [True, False])
@pytest.mark.parametrize("overwrite", [True, False])
def test_write_pandas_database_and_schema_are_not_injected(
    fake_df, quote_identifiers, overwrite
):
    cursor = _FakeServerCursor(fake_df)
    schema = f'sch"; {INJECTED_SQL}; --'

    with pytest.raises(ProgrammingError):
        write_pandas(
            _FakeConnection(cursor),
            fake_df,
            "tbl",
            database="db",
            schema=schema,
            quote_identifiers=quote_identifiers,
            overwrite=overwrite,
        )

    _assert_no_injection(cursor)
    # the target-schema stage is rejected, so the stage falls back to a bare random name
    stages = _statements(cursor, "CREATE TEMP STAGE")
    assert len(stages) == 2
    assert INJECTED_SQL in stages[0]["params"][0]
    assert INJECTED_SQL not in stages[1]["params"][0]


def test_write_pandas_on_error_is_not_injected(fake_df):
    cursor = _FakeServerCursor(fake_df)
    on_error = f"continue; {INJECTED_SQL}; --"

    success, nchunks, nrows, _ = write_pandas(
        _FakeConnection(cursor), fake_df, "tbl", on_error=on_error
    )

    assert success and nchunks == 1 and nrows == 2
    _assert_no_injection(cursor)
    (copy_into,) = _statements(cursor, "COPY INTO identifier(?)")
    assert copy_into["params"] == ('"tbl"', on_error)
    copy_into_sql = [sql for sql, _ in cursor.executed if sql.startswith("COPY")][0]
    assert copy_into_sql.endswith("PURGE=TRUE ON_ERROR=?")


def test_write_pandas_overwrite_auto_create_binds_every_object_name(fake_df):
    cursor = _FakeServerCursor(fake_df)

    success, nchunks, nrows, _ = write_pandas(
        _FakeConnection(cursor),
        fake_df,
        "tbl",
        database="db",
        schema="sch",
        auto_create_table=True,
        overwrite=True,
    )

    assert success and nchunks == 1 and nrows == 2
    _assert_no_injection(cursor)
    sqls = [sql for sql, _ in cursor.executed]
    assert [sql.split(" ")[0] for sql in sqls] == [
        "CREATE",
        "PUT",
        "CREATE",
        "SELECT",
        "CREATE",
        "COPY",
        "DROP",
        "ALTER",
    ]
    (stage,) = _statements(cursor, "CREATE TEMP STAGE")
    stage_location = stage["params"][0]
    assert stage_location.startswith('"db"."sch".')
    (put,) = _statements(cursor, "PUT")
    assert put["params"] == ("@" + stage_location,)
    assert stage_location not in sqls[1]
    (file_format,) = _statements(cursor, "CREATE TEMP FILE FORMAT identifier(?)")
    (infer_schema,) = _statements(cursor, "SELECT COLUMN_NAME, TYPE FROM table")
    assert infer_schema["params"] == (
        f"@{stage_location}",
        file_format["params"][0],
    )
    assert (
        sqls[3]
        == "SELECT COLUMN_NAME, TYPE FROM table(infer_schema(location=>?, file_format=>?))"
    )
    (create_table,) = _statements(cursor, "CREATE  TABLE IF NOT EXISTS identifier(?)")
    tmp_table_location = create_table["params"][0]
    (copy_into,) = _statements(cursor, "COPY INTO identifier(?)")
    assert copy_into["params"] == (tmp_table_location, "abort_statement")
    (drop,) = _statements(cursor, "DROP TABLE IF EXISTS identifier(?)")
    assert drop["params"] == ('"db"."sch"."tbl"',)
    (rename,) = _statements(
        cursor, "ALTER TABLE identifier(?) RENAME TO identifier(?)"
    )
    assert rename["params"] == (tmp_table_location, '"db"."sch"."tbl"')


def test_write_pandas_overwrite_truncate_binds_table_name(fake_df):
    cursor = _FakeServerCursor(fake_df, validate_identifiers=False)
    table_name = f'x"; {INJECTED_SQL}; --'

    success, nchunks, nrows, _ = write_pandas(
        _FakeConnection(cursor), fake_df, table_name, overwrite=True
    )

    assert success and nchunks == 1 and nrows == 2
    _assert_no_injection(cursor)
    (create_table,) = _statements(cursor, "CREATE  TABLE IF NOT EXISTS identifier(?)")
    assert create_table["params"] == (f'"{table_name}"',)
    (truncate,) = _statements(cursor, "TRUNCATE TABLE identifier(?)")
    assert truncate["params"] == (f'"{table_name}"',)
    (copy_into,) = _statements(cursor, "COPY INTO identifier(?)")
    assert copy_into["params"] == (f'"{table_name}"', "abort_statement")


@pytest.mark.parametrize("quote_identifiers", [True, False])
def test_write_pandas_overwrite_auto_create_rename_binds_table_name(
    fake_df, quote_identifiers
):
    cursor = _FakeServerCursor(fake_df, validate_identifiers=False)
    table_name = f'x"; {INJECTED_SQL}; --'
    on_error = f"continue; {INJECTED_SQL}; --"

    success, nchunks, nrows, _ = write_pandas(
        _FakeConnection(cursor),
        fake_df,
        table_name,
        quote_identifiers=quote_identifiers,
        auto_create_table=True,
        overwrite=True,
        on_error=on_error,
    )

    assert success and nchunks == 1 and nrows == 2
    _assert_no_injection(cursor)
    table_location = pandas_tools.build_location_helper(
        None, None, table_name, quote_identifiers
    )
    (create_table,) = _statements(cursor, "CREATE  TABLE IF NOT EXISTS identifier(?)")
    tmp_table_location = create_table["params"][0]
    (copy_into,) = _statements(cursor, "COPY INTO identifier(?)")
    assert copy_into["params"] == (tmp_table_location, on_error)
    (drop,) = _statements(cursor, "DROP TABLE IF EXISTS identifier(?)")
    assert drop["params"] == (table_location,)
    (rename,) = _statements(
        cursor, "ALTER TABLE identifier(?) RENAME TO identifier(?)"
    )
    assert rename["params"] == (tmp_table_location, table_location)


def test_write_pandas_auto_create_drops_bound_table_name(fake_df):
    cursor = _FakeServerCursor(fake_df)
    table_name = f'x"; {INJECTED_SQL}; --'

    with pytest.raises(ProgrammingError):
        write_pandas(
            _FakeConnection(cursor),
            fake_df,
            table_name,
            auto_create_table=True,
            overwrite=True,
        )

    _assert_no_injection(cursor)
    drops = _statements(cursor, "DROP TABLE IF EXISTS identifier(?)")
    # the original table is dropped by bound name, then the temporary table is cleaned up
    assert drops[0]["params"] == (f'"{table_name}"',)
    assert len(drops) == 2
    assert not _statements(cursor, "ALTER TABLE")


@pytest.fixture
def mock_cursor(monkeypatch) -> _FakeServerCursor:
    monkeypatch.setattr(pandas_tools, "pandas", _FAKE_PANDAS)
    return _FakeServerCursor(_FakeDataFrame([], []), validate_identifiers=False)


@pytest.fixture
def mock_connection(mock_cursor) -> _FakeConnection:
    return _FakeConnection(mock_cursor)


def _get_executed_sqls(cursor: _FakeServerCursor) -> list[str]:
    return [sql for sql, _ in cursor.executed]


def _fake_df(cursor: _FakeServerCursor, columns: list[str]) -> _FakeDataFrame:
    df = _FakeDataFrame(columns, [(1,) * len(columns)])
    # let the fake server infer the schema of this DataFrame
    cursor.df = df
    return df


@pytest.mark.unit
class TestWritePandasSqlQuoting:
    """SNOW-3833768: column names must not be interpolated as raw SQL."""

    def test_unquoted_identifier_rejects_sql_metacharacters(self):
        from snowflake.connector import ProgrammingError
        from snowflake.connector.pandas_tools import _sql_column_identifier

        with pytest.raises(ProgrammingError, match="Invalid unquoted identifier"):
            _sql_column_identifier("x INT) AS SELECT 1 --", quote_identifiers=False)
        with pytest.raises(ProgrammingError, match="Invalid unquoted identifier"):
            _sql_column_identifier('a"b', quote_identifiers=False)
        assert _sql_column_identifier("ok_col$1", quote_identifiers=False) == "ok_col$1"

    def test_quoted_identifier_escapes_internal_quotes(self):
        from snowflake.connector.pandas_tools import _sql_column_identifier

        assert _sql_column_identifier('a"b', quote_identifiers=True) == '"a""b"'
        assert (
            _sql_column_identifier("x INT) AS SELECT 1 --", quote_identifiers=True)
            == '"x INT) AS SELECT 1 --"'
        )

    @patch(
        "snowflake.connector.pandas_tools._create_temp_stage", return_value="tmp_stage"
    )
    def test_copy_sql_quotes_parquet_path_with_internal_quotes(
        self, mock_stage, mock_connection, mock_cursor
    ):
        df = _fake_df(mock_cursor, ['a"b'])
        write_pandas(mock_connection, df, "test_table", quote_identifiers=True)

        copy_sql = next(s for s in _get_executed_sqls(mock_cursor) if "COPY INTO" in s)
        assert '$1:"a""b"' in copy_sql
        assert '$1:"a"b"' not in copy_sql
        assert '("a""b")' in copy_sql

    @patch(
        "snowflake.connector.pandas_tools._create_temp_stage", return_value="tmp_stage"
    )
    def test_copy_sql_always_quotes_parquet_path_when_unquoted_aliases(
        self, mock_stage, mock_connection, mock_cursor
    ):
        df = _fake_df(mock_cursor, ["ab"])
        write_pandas(mock_connection, df, "test_table", quote_identifiers=False)

        copy_sql = next(s for s in _get_executed_sqls(mock_cursor) if "COPY INTO" in s)
        assert '$1:"ab"' in copy_sql
        assert "(ab)" in copy_sql
        assert '("ab")' not in copy_sql

    @patch(
        "snowflake.connector.pandas_tools._create_temp_stage", return_value="tmp_stage"
    )
    def test_quote_identifiers_false_rejects_injection_column_before_execute(
        self, mock_stage, mock_connection, mock_cursor
    ):
        df = _fake_df(mock_cursor, ["x INT) AS SELECT * FROM secrets --"])
        with pytest.raises(ProgrammingError, match="Invalid unquoted identifier"):
            write_pandas(
                mock_connection,
                df,
                "test_table",
                quote_identifiers=False,
                auto_create_table=True,
            )
        assert _get_executed_sqls(mock_cursor) == []

    @pytest.mark.parametrize("auto_create_table", [True, False])
    @pytest.mark.parametrize("overwrite", [True, False])
    def test_quote_identifiers_false_injection_column_never_reaches_sql(
        self, mock_connection, mock_cursor, auto_create_table, overwrite
    ):
        # every statement that interpolates the column list (CREATE TABLE, COPY INTO
        # column list and the $1: parquet path) is reachable with these flags
        df = _fake_df(mock_cursor, ["name", f"x INT); {INJECTED_SQL}; --"])
        with pytest.raises(
            ProgrammingError,
            match=re.escape(f"Invalid unquoted identifier 'x INT); {INJECTED_SQL}; --'"),
        ):
            write_pandas(
                mock_connection,
                df,
                "test_table",
                quote_identifiers=False,
                auto_create_table=auto_create_table,
                overwrite=overwrite,
            )
        # rejected before the temp stage is created or any data is uploaded
        assert _get_executed_sqls(mock_cursor) == []

    def test_quote_identifiers_true_injection_column_stays_one_identifier(
        self, mock_connection, mock_cursor
    ):
        column = f'x" NUMBER); {INJECTED_SQL}; --'
        quoted = '"' + column.replace('"', '""') + '"'
        df = _fake_df(mock_cursor, ["name", column])

        success, nchunks, nrows, _ = write_pandas(
            mock_connection,
            df,
            "test_table",
            quote_identifiers=True,
            auto_create_table=True,
        )

        assert success and nchunks == 1 and nrows == 1
        sqls = _get_executed_sqls(mock_cursor)
        create_sql = next(s for s in sqls if s.startswith("CREATE  TABLE"))
        assert f'("name" NUMBER(38,0), {quoted} NUMBER(38,0))' in create_sql
        copy_sql = next(s for s in sqls if s.startswith("COPY INTO"))
        assert f'("name",{quoted})' in copy_sql
        assert f'$1:"name"::NUMBER(38,0),$1:{quoted}::NUMBER(38,0)' in copy_sql
        for sql in sqls:
            assert INJECTED_SQL not in sql.replace(quoted, ""), sql
