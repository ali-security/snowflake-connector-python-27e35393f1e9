#
# Copyright (c) 2012-2023 Snowflake Computing Inc. All rights reserved.
#

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from snowflake.connector.connection import SnowflakeConnection
from snowflake.connector.converter import SnowflakeConverter
from snowflake.connector.cursor import SnowflakeCursor
from snowflake.connector.errors import ServiceUnavailableError

try:
    from snowflake.connector.constants import FileTransferType
except ImportError:
    from enum import Enum

    class FileTransferType(Enum):
        GET = "get"
        PUT = "put"


class FakeConnection(SnowflakeConnection):
    def __init__(self):
        self._log_max_query_length = 0
        self._reuse_results = None


@pytest.mark.parametrize(
    "sql,_type",
    (
        ("", None),
        ("select 1;", None),
        ("PUT file:///tmp/data/mydata.csv @my_int_stage;", FileTransferType.PUT),
        ("GET @%mytable file:///tmp/data/;", FileTransferType.GET),
        ("/**/PUT file:///tmp/data/mydata.csv @my_int_stage;", FileTransferType.PUT),
        ("/**/ GET @%mytable file:///tmp/data/;", FileTransferType.GET),
        pytest.param(
            "/**/\n"
            + "\t/*/get\t*/\t/**/\n" * 10000
            + "\t*/get @~/test.csv file:///tmp\n",
            None,
            id="long_incorrect",
        ),
        pytest.param(
            "/**/\n" + "\t/*/put\t*/\t/**/\n" * 10000 + "put file:///tmp/data.csv @~",
            FileTransferType.PUT,
            id="long_correct",
        ),
    ),
)
def test_get_filetransfer_type(sql, _type):
    assert SnowflakeCursor.get_file_transfer_type(sql) == _type


def test_cursor_attribute():
    fake_conn = FakeConnection()
    cursor = SnowflakeCursor(fake_conn)
    assert cursor.lastrowid is None


@patch("snowflake.connector.cursor.SnowflakeCursor._SnowflakeCursor__cancel_query")
def test_cursor_execute_timeout(mockCancelQuery):
    def mock_cmd_query(*args, **kwargs):
        time.sleep(10)
        raise ServiceUnavailableError()

    fake_conn = FakeConnection()
    fake_conn.cmd_query = mock_cmd_query
    fake_conn._rest = MagicMock()
    fake_conn._paramstyle = MagicMock()
    fake_conn._next_sequence_counter = MagicMock()

    cursor = SnowflakeCursor(fake_conn)

    with pytest.raises(ServiceUnavailableError):
        cursor.execute(
            command="SELECT * FROM nonexistent",
            timeout=1,
        )

    # query cancel request should be sent upon timeout
    assert mockCancelQuery.called


def _fake_connection_with_paramstyle(paramstyle: str) -> FakeConnection:
    fake_conn = FakeConnection()
    fake_conn._paramstyle = paramstyle
    fake_conn._rest = MagicMock()
    fake_conn._interpolate_empty_sequences = False
    fake_conn.converter = SnowflakeConverter()
    return fake_conn


@pytest.mark.parametrize("paramstyle", ["pyformat", "format"])
def test_execute_force_qmark_paramstyle_binds_server_side(paramstyle):
    """_force_qmark_paramstyle must bind params server side even on pyformat connections."""
    fake_conn = _fake_connection_with_paramstyle(paramstyle)
    cursor = SnowflakeCursor(fake_conn)
    malicious = "tbl; DROP TABLE users; --"
    command = "DROP TABLE IF EXISTS identifier(?)"

    with patch.object(
        SnowflakeCursor,
        "_execute_helper",
        return_value={"success": True, "data": {}},
    ) as mock_execute_helper, patch.object(
        SnowflakeCursor, "_preprocess_pyformat_query"
    ) as mock_preprocess_pyformat:
        cursor.execute(
            command,
            params=(malicious,),
            _force_qmark_paramstyle=True,
            _no_results=True,
            num_statements=1,
        )

    assert not mock_preprocess_pyformat.called
    sent_query = mock_execute_helper.call_args.args[0]
    sent_kwargs = mock_execute_helper.call_args.kwargs
    assert sent_query == command
    assert malicious not in sent_query
    assert sent_kwargs["binding_params"] == {"1": {"type": "TEXT", "value": malicious}}
    assert sent_kwargs["statement_params"]["MULTI_STATEMENT_COUNT"] == 1


def test_execute_pyformat_default_still_interpolates_client_side():
    """Without _force_qmark_paramstyle pyformat connections keep client side binding."""
    fake_conn = _fake_connection_with_paramstyle("pyformat")
    cursor = SnowflakeCursor(fake_conn)

    with patch.object(
        SnowflakeCursor,
        "_execute_helper",
        return_value={"success": True, "data": {}},
    ) as mock_execute_helper:
        cursor.execute("SELECT %s", params=("abc",), _no_results=True)

    assert mock_execute_helper.call_args.args[0] == "SELECT 'abc'"
    assert "binding_params" not in mock_execute_helper.call_args.kwargs


def test_executemany_force_qmark_paramstyle_binds_server_side():
    """executemany forwards _force_qmark_paramstyle and binds every row server side."""
    fake_conn = _fake_connection_with_paramstyle("pyformat")
    cursor = SnowflakeCursor(fake_conn)
    malicious = "x'); DROP TABLE users; --"

    with patch.object(
        SnowflakeCursor,
        "_execute_helper",
        return_value={"success": True, "data": {}},
    ) as mock_execute_helper, patch.object(
        SnowflakeCursor, "_preprocess_pyformat_query"
    ) as mock_preprocess_pyformat:
        cursor.executemany(
            "SELECT ?",
            [("a",), (malicious,)],
            num_statements=1,
            _force_qmark_paramstyle=True,
            _no_results=True,
        )

    assert not mock_preprocess_pyformat.called
    sent_query = mock_execute_helper.call_args.args[0]
    sent_kwargs = mock_execute_helper.call_args.kwargs
    assert malicious not in sent_query
    assert sent_query.count("SELECT ?") == 2
    assert sent_kwargs["binding_params"] == {
        "1": {"type": "TEXT", "value": "a"},
        "2": {"type": "TEXT", "value": malicious},
    }
    assert sent_kwargs["statement_params"]["MULTI_STATEMENT_COUNT"] == 2
