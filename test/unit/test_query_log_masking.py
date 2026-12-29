#!/usr/bin/env python
#
# Copyright (c) 2012-2023 Snowflake Computing Inc. All rights reserved.
#

from __future__ import annotations

import logging
import uuid
from threading import Lock
from unittest import mock

from snowflake.connector.connection import SnowflakeConnection
from snowflake.connector.cursor import SnowflakeCursor
from snowflake.connector.externals_utils.externals_setup import (
    DISABLE_LOG_SECRET_MASKING_ENV,
)

_AWS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
_AWS_SECRET_KEY = "wJalrXUtnFEMIabcdefghij1234567890ABCDEFGH"
_CREDENTIALS_SQL = (
    "COPY INTO t FROM 's3://b/p' CREDENTIALS=("
    f"AWS_KEY_ID='{_AWS_KEY_ID}' "
    f"AWS_SECRET_KEY='{_AWS_SECRET_KEY}')"
)


def _format(query: str, max_len: int = 10240) -> str:
    """Call _format_query_for_log on a bare connection shell (no network).

    _format_query_for_log only depends on log_max_query_length.
    """
    conn = SnowflakeConnection.__new__(SnowflakeConnection)
    conn._log_max_query_length = max_len
    return conn._format_query_for_log(query)


def test_format_query_for_log_masks_password():
    # SNOW-3675590: SQL text reaching the logs must be masked at the source.
    out = _format("SELECT 'password=SuperSecret123' AS demo")
    assert "SuperSecret123" not in out
    assert "password=****" in out


def test_format_query_for_log_masks_aws_credentials():
    sql = (
        "COPY INTO t FROM 's3://b/p' CREDENTIALS=("
        "AWS_KEY_ID='AKIAIOSFODNN7EXAMPLE' "
        "AWS_SECRET_KEY='wJalrXUtnFEMIabcdefghij1234567890ABCDEFGH')"
    )
    out = _format(sql)
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "wJalrXUtnFEMIabcdefghij1234567890ABCDEFGH" not in out
    assert "AWS_KEY_ID='****'" in out
    assert "AWS_SECRET_KEY='****'" in out


def test_format_query_for_log_masks_sas_signature():
    out = _format("CREATE STAGE s URL='azure://x?sv=2021&sig=abcdef0123456789abcdef'")
    assert "abcdef0123456789abcdef" not in out
    assert "sig=****" in out


def test_format_query_for_log_leaves_innocuous_sql_untouched():
    out = _format("SELECT 1")
    assert out == "SELECT 1"


def test_format_query_for_log_still_truncates():
    out = _format("SELECT " + "a" * 50, max_len=20)
    assert out.endswith("...")
    assert len(out) == 23  # 20 chars + "..."


def test_cancel_query_logs_masked_sql(caplog, monkeypatch):
    # SNOW-3675590: _cancel_query used to log the raw SQL text. Opt out of the
    # logger-level masking filter so only the call-site masking is exercised.
    monkeypatch.setenv(DISABLE_LOG_SECRET_MASKING_ENV, "true")
    conn = SnowflakeConnection.__new__(SnowflakeConnection)
    conn._log_max_query_length = 10240
    conn._rest = mock.MagicMock()

    with caplog.at_level(logging.DEBUG, logger="snowflake.connector.connection"):
        conn._cancel_query(_CREDENTIALS_SQL, uuid.uuid4())

    assert "_cancel_query sql=" in caplog.text
    assert _AWS_KEY_ID not in caplog.text
    assert _AWS_SECRET_KEY not in caplog.text
    # the abort request itself still carries the original SQL text
    assert conn._rest.request.call_args[0][1]["sqlText"] == _CREDENTIALS_SQL


def test_cursor_cancel_query_logs_masked_sql(caplog, monkeypatch):
    # SNOW-3675590: the cursor's timeout cancel path used to log the raw query.
    monkeypatch.setenv(DISABLE_LOG_SECRET_MASKING_ENV, "true")
    conn = SnowflakeConnection.__new__(SnowflakeConnection)
    conn._log_max_query_length = 10240

    cursor = SnowflakeCursor.__new__(SnowflakeCursor)
    cursor._sequence_counter = 1
    cursor._request_id = uuid.uuid4()
    cursor._lock_canceling = Lock()
    cursor._connection = mock.MagicMock()
    cursor._connection.is_closed.return_value = False
    cursor._connection._format_query_for_log = conn._format_query_for_log

    with caplog.at_level(logging.DEBUG, logger="snowflake.connector.cursor"):
        cursor._SnowflakeCursor__cancel_query(_CREDENTIALS_SQL)

    assert "canceled." in caplog.text
    assert _AWS_KEY_ID not in caplog.text
    assert _AWS_SECRET_KEY not in caplog.text
    cursor._connection._cancel_query.assert_called_once_with(
        _CREDENTIALS_SQL, cursor._request_id
    )
