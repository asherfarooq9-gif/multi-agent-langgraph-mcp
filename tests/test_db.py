from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agentflow.mcp_server.db import ALLOWED, Database, Filter, QueryRejected


@pytest.fixture
def db(sample_db: Path) -> Database:
    return Database(sample_db, max_rows=10)


def test_list_tables_exposes_only_allowlist(db: Database) -> None:
    tables = db.list_tables()["tables"]
    assert set(tables) == set(ALLOWED)
    assert "api_credentials" not in tables


def test_query_rows_basic_and_row_limit(db: Database) -> None:
    out = db.query_rows("orders", limit=1000)
    assert out["row_count"] == 10  # clamped to max_rows
    assert out["truncated"] is True
    small = db.query_rows("orders", columns=["id", "total"], limit=3, order_by="id")
    assert [r["id"] for r in small["rows"]] == [1, 2, 3]
    assert set(small["rows"][0]) == {"id", "total"}


def test_filters_are_bound_parameters(db: Database) -> None:
    out = db.query_rows("orders", filters=[Filter(column="region", op="eq", value="west")], limit=10)
    assert out["rows"] and all(r["region"] == "west" for r in out["rows"])
    out = db.query_rows("orders", filters=[Filter(column="total", op="gte", value=1000)])
    assert all(r["total"] >= 1000 for r in out["rows"])


@pytest.mark.parametrize(
    "payload", ["' OR '1'='1", "x'; DROP TABLE orders; --", "west' UNION SELECT secret FROM api_credentials --", "%"]
)
def test_sql_injection_in_value_is_inert(db: Database, payload: str) -> None:
    out = db.query_rows("orders", filters=[Filter(column="region", op="eq", value=payload)])
    assert out["rows"] == []
    assert db.aggregate("orders", "count")["rows"][0]["value"] == 80  # table intact


@pytest.mark.parametrize(
    "table", ["orders; DROP TABLE orders", "api_credentials", "sqlite_master", "ORDERS", "orders--", ""]
)
def test_table_injection_and_allowlist_rejected(db: Database, table: str) -> None:
    with pytest.raises(QueryRejected):
        db.query_rows(table)
    with pytest.raises(QueryRejected):
        db.aggregate(table, "count")


@pytest.mark.parametrize("col", ["id; DROP TABLE orders", "secret", "* FROM api_credentials --", "id,total"])
def test_column_injection_rejected_everywhere(db: Database, col: str) -> None:
    with pytest.raises(QueryRejected):
        db.query_rows("orders", columns=[col])
    with pytest.raises(QueryRejected):
        db.query_rows("orders", order_by=col)
    with pytest.raises(QueryRejected):
        db.query_rows("orders", filters=[Filter(column=col, value=1)])
    with pytest.raises(QueryRejected):
        db.aggregate("orders", "sum", column=col)
    with pytest.raises(QueryRejected):
        db.aggregate("orders", "count", group_by=col)


def test_aggregate_group_by_and_metrics(db: Database) -> None:
    grouped = db.aggregate("orders", "sum", column="total", group_by="region")
    assert len(grouped["rows"]) == 4
    values = [r["value"] for r in grouped["rows"]]
    assert values == sorted(values, reverse=True)
    assert db.aggregate("products", "max", column="unit_price")["rows"][0]["value"] == 1200.0


def test_aggregate_validation(db: Database) -> None:
    with pytest.raises(QueryRejected, match="numeric"):
        db.aggregate("customers", "sum", column="name")
    with pytest.raises(QueryRejected, match="requires a column"):
        db.aggregate("orders", "avg")
    with pytest.raises(QueryRejected, match="metric"):
        db.aggregate("orders", "median", column="total")  # type: ignore[arg-type]


def test_limits_and_filter_validation(db: Database) -> None:
    with pytest.raises(QueryRejected, match="limit"):
        db.query_rows("orders", limit=0)
    with pytest.raises(QueryRejected, match="too many"):
        db.query_rows("orders", filters=[Filter(column="id", value=1)] * 6)
    with pytest.raises(QueryRejected, match="too long"):
        db.query_rows("orders", filters=[Filter(column="region", value="x" * 201)])
    with pytest.raises(QueryRejected, match="like"):
        db.query_rows("orders", filters=[Filter(column="total", op="like", value="1%")])


def test_connection_is_read_only(db: Database) -> None:
    conn = db._connect()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM orders")
    conn.close()


def test_schema_drift_and_missing_db(tmp_path: Path, sample_db: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Database(tmp_path / "nope.db")
    conn = sqlite3.connect(sample_db)
    conn.execute("ALTER TABLE orders ADD COLUMN extra TEXT")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="out of sync"):
        Database(sample_db)


def test_db_path_with_uri_special_characters(tmp_path: Path) -> None:
    from agentflow.mcp_server.seed import create_sample_db

    odd = tmp_path / "we ird#dir?x" / "s.db"
    create_sample_db(odd)
    assert Database(odd).aggregate("orders", "count")["rows"][0]["value"] == 80


@pytest.mark.parametrize("n", [33, 2001, 5000])
def test_oversized_columns_list_is_rejected_cleanly(db: Database, n: int) -> None:
    with pytest.raises(QueryRejected, match="too many columns"):
        db.query_rows("orders", columns=["id"] * n)


def test_columns_at_the_cap_still_work(db: Database) -> None:
    assert db.query_rows("orders", columns=["id"] * 32, limit=1)["row_count"] == 1


def test_integer_filter_value_outside_int64_is_rejected_cleanly(db: Database) -> None:
    with pytest.raises(QueryRejected, match="out of range"):
        db.query_rows("orders", filters=[Filter(column="id", op="eq", value=10**30)])
