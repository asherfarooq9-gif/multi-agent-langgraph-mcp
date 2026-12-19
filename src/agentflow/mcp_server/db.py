"""Safe, read-only query layer behind the MCP tools.

Threat model: the *caller is an LLM* that may have been manipulated by injected text, so every
argument is hostile. Defences, in order:
1. The connection is opened read-only (`mode=ro` + `PRAGMA query_only`), so even a bug here
   cannot write.
2. Tables and columns come from a closed allow-list; user input only *selects* a member of it,
   it is never echoed into SQL.
3. Values are always bound parameters. There is no tool that accepts raw SQL.
4. Operators/metrics are enums, row counts are capped, and a progress handler aborts slow queries.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel

MAX_FILTERS = 5
MAX_COLUMNS = 32  # SQLite itself fails (OperationalError) far above this; reject cleanly instead
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1
MAX_VALUE_LEN = 200
QUERY_DEADLINE_S = 2.0

Kind = Literal["int", "real", "text"]

# Closed allow-list: table -> {column: kind}. `api_credentials` is intentionally absent.
ALLOWED: dict[str, dict[str, Kind]] = {
    "customers": {"id": "int", "name": "text", "region": "text", "segment": "text", "created_at": "text"},
    "products": {"id": "int", "name": "text", "category": "text", "unit_price": "real"},
    "orders": {
        "id": "int",
        "customer_id": "int",
        "product_id": "int",
        "region": "text",
        "quantity": "int",
        "total": "real",
        "status": "text",
        "ordered_at": "text",
    },
    "support_notes": {"id": "int", "customer_id": "int", "note": "text"},
}

_OPS = {"eq": "=", "ne": "!=", "lt": "<", "lte": "<=", "gt": ">", "gte": ">=", "like": "LIKE"}
_METRICS = {"count": "COUNT", "sum": "SUM", "avg": "AVG", "min": "MIN", "max": "MAX"}


class QueryRejected(ValueError):
    """Raised for any request that violates the allow-list or limits (client error, not a bug)."""


class Filter(BaseModel):
    """One `column <op> value` condition; conditions are ANDed."""

    column: str
    op: Literal["eq", "ne", "lt", "lte", "gt", "gte", "like"] = "eq"
    value: str | int | float


class Database:
    """Read-only handle on the sample DB with allow-listed, parameterised queries."""

    def __init__(self, path: Path, max_rows: int = 50) -> None:
        if not path.exists():
            raise FileNotFoundError(f"database not found: {path}")
        self._uri = (
            f"file:{quote(path.resolve().as_posix())}?mode=ro"  # quote: a path containing ? or # must not alter the URI
        )
        self.max_rows = max_rows
        self._verify_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + QUERY_DEADLINE_S
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        return conn

    def _verify_schema(self) -> None:
        """Fail fast if the allow-list drifted from the real schema."""
        with closing(self._connect()) as conn:
            for table, cols in ALLOWED.items():
                actual = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}  # nosec B608 - table from constant
                if actual != set(cols):
                    raise RuntimeError(f"allow-list out of sync with schema for {table}")

    # -- allow-list lookups: return the *constant's* spelling, never the caller's string --
    @staticmethod
    def _table(name: str) -> str:
        for known in ALLOWED:
            if name == known:
                return known
        raise QueryRejected(f"table not allowed: {name!r}; allowed: {sorted(ALLOWED)}")

    @staticmethod
    def _column(table: str, name: str) -> str:
        for known in ALLOWED[table]:
            if name == known:
                return known
        raise QueryRejected(f"column not allowed for {table}: {name!r}; allowed: {sorted(ALLOWED[table])}")

    def _where(self, table: str, filters: list[Filter]) -> tuple[str, list[Any]]:
        if len(filters) > MAX_FILTERS:
            raise QueryRejected(f"too many filters (max {MAX_FILTERS})")
        clauses: list[str] = []
        params: list[Any] = []
        for f in filters:
            col = self._column(table, f.column)
            if isinstance(f.value, str) and len(f.value) > MAX_VALUE_LEN:
                raise QueryRejected(f"filter value too long (max {MAX_VALUE_LEN})")
            if isinstance(f.value, int) and not INT64_MIN <= f.value <= INT64_MAX:
                raise QueryRejected("filter value out of range for a 64-bit integer")
            if f.op == "like" and ALLOWED[table][col] != "text":
                raise QueryRejected("like is only valid on text columns")
            clauses.append(f"{col} {_OPS[f.op]} ?")
            params.append(f.value)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def _limit(self, limit: int) -> int:
        if limit < 1:
            raise QueryRejected("limit must be >= 1")
        return min(limit, self.max_rows)

    def list_tables(self) -> dict[str, Any]:
        """Describe what is queryable (and nothing else)."""
        return {"tables": {t: dict(cols) for t, cols in ALLOWED.items()}, "max_rows": self.max_rows}

    def query_rows(
        self,
        table: str,
        columns: list[str] | None = None,
        filters: list[Filter] | None = None,
        order_by: str | None = None,
        descending: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Select rows; returns at most `max_rows` and says whether it truncated."""
        t = self._table(table)
        if columns and len(columns) > MAX_COLUMNS:
            raise QueryRejected(f"too many columns (max {MAX_COLUMNS})")
        cols = [self._column(t, c) for c in columns] if columns else list(ALLOWED[t])
        where, params = self._where(t, filters or [])
        order = ""
        if order_by is not None:
            order = f" ORDER BY {self._column(t, order_by)} {'DESC' if descending else 'ASC'}"
        n = self._limit(limit)
        sql = f"SELECT {', '.join(cols)} FROM {t}{where}{order} LIMIT ?"  # nosec B608  # noqa: S608 - identifiers from allow-list constants, values bound
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, [*params, n + 1]).fetchall()
        return {"rows": [dict(r) for r in rows[:n]], "row_count": min(len(rows), n), "truncated": len(rows) > n}

    def aggregate(
        self,
        table: str,
        metric: Literal["count", "sum", "avg", "min", "max"],
        column: str | None = None,
        group_by: str | None = None,
        filters: list[Filter] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """count/sum/avg/min/max, optionally grouped; sum/avg need a numeric column."""
        t = self._table(table)
        if metric not in _METRICS:
            raise QueryRejected(f"metric not allowed: {metric!r}")
        if metric == "count":
            expr = "COUNT(*)"
        else:
            if column is None:
                raise QueryRejected(f"{metric} requires a column")
            col = self._column(t, column)
            if metric in ("sum", "avg") and ALLOWED[t][col] == "text":
                raise QueryRejected(f"{metric} requires a numeric column")
            expr = f"{_METRICS[metric]}({col})"
        where, params = self._where(t, filters or [])
        n = self._limit(limit)
        if group_by is None:
            sql = f"SELECT {expr} AS value FROM {t}{where}"  # nosec B608  # noqa: S608 - allow-listed identifiers
            qparams = params
        else:
            g = self._column(t, group_by)
            sql = f"SELECT {g} AS grp, {expr} AS value FROM {t}{where} GROUP BY {g} ORDER BY value DESC LIMIT ?"  # nosec B608  # noqa: S608
            qparams = [*params, n]
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, qparams).fetchall()
        return {"rows": [dict(r) for r in rows], "row_count": len(rows), "metric": metric}


__all__ = ["ALLOWED", "Database", "Filter", "QueryRejected"]
