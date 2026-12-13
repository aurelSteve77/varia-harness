"""Guards applied to agent tool calls, logged as ``blocked`` in the episode trace."""

from __future__ import annotations

import re

FORBIDDEN_SQL = re.compile(
    r"\b(ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|PRAGMA|SET|CREATE|INSERT|UPDATE|DELETE|"
    r"DROP|ALTER|CALL|CHECKPOINT|read_csv\w*|read_parquet|read_json\w*|glob)\b",
    re.IGNORECASE,
)


class BlockedToolCallError(Exception):
    """Raised when a tool call violates the sandbox policy."""


def check_sql(query: str) -> None:
    """Allow a single read-only SELECT / WITH statement on the task warehouse."""
    stripped = query.strip().rstrip(";")
    if ";" in stripped:
        raise BlockedToolCallError("only one statement per call")
    if not re.match(r"^\s*(SELECT|WITH)\b", stripped, re.IGNORECASE):
        raise BlockedToolCallError("only SELECT or WITH queries are allowed")
    match = FORBIDDEN_SQL.search(stripped)
    if match:
        raise BlockedToolCallError(f"forbidden keyword: {match.group(0)}")
