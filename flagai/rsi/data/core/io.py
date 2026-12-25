"""Unified shard-friendly JSONL/Parquet IO, atomic commits, DLQ, and MediaRef resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Union

from .compat import require_optional


@dataclass(frozen=True)
class MediaRef:
    """Metadata-only reference to a multimodal binary asset (never stores raw bytes)."""

    uri: str
    sha256: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    offset: Optional[int] = None
    size: Optional[int] = None

    def resolve_path(self, root_map: Mapping[str, str]) -> Path:
        """Resolve a logical://root_id/relpath URI against an environment root mapping."""
        if self.uri.startswith("logical://"):
            remainder = self.uri[len("logical://"):]
            root_id, _, rel_path = remainder.partition("/")
            if root_id not in root_map:
                raise KeyError(f"Logical media root '{root_id}' is not configured in root_map.")
            clean_rel = rel_path.split("#", 1)[0]
            return Path(root_map[root_id]) / clean_rel
        return Path(self.uri.split("#", 1)[0])


def read_jsonl(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Stream records from a UTF-8 JSONL file."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {file_path}:{line_no}, got {type(record).__name__}.")
            yield record


def write_jsonl_atomic(records: Iterable[Mapping[str, Any]], path: Union[str, Path]) -> int:
    """Write records to JSONL via temp file + atomic os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp_path, target)
    return count


def read_parquet(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Stream records from a Parquet file (requires optional pyarrow dependency)."""
    pq = require_optional("pyarrow.parquet", extra="rsi-data-parquet", purpose="reading Parquet shards")
    table = pq.read_table(str(path))
    for row in table.to_pylist():
        yield dict(row)


def write_parquet_atomic(records: Iterable[Mapping[str, Any]], path: Union[str, Path]) -> int:
    """Write records to Parquet via temp file + atomic os.replace (requires pyarrow)."""
    pa = require_optional("pyarrow", extra="rsi-data-parquet", purpose="writing Parquet shards")
    pq = require_optional("pyarrow.parquet", extra="rsi-data-parquet", purpose="writing Parquet shards")
    rows = [dict(r) for r in records]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, str(tmp_path))
    os.replace(tmp_path, target)
    return len(rows)


def read_records(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Auto-dispatch JSONL or Parquet reading by file suffix."""
    file_path = Path(path)
    if file_path.suffix == ".parquet":
        yield from read_parquet(file_path)
    else:
        yield from read_jsonl(file_path)


def write_records_atomic(records: Iterable[Mapping[str, Any]], path: Union[str, Path]) -> int:
    """Auto-dispatch atomic JSONL or Parquet writing by file suffix."""
    file_path = Path(path)
    if file_path.suffix == ".parquet":
        return write_parquet_atomic(records, file_path)
    return write_jsonl_atomic(records, file_path)


__all__ = [
    "MediaRef",
    "read_jsonl",
    "write_jsonl_atomic",
    "read_parquet",
    "write_parquet_atomic",
    "read_records",
    "write_records_atomic",
]
