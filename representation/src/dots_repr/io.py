"""Dataset loading: directories, single files, file lists, and Arrow tables.

Sources accepted by :func:`load_dataset`:
  * a directory containing ``manifest.toml`` plus ``transitions/*.arrow``
  * a single ``.arrow`` file (read via ``pyarrow.ipc.open_file``)
  * a list/tuple of ``.arrow`` file paths
  * a ``pyarrow.Table`` directly (useful for tests)

Batches are combined preserving file order, schemas are checked for a match,
then the table is sorted by ``seed, generation, dot_id, timestep``. A
deterministic source fingerprint is computed from the canonicalised table.
"""

from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import pyarrow as pa
import pyarrow.ipc as ipc

from .schema import (
    COLUMN_CATEGORY,
    REQUIRED_COLUMNS,
    SCHEMA_VERSION,
    SORT_KEYS,
    category_ok,
)


@dataclass
class DatasetBundle:
    table: pa.Table
    manifest: Optional[dict] = None
    fingerprint: str = ""
    files: List[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"DatasetBundle(rows={self.table.num_rows}, "
            f"files={len(self.files)}, fingerprint={self.fingerprint[:12]})"
        )


def _read_arrow_file(path: str) -> pa.Table:
    with pa.memory_map(path, "r") as src:
        return ipc.open_file(src).read_all()


def _validate_table_schema(table: pa.Table, source: str) -> None:
    missing = [name for name in REQUIRED_COLUMNS if name not in table.column_names]
    if missing:
        raise ValueError(f"{source}: missing required columns: {', '.join(missing)}")
    for name in REQUIRED_COLUMNS:
        field = table.schema.field(name)
        if not category_ok(field.type, COLUMN_CATEGORY[name]):
            raise ValueError(
                f"{source}: column {name!r} has type {field.type}, "
                f"expected {COLUMN_CATEGORY[name]}"
            )
    versions = set(table.column("schema_version").to_pylist())
    if versions != {SCHEMA_VERSION}:
        raise ValueError(
            f"{source}: schema_version must be {SCHEMA_VERSION!r}, got {sorted(versions)!r}"
        )


def _hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _table_fingerprint(table: pa.Table) -> str:
    """Deterministic fingerprint of a canonicalised table."""
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return _hash_bytes(sink.getvalue().to_pybytes())[:32]


def _resolve_sources(source: object) -> List[str]:
    if isinstance(source, str):
        return [source]
    if isinstance(source, (list, tuple)):
        return [str(p) for p in source]
    # Tables and anything else are handled by the caller.
    return []


def load_dataset(source, *, validate_schema: bool = True) -> DatasetBundle:
    """Load a transitions dataset into a :class:`DatasetBundle`."""
    if isinstance(source, DatasetBundle):
        return source
    # Direct table pass-through.
    if isinstance(source, pa.Table):
        if validate_schema:
            _validate_table_schema(source, "<table>")
        fp = _table_fingerprint(source)
        return DatasetBundle(table=source, manifest=None, fingerprint=fp, files=["<table>"])

    if not isinstance(source, (str, list, tuple)):
        raise TypeError(
            f"load_dataset: unsupported source type {type(source).__name__}"
        )

    paths: List[str] = _resolve_sources(source)
    if not paths:
        raise ValueError("load_dataset: no Arrow sources resolved from source")

    # Expand a directory into its manifest + transitions.
    manifest: Optional[dict] = None
    if isinstance(source, str) and os.path.isdir(source):
        manifest_path = os.path.join(source, "manifest.toml")
        if os.path.exists(manifest_path):
            import tomllib

            with open(manifest_path, "rb") as f:
                manifest = tomllib.load(f)
            if manifest.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(
                    f"manifest schema_version must be {SCHEMA_VERSION!r}, "
                    f"got {manifest.get('schema_version')!r}"
                )
        arrow_files = sorted(
            glob.glob(os.path.join(source, "transitions", "*.arrow"))
        )
        if not arrow_files:
            raise ValueError(
                f"dataset directory {source!r} has no transitions/*.arrow files"
            )
        paths = arrow_files

    tables: List[pa.Table] = []
    files: List[str] = []
    base_schema = None
    for p in paths:
        t = _read_arrow_file(p)
        if validate_schema:
            _validate_table_schema(t, p)
            if base_schema is None:
                base_schema = t.schema
            elif not base_schema.equals(t.schema, check_metadata=False):
                raise ValueError(
                    f"schema mismatch between {files[-1]!r} and {p!r}; "
                    "all Arrow files in a dataset must share one schema"
                )
        tables.append(t)
        files.append(p)

    if manifest is not None:
        records = {record["path"]: record for record in manifest.get("files", [])}
        root = str(source)
        for path in files:
            relative = os.path.relpath(path, root)
            record = records.get(relative)
            if record is None:
                raise ValueError(f"manifest has no checksum record for {relative!r}")
            with open(path, "rb") as file_handle:
                digest = _hash_bytes(file_handle.read())
            if digest != record.get("sha256"):
                raise ValueError(f"checksum mismatch for {relative!r}")

    combined = tables[0] if len(tables) == 1 else pa.concat_tables(tables, promote=False)
    combined = combined.sort_by([(key, "ascending") for key in SORT_KEYS])
    fingerprint = _table_fingerprint(combined)
    return DatasetBundle(table=combined, manifest=manifest, fingerprint=fingerprint, files=files)
