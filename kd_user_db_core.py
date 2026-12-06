#!/usr/bin/env python3
"""Phase 1 core for the Kanji Dojo user DB edit tool.

Copies a user_data.sqlite database, runs a list of operations inside one
transaction, checks foreign keys, then commits (or rolls back for dry runs).
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from kanji_dojo_config import USER_DB as CURRENT_USER_DB

EXPECTED_USER_SCHEMA_VERSION = 12

# An operation receives the open connection (inside the batch transaction),
# performs its changes and verifications, and prints its counts.
Operation = Callable[[sqlite3.Connection], None]


class EditError(Exception):
    """Any failure that must roll back the batch and clean up output files."""


def _ro_uri(path: Path) -> str:
    return path.as_uri() + "?mode=ro"


def _remove_db_files(path: Path) -> None:
    """Remove a database file and its SQLite sidecars, if present."""
    for p in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        p.unlink(missing_ok=True)


def schema_version(db_path: Path) -> int:
    with closing(sqlite3.connect(_ro_uri(db_path), uri=True)) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


def copy_database(source: Path, dest: Path) -> None:
    """Consistent copy using the SQLite backup API; includes committed WAL data."""
    with closing(sqlite3.connect(_ro_uri(source), uri=True)) as src, \
         closing(sqlite3.connect(str(dest))) as dst:
        src.backup(dst)


def _resolve_source(input_arg: str, tmp_dir: Path) -> Path:
    """Return the source database path. 'current' is snapshotted first."""
    if input_arg.lower() == "current":
        if not CURRENT_USER_DB.is_file():
            raise EditError(f"Current Kanji Dojo database not found: {CURRENT_USER_DB}")
        snapshot = tmp_dir / CURRENT_USER_DB.name
        copy_database(CURRENT_USER_DB, snapshot)
        return snapshot

    source = Path(input_arg).expanduser().resolve(strict=True)
    return source


def _apply_batch(work: Path, operations: list[tuple[str, Operation]],
                 dry_run: bool) -> None:
    """Run all operations in one transaction on the work copy."""
    # isolation_level=None gives manual transaction control, so the
    # foreign_keys pragma can be set before BEGIN (it is a no-op inside a
    # transaction).
    conn = sqlite3.connect(str(work), isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            for label, op in operations:
                print(f"\n== {label}")
                op(conn)

            violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise EditError(
                    f"foreign_key_check found {len(violations)} violation(s); "
                    "batch rolled back"
                )

            conn.execute("ROLLBACK" if dry_run else "COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def summarize_sqldiff(input_db: Path, output_db: Path) -> None:
    """Print a count of INSERT/UPDATE/DELETE/other statements from sqldiff."""
    try:
        result = subprocess.run(
            ["sqldiff", str(input_db), str(output_db)],
            check=False, capture_output=True, text=True,
        )
    except FileNotFoundError:
        print("sqldiff summary unavailable: sqldiff is not installed or not on PATH.")
        return

    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        print(f"sqldiff summary unavailable: {detail}")
        return

    statements = [
        line.strip() for line in result.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith("--")
    ]
    if not statements:
        print("sqldiff summary: no database differences.")
        return

    counts = Counter()
    for statement in statements:
        first = statement.split(None, 1)[0].rstrip(";").upper()
        counts[first if first in ("INSERT", "UPDATE", "DELETE") else "OTHER"] += 1

    print("\nsqldiff summary:")
    for key in ("INSERT", "UPDATE", "DELETE", "OTHER"):
        if counts[key]:
            print(f"  {key}: {counts[key]} statement(s)")
    print(f"  Total: {len(statements)} statement(s)")


def run_batch(input_arg: str, output: Path,
              operations: list[tuple[str, Operation]],
              dry_run: bool = False) -> None:
    """Copy the source, run all operations in one transaction, and commit."""
    output = output.expanduser().resolve()
    if output.exists():
        raise EditError(f"output path already exists: {output} "
                        "(choose a new path so nothing is overwritten)")

    with tempfile.TemporaryDirectory(prefix="kanji_dojo_work_") as tmp:
        tmp_dir = Path(tmp)
        source = _resolve_source(input_arg, tmp_dir)

        if source == output:
            raise EditError("input and output database paths must be different")

        version = schema_version(source)
        if version != EXPECTED_USER_SCHEMA_VERSION:
            raise EditError(
                f"user_data schema version is {version}, but this tool expects "
                f"{EXPECTED_USER_SCHEMA_VERSION}. Review schema changes before "
                "updating EXPECTED_USER_SCHEMA_VERSION."
            )

        work = tmp_dir / "work.sqlite" if dry_run else output
        if not dry_run:
            output.parent.mkdir(parents=True, exist_ok=True)

        try:
            copy_database(source, work)
            _apply_batch(work, operations, dry_run)
        except Exception:
            if not dry_run:
                _remove_db_files(output)
            raise

        if dry_run:
            print("\nDry run complete. Transaction rolled back; no output written.")
            return

        # Diff while the source (including any "current" snapshot) still exists.
        summarize_sqldiff(source, output)

    print(f"\nModified database saved to: {output}")