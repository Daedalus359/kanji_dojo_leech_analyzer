#!/usr/bin/env python3
"""Phase 3: vocab operations for the Kanji Dojo user DB edit tool."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from kd_user_db_core import EditError, Operation

VOCAB_PRACTICE_TYPE = 12

# Schema names, confirmed from kanji_dojo_loader.py.
ENTRY_TABLE = "vocab_deck_entry"
ENTRY_ID = "id"
ENTRY_DECK = "deck_id"
ENTRY_KANJI_READING = "kanji_reading"
DECK_TABLE = "vocab_deck"
DECK_ID = "id"
FSRS_TABLE = "fsrs_card"
REVIEW_TABLE = "review_history"
KEY_COL = "key"
PRACTICE_COL = "practice_type"


def _marks(n: int) -> str:
    return ",".join("?" * n)


def _require_exists(conn: sqlite3.Connection, table: str, column: str,
                    values: Sequence[int], what: str) -> None:
    values = list(values)
    rows = conn.execute(
        f"SELECT {column} FROM {table} WHERE {column} IN ({_marks(len(values))})",
        values,
    ).fetchall()
    found = {row[0] for row in rows}
    missing = [str(v) for v in values if v not in found]
    if missing:
        raise EditError(f"{what} not found: {', '.join(missing)}")


def _require_deck(conn: sqlite3.Connection, deck_id: int) -> None:
    _require_exists(conn, DECK_TABLE, DECK_ID, [deck_id], "vocab deck")


def _delete_vocab_state(conn: sqlite3.Connection,
                        ids: Sequence[int]) -> tuple[int, int]:
    """Delete vocab-writing review history and FSRS cards for the given IDs."""
    params = [VOCAB_PRACTICE_TYPE, *ids]
    ph = _marks(len(ids))
    reviews = conn.execute(
        f"DELETE FROM {REVIEW_TABLE} WHERE {PRACTICE_COL} = ? "
        f"AND {KEY_COL} IN ({ph})", params).rowcount
    cards = conn.execute(
        f"DELETE FROM {FSRS_TABLE} WHERE {PRACTICE_COL} = ? "
        f"AND {KEY_COL} IN ({ph})", params).rowcount
    return reviews, cards


def _count_remaining_state(conn: sqlite3.Connection,
                           ids: Sequence[int]) -> int:
    ph = _marks(len(ids))
    params = [VOCAB_PRACTICE_TYPE, *ids]
    total = 0
    for table in (REVIEW_TABLE, FSRS_TABLE):
        total += conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {PRACTICE_COL} = ? "
            f"AND {KEY_COL} IN ({ph})", params).fetchone()[0]
    return total


def vocab_delete(ids: Sequence[int]) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        _require_exists(conn, ENTRY_TABLE, ENTRY_ID, ids, "vocab entry")
        reviews, cards = _delete_vocab_state(conn, ids)
        entries = conn.execute(
            f"DELETE FROM {ENTRY_TABLE} WHERE {ENTRY_ID} IN ({_marks(len(ids))})",
            list(ids)).rowcount
        if entries != len(ids):
            raise EditError(f"expected to delete {len(ids)} entries, deleted {entries}")
        print(f"  entries deleted: {entries}")
        print(f"  review rows deleted: {reviews}")
        print(f"  FSRS cards deleted: {cards}")
    return run


def vocab_set_kanji_reading(entry_id: int, value: str) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        _require_exists(conn, ENTRY_TABLE, ENTRY_ID, [entry_id], "vocab entry")
        conn.execute(
            f"UPDATE {ENTRY_TABLE} SET {ENTRY_KANJI_READING} = ? WHERE {ENTRY_ID} = ?",
            (value, entry_id))
        stored = conn.execute(
            f"SELECT {ENTRY_KANJI_READING} FROM {ENTRY_TABLE} WHERE {ENTRY_ID} = ?",
            (entry_id,)).fetchone()[0]
        if stored != value:
            raise EditError(f"verification failed for entry {entry_id}: "
                            f"stored reading {stored!r} != {value!r}")
        print(f"  entry {entry_id}: kanji_reading set")
    return run


def vocab_clear_kanji_reading(ids: Sequence[int]) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        _require_exists(conn, ENTRY_TABLE, ENTRY_ID, ids, "vocab entry")
        ph = _marks(len(ids))
        updated = conn.execute(
            f"UPDATE {ENTRY_TABLE} SET {ENTRY_KANJI_READING} = NULL "
            f"WHERE {ENTRY_ID} IN ({ph})", list(ids)).rowcount
        still_set = conn.execute(
            f"SELECT COUNT(*) FROM {ENTRY_TABLE} WHERE {ENTRY_ID} IN ({ph}) "
            f"AND {ENTRY_KANJI_READING} IS NOT NULL", list(ids)).fetchone()[0]
        if still_set:
            raise EditError(f"verification failed: {still_set} reading(s) not cleared")
        print(f"  kanji_reading cleared: {updated} entr{'y' if updated == 1 else 'ies'}")
    return run


def vocab_deck_move(ids: Sequence[int], to_deck: int) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        _require_deck(conn, to_deck)
        _require_exists(conn, ENTRY_TABLE, ENTRY_ID, ids, "vocab entry")
        ph = _marks(len(ids))
        moved = conn.execute(
            f"UPDATE {ENTRY_TABLE} SET {ENTRY_DECK} = ? WHERE {ENTRY_ID} IN ({ph})",
            [to_deck, *ids]).rowcount
        wrong = conn.execute(
            f"SELECT COUNT(*) FROM {ENTRY_TABLE} WHERE {ENTRY_ID} IN ({ph}) "
            f"AND {ENTRY_DECK} IS NOT ?", [*ids, to_deck]).fetchone()[0]
        if wrong:
            raise EditError(f"verification failed: {wrong} entr(ies) not in deck {to_deck}")
        print(f"  entries moved to deck {to_deck}: {moved}")
    return run


def vocab_suspend_and_move(ids: Sequence[int], to_deck: int) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        _require_deck(conn, to_deck)
        _require_exists(conn, ENTRY_TABLE, ENTRY_ID, ids, "vocab entry")
        reviews, cards = _delete_vocab_state(conn, ids)
        print(f"  review rows deleted: {reviews}")
        print(f"  FSRS cards deleted: {cards}")
        ph = _marks(len(ids))
        moved = conn.execute(
            f"UPDATE {ENTRY_TABLE} SET {ENTRY_DECK} = ? WHERE {ENTRY_ID} IN ({ph})",
            [to_deck, *ids]).rowcount
        if _count_remaining_state(conn, ids):
            raise EditError("verification failed: vocab-writing state remains for moved entries")
        print(f"  entries moved to deck {to_deck}: {moved}")
    return run


def vocab_purge_orphans() -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        reviews = conn.execute(
            f"DELETE FROM {REVIEW_TABLE} WHERE {PRACTICE_COL} = ? "
            f"AND {KEY_COL} NOT IN (SELECT {ENTRY_ID} FROM {ENTRY_TABLE})",
            (VOCAB_PRACTICE_TYPE,)).rowcount
        cards = conn.execute(
            f"DELETE FROM {FSRS_TABLE} WHERE {PRACTICE_COL} = ? "
            f"AND {KEY_COL} NOT IN (SELECT {ENTRY_ID} FROM {ENTRY_TABLE})",
            (VOCAB_PRACTICE_TYPE,)).rowcount
        remaining = 0
        for table in (REVIEW_TABLE, FSRS_TABLE):
            remaining += conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {PRACTICE_COL} = ? "
                f"AND {KEY_COL} NOT IN (SELECT {ENTRY_ID} FROM {ENTRY_TABLE})",
                (VOCAB_PRACTICE_TYPE,)).fetchone()[0]
        if remaining:
            raise EditError(f"verification failed: {remaining} orphan row(s) remain")
        print(f"  FSRS cards deleted: {cards}")
        print(f"  review rows deleted: {reviews}")
    return run


def build_vocab_operation(label: str, args) -> Operation | None:
    """Return the Operation for a vocab label, or None if the label is not a vocab op."""
    if label == "vocab delete":
        return vocab_delete(args.ids)
    if label == "vocab set_kanji_reading":
        return vocab_set_kanji_reading(args.id, args.value)
    if label == "vocab clear_kanji_reading":
        return vocab_clear_kanji_reading(args.ids)
    if label == "vocab deck move":
        return vocab_deck_move(args.ids, args.to_deck)
    if label == "vocab suspend_and_move":
        return vocab_suspend_and_move(args.ids, args.to_deck)
    if label == "vocab purge_orphans":
        return vocab_purge_orphans()
    return None