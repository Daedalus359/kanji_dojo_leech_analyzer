#!/usr/bin/env python3
"""Phase 4: character operations for the Kanji Dojo user DB edit tool."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from kd_user_db_core import EditError, Operation

CHARACTER_PRACTICE_TYPE = 0

# Schema names, confirmed from kanji_dojo_loader.py.
DECK_TABLE = "letter_deck"
DECK_ID = "id"
MEMBER_TABLE = "letter_deck_entry"
MEMBER_CHAR = "character"
MEMBER_DECK = "deck_id"
FSRS_TABLE = "fsrs_card"
REVIEW_TABLE = "review_history"
KEY_COL = "key"
PRACTICE_COL = "practice_type"


def _marks(n: int) -> str:
    return ",".join("?" * n)


def _require_deck(conn: sqlite3.Connection, deck_id: int) -> None:
    row = conn.execute(
        f"SELECT 1 FROM {DECK_TABLE} WHERE {DECK_ID} = ?", (deck_id,)
    ).fetchone()
    if row is None:
        raise EditError(f"character deck not found: {deck_id}")


def _members(conn: sqlite3.Connection, chars: Sequence[str]) -> set[str]:
    """Characters that appear in at least one deck."""
    rows = conn.execute(
        f"SELECT DISTINCT {MEMBER_CHAR} FROM {MEMBER_TABLE} "
        f"WHERE {MEMBER_CHAR} IN ({_marks(len(chars))})",
        list(chars),
    ).fetchall()
    return {row[0] for row in rows}


def _fsrs_keys(conn: sqlite3.Connection, chars: Sequence[str]) -> set[str]:
    """Characters that have a character-writing FSRS card."""
    rows = conn.execute(
        f"SELECT DISTINCT {KEY_COL} FROM {FSRS_TABLE} "
        f"WHERE {PRACTICE_COL} = ? AND {KEY_COL} IN ({_marks(len(chars))})",
        [CHARACTER_PRACTICE_TYPE, *chars],
    ).fetchall()
    return {row[0] for row in rows}


def _delete_character_state(conn: sqlite3.Connection,
                            chars: Sequence[str]) -> tuple[int, int]:
    """Delete character-writing review history and FSRS cards for the characters."""
    ph = _marks(len(chars))
    params = [CHARACTER_PRACTICE_TYPE, *chars]
    reviews = conn.execute(
        f"DELETE FROM {REVIEW_TABLE} WHERE {PRACTICE_COL} = ? "
        f"AND {KEY_COL} IN ({ph})", params).rowcount
    cards = conn.execute(
        f"DELETE FROM {FSRS_TABLE} WHERE {PRACTICE_COL} = ? "
        f"AND {KEY_COL} IN ({ph})", params).rowcount
    return reviews, cards


def character_delete(chars: Sequence[str]) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        members = _members(conn, chars)
        cards = _fsrs_keys(conn, chars)
        unknown = [c for c in chars if c not in members and c not in cards]
        if unknown:
            raise EditError(
                "no deck membership or FSRS card for: " + " ".join(unknown))

        ph = _marks(len(chars))
        memberships = conn.execute(
            f"DELETE FROM {MEMBER_TABLE} WHERE {MEMBER_CHAR} IN ({ph})",
            list(chars)).rowcount
        reviews, fsrs = _delete_character_state(conn, chars)

        remaining = conn.execute(
            f"SELECT COUNT(*) FROM {MEMBER_TABLE} WHERE {MEMBER_CHAR} IN ({ph})",
            list(chars)).fetchone()[0]
        for table in (REVIEW_TABLE, FSRS_TABLE):
            remaining += conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {PRACTICE_COL} = ? "
                f"AND {KEY_COL} IN ({ph})",
                [CHARACTER_PRACTICE_TYPE, *chars]).fetchone()[0]
        if remaining:
            raise EditError(f"verification failed: {remaining} row(s) remain")

        print(f"  deck memberships removed: {memberships}")
        print(f"  review rows deleted: {reviews}")
        print(f"  FSRS cards deleted: {fsrs}")
    return run


def character_deck_move(chars: Sequence[str], to_deck: int) -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        _require_deck(conn, to_deck)
        members = _members(conn, chars)
        missing = [c for c in chars if c not in members]
        if missing:
            raise EditError("character(s) not in any deck: " + " ".join(missing))

        ph = _marks(len(chars))
        removed = conn.execute(
            f"DELETE FROM {MEMBER_TABLE} WHERE {MEMBER_CHAR} IN ({ph})",
            list(chars)).rowcount
        conn.executemany(
            f"INSERT INTO {MEMBER_TABLE} ({MEMBER_CHAR}, {MEMBER_DECK}) "
            "VALUES (?, ?)",
            [(c, to_deck) for c in chars])

        total = conn.execute(
            f"SELECT COUNT(*) FROM {MEMBER_TABLE} WHERE {MEMBER_CHAR} IN ({ph})",
            list(chars)).fetchone()[0]
        in_target = conn.execute(
            f"SELECT COUNT(*) FROM {MEMBER_TABLE} WHERE {MEMBER_CHAR} IN ({ph}) "
            f"AND {MEMBER_DECK} = ?", [*chars, to_deck]).fetchone()[0]
        if total != len(chars) or in_target != len(chars):
            raise EditError(
                f"verification failed: expected {len(chars)} memberships in "
                f"deck {to_deck}, found {in_target} of {total}")

        print(f"  memberships removed: {removed}")
        print(f"  memberships added to deck {to_deck}: {len(chars)}")
    return run


def character_purge_orphans() -> Operation:
    def run(conn: sqlite3.Connection) -> None:
        orphan_test = (
            f"{KEY_COL} NOT IN (SELECT {MEMBER_CHAR} FROM {MEMBER_TABLE} "
            f"WHERE {MEMBER_CHAR} IS NOT NULL)"
        )
        reviews = conn.execute(
            f"DELETE FROM {REVIEW_TABLE} WHERE {PRACTICE_COL} = ? AND {orphan_test}",
            (CHARACTER_PRACTICE_TYPE,)).rowcount
        cards = conn.execute(
            f"DELETE FROM {FSRS_TABLE} WHERE {PRACTICE_COL} = ? AND {orphan_test}",
            (CHARACTER_PRACTICE_TYPE,)).rowcount

        remaining = 0
        for table in (REVIEW_TABLE, FSRS_TABLE):
            remaining += conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {PRACTICE_COL} = ? "
                f"AND {orphan_test}",
                (CHARACTER_PRACTICE_TYPE,)).fetchone()[0]
        if remaining:
            raise EditError(f"verification failed: {remaining} orphan row(s) remain")

        print(f"  FSRS cards deleted: {cards}")
        print(f"  review rows deleted: {reviews}")
    return run


def build_character_operation(label: str, args) -> Operation | None:
    """Return the Operation for a character label, or None if it is not a character op."""
    if label == "character delete":
        return character_delete(args.chars)
    if label == "character deck move":
        return character_deck_move(args.chars, args.to_deck)
    if label == "character purge_orphans":
        return character_purge_orphans()
    return None