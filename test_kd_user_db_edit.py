# test_kd_user_db_edit.py
import sqlite3
from pathlib import Path

import pytest

import kd_batch_parser as bp

SCHEMA = """
CREATE TABLE vocab_deck (id INTEGER PRIMARY KEY, title TEXT, position INTEGER);
CREATE TABLE vocab_deck_entry (
    id INTEGER PRIMARY KEY,
    deck_id INTEGER NOT NULL REFERENCES vocab_deck(id) ON DELETE CASCADE,
    kanji_reading TEXT, kana_reading TEXT, meaning TEXT, word_id INTEGER);
CREATE TABLE letter_deck (id INTEGER PRIMARY KEY, name TEXT, position INTEGER);
CREATE TABLE letter_deck_entry (
    character TEXT NOT NULL,
    deck_id INTEGER NOT NULL REFERENCES letter_deck(id) ON DELETE CASCADE,
    PRIMARY KEY (character, deck_id));
CREATE TABLE fsrs_card (
    key TEXT NOT NULL, practice_type INTEGER NOT NULL, status INTEGER,
    PRIMARY KEY (key, practice_type));
CREATE TABLE review_history (
    key TEXT NOT NULL, practice_type INTEGER NOT NULL, timestamp INTEGER NOT NULL,
    PRIMARY KEY (key, practice_type, timestamp));
PRAGMA user_version = 12;
"""

SEED = """
INSERT INTO vocab_deck VALUES (1, 'A', 1), (2, 'B', 2);
INSERT INTO vocab_deck_entry (id, deck_id, kanji_reading, kana_reading, meaning)
    VALUES (1, 1, '読', 'よ', 'read'), (2, 1, NULL, 'たべ', 'eat'), (3, 2, NULL, 'x', 'y');
INSERT INTO letter_deck VALUES (84, 'Deck 84', 1), (85, 'Deck 85', 2);
INSERT INTO letter_deck_entry VALUES ('日', 84), ('月', 84), ('あ', 85);
INSERT INTO fsrs_card (key, practice_type, status) VALUES
    ('1', 12, 0), ('9999', 12, 0), ('日', 0, 0), ('X', 0, 0);
INSERT INTO review_history VALUES
    ('1', 12, 1000), ('9999', 12, 1000), ('日', 0, 1000);
"""


def make_db(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA + SEED)
    conn.commit()
    conn.close()
    return path


def run(argv):
    """Return the exit code: 0 on success, 1 on EditError."""
    try:
        bp.main(argv)
        return 0
    except SystemExit as exc:
        return exc.code


def q(db: Path, sql: str, params=()):
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


@pytest.fixture
def paths(tmp_path):
    src = make_db(tmp_path / "in.sqlite")
    return src, tmp_path / "out.sqlite"


def base(src, out):
    return ["--input-db", str(src), "--output-db", str(out)]


def test_deck_move_labels_parse(paths):
    src, out = paths
    batch = bp.parse_batch(base(src, out) + [
        "vocab", "deck", "move", "--ids", "1", "--to_deck", "2",
        "--then", "character", "deck", "move", "--chars", "日", "--to_deck", "85",
    ])
    assert [op.label for op in batch.operations] == [
        "vocab deck move", "character deck move"]


def test_vocab_delete_removes_entry_and_state(paths):
    src, out = paths
    assert run(base(src, out) + ["vocab", "delete", "--ids", "1"]) == 0
    assert q(out, "SELECT 1 FROM vocab_deck_entry WHERE id = 1") == []
    assert q(out, "SELECT 1 FROM fsrs_card WHERE key='1' AND practice_type=12") == []
    assert q(out, "SELECT 1 FROM review_history WHERE key='1' AND practice_type=12") == []


def test_failed_batch_rolls_back_and_leaves_no_output(paths):
    src, out = paths
    code = run(base(src, out) + [
        "vocab", "delete", "--ids", "1",
        "--then", "vocab", "delete", "--ids", "999",
    ])
    assert code == 1
    assert not out.exists()
    assert len(q(src, "SELECT 1 FROM vocab_deck_entry WHERE id = 1")) == 1


def test_dry_run_writes_nothing(paths):
    src, out = paths
    assert run(base(src, out) + ["--dry-run", "vocab", "delete", "--ids", "1"]) == 0
    assert not out.exists()


def test_existing_output_is_refused(paths):
    src, out = paths
    out.write_bytes(b"")
    assert run(base(src, out) + ["vocab", "purge_orphans"]) == 1
    assert out.read_bytes() == b""


def test_ids_are_deduplicated_in_order(paths):
    src, out = paths
    batch = bp.parse_batch(base(src, out) + ["vocab", "delete", "--ids", "2", "1", "2"])
    assert batch.operations[0].args.ids == [2, 1]


def test_set_kanji_reading_verifies(paths):
    src, out = paths
    assert run(base(src, out) + [
        "vocab", "set_kanji_reading", "--id", "2", "--value", "食べる"]) == 0
    assert q(out, "SELECT kanji_reading FROM vocab_deck_entry WHERE id = 2") == [("食べる",)]


def test_character_delete_unknown_character_fails(paths):
    src, out = paths
    assert run(base(src, out) + ["character", "delete", "--chars", "Z"]) == 1
    assert not out.exists()


def test_character_chars_must_be_single_code_point(paths):
    src, out = paths
    assert run(base(src, out) + ["character", "delete", "--chars", "ab"]) == 1


def test_character_deck_move_replaces_memberships(paths):
    src, out = paths
    assert run(base(src, out) + [
        "character", "deck", "move", "--chars", "日", "--to_deck", "85"]) == 0
    assert q(out, "SELECT deck_id FROM letter_deck_entry WHERE character = '日'") == [(85,)]


def test_vocab_purge_orphans_keeps_live_keys(paths):
    src, out = paths
    assert run(base(src, out) + ["vocab", "purge_orphans"]) == 0
    assert q(out, "SELECT key FROM fsrs_card WHERE practice_type = 12") == [("1",)]
    assert q(out, "SELECT key FROM review_history WHERE practice_type = 12") == [("1",)]


def test_character_purge_orphans_removes_undecked_card(paths):
    src, out = paths
    assert run(base(src, out) + ["character", "purge_orphans"]) == 0
    keys = {k for (k,) in q(out, "SELECT key FROM fsrs_card WHERE practice_type = 0")}
    assert keys == {"日"}