#!/usr/bin/env python3
"""Read-only loader for Kanji Dojo SQLite databases (WSL2)."""
from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


import pandas as pd

KANJI_DOJO_DIR = Path("/mnt/c/Users/kevin/AppData/Local/Kanji Dojo Source")
USER_DB = KANJI_DOJO_DIR / "user_data.sqlite"
KANJI_DB = KANJI_DOJO_DIR / "kanji_data.sqlite"
BACKUP_DIR = Path(
    "/mnt/c/Users/kevin/Proton Drive/kbradner/My files/Data Backups/Kanji_Dojo"
)
TIME_FMT = "%Y/%m/%d %H:%M"


@dataclass
class KanjiDojoData:
    user: dict[str, pd.DataFrame]   # tables from user_data.sqlite
    kanji: dict[str, pd.DataFrame]  # tables from kanji_data.sqlite
    user_db_mtime: datetime
    kanji_db_mtime: datetime
    latest_backup: datetime | None

# https://github.com/Daedalus359/Kanji-Dojo/blob/65cd3201b322d805cd4591756fabd4b89024d989/core/src/commonMain/sqldelight_user_data/ua/syt0r/kanji/core/user_data/db/UserData.sq#L7
@dataclass
class KDUserData:
    fsrs_card_table: pd.DataFrame
    letter_deck_table: pd.DataFrame
    letter_deck_entry_table: pd.DataFrame
    review_history_table: pd.DataFrame
    text_anaylsis_table: pd.DataFrame #I don't use this one
    vocab_deck_table: pd.DataFrame
    vocab_deck_entry_table: pd.DataFrame

# starting point:
# https://github.com/Daedalus359/Kanji-Dojo/blob/65cd3201b322d805cd4591756fabd4b89024d989/core/src/commonMain/sqldelight_app_data/ua/syt0r/kanji/core/app_data/db/Letters.sq
@dataclass
class KDKanjiData:
    character_stroke_table: pd.DataFrame
    kanji_classification_table: pd.DataFrame
    kanji_data_table: pd.DataFrame
    kanji_meaning_table: pd.DataFrame
    kanji_radical_table: pd.DataFrame
    kanji_reading_table: pd.DataFrame
    letter_vocab_example_table: pd.DataFrame
    radical_table: pd.DataFrame
    sentence_table: pd.DataFrame
    vocab_deck_card_table: pd.DataFrame
    vocab_entity_table: pd.DataFrame
    vocab_entry_table: pd.DataFrame
    vocab_furigana_table: pd.DataFrame
    vocab_kana_element_table: pd.DataFrame
    vocab_kana_information_table: pd.DataFrame
    vocab_kana_priority_table: pd.DataFrame
    vocab_kana_restriction_table: pd.DataFrame
    vocab_kanji_element_table: pd.DataFrame
    vocab_kanji_information_table: pd.DataFrame
    vocab_kanji_priority_table: pd.DataFrame
    vocab_sense_table: pd.DataFrame
    vocab_sense_antonym_table: pd.DataFrame
    vocab_sense_cross_reference_table: pd.DataFrame
    vocab_sense_dialect_table: pd.DataFrame
    vocab_sense_example_table: pd.DataFrame
    vocab_sense_fiel_table: pd.DataFrame
    vocab_sense_gloss_table: pd.DataFrame
    vocab_sense_information_table: pd.DataFrame
    vocab_sense_kana_restriction_table: pd.DataFrame
    vocab_sense_kanji_restriction_table: pd.DataFrame
    vocab_sense_miscellaneous_table: pd.DataFrame
    vocab_sense_part_of_speech_table: pd.DataFrame


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime)


def _fmt(dt: datetime | None) -> str:
    return dt.strftime(TIME_FMT) if dt else "not found"


def _latest_backup(backup_dir: Path) -> datetime | None:
    """Return the modification time of the newest file in the backup folder."""
    if not backup_dir.is_dir():
        return None
    mtimes = [p.stat().st_mtime for p in backup_dir.rglob("*") if p.is_file()]
    return datetime.fromtimestamp(max(mtimes)) if mtimes else None


def _ask_yes_no(question: str) -> bool:
    while True:
        answer = input(f"{question} [y/n]: ").strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
        print("Please enter y or n.")


def _copy_db(src: Path, dst_dir: Path) -> Path:
    """Copy a database plus any WAL/SHM sidecars so uncheckpointed writes are included."""
    dst = dst_dir / src.name
    shutil.copy2(src, dst)
    for suffix in ("-wal", "-shm"):
        sidecar = src.with_name(src.name + suffix)
        if sidecar.exists():
            shutil.copy2(sidecar, dst_dir / sidecar.name)
    return dst


def _read_all_tables(db_path: Path) -> dict[str, pd.DataFrame]:
    """Open the copy in SQLite read-only mode and load every table into a DataFrame."""
    uri = db_path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {
            name: pd.read_sql_query(f'SELECT * FROM "{name}"', conn)
            for name in names
        }


def load_kanji_dojo(prompt: bool = True) -> KanjiDojoData | None:
    """
    Report backup and DB modification times, ask for confirmation, then
    copy the databases to a temp directory and load them into DataFrames.
    Returns None if the user declines. Set prompt=False to skip the prompt.
    """
    for db in (USER_DB, KANJI_DB):
        if not db.exists():
            raise FileNotFoundError(f"Database not found: {db}")

    user_mtime = _mtime(USER_DB)
    kanji_mtime = _mtime(KANJI_DB)
    latest_backup = _latest_backup(BACKUP_DIR)

    print(f"Latest backup:           {_fmt(latest_backup)}")
    print(f"user_data.sqlite mtime:  {_fmt(user_mtime)}")
    print(f"kanji_data.sqlite mtime: {_fmt(kanji_mtime)}")

    if prompt and not _ask_yes_no("Copy and open the databases?"):
        print("Exiting without reading data.")
        return None

    tmp_dir = Path(tempfile.mkdtemp(prefix="kanji_dojo_"))
    try:
        user_copy = _copy_db(USER_DB, tmp_dir)
        kanji_copy = _copy_db(KANJI_DB, tmp_dir)
        user_tables = _read_all_tables(user_copy)
        kanji_tables = _read_all_tables(kanji_copy)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # DataFrames live in memory

    return KanjiDojoData(
        user=user_tables,
        kanji=kanji_tables,
        user_db_mtime=user_mtime,
        kanji_db_mtime=kanji_mtime,
        latest_backup=latest_backup,
    )


if __name__ == "__main__":
    data = load_kanji_dojo()
    if data is None:
        sys.exit(0)
    print("\nuser_data.sqlite tables:")
    for name, df in data.user.items():
        print(f"  {name}: {len(df)} rows")
    print("\nkanji_data.sqlite tables:")
    for name, df in data.kanji.items():
        print(f"  {name}: {len(df)} rows")