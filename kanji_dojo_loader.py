#!/usr/bin/env python3
"""Read-only loader for Kanji Dojo SQLite databases (WSL2)."""
from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Callable
from typing import TypeVar
from tzlocal import get_localzone

import pandas as pd

KANJI_DOJO_DIR = Path("/mnt/c/Users/kevin/AppData/Local/Kanji Dojo Source")
USER_DB = KANJI_DOJO_DIR / "user_data.sqlite"
KANJI_DB = KANJI_DOJO_DIR / "kanji_data.sqlite"
BACKUP_DIR = Path(
    "/mnt/c/Users/kevin/Proton Drive/kbradner/My files/Data Backups/Kanji_Dojo"
)
TIME_FMT = "%Y/%m/%d %H:%M"
TABLE_SUFFIX = "_table"
LOCAL_TZ = str(get_localzone())  # e.g. "America/New_York"; override with a fixed name if needed

T = TypeVar("T")


@dataclass
class KanjiDojoData:
    user_db: KDUserData     # tables from user_data.sqlite
    kanji_db: KDKanjiData   # tables from kanji_data.sqlite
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
    text_analysis_table: pd.DataFrame #I don't use this one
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
    vocab_sense_field_table: pd.DataFrame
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


def _table_name(field_name: str) -> str:
    """Map a dataclass field such as 'fsrs_card_table' to its SQLite table 'fsrs_card'."""
    return field_name[: -len(TABLE_SUFFIX)]


def _build_tables(cls: type[T], tables: dict[str, pd.DataFrame]) -> T:
    """Create a dataclass instance by matching each field to a loaded table."""
    missing = [
        _table_name(f.name) for f in fields(cls) if _table_name(f.name) not in tables
    ]
    if missing:
        raise KeyError(f"{cls.__name__} expects tables missing from the database: {missing}")
    return cls(**{f.name: tables[_table_name(f.name)] for f in fields(cls)})


def _print_counts(obj: object) -> None:
    for f in fields(obj):
        print(f"  {_table_name(f.name)}: {len(getattr(obj, f.name))} rows")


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


ColumnConverter = Callable[[pd.Series], pd.Series]


def _epoch_ms_to_datetime(s: pd.Series) -> pd.Series:
    """Milliseconds since Unix epoch (UTC) -> timezone-aware datetime in LOCAL_TZ. NULLs become NaT."""
    return pd.to_datetime(s, unit="ms", utc=True).dt.tz_convert(LOCAL_TZ)


def _ms_to_timedelta(s: pd.Series) -> pd.Series:
    """Milliseconds -> timedelta64. NULLs become NaT."""
    return pd.to_timedelta(s, unit="ms")


def _to_string(s: pd.Series) -> pd.Series:
    """Text dtype with pd.NA for NULLs."""
    return s.astype("string")

def _to_nullable_int(s: pd.Series) -> pd.Series:
    """Nullable integer dtype (Int64) with pd.NA for NULLs."""
    return s.astype("Int64")


COLUMN_TYPES: dict[str, dict[str, ColumnConverter]] = {
    "fsrs_card": {
        "last_review": _epoch_ms_to_datetime,
        "interval": _ms_to_timedelta,
    },
    "review_history": {
        "timestamp": _epoch_ms_to_datetime,
        "duration": _ms_to_timedelta,
    },
    "vocab_deck_entry": {
        "kanji_reading": _to_string,
        "kana_reading": _to_string,
        "meaning": _to_string,
        "word_id": _to_nullable_int,
    },
    "text_analysis": {
        "timestamp": _epoch_ms_to_datetime,
    },
}


def _apply_column_types(*table_dicts: dict[str, pd.DataFrame]) -> None:
    """
    Apply COLUMN_TYPES to every matching table across the given dicts.
    Raises if a configured table or column is absent from all of them.
    """
    found: set[str] = set()
    for tables in table_dicts:
        for table, converters in COLUMN_TYPES.items():
            if table not in tables:
                continue
            found.add(table)
            df = tables[table]
            for col, convert in converters.items():
                if col not in df.columns:
                    raise KeyError(f"Column '{col}' not found in table '{table}'")
                df[col] = convert(df[col])

    missing = set(COLUMN_TYPES) - found
    if missing:
        raise KeyError(f"Configured tables not found in any database: {sorted(missing)}")

def load_kanji_dojo(prompt: bool = True) -> KanjiDojoData | None:
    """
    Report backup and DB modification times, ask for confirmation, then
    copy the databases to a temp directory and load them into dataclasses.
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
        _apply_column_types(user_tables, kanji_tables)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # DataFrames live in memory

    return KanjiDojoData(
        user_db=_build_tables(KDUserData, user_tables),
        kanji_db=_build_tables(KDKanjiData, kanji_tables),
        user_db_mtime=user_mtime,
        kanji_db_mtime=kanji_mtime,
        latest_backup=latest_backup,
    )


if __name__ == "__main__":
    kd_data = load_kanji_dojo()
    if kd_data is None:
        sys.exit(0)
    print("loaded to `kd_data`")

    print("\nuser_data.sqlite (loaded to (kd_data.user_db) tables:")
    _print_counts(kd_data.user_db)

    print("\nkanji_data.sqlite (loaded to (kd-data.kanji_db) tables:")
    _print_counts(kd_data.kanji_db)
