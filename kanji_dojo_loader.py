#!/usr/bin/env python3
"""Read-only loader for Kanji Dojo SQLite databases (WSL2)."""

#kanji_dojo_loader.py

from __future__ import annotations

import logging
import shutil
import sqlite3
import sys
import tempfile
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from contextlib import closing
from dataclasses import dataclass, fields
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from typing import Callable, TypeVar

import pandas as pd
from tzlocal import get_localzone

from kanji_dojo_config import KANJI_DOJO_DIR, USER_DB, KANJI_DB, BACKUP_DIR #paths

log = logging.getLogger("kanji_dojo")

TIME_FMT = "%Y/%m/%d %H:%M"
TABLE_SUFFIX = "_table"
EXPECTED_USER_SCHEMA_VERSION = 12
LOCAL_TZ = str(get_localzone())  # e.g. "America/New_York"; override with a fixed name if needed

T = TypeVar("T")
ColumnConverter = Callable[[pd.Series], pd.Series]

# ----- Codes from SrsComponents.kt -----

class PracticeType(IntEnum):
    CHARACTER_WRITING = 0
    VOCAB_WRITING = 12
    OTHER_1 = 1    # not used by the owner
    OTHER_10 = 10  # not used by the owner
    OTHER_11 = 11  # not used by the owner


class Grade(IntEnum):
    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4


@dataclass
class KanjiDojoData:
    user_db: KDUserData     # tables from user_data.sqlite
    kanji_db: KDKanjiData   # tables from kanji_data.sqlite
    user_db_mtime: datetime
    kanji_db_mtime: datetime
    latest_backup: datetime | None

@dataclass
class KDUserData:
    """
    Units: *_time / timestamp / last_review columns are timezone-aware datetimes
    in local_tz; duration / interval columns are timedeltas; practice_type is a
    PracticeType category; grade is a Grade category (ordered).
    """
    fsrs_card_table: pd.DataFrame          # PK (key, practice_type)
    """
    key                                        object # text in SQLite
    practice_type                            category # integer in SQLite
    status                                      int64
    stability                                 float64
    difficulty                                float64
    lapses                                      int64
    repeats                                     int64
    last_review      datetime64[ns, America/New_York]
    interval                          timedelta64[ns]
    """

    letter_deck_table: pd.DataFrame        # sorted by position, descending
    """
    id           int64 # integer in SQLite
    name        object
    position     int64
    """

    letter_deck_entry_table: pd.DataFrame  # PK (character, deck_id)
    """
    character    object
    deck_id       int64
    """

    review_history_table: pd.DataFrame     # PK (key, practice_type, timestamp)
    """
    key                                        object
    practice_type                            category
    timestamp        datetime64[ns, America/New_York]
    duration                          timedelta64[ns]
    grade                                    category
    mistakes                                    int64
    deck_id                                     int64
    """

    text_analysis_table: pd.DataFrame      # unused by the owner
    """
    id                                             object
    text                                           object
    timestamp            datetime64[ns, America/New_York]
    translation                                    object
    annotatedTextJson                              object
    """

    vocab_deck_table: pd.DataFrame         # sorted by position, descending
    """
    id           int64
    title       object
    position     int64
    """

    vocab_deck_entry_table: pd.DataFrame   # PK id
    """
    id                        int64
    deck_id                   int64
    kanji_reading    string[python]
    kana_reading     string[python]
    meaning          string[python]
    word_id                   Int64
    """

# fsrs_card.key and review_history.key: 
#   for practice_type 0 (CHARACTER_WRITING), the key is the character itself, including kana and 々.
#   For 12 (VOCAB_WRITING), the key is the vocab_deck_entry.id as text.
# letter_deck_entry: PK (character, deck_id). deck_id references letter_deck with ON DELETE CASCADE. character has no foreign key.
# Character data: all characters are NFC-normalized single code points.


"""
>>> table = kd_data.kanji_db.radical_table
>>> table.dtypes
"""

# starting point:
# https://github.com/Daedalus359/Kanji-Dojo/blob/65cd3201b322d805cd4591756fabd4b89024d989/core/src/commonMain/sqldelight_app_data/ua/syt0r/kanji/core/app_data/db/Letters.sq
@dataclass
class KDKanjiData:
    character_stroke_table: pd.DataFrame
    """
    character        object
    stroke_number     int64
    stroke_path      object
    """

    kanji_classification_table: pd.DataFrame
    """
    kanji    object
    class    object #e.g. n4, n2 (JLPT levels), w57 (??), etc.
    """

    kanji_data_table: pd.DataFrame
    """
    kanji             object
    frequency        float64
    variantFamily     object
    """

    kanji_meaning_table: pd.DataFrame
    """
    kanji       object
    meaning     object
    priority     int64
    """

    kanji_radical_table: pd.DataFrame
    """
    kanji            object
    radical          object
    start_stroke      int64
    strokes_count     int64
    """

    kanji_reading_table: pd.DataFrame
    """
    kanji           object
    reading_type    object
    reading         object
    """

    letter_vocab_example_table: pd.DataFrame
    """
    letter      object
    vocab_id     int64
    kanji       object
    kana        object
    """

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
        n = len(getattr(obj, f.name))
        print(f"  {_table_name(f.name)}: {n} rows")
        log.debug("%s: %d rows", _table_name(f.name), n)


def _latest_backup(backup_dir: Path) -> datetime | None:
    """Return the modification time of the newest file in the backup folder."""
    if not backup_dir.is_dir():
        log.warning("Backup directory not found: %s", backup_dir)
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
    log.debug("Copied %s", src.name)
    for suffix in ("-wal", "-shm"):
        sidecar = src.with_name(src.name + suffix)
        if sidecar.exists():
            shutil.copy2(sidecar, dst_dir / sidecar.name)
            log.debug("Copied sidecar %s", sidecar.name)
    return dst


def _schema_version(db_path: Path) -> int:
    """Read PRAGMA user_version (SQLDelight stores its schema version here)."""
    uri = db_path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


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
        tables = {
            name: pd.read_sql_query(f'SELECT * FROM "{name}"', conn)
            for name in names
        }
    log.info("Read %d tables from %s", len(tables), db_path.name)
    return tables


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


def _enum_category(enum_cls: type[IntEnum], *, ordered: bool = False) -> ColumnConverter:
    """
    Map integer codes to enum member names as a pandas Categorical.
    Unknown codes become NA and are logged rather than silently kept.
    """
    names = [m.name for m in enum_cls]
    valid_codes = [m.value for m in enum_cls]

    def convert(s: pd.Series) -> pd.Series:
        unknown = sorted(set(s.dropna().unique()) - set(valid_codes))
        if unknown:
            log.warning("%s: unknown codes %s set to NA", enum_cls.__name__, unknown)
        codes = s.where(s.isin(valid_codes))
        labels = codes.map(
            lambda v: enum_cls(int(v)).name if pd.notna(v) else None
        )
        return pd.Categorical(labels, categories=names, ordered=ordered)

    return convert


_to_practice_type = _enum_category(PracticeType)
_to_grade = _enum_category(Grade, ordered=True)


COLUMN_TYPES: dict[str, dict[str, ColumnConverter]] = {
    "fsrs_card": {
        "last_review": _epoch_ms_to_datetime,
        "interval": _ms_to_timedelta,
        "practice_type": _to_practice_type,
    },
    "review_history": {
        "timestamp": _epoch_ms_to_datetime,
        "duration": _ms_to_timedelta,
        "practice_type": _to_practice_type,
        "grade": _to_grade,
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
                log.debug("Converted %s.%s", table, col)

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
    log.info("Backup %s; user DB %s; kanji DB %s",
             _fmt(latest_backup), _fmt(user_mtime), _fmt(kanji_mtime))

    if prompt and not _ask_yes_no("Copy and open the databases?"):
        log.info("User declined; exiting without reading data.")
        print("Exiting without reading data.")
        return None

    tmp_dir = Path(tempfile.mkdtemp(prefix="kanji_dojo_"))
    log.debug("Temp directory: %s", tmp_dir)
    try:
        user_copy = _copy_db(USER_DB, tmp_dir)
        kanji_copy = _copy_db(KANJI_DB, tmp_dir)

        version = _schema_version(user_copy)
        if version != EXPECTED_USER_SCHEMA_VERSION:
            raise RuntimeError(
                f"user_data.sqlite schema version is {version}, but this loader "
                f"expects {EXPECTED_USER_SCHEMA_VERSION}. Review the schema changes "
                f"before updating EXPECTED_USER_SCHEMA_VERSION."
            )
        log.info("user_data.sqlite schema version %d verified", version)

        user_tables = _read_all_tables(user_copy)
        kanji_tables = _read_all_tables(kanji_copy)
        _apply_column_types(user_tables, kanji_tables)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # DataFrames live in memory
        log.debug("Removed temp directory")

    data = KanjiDojoData(
        user_db=_build_tables(KDUserData, user_tables),
        kanji_db=_build_tables(KDKanjiData, kanji_tables),
        user_db_mtime=user_mtime,
        kanji_db_mtime=kanji_mtime,
        latest_backup=latest_backup,
    )
    log.info("Loaded Kanji Dojo data into memory")
    return data


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    kd_data = load_kanji_dojo()
    if kd_data is None:
        sys.exit(0)
    print("loaded to `kd_data`")

    print("\nuser_data.sqlite (loaded to kd_data.user_db) tables:")
    _print_counts(kd_data.user_db)

    print("\nkanji_data.sqlite (loaded to kd_data.kanji_db) tables:")
    _print_counts(kd_data.kanji_db)