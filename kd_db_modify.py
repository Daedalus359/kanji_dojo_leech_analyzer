#!/usr/bin/env python3

"""
Command-line structure

Every call has the same shape: global options first, then one or more operations separated by --then. The parser's error prefix is kd_user_db_edit.py, so that is probably the name you intend to run it under.
Global option   Required    Purpose
--input-db PATH Yes Source database. Pass current to snapshot the live Kanji Dojo database.
--output-db PATH    Yes New file to write. It must not already exist.
--dry-run   No  Runs everything inside a transaction, then rolls it back. No output file is written.
Operations
Operation   Arguments   Effect
vocab delete    --ids N [N ...] Deletes vocab entries and their review history and FSRS cards.
vocab set_kanji_reading --id N --value TEXT Sets the kanji reading on one vocab entry. The value must not be blank.
vocab clear_kanji_reading   --ids N [N ...] Sets the kanji reading to NULL on the given entries.
vocab deck move --ids ... --to_deck N   Moves vocab entries to another vocab deck. Review state is kept.
vocab suspend_and_move  --ids ... --to_deck N   Deletes review history and FSRS cards for the entries, then moves them to the target deck.
vocab purge_orphans none    Removes vocab review and FSRS rows whose entry no longer exists.
character delete    --chars C [C ...]   Removes the characters from all letter decks and deletes their review history and FSRS cards.
character deck move --chars ... --to_deck N Moves each character's deck membership to the target deck. Review state is kept.
character purge_orphans none    Removes character review and FSRS rows for characters that belong to no deck.

IDs must be positive integers. Duplicate IDs and characters are removed while keeping their original order. Each character must be a single Unicode code point, and it is normalized to NFC before use.
"""

"""
Example calls:

Preview a deletion with no output written:
python3  kd_user_db_edit.py --input-db current --output-db /tmp/preview.sqlite 
    --dry-run vocab delete --ids 101 102 103

Apply several operations in one batch. Either all of them commit or none do:
python3  kd_user_db_edit.py --input-db current --output-db /tmp/edit_01.sqlite 
    vocab deck move --ids 12 13 --to_deck 4 
    --then vocab set_kanji_reading --id 12 --value "にほん" 
    --then character deck move --chars 日 本 --to_deck 2

Remove orphaned state after deletions:
python3  kd_user_db_edit.py --input-db current --output-db ./2026_12_05_user_data_cleaned.sqlite 
    vocab purge_orphans --then character purge_orphans
"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from kd_user_db_core import EditError, run_batch
from kd_vocab_ops import build_vocab_operation
from kd_character_ops import build_character_operation


SEPARATOR = "--then"
CURRENT = "current"


class _Parser(argparse.ArgumentParser):
    """Raise EditError instead of printing usage and exiting."""

    def error(self, message: str) -> None:
        raise EditError(message)


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def single_char(value: str) -> str:
    """Normalize to NFC and require exactly one Unicode code point."""
    normalized = unicodedata.normalize("NFC", value)
    if len(normalized) != 1:
        raise argparse.ArgumentTypeError(
            f"must be a single character, got {value!r}"
        )
    return normalized


def non_empty_text(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _ids(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ids", nargs="+", type=positive_int, required=True)


def _to_deck(p: argparse.ArgumentParser) -> None:
    p.add_argument("--to_deck", type=positive_int, required=True)


def _chars(p: argparse.ArgumentParser) -> None:
    p.add_argument("--chars", nargs="+", type=single_char, required=True)


# Each operation name maps to the function that declares its arguments.
OPERATION_SPECS: dict[str, Callable[[argparse.ArgumentParser], None]] = {
    "vocab delete": _ids,
    "vocab set_kanji_reading": lambda p: (
        p.add_argument("--id", type=positive_int, required=True),
        p.add_argument("--value", type=non_empty_text, required=True),
    ),
    "vocab clear_kanji_reading": _ids,
    "vocab deck move": lambda p: (_ids(p), _to_deck(p)),
    "vocab suspend_and_move": lambda p: (_ids(p), _to_deck(p)),
    "vocab purge_orphans": lambda p: None,
    "character delete": _chars,
    "character deck move": lambda p: (_chars(p), _to_deck(p)),
    "character purge_orphans": lambda p: None,
}


@dataclass(frozen=True)
class ParsedOperation:
    label: str
    args: argparse.Namespace


@dataclass(frozen=True)
class Batch:
    input_db: str
    output_db: Path
    dry_run: bool
    operations: tuple[ParsedOperation, ...]


def _split_segments(argv: list[str]) -> list[list[str]]:
    segments: list[list[str]] = [[]]
    for token in argv:
        if token == SEPARATOR:
            segments.append([])
        else:
            segments[-1].append(token)
    return segments

def _split_label(tokens: list[str]) -> tuple[str, list[str]]:
    for width in (3, 2):
        label = " ".join(tokens[:width])
        if len(tokens) >= width and label in OPERATION_SPECS:
            return label, tokens[width:]
    raise EditError(f"unknown operation: {' '.join(tokens[:3])!r}")


def _parse_operation(tokens: list[str]) -> ParsedOperation:
    label, rest = _split_label(tokens)
    parser = _Parser(prog=label, add_help=False, allow_abbrev=False)
    OPERATION_SPECS[label](parser)
    args = parser.parse_args(rest)
     # Deduplicate IDs and characters while preserving order.
    if hasattr(args, "ids"):
        args.ids = list(dict.fromkeys(args.ids))
    if hasattr(args, "chars"):
        args.chars = list(dict.fromkeys(args.chars))
    return ParsedOperation(label=label, args=args)


def _check_paths(input_db: str, output_db: Path) -> None:
    """Fail before any file is created if the paths are unusable."""
    if output_db.expanduser().resolve().exists():
        raise EditError(f"output path already exists: {output_db}")

    if input_db.lower() != CURRENT:
        try:
            source = Path(input_db).expanduser().resolve(strict=True)
        except FileNotFoundError as exc:
            raise EditError(f"input database not found: {input_db}") from exc
        if source == output_db.expanduser().resolve():
            raise EditError("input and output database paths must be different")


def parse_batch(argv: list[str]) -> Batch:
    segments = _split_segments(argv)

    global_parser = _Parser(prog="kd_db_modify.py", add_help=False,
                            allow_abbrev=False)
    global_parser.add_argument("--input-db", required=True)
    global_parser.add_argument("--output-db", required=True, type=Path)
    global_parser.add_argument("--dry-run", action="store_true")

    # Tokens left over after the global options belong to the first operation.
    globals_ns, first_tokens = global_parser.parse_known_args(segments[0])

    raw_operations = [first_tokens] + segments[1:]
    if any(not tokens for tokens in raw_operations):
        raise EditError(f"empty operation next to {SEPARATOR!r}")
    if not raw_operations or not any(raw_operations):
        raise EditError("at least one operation is required")

    operations = tuple(_parse_operation(tokens) for tokens in raw_operations)
    _check_paths(globals_ns.input_db, globals_ns.output_db)

    return Batch(
        input_db=globals_ns.input_db,
        output_db=globals_ns.output_db,
        dry_run=globals_ns.dry_run,
        operations=operations,
    )


def build_operation(op: ParsedOperation):
    """Map each parsed operation to its implementation."""
    for builder in (build_vocab_operation, build_character_operation):
        step = builder(op.label, op.args)
        if step is not None:
            return step
    raise EditError(f"operation not implemented yet: {op.label}")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    try:
        batch = parse_batch(argv)
        steps = [(op.label, build_operation(op)) for op in batch.operations]
        run_batch(batch.input_db, batch.output_db, steps, dry_run=batch.dry_run)
    except EditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()