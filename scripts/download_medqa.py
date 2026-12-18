"""Download the official MedQA (USMLE, 5 options) splits into data/medqa_raw/{train,val,test}.jsonl.

Source: the parquet files of the Hugging Face dataset `bigbio/med_qa`, config `med_qa_en_source`, on the
`main` branch (no dataset loading script, no trust_remote_code). The HF split `validation` is saved as
`val.jsonl`. Every row is validated with `harness_lm.data.parse_medqa_row`, the three splits are checked for
shared questions, and files are written atomically. Existing files are skipped unless `--force` is given
(note: `val.jsonl` is committed). Set HARNESS_LM_ROOT to write into another root.

Usage:
    python scripts/download_medqa.py [--splits train val test] [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Mapping

from harness_lm.config import MEDQA_HF_CONFIG, MEDQA_HF_REPO, MEDQA_HF_SPLITS, SPLITS, Paths
from harness_lm.data import DataError, load_medqa_split, parse_medqa_row, question_key, write_jsonl

FetchSplit = Callable[[str], Iterable[Mapping]]


def parquet_filename(hf_split: str) -> str:
    """Repo-relative parquet file of one HF split, e.g. `med_qa_en_source/validation-00000-of-00001.parquet`."""
    return f"{MEDQA_HF_CONFIG}/{hf_split}-00000-of-00001.parquet"


def fetch_split_from_hub(hf_split: str) -> list[dict]:
    """Download one split's parquet file from the HF Hub (cached) and return its rows as dicts."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(
        repo_id=MEDQA_HF_REPO, filename=parquet_filename(hf_split), repo_type="dataset", revision="main"
    )
    return pd.read_parquet(local).to_dict(orient="records")


def convert_row(row: Mapping) -> dict:
    """Map a parquet row to the context/03 section 1 schema (options: numpy array of dicts -> list of dicts)."""
    options = row.get("options")
    if options is None:
        raise DataError("missing options")
    if isinstance(options, Mapping):
        options = [{"key": k, "value": v} for k, v in options.items()]
    converted_options = []
    for opt in list(options):
        if not isinstance(opt, Mapping):
            raise DataError(f"option {opt!r} is not a {{'key', 'value'}} object")
        converted_options.append({"key": str(opt.get("key")), "value": str(opt.get("value"))})
    meta = row.get("meta_info")
    return {
        "meta_info": "" if meta is None else str(meta),
        "question": row.get("question"),
        "answer_idx": row.get("answer_idx"),
        "answer": row.get("answer"),
        "options": converted_options,
    }


def prepare_split(split: str, raw_rows: Iterable[Mapping]) -> list[dict]:
    """Convert and validate every row of a split; raises `DataError` naming the split and 1-based row."""
    rows: list[dict] = []
    for i, raw in enumerate(raw_rows, start=1):
        where = f"{split}:{i}"
        try:
            row = convert_row(raw)
        except DataError as exc:
            raise DataError(f"{where}: {exc}") from exc
        parse_medqa_row(row, where=where)
        rows.append(row)
    if not rows:
        raise DataError(f"{split}: no rows")
    return rows


def _summary(split: str, rows: list[dict]) -> str:
    letters = Counter(r["answer_idx"] for r in rows)
    dist = " ".join(f"{k}={letters[k]} ({letters[k] / len(rows):.1%})" for k in sorted(letters))
    meta = Counter(r["meta_info"] for r in rows)
    return f"  {split:<5} {len(rows):>6} rows | answer letters: {dist} | meta_info: {dict(sorted(meta.items()))}"


def main(argv: list[str] | None = None, fetch_split: FetchSplit | None = None) -> int:
    """Download, validate and write the requested MedQA splits; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS), help="splits to fetch")
    parser.add_argument("--force", action="store_true", help="overwrite existing files (val.jsonl is committed)")
    args = parser.parse_args(argv)

    fetch = fetch_split or fetch_split_from_hub
    paths = Paths()
    splits = list(dict.fromkeys(args.splits))
    todo = []
    for split in splits:
        target = paths.medqa_split(split)
        if target.exists() and not args.force:
            print(f"[skip] {target} exists (use --force to overwrite)")
        else:
            todo.append(split)
    if not todo:
        print("Nothing to do.")
        return 0

    print(f"Fetching {MEDQA_HF_REPO} / {MEDQA_HF_CONFIG}: {', '.join(todo)}")
    prepared: dict[str, list[dict]] = {}
    try:
        for split in todo:
            prepared[split] = prepare_split(split, fetch(MEDQA_HF_SPLITS[split]))
    except Exception as exc:  # any failure aborts before a file is written
        print(f"ERROR: could not fetch/validate MedQA split {split!r}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    # The official splits share no questions; refuse to write anything if the source says otherwise.
    # Splits already on disk (e.g. the committed val.jsonl) are compared against the fetched ones too.
    keys = {s: {question_key(r["question"]) for r in rows} for s, rows in prepared.items()}
    for split in SPLITS:
        existing = paths.medqa_split(split)
        if split not in keys and existing.is_file():
            try:
                keys[split] = {question_key(ex.question) for ex in load_medqa_split(split, paths=paths)}
            except (DataError, ValueError, OSError) as exc:
                print(f"ERROR: existing {existing} is unreadable ({exc}); nothing written.", file=sys.stderr)
                return 1
    names = list(keys)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = len(keys[a] & keys[b])
            if overlap:
                print(f"ERROR: {overlap} question(s) shared between {a} and {b}; nothing written.", file=sys.stderr)
                return 1

    try:
        for split, rows in prepared.items():
            target = paths.medqa_split(split)
            n = write_jsonl(target, rows)
            print(f"[ok] wrote {n} rows to {target}")
    except OSError as exc:
        print(f"ERROR: writing {split} failed: {exc}", file=sys.stderr)
        return 1

    print("Summary:")
    for split, rows in prepared.items():
        print(_summary(split, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
