"""Build the MedQA retriever fine-tuning data from the official TRAIN split only.

Reads data/medqa_raw/train.jsonl, splits it deterministically by question hash (90% retriever train / 10%
retriever val for checkpoint selection, `harness_lm.data.hash_split`, salt "harness-lm") and writes
data/medqa_retriever_{train,val}.jsonl with records `{"query", "positive", "negatives", "qkey"}` plus
data/medqa_retriever_manifest.json (context/03 section 2). The official val and test splits are never read
into the output; they are only used to prove that no retriever question overlaps them. Any overlap -> exit 1
and nothing is written.

Usage:
    python scripts/preprocess_medqa.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import contextlib
import hashlib
import json
import os
import tempfile

from harness_lm.config import Paths
from harness_lm.data import (
    DataError,
    LeakageError,
    assert_disjoint,
    hash_split,
    load_medqa_split,
    make_retriever_examples,
    write_jsonl,
)

SOURCE_SPLIT = "train"
HOLDOUT_FRACTION = 0.1
SALT = "harness-lm"
SEED = 42
NUM_NEGATIVES = 3
MANIFEST_NAME = "medqa_retriever_manifest.json"


def manifest_path(paths: Paths) -> Path:
    """Location of the retriever manifest."""
    return paths.retriever_manifest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def main(argv: list[str] | None = None) -> int:
    """Build retriever train/val files and the manifest; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.parse_args(argv)
    paths = Paths()

    try:
        train = load_medqa_split(SOURCE_SPLIT, paths)
    except (FileNotFoundError, DataError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    retr_train, retr_val = hash_split(train, HOLDOUT_FRACTION, salt=SALT)
    print(f"Loaded {len(train)} train questions -> retriever train {len(retr_train)} / val {len(retr_val)}")

    # Leakage check against the official evaluation splits (null = split file not present).
    overlaps: dict[str, int | None] = {}
    for split in ("val", "test"):
        try:
            official = load_medqa_split(split, paths)
        except FileNotFoundError:
            print(f"WARNING: official {split} split not found; overlap_with_official_{split} recorded as null.")
            overlaps[split] = None
            continue
        except DataError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        try:
            assert_disjoint(train, official, corpus_name="retriever data (train)", eval_name=f"official {split}")
            overlaps[split] = 0
        except LeakageError as exc:
            overlap = len({ex.key for ex in train} & {ex.key for ex in official})
            overlaps[split] = overlap
            print(f"ERROR: {exc}", file=sys.stderr)
    if any(v for v in overlaps.values()):
        print(f"ERROR: retriever data overlaps official splits {overlaps}; nothing written.", file=sys.stderr)
        return 1
    try:
        assert_disjoint(retr_train, retr_val, corpus_name="retriever train", eval_name="retriever val")
    except LeakageError as exc:  # impossible by construction of hash_split; guard anyway
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    train_path, val_path = paths.retriever_split("train"), paths.retriever_split("val")
    n_train = write_jsonl(train_path, make_retriever_examples(retr_train, num_negatives=NUM_NEGATIVES, seed=SEED))
    n_val = write_jsonl(val_path, make_retriever_examples(retr_val, num_negatives=NUM_NEGATIVES, seed=SEED))
    manifest = {
        "source_split": SOURCE_SPLIT,
        "holdout_fraction": HOLDOUT_FRACTION,
        "salt": SALT,
        "seed": SEED,
        "num_negatives": NUM_NEGATIVES,
        "train": n_train,
        "val": n_val,
        "overlap_with_official_val": overlaps["val"],
        "overlap_with_official_test": overlaps["test"],
        "sha256": {
            "source": _sha256(paths.medqa_split(SOURCE_SPLIT)),
            "train": _sha256(train_path),
            "val": _sha256(val_path),
        },
    }
    out = manifest_path(paths)
    _write_json_atomic(out, manifest)
    print(f"[ok] {train_path} ({n_train}), {val_path} ({n_val}), manifest {out}")
    print(f"Overlap with official val/test: {overlaps['val']} / {overlaps['test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
