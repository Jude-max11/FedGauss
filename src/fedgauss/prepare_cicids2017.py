from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


DEFAULT_DROP_COLUMNS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Fwd Header Length.1",
}


def _canonical_column(name: object) -> str:
    return re.sub(r"\s+", " ", str(name).replace("\ufeff", "").strip())


def _canonical_label(value: object) -> str:
    label = unicodedata.normalize("NFKC", str(value)).strip()
    label = label.replace("\ufffd", "-").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", label)


def _task_labels(labels: pd.Series, task: str) -> pd.Series:
    normalized = labels.map(
        lambda value: "" if pd.isna(value) else _canonical_label(value)
    )
    if task == "binary":
        return normalized.map(lambda value: "BENIGN" if value.upper() == "BENIGN" else "ATTACK")
    return normalized


def _extract_if_needed(raw_path: Path, extraction_dir: Path) -> Path:
    if raw_path.is_dir():
        return raw_path
    if not raw_path.is_file() or raw_path.suffix.lower() != ".zip":
        raise FileNotFoundError(
            f"Expected an extracted CICIDS2017 directory or MachineLearningCSV.zip, got: {raw_path}"
        )
    extraction_dir.mkdir(parents=True, exist_ok=True)
    marker = extraction_dir / ".extracted"
    if not marker.exists():
        with zipfile.ZipFile(raw_path) as archive:
            archive.extractall(extraction_dir)
        marker.write_text(str(raw_path.resolve()), encoding="utf-8")
    return extraction_dir


def _discover_csvs(root: Path, excluded: Iterable[Path]) -> List[Path]:
    excluded_resolved = {path.resolve() for path in excluded}
    files = [
        path
        for path in root.rglob("*.csv")
        if path.resolve() not in excluded_resolved
        and not path.name.startswith("CICIDS2017_")
    ]
    if not files:
        raise FileNotFoundError(
            f"No CSV files found under {root}. Use the official MachineLearningCSV.zip contents."
        )
    return sorted(files)


def _read_header(path: Path) -> List[str]:
    header = pd.read_csv(path, nrows=0)
    return [_canonical_column(column) for column in header.columns]


def _find_label_column(columns: Iterable[str]) -> str:
    matches = [column for column in columns if column.lower() == "label"]
    if len(matches) != 1:
        raise ValueError(f"Expected one Label column, found: {matches}")
    return matches[0]


def _iter_chunks(path: Path, chunksize: int) -> Iterable[pd.DataFrame]:
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk.columns = [_canonical_column(column) for column in chunk.columns]
        yield chunk


def _count_labels(
    csv_files: List[Path],
    label_column: str,
    task: str,
    chunksize: int,
) -> Counter:
    counts: Counter = Counter()
    for path in csv_files:
        for chunk in _iter_chunks(path, chunksize):
            labels = _task_labels(chunk[label_column], task)
            labels = labels[labels.str.len() > 0]
            counts.update(labels.tolist())
    if not counts:
        raise ValueError("No valid CICIDS2017 labels were found.")
    return counts


def _test_targets(label_counts: Dict[str, int], test_size: float) -> Dict[str, int]:
    targets: Dict[str, int] = {}
    for label, count in label_counts.items():
        if count <= 1:
            targets[label] = 0
        else:
            targets[label] = max(1, min(count - 1, int(round(count * test_size))))
    return targets


def _coprime_multiplier(total: int, seed: int) -> int:
    if total <= 1:
        return 1
    candidate = max(1, 2 * seed + 1)
    while math.gcd(candidate, total) != 1:
        candidate += 2
    return candidate


def _label_offset(label: str, seed: int, total: int) -> int:
    if total <= 1:
        return 0
    digest = hashlib.sha256(f"{seed}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % total


def _stratified_test_mask(
    labels: pd.Series,
    seen: Dict[str, int],
    totals: Dict[str, int],
    targets: Dict[str, int],
    seed: int,
) -> np.ndarray:
    mask = np.zeros(len(labels), dtype=bool)
    label_array = labels.to_numpy()
    for label in pd.unique(labels):
        row_indices = np.flatnonzero(label_array == label)
        total = totals[str(label)]
        start = seen.get(str(label), 0)
        positions = start + np.arange(len(row_indices), dtype=np.int64)
        multiplier = _coprime_multiplier(total, seed)
        offset = _label_offset(str(label), seed, total)
        permuted = (multiplier * positions + offset) % max(total, 1)
        mask[row_indices] = permuted < targets[str(label)]
        seen[str(label)] = start + len(row_indices)
    return mask


def _clean_chunk(
    chunk: pd.DataFrame,
    label_column: str,
    feature_columns: List[str],
    task: str,
) -> pd.DataFrame:
    labels = _task_labels(chunk[label_column], task)
    valid = labels.str.len() > 0
    frame = chunk.loc[valid, feature_columns].copy()
    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame[label_column] = labels.loc[valid].to_numpy()
    return frame


def prepare_dataset(
    raw_path: Path,
    output_dir: Path,
    task: str,
    test_size: float,
    seed: int,
    chunksize: int,
    overwrite: bool,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "CICIDS2017_train.csv"
    test_path = output_dir / "CICIDS2017_test.csv"
    manifest_path = output_dir / "CICIDS2017_manifest.json"
    outputs = [train_path, test_path, manifest_path]
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError(
            "CICIDS2017 outputs already exist. Pass --overwrite to regenerate them."
        )

    extraction_dir = output_dir / "cicids2017_raw"
    source_root = _extract_if_needed(raw_path, extraction_dir)
    csv_files = _discover_csvs(source_root, outputs)

    reference_columns = _read_header(csv_files[0])
    label_column = _find_label_column(reference_columns)
    for path in csv_files[1:]:
        columns = _read_header(path)
        if columns != reference_columns:
            missing = sorted(set(reference_columns) - set(columns))
            extra = sorted(set(columns) - set(reference_columns))
            raise ValueError(
                f"Inconsistent CICIDS2017 columns in {path}; missing={missing}, extra={extra}"
            )

    drop_columns = sorted(column for column in DEFAULT_DROP_COLUMNS if column in reference_columns)
    feature_columns = [
        column
        for column in reference_columns
        if column != label_column and column not in DEFAULT_DROP_COLUMNS
    ]
    label_counts = dict(_count_labels(csv_files, label_column, task, chunksize))
    targets = _test_targets(label_counts, test_size)
    seen: Dict[str, int] = {}
    train_counts: Counter = Counter()
    test_counts: Counter = Counter()
    first_train = True
    first_test = True

    for path in csv_files:
        for chunk in _iter_chunks(path, chunksize):
            cleaned = _clean_chunk(chunk, label_column, feature_columns, task)
            labels = cleaned[label_column]
            test_mask = _stratified_test_mask(
                labels,
                seen,
                label_counts,
                targets,
                seed,
            )
            train_chunk = cleaned.loc[~test_mask]
            test_chunk = cleaned.loc[test_mask]
            if not train_chunk.empty:
                train_chunk.to_csv(
                    train_path,
                    mode="w" if first_train else "a",
                    header=first_train,
                    index=False,
                )
                train_counts.update(train_chunk[label_column].tolist())
                first_train = False
            if not test_chunk.empty:
                test_chunk.to_csv(
                    test_path,
                    mode="w" if first_test else "a",
                    header=first_test,
                    index=False,
                )
                test_counts.update(test_chunk[label_column].tolist())
                first_test = False

    if first_train or first_test:
        raise ValueError("The prepared train or test split is empty.")

    manifest = {
        "dataset": "CICIDS2017",
        "task": task,
        "seed": seed,
        "test_size": test_size,
        "source_root": str(source_root.resolve()),
        "source_files": [str(path.resolve()) for path in csv_files],
        "label_column": label_column,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "dropped_columns": drop_columns,
        "raw_label_counts": label_counts,
        "train_label_counts": dict(train_counts),
        "test_label_counts": dict(test_counts),
        "train_rows": int(sum(train_counts.values())),
        "test_rows": int(sum(test_counts.values())),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return manifest


def validate_dataset(output_dir: Path, chunksize: int = 100_000) -> Dict:
    train_path = output_dir / "CICIDS2017_train.csv"
    test_path = output_dir / "CICIDS2017_test.csv"
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing prepared dataset file: {path}")

    train_columns = _read_header(train_path)
    test_columns = _read_header(test_path)
    if train_columns != test_columns:
        raise ValueError("CICIDS2017 train and test columns do not match.")
    label_column = _find_label_column(train_columns)

    summary = {"columns": len(train_columns), "label_column": label_column}
    for split, path in (("train", train_path), ("test", test_path)):
        counts: Counter = Counter()
        rows = 0
        for chunk in _iter_chunks(path, chunksize):
            rows += len(chunk)
            counts.update(chunk[label_column].map(_canonical_label).tolist())
        if rows == 0:
            raise ValueError(f"CICIDS2017 {split} split is empty.")
        summary[f"{split}_rows"] = rows
        summary[f"{split}_label_counts"] = dict(counts)

    train_labels = set(summary["train_label_counts"])
    test_labels = set(summary["test_label_counts"])
    missing_in_test = sorted(train_labels - test_labels)
    if missing_in_test:
        summary["warning"] = f"Labels absent from test split: {missing_in_test}"
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the official CICIDS2017 MachineLearningCSV files."
    )
    parser.add_argument(
        "--raw",
        help="Path to MachineLearningCSV.zip or its extracted directory.",
    )
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing CICIDS2017_train.csv and CICIDS2017_test.csv.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.validate_only:
        summary = validate_dataset(output_dir, args.chunksize)
    else:
        if not args.raw:
            parser.error("--raw is required unless --validate-only is used.")
        if not 0.0 < args.test_size < 1.0:
            parser.error("--test-size must be between 0 and 1.")
        summary = prepare_dataset(
            raw_path=Path(args.raw),
            output_dir=output_dir,
            task=args.task,
            test_size=args.test_size,
            seed=args.seed,
            chunksize=args.chunksize,
            overwrite=args.overwrite,
        )

    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
