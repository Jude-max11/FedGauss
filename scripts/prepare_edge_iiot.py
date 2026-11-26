"""Build the Edge-IIoTset train and test CSVs used by the released configs.

Input is the ML-prepared CSV released with Edge-IIoTset
(``ML-EdgeIIoT-dataset.csv``). The raw string columns are dropped, the binary
label column is kept, and the rows are split into train and test with a fixed
seed so that the pipeline can be rerun from the public file.

Usage:
    python scripts/prepare_edge_iiot.py --input data/EdgeIIoT_ml.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_STRING_COLUMNS = (
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "http.file_data",
    "tcp.options",
    "tcp.payload",
    "Attack_type",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/EdgeIIoT_ml.csv")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--label-col", default="Attack_label")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    frame = pd.read_csv(args.input, low_memory=False)
    dropped = [column for column in RAW_STRING_COLUMNS if column in frame.columns]
    frame = frame.drop(columns=dropped)
    # The remaining columns hold numbers and free text (hostnames, URIs, hex
    # payloads). Keep the numeric value and map the rest to zero, which is how
    # the released feature files were built.
    frame = frame.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if args.label_col not in frame.columns:
        raise SystemExit(
            f"label column {args.label_col!r} not found in {args.input}; "
            f"columns are {list(frame.columns)}"
        )

    train, test = train_test_split(
        frame,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "EdgeIIoT_train.csv", index=False)
    test.to_csv(out_dir / "EdgeIIoT_test.csv", index=False)
    print(f"dropped columns: {dropped}")
    print(f"train rows: {len(train)}  test rows: {len(test)}  columns: {frame.shape[1]}")


if __name__ == "__main__":
    main()
