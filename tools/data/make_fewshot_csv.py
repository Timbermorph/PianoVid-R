#!/usr/bin/env python3
"""Index files for few-shot adaptation to PianoVAM.

    python tools/data/make_fewshot_csv.py --root dataset/pianovam --k 1 3 10 30

For each k, the training rows are the chunks of the first k recordings in
`fewshot_recordings.json` (nested subsets of the PianoVAM training split), repeated in
index order until there are 4,000 rows, so every adaptation set gets the same number of
updates per epoch. The same chunks form the validation split, on which the decoding
thresholds are selected; the test split is the official PianoVAM test split.
Writes <root>/fewshot_k<k>.csv.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="PianoVAM directory with dataset_multitask.csv")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 10, 30])
    parser.add_argument("--train-rows", type=int, default=4000)
    args = parser.parse_args()

    root = Path(args.root)
    table = pd.read_csv(root / "dataset_multitask.csv")
    recordings = json.loads((HERE / "fewshot_recordings.json").read_text())["recordings"]
    for k in args.k:
        chosen = recordings[str(k)]
        adapt = table[(table["split"] == "train") & table["record_time"].isin(chosen)]
        repeats = args.train_rows // len(adapt) + 1
        train = pd.concat([adapt] * repeats).iloc[: args.train_rows]
        val = adapt.assign(split="val")
        test = table[table["split"] == "test"]
        out = root / f"fewshot_k{k}.csv"
        pd.concat([train, val, test]).to_csv(out, index=False)
        print(f"k={k}: {len(chosen)} recordings, {len(adapt)} chunks -> {out}")


if __name__ == "__main__":
    main()
