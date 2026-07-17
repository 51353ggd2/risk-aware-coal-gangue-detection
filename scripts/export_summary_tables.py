from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Export manuscript-ready compact tables to Excel.")
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--output", default="tables.xlsx", type=Path)
    args = parser.parse_args()
    files = sorted(args.results.glob("*.csv"))
    with pd.ExcelWriter(args.output) as writer:
        for path in files:
            sheet = path.stem[:31]
            pd.read_csv(path).to_excel(writer, sheet_name=sheet, index=False)


if __name__ == "__main__":
    main()
