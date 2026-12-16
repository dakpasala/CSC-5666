"""Downloads the official ATUS data files and records each one, with a checksum, in data/raw/manifest.csv.

If the BLS site blocks the download, put the files in data/raw/<year>/ yourself and run it with --register.

Usage:
    python scripts/download_atus.py --years 2022 2023
    python scripts/download_atus.py --years 2022 --register   # checksum user-provided files instead
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.download import DEFAULT_KINDS, FILE_PATTERNS, download_year, register_existing  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023])
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--kinds", nargs="+", default=DEFAULT_KINDS, choices=sorted(FILE_PATTERNS))
    ap.add_argument("--register", action="store_true", help="checksum existing files, no download")
    args = ap.parse_args()

    for year in args.years:
        if args.register:
            register_existing(args.raw_dir, year)
        else:
            download_year(year, args.raw_dir, args.kinds)


if __name__ == "__main__":
    main()
