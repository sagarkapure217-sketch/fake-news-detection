"""
data/load_dataset.py
====================
Standalone utility to download / inspect the Fake & Real News dataset.

Usage
-----
    python data/load_dataset.py

This script is NOT required by the training pipeline (train.py handles
downloading automatically). Use it to inspect the raw CSV files.
"""

import os
import sys
import urllib.request

import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FAKE_CSV = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV = os.path.join(DATA_DIR, "True.csv")

# ── Public mirrors ────────────────────────────────────────────────────────────
MIRRORS = {
    FAKE_CSV: "https://github.com/lutzhamel/fake-news/raw/master/data/Fake.csv",
    TRUE_CSV: "https://github.com/lutzhamel/fake-news/raw/master/data/True.csv",
}


def download_dataset() -> bool:
    """
    Download Fake.csv and True.csv if not already present.

    Returns
    -------
    bool
        True if both files are available (downloaded or pre-existing).
    """
    all_ok = True
    for local_path, url in MIRRORS.items():
        fname = os.path.basename(local_path)
        if os.path.exists(local_path):
            print(f"  ✔  {fname} already exists — skipping download.")
            continue
        print(f"  ↓  Downloading {fname} …")
        try:
            urllib.request.urlretrieve(url, local_path)
            size_mb = os.path.getsize(local_path) / (1024 * 1024)
            print(f"  ✔  {fname} saved  ({size_mb:.1f} MB)")
        except Exception as exc:
            print(f"  ✘  Failed to download {fname}: {exc}")
            all_ok = False
    return all_ok


def load_and_summarise() -> None:
    """Load both CSVs and print a summary of the dataset."""
    if not os.path.exists(FAKE_CSV) or not os.path.exists(TRUE_CSV):
        print("  Dataset not found. Run download_dataset() first.")
        return

    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    print("\n" + "═" * 50)
    print("  DATASET SUMMARY")
    print("═" * 50)

    print(f"\n  📰 Fake.csv  →  {len(fake_df):,} articles")
    print(f"     Columns : {list(fake_df.columns)}")
    print(f"     Subjects: {fake_df.get('subject', pd.Series()).unique().tolist()[:5]}")

    print(f"\n  📰 True.csv  →  {len(true_df):,} articles")
    print(f"     Columns : {list(true_df.columns)}")
    print(f"     Subjects: {true_df.get('subject', pd.Series()).unique().tolist()[:5]}")

    total = len(fake_df) + len(true_df)
    print(f"\n  Total articles : {total:,}")
    print(f"  Fake / Real    : {len(fake_df):,} / {len(true_df):,}")
    print(f"  Class balance  : {len(fake_df)/total*100:.1f}% Fake  |  "
          f"{len(true_df)/total*100:.1f}% Real")

    print("\n  Sample FAKE article:")
    print(f"  {fake_df['text'].iloc[0][:200]} …")
    print("\n  Sample REAL article:")
    print(f"  {true_df['text'].iloc[0][:200]} …")
    print("═" * 50 + "\n")


if __name__ == "__main__":
    print("\n" + "═" * 50)
    print("  FAKE NEWS DATASET LOADER")
    print("═" * 50)
    ok = download_dataset()
    if ok:
        load_and_summarise()
    else:
        print(
            "\n  Some files could not be downloaded automatically.\n"
            "  Please download manually from:\n"
            "  https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset\n"
            "  and place Fake.csv + True.csv in the  data/  folder.\n"
        )
        sys.exit(1)
