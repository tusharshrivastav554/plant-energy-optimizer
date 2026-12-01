"""
data/download.py — Dataset acquisition helpers

Run from the project root:
    python src/data/download.py --dataset steel
    python src/data/download.py --dataset te
"""
import argparse
import sys
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"


def download_steel():
    """Download UCI Steel Industry Energy dataset (id=851)."""
    try:
        from ucimlrepo import fetch_ucirepo
        print("Fetching Steel Industry Energy dataset via ucimlrepo...")
        dataset = fetch_ucirepo(id=851)
        df = dataset.data.original
        out_path = RAW_DIR / "steel_energy_raw.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows → {out_path}")
        print("\nColumns:", list(df.columns))
    except ImportError:
        print("ucimlrepo not installed. Run:  pip install ucimlrepo")
        sys.exit(1)
    except Exception as e:
        print(f"Download failed: {e}")
        print("\nManual download:")
        print("  https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption")
        print(f"  Place the CSV at: {RAW_DIR / 'steel_energy_raw.csv'}")
        sys.exit(1)


def download_te():
    """Print the steps for preparing the Rieth forecast data."""
    te_dir = RAW_DIR / "te"
    te_dir.mkdir(parents=True, exist_ok=True)

    print("Download the two fault-free files from Harvard Dataverse:")
    print("  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1")
    print("  TEP_FaultFree_Training.RData")
    print("  TEP_FaultFree_Testing.RData")
    print(f"Save them to {te_dir}, then run:")
    print("  python -m src.data.convert_te_rdata")
    print("The What-If Advisor and Optimizer use separate generated runs. See the README quick start.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["steel", "te"], required=True)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.dataset == "steel":
        download_steel()
    elif args.dataset == "te":
        download_te()
