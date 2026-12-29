"""Download public dark pattern datasets for the Deep Learning classifier.

Datasets:
1. Mathur et al. (2019), "Dark Patterns at Scale" (Princeton):
   https://github.com/aruneshmathur/dark-patterns
2. Yada et al. (2022), "ec-darkpattern" (Yamanalab):
   https://github.com/yamanalab/ec-darkpattern
"""

from pathlib import Path
import urllib.error
import urllib.request

RAW_DIR = Path(__file__).parent / "data" / "raw"

DATASETS = {
    "dark-patterns.csv": (
        "https://raw.githubusercontent.com/aruneshmathur/dark-patterns/"
        "master/data/final-dark-patterns/dark-patterns.csv"
    ),
    "ec-darkpattern.tsv": (
        "https://raw.githubusercontent.com/yamanalab/ec-darkpattern/"
        "master/dataset/dataset.tsv"
    ),
}


def download_file(filename: str, url: str) -> bool:
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] Already exists: {dest}")
        return True

    print(f"[DOWN] {filename} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "DarkPatternDetector-CollegeProject/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"[OK]   Saved {filename} ({len(data) / 1024:.1f} KB)")
        return True
    except urllib.error.URLError as exc:
        print(f"[FAIL] {filename}: {exc}")
        return False


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results = [download_file(name, url) for name, url in DATASETS.items()]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
