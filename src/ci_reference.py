"""Extract archived five-seed predictions from the four extension directories."""
import sys
from pathlib import Path
import numpy as np
from .walk_forward import SEEDS, YEARS
from .extension import ASSETS


def extract(root):
    Path("reference").mkdir(exist_ok=True)
    for symbol in ASSETS:
        for year in YEARS:
            with np.load(root/symbol/"results"/str(year)/"predictions.npz") as z:
                values = np.median([z[f"hard_{seed}"] for seed in SEEDS],axis=0)
                np.savez_compressed(f"reference/{symbol}-{year}.npz", dates=z["dates"], prices=values)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
