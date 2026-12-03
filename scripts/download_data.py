"""Download the BBC full-text dataset (Greene & Cunningham, 2006) into data/.

The articles are copyright the BBC and are distributed by University College
Dublin for research use, so they are not committed to this repository.
"""

from pathlib import Path
from urllib.request import urlretrieve

from bbc_nlp.data import DATASET_URL

target = Path(__file__).resolve().parents[1] / "data" / "bbc-fulltext.zip"
target.parent.mkdir(exist_ok=True)
if target.exists():
    print(f"Already downloaded: {target}")
else:
    print(f"Downloading {DATASET_URL} ...")
    urlretrieve(DATASET_URL, target)
    print(f"Saved to {target}")
