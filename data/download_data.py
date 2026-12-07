
from pathlib import Path
from urllib.request import urlretrieve

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://huggingface.co/datasets/mabilton/fremtpl2/resolve/main/"

FILES = [
    "freMTPL2freq.csv",
    "freMTPL2sev.csv"]

for file in FILES:
    destination = DATA_DIR / file
    if destination.exists():
        print("File already exists:", destination)
        continue
    url = BASE_URL + file
    print("Downloading", url, "to", destination)
    urlretrieve(url, destination)
    print(f"file {file} successfully downloaded to {destination}")

print("All files downloaded successfully.")