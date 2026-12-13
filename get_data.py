"""Download the public dataset used by this project (not stored in the repository)."""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/insuranceData/dataCar.csv"
OUT = Path(__file__).parent / "data" / "dataCar.csv"

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    urlretrieve(URL, OUT)
    print("Saved", OUT)
