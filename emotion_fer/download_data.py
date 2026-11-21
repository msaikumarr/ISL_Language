"""Fetch the two label files. FER+ is public; FER2013 needs a Kaggle login."""
import sys, urllib.request
from config import DATA_DIR, FER2013_CSV, FERPLUS_CSV, FERPLUS_URL


def get_ferplus():
    if FERPLUS_CSV.exists():
        print("FER+ labels already present:", FERPLUS_CSV); return
    print("Downloading FER+ labels ...")
    urllib.request.urlretrieve(FERPLUS_URL, FERPLUS_CSV)
    print("saved", FERPLUS_CSV)


def get_fer2013():
    if FER2013_CSV.exists():
        print("FER2013 already present:", FER2013_CSV); return
    try:
        import kaggle  # needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY
        kaggle.api.authenticate()
        print("Downloading deadskull7/fer2013 from Kaggle ...")
        kaggle.api.dataset_download_files("deadskull7/fer2013", path=str(DATA_DIR), unzip=True)
    except Exception as e:
        print(f"\nCould not download from Kaggle ({type(e).__name__}: {e}).\n"
              "Manual option: open https://www.kaggle.com/datasets/deadskull7/fer2013,\n"
              f"download it and place fer2013.csv at:\n  {FER2013_CSV}")
        sys.exit(1)
    if not FER2013_CSV.exists():
        print("Download finished but fer2013.csv not found in", DATA_DIR); sys.exit(1)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    get_ferplus()
    get_fer2013()
    print("Data ready.")
