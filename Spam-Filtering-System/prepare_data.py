from pathlib import Path
import tarfile
from urllib.request import urlretrieve

# Locate our project folder
BASE_DIR = Path(__file__).resolve().parent

# Create a folder for raw datasets
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Dataset download links
archives = {
    "20030228_easy_ham.tar.bz2":
    "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",

    "20030228_spam.tar.bz2":
    "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2"
}

# Download and extract datasets
for filename, url in archives.items():

    archive_path = RAW_DIR / filename

    # Download the archive
    if not archive_path.exists():
        print(f"Downloading {filename}...")
        urlretrieve(url, archive_path)
    else:
        print(f"{filename} already downloaded.")

    # Extract the archive
    print(f"Extracting {filename}...")

    with tarfile.open(archive_path, "r:bz2") as archive:
        archive.extractall(RAW_DIR, filter="data")

    print("Extraction completed!")

print("\nAll datasets downloaded and extracted!")