"""List publicly visible BFMD Google Drive folder entries without credentials."""

import argparse
import json
import re

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder_id")
    args = parser.parse_args()
    response = requests.get(f"https://drive.google.com/drive/folders/{args.folder_id}", timeout=30)
    response.raise_for_status()
    entries = re.findall(r'data-id="([^"]+)"[^>]*data-tooltip="([^"]+)"', response.text)
    print(json.dumps({"folder_id": args.folder_id, "entries": entries}, indent=2))


if __name__ == "__main__":
    main()
