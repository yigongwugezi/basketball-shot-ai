"""Resume the author's public Anti-UAV410 ZIP with verified byte ranges."""

import datetime as dt
import hashlib
import re
import time
from pathlib import Path

import bs4
import requests


FILE_ID = "1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR"
OUT = Path(r"local/data/public_data/Anti-UAV410.zip")
TOTAL = 9_361_681_896
CUTOFF = dt.datetime(2026, 9, 23, 5, 47, 49, tzinfo=dt.timezone.utc)


def fresh_url(session):
    response = session.get(f"https://drive.google.com/uc?export=download&id={FILE_ID}", timeout=30)
    response.raise_for_status()
    form = bs4.BeautifulSoup(response.text, "html.parser").find("form")
    if form is None:
        raise RuntimeError("Google Drive download confirmation missing")
    params = {element.get("name"): element.get("value") for element in form.find_all("input") if element.get("name")}
    return form.get("action"), params


def main():
    session = requests.Session()
    failures = 0
    while dt.datetime.now(dt.timezone.utc) < CUTOFF:
        offset = OUT.stat().st_size if OUT.exists() else 0
        if offset == TOTAL:
            break
        if offset > TOTAL:
            raise RuntimeError(f"Oversized partial download: {offset}")
        try:
            url, params = fresh_url(session)
            with session.get(url, params=params, headers={"Range": f"bytes={offset}-"},
                             stream=True, timeout=90) as response:
                content_range = response.headers.get("Content-Range", "")
                parsed = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if (response.status_code != 206 or not parsed or int(parsed.group(1)) != offset
                        or int(parsed.group(3)) != TOTAL
                        or not response.headers.get("Content-Type", "").startswith("application/octet-stream")):
                    raise RuntimeError(f"Unsafe response: {response.status_code}, {content_range}, "
                                       f"{response.headers.get('Content-Type')}")
                with OUT.open("ab") as output:
                    for block in response.iter_content(4 * 1024 * 1024):
                        if dt.datetime.now(dt.timezone.utc) >= CUTOFF:
                            print(f"Cutoff; retained {OUT.stat().st_size} bytes", flush=True)
                            return
                        if block:
                            output.write(block)
                failures = 0
                print(f"Received {OUT.stat().st_size}/{TOTAL}", flush=True)
        except (requests.RequestException, OSError) as error:
            failures += 1
            print(f"Connection interruption {failures}: {type(error).__name__}; retained {OUT.stat().st_size} bytes", flush=True)
            if failures >= 5:
                raise
            time.sleep(2)
    if OUT.stat().st_size != TOTAL:
        print(f"Incomplete at cutoff: {OUT.stat().st_size}/{TOTAL}", flush=True)
        return
    digest = hashlib.sha256()
    with OUT.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    print(f"Complete {TOTAL} SHA256 {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
