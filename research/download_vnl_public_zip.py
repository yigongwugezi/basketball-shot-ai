"""Resume the authors' public VNL ZIP without changing repository files."""

import datetime as dt
import time
from pathlib import Path

import requests

from inspect_vnl_zip import URL


OUT = Path(r"local/data/public_data/VNL-STES/vnl_1.5_official_2026_09_28.zip")
END_UTC = dt.datetime(2026, 9, 27, 21, 0, tzinfo=dt.timezone.utc)
CHUNK = 32 * 1024 * 1024


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    total = int(session.head(URL, allow_redirects=True, timeout=30).headers["Content-Length"])
    done = OUT.stat().st_size if OUT.exists() else 0
    assert 0 <= done <= total
    print("total", total, "resumed", done, flush=True)
    while done < total and dt.datetime.now(dt.timezone.utc) < END_UTC:
        end = min(done + CHUNK, total) - 1
        if (end + 1) % (4 * 1024**3) == 0 and end + 1 < total:
            end += 1024 * 1024  # SharePoint stalls at an exact 4 GiB boundary.
        for attempt in range(4):
            try:
                response = session.get(URL, headers={"Range": f"bytes={done}-{end}"}, timeout=90)
                response.raise_for_status()
                assert response.status_code == 206
                assert response.headers.get("Content-Range") == f"bytes {done}-{end}/{total}"
                assert len(response.content) == end - done + 1
                with OUT.open("ab") as stream:
                    stream.write(response.content)
                done = end + 1
                if done // (256 * 1024 * 1024) != (done - len(response.content)) // (256 * 1024 * 1024):
                    print("downloaded", done, "of", total, flush=True)
                break
            except (requests.RequestException, AssertionError) as error:
                if attempt == 3:
                    raise
                print("retry", attempt + 1, str(error)[:120], flush=True)
                time.sleep(2 ** attempt)
    print("complete" if done == total else "deadline", done, flush=True)


if __name__ == "__main__":
    main()
