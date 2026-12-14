"""Read only TrackNet tennis CSV labels from the public Kaggle ZIP via HTTP ranges."""

import collections
import csv
import io
import json
import zipfile

import requests


URL = "https://www.kaggle.com/api/v1/datasets/download/sofuskonglevoll/tracknet-tennis"


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.session = requests.Session()
        response = self.session.get(url, stream=True, timeout=30)
        response.raise_for_status()
        self.url = response.url
        self.size = int(response.headers["content-length"])
        response.close()
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0 if whence == 0 else self.pos if whence == 1 else self.size) + offset
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        response = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
        response.raise_for_status()
        assert response.status_code == 206, response.status_code
        data = response.content
        assert len(data) == end - self.pos + 1, (len(data), n)
        self.pos += len(data)
        return data


def main():
    with zipfile.ZipFile(RangeFile(URL)) as archive:
        labels = [name for name in archive.namelist() if name.lower().endswith("label.csv")]
        summary = {"archive_files": len(archive.namelist()), "label_files": len(labels), "labels": []}
        for name in labels:
            rows = list(csv.DictReader(io.TextIOWrapper(archive.open(name), encoding="utf-8-sig")))
            keys = list(rows[0]) if rows else []
            counts = collections.Counter((row["visibility"], row["status"]) for row in rows)
            summary["labels"].append({"name": name, "rows": len(rows), "columns": keys,
                                      "first_row": rows[0] if rows else None,
                                      "visibility_status": {f"{a}|{b}": n for (a, b), n in counts.items()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
