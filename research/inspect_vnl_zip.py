"""Inspect the public VNL archive without downloading its 13 GB video payload."""

import io
import json
import requests
import zipfile
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = "https://o365ust-my.sharepoint.com/:u:/g/personal/nqhoang_office_ust_ac_kr/EUNnXrlFpJlAnn9RdE_C7W8Bma49lgRbZ6mx7uXb09H93g?download=1"


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
        )))
        self.url = url
        self.size = int(self.session.head(url, timeout=30, allow_redirects=True).headers["Content-Length"])
        self.pos = 0
        self.block = None
        self.chunk = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.pos
        pieces = []
        while size:
            block = self.pos // 1048576
            if block != self.block:
                start = block * 1048576
                end = min(start + 1048575, self.size - 1)
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60
                )
                response.raise_for_status()
                if response.status_code != 206:
                    raise IOError("Archive server ignored byte-range request")
                if len(response.content) != end - start + 1:
                    raise IOError(
                        f"Bad archive range {start}-{end}: {response.headers.get('Content-Range')}, "
                        f"got {len(response.content)} bytes"
                    )
                self.chunk = response.content
                self.block = block
            index = self.pos - block * 1048576
            part = self.chunk[index : index + size]
            if not part:
                raise EOFError(f"Unexpected end of archive at pos={self.pos}, requested={size}, total={self.size}")
            pieces.append(part)
            self.pos += len(part)
            size -= len(part)
        return b"".join(pieces)


if __name__ == "__main__":
    with zipfile.ZipFile(RangeReader(URL)) as archive:
        members = archive.infolist()
        print("members", len(members))
        for member in members:
            if member.filename.lower().endswith((".json", ".txt")):
                print(json.dumps({"name": member.filename, "size": member.file_size}))
        for name in ("vnl_1.5/all.json", "vnl_1.5/train.json", "vnl_1.5/val.json", "vnl_1.5/test.json", "vnl_1.5/splits.txt"):
            data = archive.read(name)
            path = __import__("pathlib").Path(__file__).parent / ("vnl_public_" + name.split("/")[-1])
            path.write_bytes(data)
            print("saved", path, len(data))
        print("sample frame paths", [x.filename for x in members if x.filename.endswith("000000.jpg")][:12])
        sample = "vnl_1.5/labels_csv/chn_pol_women_vnl_23_1080p/rally_000011.csv"
        print("sample_csv", sample, archive.read(sample).decode("utf-8")[:1200])
