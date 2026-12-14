"""List public M3OT ZIP members using HTTP ranges without downloading 10.7 GB."""

import io
import json
import sys
import zipfile

import requests


URL = "https://ndownloader.figshare.com/files/52023875"


class RangeFile(io.RawIOBase):
    def __init__(self, url, size, block_size=4 << 20):
        self.url, self.size, self.block_size = url, size, block_size
        self.pos = 0
        self.block = -1
        self.data = b""
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset)
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n and self.pos < self.size:
            block = self.pos // self.block_size
            if block != self.block:
                start = block * self.block_size
                end = min(start + self.block_size, self.size) - 1
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=45)
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != end - start + 1:
                    raise IOError(f"Bad HTTP range: {r.status_code}, {len(r.content)}")
                self.block, self.data = block, r.content
            offset = self.pos % self.block_size
            part = self.data[offset:offset + n]
            out.extend(part)
            self.pos += len(part)
            n -= len(part)
        return bytes(out)


if __name__ == "__main__":
    with zipfile.ZipFile(RangeFile(URL, 10738701490)) as z:
        print("members", len(z.infolist()))
        if "--audit" in sys.argv:
            names = set(z.namelist())
            for item in z.infolist():
                if item.filename.endswith("_cocoformat.json"):
                    d = json.loads(z.read(item))
                    anns = d.get("annotations", [])
                    tiny = sum(a["bbox"][2] < 16 and a["bbox"][3] < 16 for a in anns)
                    root = item.filename.split("/Annotations/")[1].replace("_cocoformat.json", "")
                    camera, modality, split = root.split("/")
                    matches = sum(f"M3OT/{camera}/{modality}/{split}/" + "/".join(im["file_name"].split("/")[-3:]) in names for im in d.get("images", []))
                    seqs = sorted({im["file_name"].split("/")[-3] for im in d.get("images", [])})
                    print(item.filename, "images", len(d.get("images", [])), "annotations", len(anns), "tiny16", tiny,
                          "media_matches", matches, "seqs", seqs, "example_ann", anns[0] if anns else None)
            sys.exit()
        for item in z.infolist():
            if item.filename.lower().endswith((".txt", ".json", ".ini", ".zip")):
                print(item.filename, item.file_size, item.compress_size)
