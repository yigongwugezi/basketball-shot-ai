"""Fetch and verify the pinned official ShuttleSet annotation CSVs."""

import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


COMMIT = "45517f7d4cb936b03f3eabf939cc7959d39226fe"
DEST = Path(r"local/data/public_data/downloads/shuttleset_labels")
MANIFEST = Path(__file__).with_name("shuttleset_labels_manifest_2026-09-21.json")
HEADERS = {"User-Agent": "Codex-P-EYE-research-audit"}


def read_url(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def git_blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def fetch(entry):
    relative = entry["path"]
    path = DEST / relative
    if path.exists():
        data = path.read_bytes()
    else:
        url = ("https://raw.githubusercontent.com/wywyWang/CoachAI-Projects/"
               + COMMIT + "/" + urllib.parse.quote(relative))
        data = read_url(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    digest = git_blob_sha(data)
    if digest != entry["sha"]:
        raise ValueError(f"Git blob mismatch: {relative}: {digest} != {entry['sha']}")
    return {"path": relative, "bytes": len(data), "git_blob_sha1": digest,
            "sha256": hashlib.sha256(data).hexdigest()}


def main():
    tree_url = ("https://api.github.com/repos/wywyWang/CoachAI-Projects/git/trees/"
                + COMMIT + "?recursive=1")
    tree = json.loads(read_url(tree_url))
    if tree.get("truncated"):
        raise ValueError("GitHub tree response truncated")
    entries = [entry for entry in tree["tree"] if entry["type"] == "blob"
               and entry["path"].startswith("ShuttleSet/")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = sorted(pool.map(fetch, entries), key=lambda item: item["path"])
    result = {"repository": "https://github.com/wywyWang/CoachAI-Projects",
              "commit": COMMIT, "file_count": len(files),
              "total_bytes": sum(item["bytes"] for item in files), "files": files}
    MANIFEST.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(files)} files, {result['total_bytes']} bytes; {MANIFEST}")


if __name__ == "__main__":
    main()
