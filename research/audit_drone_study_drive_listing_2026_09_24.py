"""Read public Drive HTML folder listings without downloading media."""

import html
import json
import re
import urllib.request
from pathlib import Path

FOLDERS = {
    "root": "1sIKIDLjyhccO_y6gXeaIkr_1gu1o0vYw",
    "Study_Videos": "1pviHfD3o3M7GUNDJYYaNWKzW7y64_8uf",
    "datacsv": "16KyrydHaV0dsog5Jm-VblKL6pyMD4qrA",
}
out = {}
for name, folder_id in FOLDERS.items():
    request = urllib.request.Request("https://drive.google.com/drive/folders/" + folder_id + "?usp=drive_link")
    page = urllib.request.urlopen(request, timeout=20).read().decode("utf-8")
    items = re.findall(r'<div class="JxSEve" aria-label="([^"]+)"[^>]*ssk=\'5:[^:]+:([^\']+)\'', page)
    out[name] = {"folder_id": folder_id, "html_bytes": len(page),
                 "items": [{"label": html.unescape(label), "opaque_key": key} for label, key in items]}
for parent in ("Study_Videos", "datacsv"):
    children = {entry["label"].removesuffix(" Shared folder"): entry["opaque_key"].removesuffix("-0-16")
                for entry in out[parent]["items"] if entry["label"].endswith(" Shared folder")}
    for child in ("BD12", "BD13", "BD55"):
        folder_id = children[child]
        page = urllib.request.urlopen("https://drive.google.com/drive/folders/" + folder_id + "?usp=drive_link",
                                      timeout=20).read().decode("utf-8")
        items = re.findall(r'<div class="JxSEve" aria-label="([^"]+)"[^>]*ssk=\'5:[^:]+:([^\']+)\'', page)
        out[f"{parent}/{child}"] = {"folder_id": folder_id, "html_bytes": len(page),
                                     "items": [{"label": html.unescape(label), "opaque_key": key} for label, key in items]}
for parent in ("Study_Videos", "datacsv"):
    for child in ("BD12", "BD13", "BD55"):
        key = f"{parent}/{child}"
        first_rally = next(entry for entry in out[key]["items"] if entry["label"].startswith("Rally-")
                           and entry["label"].endswith(" Shared folder"))
        rally = first_rally["label"].removesuffix(" Shared folder")
        folder_id = first_rally["opaque_key"].removesuffix("-0-16")
        page = urllib.request.urlopen("https://drive.google.com/drive/folders/" + folder_id + "?usp=drive_link",
                                      timeout=20).read().decode("utf-8")
        items = re.findall(r'<div class="JxSEve" aria-label="([^"]+)"[^>]*ssk=\'5:[^:]+:([^\']+)\'', page)
        out[f"{parent}/{child}/{rally}"] = {"folder_id": folder_id, "html_bytes": len(page),
                                              "items": [{"label": html.unescape(label), "opaque_key": key}
                                                        for label, key in items]}
Path(__file__).with_name("drone_study_drive_listing_2026-09-24.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({name: {"count": len(info["items"]), "first": info["items"][:12]}
                  for name, info in out.items()}, indent=2))
