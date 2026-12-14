from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from hashlib import sha1
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel


SOURCE_ROOTS = (
    Path(r"local/data/raw"),
    Path(r"local/data/research_intake/bilibili_2026-09-12_batch29"),
)
LIBRARY_ROOT = Path(r"local/data/video_library")
HTML_PATH = Path(__file__).with_name("video_sorter.html")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv"}
CATEGORIES = {
    "pending": "00_待判断",
    "useful_long": "01_有用的投篮长视频",
    "single_pending": "02_待处理的单次投篮视频",
    "single_processed": "03_处理好的单次投篮视频",
    "hard": "04_困难测试视频",
    "nba": "05_暂时没用的NBA视频",
}

app = FastAPI(title="篮球视频素材筛选器")
items: dict[str, Path] = {}


class Action(BaseModel):
    item_id: str
    category: str


class DeleteAction(BaseModel):
    item_id: str


def scan() -> list[dict[str, object]]:
    global items
    found: list[Path] = []
    for root in SOURCE_ROOTS:
        if root.exists():
            found.extend(
                path
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
            )
    found.sort(key=lambda path: str(path).lower())
    items = {sha1(str(path).encode("utf-8")).hexdigest(): path for path in found}
    return [
        {
            "id": item_id,
            "name": path.name,
            "path": str(path),
            "size_mb": round(path.stat().st_size / 1024**2, 1),
        }
        for item_id, path in items.items()
    ]


def item_path(item_id: str) -> Path:
    path = items.get(item_id)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="这个视频已经不存在，请刷新列表")
    return path


def free_destination(folder: Path, name: str) -> Path:
    destination = folder / name
    stem, suffix = Path(name).stem, Path(name).suffix
    number = 2
    while destination.exists():
        destination = folder / f"{stem}__{number}{suffix}"
        number += 1
    return destination


def record(action: str, source: Path, destination: Path | None = None) -> None:
    LIBRARY_ROOT.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "action": action,
        "source": str(source),
        "destination": str(destination) if destination else None,
    }
    with (LIBRARY_ROOT / "操作记录.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.on_event("startup")
def startup() -> None:
    LIBRARY_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in CATEGORIES.values():
        (LIBRARY_ROOT / folder).mkdir(exist_ok=True)
    scan()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HTML_PATH)


@app.get("/api/items")
def list_items() -> dict[str, object]:
    listed = scan()
    return {
        "items": listed,
        "count": len(listed),
        "size_gib": round(sum(items[item["id"]].stat().st_size for item in listed) / 1024**3, 3),
    }


@app.get("/api/video/{item_id}")
def video(item_id: str) -> FileResponse:
    return FileResponse(item_path(item_id))


@app.post("/api/classify")
def classify(action: Action) -> dict[str, str]:
    if action.category not in CATEGORIES:
        raise HTTPException(status_code=400, detail="未知分类")
    source = item_path(action.item_id)
    folder = LIBRARY_ROOT / CATEGORIES[action.category]
    folder.mkdir(parents=True, exist_ok=True)
    destination = free_destination(folder, source.name)
    try:
        shutil.move(str(source), str(destination))
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"移动失败，请先暂停视频再重试：{exc}") from exc
    record(action.category, source, destination)
    items.pop(action.item_id, None)
    return {"message": f"已放入：{folder.name}", "destination": str(destination)}


@app.post("/api/delete")
def delete(action: DeleteAction) -> dict[str, str]:
    source = item_path(action.item_id)
    try:
        os.remove(source)
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"删除失败，请先暂停视频再重试：{exc}") from exc
    record("permanent_delete", source)
    items.pop(action.item_id, None)
    return {"message": "视频已永久删除"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8030)
