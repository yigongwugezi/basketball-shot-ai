import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
from bilibili_api import video


HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.bilibili.com/",
}


async def collect(bvid: str, output: Path) -> dict:
    item = video.Video(bvid=bvid)
    info, play = await asyncio.gather(item.get_info(), item.get_download_url(0, html5=True))
    url = play["durl"][0]["url"]
    target = output / "sources" / f"{bvid}.mp4"
    if not target.exists():
        partial = target.with_suffix(".mp4.part")
        async with aiohttp.ClientSession(headers=HEADERS) as session:
            async with session.get(url) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    async for chunk in response.content.iter_chunked(1024 * 1024):
                        stream.write(chunk)
        partial.replace(target)
    assert target.stat().st_size > 100_000, f"download too small: {target}"
    return {
        "bvid": bvid,
        "title": info["title"],
        "author": info["owner"]["name"],
        "duration_seconds": info["duration"],
        "source_url": f"https://www.bilibili.com/video/{bvid}",
        "source_file": str(target.relative_to(output)),
        "description": info.get("desc", ""),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("bvid", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "sources").mkdir(exist_ok=True)
    manifest_path = args.output / "sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    known = {row["bvid"] for row in manifest}
    failed = []
    for bvid in args.bvid:
        if bvid in known:
            print(f"already collected {bvid}", flush=True)
            continue
        print(f"collecting {bvid}", flush=True)
        try:
            for attempt in range(3):
                try:
                    manifest.append(await collect(bvid, args.output))
                    break
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2 ** attempt)
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            failed.append(bvid)
            print(f"failed {bvid}: {exc}", flush=True)
    print(f"saved {len(manifest)} sources", flush=True)
    if failed:
        raise SystemExit(f"failed sources: {', '.join(failed)}")


if __name__ == "__main__":
    asyncio.run(main())
