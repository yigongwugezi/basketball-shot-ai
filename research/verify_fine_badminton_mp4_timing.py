"""Read video-track sample timing from the public MP4 header prefixes."""

import json
import struct
from pathlib import Path

ROOT = Path(__file__).parent
DATA = Path("local/data/public_data/downloads/fine_badminton_public_audit_20260927")


def atoms(buf):
    pos = 0
    while pos + 8 <= len(buf):
        size = struct.unpack_from(">I", buf, pos)[0]
        kind = buf[pos + 4 : pos + 8]
        head = 8
        if size == 1:
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            head = 16
        if size < head or pos + size > len(buf):
            break
        yield kind, buf[pos + head : pos + size]
        pos += size


def child(buf, kind):
    return next(data for name, data in atoms(buf) if name == kind)


rows = []
audit = json.loads((ROOT / "fine_badminton_public_release_audit_2026-09-27.json").read_text(encoding="utf-8"))
for path in sorted(DATA.glob("prefix_??.mp4")):
    moov = child(path.read_bytes(), b"moov")
    for name, trak in atoms(moov):
        if name != b"trak":
            continue
        mdia = child(trak, b"mdia")
        if child(mdia, b"hdlr")[8:12] != b"vide":
            continue
        mdhd = child(mdia, b"mdhd")
        version = mdhd[0]
        timescale = struct.unpack_from(">I", mdhd, 20 if version else 12)[0]
        stbl = child(child(mdia, b"minf"), b"stbl")
        stts = child(stbl, b"stts")
        n = struct.unpack_from(">I", stts, 4)[0]
        entries = [struct.unpack_from(">II", stts, 8 + 8 * i) for i in range(n)]
        samples = sum(count for count, _ in entries)
        ticks = sum(count * delta for count, delta in entries)
        stsz = child(stbl, b"stsz")
        sample_count = struct.unpack_from(">I", stsz, 8)[0]
        assert samples == sample_count, (path, samples, sample_count)
        end_frame = audit["rows"][int(path.stem[-2:])]["max_end"]
        remaining = end_frame
        elapsed_ticks = 0
        for count, delta in entries:
            used = min(remaining, count)
            elapsed_ticks += used * delta
            remaining -= used
            if not remaining:
                break
        assert remaining == 0
        rows.append({"prefix": path.name, "samples": samples, "timescale": timescale,
                     "stts_entries": n, "ticks": ticks, "mean_fps": samples * timescale / ticks,
                     "duration_seconds": ticks / timescale, "last_annotated_frame": end_frame,
                     "sample_clock_seconds": elapsed_ticks / timescale,
                     "assume_25_seconds": end_frame / 25,
                     "assume_25_minus_sample_clock_seconds": end_frame / 25 - elapsed_ticks / timescale})
        break

out = ROOT / "fine_badminton_mp4_sample_timing_2026-09-27.json"
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(json.dumps(rows, indent=2))
