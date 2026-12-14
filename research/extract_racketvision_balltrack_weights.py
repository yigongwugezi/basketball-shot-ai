"""Strip MMEngine training logs from the pinned BallTrack checkpoint before loading."""

import hashlib
import pickletools
import zipfile
from pathlib import Path


SOURCE = Path(r"local/data/public_data/official_baselines/RacketVision/source/BallTrack/checkpoints/balltrack_best.pth")
OUTPUT = SOURCE.with_name("balltrack_state_dict_only.pth")
EXPECTED_SHA256 = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"
SAFE_GLOBALS = {
    "collections OrderedDict",
    "torch._utils _rebuild_tensor_v2",
    "torch FloatStorage",
    "torch LongStorage",
}


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED_SHA256
    with zipfile.ZipFile(SOURCE) as src:
        pkl_name = next(n for n in src.namelist() if n.endswith("/data.pkl"))
        payload = src.read(pkl_name)
        ops = list(pickletools.genops(payload))
        cut_index = next(i for i, (op, arg, _) in enumerate(ops) if op.name == "BINUNICODE" and arg == "message_hub")
        cut = ops[cut_index][2]
        assert [(op.name, arg) for op, arg, _ in ops[:4]] == [
            ("PROTO", 2), ("EMPTY_DICT", None), ("BINPUT", 0), ("MARK", None)
        ]
        assert [op.name for op, _, _ in ops[cut_index - 3:cut_index]] == ["SETITEMS", "SETITEM", "BUILD"]
        assert {arg for op, arg, pos in ops if pos < cut and op.name == "GLOBAL"} <= SAFE_GLOBALS
        clean = payload[:cut] + b"u."  # SETITEMS, STOP: keep top-level meta and state_dict.
        list(pickletools.genops(clean))  # Fails if the pickle was truncated mid-opcode.
        with zipfile.ZipFile(OUTPUT, "w") as dst:
            for info in src.infolist():
                dst.writestr(info, clean if info.filename == pkl_name else src.read(info.filename))
    print(OUTPUT)
    print("sha256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
