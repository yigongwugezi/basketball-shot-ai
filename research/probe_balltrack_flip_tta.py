"""Fixed horizontal flip TTA of published BallTrack heatmaps on public train clips."""

import json
import os
import subprocess
import sys
from statistics import mean

from probe_balltrack_dark_decode import ROOT


NAMES = ("match2_002", "match3_001", "match4_002", "match5_002", "match7_001",
         "match8_002", "match9_002", "match14_002", "match15_002", "match16_002")
OUTPUT = ROOT / "balltrack_flip_tta_train.json"


def main():
    if len(sys.argv) == 2 and sys.argv[1] in NAMES:
        import torch
        import probe_balltrack_dark_decode as probe

        name = sys.argv[1]
        assert name in NAMES
        prior = probe.base.prior
        infer = prior.BallInferencer(str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"),
                                    str(prior.WEIGHT), device=os.environ.get("BALLTRACK_DEVICE", "cuda"), thre=0.5, batchsize=1)
        original = infer.model.forward

        def flip_ensemble(*, frames):
            result = original(frames=frames)
            reflected = original(frames=torch.flip(frames, (-1,)))
            return ((result[0] + torch.flip(reflected[0], (-1,))) / 2, *result[1:])

        infer.model.forward = flip_ensemble
        clip = probe.run_clip(infer, name, {"clips": {}})
        (ROOT / f"{name}_flip_tta_train.json").write_text(json.dumps(clip, indent=2), encoding="utf-8")
        print(name, {k: clip["scores"][k]["strict_4px"]["f1"] for k in ("official", "dark")}, flush=True)
        return

    reference = {}
    for filename in ("balltrack_dark_decode.json", "balltrack_dark_decode_extra.json"):
        reference.update(json.loads((ROOT / filename).read_text(encoding="utf-8"))["clips"])
    report = {"protocol": "Fixed horizontal flip probability TTA, published BallTrack weights, threshold .5 and original/DARK decoding; ten public train development matches", "clips": {}}
    for name in NAMES:
        if "--aggregate-only" not in sys.argv:
            subprocess.run([sys.executable, __file__, name], check=True)
        clip = json.loads((ROOT / f"{name}_flip_tta_train.json").read_text(encoding="utf-8"))
        report["clips"][name] = {"tta": clip, "baseline": reference[name]["scores"]}
    report["macro"] = {}
    for key in ("strict_4px", "diagnostic_8px"):
        report["macro"][key] = {}
        for variant in ("baseline", "tta"):
            report["macro"][key][variant] = {
                model: mean((c["tta"]["scores"] if variant == "tta" else c["baseline"])[model][key]["f1"]
                            for c in report["clips"].values())
                for model in ("official", "dark")
            }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
