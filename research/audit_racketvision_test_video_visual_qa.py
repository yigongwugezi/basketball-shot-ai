"""Deterministically select public test clips and render physical-frame QA crops."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download


def crop(image, center, radius=100, zoom=2):
    x, y = map(int, center)
    padded = cv2.copyMakeBorder(image, radius, radius, radius, radius,
                                cv2.BORDER_CONSTANT, value=(20, 20, 20))
    patch = padded[y:y+2*radius, x:x+2*radius]
    return cv2.resize(patch, (2*radius*zoom, 2*radius*zoom),
                      interpolation=cv2.INTER_NEAREST)


def marked(image, center, points, title):
    patch = crop(image, center)
    for xy, color, name in points:
        xy = np.asarray(xy, dtype=float)
        loc = ((xy - np.asarray(center)) * 2 + 200).round().astype(int)
        if all(0 <= v < 400 for v in loc):
            cv2.circle(patch, tuple(loc), 10, color, 2)
            cv2.putText(patch, name, (loc[0]+12, loc[1]-8),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    cv2.putText(patch, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .6,
                (255, 255, 255), 2)
    return patch


def decode(path, frame):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not ok:
        raise ValueError(f"Cannot decode {path} frame {frame}; reported count {count}")
    return image, count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figure-dir", type=Path, required=True)
    a = p.parse_args()
    info = json.loads((a.root / "annotations/dataset_info.json").read_text(encoding="utf-8"))
    test = set(map(int, info["splits"]["test"]))
    selected = {}
    for sport in ("badminton", "tabletennis", "tennis"):
        used_matches, choices = set(), []
        for clip in sorted(info["clips"], key=lambda c: int(c["clip_uid"])):
            if clip["sport"] != sport or int(clip["clip_uid"]) not in test or clip["match_id"] in used_matches:
                continue
            uid, match, rally = int(clip["clip_uid"]), clip["match_id"], clip["round_id"]
            annotations = json.loads((a.root / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
            with (a.root / sport / "interp_ball" / match / rally / "results.csv").open(newline="") as stream:
                proxy = {int(row["Frame"]): row for row in csv.DictReader(stream)}
            eligible = [int(f) for f, row in annotations.items()
                        if int(f) > 0 and int(row["ball"][0])
                        and all(int(proxy.get(int(f)+shift, {}).get("Visibility", 0))
                                for shift in (0, 1))]
            eligible.sort()
            if len(eligible) < 12:
                continue
            frames = [eligible[len(eligible)//3], eligible[2*len(eligible)//3]]
            choices.append({"uid": uid, "match": match, "rally": rally,
                            "eligible": len(eligible), "frames": frames})
            used_matches.add(match)
            if len(choices) == 2:
                break
        if len(choices) != 2:
            raise ValueError((sport, len(choices)))
        selected[sport] = choices
    a.cache.mkdir(parents=True, exist_ok=True)
    a.figure_dir.mkdir(parents=True, exist_ok=True)
    result = {"protocol": "racketvision_test_video_visual_qa_freeze_2026-09-27.json",
              "dataset_revision": "85157ca21faa2abca96d837dd2b963738029bcc8",
              "selected": selected, "observations": []}
    # Save the deterministic choice before any video is downloaded or viewed.
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for sport, choices in selected.items():
        panels = []
        for choice in choices:
            uid, match, rally = choice["uid"], choice["match"], choice["rally"]
            relative = f"{sport}/videos/{match}_{rally}.mp4"
            path = Path(hf_hub_download(repo_id="linfeng302/RacketVision", repo_type="dataset",
                                        filename=relative, revision=result["dataset_revision"],
                                        local_dir=str(a.cache)))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            annotations = json.loads((a.root / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
            with (a.root / sport / "interp_ball" / match / rally / "results.csv").open(newline="") as stream:
                proxy = {int(row["Frame"]): row for row in csv.DictReader(stream)}
            sequential = cv2.VideoCapture(str(path))
            requested = {f for frame in choice["frames"] for f in (frame-1, frame)}
            sequential_images = {}
            for index in range(max(requested)+1):
                ok, image = sequential.read()
                if not ok:
                    raise ValueError(f"Sequential decode ended at {index}: {path}")
                if index in requested:
                    sequential_images[index] = image
            sequential.release()
            for frame in choice["frames"]:
                current, count = decode(path, frame)
                previous, _ = decode(path, frame-1)
                assert np.array_equal(current, sequential_images[frame])
                assert np.array_equal(previous, sequential_images[frame-1])
                human = np.asarray(annotations[str(frame)]["ball"][1:3], dtype=float)
                nominal = np.asarray([float(proxy[frame][k]) for k in ("X", "Y")])
                corrected = np.asarray([float(proxy[frame+1][k]) for k in ("X", "Y")])
                title = f"{sport} {match}/{rally} frame {frame}"
                panels.append(np.hstack([
                    marked(current, human, [(human, (0, 0, 255), "human")], title),
                    marked(current, human, [(human, (0, 0, 255), "human"),
                                            (nominal, (0, 165, 255), "row t"),
                                            (corrected, (0, 255, 0), "row t+1")], "image t; three points"),
                    marked(previous, nominal, [(nominal, (0, 165, 255), "row t")], "image t-1")]))
                result["observations"].append({"sport": sport, "match": match, "rally": rally,
                                               "uid": uid, "frame": frame, "video_sha256": digest,
                                               "decoded_frames_reported": count,
                                               "human_xy": human.tolist(),
                                               "nominal_xy": nominal.tolist(),
                                               "corrected_xy": corrected.tolist(),
                                               "nominal_error_px": float(np.linalg.norm(nominal-human)),
                                               "corrected_error_px": float(np.linalg.norm(corrected-human))})
        cv2.imwrite(str(a.figure_dir / f"racketvision_test_visual_qa_{sport}_2026-09-27.png"),
                    np.vstack(panels))
        a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(sport, "completed", len(panels), "anchors", flush=True)


if __name__ == "__main__":
    main()
