#!/usr/bin/env python3
"""Precommit and execute the one permitted CLEAN25 P-EYE first pass."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FROZEN = DATA / "FROZEN_CLEAN25.json"
OUT = DATA / "P_EYE_FIRST_PASS_V1"
METHOD = "P_EYE_X1_X2_3_A2_X2_2_X3_7_X4_7_CLEAN25_FIRST_PASS_V1"
LABELS = [
    (42,43,43,"HIGH"),(37,38,38,"HIGH"),(36,37,37,"HIGH"),(35,36,36,"HIGH"),
    (37,38,38,"MED"),(35,36,36,"MED"),(38,39,39,"MED"),(40,41,41,"MED"),
    (46,48,47,"LOW"),(31,33,32,"LOW"),(40,42,41,"LOW"),(29,31,30,"LOW"),
    (35,36,36,"HIGH"),(37,38,38,"HIGH"),(41,42,42,"HIGH"),(35,36,36,"HIGH"),
    (43,44,44,"MED"),(38,39,39,"MED"),(43,44,44,"MED"),(22,23,23,"MED"),
    (37,38,38,"MED"),(6,7,7,"MED"),(36,37,37,"HIGH"),(36,37,37,"HIGH"),(41,42,42,"HIGH"),
]
RELEVANT = [
    "scripts/run_p_eye_frozen_first_pass.py", "scripts/run_p_eye_x1_yolo_candidate_pool.py",
    "scripts/run_p_eye_x1_rfdetr_candidate_pool.py", "scripts/augment_p_eye_appearance_v0.py",
    "scripts/run_p_eye_x1_fusion.py", "scripts/run_p_eye_x2_release_bridge.py",
    "scripts/run_p_eye_x3_state_aware_fusion.py", "scripts/run_p_eye_x4_trajectory_kinematic_identity.py",
    "backend/basketball_eye_fusion.py", "backend/p_eye_pre_release_identity_rescue.py",
    "backend/p_eye_release_bridge.py", "backend/p_eye_state_aware_fusion.py",
    "backend/p_eye_trajectory_kinematic_identity.py",
]

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()

def write(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def load(path: Path) -> dict: return json.loads(path.read_text(encoding="utf-8"))

def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()

def precommit() -> list[dict]:
    frozen = load(FROZEN); cases = frozen["cases"]
    if len(cases) != 25 or len(LABELS) != 25: raise RuntimeError("CLEAN25 must contain exactly 25 cases")
    labels = []
    for index, (case, value) in enumerate(zip(cases, LABELS), 1):
        last, first, ref, confidence = value
        note = None
        if index in (20,22): note = "Release precedes the initial Shot Miner peak±8 review window; fixed from pre-P-EYE original continuous eligibility/raw review."
        if 9 <= index <= 12: note = "Two-frame uncertainty from low resolution, motion blur, and scene overlap; reference fixed before P-EYE."
        labels.append({"clean_case_id": case["clean_case_id"], "source_id": case["source_id"], "candidate_id": case["candidate_id"], "human_last_contact_frame": last, "human_first_separated_frame": first, "human_release_reference_frame": ref, "confidence": confidence, "provenance_note": note})
    gt = {"schema_version": "HUMAN_RELEASE_GT_V1", "status": "FROZEN_BEFORE_ANY_CLEAN25_P_EYE_INFERENCE", "frozen_case_manifest": str(FROZEN), "selection_basis": frozen["selection_basis"], "labels": labels}
    gt_path = DATA / "HUMAN_RELEASE_GT_V1.json"
    if gt_path.exists():
        existing = load(gt_path)
        if existing != gt: raise RuntimeError("Refusing to alter existing Human Release GT V1")
    else: write(gt_path, gt)
    (DATA / "HUMAN_RELEASE_GT_V1_SHA256.txt").write_text(f"{sha(gt_path)}  {gt_path.name}\n", encoding="utf-8")
    protocol = {"schema_version":"CLEAN25_EVALUATION_PROTOCOL_V1", "primary_release_metric":"abs(predicted_strict_release_frame - human_release_reference_frame) <= 2", "identity_review":"Human visual review from prerelease human-ball through early flight; actual ball required, obvious nonball follow is failure.", "false_trusted_flight":"Human visual review; abstention is not false trusted flight and availability is reported.", "targets":{"identity_success_min":20,"release_within_2_min":20,"false_trusted_flight_max":1,"denominator":25}, "low_confidence":"All LOW cases participate in the primary metric; additionally report HIGH/MED sensitivity without deleting LOW cases.", "gt_use":"Post-run scoring only; never an algorithm input."}
    write(DATA / "CLEAN25_EVALUATION_PROTOCOL_V1.json", protocol)
    snapshot = {"method_identifier": METHOD, "created_at_utc": datetime.now(timezone.utc).isoformat(), "git_branch":git("rev-parse","--abbrev-ref","HEAD"), "git_head":git("rev-parse","HEAD"), "git_status_short":git("status","--short"), "implementation_files":[{"path":p,"sha256":sha(ROOT/p)} for p in RELEVANT]}
    write(DATA / "P_EYE_CLEAN25_METHOD_SNAPSHOT_V1.json", snapshot)
    return cases

def prepare(case: dict, index: int) -> Path:
    directory = OUT / f"CASE_{index:02d}"
    manifest_path = directory / "canonical_manifest.json"
    clip = Path(case["candidate_clip_path"])
    if manifest_path.exists(): return directory
    cap = cv2.VideoCapture(str(clip)); fps=float(cap.get(cv2.CAP_PROP_FPS)); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); count=0
    frames = directory / "frames"; frames.mkdir(parents=True, exist_ok=False)
    while True:
        ok, frame=cap.read()
        if not ok: break
        if not cv2.imwrite(str(frames / f"frame_{count:06d}.jpg"), frame): raise RuntimeError(f"Frame write failed for {clip}")
        count += 1
    cap.release()
    if count <= 0: raise RuntimeError(f"No frames decoded: {clip}")
    manifest = {"benchmark_id":f"CLEAN25_V0_CASE_{index:02d}", "source_unit":case["source_id"], "purpose":"FROZEN_CLEAN25_FIRST_P_EYE_PASS", "held_out_test":True, "training_allowed":False, "fine_tuning_allowed":False, "threshold_tuning_allowed":False, "source_path":case["parent_source_path"], "parent_source_video":case["parent_source_path"], "parent_source_video_sha256":case["parent_source_sha256"], "case_video":str(clip), "case_video_sha256":case["candidate_clip_sha256"], "source_video":str(clip), "source_video_sha256":case["candidate_clip_sha256"], "frame_count":count, "fps":fps, "width_px":width, "height_px":height, "duration_s":count/fps, "clean_case_id":case["clean_case_id"], "candidate_id":case["candidate_id"], "selection_basis":case["selection_basis"], "evaluation_policy":"Frozen method; labels are withheld until post-run scoring."}
    write(manifest_path, manifest)
    return directory

def run(cases: list[dict]) -> None:
    for index, case in enumerate(cases, 1):
        directory = prepare(case, index)
        command=[sys.executable, str(ROOT/"scripts"/"run_p_eye_frozen_first_pass.py"), "--benchmark",str(directory),"--output-dir",str(directory),"--device","cpu","--x2-3-a2"]
        log=directory/"CLEAN25_BATCH.log"
        with log.open("a",encoding="utf-8") as f: subprocess.run(command,cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT)

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--precommit-only",action="store_true"); args=p.parse_args()
    cases=precommit()
    for i, case in enumerate(cases,1): prepare(case,i)
    if not args.precommit_only: run(cases)

if __name__ == "__main__": main()
