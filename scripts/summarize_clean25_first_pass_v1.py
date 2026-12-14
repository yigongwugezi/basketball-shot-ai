#!/usr/bin/env python3
"""Score frozen CLEAN25 outputs only after the complete first pass finishes."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import cv2

DATA=Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
OUT=DATA/"P_EYE_FIRST_PASS_V1"

def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def write(p,o): Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def case_record(index, gt):
    d=OUT/f"CASE_{index:02d}"; result=load(d/"FIRST_PASS_SUMMARY.json"); x1=load(d/"FIRST_PASS_X1.json"); x2=load(d/"FIRST_PASS_X2_X2_2.json"); x3=load(d/"FIRST_PASS_X3_X3_7.json"); x4=load(d/"FIRST_PASS_X4_X4_7.json")
    strict=(x2.get("summary") or {}).get("strict_release_frame"); ref=gt["human_release_reference_frame"]
    source=load(d/"canonical_manifest.json")["source_video"]
    return {"review_case_number":index,"clean_case_id":gt["clean_case_id"],"source_id":gt["source_id"],"candidate_id":gt["candidate_id"],"source_video":source,"first_pass_valid":result.get("first_pass_valid"),"x1_identity_track_status":result.get("x1",{}).get("track_status"),"x2_3_a2":result.get("x2_3"),"strict_release_frame":strict,"strict_release_status":(x2.get("summary") or {}).get("strict_release_status"),"release_epoch":result.get("release_epoch"),"x3_trusted_flight":result.get("x3_trusted_flight"),"x4_trusted_flight":result.get("x4_trusted_flight"),"candidate_counts":result.get("candidate_counts"),"failure_taxonomy":result.get("failure_taxonomy"),"failure_reasons":result.get("failure_reasons"),"human_release_reference_frame":ref,"confidence":gt["confidence"],"strict_release_error_frames":None if strict is None else int(strict)-int(ref),"release_within_2":None if strict is None else abs(int(strict)-int(ref))<=2,"identity_visual_review":"PENDING_HUMAN_REVIEW","false_trusted_flight_visual_review":"PENDING_HUMAN_REVIEW","x1_path":str(d/"FIRST_PASS_X1.json"),"x2_path":str(d/"FIRST_PASS_X2_X2_2.json"),"x3_path":str(d/"FIRST_PASS_X3_X3_7.json"),"x4_path":str(d/"FIRST_PASS_X4_X4_7.json")}

def rate(rows):
    avail=[r for r in rows if r["strict_release_frame"] is not None]; within=[r for r in avail if r["release_within_2"]]
    return {"case_count":len(rows),"strict_release_available":len(avail),"release_within_2":len(within),"release_within_2_of_all":len(within)/len(rows),"release_within_2_of_available":None if not avail else len(within)/len(avail),"errors":[r["strict_release_error_frames"] for r in avail]}

def main():
    gt=load(DATA/"HUMAN_RELEASE_GT_V1.json")["labels"]
    rows=[case_record(i,g) for i,g in enumerate(gt,1)]
    grouped=defaultdict(list)
    for r in rows: grouped[r["source_id"]].append(r)
    high_med=[r for r in rows if r["confidence"] in ("HIGH","MED")]
    summary={"schema_version":"CLEAN25_FIRST_PASS_SUMMARY_V1","method_identifier":"P_EYE_X1_X2_3_A2_X2_2_X3_7_X4_7_CLEAN25_FIRST_PASS_V1","p_eye_inference_run":True,"gt_used_only_after_run_for_scoring":True,"case_records":rows,"aggregate":rate(rows),"high_med_sensitivity":rate(high_med),"by_source":{k:rate(v) for k,v in grouped.items()},"identity_manual_review":"PENDING_HUMAN_REVIEW","false_trusted_flight_manual_review":"PENDING_HUMAN_REVIEW"}
    write(OUT/"CLEAN25_FIRST_PASS_SUMMARY.json",summary)
    a=summary["aggregate"]
    md=f"# CLEAN25 first pass V1\n\n- Valid runs: {sum(bool(r['first_pass_valid']) for r in rows)}/25\n- Strict release available: {a['strict_release_available']}/25\n- Release within ±2 frames: {a['release_within_2']}/25\n- Identity / false trusted-flight review: pending human review\n\nThis is a frozen first-pass report; GT was used only for post-run scoring.\n"
    (OUT/"CLEAN25_FIRST_PASS_SUMMARY.md").write_text(md,encoding="utf-8")

if __name__=="__main__": main()
