#!/usr/bin/env python3
"""Concatenate every immutable CLEAN25 first-pass review without hiding failures."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np

DATA=Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0"); OUT=DATA/"P_EYE_FIRST_PASS_V1"
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def text(frame,s,y,scale=0.8): cv2.putText(frame,s,(36,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),2,cv2.LINE_AA)
def main():
    cases=load(DATA/"FROZEN_CLEAN25.json")["cases"]; target=OUT/"CLEAN25_P_EYE_FIRST_PASS_REVIEW.mp4"
    first=OUT/"CASE_01"/"TEST07_FIRST_PASS_X2_3_A2.mp4"; cap=cv2.VideoCapture(str(first)); fps=cap.get(cv2.CAP_PROP_FPS) or 30; w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    for i,c in enumerate(cases,1):
        card=np.zeros((h,w,3),dtype=np.uint8)
        text(card,f"CLEAN25 FIRST PASS  CASE {i:02d}/25",h//2-50,0.95); text(card,f"{c['source_id']}  {c['candidate_id']}",h//2,0.85); text(card,f"original {c['clip_start_time']:.3f}s - {c['clip_end_time']:.3f}s",h//2+45,0.70)
        for _ in range(round(fps*0.8)): writer.write(card)
        cap=cv2.VideoCapture(str(OUT/f"CASE_{i:02d}"/"TEST07_FIRST_PASS_X2_3_A2.mp4"))
        while True:
            ok,frame=cap.read()
            if not ok: break
            if frame.shape[1] != w or frame.shape[0] != h:
                frame=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)
            writer.write(frame)
        cap.release()
    writer.release(); print(target)
if __name__=="__main__": main()
