from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2, numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--benchmark',type=Path,required=True); ap.add_argument('--cal',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); args=ap.parse_args()
    b=args.benchmark.resolve(); d=json.loads(args.cal.read_text(encoding='utf-8')); manifest=json.loads((b/'canonical_manifest.json').read_text(encoding='utf-8'))
    cap=cv2.VideoCapture(str(manifest['source_video'])); fps=float(cap.get(cv2.CAP_PROP_FPS)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h)); anchors=d.get('anchors',{}); af=int(anchors.get('frame_index',-1)); pts=anchors.get('points_px',[])
    fitrows={int(r['frame_index']):r for r in (d.get('trajectory') or {}).get('fit_rows',[])}; idx=0
    while True:
        ok,f=cap.read();
        if not ok: break
        if idx==af and len(pts)==8:
            for k,p in enumerate(pts): cv2.circle(f,(int(p[0]),int(p[1])),5,(255,0,255) if k>=4 else (0,255,255),-1)
            cv2.polylines(f,[np.asarray(pts[:4],np.int32)],True,(0,255,255),2); cv2.polylines(f,[np.asarray(pts[4:],np.int32)],True,(255,0,255),2)
        if idx in fitrows:
            r=fitrows[idx]; u,v=map(int,map(round,r['observed_center_px'])); pu,pv=map(int,map(round,r['predicted_center_px']))
            cv2.circle(f,(u,v),5,(0,255,0),2); cv2.drawMarker(f,(pu,pv),(0,0,255),cv2.MARKER_CROSS,12,2)
            cv2.line(f,(u,v),(pu,pv),(255,255,0),1)
        s=d.get('summary',{}); txt=f"CAL {s.get('metric_qualification_status')} boardRMSE={s.get('board_reprojection_rmse_px')} trajRMSE={s.get('trajectory_center_rmse_px')}"
        cv2.rectangle(f,(0,0),(w,28),(0,0,0),-1); cv2.putText(f,txt,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
        out.write(f); idx+=1
    cap.release(); out.release(); print(args.output)
if __name__=='__main__': main()
