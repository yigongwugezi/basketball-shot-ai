from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import cv2

POINT_NAMES=[
    "outer_top_left","outer_top_right","outer_bottom_right","outer_bottom_left",
    "inner_top_left","inner_top_right","inner_bottom_right","inner_bottom_left",
]

def sha256(p:Path)->str:
    h=hashlib.sha256();
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description='Click 8 backboard calibration anchors for P-EYE-GEO-CAL V0.2')
    ap.add_argument('--benchmark',type=Path,required=True)
    ap.add_argument('--frame',type=int,default=112)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    bench=args.benchmark.resolve(); manifest=json.loads((bench/'canonical_manifest.json').read_text(encoding='utf-8'))
    src=Path(manifest['source_video']); cap=cv2.VideoCapture(str(src)); cap.set(cv2.CAP_PROP_POS_FRAMES,args.frame); ok,frame=cap.read(); cap.release()
    if not ok: raise RuntimeError(f'Could not decode frame {args.frame}')
    pts=[]; base=frame.copy(); win='P-EYE GEO-CAL: click 8 points; right-click undo; R reset; ESC cancel'
    def redraw():
        canvas=base.copy()
        for i,(x,y) in enumerate(pts):
            cv2.circle(canvas,(x,y),5,(0,0,255),-1)
            cv2.putText(canvas,f'{i+1}:{POINT_NAMES[i]}',(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,255),1,cv2.LINE_AA)
        for i in range(1,min(len(pts),4)): cv2.line(canvas,pts[i-1],pts[i],(0,255,255),1)
        if len(pts)==4: cv2.line(canvas,pts[3],pts[0],(0,255,255),1)
        for i in range(5,len(pts)): cv2.line(canvas,pts[i-1],pts[i],(255,0,255),1)
        if len(pts)==8: cv2.line(canvas,pts[7],pts[4],(255,0,255),1)
        msg = POINT_NAMES[len(pts)] if len(pts)<8 else '8/8 complete - press ENTER to save, R to redo'
        cv2.rectangle(canvas,(0,0),(canvas.shape[1],28),(0,0,0),-1)
        cv2.putText(canvas,msg,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
        cv2.imshow(win,canvas)
    def cb(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and len(pts)<8: pts.append((int(x),int(y))); redraw()
        elif event==cv2.EVENT_RBUTTONDOWN and pts: pts.pop(); redraw()
    cv2.namedWindow(win,cv2.WINDOW_NORMAL); cv2.resizeWindow(win,1100,650); cv2.setMouseCallback(win,cb); redraw()
    while True:
        key=cv2.waitKey(20)&0xFF
        if key==27: cv2.destroyAllWindows(); raise SystemExit('Cancelled')
        if key in (ord('r'),ord('R')): pts.clear(); redraw()
        if key in (13,10) and len(pts)==8: break
    cv2.destroyAllWindows()
    out=args.output.resolve() if args.output else bench/'geo_calibration_anchors_v0_2.json'
    payload={
        'contract_version':'P-EYE-GEO-CAL-ANCHORS-V0.2','benchmark_id':manifest['benchmark_id'],
        'source_video':str(src),'source_video_sha256':sha256(src),'frame_index':args.frame,
        'anchor_source':'HUMAN_CLICKED_SOURCE_CALIBRATION_DEVELOPMENT_V0_2',
        'point_order':POINT_NAMES,'points_px':[[x,y] for x,y in pts],
        'equipment_standard_assumption':'FIBA_2024_DIMENSIONS_SOURCE_COMPLIANCE_UNVERIFIED',
        'usage_policy':'Development calibration only; do not present metric ReleaseState as production-qualified.'
    }
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8'); print(out)

if __name__=='__main__': main()
