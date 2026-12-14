#!/usr/bin/env python3
"""Create a one-click release-time repair page for verified Batch29 shots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def page(rows: list[dict]) -> str:
    data = json.dumps(rows, ensure_ascii=False)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Batch29 出手时刻补录</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef2f7;color:#172033;font-family:system-ui,sans-serif}}header{{display:flex;gap:18px;align-items:center;padding:12px 18px;background:#15213d;color:white}}header h1{{font-size:19px;margin:0}}main{{display:grid;grid-template-columns:minmax(620px,1fr) 390px;gap:14px;padding:14px}}.stage{{background:#080d18;border-radius:9px;min-height:650px;display:flex;align-items:center}}video{{width:100%;max-height:82vh}}aside{{background:white;border-radius:9px;padding:14px}}button{{font:inherit;padding:10px;margin:4px;border:1px solid #94a3b8;border-radius:6px;background:white;cursor:pointer}}.yes{{background:#087f5b;color:white;border-color:#087f5b}}.no{{background:#b54708;color:white;border-color:#b54708}}.meta{{font-size:13px;line-height:1.6}}input[type=range]{{width:100%}}@media(max-width:950px){{main{{grid-template-columns:1fr}}}}
</style></head><body><header><h1>Batch29 · 出手时刻补录</h1><strong id="progress"></strong><span id="title"></span></header><main><section class="stage"><video id="video" controls preload="metadata"></video></section><aside>
<button id="prev">↑ 上一条</button><button id="next">下一条 ↓</button><input id="slider" type="range" min="0" max="{len(rows)-1}" value="0"><div id="meta" class="meta"></div><hr>
<p><b>逐帧定位</b></p><button id="frameBack">← 上一帧</button><button id="frameForward">下一帧 →</button><div id="frameValue" class="meta"></div><hr>
<p><b>把视频停在篮球第一次离手的画面，然后点：</b></p><button class="yes" id="mark">记录当前时刻并自动下一条</button><br><button class="no" id="outside">重新确认：出手不在片段内</button><button id="clear">清除此条</button><hr>
<button id="export">导出修复后的 JSON</button><label> 导入继续 <input id="import" type="file" accept="application/json"></label><p class="meta">快捷键：←/→逐帧后退/前进（按住可连续走），↑/↓切换上一条/下一条，R=记录并下一条，O=片段外。页面不会因点击按钮重置当前视频。</p>
</aside></main><script>
const INITIAL={data},KEY="p-eye-batch29-release-repair-v2-frame-step",EXPECTED={len(rows)};let rows=JSON.parse(localStorage.getItem(KEY)||"null")||INITIAL,index=0;const video=document.querySelector("#video"),slider=document.querySelector("#slider"),cur=()=>rows[index];
function save(){{localStorage.setItem(KEY,JSON.stringify(rows))}}function done(){{return rows.filter(r=>r.release_review_status==="VERIFIED").length}}function frameNumber(){{return Math.max(0,Math.round(video.currentTime*cur().fps))}}function updateFrameText(){{document.querySelector("#frameValue").textContent="当前约第 "+frameNumber()+" 帧 · "+video.currentTime.toFixed(3)+" s · "+cur().fps.toFixed(3)+" fps"}}function updateText(){{const r=cur();document.querySelector("#progress").textContent="已补录 "+done()+" / "+rows.length;document.querySelector("#title").textContent=(index+1)+" · "+r.clip_id;document.querySelector("#meta").innerHTML="<b>来源</b> "+r.source_group+"<br><b>可观察性</b> "+r.ball_observability+"<br><b>当前结果</b> "+(r.release_review_status==="VERIFIED"?(r.release_in_clip?"片段内 "+r.release_time_in_clip_s.toFixed(3)+" s":"片段外"):"待补录");updateFrameText()}}
function render(){{slider.value=index;video.src=cur().video;updateText()}}function go(n){{index=Math.max(0,Math.min(rows.length-1,n));render()}}function mark(){{const r=cur();r.release_in_clip=true;r.release_time_in_clip_s=+video.currentTime.toFixed(3);r.release_review_status="VERIFIED";save();if(index<rows.length-1)go(index+1);else updateText()}}function outside(){{const r=cur();r.release_in_clip=false;r.release_time_in_clip_s=null;r.release_review_status="VERIFIED";save();if(index<rows.length-1)go(index+1);else updateText()}}
document.querySelector("#mark").onclick=mark;document.querySelector("#outside").onclick=outside;document.querySelector("#prev").onclick=()=>go(index-1);document.querySelector("#next").onclick=()=>go(index+1);slider.oninput=e=>go(+e.target.value);document.querySelector("#clear").onclick=()=>{{Object.assign(cur(),{{release_in_clip:null,release_time_in_clip_s:null,release_review_status:"TODO"}});save();updateText()}};
function stepFrame(delta){{video.pause();video.currentTime=Math.max(0,Math.min(video.duration||Infinity,video.currentTime+delta/cur().fps));updateFrameText()}}document.querySelector("#frameBack").onclick=()=>stepFrame(-1);document.querySelector("#frameForward").onclick=()=>stepFrame(1);video.ontimeupdate=updateFrameText;video.onseeked=updateFrameText;
document.querySelector("#export").onclick=()=>{{const missing=rows.filter(r=>r.release_review_status!=="VERIFIED").length;if(missing&&!confirm("还有 "+missing+" 条未补录，仍导出草稿？"))return;const blob=new Blob([JSON.stringify(rows,null,2)],{{type:"application/json"}}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=missing?"batch29_release_repair_incomplete.json":"batch29_release_repair_verified.json";a.click();URL.revokeObjectURL(url)}};
document.querySelector("#import").onchange=e=>{{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{{const x=JSON.parse(rd.result);if(!Array.isArray(x)||x.length!==EXPECTED)throw Error("应有 "+EXPECTED+" 条");rows=x;save();render()}};rd.readAsText(f)}};document.onkeydown=e=>{{if(e.key==="ArrowLeft"){{e.preventDefault();stepFrame(-1)}}if(e.key==="ArrowRight"){{e.preventDefault();stepFrame(1)}}if(e.key==="ArrowUp"){{e.preventDefault();go(index-1)}}if(e.key==="ArrowDown"){{e.preventDefault();go(index+1)}}if(e.key.toLowerCase()==="r")mark();if(e.key.toLowerCase()==="o")outside()}};render();
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    rows = []
    for row in labels:
        if row.get("event_label") == "SHOT" and row.get("release_in_clip") is True:
            repaired = dict(row)
            capture = cv2.VideoCapture(str(args.output.parent / row["video"]))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            capture.release()
            if fps <= 0:
                raise RuntimeError(f"Cannot read FPS: {row['video']}")
            repaired["fps"] = fps
            repaired["release_time_in_clip_s"] = None
            repaired["release_in_clip"] = None
            repaired["release_review_status"] = "TODO"
            rows.append(repaired)
    if len(rows) != 52:
        raise ValueError(f"Expected 52 in-clip shots, found {len(rows)}")
    args.output.write_text(page(rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
