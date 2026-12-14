"""Build a no-install, browser-based click annotator for the 32-item pilot."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ITEMS_CSV = HERE / "contact_reportability_items_v0_1.csv"
OUT = Path(r"local/experiments/contact_reportability_annotator_v0_1")
FORBIDDEN = {"visibility", "ball_x", "ball_y", "x", "y"}

HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>接触时刻球位试标</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px system-ui;background:#111;color:#eee}header,main{max-width:1200px;margin:auto;padding:14px}header{position:sticky;top:0;background:#111;z-index:3;border-bottom:1px solid #444}.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.thumbs{display:grid;grid-template-columns:repeat(9,1fr);gap:5px;margin:12px 0}.thumb{border:3px solid transparent;background:#222;color:#ddd;padding:2px;cursor:pointer}.thumb.active{border-color:#38bdf8}.thumb img{width:100%;display:block}.thumb:disabled{opacity:.25}.viewer{position:relative;display:inline-block;max-width:100%;background:#000}.viewer img{display:block;max-width:100%;max-height:58vh}.mark{position:absolute;width:22px;height:22px;border:2px solid #f33;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none}.mark:before,.mark:after{content:"";position:absolute;background:#f33}.mark:before{width:28px;height:2px;left:-5px;top:8px}.mark:after{width:2px;height:28px;left:8px;top:-5px}fieldset{margin:12px 0;border:1px solid #555}label{margin-right:12px}button,select,input,textarea{font:inherit;padding:7px}button{cursor:pointer}.primary{background:#0284c7;color:white;border:0}.danger{color:#fca5a5}.ok{color:#86efac}.grow{flex:1}textarea{width:100%}#status{min-height:24px}.hint{color:#aaa;font-size:14px}
</style>
<header><div class="row"><b id="progress"></b><label>标注者 <input id="annotator" value="ANNOTATOR_A" size="14"></label><button id="prev">上一条</button><button id="next">下一条</button><button id="export">导出 CSV</button></div><div id="status"></div></header>
<main>
  <p>先选击球主帧，再判断事件和球位。若球位可报告，直接点击下方大图里的球；不要猜测看不见的坐标。</p>
  <div id="thumbs" class="thumbs"></div>
  <div class="viewer"><img id="large" alt="当前原始帧"><i id="mark" class="mark" hidden></i></div>
  <fieldset><legend>1. 事件是否成立</legend>
    <label><input type="radio" name="event" value="YES">确认有击球</label><label><input type="radio" name="event" value="NO">没有击球</label><label><input type="radio" name="event" value="UNCERTAIN">无法确定</label><label><input type="radio" name="event" value="SKIP_MEDIA">视频有问题</label>
    <div class="row"><label>最早帧 <select id="emin"></select></label><label>最晚帧 <select id="emax"></select></label><span>主帧：<b id="primaryFrame">未选择</b></span></div>
  </fieldset>
  <fieldset><legend>2. 主帧球位是否可报告</legend>
    <label><input type="radio" name="reportability" value="REPORTABLE">能可靠点出球</label><label><input type="radio" name="reportability" value="UNREPORTABLE">看不清，不能可靠定位</label><label><input type="radio" name="reportability" value="UNCERTAIN">无法判断</label>
    <div class="row"><span>坐标：<b id="coords">未点击</b></span><label>点击含义 <select id="semantics"><option value="BALL_CENTER">球心</option><option value="BLUR_MIDPOINT">模糊轨迹中点</option></select></label><label>大致误差半径（像素）<input id="radius" type="number" min="0" step="1" size="5" value="5"></label></div>
    <div class="row"><label>看不清/无法判断的主要原因 <select id="reason"><option value="">请选择</option><option value="OCCLUDED">被人、球拍或物体挡住</option><option value="OUT_OF_FRAME">球在画面外</option><option value="MOTION_BLUR">运动模糊</option><option value="TOO_SMALL_OR_COMPRESSED">球太小或视频压缩严重</option><option value="MULTIPLE_CANDIDATES">有多个白点，分不清</option><option value="EVENT_TIME_AMBIGUOUS">无法确定具体击球帧</option><option value="ANNOTATION_POLICY">现有规则不适用</option><option value="OTHER">其他（请写备注）</option></select></label></div>
  </fieldset>
  <label>备注<textarea id="notes" rows="2"></textarea></label>
  <p><button id="save" class="primary">保存并下一条</button></p>
  <p class="hint">结果自动保存在此浏览器；做完后务必点“导出 CSV”。换标注者名字即可建立另一份独立结果。</p>
</main>
<script>
const items=__ITEMS__, fields=['item_id','annotator_id','event','event_frame_min','event_frame_max','primary_event_frame','reportability','ball_x','ball_y','point_semantics','uncertainty_radius_px','reason_code','notes'];
let index=0, point=null;
const $=id=>document.getElementById(id), radios=name=>[...document.querySelectorAll(`input[name=${name}]`)];
const key=()=>`reportability-v01:${$('annotator').value.trim()||'ANONYMOUS'}`;
const loadAll=()=>JSON.parse(localStorage.getItem(key())||'{}');
const saveAll=x=>localStorage.setItem(key(),JSON.stringify(x));
function selected(name){return radios(name).find(x=>x.checked)?.value||''}
function setRadio(name,value){radios(name).forEach(x=>x.checked=x.value===value)}
function chooseFrame(frame){
  const it=items[index], f=it.frames.find(x=>x.number===frame&&x.available); if(!f)return;
  it.primary=frame; $('large').src=f.file; $('primaryFrame').textContent=frame; point=null; $('coords').textContent='未点击'; $('mark').hidden=true;
  if(!$('emin').value)$('emin').value=frame;if(!$('emax').value)$('emax').value=frame;
  document.querySelectorAll('.thumb').forEach(x=>x.classList.toggle('active',Number(x.dataset.frame)===frame));
}
function render(){
  const it=items[index], saved=loadAll()[it.item_id]||{}; it.primary=Number(saved.primary_event_frame)||it.nominal_event_frame;
  $('progress').textContent=`${index+1}/32 · ${it.item_id}`; $('thumbs').innerHTML='';
  it.frames.forEach(f=>{const b=document.createElement('button');b.className='thumb';b.dataset.frame=f.number;b.disabled=!f.available;b.innerHTML=f.available?`<img src="${f.file}">帧 ${f.number}`:`帧 ${f.number}<br>视频范围外`;b.onclick=()=>chooseFrame(f.number);$('thumbs').appendChild(b)});
  for(const id of ['emin','emax']){$(id).innerHTML='<option value="">请选择</option>'+it.frames.filter(f=>f.available).map(f=>`<option>${f.number}</option>`).join('')}
  setRadio('event',saved.event||'');setRadio('reportability',saved.reportability||'');
  $('emin').value=saved.event_frame_min||'';$('emax').value=saved.event_frame_max||'';$('semantics').value=saved.point_semantics||'BALL_CENTER';$('radius').value=saved.uncertainty_radius_px||'5';$('reason').value=saved.reason_code||'';$('notes').value=saved.notes||'';
  chooseFrame(it.primary); if(saved.ball_x!==''&&saved.ball_x!=null){point={x:Number(saved.ball_x),y:Number(saved.ball_y)};showPoint()}
  $('status').textContent=saved.event?'此条已有保存结果':'';$('status').className=saved.event?'ok':'';
}
function showPoint(){const img=$('large'),m=$('mark');$('coords').textContent=`${point.x}, ${point.y}`;m.style.left=`${point.x/img.naturalWidth*100}%`;m.style.top=`${point.y/img.naturalHeight*100}%`;m.hidden=false}
$('large').onclick=e=>{const r=e.target.getBoundingClientRect();point={x:Math.round((e.clientX-r.left)*e.target.naturalWidth/r.width),y:Math.round((e.clientY-r.top)*e.target.naturalHeight/r.height)};showPoint()};
function save(next=true){
  const it=items[index], event=selected('event'), reportability=selected('reportability'); let error='';
  if(!event)error='请选择事件结论';
  else if(event==='YES'&&(!$('emin').value||!$('emax').value||it.primary==null||!reportability))error='事件为 YES 时，请填事件区间、主帧和球位结论';
  else if(event==='YES'&&Number($('emin').value)>Number($('emax').value))error='最早帧不能晚于最晚帧';
  else if(reportability==='REPORTABLE'&&(!point||!$('semantics').value||$('radius').value===''))error='REPORTABLE 时请点击球，并填写点定义和误差半径';
  else if(event==='YES'&&reportability!=='REPORTABLE'&&!$('reason').value)error='不可报告或不确定时请选择原因';
  if(error){$('status').textContent=error;$('status').className='danger';return false}
  const yes=event==='YES', rep=yes?reportability:'';
  const row={item_id:it.item_id,annotator_id:$('annotator').value.trim(),event,event_frame_min:yes?$('emin').value:'',event_frame_max:yes?$('emax').value:'',primary_event_frame:yes?it.primary:'',reportability:rep,ball_x:rep==='REPORTABLE'?point.x:'',ball_y:rep==='REPORTABLE'?point.y:'',point_semantics:rep==='REPORTABLE'?$('semantics').value:'',uncertainty_radius_px:rep==='REPORTABLE'?$('radius').value:'',reason_code:yes&&rep!=='REPORTABLE'?$('reason').value:'',notes:$('notes').value.replace(/\r?\n/g,' ')};
  const all=loadAll();all[it.item_id]=row;saveAll(all);$('status').textContent='已保存';$('status').className='ok';if(next&&index<items.length-1){index++;render()}return true;
}
$('save').onclick=()=>save(true);$('prev').onclick=()=>{if(index){index--;render()}};$('next').onclick=()=>{if(index<items.length-1){index++;render()}};$('annotator').onchange=render;
$('export').onclick=()=>{const all=loadAll(), q=v=>`"${String(v??'').replaceAll('"','""')}"`, csv=[fields.join(','),...items.filter(i=>all[i.item_id]).map(i=>fields.map(f=>q(all[i.item_id][f])).join(','))].join('\r\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));a.download=`contact_reportability_${$('annotator').value.trim()||'anonymous'}.csv`;a.click()};
render();
</script>"""


def main():
    with ITEMS_CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert not (set(reader.fieldnames or ()) & FORBIDDEN), "blind manifest leaks labels"
        rows = list(reader)
    assert len(rows) == 32 and len({row["item_id"] for row in rows}) == 32

    OUT.mkdir(parents=True, exist_ok=True)
    checked = set()
    browser_items = []
    for row in rows:
        video = Path(row["video_path"])
        if video not in checked:
            assert hashlib.sha256(video.read_bytes()).hexdigest().upper() == row["video_sha256"].upper()
            checked.add(video)
        item_dir = OUT / row["item_id"]
        item_dir.mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nominal = int(row["nominal_event_frame"])
        start, end = int(row["window_start_frame"]), int(row["window_end_frame"])
        frames = []
        for number in range(nominal - 4, nominal + 5):
            available = start <= number <= end
            relative = f"{row['item_id']}/frame_{number}.webp"
            if available:
                cap.set(cv2.CAP_PROP_POS_FRAMES, number)
                ok, image = cap.read()
                assert ok, f"cannot decode {row['item_id']} frame {number}"
                assert cv2.imwrite(str(OUT / relative), image, [cv2.IMWRITE_WEBP_QUALITY, 101])
            frames.append({"number": number, "available": available, "file": relative if available else ""})
        cap.release()
        browser_items.append({"item_id": row["item_id"], "nominal_event_frame": nominal, "width": width, "height": height, "frames": frames})

    (OUT / "index.html").write_text(HTML.replace("__ITEMS__", json.dumps(browser_items, ensure_ascii=False)), encoding="utf-8")
    assert (OUT / "index.html").is_file() and sum(1 for _ in OUT.rglob("*.webp")) == sum(f["available"] for i in browser_items for f in i["frames"])
    total = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
    print(f"items={len(browser_items)} frames={sum(1 for _ in OUT.rglob('*.webp'))} bytes={total} page={OUT / 'index.html'}")


if __name__ == "__main__":
    main()
