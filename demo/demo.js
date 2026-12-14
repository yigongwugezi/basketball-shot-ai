// Illustrative coordinates only. This public demo contains no diagnostic rules.
const topics = [
 ['动作先后','从持球看到随挥。','先找到下蹲最低点，再看球何时离手。','在原视频里慢放起身到出手这一段。','比较用时请用原速视频。',0,1],
 ['球与腿的配合','下蹲时，球往哪里走？','从最低点往后看，留意起身时球是否一起上升。','再往前拖一点，看球中间有没有回落。','',.2,.72],
 ['下蹲与回升','找到膝盖最弯的一刻。','对照前后两帧，看身体怎样转为上升。','从侧面拍全双脚和膝盖。','',.1,.6],
 ['最低点球位','下蹲到底时，球举到哪里？','在同一帧里，对照球、胸口和头部。','暂停在最低点，查看自己的球位。','',.28,.43],
 ['腿臂衔接','看伸膝与伸臂的先后。','从身体开始上升，看到投篮臂伸展。','从侧面拍清投篮一侧的手臂和腿。','',.4,.82],
 ['出手手臂','从离手前看到收手。','慢放这一段，看投篮臂怎样伸展。','拍摄时让肩、肘和手腕留在画面里。','',.6,.9],
 ['出手与身体上升','比较离手和身体升高的时刻。','用骨盆在画面中的最高位置作为参照。','在自己的视频中找出两个时刻，看哪个在前。','',.48,1],
 ['上身姿态变化','从下蹲最低点看到离手。','看肩膀与髋部的连线怎样倾斜。','用同一机位再拍一球，对比上身位置。','',.3,.85]
];
const $ = id => document.getElementById(id);
let selected=0, progress=0, playing=false, previous=0, raf=0;
const poses=[[[200,165],[203,202],[195,259],[223,294],[201,334],[235,228],[265,213]],[[198,191],[199,224],[177,273],[232,292],[201,334],[234,249],[264,213]],[[211,151],[210,187],[202,246],[223,285],[211,329],[253,198],[266,153]],[[220,109],[218,144],[215,207],[220,262],[217,304],[255,120],[281,77]],[[220,120],[218,155],[215,218],[220,273],[217,315],[255,130],[281,87]]];
function draw(){
 const topic=topics[selected], t=topic[5]+progress*(topic[6]-topic[5]);
 const pos=t*(poses.length-1), lo=Math.min(poses.length-2,Math.floor(pos)), k=pos-lo;
 const p=poses[lo].map((xy,i)=>xy.map((v,j)=>v+(poses[lo+1][i][j]-v)*k));
 const line=(ids,color,width=9)=>`<polyline points="${ids.map(i=>p[i].join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
 const b=t<.73?[p[6][0]+8,p[6][1]-13]:[p[6][0]+8+(t-.73)*340,p[6][1]-13-(t-.73)*180];
 $('figure').innerHTML=line([1,2,3,4],'#244fb3')+line([1,5,6],'#bd4c16')+`<circle cx="${p[0][0]}" cy="${p[0][1]}" r="19" fill="#244fb3"/><path d="M${p[4][0]-8} ${p[4][1]}h29" stroke="#173653" stroke-width="9" stroke-linecap="round"/>`+p.slice(1).map(xy=>`<circle cx="${xy[0]}" cy="${xy[1]}" r="5" fill="white" stroke="#173653" stroke-width="2"/>`).join('')+`<circle cx="${b[0]}" cy="${b[1]}" r="13" fill="#d9672d" stroke="#79380f" stroke-width="2"/>`;
 $('progress').value=Math.round(progress*100);$('phase').textContent=`${topic[0]} · ${Math.round(progress*100)}% 示意进度`;
}
function stop(){playing=false;cancelAnimationFrame(raf);$('play').textContent='播放示意';}
function tick(now){if(!playing)return;progress=Math.min(1,progress+(now-previous)/3000);previous=now;draw();if(progress>=1)stop();else raf=requestAnimationFrame(tick);}
function choose(i){stop();selected=i;progress=0;const item=topics[i];['angle-title','look','meaning','cue','limit'].forEach((id,j)=>$(id).textContent=item[j]);document.querySelectorAll('#angles button').forEach((button,j)=>button.setAttribute('aria-pressed',String(i===j)));draw();}
topics.forEach((item,i)=>{const button=document.createElement('button');button.type='button';button.textContent=item[0];button.addEventListener('click',()=>choose(i));$('angles').append(button);});
$('play').addEventListener('click',()=>{if(playing)return stop();if(progress>=1)progress=0;playing=true;previous=performance.now();$('play').textContent='暂停示意';raf=requestAnimationFrame(tick);});
$('restart').addEventListener('click',()=>{stop();progress=0;draw();});
$('progress').addEventListener('input',event=>{stop();progress=Number(event.target.value)/100;draw();});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
choose(0);
