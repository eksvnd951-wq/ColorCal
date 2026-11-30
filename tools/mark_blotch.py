# 얼룩 표시 도구 — 보정된 사진 위에 얼룩진 곳을 붓으로 칠하면 colorcal/logs/blotch_marks.json 에 바로 저장된다.
# 실행: python colorcal/tools/mark_blotch.py --cal <보정 결과 폴더(_calibrated)> [--before <맞추기 전 사진 폴더>] [--port 8503]
#       → http://127.0.0.1:8503 (이 PC 안에서만 열림). --cal 폴더의 report.csv와 corrected/*_cal.jpg를 읽는다.
# 저장 형식: {"<사진>_cal.jpg": {"strokes": [{"r": 반지름px, "erase": bool, "pts": [[x, y], ...]}], "memo": "..."}}
#   좌표는 2000×1500 보정 사진의 픽셀. 획은 순서대로 칠하고(erase 는 지움) 굵기는 2r.
import argparse
import csv
import json
import os
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

CAL = None              # --cal: 보정 결과 폴더 (report.csv, corrected/*_cal.jpg)
BEFORE = None           # --before: 비교용 '맞추기 전' 사진 폴더 (선택, 같은 파일 이름)
OUT = Path(__file__).resolve().parents[1] / "logs" / "blotch_marks.json"   # --out
LOCK = threading.Lock()


def times():
    t = {}
    try:
        with open(CAL / "report.csv", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    d = datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S") + timedelta(seconds=30)
                    t[Path(row.get("file") or row["File"]).stem] = d.strftime("%m/%d %H:%M")
                except (KeyError, ValueError):
                    pass
    except (OSError, UnicodeDecodeError):
        pass
    return t


def items():
    t = times()
    out = []
    for p in sorted((CAL / "corrected").glob("*_cal.jpg")):
        stem = p.name[: -len("_cal.jpg")]
        out.append({"name": p.name, "stem": stem, "time": t.get(stem, ""), "before": BEFORE is not None and (BEFORE / p.name).is_file()})
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/list":
            return self._json(items())
        if path == "/api/marks":
            with LOCK:
                return self._json(json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {})
        for pre, folder in (("/img/final/", CAL / "corrected"), ("/img/before/", BEFORE)):
            if folder is not None and path.startswith(pre):
                name = path[len(pre):]
                f = folder / name
                if Path(name).name == name and name.endswith("_cal.jpg") and f.is_file():
                    return self._send(200, f.read_bytes(), "image/jpeg")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/marks":
            return self._send(404, b"not found", "text/plain")
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
        except ValueError:
            return self._json({"ok": False}, 400)
        with LOCK:
            OUT.parent.mkdir(parents=True, exist_ok=True)
            tmp = OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, OUT)
        self._json({"ok": True})


PAGE = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>얼룩 표시</title>
<style>
:root{--bg:#17191b;--panel:#222528;--ink:#e9eaeb;--muted:#9aa0a6;--line:#34383c;--acc:#ff5a5a;--sel:#33404a}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);font:13px/1.45 "Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif}
#app{display:grid;grid-template-columns:170px 1fr;grid-template-rows:auto 1fr;height:100vh}
#bar{grid-column:1 / 3;display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;padding:6px 10px;background:var(--panel);border-bottom:1px solid var(--line)}
#bar button{background:#30353a;color:var(--ink);border:1px solid #474c52;border-radius:5px;padding:3px 9px;font:inherit;cursor:pointer}
#bar button:hover{background:#3a4046}
#bar button.on{background:#1f5d8a;border-color:#2f7fb8}
#title{min-width:150px;text-align:center}
#size{width:90px;vertical-align:middle}
#memo{flex:1 1 160px;min-width:120px;background:#1a1c1e;color:var(--ink);border:1px solid #474c52;border-radius:5px;padding:4px 8px;font:inherit}
#status{color:var(--muted);min-width:56px}
#list{overflow:auto;background:var(--panel);border-right:1px solid var(--line)}
#list button{display:flex;align-items:center;justify-content:space-between;gap:6px;width:100%;padding:7px 10px;border:0;border-bottom:1px solid var(--line);background:none;color:var(--ink);text-align:left;cursor:pointer;font:inherit}
#list button:hover{background:#2b2f33}
#list button.on{background:var(--sel)}
#list small{display:block;color:var(--muted);font-size:11px}
#list .n{color:var(--acc);font-weight:700;font-size:12px;white-space:nowrap}
#view{position:relative;overflow:hidden}
#cv{position:absolute;inset:0;width:100%;height:100%;cursor:none;touch-action:none}
#tag{position:absolute;left:10px;top:8px;padding:2px 8px;border-radius:4px;background:#000b;color:#ffd54f;font-weight:700;display:none;pointer-events:none}
#help{position:absolute;left:10px;bottom:8px;padding:5px 9px;border-radius:5px;background:#000b;color:#cfd3d6;font-size:12px;pointer-events:none}
</style>
</head>
<body>
<div id="app">
  <div id="bar">
    <button id="prev" title="이전 사진 (←)">◀</button>
    <b id="title">불러오는 중…</b>
    <button id="next" title="다음 사진 (→)">▶</button>
    <label>붓 <input id="size" type="range" min="2" max="80" value="12"></label>
    <button id="paint" class="on">칠하기</button>
    <button id="erase">지우개 (E)</button>
    <button id="undo">되돌리기</button>
    <button id="clear">이 사진 표시 지우기</button>
    <button id="hide">표시 숨기기 (H)</button>
    <button id="before">보정 전 (B)</button>
    <button id="fit">화면 맞춤 (0)</button>
    <input id="memo" placeholder="이 사진 메모 (선택)">
    <span id="status"></span>
  </div>
  <div id="list"></div>
  <div id="view">
    <canvas id="cv"></canvas>
    <div id="tag">보정 전 (차트만)</div>
    <div id="help">좌클릭 드래그: 칠하기 · 휠: 확대 · 우클릭/스페이스+드래그: 이동 · [ ]: 붓 크기 · Ctrl+Z: 되돌리기 · ← →: 사진 넘기기</div>
  </div>
</div>
<script>
const $=id=>document.getElementById(id);
const cv=$('cv'), ctx=cv.getContext('2d');
const mask=document.createElement('canvas'), mctx=mask.getContext('2d');
const V=Date.now();
let items=[], idx=0, marks={}, img=null, imgB=null, loading=true;
let scale=1, ox=0, oy=0, fitted=false, moved=false;
let mode='paint', size=12, hide=false, before=false, space=false;
let mouse=null, cur=null, pan=null, saveT=null;

function rec(){const n=items[idx].name; return marks[n]||(marks[n]={strokes:[],memo:''});}
function view(){const r=cv.getBoundingClientRect(); return {W:r.width,H:r.height};}
function pos(e){const r=cv.getBoundingClientRect(); return {x:e.clientX-r.left,y:e.clientY-r.top};}
function toImg(p){return [Math.round((p.x-ox)/scale*10)/10, Math.round((p.y-oy)/scale*10)/10];}
function fit(){
  if(!img) return; const {W,H}=view();
  if(W<10||H<10){fitted=false; return;}
  scale=Math.min(W/img.naturalWidth,H/img.naturalHeight);
  ox=(W-img.naturalWidth*scale)/2; oy=(H-img.naturalHeight*scale)/2; fitted=true; moved=false; draw();
}
function strokeOn(s,from){
  mctx.globalCompositeOperation=s.erase?'destination-out':'source-over';
  mctx.strokeStyle=mctx.fillStyle='#ff2d2d'; mctx.lineWidth=2*s.r; mctx.lineCap='round'; mctx.lineJoin='round';
  const P=s.pts;
  if(P.length===1){mctx.beginPath(); mctx.arc(P[0][0],P[0][1],s.r,0,Math.PI*2); mctx.fill(); return;}
  const a=Math.max(0,from-1);
  mctx.beginPath(); mctx.moveTo(P[a][0],P[a][1]);
  for(let i=a+1;i<P.length;i++) mctx.lineTo(P[i][0],P[i][1]);
  mctx.stroke();
}
function redrawMask(){
  if(!img) return;
  if(mask.width!==img.naturalWidth||mask.height!==img.naturalHeight){mask.width=img.naturalWidth; mask.height=img.naturalHeight;}
  mctx.globalCompositeOperation='source-over'; mctx.clearRect(0,0,mask.width,mask.height);
  const m=marks[items[idx].name]; if(m) for(const s of m.strokes) strokeOn(s,0);
}
function draw(){
  const {W,H}=view(), d=window.devicePixelRatio||1, w=Math.round(W*d), h=Math.round(H*d);
  if(cv.width!==w||cv.height!==h){cv.width=w; cv.height=h;}
  ctx.setTransform(1,0,0,1,0,0); ctx.fillStyle='#0d0e0f'; ctx.fillRect(0,0,w,h);
  const showB=before&&imgB&&imgB.naturalWidth, src=showB?imgB:img;
  if(src&&src.naturalWidth){
    ctx.setTransform(d*scale,0,0,d*scale,d*ox,d*oy);
    ctx.imageSmoothingEnabled=scale<1.5;
    ctx.drawImage(src,0,0);
    if(!hide){ctx.globalAlpha=0.38; ctx.drawImage(mask,0,0); ctx.globalAlpha=1;}
  }
  ctx.setTransform(d,0,0,d,0,0);
  if(mouse&&!pan){
    ctx.beginPath(); ctx.arc(mouse.x,mouse.y,Math.max(1.5,size*scale),0,Math.PI*2);
    ctx.lineWidth=3; ctx.strokeStyle='rgba(0,0,0,.55)'; ctx.stroke();
    ctx.lineWidth=1.4; ctx.strokeStyle=mode==='erase'?'#5cc8ff':'#ffffff'; ctx.stroke();
  }
  $('tag').style.display=showB?'block':'none';
}
function count(n){const m=marks[n]; return m?m.strokes.filter(s=>!s.erase).length:0;}
function renderList(){
  const L=$('list'); L.innerHTML='';
  items.forEach((it,i)=>{
    const b=document.createElement('button'); if(i===idx) b.className='on';
    const c=count(it.name), memo=marks[it.name]&&(marks[it.name].memo||'').trim();
    b.innerHTML=`<span>${it.time||it.stem}<small>${it.stem}</small></span><span class="n">${c?'● '+c:''}${memo?' ✎':''}</span>`;
    b.onclick=()=>load(i); L.appendChild(b);
  });
}
function load(i){
  idx=(i+items.length)%items.length; const it=items[idx];
  $('title').textContent=`${it.time} · ${it.stem} (${idx+1}/${items.length})`;
  $('memo').value=(marks[it.name]&&marks[it.name].memo)||'';
  renderList(); loading=true; imgB=null;
  const im=new Image();
  im.onload=()=>{if(items[idx].name!==it.name) return; img=im; loading=false; redrawMask(); if(!fitted) fit(); else draw();};
  im.src='/img/final/'+encodeURIComponent(it.name)+'?v='+V;
  if(it.before){const b=new Image(); b.onload=()=>{if(items[idx].name===it.name){imgB=b; draw();}}; b.src='/img/before/'+encodeURIComponent(it.name)+'?v='+V;}
}
function clean(){for(const k of Object.keys(marks)){const m=marks[k]; if(!m.strokes.length&&!(m.memo||'').trim()) delete marks[k];}}
function save(){
  $('status').textContent='저장 중…'; clearTimeout(saveT);
  saveT=setTimeout(async()=>{
    clean();
    try{const r=await fetch('/api/marks',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(marks)});
        $('status').textContent=r.ok?'저장됨 ✓':'저장 실패';}
    catch(e){$('status').textContent='저장 실패';}
  },250);
}
function setSize(v){size=Math.max(2,Math.min(80,v)); $('size').value=size; draw();}
function setMode(m){mode=m; $('paint').classList.toggle('on',m==='paint'); $('erase').classList.toggle('on',m==='erase'); draw();}
function toggleHide(){hide=!hide; $('hide').classList.toggle('on',hide); draw();}
function toggleBefore(){before=!before; $('before').classList.toggle('on',before); draw();}
function changed(){redrawMask(); draw(); save(); renderList();}
function undo(){const m=marks[items[idx].name]; if(m&&m.strokes.length){m.strokes.pop(); changed();}}

cv.addEventListener('contextmenu',e=>e.preventDefault());
cv.addEventListener('pointerdown',e=>{
  const p=pos(e); mouse=p; try{cv.setPointerCapture(e.pointerId);}catch(_){}
  if(e.button===1||e.button===2||space){pan={x:p.x,y:p.y,ox,oy}; draw(); return;}
  if(e.button!==0||loading||!img) return;
  cur={r:size,erase:mode==='erase',pts:[toImg(p)]};
  rec().strokes.push(cur); strokeOn(cur,0); draw();
});
cv.addEventListener('pointermove',e=>{
  const p=pos(e); mouse=p;
  if(pan){ox=pan.ox+p.x-pan.x; oy=pan.oy+p.y-pan.y; moved=true;}
  else if(cur){const q=toImg(p), l=cur.pts[cur.pts.length-1];
    if(Math.hypot(q[0]-l[0],q[1]-l[1])>=Math.max(0.8,cur.r*0.2)){cur.pts.push(q); strokeOn(cur,cur.pts.length-1);}}
  draw();
});
function end(){if(cur){cur=null; save(); renderList();} pan=null; draw();}
cv.addEventListener('pointerup',end); cv.addEventListener('pointercancel',end);
cv.addEventListener('pointerleave',()=>{mouse=null; draw();});
cv.addEventListener('wheel',e=>{
  e.preventDefault(); if(!img) return;
  const p=pos(e), {W,H}=view(), fs=Math.min(W/img.naturalWidth,H/img.naturalHeight);
  const ns=Math.min(40,Math.max(fs*0.5,scale*Math.exp(-e.deltaY*0.0015)));
  ox=p.x-(p.x-ox)*ns/scale; oy=p.y-(p.y-oy)*ns/scale; scale=ns; moved=true; draw();
},{passive:false});
addEventListener('keydown',e=>{
  if(document.activeElement===$('memo')){if(e.key==='Escape'||e.key==='Enter') $('memo').blur(); return;}
  const c=e.code;
  if(c==='Space'){space=true; e.preventDefault(); return;}
  if((e.ctrlKey||e.metaKey)&&c==='KeyZ'){e.preventDefault(); undo(); return;}
  if(c==='ArrowRight'||c==='KeyD') load(idx+1);
  else if(c==='ArrowLeft'||c==='KeyA') load(idx-1);
  else if(c==='BracketLeft') setSize(size-2);
  else if(c==='BracketRight') setSize(size+2);
  else if(c==='KeyE') setMode(mode==='erase'?'paint':'erase');
  else if(c==='KeyH') toggleHide();
  else if(c==='KeyB') toggleBefore();
  else if(c==='Digit0'||c==='Numpad0') fit();
  else return;
  e.preventDefault();
});
addEventListener('keyup',e=>{if(e.code==='Space') space=false;});
new ResizeObserver(()=>{if(!fitted||!moved) fit(); else draw();}).observe($('view'));
document.addEventListener('click',e=>{const b=e.target.closest('button'); if(b) b.blur();});
$('size').oninput=e=>setSize(+e.target.value); $('size').onchange=e=>e.target.blur();
$('paint').onclick=()=>setMode('paint'); $('erase').onclick=()=>setMode('erase');
$('undo').onclick=undo; $('hide').onclick=toggleHide; $('before').onclick=toggleBefore; $('fit').onclick=fit;
$('prev').onclick=()=>load(idx-1); $('next').onclick=()=>load(idx+1);
$('clear').onclick=()=>{const m=marks[items[idx].name]; if(m&&m.strokes.length&&confirm('이 사진의 표시를 모두 지울까요?')){m.strokes=[]; changed();}};
$('memo').addEventListener('input',e=>{rec().memo=e.target.value; save();});
$('memo').addEventListener('change',renderList);
(async()=>{
  try{items=await (await fetch('/api/list')).json(); marks=await (await fetch('/api/marks')).json();}
  catch(e){$('title').textContent='불러오기 실패'; return;}
  if(!items.length){$('title').textContent='사진 없음'; return;}
  window.__marks=()=>marks;
  load(0);
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", type=Path, required=True, help="보정 결과 폴더 (report.csv, corrected/*_cal.jpg)")
    ap.add_argument("--before", type=Path, help="비교용 '맞추기 전' 사진 폴더 (선택)")
    ap.add_argument("--out", type=Path, default=OUT, help="표시 저장 파일 (기본: colorcal/logs/blotch_marks.json)")
    ap.add_argument("--port", type=int, default=8503)
    a = ap.parse_args()
    CAL, BEFORE, OUT = a.cal, a.before, a.out
    print(f"blotch marker: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
