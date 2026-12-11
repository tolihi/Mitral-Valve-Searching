"""Local browser tool: drag a box on an echo frame -> SAM 2.1 returns a *named* mask.

Why this exists: SAM 2.1 cannot decide by itself that a region is the mitral valve or the fossa
ovalis (see docs/report.md). A human can decide in one glance and one drag. This tool turns that
drag into a class-labelled mask (1 = mitral_valve, 2 = fossa_ovalis, 3 = other) plus an overlay,
and appends a row to records.csv, so the result can go straight into training or review.

Run:
    python annotate_server.py --images D:\\APP\\CLAW\\echo-sam\\data\\SR-TEE\\TEE\\real_cases_data_frames
    then open http://127.0.0.1:8123

Controls: drag = box, 1/2/3 = class, Enter = segment+save, N/P = next/prev image, Backspace = clear.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(r"D:\APP\CLAW\echo-sam")
CLASSES = {1: "mitral_valve", 2: "fossa_ovalis", 3: "other"}
COLORS = {1: (60, 60, 255), 2: (60, 220, 60), 3: (255, 170, 40)}

STATE: dict = {"sp": None, "images": [], "out": None, "lock": threading.Lock()}


def load_predictor(model: str, imgsz: int, device: str):
    import torch
    from ultralytics.models.sam import SAM2Predictor

    sp = SAM2Predictor(
        overrides=dict(model=model, task="segment", mode="predict", imgsz=imgsz,
                       conf=0.0, device=device, verbose=False, retina_masks=True, save=False)
    )
    sp.setup_model()
    torch.set_grad_enabled(False)
    return sp


def imread(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode() if ok else ""


def segment(path: Path, items: list[dict]) -> dict:
    sp = STATE["sp"]
    img = imread(path)
    if img is None:
        return {"error": f"cannot read {path}"}
    h, w = img.shape[:2]
    label = np.zeros((h, w), np.uint8)
    stats = []
    with STATE["lock"]:
        sp.set_image(img)
        for it in items:
            cls = int(it.get("cls", 3))
            if "box" in it and it["box"]:
                b = [float(v) for v in it["box"]]
                r = sp(bboxes=np.array([b], np.float32), verbose=False)[0]
            elif it.get("points"):
                pts = np.array([p for p in it["points"]], np.float32)
                labs = np.ones(len(pts), np.int32)
                r = sp(points=pts, labels=labs, verbose=False)[0]
            else:
                continue
            if r.masks is None or not len(r.masks):
                stats.append({"cls": cls, "score": 0.0, "area_pct": 0.0})
                continue
            m = r.masks.data.cpu().numpy()[0] > 0.5
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            label[m] = cls
            stats.append({"cls": cls, "score": round(float(r.boxes.conf[0]), 3),
                          "area_pct": round(100 * float(m.mean()), 2)})
        sp.reset_image()

    vis = img.copy()
    for k, col in COLORS.items():
        m = label == k
        if not m.any():
            continue
        vis[m] = (0.55 * vis[m] + 0.45 * np.array(col, np.uint8)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, col, 2, cv2.LINE_AA)
    return {"mask": png_b64(label), "overlay": png_b64(vis), "stats": stats, "w": w, "h": h}


def save(path: Path, label_b64: str, stats: list[dict], cls_names: list[str]) -> str:
    out = STATE["out"]
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    stem = path.stem
    raw = base64.b64decode(label_b64)
    label = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if label is None:
        return "bad mask"
    (out / "masks" / f"{stem}.png").write_bytes(raw)
    img = imread(path)
    vis = img.copy()
    for k, col in COLORS.items():
        m = label == k
        if not m.any():
            continue
        vis[m] = (0.55 * vis[m] + 0.45 * np.array(col, np.uint8)).astype(np.uint8)
    cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(out / "overlays" / f"{stem}.jpg"))
    rec = out / "records.csv"
    new = not rec.exists()
    with open(rec, "a", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["image", "classes", "detail"])
        wr.writerow([str(path), "|".join(cls_names), json.dumps(stats)])
    return "saved"


def save_empty(path: Path) -> str:
    """Record a frame with no target (a negative sample for the training set)."""
    out = STATE["out"]
    (out / "masks").mkdir(parents=True, exist_ok=True)
    img = imread(path)
    if img is None:
        return f"cannot read {path}"
    label = np.zeros(img.shape[:2], np.uint8)
    ok, buf = cv2.imencode(".png", label)
    if not ok:
        return "encode failed"
    (out / "masks" / f"{path.stem}.png").write_bytes(buf.tobytes())
    cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(str(out / "overlays" / f"{path.stem}.jpg"))
    rec = out / "records.csv"
    new = not rec.exists()
    with open(rec, "a", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["image", "classes", "detail"])
        wr.writerow([str(path), "", "[]"])
    return "empty saved"


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>echo 提示标注</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui,Segoe UI,sans-serif}
#bar{padding:8px;background:#1b1b1b;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#bar button,#bar select{background:#2a2a2a;color:#eee;border:1px solid #444;padding:4px 8px;border-radius:4px}
#bar button:hover{background:#3a3a3a}
#wrap{position:relative;display:inline-block;margin:8px}
#cv,#ov{position:absolute;left:0;top:0}
#cv{border:1px solid #333}
#hint{color:#888;font-size:12px}
#status{color:#6c6}
</style></head><body>
<div id=bar>
  <button onclick="prev()">◀ P</button>
  <button onclick="next()">N ▶</button>
  <span id=counter></span>
  <select id=cls>
    <option value=1>1 mitral_valve</option>
    <option value=2>2 fossa_ovalis</option>
    <option value=3>3 other</option>
  </select>
  <button onclick="send()">分割并保存 (Enter)</button>
  <button onclick="emptyFrame()">空帧·无目标 (S)</button>
  <button onclick="clearBox()">清空 (Backspace)</button>
  <span id=status></span>
  <span id=hint>拖框 → Enter。掩膜存到 out_annot/</span>
</div>
<div id=wrap>
  <img id=im style="display:none">
  <canvas id=cv></canvas>
  <canvas id=ov></canvas>
</div>
<script>
let list=[], idx=0, box=null, start=null, W=0, H=0, scale=1;
const cv=document.getElementById('cv'), ov=document.getElementById('ov'), im=document.getElementById('im'),
      wrap=document.getElementById('wrap');
const ctx=cv.getContext('2d'), octx=ov.getContext('2d');
fetch('/api/list').then(r=>r.json()).then(d=>{list=d.images; idx=0; load();});
function load(){
  if(!list.length) return;
  const p=list[idx];
  document.getElementById('counter').textContent=(idx+1)+'/'+list.length+'  '+p.split('/').pop();
  fetch('/img?p='+encodeURIComponent(p)).then(r=>r.blob()).then(b=>{
    const u=URL.createObjectURL(b); im.onload=()=>{
      W=im.naturalWidth; H=im.naturalHeight;
      scale=Math.min(1, 1100/W); 
      cv.width=W; cv.height=H; cv.style.width=(W*scale)+'px'; cv.style.height=(H*scale)+'px';
      ov.width=W; ov.height=H; ov.style.width=(W*scale)+'px'; ov.style.height=(H*scale)+'px';
      wrap.style.width=(W*scale)+'px'; wrap.style.height=(H*scale)+'px';
      ctx.drawImage(im,0,0); octx.clearRect(0,0,W,H); box=null;
      document.getElementById('status').textContent='';
    }; im.src=u;
  });
}
function toImg(e){const r=cv.getBoundingClientRect();return [ (e.clientX-r.left)/scale, (e.clientY-r.top)/scale ];}
cv.onmousedown=e=>{start=toImg(e);box=null;};
cv.onmousemove=e=>{if(!start)return; const p=toImg(e); drawBox([start[0],start[1],p[0],p[1]]);};
cv.onmouseup=e=>{if(!start)return; const p=toImg(e); box=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])]; start=null; drawBox(box);};
cv.onmouseleave=()=>{start=null;};
function drawBox(b){octx.clearRect(0,0,W,H); if(!b)return; octx.strokeStyle='#ffd400'; octx.lineWidth=2; octx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
function clearBox(){box=null; octx.clearRect(0,0,W,H);}
function send(){
  if(!box){document.getElementById('status').textContent='先拖一个框'; return;}
  const cls=parseInt(document.getElementById('cls').value);
  const body={path:list[idx], items:[{box:box, cls:cls}]};
  document.getElementById('status').textContent='分割中…';
  fetch('/api/segment',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    .then(r=>r.json()).then(d=>{
      if(d.error){document.getElementById('status').textContent=d.error;return;}
      const img=new Image(); img.onload=()=>{octx.clearRect(0,0,W,H); octx.drawImage(img,0,0);};
      img.src='data:image/png;base64,'+d.overlay;
      fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({path:list[idx], mask:d.mask, stats:d.stats, cls:[d.stats.map(s=>s.cls)]})})
        .then(r=>r.json()).then(s=>{document.getElementById('status').textContent=s.msg+' '+JSON.stringify(d.stats);});
    });
}
function emptyFrame(){
  fetch('/api/save_empty',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({path:list[idx]})})
    .then(r=>r.json()).then(s=>{
      document.getElementById('status').textContent='已记为负样本（无目标）';
      next();
    });
}
function next(){if(idx<list.length-1){idx++;load();}}
function prev(){if(idx>0){idx--;load();}}
document.onkeydown=e=>{
  if(e.key==='Enter'){send();}
  else if(e.key==='Backspace'){clearBox();}
  else if(e.key==='s'||e.key==='S'){emptyFrame();}
  else if(e.key==='n'||e.key==='N'){next();}
  else if(e.key==='p'||e.key==='P'){prev();}
  else if('123'.includes(e.key)){document.getElementById('cls').value=e.key;}
};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif u.path == "/api/list":
            imgs = [str(Path(p).relative_to(Path(STATE["root"]))) for p in STATE["images"]]
            self._send(200, json.dumps({"images": imgs}).encode(), "application/json")
        elif u.path == "/img":
            rel = parse_qs(u.query).get("p", [""])[0]
            p = Path(STATE["root"]) / rel
            if not p.exists():
                self._send(404, b"no", "text/plain")
                return
            ext = p.suffix.lower()
            ctype = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
            self._send(200, p.read_bytes(), ctype)
        else:
            self._send(404, b"no", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._send(400, b'{"error":"bad json"}', "application/json")
            return
        if u.path == "/api/segment":
            p = Path(STATE["root"]) / payload["path"]
            res = segment(p, payload.get("items", []))
            self._send(200, json.dumps(res).encode(), "application/json")
        elif u.path == "/api/save":
            p = Path(STATE["root"]) / payload["path"]
            names = [CLASSES.get(s["cls"], "other") for s in payload.get("stats", [])]
            msg = save(p, payload["mask"], payload.get("stats", []), names)
            self._send(200, json.dumps({"msg": msg}).encode(), "application/json")
        elif u.path == "/api/save_empty":
            p = Path(STATE["root"]) / payload["path"]
            msg = save_empty(p)
            self._send(200, json.dumps({"msg": msg, "file": str(STATE["out"] / "masks" / f"{p.stem}.png")}).encode(),
                       "application/json")
        else:
            self._send(404, b"no", "text/plain")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder scanned (recursively) for .jpg/.png")
    ap.add_argument("--out", default=str(ROOT / "out_annot"))
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--sam", default=str(ROOT / "weights" / "sam2.1_b.pt"))
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.images)
    imgs = sorted([p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if args.limit:
        imgs = imgs[: args.limit]
    STATE["root"] = str(root)
    STATE["images"] = imgs
    STATE["out"] = Path(args.out)
    STATE["out"].mkdir(parents=True, exist_ok=True)
    STATE["sp"] = load_predictor(args.sam, args.imgsz, args.device)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"{len(imgs)} images from {root}")
    print(f"open http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
