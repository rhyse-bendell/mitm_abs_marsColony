"""Self-contained 3-D viewer of a run's colony, built from the brick placement log (no network, no dependencies).

``write_viewer(snapshot, events, path)`` writes one HTML file: drag to orbit, wheel to zoom, the slider replays every brick
place/remove event by sim time. ``scripts/render_colony.py`` rebuilds it from a session folder.
"""

from __future__ import annotations

import json
from pathlib import Path

COLOURS = {
    "tan": "#d8c08f", "white": "#f2f2ee", "red": "#c6362f", "pink": "#f08cc0", "brown": "#7a4a26", "light_green": "#8fd14f",
    "clear": "#e8f6ff", "grey": "#9a9ea3", "translucent_blue": "#4aa3df", "dark_green": "#1f6b34", "dark_blue": "#1d3f8f",
    "yellow": "#f2c230", "orange": "#e57a25", "other_colour": "#a35bc9",
}
TRANSLUCENT = ["clear", "translucent_blue"]

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Colony: __TITLE__</title>
<style>
 html,body{margin:0;height:100%;background:#1b1d22;color:#e6e6e6;font:13px system-ui,sans-serif;overflow:hidden}
 #c{display:block;width:100%;height:100%;cursor:grab}
 #panel{position:absolute;left:12px;top:10px;background:rgba(20,22,27,.85);padding:10px 12px;border-radius:8px;max-width:340px}
 #panel h1{font-size:14px;margin:0 0 6px}
 #bar{position:absolute;left:12px;right:12px;bottom:12px;display:flex;gap:10px;align-items:center;background:rgba(20,22,27,.85);padding:8px 12px;border-radius:8px}
 #t{flex:1} .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
 #legend span{display:inline-block;margin:2px 8px 2px 0;white-space:nowrap} button{background:#2d3139;color:#e6e6e6;border:1px solid #444;border-radius:4px;padding:3px 8px;cursor:pointer}
</style></head><body>
<canvas id="c"></canvas>
<div id="panel"><h1>__TITLE__</h1><div id="stats"></div><div id="legend" style="margin-top:6px"></div>
<div style="margin-top:6px;color:#9aa">Drag to orbit, wheel to zoom. Grid: 1 stud. Plates are the build sites.</div>
<label style="display:block;margin-top:4px"><input type="checkbox" id="labels" checked> structure labels</label></div>
<div id="bar"><button id="play">Play</button><input type="range" id="t" min="0" max="1000" value="1000"><span id="tl"></span></div>
<script>
const DATA = __DATA__;
const COLOURS = __COLOURS__, TRANSLUCENT = new Set(__TRANSLUCENT__);
const H = 0.4; // one plate = 0.4 stud (a brick = 1.2 studs high)
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const ev = DATA.events, tMax = Math.max(DATA.sim_time||0, ev.length ? ev[ev.length-1].t : 0);
let yaw = -0.7, pitch = 0.75, zoom = 1, tNow = tMax;
const plates = DATA.snapshot.plates;
// frame the plates that hold structures (all plates when nothing was built)
const usedSites=new Set(ev.filter(e=>e.op==='footprint').map(e=>e.site_id));
let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9; for (const p of plates){ if(usedSites.size && !usedSites.has(p.site_id)) continue; minX=Math.min(minX,p.x);maxX=Math.max(maxX,p.x+p.w);minY=Math.min(minY,p.y);maxY=Math.max(maxY,p.y+p.d);}
const cx=(minX+maxX)/2, cy=(minY+maxY)/2, span=Math.max(maxX-minX,maxY-minY);
function bricksAt(t){ const m=new Map(); for(const e of ev){ if(e.t>t) break; if(e.op==='place') m.set(e.brick_id,e); else if(e.op==='remove') m.delete(e.brick_id);} return [...m.values()]; }
function footprintsAt(t){ return ev.filter(e=>e.op==='footprint' && e.t<=t); }
function proj(x,y,z){ // world: x,y studs on the ground, z height in studs
  const X=x-cx, Y=y-cy; const c=Math.cos(yaw), s=Math.sin(yaw);
  const rx=X*c-Y*s, ry=X*s+Y*c; const cp=Math.cos(pitch), sp=Math.sin(pitch);
  const k=Math.min(cv.width,cv.height)/(span*1.25)*zoom;
  // orthographic camera looking along +ry, tilted down by pitch; third value = depth (larger is farther)
  return [cv.width/2+rx*k, cv.height/2-(ry*sp+z*cp)*k, ry*cp - z*sp];
}
function shade(hex,f){const n=parseInt(hex.slice(1),16);const r=Math.min(255,((n>>16)&255)*f),g=Math.min(255,((n>>8)&255)*f),b=Math.min(255,(n&255)*f);return `rgb(${r|0},${g|0},${b|0})`;}
function faces(b){
  const x0=b.x,y0=b.y,z0=b.z*H,x1=b.x+b.sx,y1=b.y+b.sy,z1=(b.z+b.sz)*H;
  const P=(x,y,z)=>[x,y,z];
  return [
    [[P(x0,y0,z1),P(x1,y0,z1),P(x1,y1,z1),P(x0,y1,z1)],1.0],
    [[P(x0,y0,z0),P(x1,y0,z0),P(x1,y0,z1),P(x0,y0,z1)],0.8],
    [[P(x1,y1,z0),P(x0,y1,z0),P(x0,y1,z1),P(x1,y1,z1)],0.8],
    [[P(x0,y1,z0),P(x0,y0,z0),P(x0,y0,z1),P(x0,y1,z1)],0.65],
    [[P(x1,y0,z0),P(x1,y1,z0),P(x1,y1,z1),P(x1,y0,z1)],0.65],
  ];
}
function draw(){
  cv.width=innerWidth*devicePixelRatio; cv.height=innerHeight*devicePixelRatio;
  ctx.fillStyle='#1b1d22'; ctx.fillRect(0,0,cv.width,cv.height);
  // plates with a light stud grid
  for(const p of plates){
    const q=[proj(p.x,p.y,0),proj(p.x+p.w,p.y,0),proj(p.x+p.w,p.y+p.d,0),proj(p.x,p.y+p.d,0)];
    ctx.beginPath(); q.forEach((v,i)=>i?ctx.lineTo(v[0],v[1]):ctx.moveTo(v[0],v[1])); ctx.closePath(); ctx.fillStyle='#6d7176'; ctx.fill();
    ctx.strokeStyle='rgba(255,255,255,.07)'; ctx.lineWidth=1;
    for(let i=0;i<=p.w;i+=2){const a=proj(p.x+i,p.y,0),b=proj(p.x+i,p.y+p.d,0);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
    for(let j=0;j<=p.d;j+=2){const a=proj(p.x,p.y+j,0),b=proj(p.x+p.w,p.y+j,0);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
    const l=proj(p.x+p.w/2,p.y+p.d+3,0); ctx.fillStyle='#cfd3d8'; ctx.font=`${12*devicePixelRatio}px system-ui`; ctx.textAlign='center'; ctx.fillText(p.site_id.replace('_',' ').toUpperCase(),l[0],l[1]);
  }
  // claimed footprints (a started structure holds its plot even before bricks go down)
  ctx.setLineDash([4*devicePixelRatio,3*devicePixelRatio]); ctx.strokeStyle='rgba(255,255,255,.45)';
  for(const f of footprintsAt(tNow)){ const q=[proj(f.x,f.y,0),proj(f.x+f.w,f.y,0),proj(f.x+f.w,f.y+f.d,0),proj(f.x,f.y+f.d,0)];
    ctx.beginPath(); q.forEach((v,i)=>i?ctx.lineTo(v[0],v[1]):ctx.moveTo(v[0],v[1])); ctx.closePath(); ctx.stroke(); }
  ctx.setLineDash([]);
  const bricks=bricksAt(tNow), polys=[];
  for(const b of bricks){ for(const [pts,f] of faces(b)){ const q=pts.map(p=>proj(p[0],p[1],p[2]));
      let a=0; for(let i=0;i<4;i++){const u=q[i],v=q[(i+1)%4]; a+=u[0]*v[1]-v[0]*u[1];} if(a>=0) continue;
      polys.push([q,(q[0][2]+q[1][2]+q[2][2]+q[3][2])/4,b,f]); } }
  polys.sort((p,q)=>q[1]-p[1]);
  for(const [q,_,b,f] of polys){ ctx.beginPath(); q.forEach((v,i)=>i?ctx.lineTo(v[0],v[1]):ctx.moveTo(v[0],v[1])); ctx.closePath();
    const hex=COLOURS[b.colour]||'#aaaaaa'; ctx.globalAlpha=TRANSLUCENT.has(b.colour)?0.55:1; ctx.fillStyle=shade(hex,f); ctx.fill();
    ctx.globalAlpha=1; ctx.strokeStyle='rgba(0,0,0,.35)'; ctx.lineWidth=1; ctx.stroke(); }
  if(document.getElementById('labels').checked){ ctx.font=`${11*devicePixelRatio}px system-ui`; ctx.textAlign='center';
    for(const f of footprintsAt(tNow)){ const top=Math.max(0,...bricks.filter(b=>b.project_id===f.project_id).map(b=>(b.z+b.sz)*H));
      const v=proj(f.x+f.w/2,f.y+f.d/2,top+1.2); const s=DATA.structures[f.project_id]||{}; ctx.fillStyle='#fff';
      ctx.fillText(f.project_id.replace(/^site_[a-z]_/,'')+(s.validated?' ✓':''),v[0],v[1]); } }
  const n=bricks.length, fps=footprintsAt(tNow).length, links=new Set(bricks.filter(b=>b.part==='connector_run').map(b=>b.brick_id.split(':run:')[0])).size;
  document.getElementById('stats').textContent=`t = ${tNow.toFixed(0)} s · ${n} bricks · ${fps} structures · ${links} connector runs`;
  document.getElementById('tl').textContent=`${tNow.toFixed(0)} / ${tMax.toFixed(0)} s`;
}
const used=[...new Set(ev.filter(e=>e.op==='place').map(e=>e.colour))];
document.getElementById('legend').innerHTML=used.map(c=>`<span><i class="sw" style="background:${COLOURS[c]||'#aaa'}"></i>${c.replaceAll('_',' ')}</span>`).join('');
const slider=document.getElementById('t'); slider.oninput=()=>{tNow=tMax*slider.value/1000;draw();};
document.getElementById('labels').onchange=draw;
let drag=null; cv.onmousedown=e=>{drag=[e.clientX,e.clientY];cv.style.cursor='grabbing';};
onmouseup=()=>{drag=null;cv.style.cursor='grab';};
onmousemove=e=>{if(!drag)return; yaw+=(e.clientX-drag[0])*0.01; pitch=Math.max(0.1,Math.min(1.5,pitch+(e.clientY-drag[1])*0.01)); drag=[e.clientX,e.clientY]; draw();};
cv.onwheel=e=>{e.preventDefault(); zoom*=e.deltaY<0?1.1:1/1.1; draw();};
let timer=null; document.getElementById('play').onclick=()=>{ if(timer){clearInterval(timer);timer=null;return;}
  if(slider.value>=1000) slider.value=0; timer=setInterval(()=>{slider.value=Math.min(1000,+slider.value+5); slider.oninput(); if(slider.value>=1000){clearInterval(timer);timer=null;}},40); };
onresize=draw; draw();
</script></body></html>
"""


def write_viewer(snapshot: dict, events, path, title: str = "colony", sim_time=None) -> Path:
    structures = {s["project_id"]: {"type": s.get("type"), "validated": s.get("validated")} for s in snapshot.get("structures", [])}
    if sim_time is None:
        sim_time = (snapshot.get("run") or {}).get("sim_time")
    data = {"snapshot": {"plates": snapshot.get("plates", [])}, "structures": structures, "sim_time": sim_time,
            "events": [e for e in events if e.get("op") in ("place", "remove", "footprint")]}
    html = (_TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__COLOURS__", json.dumps(COLOURS)).replace("__TRANSLUCENT__", json.dumps(TRANSLUCENT))
            .replace("__TITLE__", str(title).replace("<", "").replace(">", "")))
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path
