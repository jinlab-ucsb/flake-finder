"""The NiPS3 candidates page (index.html beside crops/): two tabs (the good flakes; every region, with filters) of
the same cards (100x, 5x and 50x pictures, terraces, positions), and the histogram of the regions'
green contrast with the layer calibration over it (the peaks of a chip with known layers are the calibration)."""
from __future__ import annotations

import html
import json
from pathlib import Path

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NiPS3 __PIECE__</title>
<style>
:root{--bg:#f7f7f9;--fg:#1c1c22;--mut:#666a78;--card:#fff;--line:#d9dae2;--acc:#3a6df0;--warn:#b25b00;
--l1:#00b8d4;--l2:#2e9e3e;--l3:#c9a400;--l4:#e06a00}
@media (prefers-color-scheme:dark){:root{--bg:#15161b;--fg:#e6e6ea;--mut:#9a9caa;--card:#1f2027;--line:#33343f;--acc:#7b9cff;--warn:#ffb15c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,Segoe UI,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line)}h1{font-size:20px;margin:0 0 4px}
.mut{color:var(--mut)}.warn{color:var(--warn);font-weight:600}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:2}
button.f{border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:14px;padding:3px 11px;cursor:pointer}
button.f.on{background:var(--acc);color:#fff;border-color:var(--acc)}
input[type=number]{width:64px;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:2px 4px}
#hist{padding:8px 16px}svg text{fill:var(--mut);font-size:11px}
.badge{display:inline-block;border-radius:4px;padding:0 6px;color:#fff;font-weight:700;margin-right:6px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:0 10px;font-size:12.5px}.kv span:nth-child(odd){color:var(--mut)}
code{font-size:12px}
.tabs{display:flex;gap:6px;padding:10px 16px 0;border-bottom:1px solid var(--line)}
.tabs button{border:1px solid var(--line);border-bottom:none;background:var(--bg);color:var(--fg);border-radius:8px 8px 0 0;padding:6px 14px;cursor:pointer;font:inherit}
.tabs button.on{background:var(--card);font-weight:700}
.gnote{padding:10px 16px;max-width:900px}
.ggrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,520px),1fr));gap:14px;padding:16px}
.gcard{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.gcard .pics{display:grid;grid-template-columns:2fr 1fr;gap:2px;background:#000}
.gcard .pics img{width:100%;height:100%;display:block;object-fit:contain;background:#000;cursor:pointer}
.gcard .pics .side{display:grid;grid-template-rows:1fr 1fr;gap:2px}
.gcard .b{padding:10px 12px}.nopic{color:#aaa;padding:20px;text-align:center}
</style></head><body>
<header><h1>NiPS3 candidates — __PIECE__</h1><div id="info" class="mut"></div></header>
<div class="tabs"><button id="tg">Good flakes</button><button id="ta">All candidates</button></div>
<div id="good" hidden><div class="gnote mut" id="gnote"></div><div class="ggrid" id="gg"></div></div>
<div id="all"><div class="bar"><span class="mut">Layers</span><span id="lf"></span>
<label><input type="checkbox" id="hc"> hide colour off</label>
<label><input type="checkbox" id="he"> hide tile edge</label>
<label>min area <input type="number" id="ma" value="2" step="0.5" min="0"> µm²</label>
<span id="cnt" class="mut"></span></div>
<div id="map"></div><div id="hist"></div><div class="ggrid" id="g"></div></div>
<script>
const S=__DATA__;
const LC={1:'var(--l1)',2:'var(--l2)',3:'var(--l3)',4:'var(--l4)'};
const f2=v=>(v==null?'':(+v).toFixed(2)), pc=v=>(v*100).toFixed(1)+' %';
const cal=S.calibration;
document.getElementById('info').innerHTML=
 `${S.objective} tiles, ${S.um_per_px} µm per pixel, ${S.n_tiles} tiles${S.n_errors?`, <span class=warn>${S.n_errors} unreadable</span>`:''}; flat field ${S.flat}; `+
 `green noise ${S.noise_green_median==null?'?':pc(S.noise_green_median)}; ${S.blurred_tiles.length} blurred tiles`+
 (S.blurred_tiles.length?` (<code>${S.blurred_tiles.slice(0,12).join(' ')}${S.blurred_tiles.length>12?' …':''}</code>)`:'')+
 (cal.rgb?`<br>layer calibration (raw contrast R / G / B): ${cal.rgb.map((v,i)=>`${i+1}L ${v.map(x=>(x*100).toFixed(0)).join(' / ')} %`).join(', ')}`:`<br>layer calibration (green): ${cal.green.map((g,i)=>`${i+1}L ${pc(g)}`).join(', ')}`)+
 (/PROVISIONAL/.test(cal.status||'')?` <span class=warn>PROVISIONAL: not measured yet, layer numbers are a guess</span>`:'')+
 `<br>positions: stage µm for the ${S.objective} (x, y), the 10x (offset ${S.offset_from_10x_um.map(v=>v.toFixed(1)).join(', ')}) and the 100x (10x + ${S.offset_100x_um.map(v=>v.toFixed(1)).join(', ')})`;
let L=new Set([1,2,3,4]);
const lf=document.getElementById('lf');
[1,2,3,4].forEach(k=>{const b=document.createElement('button');b.className='f on';b.textContent=k+'L ('+(S.counts[k+'L']||0)+(k===1&&S.counts['1L?']?' + '+S.counts['1L?']+' 1L?':'')+')';
 b.onclick=()=>{L.has(k)?L.delete(k):L.add(k);b.classList.toggle('on');draw()};lf.appendChild(b)});
['hc','he','ma'].forEach(i=>document.getElementById(i).addEventListener('input',draw));
const HC=cal.rgb?0:1, HN=cal.rgb?'red':'green', HL=cal.rgb?cal.rgb.map(v=>v[0]):cal.green;
function hist(){const v=S.region_contrast||S.region_green_contrast; if(!v.length){document.getElementById('hist').innerHTML='';return}
 const lo=-0.40,hi=0.05,bw=0.005,n=Math.round((hi-lo)/bw),h=new Array(n).fill(0);
 v.forEach(x=>{const i=Math.floor((x-lo)/bw);if(i>=0&&i<n)h[i]++});
 const W=Math.min(900,document.body.clientWidth-32),H=120,m=Math.max(...h,1),sx=x=>(x-lo)/(hi-lo)*W;
 let s=`<svg width="${W}" height="${H+18}" role="img" aria-label="histogram of the regions' green contrast">`;
 h.forEach((c,i)=>{const y=H-c/m*H;s+=`<rect x="${sx(lo+i*bw)}" y="${y}" width="${Math.max(W/n-1,1)}" height="${H-y}" fill="var(--acc)" opacity=".7"><title>${pc(lo+i*bw)}: ${c}</title></rect>`});
 HL.forEach((g,i)=>{s+=`<line x1="${sx(g)}" x2="${sx(g)}" y1="0" y2="${H}" stroke="${LC[i+1]}" stroke-width="2" stroke-dasharray="4 3"/><text x="${sx(g)+3}" y="11">${i+1}L</text>`});
 [-0.4,-0.3,-0.2,-0.1,0].forEach(t=>{s+=`<text x="${Math.min(Math.max(sx(t),18),W-18)}" y="${H+14}" text-anchor="middle">${Math.round(t*100)}%</text>`});
 document.getElementById('hist').innerHTML=`<div class=mut>${HN} contrast of every region's layers (dashed: the calibration; peaks of a chip with known layers set it)</div>`+s+'</svg>'}
function draw(){const hc=document.getElementById('hc').checked,he=document.getElementById('he').checked,ma=+document.getElementById('ma').value||0;
 const C=S.candidates.filter(c=>L.has(c.layer)&&!(hc&&c.colour_ok===false)&&!(he&&c.edge)&&c['a'+c.layer+'L_um2']>=ma);
 document.getElementById('cnt').textContent=`${C.length} of ${S.candidates.length} shown`;
 document.getElementById('g').innerHTML=C.slice(0,600).map(card).join('')}
if(S.chip_map){document.getElementById('map').innerHTML=`<div style="padding:8px 16px"><div class=mut>Chip map (as Stream shows it; grid: 10x stage mm; red circles: the 100x flakes, numbered as below; click: full size)</div><a href="${S.chip_map.file}" target=_blank><img src="${S.chip_map.small}" style="max-width:100%;max-height:70vh;border:1px solid var(--line)"></a></div>`}
function card(c){const q=c.l1==='maybe'&&c.layer===1;
 return `<div class=gcard><div class=pics>
 ${c.pic100?`<a href="${c.pic100}" target=_blank title="100x (click: full size)"><img loading=lazy src="${c.pic100}"></a>`:`<div class=nopic>no 100x picture${c.target?' yet ('+c.target+')':''}</div>`}
 <div class=side>${c.pic5?`<a href="${c.pic5}" target=_blank title="5x, the flake circled (click: full size)"><img loading=lazy src="${c.pic5}"></a>`:'<div class=nopic>no 5x</div>'}
 ${c.crop?`<img loading=lazy src="crops/${c.crop}_l.jpg" data-a="crops/${c.crop}_l.jpg" data-b="crops/${c.crop}_c.jpg" title="50x (click: with / without the layer outlines: 1L yellow, 2L green, 3L cyan, 4L orange)" onclick="this.src=this.src.endsWith(this.dataset.a)?this.dataset.b:this.dataset.a">`:'<div class=nopic>no 50x crop</div>'}</div></div>
 <div class=b><span class=badge style="background:${LC[c.layer]}" title="${q?'1L terraces only 1.8-2.8 um wide: often a rim of a thicker flake or residue, check at 100x':''}">${c.layer}L${q?'?':''}</span><b>#${c.id}</b>${c.good?' <span class=badge style="background:var(--acc)">good</span>':''} <span class=mut>largest terrace ${f2(c.best_um2)} µm² · ${c.tile}</span>${c.tile_pic?` · <a href="${c.tile_pic}" target=_blank>whole 50x tile</a>`:''}
 <div class=kv><span>terraces</span><span>${[1,2,3].filter(k=>c['t'+k+'L_um2']>0).map(k=>k+'L '+f2(c['t'+k+'L_um2'])+' µm²').join(', ')||'—'}</span>
 <span>region</span><span>${f2(c.area_um2)} µm²: ${[1,2,3,4].filter(k=>c['a'+k+'L_um2']>0).map(k=>k+'L '+f2(c['a'+k+'L_um2'])).join(', ')} (Ø ${f2(c.diam_um)} µm)</span>
 <span>contrast</span><span>G ${pc(c.cg)}, R ${pc(c.cr)}, B ${pc(c.cb)}${c.colour_ok===false?' <span class=warn>colour off</span>':''}</span>
 <span>10x stage</span><span><code>${f2(c.x10)}, ${f2(c.y10)}</code></span><span>100x stage</span><span><code>${f2(c.x100)}, ${f2(c.y100)}</code></span>
 <span>${S.objective} stage</span><span><code>${f2(c.x)}, ${f2(c.y)}</code></span>
 <span>notes</span><span>${[c.target?'100x list '+c.target:'',c.attached?'next to thick':'',c.edge?'tile edge':'',c.dups?'also in '+c.dups:''].filter(Boolean).join('; ')||'—'}</span></div></div></div>`}
function badge(c){return `<span class=badge style="background:${LC[c.layer]}">${c.layer}L${c.l1==='maybe'&&c.layer===1?'?':''}</span>`}
function good(){const G=S.candidates.filter(c=>c.good).sort((a,b)=>(b.best_um2||0)-(a.best_um2||0)), r=S.good_rule||{};
 document.getElementById('gnote').innerHTML=`${G.length} flakes picked automatically: a connected ${r.layers||'2L, 3L or confident 1L'} terrace of at least ${r.min_um2||15} µm², largest first. `+
  `This copies the hand review only roughly: it keeps the clean flakes, but also some regions that are thicker than they read or are rims of thick flakes. Check each 100x picture. `+
  `<b>All candidates</b> has every region and every 100x picture.`;
 document.getElementById('gg').innerHTML=G.map(card).join('')}
function tab(g){document.getElementById('good').hidden=!g;document.getElementById('all').hidden=g;
 document.getElementById('tg').classList.toggle('on',g);document.getElementById('ta').classList.toggle('on',!g);if(!g)hist()}
const nG=S.candidates.filter(c=>c.good).length;
document.getElementById('tg').textContent=`Good flakes (${nG})`;document.getElementById('ta').textContent=`All candidates (${S.candidates.length})`;
document.getElementById('tg').onclick=()=>tab(true);document.getElementById('ta').onclick=()=>tab(false);
good();draw();tab(location.hash==='#all'?false:location.hash==='#good'?true:nG>0);addEventListener('resize',hist);
</script></body></html>
"""


def write_page(path, summ):
    d = {k: v for k, v in summ.items() if k != "tile_xy"}
    data = json.dumps(d).replace("</", "<\\/")
    Path(path).write_text(PAGE.replace("__PIECE__", html.escape(str(summ.get("piece", "")))).replace("__DATA__", data),
                          encoding="utf-8")
