"""Self-contained interactive SVG/CSS/JS widgets for Overview and Credit Assessment.

Every widget is offline-safe (zero external JS dependencies), XSS-safe, keyboard-accessible,
respects prefers-reduced-motion, and uses the Credit Risk Studio design token palette.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.app.design_tokens import shared_widget_base_css


def safe_json_for_script(obj: Any) -> str:
    """Serialize data safely for inline <script> injection (blocks </script> breakouts)."""
    raw = json.dumps(obj, ensure_ascii=True, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def wrap_widget_doc(body_html: str, extra_css: str, script_js: str) -> str:
    """Wrap widget HTML, CSS, and vanilla JS in a clean, accessible iframe document."""
    base_css = shared_widget_base_css()
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<style>{base_css}\n{extra_css}</style></head><body>"
        f"{body_html}"
        "<div id='crs-tip' class='crs-tip' role='tooltip' aria-hidden='true'></div>"
        "<script>"
        "const REDUCED=window.matchMedia&&window.matchMedia("
        "'(prefers-reduced-motion: reduce)').matches;"
        "function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;')"
        ".replace(/>/g,'&gt;').replace(/\"/g,'&quot;').replace(/'/g,'&#39;');}"
        "const tipEl=document.getElementById('crs-tip');"
        "function showTip(ev,html){if(!tipEl)return;tipEl.innerHTML=html;"
        "tipEl.classList.add('show');tipEl.setAttribute('aria-hidden','false');"
        "moveTip(ev);}"
        "function moveTip(ev){if(!tipEl)return;const pad=10;"
        "const w=tipEl.offsetWidth||180,h=tipEl.offsetHeight||60;"
        "let x=ev.clientX+pad,y=ev.clientY-h-10;"
        "if(x+w>window.innerWidth-6)x=Math.max(6,ev.clientX-w-pad);"
        "if(y<6)y=Math.min(window.innerHeight-h-6,ev.clientY+12);"
        "if(y<6)y=6;"
        "tipEl.style.left=x+'px';tipEl.style.top=y+'px';}"
        "function hideTip(){if(!tipEl)return;tipEl.classList.remove('show');"
        "tipEl.setAttribute('aria-hidden','true');}"
        "function bindTips(root,tips){"
        "root.querySelectorAll('[data-ti]').forEach(el=>{"
        "const t=tips[Number(el.dataset.ti)]||'';"
        "el.addEventListener('mouseenter',e=>showTip(e,t));"
        "el.addEventListener('mousemove',moveTip);"
        "el.addEventListener('mouseleave',hideTip);});}"
        "function fmtNum(v,dec){return Number(v).toLocaleString('en-US',"
        "{minimumFractionDigits:dec,maximumFractionDigits:dec});}"
        "function animCount(el,target,dec,suffix,dur){"
        "if(REDUCED||!window.requestAnimationFrame){"
        "el.textContent=fmtNum(target,dec)+suffix;return;}"
        "const start=parseFloat(el.dataset.val||'0')||0;const t0=performance.now();"
        "el.dataset.val=String(target);"
        "function step(now){const p=Math.min(1,(now-t0)/(dur||620));"
        "const e=1-Math.pow(1-p,3);const v=start+(target-start)*e;"
        "el.textContent=fmtNum(v,dec)+suffix;"
        "if(p<1)requestAnimationFrame(step);}"
        "requestAnimationFrame(step);}"
        f"{script_js}"
        "</script></body></html>"
    )


def format_feature_value_human(feature: str, value: float | int | None) -> str:
    """Format model feature values cleanly without ugly scientific notation."""
    if value is None:
        return "Imputed"
    v = float(value)
    if feature.startswith(("BILL_AMT", "PAY_AMT")) or feature in {
        "LIMIT_BAL",
        "avg_bill_amt",
        "max_bill_amt",
        "min_bill_amt",
        "bill_amt_range",
        "avg_pay_amt",
        "max_pay_amt",
        "pay_amt_std",
        "bill_amt_mom_change_latest",
        "pay_amt_mom_change_latest",
    }:
        sign = "-" if v < 0 else ""
        return f"{sign}NT$ {abs(v):,.0f}"
    if "utilization" in feature or "pay_to_bill" in feature:
        return f"{v * 100.0:.1f}%"
    if "trend" in feature:
        return f"{v:+.2f}"
    if feature.startswith("PAY_") and not feature.startswith("PAY_AMT"):
        return f"Code {int(round(v))}"
    if feature.endswith("_flag"):
        return "Yes" if v >= 0.5 else "No"
    if feature in {
        "num_delayed_months",
        "num_severe_delay_months",
        "max_pay_delay",
        "num_zero_pay_months",
        "over_limit_months",
        "negative_bill_months",
    }:
        return f"{int(round(v))}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.3g}"


def build_overview_simulator_html(
    profiles: Sequence[dict[str, Any]],
    *,
    threshold: float,
    base_rate: float,
) -> str:
    """Interactive 3-profile live preview with animated SVG arc gauge and top drivers."""
    data_json = safe_json_for_script(
        {
            "profiles": list(profiles),
            "threshold": threshold,
            "baseRate": base_rate,
        }
    )
    css = """
.sim-wrap { padding: 16px 18px; display: grid; gap: 16px;
  grid-template-columns: minmax(220px, 0.95fr) minmax(0, 1.35fr); align-items: center; }
.sim-head { display: flex; justify-content: space-between; align-items: center;
  gap: 10px; flex-wrap: wrap; padding: 11px 16px; border-bottom: 1px solid var(--crs-border);
  background: var(--crs-canvas); border-radius: 6px 6px 0 0; }
.sim-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.sim-sub { font-size: 11px; color: var(--crs-ink-muted); }
.gauge-box { display: flex; flex-direction: column; align-items: center; }
.gauge-svg { width: 100%; max-width: 250px; height: auto; overflow: visible; }
.gauge-arc-fill { transition: stroke-dashoffset 680ms var(--crs-ease),
  stroke 300ms ease; }
.gauge-needle { transition: transform 680ms var(--crs-ease);
  transform-origin: 130px 128px; }
.prob-readout { font-size: 30px; font-weight: 600; letter-spacing: -0.03em;
  line-height: 1.05; margin-top: -8px; }
.prob-meta { font-size: 11px; color: var(--crs-ink-muted); margin-top: 3px; }
.drv-panel { display: flex; flex-direction: column; gap: 8px; }
.drv-head { display: flex; justify-content: space-between; align-items: baseline;
  gap: 8px; flex-wrap: wrap; margin-bottom: 2px; }
.drv-name { font-size: 13.5px; font-weight: 600; color: var(--crs-ink); }
.drv-desc { font-size: 11.5px; color: var(--crs-ink-muted); line-height: 1.4; }
.drv-stats { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 8px; }
.drv-stat { background: var(--crs-canvas); border: 1px solid var(--crs-border);
  border-radius: 4px; padding: 6px 9px; }
.drv-stat-lbl { font-size: 10.5px; color: var(--crs-ink-muted); }
.drv-stat-val { font-size: 13px; font-weight: 600; color: var(--crs-ink); margin-top: 1px; }
.drv-bars { display: flex; flex-direction: column; gap: 5px; margin-top: 2px; }
.drv-row { display: grid; grid-template-columns: minmax(110px, 1.1fr) 1fr 56px;
  gap: 8px; align-items: center; font-size: 11px; }
.drv-lbl { color: var(--crs-ink-2); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.drv-track { height: 8px; background: var(--crs-subtle); border-radius: 3px;
  overflow: hidden; position: relative; }
.drv-fill { height: 100%; border-radius: 3px; transform-origin: left center;
  transition: width 520ms var(--crs-ease), background-color 260ms ease; }
.drv-val { text-align: right; color: var(--crs-ink); font-weight: 500; }
@media (max-width: 660px) {
  .sim-wrap { grid-template-columns: 1fr; padding: 14px; }
  .drv-stats { grid-template-columns: repeat(auto-fit, minmax(92px, 1fr)); }
  .drv-row { grid-template-columns: 1fr 56px; gap: 3px 8px; }
  .drv-lbl { grid-column: 1 / -1; white-space: normal; }
}
"""
    body = """
<div class='crs-card crs-anim-rise'>
  <div class='sim-head'>
    <div>
      <div class='sim-title'>Live model preview — synthetic non-personal profiles</div>
      <div class='sim-sub'>Computed directly by the frozen Random Forest artifact</div>
    </div>
    <div id='prof-tabs' class='crs-seg' role='tablist' aria-label='Synthetic profile'></div>
  </div>
  <div class='sim-wrap'>
    <div class='gauge-box'>
      <svg class='gauge-svg' viewBox='0 0 260 152' role='img'
           aria-label='Animated default probability gauge'>
        <path d='M 26 128 A 104 104 0 0 1 234 128' fill='none'
              stroke='#EDF1F5' stroke-width='16' stroke-linecap='round'/>
        <path id='zone-low' fill='none' stroke='#D7ECE3' stroke-width='16'/>
        <path id='zone-high' fill='none' stroke='#F6DBD7' stroke-width='16'/>
        <path id='gauge-fill' class='gauge-arc-fill'
              d='M 26 128 A 104 104 0 0 1 234 128'
              fill='none' stroke='#185C45' stroke-width='16' stroke-linecap='round'/>
        <g id='thr-tick'></g>
        <g id='base-tick'></g>
        <g id='gauge-needle' class='gauge-needle'>
          <line x1='130' y1='128' x2='130' y2='34' stroke='#0F172A'
                stroke-width='2.2' stroke-linecap='round'/>
          <circle cx='130' cy='128' r='5.5' fill='#0F172A'/>
          <circle cx='130' cy='128' r='2.3' fill='#FFFFFF'/>
        </g>
        <text x='26' y='146' font-size='9.5' fill='#596577' text-anchor='middle'>0%</text>
        <text x='130' y='14' font-size='9.5' fill='#596577' text-anchor='middle'>50%</text>
        <text x='234' y='146' font-size='9.5' fill='#596577' text-anchor='middle'>100%</text>
      </svg>
      <div id='prob-val' class='prob-readout tnum'>0.00%</div>
      <div style='margin-top:5px'><span id='risk-pill' class='crs-pill-tag'>—</span></div>
      <div id='prob-meta' class='prob-meta tnum'></div>
    </div>
    <div class='drv-panel'>
      <div class='drv-head'>
        <div id='prof-name' class='drv-name'></div>
      </div>
      <div id='prof-desc' class='drv-desc'></div>
      <div class='drv-stats' id='prof-stats'></div>
      <div style='font-size:10.5px;color:var(--crs-ink-muted);margin-top:4px;font-weight:600'>
        Top local Saabas drivers (percentage-point impact vs. 22.1% prior)
      </div>
      <div id='drv-bars' class='drv-bars'></div>
    </div>
  </div>
</div>
"""
    js = f"""
const DATA={data_json};
const cx=130,cy=128,R=104;
const ARC_LEN=Math.PI*R;
function polar(p){{
  const ang=Math.PI*(1-Math.max(0,Math.min(1,p)));
  return [cx+R*Math.cos(ang), cy-R*Math.sin(ang)];
}}
function arcPath(p0,p1){{
  const a=polar(p0),b=polar(p1);
  return 'M '+a[0].toFixed(2)+' '+a[1].toFixed(2)+' A '+R+' '+R+' 0 0 1 '
    +b[0].toFixed(2)+' '+b[1].toFixed(2);
}}
document.getElementById('zone-low').setAttribute('d',arcPath(0,DATA.threshold));
document.getElementById('zone-high').setAttribute('d',arcPath(DATA.threshold,1));
const tPt=polar(DATA.threshold);
const tAng=Math.PI*(1-DATA.threshold);
const tx1=cx+(R-12)*Math.cos(tAng),ty1=cy-(R-12)*Math.sin(tAng);
const tx2=cx+(R+12)*Math.cos(tAng),ty2=cy-(R+12)*Math.sin(tAng);
const tlx=cx+(R+22)*Math.cos(tAng),tly=cy-(R+22)*Math.sin(tAng);
document.getElementById('thr-tick').innerHTML=
  "<line x1='"+tx1+"' y1='"+ty1+"' x2='"+tx2+"' y2='"+ty2+"' stroke='#143A5E' stroke-width='2.4'/>"
  +"<text x='"+tlx+"' y='"+(tly+2)+"' font-size='9.5' font-weight='700' fill='#143A5E'"
  +" text-anchor='end'>t*="+Math.round(DATA.threshold*100)+"%</text>";
const bAng=Math.PI*(1-DATA.baseRate);
const bx1=cx+(R-9)*Math.cos(bAng),by1=cy-(R-9)*Math.sin(bAng);
const bx2=cx+(R+9)*Math.cos(bAng),by2=cy-(R+9)*Math.sin(bAng);
document.getElementById('base-tick').innerHTML=
  "<line x1='"+bx1+"' y1='"+by1+"' x2='"+bx2+"' y2='"+by2+"' stroke='#596577'"
  +" stroke-width='1.5' stroke-dasharray='2,2'/>";
const fillArc=document.getElementById('gauge-fill');
fillArc.setAttribute('stroke-dasharray',String(ARC_LEN));
fillArc.setAttribute('stroke-dashoffset',String(ARC_LEN));
const tabsEl=document.getElementById('prof-tabs');
DATA.profiles.forEach((p,idx)=>{{
  const btn=document.createElement('button');
  btn.type='button';btn.role='tab';btn.textContent=p.short;
  btn.setAttribute('aria-selected',idx===0?'true':'false');
  btn.onclick=()=>selectProfile(idx);
  tabsEl.appendChild(btn);
}});
function selectProfile(idx){{
  const p=DATA.profiles[idx];
  Array.from(tabsEl.children).forEach((b,i)=>{{
    b.classList.toggle('active',i===idx);
    b.setAttribute('aria-selected',i===idx?'true':'false');
  }});
  const high=p.prob>=DATA.threshold;
  const col=high?'#A03025':'#185C45';
  fillArc.style.stroke=col;
  fillArc.style.strokeDashoffset=String(ARC_LEN*(1-Math.max(0,Math.min(1,p.prob))));
  const deg=-90+Math.max(0,Math.min(1,p.prob))*180;
  document.getElementById('gauge-needle').style.transform='rotate('+deg.toFixed(2)+'deg)';
  animCount(document.getElementById('prob-val'),p.prob*100,2,'%',640);
  const pill=document.getElementById('risk-pill');
  pill.className='crs-pill-tag '+(high?'high':'low');
  pill.textContent=high?'Class 1 · Higher risk':'Class 0 · Lower risk';
  const diff=(p.prob-DATA.threshold)*100;
  document.getElementById('prob-meta').textContent=
    (diff>=0?'+':'')+diff.toFixed(1)+' pp vs. frozen threshold ('+
    Math.round(DATA.threshold*100)+'%)';
  document.getElementById('prof-name').textContent=p.label;
  document.getElementById('prof-desc').textContent=p.summary;
  document.getElementById('prof-stats').innerHTML=
    "<div class='drv-stat'><div class='drv-stat-lbl'>Credit limit</div>"
    +"<div class='drv-stat-val tnum'>"+esc(p.limit)+"</div></div>"
    +"<div class='drv-stat'><div class='drv-stat-lbl'>Delayed mos</div>"
    +"<div class='drv-stat-val tnum'>"+esc(p.delays)+"</div></div>"
    +"<div class='drv-stat'><div class='drv-stat-lbl'>Sep utilization</div>"
    +"<div class='drv-stat-val tnum'>"+esc(p.util)+"</div></div>";
  const maxD=Math.max(0.05,...p.drivers.map(d=>Math.abs(d.c)));
  const tips=[];
  document.getElementById('drv-bars').innerHTML=p.drivers.map((d,ti)=>{{
    const pct=Math.min(100,Math.abs(d.c)/maxD*100);
    const inc=d.c>=0;
    tips.push("<strong>"+esc(d.label)+"</strong><br>Value: "+esc(d.val)+
      "<br>Impact: "+((d.c*100>=0?'+':'')+(d.c*100).toFixed(2))+" pp");
    return "<div class='drv-row' data-ti='"+ti+"'>"
      +"<div class='drv-lbl'>"+esc(d.label)+"</div>"
      +"<div class='drv-track'><div class='drv-fill' style='width:"+pct.toFixed(1)
      +"%;background:"+(inc?'#A03025':'#185C45')+"'></div></div>"
      +"<div class='drv-val tnum' style='color:"+(inc?'#A03025':'#185C45')+"'>"
      +(inc?'+':'')+(d.c*100).toFixed(1)+" pp</div></div>";
  }}).join('');
  bindTips(document.getElementById('drv-bars'),tips);
}}
selectProfile(0);
"""
    return wrap_widget_doc(body, css, js)


def build_kpi_ledger_html(items: Sequence[dict[str, Any]]) -> str:
    """Animated count-up hairline-divided KPI ledger with rich CI hover tooltips."""
    data_json = safe_json_for_script(list(items))
    css = """
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  overflow: hidden; }
.kpi-cell { padding: 13px 15px; border-right: 1px solid var(--crs-border);
  position: relative; transition: background-color 140ms var(--crs-ease);
  animation: crsRise 400ms var(--crs-ease) both; }
.kpi-cell:last-child { border-right: none; }
.kpi-cell:hover { background: #F6F9FC; }
.kpi-lbl { font-size: 11.5px; font-weight: 500; color: var(--crs-ink-muted);
  margin-bottom: 4px; display: flex; justify-content: space-between; gap: 6px; }
.kpi-val { font-size: 22px; font-weight: 600; color: var(--crs-ink);
  letter-spacing: -0.025em; line-height: 1.15; }
.kpi-note { font-size: 11px; color: var(--crs-ink-muted); margin-top: 4px; }
.kpi-bar { margin-top: 8px; height: 3px; background: var(--crs-subtle);
  border-radius: 2px; overflow: hidden; }
.kpi-bar-fill { height: 100%; border-radius: 2px; background: var(--crs-accent);
  transform-origin: left center; animation: crsBarIn 700ms var(--crs-ease) both; }
@media (max-width: 720px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-cell:nth-child(2) { border-right: none; }
  .kpi-cell:nth-child(1), .kpi-cell:nth-child(2) {
    border-bottom: 1px solid var(--crs-border); }
}
@media (max-width: 420px) {
  .kpi-grid { grid-template-columns: 1fr; }
  .kpi-cell { border-right: none !important;
    border-bottom: 1px solid var(--crs-border); }
  .kpi-cell:last-child { border-bottom: none; }
}
"""
    body = "<div id='kpi-grid' class='crs-card kpi-grid'></div>"
    js = f"""
const ITEMS={data_json};
const grid=document.getElementById('kpi-grid');
grid.style.gridTemplateColumns=ITEMS.length===3?'repeat(3, minmax(0, 1fr))':'';
ITEMS.forEach((it,i)=>{{
  const cell=document.createElement('div');
  cell.className='kpi-cell';
  cell.style.animationDelay=(i*55)+'ms';
  cell.tabIndex=0;
  const barW=Math.max(4,Math.min(100,it.progress*100));
  cell.innerHTML=
    "<div class='kpi-lbl'><span>"+esc(it.label)+"</span>"
    +(it.badge?"<span class='mono' style='font-size:10px;color:var(--crs-accent)'>"
      +esc(it.badge)+"</span>":"")
    +"</div>"
    +"<div class='kpi-val tnum' id='kv-"+i+"'>"+esc(it.prefix||'')+"0</div>"
    +"<div class='kpi-note'>"+esc(it.note)+"</div>"
    +"<div class='kpi-bar'><div class='kpi-bar-fill' style='width:"+barW.toFixed(1)
    +"%;background:"+esc(it.color||'#143A5E')+";animation-delay:"+(120+i*60)+"ms'></div></div>";
  const tip="<strong>"+esc(it.label)+"</strong><br>"+esc(it.detail||it.note);
  cell.addEventListener('mouseenter',e=>showTip(e,tip));
  cell.addEventListener('mousemove',moveTip);
  cell.addEventListener('mouseleave',hideTip);
  grid.appendChild(cell);
  animCount(document.getElementById('kv-'+i),it.value,it.decimals,it.suffix||'',660+i*70);
}});
"""
    return wrap_widget_doc(body, css, js)


def build_pipeline_explorer_html(stages: Sequence[dict[str, str]]) -> str:
    """Interactive 5-stage horizontal pipeline strip with expandable leakage-guard detail."""
    data_json = safe_json_for_script(list(stages))
    css = """
.pipe-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }
.pipe-btn { appearance: none; text-align: left; background: var(--crs-surface);
  border: 1px solid var(--crs-border); border-top: 2.5px solid var(--crs-border-strong);
  border-radius: 5px; padding: 10px 10px 9px 10px; cursor: pointer;
  font-family: var(--crs-font-sans); transition: transform 140ms var(--crs-ease),
  border-color 150ms ease, background-color 150ms ease, box-shadow 150ms ease;
  animation: crsRise 380ms var(--crs-ease) both; }
.pipe-btn:hover { transform: translateY(-2px); border-color: #9FB2C9;
  box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06); }
.pipe-btn.active { border-color: #B4C7DC; border-top-color: var(--crs-accent);
  background: var(--crs-accent-soft); }
.pipe-idx { font-size: 10px; font-weight: 600; color: var(--crs-accent); margin-bottom: 3px; }
.pipe-name { font-size: 12px; font-weight: 600; color: var(--crs-ink); margin-bottom: 2px; }
.pipe-sub { font-size: 10.5px; color: var(--crs-ink-muted); line-height: 1.32; }
.pipe-detail { margin-top: 9px; padding: 11px 14px; background: var(--crs-surface);
  border: 1px solid var(--crs-border); border-left: 3px solid var(--crs-accent);
  border-radius: 5px; display: flex; justify-content: space-between; gap: 14px;
  flex-wrap: wrap; align-items: flex-start; transition: opacity 200ms ease; }
.pd-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.pd-body { font-size: 11.5px; color: var(--crs-ink-2); line-height: 1.48; margin-top: 3px;
  max-width: 64ch; }
.pd-meta { display: flex; flex-direction: column; gap: 4px; min-width: 190px; }
.pd-chip { font-size: 10.5px; background: var(--crs-canvas);
  border: 1px solid var(--crs-border); border-radius: 3px; padding: 3px 8px;
  color: var(--crs-ink-2); }
@media (max-width: 720px) { .pipe-grid { grid-template-columns: repeat(2, minmax(0,1fr)); } }
@media (max-width: 440px) { .pipe-grid { grid-template-columns: 1fr; } }
"""
    body = (
        "<div id='pipe-grid' class='pipe-grid' role='tablist'"
        " aria-label='Modeling workflow stages'></div>"
        "<div id='pipe-detail' class='pipe-detail' role='tabpanel'></div>"
    )
    js = f"""
const STAGES={data_json};
const grid=document.getElementById('pipe-grid');
const det=document.getElementById('pipe-detail');
STAGES.forEach((s,i)=>{{
  const b=document.createElement('button');
  b.type='button';b.role='tab';b.className='pipe-btn';
  b.style.animationDelay=(i*45)+'ms';
  b.innerHTML="<div class='pipe-idx mono'>"+esc(s.idx)+"</div>"
    +"<div class='pipe-name'>"+esc(s.title)+"</div>"
    +"<div class='pipe-sub'>"+esc(s.short)+"</div>";
  b.onclick=()=>pick(i);
  grid.appendChild(b);
}});
function pick(i){{
  const s=STAGES[i];
  Array.from(grid.children).forEach((b,j)=>{{
    b.classList.toggle('active',j===i);
    b.setAttribute('aria-selected',j===i?'true':'false');
  }});
  det.style.opacity='0.35';
  setTimeout(()=>{{
    det.innerHTML="<div><div class='pd-title'>"+esc(s.idx+' · '+s.title)+"</div>"
      +"<div class='pd-body'>"+esc(s.detail)+"</div></div>"
      +"<div class='pd-meta'>"
      +"<div class='pd-chip mono'>Module: "+esc(s.module)+"</div>"
      +"<div class='pd-chip'>Guard: "+esc(s.guard)+"</div>"
      +"</div>";
    det.style.opacity='1';
  }}, REDUCED?0:80);
}}
pick(0);
"""
    return wrap_widget_doc(body, css, js)


def build_six_month_sparkline_html(
    months: Sequence[dict[str, Any]],
    limit_bal: float,
) -> str:
    """Live 6-month Apr-to-Sep 2005 visual profile strip (bills, payments, status codes)."""
    data_json = safe_json_for_script({"months": list(months), "limit": max(limit_bal, 1.0)})
    css = """
.sp-card { padding: 12px 15px 10px 15px; }
.sp-top { display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }
.sp-title { font-size: 12px; font-weight: 600; color: var(--crs-ink); }
.sp-legend { display: flex; gap: 12px; align-items: center; font-size: 10.5px;
  color: var(--crs-ink-muted); }
.lg-dot { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; }
.sp-svg { width: 100%; max-width: 900px; margin: 0 auto; height: auto; display: block; }
"""
    body = """
<div class='crs-card sp-card crs-anim-rise'>
  <div class='sp-top'>
    <div class='sp-title'>Current input timeline — Apr to Sep 2005 (live preview)</div>
    <div class='sp-legend'>
      <span><i class='lg-dot' style='background:#CBD5E1'></i>Bill balance</span>
      <span><i class='lg-dot' style='background:#143A5E'></i>Payment</span>
      <span><i class='lg-dot' style='background:#A03025;border-radius:50%'></i>Delayed</span>
      <span><i class='lg-dot' style='background:#185C45;border-radius:50%'></i>Paid duly</span>
    </div>
  </div>
  <svg id='sp-svg' class='sp-svg' viewBox='0 0 760 116' role='img'
       aria-label='Six month bill, payment, and repayment status timeline'></svg>
</div>
"""
    js = f"""
const D={data_json};
const svg=document.getElementById('sp-svg');
const ms=D.months;
const maxAmt=Math.max(1000, ...ms.map(m=>Math.max(Math.abs(m.bill),m.pay)));
const baseY=76, chartH=52, colW=720/ms.length, startX=24;
let out="<line x1='16' y1='"+baseY+"' x2='744' y2='"+baseY
  +"' stroke='#B8C3D1' stroke-width='1'/>";
const tips=[];
ms.forEach((m,i)=>{{
  const cx=startX+i*colW+colW/2;
  const bh=Math.max(2,Math.abs(m.bill)/maxAmt*chartH);
  const ph=Math.max(m.pay>0?2:0,m.pay/maxAmt*chartH);
  const sc=m.status>=1?'#A03025':(m.status===-1?'#185C45':'#596577');
  const bg=m.status>=1?'#FBEEEC':(m.status===-1?'#E8F4EF':'#EDF1F5');
  const util=D.limit>0?(m.bill/D.limit*100).toFixed(0)+'%':'—';
  tips.push("<strong>"+esc(m.label)+"</strong><br>Status code: "+m.status
    +" ("+esc(m.statusText)+")<br>Bill: NT$ "+Math.round(m.bill).toLocaleString()
    +"<br>Payment: NT$ "+Math.round(m.pay).toLocaleString()
    +"<br>Util vs. limit: "+esc(util));
  out+="<g class='sp-col' style='cursor:pointer' data-ti='"+i+"'>";
  out+="<rect x='"+(cx-34)+"' y='6' width='68' height='104' fill='transparent'/>";
  out+="<rect x='"+(cx-19)+"' y='"+(baseY-bh)+"' width='17' height='"+bh
    +"' rx='2' fill='#CBD5E1'/>";
  out+="<rect x='"+(cx+2)+"' y='"+(baseY-ph)+"' width='17' height='"+ph
    +"' rx='2' fill='#143A5E'/>";
  out+="<text x='"+cx+"' y='90' font-size='10.5' font-weight='600' fill='#3B4758'"
    +" text-anchor='middle'>"+esc(m.short)+"</text>";
  out+="<rect x='"+(cx-24)+"' y='95' width='48' height='15' rx='3' fill='"+bg+"'/>";
  out+="<text x='"+cx+"' y='105.5' font-size='9.2' font-weight='600' fill='"+sc
    +"' text-anchor='middle'>"+(m.status>=1?('+'+m.status+'m'):('c='+m.status))+"</text>";
  out+="</g>";
}});
svg.innerHTML=out;
bindTips(svg,tips);
"""
    return wrap_widget_doc(body, css, js)


def build_risk_gauge_html(
    probability: float,
    threshold: float,
    *,
    base_rate: float = 0.2213,
) -> str:
    """Animated semicircular gauge separating continuous probability from t* cutoff."""
    p_json = safe_json_for_script({"p": probability, "t": threshold, "b": base_rate})
    css = """
.rg-wrap { padding: 14px 18px 12px 18px; display: grid; gap: 18px;
  grid-template-columns: minmax(215px, 0.9fr) minmax(0, 1.4fr); align-items: center; }
.rg-svg { width: 100%; max-width: 265px; height: auto; display: block; margin: 0 auto; }
.rg-arc { transition: stroke-dashoffset 820ms var(--crs-ease); }
.rg-needle { transition: transform 820ms var(--crs-ease); transform-origin: 140px 134px; }
.rg-track-box { display: flex; flex-direction: column; gap: 10px; }
.rg-scale-bar { position: relative; height: 22px; border-radius: 4px; overflow: visible;
  display: flex; border: 1px solid var(--crs-border); }
.rg-zone-low { background: var(--crs-low-bg); border-radius: 3px 0 0 3px;
  display: flex; align-items: center; padding-left: 8px;
  font-size: 10px; font-weight: 600; color: var(--crs-low); }
.rg-zone-high { background: var(--crs-high-bg); border-radius: 0 3px 3px 0;
  display: flex; align-items: center; justify-content: flex-end; padding-right: 8px;
  font-size: 10px; font-weight: 600; color: var(--crs-high); }
.rg-fill-bar { position: absolute; left: 0; top: 5px; height: 10px; border-radius: 2px;
  transition: width 820ms var(--crs-ease); }
.rg-marker { position: absolute; top: -6px; bottom: -6px; width: 2px; background: #143A5E; }
.rg-dot { position: absolute; top: 3px; width: 14px; height: 14px; border-radius: 50%;
  border: 2px solid #FFFFFF; box-shadow: 0 1px 4px rgba(15,23,42,0.3);
  transform: translateX(-50%); transition: left 820ms var(--crs-ease); }
.rg-axis { display: flex; justify-content: space-between; font-size: 10px;
  color: var(--crs-ink-muted); margin-top: 2px; }
.rg-note { font-size: 11.5px; color: var(--crs-ink-2); line-height: 1.45; }
@media (max-width: 640px) { .rg-wrap { grid-template-columns: 1fr; } }
"""
    body = """
<div class='crs-card rg-wrap crs-anim-rise'>
  <svg class='rg-svg' viewBox='0 0 280 186' role='img'
       aria-label='Animated probability versus threshold gauge'>
    <path id='rg-low' fill='none' stroke='#D7ECE3' stroke-width='18'/>
    <path id='rg-high' fill='none' stroke='#F6DBD7' stroke-width='18'/>
    <path id='rg-fill' class='rg-arc' d='M 28 134 A 112 112 0 0 1 252 134'
          fill='none' stroke='#143A5E' stroke-width='18' stroke-linecap='round'/>
    <g id='rg-ticks'></g>
    <g id='rg-needle' class='rg-needle'>
      <line x1='140' y1='134' x2='140' y2='32' stroke='#0F172A'
            stroke-width='2.4' stroke-linecap='round'/>
      <circle cx='140' cy='134' r='6' fill='#0F172A'/>
      <circle cx='140' cy='134' r='2.5' fill='#FFFFFF'/>
    </g>
    <text id='rg-pct' x='140' y='168' font-size='22' font-weight='700'
          fill='#0F172A' text-anchor='middle' class='tnum'>0.00%</text>
    <text x='140' y='182' font-size='9.5' fill='#596577'
          text-anchor='middle'>Estimated probability</text>
    <text x='28' y='152' font-size='9.5' fill='#596577' text-anchor='middle'>0%</text>
    <text x='252' y='152' font-size='9.5' fill='#596577' text-anchor='middle'>100%</text>
  </svg>
  <div class='rg-track-box'>
    <div style='display:flex;justify-content:space-between;align-items:center;gap:8px'>
      <span style='font-size:12px;font-weight:600'>Linear probability &amp; cutoff band</span>
      <span id='rg-badge' class='crs-pill-tag'>—</span>
    </div>
    <div>
      <div class='rg-scale-bar' id='rg-bar'>
        <div id='rg-zl' class='rg-zone-low'>Lower</div>
        <div id='rg-zh' class='rg-zone-high'>Higher risk zone</div>
        <div id='rg-fbar' class='rg-fill-bar' style='width:0%'></div>
        <div id='rg-tmark' class='rg-marker'></div>
        <div id='rg-dot' class='rg-dot' style='left:0%'></div>
      </div>
      <div class='rg-axis tnum'><span>0%</span><span>25%</span><span>50%</span>
        <span>75%</span><span>100%</span></div>
    </div>
    <div id='rg-note' class='rg-note'></div>
  </div>
</div>
"""
    js = f"""
const D={p_json};
const cx=140,cy=134,R=112,L=Math.PI*R;
function pt(p){{const a=Math.PI*(1-Math.max(0,Math.min(1,p)));
  return [cx+R*Math.cos(a),cy-R*Math.sin(a)];}}
function arc(p0,p1){{const a=pt(p0),b=pt(p1);
  return 'M '+a[0]+' '+a[1]+' A '+R+' '+R+' 0 0 1 '+b[0]+' '+b[1];}}
document.getElementById('rg-low').setAttribute('d',arc(0,D.t));
document.getElementById('rg-high').setAttribute('d',arc(D.t,1));
const tA=Math.PI*(1-D.t);
const bA=Math.PI*(1-D.b);
document.getElementById('rg-ticks').innerHTML=
  "<line x1='"+(cx+(R-13)*Math.cos(tA))+"' y1='"+(cy-(R-13)*Math.sin(tA))
  +"' x2='"+(cx+(R+13)*Math.cos(tA))+"' y2='"+(cy-(R+13)*Math.sin(tA))
  +"' stroke='#143A5E' stroke-width='2.6'/>"
  +"<text x='"+(cx+(R+20)*Math.cos(tA))+"' y='"+(cy-(R+20)*Math.sin(tA)+2)
  +"' font-size='9.5' font-weight='700' fill='#143A5E' text-anchor='end'>"
  +"t*="+Math.round(D.t*100)+"%</text>"
  +"<line x1='"+(cx+(R-9)*Math.cos(bA))+"' y1='"+(cy-(R-9)*Math.sin(bA))
  +"' x2='"+(cx+(R+9)*Math.cos(bA))+"' y2='"+(cy-(R+9)*Math.sin(bA))
  +"' stroke='#596577' stroke-width='1.5' stroke-dasharray='2,2'/>";
const fill=document.getElementById('rg-fill');
fill.setAttribute('stroke-dasharray',String(L));
fill.setAttribute('stroke-dashoffset',String(L));
const high=D.p>=D.t, col=high?'#A03025':'#185C45';
fill.style.stroke=col;
document.getElementById('rg-zl').style.width=(D.t*100)+'%';
document.getElementById('rg-zh').style.width=((1-D.t)*100)+'%';
document.getElementById('rg-tmark').style.left=(D.t*100)+'%';
document.getElementById('rg-fbar').style.background=col;
document.getElementById('rg-dot').style.background=col;
const badge=document.getElementById('rg-badge');
badge.className='crs-pill-tag '+(high?'high':'low');
badge.textContent=high?'Class 1 · Above t*':'Class 0 · Below t*';
const delta=(D.p-D.t)*100;
const ratio=(D.p/Math.max(D.b,0.001)).toFixed(2);
document.getElementById('rg-note').innerHTML=
  "<strong>"+(delta>=0?'+':'')+delta.toFixed(1)+" pp</strong> vs. frozen threshold "
  +"<span class='mono'>t*="+Math.round(D.t*100)+"%</span> · <strong>"+ratio
  +"×</strong> the untouched test base default rate ("+(D.b*100).toFixed(1)+"%).";
const run=()=>{{
  fill.style.strokeDashoffset=String(L*(1-Math.max(0,Math.min(1,D.p))));
  const deg=-90+Math.max(0,Math.min(1,D.p))*180;
  document.getElementById('rg-needle').style.transform='rotate('+deg+'deg)';
  document.getElementById('rg-fbar').style.width=(D.p*100)+'%';
  document.getElementById('rg-dot').style.left=(D.p*100)+'%';
  animCount(document.getElementById('rg-pct'),D.p*100,2,'%',760);
}};
if(REDUCED)run(); else requestAnimationFrame(()=>setTimeout(run,60));
"""
    return wrap_widget_doc(body, css, js)


def build_saabas_waterfall_html(
    drivers: Sequence[dict[str, Any]],
    *,
    base_value: float,
    predicted_prob: float,
    title: str = "Local feature contributions (exact Saabas path decomposition)",
    other_count: int = 0,
) -> str:
    """Interactive Waterfall / Diverging bar toggle chart with residual reconciliation."""
    shown_sum = sum(float(d.get("c", 0.0)) for d in drivers)
    residual = (float(predicted_prob) - float(base_value)) - shown_sum
    data_json = safe_json_for_script(
        {
            "drivers": list(drivers),
            "base": base_value,
            "pred": predicted_prob,
            "title": title,
            "residual": residual,
            "otherCount": other_count,
        }
    )
    css = """
.wf-card { padding: 13px 16px 12px 16px; }
.wf-head { display: flex; justify-content: space-between; align-items: center;
  gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
.wf-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.wf-sub { font-size: 11px; color: var(--crs-ink-muted); }
.wf-svg { width: 100%; max-width: 900px; margin: 0 auto; height: auto; display: block; }
.wf-bar { transition: opacity 160ms ease, transform 480ms var(--crs-ease); }
.wf-row:hover .wf-bar { opacity: 1 !important; filter: brightness(1.06); }
"""
    body = """
<div class='crs-card wf-card crs-anim-rise'>
  <div class='wf-head'>
    <div>
      <div id='wf-title' class='wf-title'></div>
      <div id='wf-sub' class='wf-sub'></div>
    </div>
    <div id='wf-mode' class='crs-seg' role='tablist' aria-label='Contribution chart view'>
      <button type='button' role='tab' class='active' data-m='diverging'>Diverging bars</button>
      <button type='button' role='tab' data-m='waterfall'>Step waterfall</button>
    </div>
  </div>
  <svg id='wf-svg' class='wf-svg' viewBox='0 0 760 280' role='img'
       aria-label='Interactive feature contribution chart'></svg>
</div>
"""
    js = f"""
const D={data_json};
document.getElementById('wf-title').textContent=D.title;
document.getElementById('wf-sub').textContent=
  "Prior "+(D.base*100).toFixed(1)+"% → Estimate "+(D.pred*100).toFixed(1)+
  "% (hover any bar for entered value and exact shift)";
const svg=document.getElementById('wf-svg');
let mode='diverging';
document.querySelectorAll('#wf-mode button').forEach(b=>{{
  b.onclick=()=>{{
    mode=b.dataset.m;
    document.querySelectorAll('#wf-mode button').forEach(x=>{{
      x.classList.toggle('active',x===b);
      x.setAttribute('aria-selected',x===b?'true':'false');
    }});
    draw();
  }};
}});
function draw(){{
  const items=[...D.drivers];
  if(Math.abs(D.residual)>=0.0005){{
    const oLbl=D.otherCount>0
      ?('Other features ('+D.otherCount+')')
      :'Other remaining features';
    items.push({{label:oLbl,val:'Combined residual',c:D.residual,isOther:true}});
  }}
  if(!items.length){{
    svg.innerHTML="<text x='380' y='120' text-anchor='middle' fill='#596577'"
      +" font-size='12'>No non-zero feature contributions available.</text>";
    return;
  }}
  const rowH=28, topPad=22, botPad=30, leftW=255, rightW=74;
  const chartW=760-leftW-rightW;
  const ordered=items.sort((a,b)=>{{
    if(!!a.isOther!==!!b.isOther)return a.isOther?1:-1;
    return mode==='waterfall'?(Math.abs(b.c)-Math.abs(a.c)):(b.c-a.c);
  }});
  const rows=mode==='waterfall'
    ?[{{label:'Root prior (training avg)',val:'',c:D.base,isAnchor:true}},
      ...ordered,
      {{label:'Final estimate',val:'',c:D.pred,isEnd:true}}]
    :ordered;
  const H=topPad+rows.length*rowH+botPad;
  svg.setAttribute('viewBox','0 0 760 '+H);
  let out='';
  const tips=[];
  if(mode==='diverging'){{
    const maxA=Math.max(0.04,...rows.map(r=>Math.abs(r.c)))*1.18;
    const x0=leftW+chartW/2;
    [-maxA*0.75,-maxA*0.375,0,maxA*0.375,maxA*0.75].forEach(t=>{{
      const x=x0+(t/maxA)*(chartW/2);
      out+="<line x1='"+x+"' y1='"+topPad+"' x2='"+x+"' y2='"+(H-botPad)
        +"' stroke='"+(t===0?'#0F172A':'#E5EAF0')+"' stroke-width='"+(t===0?'1.1':'0.8')+"'/>";
      out+="<text x='"+x+"' y='"+(H-10)+"' font-size='9.5' fill='#596577' text-anchor='middle'>"
        +((t*100)>=0?'+':'')+(t*100).toFixed(1)+" pp</text>";
    }});
    rows.forEach((r,i)=>{{
      const y=topPad+i*rowH+rowH/2;
      const w=Math.max(2,Math.abs(r.c)/maxA*(chartW/2));
      const x=r.c>=0?x0:x0-w;
      const col=r.isOther?'#98A4B5':(r.c>=0?'#A03025':'#185C45');
      const txtCol=r.isOther?'#3B4758':col;
      const ti=tips.length;
      tips.push("<strong>"+esc(r.label)+"</strong><br>Input: "+esc(r.val)
        +"<br>Shift: "+(r.c>=0?'+':'')+(r.c*100).toFixed(2)+" pp");
      out+="<g class='wf-row' data-ti='"+ti+"' style='cursor:pointer'>";
      out+="<rect x='0' y='"+(topPad+i*rowH)+"' width='760' height='"+rowH
        +"' fill='transparent'/>";
      out+="<text x='"+(leftW-10)+"' y='"+(y+3.5)+"' font-size='11' fill='#0F172A'"
        +" text-anchor='end'>"+esc(r.label.length>28?r.label.slice(0,27)+'…':r.label)+"</text>";
      out+="<rect class='wf-bar' x='"+x+"' y='"+(y-8.5)+"' width='"+w+"' height='17'"
        +" rx='2.5' fill='"+col+"' opacity='0.9'/>";
      const tx=r.c>=0?x+w+6:x-6;
      out+="<text x='"+tx+"' y='"+(y+3.5)+"' font-size='10' font-weight='600' fill='"+txtCol
        +"' text-anchor='"+(r.c>=0?'start':'end')+"'>"+(r.c>=0?'+':'')
        +(r.c*100).toFixed(1)+" pp</text>";
      out+="</g>";
    }});
  }} else {{
    let cum=D.base;
    const pts=[0, cum];
    rows.forEach(r=>{{if(!r.isAnchor&&!r.isEnd){{cum+=r.c;pts.push(cum);}}}});
    pts.push(D.pred);
    const minV=Math.min(0,...pts);
    const maxV=Math.max(0.4,...pts,D.pred,D.base)*1.12;
    const span=Math.max(0.1,maxV-minV);
    const xOf=v=>leftW+((v-minV)/span)*chartW;
    const step=maxV>0.6?0.25:0.2;
    for(let t=Math.ceil(minV/step)*step;t<=maxV+0.001;t+=step){{
      const x=xOf(t);
      out+="<line x1='"+x+"' y1='"+topPad+"' x2='"+x+"' y2='"+(H-botPad)
        +"' stroke='"+(Math.abs(t)<1e-6?'#0F172A':'#E5EAF0')+"' stroke-width='0.8'/>";
      out+="<text x='"+x+"' y='"+(H-10)+"' font-size='9.5' fill='#596577' text-anchor='middle'>"
        +Math.round(t*100)+"%</text>";
    }}
    let run=D.base;
    rows.forEach((r,i)=>{{
      const y=topPad+i*rowH+rowH/2;
      let x,w,col,txtCol,txt,tip;
      if(r.isAnchor||r.isEnd){{
        x=xOf(0);w=Math.max(2,Math.abs(xOf(r.c)-xOf(0)));
        col=r.isEnd?'#143A5E':'#98A4B5';txtCol=col;
        txt=(r.c*100).toFixed(1)+'%';
        tip="<strong>"+esc(r.label)+"</strong><br>Probability: "+txt;
      }} else {{
        const next=run+r.c;
        x=xOf(Math.min(run,next));
        w=Math.max(2,Math.abs(xOf(next)-xOf(run)));
        col=r.isOther?'#98A4B5':(r.c>=0?'#A03025':'#185C45');
        txtCol=r.isOther?'#3B4758':col;
        txt=(r.c>=0?'+':'')+(r.c*100).toFixed(1)+' pp';
        tip="<strong>"+esc(r.label)+"</strong><br>Input: "+esc(r.val)
          +"<br>Shift: "+txt+"<br>Running total: "+(next*100).toFixed(2)+"%";
        run=next;
      }}
      const ti=tips.length;
      tips.push(tip);
      out+="<g class='wf-row' data-ti='"+ti+"' style='cursor:pointer'>";
      out+="<rect x='0' y='"+(topPad+i*rowH)+"' width='760' height='"+rowH
        +"' fill='transparent'/>";
      out+="<text x='"+(leftW-10)+"' y='"+(y+3.5)+"' font-size='11'"
        +" font-weight='"+((r.isAnchor||r.isEnd)?'600':'400')+"' fill='#0F172A'"
        +" text-anchor='end'>"+esc(r.label.length>28?r.label.slice(0,27)+'…':r.label)+"</text>";
      out+="<rect class='wf-bar' x='"+x+"' y='"+(y-8.5)+"' width='"+w+"' height='17'"
        +" rx='2.5' fill='"+col+"' opacity='0.9'/>";
      out+="<text x='"+(x+w+6)+"' y='"+(y+3.5)+"' font-size='10' font-weight='600'"
        +" fill='"+txtCol+"'>"+txt+"</text>";
      out+="</g>";
    }});
  }}
  svg.innerHTML=out;
  bindTips(svg,tips);
}}
draw();
"""
    return wrap_widget_doc(body, css, js)


def build_scenario_benchmark_html(
    rows: Sequence[dict[str, Any]],
    *,
    threshold: float,
) -> str:
    """Animated bar comparison placing the current assessment alongside synthetic presets."""
    data_json = safe_json_for_script({"rows": list(rows), "threshold": threshold})
    css = """
.bm-card { padding: 13px 16px; }
.bm-head { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); margin-bottom: 10px;
  display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
.bm-list { display: flex; flex-direction: column; gap: 9px; }
.bm-row { display: grid; grid-template-columns: minmax(145px, 1.15fr) 1fr 64px;
  gap: 10px; align-items: center; }
.bm-lbl { font-size: 11.5px; color: var(--crs-ink-2); }
.bm-lbl.me { color: var(--crs-ink); font-weight: 700; }
.bm-track { position: relative; height: 14px; background: var(--crs-subtle);
  border-radius: 3px; overflow: visible; }
.bm-fill { height: 100%; border-radius: 3px; transition: width 680ms var(--crs-ease); }
.bm-thr { position: absolute; top: -4px; bottom: -4px; width: 1.5px;
  background: var(--crs-accent); }
.bm-val { font-size: 12px; font-weight: 600; text-align: right; color: var(--crs-ink); }
@media (max-width: 500px) {
  .bm-row { grid-template-columns: 1fr 54px; gap: 4px 8px; }
  .bm-lbl { grid-column: 1 / -1; }
}
"""
    body = """
<div class='crs-card bm-card crs-anim-rise'>
  <div class='bm-head'>
    <span>Benchmark comparison against synthetic presets &amp; base rate</span>
    <span class='mono' style='font-size:10.5px;color:var(--crs-accent)' id='bm-t'></span>
  </div>
  <div id='bm-list' class='bm-list'></div>
</div>
"""
    js = f"""
const D={data_json};
document.getElementById('bm-t').textContent='Dashed marker: t* = '+Math.round(D.threshold*100)+'%';
const list=document.getElementById('bm-list');
D.rows.forEach((r,i)=>{{
  const high=r.prob>=D.threshold;
  const col=r.isBase?'#98A4B5':(high?'#A03025':'#185C45');
  const tip="<strong>"+esc(r.label)+"</strong><br>Est. probability: "
    +(r.prob*100).toFixed(2)+"%<br>"+esc(r.note||'');
  const el=document.createElement('div');
  el.className='bm-row';
  el.innerHTML="<div class='bm-lbl "+(r.isMe?'me':'')+"'>"+esc(r.label)+"</div>"
    +"<div class='bm-track'><div class='bm-fill' id='bf-"+i+"' style='width:0%;background:"+col
    +(r.isMe?';box-shadow:0 0 0 1.5px #143A5E':'')+"'></div>"
    +"<div class='bm-thr' style='left:"+(D.threshold*100)+"%'></div></div>"
    +"<div class='bm-val tnum' style='color:"+col+"'>"+(r.prob*100).toFixed(1)+"%</div>";
  el.addEventListener('mouseenter',e=>showTip(e,tip));
  el.addEventListener('mousemove',moveTip);
  el.addEventListener('mouseleave',hideTip);
  list.appendChild(el);
  const go=()=>{{
    const bar=document.getElementById('bf-'+i);
    if(bar)bar.style.width=Math.max(1,Math.min(100,r.prob*100)).toFixed(1)+'%';
  }};
  if(REDUCED)go(); else setTimeout(go,80+i*70);
}});
"""
    return wrap_widget_doc(body, css, js)
