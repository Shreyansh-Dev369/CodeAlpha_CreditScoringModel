"""Interactive zero-lag SVG/CSS/JS analytics widgets for Insights, Explainability, and Fairness.

Every widget embeds real verified repository data (zero fabricated numbers), works offline with
zero extra dependencies, escapes all strings safely, respects prefers-reduced-motion, and adapts
fluidly to desktop, laptop, and mobile viewports.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.app.interactive_widgets import safe_json_for_script, wrap_widget_doc


def build_threshold_simulator_html(
    sweep_rows: Sequence[dict[str, Any]],
    scenarios: Sequence[dict[str, Any]],
    *,
    frozen_threshold: float,
    initial_threshold: float,
) -> str:
    """Zero-lag 60fps threshold curve + live 2x2 Confusion Matrix + FN:FP cost meter."""
    data_json = safe_json_for_script(
        {
            "sweep": list(sweep_rows),
            "scenarios": list(scenarios),
            "frozen": frozen_threshold,
            "initial": initial_threshold,
        }
    )
    css = """
.ts-card { padding: 14px 16px 13px 16px; }
.ts-top { display: flex; justify-content: space-between; align-items: flex-start;
  gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
.ts-title { font-size: 13px; font-weight: 600; color: var(--crs-ink); }
.ts-sub { font-size: 11px; color: var(--crs-ink-muted); margin-top: 1px; }
.ts-presets { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }
.ts-pill { appearance: none; border: 1px solid var(--crs-border);
  background: var(--crs-canvas); color: var(--crs-ink-2); border-radius: 4px;
  font-family: var(--crs-font-sans); font-size: 11px; font-weight: 500;
  padding: 4px 9px; cursor: pointer; transition: all 140ms var(--crs-ease); }
.ts-pill:hover { border-color: #9FB2C9; color: var(--crs-ink); }
.ts-pill.active { background: var(--crs-accent); border-color: var(--crs-accent);
  color: #FFFFFF; font-weight: 600; }
.ts-grid { display: grid; grid-template-columns: minmax(0, 1.48fr) minmax(240px, 1fr);
  gap: 14px; align-items: start; }
.ts-slider-row { display: flex; align-items: center; gap: 10px; margin: 8px 0 10px 0;
  background: var(--crs-canvas); border: 1px solid var(--crs-border);
  border-radius: 5px; padding: 7px 12px; }
.ts-range { flex: 1; accent-color: #143A5E; cursor: pointer; }
.ts-tval { font-size: 14px; font-weight: 700; color: var(--crs-accent); min-width: 68px;
  text-align: right; }
.ts-kpis { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 7px;
  margin-top: 8px; }
.ts-kpi { background: var(--crs-canvas); border: 1px solid var(--crs-border);
  border-radius: 4px; padding: 6px 8px; }
.ts-kl { font-size: 10px; color: var(--crs-ink-muted); }
.ts-kv { font-size: 14px; font-weight: 600; color: var(--crs-ink); margin-top: 1px; }
.cm-box { background: var(--crs-canvas); border: 1px solid var(--crs-border);
  border-radius: 5px; padding: 10px; }
.cm-title { font-size: 11.5px; font-weight: 600; color: var(--crs-ink);
  margin-bottom: 6px; display: flex; justify-content: space-between; }
.cm-grid { display: grid; grid-template-columns: 56px 1fr 1fr; gap: 5px;
  align-items: stretch; }
.cm-hdr { font-size: 9.8px; font-weight: 600; color: var(--crs-ink-muted);
  text-align: center; padding: 2px; }
.cm-rhdr { font-size: 9.8px; font-weight: 600; color: var(--crs-ink-muted);
  display: flex; align-items: center; justify-content: flex-end; padding-right: 4px;
  text-align: right; }
.cm-cell { border-radius: 4px; padding: 9px 7px; text-align: center;
  border: 1px solid var(--crs-border); transition: background-color 220ms ease; }
.cm-num { font-size: 16px; font-weight: 700; color: var(--crs-ink); }
.cm-tag { font-size: 10px; font-weight: 600; margin-top: 1px; }
.cm-pct { font-size: 9.5px; color: var(--crs-ink-muted); margin-top: 1px; }
.cost-box { margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--crs-border); }
.cost-row { display: grid; grid-template-columns: 74px 1fr 50px; gap: 7px;
  align-items: center; font-size: 10.5px; margin-top: 5px; }
.cost-track { height: 7px; background: var(--crs-subtle); border-radius: 3px;
  overflow: hidden; }
.cost-fill { height: 100%; border-radius: 3px; background: var(--crs-accent-2);
  transition: width 260ms var(--crs-ease); }
.lg-row { display: flex; flex-wrap: wrap; gap: 12px; font-size: 10.5px;
  color: var(--crs-ink-muted); margin-top: 6px; }
.lg-swatch { display: inline-block; width: 12px; height: 2.5px; vertical-align: middle;
  margin-right: 4px; border-radius: 1px; }
@media (max-width: 720px) {
  .ts-grid { grid-template-columns: 1fr; }
  .ts-kpis { grid-template-columns: repeat(2, minmax(0,1fr)); }
}
"""
    body = """
<div class='crs-card ts-card crs-anim-rise'>
  <div class='ts-top'>
    <div>
      <div class='ts-title'>Interactive validation threshold &amp; confusion-matrix explorer</div>
      <div class='ts-sub'>Validation set (n = 4,500) — read-only exploration;
        frozen t* remains unchanged</div>
    </div>
    <span class='crs-pill-tag'>Validation sweep</span>
  </div>
  <div id='ts-presets' class='ts-presets' aria-label='Threshold scenario presets'></div>
  <div class='ts-slider-row'>
    <span style='font-size:11.5px;font-weight:500;color:var(--crs-ink-2)'>Threshold (t)</span>
    <input id='ts-range' class='ts-range' type='range' aria-label='Inspect threshold'/>
    <span id='ts-tval' class='ts-tval mono'>t = 0.29</span>
  </div>
  <div class='ts-grid'>
    <div>
      <svg id='ts-svg' viewBox='0 0 540 245' style='width:100%;height:auto;display:block;
           cursor:crosshair' role='img' aria-label='Precision recall F1 threshold curve'></svg>
      <div class='lg-row'>
        <span><i class='lg-swatch' style='background:#143A5E'></i>Precision</span>
        <span><i class='lg-swatch' style='background:#246E7D'></i>Recall (TPR)</span>
        <span><i class='lg-swatch' style='background:#185C45'></i>F1-score</span>
        <span><i class='lg-swatch' style='background:#A03025'></i>FPR</span>
        <span><i class='lg-swatch' style='background:#0F172A'></i>Frozen t*</span>
      </div>
      <div id='ts-kpis' class='ts-kpis'></div>
    </div>
    <div class='cm-box'>
      <div class='cm-title'>
        <span>Validation confusion matrix</span>
        <span id='cm-flag' class='mono' style='font-size:10px;color:var(--crs-ink-muted)'></span>
      </div>
      <div class='cm-grid'>
        <div></div>
        <div class='cm-hdr'>Pred: 0 (Lower)</div>
        <div class='cm-hdr'>Pred: 1 (Higher)</div>
        <div id='cm-act0' class='cm-rhdr'>Actual 0</div>
        <div id='cm-tn' class='cm-cell'><div class='cm-num tnum'>0</div>
          <div class='cm-tag' style='color:#185C45'>TN</div><div class='cm-pct'></div></div>
        <div id='cm-fp' class='cm-cell'><div class='cm-num tnum'>0</div>
          <div class='cm-tag' style='color:#A03025'>FP</div><div class='cm-pct'></div></div>
        <div id='cm-act1' class='cm-rhdr'>Actual 1</div>
        <div id='cm-fn' class='cm-cell'><div class='cm-num tnum'>0</div>
          <div class='cm-tag' style='color:#82550A'>FN (missed)</div>
          <div class='cm-pct'></div></div>
        <div id='cm-tp' class='cm-cell'><div class='cm-num tnum'>0</div>
          <div class='cm-tag' style='color:#143A5E'>TP (caught)</div>
          <div class='cm-pct'></div></div>
      </div>
      <div class='cost-box'>
        <div style='font-size:10.5px;font-weight:600;color:var(--crs-ink-2)'>
          Hypothetical cost per 1,000 accounts (lower = better)</div>
        <div id='cost-bars'></div>
      </div>
    </div>
  </div>
</div>
"""
    js = f"""
const D={data_json};
const S=D.sweep;
const minT=S[0].t, maxT=S[S.length-1].t;
const range=document.getElementById('ts-range');
range.min=String(minT); range.max=String(maxT); range.step='0.01';
range.value=String(D.initial);
const pWrap=document.getElementById('ts-presets');
D.scenarios.forEach(sc=>{{
  const b=document.createElement('button');
  b.type='button';b.className='ts-pill';b.dataset.t=String(sc.t);
  b.textContent=sc.label+' ('+sc.t.toFixed(2)+')';
  b.onclick=()=>setT(sc.t);
  pWrap.appendChild(b);
}});
const W=540,H=245,padL=40,padR=14,padT=14,padB=30;
const cW=W-padL-padR, cH=H-padT-padB;
const xPos=t=>padL+(t-minT)/(maxT-minT)*cW;
const yPos=v=>padT+(1-v)*cH;
const svg=document.getElementById('ts-svg');
function linePath(key){{
  return S.map((r,i)=>(i===0?'M':'L')+xPos(r.t).toFixed(1)+','+yPos(r[key]).toFixed(1)).join(' ');
}}
let staticSvg='';
[0,0.25,0.5,0.75,1].forEach(v=>{{
  const y=yPos(v);
  staticSvg+="<line x1='"+padL+"' y1='"+y+"' x2='"+(W-padR)+"' y2='"+y
    +"' stroke='#E5EAF0' stroke-width='0.8'/>";
  staticSvg+="<text x='"+(padL-6)+"' y='"+(y+3)+"' font-size='9.5' fill='#596577'"
    +" text-anchor='end'>"+Math.round(v*100)+"%</text>";
}});
for(let t=0.1;t<=maxT+0.001;t+=0.1){{
  const x=xPos(t);
  staticSvg+="<text x='"+x+"' y='"+(H-10)+"' font-size='9.5' fill='#596577'"
    +" text-anchor='middle'>"+t.toFixed(1)+"</text>";
}}
staticSvg+="<path d='"+linePath('prec')+"' fill='none' stroke='#143A5E' stroke-width='2.1'/>";
staticSvg+="<path d='"+linePath('rec')+"' fill='none' stroke='#246E7D' stroke-width='2.1'/>";
staticSvg+="<path d='"+linePath('f1')+"' fill='none' stroke='#185C45' stroke-width='2.4'/>";
staticSvg+="<path d='"+linePath('fpr')+"' fill='none' stroke='#A03025' stroke-width='1.5'"
  +" stroke-dasharray='4,3' opacity='0.8'/>";
const fx=xPos(D.frozen);
staticSvg+="<line x1='"+fx+"' y1='"+padT+"' x2='"+fx+"' y2='"+(H-padB)
  +"' stroke='#0F172A' stroke-width='1.4' stroke-dasharray='3,3'/>";
staticSvg+="<text x='"+(fx+3)+"' y='"+(padT+10)+"' font-size='9' font-weight='700'"
  +" fill='#0F172A'>t*="+D.frozen.toFixed(2)+"</text>";
staticSvg+="<g id='dyn-marker'></g>";
staticSvg+="<rect id='scrub-hit' x='"+padL+"' y='"+padT+"' width='"+cW+"' height='"+cH
  +"' fill='transparent'/>";
svg.innerHTML=staticSvg;
const hit=document.getElementById('scrub-hit');
hit.addEventListener('click',e=>{{
  const rect=svg.getBoundingClientRect();
  const rx=(e.clientX-rect.left)/rect.width*W;
  const t=minT+Math.max(0,Math.min(1,(rx-padL)/cW))*(maxT-minT);
  setT(Math.round(t*100)/100);
}});
range.addEventListener('input',()=>setT(parseFloat(range.value)));
const maxC2=Math.max(...S.map(r=>r.c2)), maxC3=Math.max(...S.map(r=>r.c3)),
  maxC5=Math.max(...S.map(r=>r.c5));
function nearest(t){{
  let best=S[0], bd=9;
  for(const r of S){{const d=Math.abs(r.t-t);if(d<bd){{bd=d;best=r;}}}}
  return best;
}}
function setT(val){{
  const r=nearest(val);
  range.value=String(r.t);
  document.getElementById('ts-tval').textContent='t = '+r.t.toFixed(2);
  document.querySelectorAll('.ts-pill').forEach(b=>{{
    b.classList.toggle('active',Math.abs(parseFloat(b.dataset.t)-r.t)<0.005);
  }});
  const x=xPos(r.t);
  document.getElementById('dyn-marker').innerHTML=
    "<line x1='"+x+"' y1='"+padT+"' x2='"+x+"' y2='"+(H-padB)
    +"' stroke='#82550A' stroke-width='1.9'/>"
    +"<circle cx='"+x+"' cy='"+yPos(r.prec)+"' r='4' fill='#143A5E'"
    +" stroke='#FFF' stroke-width='1.5'/>"
    +"<circle cx='"+x+"' cy='"+yPos(r.rec)+"' r='4' fill='#246E7D'"
    +" stroke='#FFF' stroke-width='1.5'/>"
    +"<circle cx='"+x+"' cy='"+yPos(r.f1)+"' r='4.5' fill='#185C45'"
    +" stroke='#FFF' stroke-width='1.5'/>"
    +"<circle cx='"+x+"' cy='"+yPos(r.fpr)+"' r='3.5' fill='#A03025'"
    +" stroke='#FFF' stroke-width='1.2'/>";
  document.getElementById('ts-kpis').innerHTML=
    "<div class='ts-kpi'><div class='ts-kl'>Precision</div>"
    +"<div class='ts-kv tnum'>"+(r.prec*100).toFixed(1)+"%</div></div>"
    +"<div class='ts-kpi'><div class='ts-kl'>Recall (TPR)</div>"
    +"<div class='ts-kv tnum'>"+(r.rec*100).toFixed(1)+"%</div></div>"
    +"<div class='ts-kpi'><div class='ts-kl'>F1-score</div>"
    +"<div class='ts-kv tnum' style='color:#185C45'>"+r.f1.toFixed(4)+"</div></div>"
    +"<div class='ts-kpi'><div class='ts-kl'>Bal. Accuracy</div>"
    +"<div class='ts-kv tnum'>"+(r.bacc*100).toFixed(1)+"%</div></div>";
  document.getElementById('cm-flag').textContent=(r.ppr*100).toFixed(1)+'% flagged';
  const setCell=(id,cnt,pct,bg)=>{{
    const c=document.getElementById(id);
    c.style.backgroundColor=bg;
    c.querySelector('.cm-num').textContent=cnt.toLocaleString();
    c.querySelector('.cm-pct').textContent=pct;
  }};
  const nNeg=Math.max(1,r.tn+r.fp);
  const nPos=Math.max(1,r.fn+r.tp);
  document.getElementById('cm-act0').innerHTML='Actual 0<br>(n='+nNeg.toLocaleString()+')';
  document.getElementById('cm-act1').innerHTML='Actual 1<br>(n='+nPos.toLocaleString()+')';
  const tnA=0.06+0.24*(r.tn/nNeg), fpA=0.05+0.28*(r.fp/nNeg),
    fnA=0.05+0.28*(r.fn/nPos), tpA=0.06+0.26*(r.tp/nPos);
  setCell('cm-tn',r.tn,'Spec '+((r.tn/nNeg)*100).toFixed(1)+'%',
    'rgba(24,92,69,'+tnA.toFixed(2)+')');
  setCell('cm-fp',r.fp,'FPR '+((r.fp/nNeg)*100).toFixed(1)+'%',
    'rgba(160,48,37,'+fpA.toFixed(2)+')');
  setCell('cm-fn',r.fn,'FNR '+((r.fn/nPos)*100).toFixed(1)+'%',
    'rgba(130,85,10,'+fnA.toFixed(2)+')');
  setCell('cm-tp',r.tp,'TPR '+((r.tp/nPos)*100).toFixed(1)+'%',
    'rgba(20,58,94,'+tpA.toFixed(2)+')');
  document.getElementById('cost-bars').innerHTML=
    [['FN:FP 2:1',r.c2,maxC2,'#246E7D'],['FN:FP 3:1',r.c3,maxC3,'#143A5E'],
     ['FN:FP 5:1',r.c5,maxC5,'#82550A']].map(x=>
      "<div class='cost-row'><span>"+x[0]+"</span>"
      +"<div class='cost-track'><div class='cost-fill' style='width:"
      +(x[1]/x[2]*100).toFixed(1)+"%;background:"+x[3]+"'></div></div>"
      +"<span class='tnum' style='text-align:right;font-weight:600'>"+x[1].toFixed(0)
      +"</span></div>").join('');
}}
setT(D.initial);
"""
    return wrap_widget_doc(body, css, js)


def build_model_comparison_html(
    comp_rows: Sequence[dict[str, Any]],
    ablation_rows: Sequence[dict[str, Any]],
) -> str:
    """Interactive dumbbell chart (Baseline vs Optimized) + Feature Ablation view toggle."""
    data_json = safe_json_for_script({"comp": list(comp_rows), "ablation": list(ablation_rows)})
    css = """
.mc-card { padding: 13px 16px; }
.mc-head { display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
.mc-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.mc-sub { font-size: 11px; color: var(--crs-ink-muted); }
.mc-svg { width: 100%; max-width: 900px; margin: 0 auto; height: auto; display: block; }
.mc-lg { display: flex; gap: 14px; font-size: 10.5px; color: var(--crs-ink-muted);
  margin-top: 6px; }
.mc-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  margin-right: 4px; vertical-align: middle; }
"""
    body = """
<div class='crs-card mc-card crs-anim-rise'>
  <div class='mc-head'>
    <div>
      <div id='mc-title' class='mc-title'>Baseline → Optimized validation gains</div>
      <div id='mc-sub' class='mc-sub'>Hover any pair to inspect exact delta and Brier score</div>
    </div>
    <div id='mc-tabs' class='crs-seg' role='tablist'>
      <button type='button' role='tab' class='active' data-v='roc'>ROC-AUC</button>
      <button type='button' role='tab' data-v='pr'>PR-AUC</button>
      <button type='button' role='tab' data-v='brier'>Brier (↓ better)</button>
      <button type='button' role='tab' data-v='gap'>Overfit gap (↓)</button>
      <button type='button' role='tab' data-v='abl'>Feature ablation</button>
    </div>
  </div>
  <svg id='mc-svg' class='mc-svg' viewBox='0 0 760 235' role='img'
       aria-label='Interactive model optimization comparison chart'></svg>
  <div id='mc-lg' class='mc-lg'></div>
</div>
"""
    js = f"""
const D={data_json};
let view='roc';
const svg=document.getElementById('mc-svg');
document.querySelectorAll('#mc-tabs button').forEach(b=>{{
  b.onclick=()=>{{
    view=b.dataset.v;
    document.querySelectorAll('#mc-tabs button').forEach(x=>{{
      x.classList.toggle('active',x===b);
      x.setAttribute('aria-selected',x===b?'true':'false');
    }});
    draw();
  }};
}});
function draw(){{
  const leftW=185, rightW=72, topP=18, botP=26, rowH=31;
  const cW=760-leftW-rightW;
  let out='';
  const tips=[];
  if(view==='abl'){{
    const rows=D.ablation;
    const H=topP+rows.length*rowH+botP;
    svg.setAttribute('viewBox','0 0 760 '+H);
    const minV=0.0, maxV=0.65;
    document.getElementById('mc-title').textContent=
      'Feature-set ablation (validation PR-AUC)';
    document.getElementById('mc-sub').textContent=
      'Zero-based bar axis comparing raw_19, core_33, and engineered_43';
    [0.0,0.20,0.40,0.60].forEach(t=>{{
      const x=leftW+(t-minV)/(maxV-minV)*cW;
      out+="<line x1='"+x+"' y1='"+topP+"' x2='"+x+"' y2='"+(H-botP)
        +"' stroke='"+(t===0?'#B8C3D1':'#E5EAF0')+"' stroke-width='0.8'/>";
      out+="<text x='"+x+"' y='"+(H-8)+"' font-size='9.5' fill='#596577'"
        +" text-anchor='middle'>"+t.toFixed(2)+"</text>";
    }});
    rows.forEach((r,i)=>{{
      const y=topP+i*rowH+rowH/2;
      const w=Math.max(4,(r.val_pr-minV)/(maxV-minV)*cW);
      const isRF=r.family==='random_forest';
      const col=isRF?'#143A5E':'#246E7D';
      const ti=tips.length;
      tips.push("<strong>"+esc(r.id)+"</strong><br>Features: "+r.n+" ("+esc(r.enc)+")"
        +"<br>Val PR-AUC: "+r.val_pr.toFixed(4)+"<br>Val ROC-AUC: "+r.val_roc.toFixed(4)
        +"<br>CV PR-AUC: "+r.cv_pr.toFixed(4));
      out+="<g class='mc-row' data-ti='"+ti+"' style='cursor:pointer'>";
      out+="<rect x='0' y='"+(topP+i*rowH)+"' width='760' height='"+rowH+"' fill='transparent'/>";
      out+="<text x='"+(leftW-10)+"' y='"+(y+3.5)+"' font-size='10.8' fill='#0F172A'"
        +" text-anchor='end'>"+esc(r.id)+"</text>";
      out+="<rect x='"+leftW+"' y='"+(y-8)+"' width='"+w+"' height='16' rx='2.5'"
        +" fill='"+col+"' opacity='0.88'/>";
      out+="<text x='"+(leftW+w+7)+"' y='"+(y+3.5)+"' font-size='10' font-weight='600'"
        +" fill='"+col+"'>"+r.val_pr.toFixed(4)+"</text></g>";
    }});
    document.getElementById('mc-lg').innerHTML=
      "<span><i class='mc-dot' style='background:#143A5E'></i>Random Forest</span>"
      +"<span><i class='mc-dot' style='background:#246E7D'></i>Logistic Regression</span>";
  }} else {{
    const rows=D.comp;
    const cfg={{
      roc:['b_roc','o_roc','ROC-AUC (validation)',0.73,0.79,true],
      pr:['b_pr','o_pr','PR-AUC (validation)',0.49,0.57,true],
      brier:['b_brier','o_brier','Brier score (lower is better)',0.13,0.20,false],
      gap:['b_gap','o_gap','Train–Val PR-AUC overfit gap (lower is better)',0.0,0.26,false]
    }}[view];
    const [bk,ok,ttl,minV,maxV,higherBetter]=cfg;
    const H=topP+rows.length*rowH+botP;
    svg.setAttribute('viewBox','0 0 760 '+H);
    document.getElementById('mc-title').textContent='Baseline → Optimized · '+ttl;
    document.getElementById('mc-sub').textContent=
      'Dot plot (zoomed axis) — hover any row for exact baseline, optimized value, and change';
    for(let k=0;k<=4;k++){{
      const v=minV+(maxV-minV)*(k/4);
      const x=leftW+(k/4)*cW;
      out+="<line x1='"+x+"' y1='"+topP+"' x2='"+x+"' y2='"+(H-botP)
        +"' stroke='#E5EAF0' stroke-width='0.8'/>";
      out+="<text x='"+x+"' y='"+(H-8)+"' font-size='9.5' fill='#596577'"
        +" text-anchor='middle'>"+v.toFixed(3)+"</text>";
    }}
    rows.forEach((r,i)=>{{
      const y=topP+i*rowH+rowH/2;
      const bv=r[bk], ov=r[ok];
      const bx=leftW+Math.max(0,Math.min(1,(bv-minV)/(maxV-minV)))*cW;
      const ox=leftW+Math.max(0,Math.min(1,(ov-minV)/(maxV-minV)))*cW;
      const delta=ov-bv;
      const good=higherBetter?(delta>=0):(delta<=0);
      const col=good?'#143A5E':'#A03025';
      const ti=tips.length;
      tips.push("<strong>"+esc(r.label)+"</strong><br>Baseline (P05): "+bv.toFixed(4)
        +"<br>Optimized (P06): "+ov.toFixed(4)
        +"<br>Delta: "+(delta>=0?'+':'')+delta.toFixed(4));
      out+="<g class='mc-row' data-ti='"+ti+"' style='cursor:pointer'>";
      out+="<rect x='0' y='"+(topP+i*rowH)+"' width='760' height='"+rowH+"' fill='transparent'/>";
      out+="<text x='"+(leftW-10)+"' y='"+(y+3.5)+"' font-size='11'"
        +" font-weight='"+(r.label==='RF (unweighted)'?'700':'400')+"' fill='#0F172A'"
        +" text-anchor='end'>"+esc(r.label)+"</text>";
      out+="<line x1='"+bx+"' y1='"+y+"' x2='"+ox+"' y2='"+y+"' stroke='#B8C3D1'"
        +" stroke-width='3' stroke-linecap='round'/>";
      out+="<circle cx='"+bx+"' cy='"+y+"' r='5' fill='#98A4B5' stroke='#FFF' stroke-width='1.2'/>";
      out+="<circle cx='"+ox+"' cy='"+y+"' r='6' fill='"+col+"' stroke='#FFF' stroke-width='1.4'/>";
      out+="<text x='"+(Math.max(bx,ox)+10)+"' y='"+(y+3.5)+"' font-size='9.8'"
        +" font-weight='600' fill='"+col+"'>"+ov.toFixed(4)+"</text></g>";
    }});
    document.getElementById('mc-lg').innerHTML=
      "<span><i class='mc-dot' style='background:#98A4B5'></i>Phase 05 baseline</span>"
      +"<span><i class='mc-dot' style='background:#143A5E'></i>Phase 06 improved</span>"
      +"<span><i class='mc-dot' style='background:#A03025'></i>Worse after tuning</span>";
  }}
  svg.innerHTML=out;
  bindTips(svg,tips);
}}
draw();
"""
    return wrap_widget_doc(body, css, js)


def build_grouped_masking_html(groups: Sequence[dict[str, Any]]) -> str:
    """Interactive grouped permutation importance showing sibling masking ratios."""
    data_json = safe_json_for_script(list(groups))
    css = """
.gm-card { padding: 13px 16px; }
.gm-head { display: flex; justify-content: space-between; align-items: baseline;
  flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.gm-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.gm-list { display: flex; flex-direction: column; gap: 7px; }
.gm-row { display: grid; grid-template-columns: minmax(175px, 1.3fr) 1fr 64px;
  gap: 10px; align-items: center; padding: 5px 7px; border-radius: 4px;
  border: 1px solid transparent; cursor: pointer;
  transition: background-color 140ms ease, border-color 140ms ease; }
.gm-row:hover { background: var(--crs-canvas); }
.gm-row.active { background: var(--crs-accent-soft); border-color: #C7D4E4; }
.gm-lbl { font-size: 11.5px; color: var(--crs-ink); font-weight: 500; }
.gm-track { position: relative; height: 15px; background: var(--crs-subtle);
  border-radius: 3px; overflow: hidden; }
.gm-joint { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px;
  transition: width 600ms var(--crs-ease); }
.gm-ind { position: absolute; left: 0; top: 4px; bottom: 4px; background: rgba(255,255,255,0.65);
  border-radius: 2px; transition: width 600ms var(--crs-ease); }
.gm-val { text-align: right; font-size: 11.5px; font-weight: 600; color: var(--crs-ink); }
.gm-detail { margin-top: 10px; padding: 10px 12px; background: var(--crs-canvas);
  border: 1px solid var(--crs-border); border-left: 3px solid var(--crs-accent);
  border-radius: 4px; font-size: 11.5px; color: var(--crs-ink-2); }
.gm-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.gm-tag { font-size: 10.5px; padding: 2px 7px; background: var(--crs-surface);
  border: 1px solid var(--crs-border); border-radius: 3px; color: var(--crs-ink); }
@media (max-width: 520px) {
  .gm-row { grid-template-columns: 1fr 58px; gap: 4px 8px; }
  .gm-lbl { grid-column: 1 / -1; }
}
"""
    body = """
<div class='crs-card gm-card crs-anim-rise'>
  <div class='gm-head'>
    <span class='gm-title'>Joint family permutation drop vs. sum of individual drops</span>
    <span style='font-size:10.5px;color:var(--crs-ink-muted)'>
      Click any family to inspect member features</span>
  </div>
  <div id='gm-list' class='gm-list'></div>
  <div id='gm-detail' class='gm-detail'></div>
</div>
"""
    js = f"""
const G={data_json};
const maxD=Math.max(0.05,...G.map(g=>g.drop));
const list=document.getElementById('gm-list');
const det=document.getElementById('gm-detail');
G.forEach((g,i)=>{{
  const r=document.createElement('div');
  r.className='gm-row'; r.tabIndex=0; r.role='button';
  const jPct=Math.max(1,(Math.max(0,g.drop)/maxD)*100);
  const iPct=Math.max(0,Math.min(jPct,(Math.max(0,g.ind_sum)/maxD)*100));
  const col=g.drop>=0.05?'#143A5E':'#246E7D';
  r.innerHTML=
    "<div class='gm-lbl'>"+esc(g.label)
    +" <span style='color:var(--crs-ink-muted);font-weight:400'>("+g.n+")</span></div>"
    +"<div class='gm-track'><div class='gm-joint' id='gj-"+i+"' style='width:0%;background:"
    +col+"'></div><div class='gm-ind' id='gi-"+i+"' style='width:0%'></div></div>"
    +"<div class='gm-val tnum'>"+g.drop.toFixed(4)+"</div>";
  r.onclick=()=>pick(i);
  r.onkeydown=e=>{{if(e.key==='Enter'||e.key===' '){{e.preventDefault();pick(i);}}}};
  const tip="<strong>"+esc(g.label)+"</strong><br>Joint drop: "+g.drop.toFixed(4)
    +" (±"+g.sd.toFixed(4)+")<br>Sum of individual drops: "+g.ind_sum.toFixed(4);
  r.addEventListener('mouseenter',e=>showTip(e,tip));
  r.addEventListener('mousemove',moveTip);
  r.addEventListener('mouseleave',hideTip);
  list.appendChild(r);
  const go=()=>{{
    document.getElementById('gj-'+i).style.width=jPct.toFixed(1)+'%';
    document.getElementById('gi-'+i).style.width=iPct.toFixed(1)+'%';
  }};
  if(REDUCED)go(); else setTimeout(go,60+i*45);
}});
function pick(i){{
  const g=G[i];
  Array.from(list.children).forEach((el,j)=>el.classList.toggle('active',j===i));
  const ratio=g.ind_sum>0.0005?(g.drop/g.ind_sum).toFixed(2)+'×':'—';
  det.innerHTML="<strong>"+esc(g.label)+"</strong> — Joint PR-AUC drop: "
    +"<strong>"+g.drop.toFixed(4)+"</strong> vs. sum of individual drops "
    +"<strong>"+g.ind_sum.toFixed(4)+"</strong> (masking ratio: <strong>"+ratio+"</strong>)"
    +"<div class='gm-tags'>"+g.members.map(m=>
      "<span class='gm-tag mono'>"+esc(m)+"</span>").join('')+"</div>";
}}
pick(0);
"""
    return wrap_widget_doc(body, css, js)


def build_feature_ranking_html(features: Sequence[dict[str, Any]]) -> str:
    """Interactive individual feature importance explorer switching 4 ranking methods."""
    data_json = safe_json_for_script(list(features))
    css = """
.fr-card { padding: 13px 16px; }
.fr-head { display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
.fr-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.fr-svg { width: 100%; max-width: 900px; margin: 0 auto; height: auto; display: block; }
"""
    body = """
<div class='crs-card fr-card crs-anim-rise'>
  <div class='fr-head'>
    <div>
      <div id='fr-title' class='fr-title'>Top 12 individual features</div>
      <div style='font-size:10.5px;color:var(--crs-ink-muted)'>
        Hover any bar to compare all 3 method ranks side-by-side</div>
    </div>
    <div id='fr-tabs' class='crs-seg' role='tablist'>
      <button type='button' role='tab' class='active' data-m='pr'>Perm PR-AUC</button>
      <button type='button' role='tab' data-m='roc'>Perm ROC-AUC</button>
      <button type='button' role='tab' data-m='mdi'>Entropy MDI</button>
      <button type='button' role='tab' data-m='saabas'>Saabas |Δ|</button>
    </div>
  </div>
  <svg id='fr-svg' class='fr-svg' viewBox='0 0 760 330' role='img'
       aria-label='Interactive individual feature importance chart'></svg>
</div>
"""
    js = f"""
const F={data_json};
let method='pr';
const svg=document.getElementById('fr-svg');
document.querySelectorAll('#fr-tabs button').forEach(b=>{{
  b.onclick=()=>{{
    method=b.dataset.m;
    document.querySelectorAll('#fr-tabs button').forEach(x=>{{
      x.classList.toggle('active',x===b);
      x.setAttribute('aria-selected',x===b?'true':'false');
    }});
    draw();
  }};
}});
function draw(){{
  const meta={{
    pr:['pr','pr_sd','Permutation PR-AUC drop (10 repeats, ±1 SD)',true],
    roc:['roc','roc_sd','Permutation ROC-AUC drop (10 repeats, ±1 SD)',true],
    mdi:['mdi',null,'Training-set entropy impurity (MDI)',false],
    saabas:['saabas',null,'Validation mean absolute Saabas |Δ|',false]
  }}[method];
  const [key,sdKey,lbl,hasSd]=meta;
  document.getElementById('fr-title').textContent='Top 12 · '+lbl;
  const rows=[...F].sort((a,b)=>b[key]-a[key]).slice(0,12);
  const maxV=Math.max(0.01,...rows.map(r=>r[key]+(sdKey?r[sdKey]:0)))*1.16;
  const leftW=225,rightW=68,topP=14,botP=24,rowH=24;
  const cW=760-leftW-rightW, H=topP+rows.length*rowH+botP;
  svg.setAttribute('viewBox','0 0 760 '+H);
  let out='';
  const tips=[];
  for(let k=0;k<=4;k++){{
    const v=maxV*(k/4), x=leftW+(k/4)*cW;
    out+="<line x1='"+x+"' y1='"+topP+"' x2='"+x+"' y2='"+(H-botP)
      +"' stroke='#E5EAF0' stroke-width='0.8'/>";
    out+="<text x='"+x+"' y='"+(H-7)+"' font-size='9.5' fill='#596577'"
      +" text-anchor='middle'>"+v.toFixed(3)+"</text>";
  }}
  rows.forEach((r,i)=>{{
    const y=topP+i*rowH+rowH/2;
    const w=Math.max(2,(r[key]/maxV)*cW);
    const col=i<5?'#143A5E':'#246E7D';
    const ti=tips.length;
    tips.push("<strong>"+esc(r.label)+"</strong><br><span class='mono'>"+esc(r.feat)
      +"</span><br>Perm PR-AUC rank: #"+r.r_pr+" ("+r.pr.toFixed(4)+")"
      +"<br>MDI rank: #"+r.r_mdi+" ("+r.mdi.toFixed(4)+")"
      +"<br>Saabas rank: #"+r.r_saabas+" ("+r.saabas.toFixed(4)+")");
    out+="<g class='fr-row' data-ti='"+ti+"' style='cursor:pointer'>";
    out+="<rect x='0' y='"+(topP+i*rowH)+"' width='760' height='"+rowH+"' fill='transparent'/>";
    out+="<text x='"+(leftW-10)+"' y='"+(y+3.5)+"' font-size='10.6' fill='#0F172A'"
      +" text-anchor='end'>"+esc(r.label.length>29?r.label.slice(0,28)+'…':r.label)+"</text>";
    out+="<rect x='"+leftW+"' y='"+(y-7.5)+"' width='"+w+"' height='15' rx='2'"
      +" fill='"+col+"' opacity='0.9'/>";
    if(hasSd&&r[sdKey]>0){{
      const x1=leftW+Math.max(0,(r[key]-r[sdKey])/maxV)*cW;
      const x2=leftW+((r[key]+r[sdKey])/maxV)*cW;
      out+="<line x1='"+x1+"' y1='"+y+"' x2='"+x2+"' y2='"+y
        +"' stroke='#0F172A' stroke-width='1.1'/>";
      out+="<line x1='"+x2+"' y1='"+(y-3)+"' x2='"+x2+"' y2='"+(y+3)
        +"' stroke='#0F172A' stroke-width='1.1'/>";
    }}
    const lx=hasSd?leftW+((r[key]+r[sdKey])/maxV)*cW+6:leftW+w+6;
    out+="<text x='"+lx+"' y='"+(y+3.5)+"' font-size='9.6' font-weight='600'"
      +" fill='#3B4758'>"+r[key].toFixed(4)+"</text></g>";
  }});
  svg.innerHTML=out;
  bindTips(svg,tips);
}}
draw();
"""
    return wrap_widget_doc(body, css, js)


def build_fairness_explorer_html(
    groups: Sequence[dict[str, Any]],
    *,
    attribute: str,
    split_label: str = "Test (n = 4,500)",
    active_split: str | None = None,
) -> str:
    """Horizontal two-panel subgroup explorer with dynamic axes and exact 95% Wilson CIs."""
    data_json = safe_json_for_script(
        {
            "groups": list(groups),
            "attr": attribute,
            "splitLabel": split_label,
            "activeSplit": active_split or "test",
        }
    )
    css = """
.fe-card { padding: 13px 16px 14px 16px; }
.fe-head { display: flex; justify-content: space-between; align-items: flex-start;
  flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
.fe-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.fe-sub { font-size: 10.8px; color: var(--crs-ink-muted); margin-top: 2px; line-height: 1.4; }
.fe-panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.fe-pan { background: var(--crs-canvas); border: 1px solid var(--crs-border);
  border-radius: 5px; padding: 10px 12px; }
.fe-pan-title { font-size: 11.5px; font-weight: 600; color: var(--crs-ink);
  margin-bottom: 4px; }
.fe-lg { display: flex; gap: 12px; flex-wrap: wrap; font-size: 10px;
  color: var(--crs-ink-muted); margin-bottom: 8px; }
.fe-sw { display: inline-block; width: 9px; height: 9px; border-radius: 2px;
  margin-right: 4px; vertical-align: middle; }
.fe-svg { width: 100%; height: auto; display: block; }
@media (max-width: 720px) { .fe-panels { grid-template-columns: 1fr; } }
"""
    body = """
<div class='crs-card fe-card crs-anim-rise'>
  <div class='fe-head'>
    <div>
      <div id='fe-title' class='fe-title'></div>
      <div class='fe-sub'>Whiskers show exact 95% Wilson confidence intervals
        (* = small sample, excluded from disparity spans)</div>
    </div>
    <span id='fe-badge' class='crs-pill-tag'></span>
  </div>
  <div class='fe-panels'>
    <div class='fe-pan'>
      <div class='fe-pan-title'>Observed default vs. predicted flag rate (t*=0.29)</div>
      <div class='fe-lg'>
        <span><i class='fe-sw' style='background:#98A4B5'></i>Observed default rate</span>
        <span><i class='fe-sw' style='background:#143A5E'></i>Predicted flag rate</span>
      </div>
      <svg id='fe-svg-1' class='fe-svg' role='img'
           aria-label='Observed versus predicted default rate by subgroup'></svg>
    </div>
    <div class='fe-pan'>
      <div class='fe-pan-title'>False positive rate (FPR) vs. recall (TPR)</div>
      <div class='fe-lg'>
        <span><i class='fe-sw' style='background:#A03025'></i>FPR (false alarms)</span>
        <span><i class='fe-sw' style='background:#246E7D'></i>Recall / TPR (caught)</span>
      </div>
      <svg id='fe-svg-2' class='fe-svg' role='img'
           aria-label='False positive rate versus recall by subgroup'></svg>
    </div>
  </div>
</div>
"""
    js = f"""
const D={data_json};
document.getElementById('fe-title').textContent=D.attr+' — Subgroup default & error rates';
document.getElementById('fe-badge').textContent=D.splitLabel;
function renderPanel(svgId,rows,k1,l1,h1,c1,n1,k2,l2,h2,c2,n2,maxPct,stepPct){{
  const svg=document.getElementById(svgId);
  const leftW=126,rightW=18,topP=8,botP=24,rowH=36;
  const W=390, cW=W-leftW-rightW, H=topP+rows.length*rowH+botP;
  svg.setAttribute('viewBox','0 0 '+W+' '+H);
  let out='';
  const tips=[];
  for(let v=0;v<=maxPct+0.001;v+=stepPct){{
    const x=leftW+(v/maxPct)*cW;
    out+="<line x1='"+x+"' y1='"+topP+"' x2='"+x+"' y2='"+(H-botP)
      +"' stroke='#E2E8F0' stroke-width='0.8'/>";
    out+="<text x='"+x+"' y='"+(H-6)+"' font-size='9.2' fill='#596577'"
      +" text-anchor='middle'>"+Math.round(v)+"%</text>";
  }}
  rows.forEach((r,i)=>{{
    const cy=topP+i*rowH+rowH/2;
    const v1=r[k1], v2=r[k2];
    const lbl=(r.short+(r.small?' *':''));
    const ti=tips.length;
    tips.push("<strong>"+esc(r.group)+" ("+esc(r.split)+")</strong><br>n = "+r.n.toLocaleString()
      +" ("+r.pos+" pos / "+r.neg+" neg)"+(r.small?" · <em>Small sample</em>":"")
      +"<br>"+n1+": "+(v1==null?'N/A':(v1*100).toFixed(1)+'% ['+(r[l1]*100).toFixed(1)
        +'–'+(r[h1]*100).toFixed(1)+'%]')
      +"<br>"+n2+": "+(v2==null?'N/A':(v2*100).toFixed(1)+'% ['+(r[l2]*100).toFixed(1)
        +'–'+(r[h2]*100).toFixed(1)+'%]'));
    out+="<g class='fe-row' data-ti='"+ti+"' style='cursor:pointer'>";
    out+="<rect x='0' y='"+(topP+i*rowH)+"' width='"+W+"' height='"+rowH+"' fill='transparent'/>";
    out+="<text x='"+(leftW-8)+"' y='"+(cy-1)+"' font-size='10' font-weight='600'"
      +" fill='#0F172A' text-anchor='end'>"+esc(lbl)+"</text>";
    out+="<text x='"+(leftW-8)+"' y='"+(cy+10.5)+"' font-size='8.8' fill='#596577'"
      +" text-anchor='end'>n="+r.n.toLocaleString()+"</text>";
    if(v1!=null){{
      const w1=Math.max(1.5,Math.min(cW,(v1*100/maxPct)*cW));
      const x1l=leftW+Math.max(0,Math.min(cW,(r[l1]*100/maxPct)*cW));
      const x1h=leftW+Math.max(0,Math.min(cW,(r[h1]*100/maxPct)*cW));
      out+="<rect x='"+leftW+"' y='"+(cy-10)+"' width='"+w1+"' height='9'"
        +" rx='1.5' fill='"+c1+"' opacity='0.88'/>";
      out+="<line x1='"+x1l+"' y1='"+(cy-5.5)+"' x2='"+x1h+"' y2='"+(cy-5.5)
        +"' stroke='#334155' stroke-width='1.1'/>";
    }}
    if(v2!=null){{
      const w2=Math.max(1.5,Math.min(cW,(v2*100/maxPct)*cW));
      const x2l=leftW+Math.max(0,Math.min(cW,(r[l2]*100/maxPct)*cW));
      const x2h=leftW+Math.max(0,Math.min(cW,(r[h2]*100/maxPct)*cW));
      out+="<rect x='"+leftW+"' y='"+(cy+1)+"' width='"+w2+"' height='9'"
        +" rx='1.5' fill='"+c2+"' opacity='0.92'/>";
      out+="<line x1='"+x2l+"' y1='"+(cy+5.5)+"' x2='"+x2h+"' y2='"+(cy+5.5)
        +"' stroke='#0F172A' stroke-width='1.1'/>";
    }}
    out+="</g>";
  }});
  svg.innerHTML=out;
  bindTips(svg,tips);
}}
function draw(){{
  const rows=D.groups.filter(g=>g.split===D.activeSplit&&!g.absent);
  const rawMax=Math.max(
    0.35,
    ...rows.flatMap(r=>[
      r.prev||0, r.prev!=null?(r.prev_hi||0):0,
      r.ppr||0, r.ppr!=null?(r.ppr_hi||0):0
    ])
  )*100;
  const maxPct=Math.min(100,Math.max(40,Math.ceil(rawMax/20)*20));
  const stepPct=maxPct<=40?10:(maxPct<=80?20:25);
  renderPanel('fe-svg-1',rows,
    'prev','prev_lo','prev_hi','#98A4B5','Observed',
    'ppr','ppr_lo','ppr_hi','#143A5E','Predicted',maxPct,stepPct);
  renderPanel('fe-svg-2',rows,
    'fpr','fpr_lo','fpr_hi','#A03025','FPR',
    'tpr','tpr_lo','tpr_hi','#246E7D','Recall/TPR',100,25);
}}
draw();
"""
    return wrap_widget_doc(body, css, js)


def build_disparity_chart_html(disp_rows: Sequence[dict[str, Any]]) -> str:
    """Interactive validation vs. test disparity chart across DPR, DPD, EOD, FPR, Calib gap."""
    data_json = safe_json_for_script(list(disp_rows))
    css = """
.dp-card { padding: 13px 16px; }
.dp-head { display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
.dp-title { font-size: 12.5px; font-weight: 600; color: var(--crs-ink); }
.dp-svg { width: 100%; max-width: 900px; margin: 0 auto; height: auto; display: block; }
"""
    body = """
<div class='crs-card dp-card crs-anim-rise'>
  <div class='dp-head'>
    <div>
      <div id='dp-title' class='dp-title'>Subgroup disparity comparison (test vs. val)</div>
      <div id='dp-sub' style='font-size:10.5px;color:var(--crs-ink-muted)'></div>
    </div>
    <div id='dp-tabs' class='crs-seg' role='tablist'>
      <button type='button' role='tab' class='active' data-k='dpr'>DPR (1.0 ideal)</button>
      <button type='button' role='tab' data-k='dpd'>DPD (0 ideal)</button>
      <button type='button' role='tab' data-k='eod'>EOD / Recall gap</button>
      <button type='button' role='tab' data-k='fpr'>FPR gap</button>
      <button type='button' role='tab' data-k='cal'>Calib gap</button>
    </div>
  </div>
  <svg id='dp-svg' class='dp-svg' viewBox='0 0 760 175' role='img'
       aria-label='Subgroup disparity comparison across demographic attributes'></svg>
  <div style='display:flex;gap:14px;flex-wrap:wrap;font-size:10px;
       color:var(--crs-ink-muted);margin-top:6px'>
    <span><i style='display:inline-block;width:9px;height:9px;background:#143A5E;
      border-radius:2px;margin-right:4px;vertical-align:middle'></i>Test</span>
    <span><i style='display:inline-block;width:9px;height:9px;background:#A03025;
      border-radius:2px;margin-right:4px;vertical-align:middle'></i>Test (DPR &lt; 0.80 or
      gap &gt;= 0.06 emphasis)</span>
    <span><i style='display:inline-block;width:9px;height:9px;background:#98A4B5;
      border-radius:2px;margin-right:4px;vertical-align:middle'></i>Validation</span>
  </div>
</div>
"""
    js = f"""
const R={data_json};
let key='dpr';
const svg=document.getElementById('dp-svg');
document.querySelectorAll('#dp-tabs button').forEach(b=>{{
  b.onclick=()=>{{
    key=b.dataset.k;
    document.querySelectorAll('#dp-tabs button').forEach(x=>{{
      x.classList.toggle('active',x===b);
      x.setAttribute('aria-selected',x===b?'true':'false');
    }});
    draw();
  }};
}});
function draw(){{
  const attrs=['EDUCATION','AGE_BAND','SEX','MARRIAGE'];
  const cfg={{
    dpr:['Demographic Parity Ratio (min / max flag rate)',1.05,0.80,
      'Powered groups only · 0.80 reference is contextual (adverse flag-rate ratio, '
      +'not legal pass/fail).'],
    dpd:['Demographic Parity Difference (max − min flag rate)',0.12,null,
      'Powered groups only · 0.00 = identical flagging rates across groups.'],
    eod:['Equal Opportunity Difference (max − min recall)',0.13,null,
      'Powered groups only · 0.00 = equal true-default detection (TPR) across groups.'],
    fpr:['False Positive Rate gap (max − min FPR)',0.10,null,
      'Powered groups only · 0.00 = equal false-alarm rates among non-defaults.'],
    cal:['Calibration gap range (mean p − obs. rate)',0.08,null,
      'Powered groups only · 0.00 = uniform probability calibration across groups.']
  }}[key];
  document.getElementById('dp-title').textContent=cfg[0];
  document.getElementById('dp-sub').textContent=cfg[3];
  const maxV=cfg[1], ref=cfg[2];
  const leftW=118,rightW=106,topP=16,botP=24,rowH=34;
  const cW=760-leftW-rightW, H=topP+attrs.length*rowH+botP;
  svg.setAttribute('viewBox','0 0 760 '+H);
  let out='';
  const tips=[];
  for(let k=0;k<=4;k++){{
    const v=maxV*(k/4), x=leftW+(k/4)*cW;
    out+="<line x1='"+x+"' y1='"+topP+"' x2='"+x+"' y2='"+(H-botP)
      +"' stroke='#E5EAF0' stroke-width='0.8'/>";
    out+="<text x='"+x+"' y='"+(H-7)+"' font-size='9.5' fill='#596577'"
      +" text-anchor='middle'>"+v.toFixed(2)+"</text>";
  }}
  if(ref!==null){{
    const rx=leftW+(ref/maxV)*cW;
    out+="<line x1='"+rx+"' y1='"+topP+"' x2='"+rx+"' y2='"+(H-botP)
      +"' stroke='#82550A' stroke-width='1.5' stroke-dasharray='4,3'/>";
    out+="<text x='"+rx+"' y='"+(topP-2)+"' font-size='8.8' font-weight='700'"
      +" fill='#82550A' text-anchor='middle'>0.80 ref</text>";
  }}
  attrs.forEach((a,i)=>{{
    const tr=R.find(x=>x.attr===a&&x.split==='test');
    const vr=R.find(x=>x.attr===a&&x.split==='validation');
    if(!tr||!vr)return;
    const cy=topP+i*rowH+rowH/2;
    const tv=tr[key], vv=vr[key];
    const tw=Math.max(2,(tv/maxV)*cW), vw=Math.max(2,(vv/maxV)*cW);
    const tCol=(key==='dpr'&&tv<0.80)||(key!=='dpr'&&tv>=0.06)?'#A03025':'#143A5E';
    const ti=tips.length;
    tips.push("<strong>"+esc(a)+"</strong><br>Test: "+tv.toFixed(4)
      +"<br>Validation: "+vv.toFixed(4)+"<br>Powered groups: "+tr.n_grp);
    out+="<g class='dp-row' data-ti='"+ti+"' style='cursor:pointer'>";
    out+="<rect x='0' y='"+(topP+i*rowH)+"' width='760' height='"+rowH+"' fill='transparent'/>";
    out+="<text x='"+(leftW-10)+"' y='"+(cy+3.5)+"' font-size='10.8' font-weight='600'"
      +" fill='#0F172A' text-anchor='end'>"+esc(a)+"</text>";
    out+="<rect x='"+leftW+"' y='"+(cy-10)+"' width='"+tw+"' height='9' rx='2'"
      +" fill='"+tCol+"' opacity='0.92'/>";
    out+="<rect x='"+leftW+"' y='"+(cy+1)+"' width='"+vw+"' height='9' rx='2'"
      +" fill='#98A4B5' opacity='0.88'/>";
    out+="<text x='750' y='"+(cy+3)+"' font-size='9.6'"
      +" font-weight='600' fill='"+tCol+"' text-anchor='end'>"
      +tv.toFixed(3)+" / "+vv.toFixed(3)+"</text></g>";
  }});
  svg.innerHTML=out;
  bindTips(svg,tips);
}}
draw();
"""
    return wrap_widget_doc(body, css, js)


def build_deliverables_map_html(items: Sequence[dict[str, str]]) -> str:
    """Filterable repository deliverable explorer on About the Project."""
    data_json = safe_json_for_script(list(items))
    css = """
.dm-card { padding: 13px 16px; }
.dm-head { display: flex; justify-content: space-between; align-items: center;
  flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
.dm-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.dm-item { padding: 9px 11px; border: 1px solid var(--crs-border);
  border-radius: 5px; background: var(--crs-canvas);
  transition: border-color 140ms ease, transform 140ms var(--crs-ease); }
.dm-item:hover { border-color: #9FB2C9; transform: translateY(-1px); }
.dm-path { font-size: 11px; font-weight: 600; color: var(--crs-accent); }
.dm-desc { font-size: 11px; color: var(--crs-ink-2); margin-top: 2px; line-height: 1.38; }
@media (max-width: 600px) { .dm-grid { grid-template-columns: 1fr; } }
"""
    body = """
<div class='crs-card dm-card crs-anim-rise'>
  <div class='dm-head'>
    <span style='font-size:12.5px;font-weight:600'>Repository deliverable map</span>
    <div id='dm-filter' class='crs-seg' role='tablist'></div>
  </div>
  <div id='dm-grid' class='dm-grid'></div>
</div>
"""
    js = f"""
const ITEMS={data_json};
const cats=['All',...new Set(ITEMS.map(x=>x.cat))];
const flt=document.getElementById('dm-filter');
const grid=document.getElementById('dm-grid');
let active='All';
cats.forEach(c=>{{
  const b=document.createElement('button');
  b.type='button';b.role='tab';b.textContent=c;
  b.classList.toggle('active',c==='All');
  b.onclick=()=>{{active=c;Array.from(flt.children).forEach(x=>
    x.classList.toggle('active',x===b));render();}};
  flt.appendChild(b);
}});
function render(){{
  const list=active==='All'?ITEMS:ITEMS.filter(x=>x.cat===active);
  grid.innerHTML=list.map(x=>
    "<div class='dm-item'><div style='display:flex;justify-content:space-between;gap:6px'>"
    +"<span class='dm-path mono'>"+esc(x.path)+"</span>"
    +"<span class='crs-pill-tag' style='font-size:9.5px;padding:1px 6px'>"+esc(x.cat)
    +"</span></div><div class='dm-desc'>"+esc(x.desc)+"</div></div>").join('');
}}
render();
"""
    return wrap_widget_doc(body, css, js)
