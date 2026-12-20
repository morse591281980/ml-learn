/* ===================== PART 2: CLASSIFICATION ===================== */
const K3=D.ch3, ORANGE=C.b, GREEN="#00a383", RED="#e03131";
const DIGC={}, DIGV={};
function digVals(k){ if(DIGV[k]) return DIGV[k]; const raw=atob(D.img[k]), v=new Uint8Array(784);
  for(let i=0;i<784;i++){ const b=raw.charCodeAt(i>>1); v[i]=((i&1)?(b&15):(b>>4))*17; } return DIGV[k]=v; }
const pixCol=v=>{ const t=v/255; return `rgb(${Math.round(255-233*t)},${Math.round(255-220*t)},${Math.round(255-192*t)})`; };
function digURL(k){ if(DIGC[k]) return DIGC[k]; const v=digVals(k), c=document.createElement("canvas"); c.width=c.height=28;
  const cx=c.getContext("2d"), im=cx.createImageData(28,28);
  for(let i=0;i<784;i++){ const t=v[i]/255; im.data[i*4]=255-233*t; im.data[i*4+1]=255-220*t; im.data[i*4+2]=255-192*t; im.data[i*4+3]=255; }
  cx.putImageData(im,0,0); return DIGC[k]=c.toDataURL(); }
function digit(parent,k,x,y,size,extra={}){ return el("image",Object.assign({href:digURL(k),x,y,width:size,height:size,preserveAspectRatio:"none",style:"image-rendering:pixelated"},extra),parent); }
function txt(parent,x,y,t,a={}){ const e=el("text",Object.assign({x,y,"font-size":14,fill:C.ink},a),parent); e.textContent=t; return e; }
const pct=v=>(v*100).toFixed(1)+"%", fmtN=v=>Math.round(v).toLocaleString("en");
const SHOW=[]; function onShow(id,fn){ SHOW.push([document.getElementById(id).closest("section"),fn]); }
document.querySelector(".reveal").addEventListener("slidechanged",e=>SHOW.forEach(([sec,fn])=>{ if(sec===e.currentSlide) fn(); }));

/* ---------- C1 MNIST gallery + unroll ---------- */
(function(){
  const g=document.getElementById("mnGal"), big=document.getElementById("mnBig"), out=document.getElementById("mnOut"), pix=document.getElementById("mnPix");
  const sel=el("rect",{width:30,height:30,fill:"none",stroke:C.acc,"stroke-width":3,rx:2},g);
  for(let i=0;i<100;i++){ const im=digit(g,String(i),(i%10)*30+1,Math.floor(i/10)*30+1,28,{style:"image-rendering:pixelated;cursor:pointer"}); im.addEventListener("click",()=>pick(i)); }
  g.appendChild(sel);
  const cells=[], G={x:10,y:22,s:10.6}, S={x:10,y:40,w:740/196,h:34,gap:50};
  for(let i=0;i<784;i++) cells.push(el("rect",{},big));
  const info=el("g",{},big), stripInfo=el("g",{opacity:0},big);
  txt(stripInfo,10,26,"One row of 784 numbers, read row by row (shown here in 4 lines of 196):",{"font-size":15,fill:C.ink2});
  const lab=txt(stripInfo,10,262,"",{"font-size":17,"font-weight":600});
  txt(stripInfo,10,292,"This is all the model sees: no picture, just 784 features.",{"font-size":15,fill:C.ink2});
  let cur=0, u=0, stop=()=>{}, curLab=0;
  function geo(i,t){ const r=Math.floor(i/28), c=i%28, L=Math.floor(i/196), j=i%196;
    const k=Math.max(0,Math.min(1,t*1.6-r/28*0.6)), e=ease(k);
    return [lerp(G.x+c*G.s,S.x+j*S.w,e),lerp(G.y+r*G.s,S.y+L*S.gap,e),lerp(G.s-0.6,S.w+0.05,e),lerp(G.s-0.6,S.h,e)]; }
  function layout(t){ u=t; for(let i=0;i<784;i++){ const [x,y,w,h]=geo(i,t); const c=cells[i]; c.setAttribute("x",x); c.setAttribute("y",y); c.setAttribute("width",w); c.setAttribute("height",h); }
    info.setAttribute("opacity",Math.max(0,1-t*2)); stripInfo.setAttribute("opacity",Math.max(0,t*2-1)); }
  function pick(i){ cur=i; sel.setAttribute("x",(i%10)*30); sel.setAttribute("y",Math.floor(i/10)*30);
    const v=digVals(String(i)), y=K3.labels[i]; cells.forEach((c,j)=>c.setAttribute("fill",mix("#eef1f6",C.ink,v[j]/255)));
    info.innerHTML=""; const X0=330;
    txt(info,X0,40,`Image ${i} of 70,000`,{"font-size":15,fill:C.ink2});
    txt(info,X0,80,`Label: y = ${y}`,{"font-size":24,"font-weight":600});
    txt(info,X0,118,"28 × 28 = 784 pixels",{"font-size":17}); txt(info,X0,144,"each from 0 (white) to 255 (black)",{"font-size":15,fill:C.ink2});
    txt(info,X0,196,"Already split for us:",{"font-size":15,fill:C.ink2});
    el("rect",{x:X0,y:208,width:360,height:34,fill:C.a},info); el("rect",{x:X0+363,y:208,width:57,height:34,fill:C.ink},info);
    txt(info,X0+10,231,"training: first 60,000",{"font-size":14,fill:"#fff","font-weight":600}); txt(info,X0+367,231,"test",{"font-size":13,fill:"#fff","font-weight":600});
    lab.textContent=`X[${i}] = [${[...v].slice(150,158).join(", ")}, …]   y[${i}] = ${y}`;
    out.innerHTML=`X has shape (70000, 784): one row per image, one column per pixel. y holds the labels.`; }
  big.addEventListener("mousemove",e=>{ if(u>0.5) return; const pt=big.createSVGPoint(); pt.x=e.clientX; pt.y=e.clientY; const q=pt.matrixTransform(big.getScreenCTM().inverse());
    const c=Math.floor((q.x-G.x)/G.s), r=Math.floor((q.y-G.y)/G.s); if(c<0||c>27||r<0||r>27) return;
    pix.innerHTML=`Row ${r}, column ${c}: value <b>${digVals(String(cur))[r*28+c]}</b> (feature number ${r*28+c})`; });
  const b=document.getElementById("mnUnroll");
  b.onclick=()=>{ const on=b.getAttribute("aria-pressed")!=="true"; b.setAttribute("aria-pressed",on?"true":"false"); b.textContent=on?"Fold it back into an image":"Unroll it into 784 features";
    const u0=u; stop(); stop=tween(1700,t=>layout(lerp(u0,on?1:0,t))); };
  layout(0); pick(0);
})();

/* ---------- C3 cross-validation and Never5 ---------- */
(function(){
  const s=document.getElementById("cvSvg"), acc=K3.cv_acc, FW=110, X0=10, rows=[];
  for(let r=0;r<3;r++){ const y=30+r*80, g=el("g",{},s), parts=[];
    for(let f=0;f<3;f++) parts.push(el("rect",{x:X0+f*(FW+4),y,width:FW,height:40,rx:3,fill:"#c8d3e6"},g));
    txt(g,X0,y-8,`round ${r+1}`,{"font-size":13,fill:C.ink2});
    const bar=el("rect",{x:370,y:y+8,height:24,width:0,rx:3,fill:C.acc},g), val=txt(g,370,y+26,"",{"font-size":15,"font-weight":600});
    rows.push({parts,bar,val}); }
  txt(s,370,22,"accuracy on the held-out fold",{"font-size":13,fill:C.ink2});
  const lg=el("g",{},s); el("rect",{x:10,y:270,width:14,height:14,fill:C.a},lg); txt(lg,30,282,"train",{"font-size":13}); el("rect",{x:90,y:270,width:14,height:14,fill:ORANGE},lg); txt(lg,110,282,"evaluate",{"font-size":13});
  const out=document.getElementById("cvOut");
  document.getElementById("cvPlay").onclick=()=>{ rows.forEach(r=>{ r.parts.forEach(p=>p.setAttribute("fill","#c8d3e6")); r.bar.setAttribute("width",0); r.val.textContent=""; });
    tween(3600,t=>rows.forEach((r,i)=>{ const k=Math.max(0,Math.min(1,t*3-i)); if(k<=0) return;
      r.parts.forEach((p,f)=>p.setAttribute("fill",f===i?mix(C.b,C.b,1):mix("#c8d3e6",C.a,Math.min(1,k*3))));
      const e=ease(Math.max(0,(k-0.35)/0.65)), w=acc[i]*170*e; r.bar.setAttribute("width",w); r.val.setAttribute("x",376+w); r.val.textContent=e>0?pct(acc[i]*e/Math.max(e,1e-9)):""; }),
      ()=>{ out.innerHTML=`Above 95% on every fold. Impressive? Now try the classifier on the right, which never predicts 5.`; }); };
  // waffle
  const w=document.getElementById("nvSvg"), r=rng(4), n5=Math.round(K3.P/600), sq=[], is5=Array(100).fill(false);
  let c=0; while(c<n5){ const j=Math.floor(r()*100); if(!is5[j]){ is5[j]=true; c++; } }
  for(let i=0;i<100;i++){ const x=10+(i%10)*27, y=14+Math.floor(i/10)*27; sq.push({r:el("rect",{x,y,width:23,height:23,rx:3,fill:is5[i]?ORANGE:"#c8d3e6"},w), t:txt(w,x+11.5,y+16.5,is5[i]?"5":"",{"text-anchor":"middle","font-size":12,"font-weight":600,fill:"#fff"}), m:el("path",{d:"",stroke:"#fff","stroke-width":2.5,fill:"none"},w), x, y}); }
  const big=txt(w,300,110,"",{"font-size":46,"font-weight":700,fill:C.ink}), sub=txt(w,300,140,"",{"font-size":14,fill:C.ink2});
  txt(w,300,30,`${n5} in 100 training images are 5s`,{"font-size":14,fill:C.ink2});
  document.getElementById("nvPlay").onclick=()=>{ let correct=0;
    tween(2600,t=>{ correct=0; sq.forEach((q,i)=>{ const k=t*100>i; if(k){ q.r.setAttribute("fill",is5[i]?RED:GREEN); q.t.textContent="";
        q.m.setAttribute("d",is5[i]?`M${q.x+6} ${q.y+6} L${q.x+17} ${q.y+17} M${q.x+17} ${q.y+6} L${q.x+6} ${q.y+17}`:`M${q.x+5} ${q.y+12} L${q.x+10} ${q.y+17} L${q.x+18} ${q.y+6}`); if(!is5[i]) correct++; }
        else { q.r.setAttribute("fill",is5[i]?ORANGE:"#c8d3e6"); q.t.textContent=is5[i]?"5":""; q.m.setAttribute("d",""); } });
      big.textContent=correct+"%"; sub.textContent="accuracy, without learning anything"; },
      ()=>{ out.innerHTML=`Never5Classifier, cross-validated on all 60,000 images: <b>${K3.never5.map(pct).join(", ")}</b>. Only about 10% of images are 5s, so "never 5" is right about 90% of the time. On <b>skewed</b> data, accuracy tells you little.`; }); };
})();

/* ---------- C4 confusion matrix ---------- */
(function(){
  const s=document.getElementById("cmSvg"), out=document.getElementById("cmOut"), REAL=K3.cm5, PERF=[[K3.N,0],[0,K3.P]];
  const X0=150,Y0=78,CW=215,CH=172;
  txt(s,X0+CW,26,"predicted",{"text-anchor":"middle","font-size":15,fill:C.ink2});
  txt(s,X0+CW/2,58,"not 5",{"text-anchor":"middle","font-size":17,"font-weight":600}); txt(s,X0+CW*1.5,58,"5",{"text-anchor":"middle","font-size":17,"font-weight":600});
  txt(s,24,Y0+CH,"actual",{"text-anchor":"middle","font-size":15,fill:C.ink2,transform:`rotate(-90 24 ${Y0+CH})`});
  txt(s,X0-14,Y0+CH/2+6,"not 5",{"text-anchor":"end","font-size":17,"font-weight":600}); txt(s,X0-14,Y0+CH*1.5+6,"5",{"text-anchor":"end","font-size":17,"font-weight":600});
  const NAMES=[["true negatives","false positives"],["false negatives","true positives"]], S=K3.strip;
  const ex=[[[],[]],[[],[]]]; S.forEach(it=>{ const a=it[1]===5?1:0, p=it[2]>0?1:0; if(ex[a][p].length<3) ex[a][p].push(it[0]); });
  const cells=[[0,0],[0,1],[1,0],[1,1]].map(([a,p])=>{ const x=X0+p*CW, y=Y0+a*CH, g=el("g",{},s);
    const r=el("rect",{x:x+3,y:y+3,width:CW-6,height:CH-6,rx:4,fill:"#f5f6fa"},g);
    const n=txt(g,x+CW/2,y+58,"0",{"text-anchor":"middle","font-size":34,"font-weight":700});
    const nm=txt(g,x+CW/2,y+84,NAMES[a][p],{"text-anchor":"middle","font-size":14,fill:C.ink2});
    ex[a][p].forEach((k,j)=>digit(g,k,x+CW/2-75+j*52,y+100,46));
    return {a,p,r,n,nm}; });
  const hl=el("rect",{fill:"none",stroke:C.acc,"stroke-width":5,rx:6,opacity:0},s);
  let cur=[[0,0],[0,0]], perfect=false, stop=()=>{}, hlCur=null, mode="";
  const maxV=()=>Math.max(...cur.flat());
  function paint(){ cells.forEach(c=>{ const v=cur[c.a][c.p]; c.n.textContent=fmtN(v); const good=c.a===c.p, t=Math.sqrt(v/Math.max(1,K3.N));
      c.r.setAttribute("fill",mix("#f5f6fa",good?"#9fd8c6":"#f7b9a3",Math.min(1,t*1.3+ (v>0?0.25:0)))); }); }
  function go(T){ const f=cur.map(r=>[...r]); stop(); stop=tween(1300,t=>{ cur=f.map((r,a)=>r.map((v,p)=>lerp(v,T[a][p],t))); paint(); },()=>{ cur=T.map(r=>[...r]); paint(); metric(mode,true); }); }
  document.getElementById("cmFill").onclick=()=>{ perfect=false; document.getElementById("cmPerfect").setAttribute("aria-pressed","false"); cur=[[0,0],[0,0]]; go(REAL);
    out.innerHTML=`Out of 60,000 training images, cross-validated:<br><b>${fmtN(REAL[1][1])}</b> 5s found, <b>${fmtN(REAL[1][0])}</b> 5s missed,<br><b>${fmtN(REAL[0][1])}</b> other digits wrongly called 5.`; };
  const pb=document.getElementById("cmPerfect");
  pb.onclick=()=>{ perfect=pb.getAttribute("aria-pressed")!=="true"; pb.setAttribute("aria-pressed",perfect?"true":"false"); go(perfect?PERF:REAL);
    out.innerHTML=perfect?"A perfect classifier has non-zero values only on the main diagonal (top left to bottom right).":"Back to the real 5-detector."; };
  function moveHL(box){ const f=hlCur||box; hl.setAttribute("opacity",1); const st=tween(500,t=>{ const b=f.map((v,i)=>lerp(v,box[i],t)); hl.setAttribute("x",b[0]); hl.setAttribute("y",b[1]); hl.setAttribute("width",b[2]); hl.setAttribute("height",b[3]); }); hlCur=box; }
  const mb=[...document.querySelectorAll(".cmM")];
  function metric(m,quiet){ mode=m; mb.forEach(b=>b.setAttribute("aria-pressed",b.dataset.m===m?"true":"false")); if(!m) return;
    const [[tn,fp],[fn,tp]]=cur, P=tp/Math.max(1,tp+fp), R=tp/Math.max(1,tp+fn), F=2*P*R/Math.max(1e-9,P+R);
    if(m==="p"){ moveHL([X0+CW-2,Y0-2,CW+4,2*CH+4]); out.innerHTML=`<b>Precision</b>: when it says "5", how often is it right?<br>TP / (TP + FP) = ${fmtN(tp)} / (${fmtN(tp)} + ${fmtN(fp)}) = <b>${pct(P)}</b>`; }
    if(m==="r"){ moveHL([X0-2,Y0+CH-2,2*CW+4,CH+4]); out.innerHTML=`<b>Recall</b> (sensitivity, true positive rate): of all real 5s, how many does it find?<br>TP / (TP + FN) = ${fmtN(tp)} / (${fmtN(tp)} + ${fmtN(fn)}) = <b>${pct(R)}</b>`; }
    if(m==="f"){ moveHL([X0-2,Y0-2,2*CW+4,2*CH+4]); out.innerHTML=`<b>F1</b> = 2 × precision × recall / (precision + recall) = <b>${pct(F)}</b><br>The plain average would be ${pct((P+R)/2)}. The harmonic mean is pulled towards the lower of the two, so F1 is high only if both are.`; } }
  mb.forEach(b=>b.onclick=()=>{ if(maxV()===0) { cur=REAL.map(r=>[...r]); paint(); } metric(b.dataset.m); });
  paint();
})();

/* ---------- C5 precision/recall trade-off strip ---------- */
(function(){
  const s=document.getElementById("toSvg"), S=K3.strip, N=S.length, SP=1120/N, X0=30, SZ=30;
  const P5=S.filter(it=>it[1]===5).length;
  txt(s,X0,22,"lowest score",{"font-size":13,fill:C.ink2}); txt(s,1150,22,"highest score",{"font-size":13,fill:C.ink2,"text-anchor":"end"});
  el("line",{x1:X0+90,x2:1050,y1:18,y2:18,stroke:"#9aa3b5","stroke-width":1.5,"marker-end":"url(#toArr)"},s);
  const df=el("defs",{},s), mk=el("marker",{id:"toArr",viewBox:"0 0 10 10",refX:"8",refY:"5",markerWidth:"7",markerHeight:"7",orient:"auto"},df); el("path",{d:"M0,0 L10,5 L0,10 z",fill:"#9aa3b5"},mk);
  const shade=el("rect",{y:34,height:150,fill:"rgba(244,114,48,.10)"},s);
  const frames=S.map((it,i)=>{ const x=X0+i*SP; digit(s,it[0],x+(SP-SZ)/2,70,SZ);
    const f=el("rect",{x:x+(SP-SZ)/2-3,y:67,width:SZ+6,height:SZ+6,rx:3,fill:"none","stroke-width":2.5,stroke:"transparent"},s);
    if(it[1]===5) el("circle",{cx:x+SP/2,cy:118,r:5,fill:ORANGE},s);
    txt(s,x+SP/2,140,fmtN(it[2]/1000)+"k",{"text-anchor":"middle","font-size":10.5,fill:C.ink2}); return f; });
  txt(s,X0,170,"● = an actual 5.   Numbers: score in thousands.",{"font-size":13,fill:C.ink2});
  const line=el("line",{y1:34,y2:184,stroke:C.acc,"stroke-width":4},s), knob=el("rect",{y:186,width:24,height:24,rx:12,fill:C.acc,tabindex:0,style:"cursor:ew-resize",role:"slider","aria-label":"Decision threshold"},s);
  const lt=txt(s,0,230,"",{"font-size":15,"font-weight":600,fill:C.acc,"text-anchor":"middle"});
  const pos0=S.findIndex(it=>it[2]>0); let pos=pos0, stop=()=>{};
  function render(p){ pos=p; const x=X0+p*SP; line.setAttribute("x1",x); line.setAttribute("x2",x); knob.setAttribute("x",x-12); shade.setAttribute("x",x); shade.setAttribute("width",Math.max(0,1150-x));
    const g=Math.round(p); let tp=0,fp=0; frames.forEach((f,i)=>{ const on=i>=g; f.setAttribute("stroke",on?(S[i][1]===5?GREEN:RED):"transparent"); if(on){ S[i][1]===5?tp++:fp++; } });
    const thr=g<=0?-Infinity:g>=N?Infinity:(S[g-1][2]+S[g][2])/2;
    lt.setAttribute("x",Math.min(1080,Math.max(90,x))); lt.textContent=isFinite(thr)?`threshold ≈ ${fmtN(thr)}`:"";
    document.getElementById("toP").textContent=tp+fp?pct(tp/(tp+fp)):"–"; document.getElementById("toR").textContent=pct(tp/P5);
    document.getElementById("toPx").innerHTML=`Of the <b>${tp+fp}</b> digits called "5" (framed), <b>${tp}</b> are 5s (green frame), <b>${fp}</b> are not (red).`;
    document.getElementById("toRx").innerHTML=`Of the <b>${P5}</b> real 5s (●), the threshold catches <b>${tp}</b>.`; }
  function toX(e){ const pt=s.createSVGPoint(); pt.x=e.clientX; pt.y=e.clientY; return pt.matrixTransform(s.getScreenCTM().inverse()).x; }
  let drag=false;
  s.addEventListener("pointerdown",e=>{ drag=true; s.setPointerCapture(e.pointerId); stop(); render(Math.max(0,Math.min(N,(toX(e)-X0)/SP))); });
  s.addEventListener("pointermove",e=>{ if(drag) render(Math.max(0,Math.min(N,(toX(e)-X0)/SP))); });
  s.addEventListener("pointerup",()=>{ drag=false; const p0=pos, p1=Math.round(pos); stop(); stop=tween(250,t=>render(lerp(p0,p1,t))); });
  knob.addEventListener("keydown",e=>{ if(e.key==="ArrowLeft"||e.key==="ArrowRight"){ e.preventDefault(); e.stopPropagation(); const p0=pos, p1=Math.max(0,Math.min(N,Math.round(pos)+(e.key==="ArrowRight"?1:-1))); stop(); stop=tween(250,t=>render(lerp(p0,p1,t))); } });
  render(pos0);
})();

/* ---------- C6 thresholds on the full training set ---------- */
(function(){
  const CU=K3.curve.filter(c=>c[0]>=-30000&&c[0]<=30000), sl=document.getElementById("thS");
  const at=v=>{ let i=CU.findIndex(c=>c[0]>=v); if(i<=0) return CU[Math.max(0,i)]; const a=CU[i-1], b=CU[i], t=(v-a[0])/(b[0]-a[0]); return a.map((x,j)=>lerp(x,b[j],t)); };
  const a=document.getElementById("thSvg"), b=document.getElementById("prSvg"), W=560,H=330,m={l:50,r:14,t:14,b:46};
  const A=plotFrame(a,W,H,m,[-30000,30000],[0,1],"threshold","",[-30000,-20000,-10000,0,10000,20000,30000],[0,.25,.5,.75,1]);
  a.querySelectorAll(".axis text").forEach(t=>{ if(/^-?\d+$/.test(t.textContent)&&Math.abs(+t.textContent)>=10000) t.textContent=(+t.textContent/1000)+"k"; });
  const B=plotFrame(b,W,H,m,[0,1],[0,1],"recall","precision",[0,.2,.4,.6,.8,1],[0,.2,.4,.6,.8,1]);
  const pth=(f,S)=>CU.map((c,i)=>(i?"L":"M")+S.x(f(c)[0]).toFixed(1)+" "+S.y(f(c)[1]).toFixed(1)).join("");
  el("path",{d:pth(c=>[c[0],c[1]],A),fill:"none",stroke:C.acc,"stroke-width":3,"stroke-dasharray":"8 4"},a);
  el("path",{d:pth(c=>[c[0],c[2]],A),fill:"none",stroke:C.a,"stroke-width":3},a);
  txt(a,A.x(-29000),A.y(0.06),"precision (dashed)",{"font-size":13,fill:C.acc,"font-weight":600}); txt(a,A.x(-29000),A.y(0.95)+14,"recall",{"font-size":13,fill:C.a,"font-weight":600});
  el("path",{d:K3.curve.map((c,i)=>(i?"L":"M")+B.x(c[2]).toFixed(1)+" "+B.y(c[1]).toFixed(1)).join(""),fill:"none",stroke:C.ink,"stroke-width":3},b);
  const vl=el("line",{y1:m.t,y2:H-m.b,stroke:C.ink2,"stroke-width":1.5,"stroke-dasharray":"4 4"},a), dp=el("circle",{r:7,fill:C.acc,stroke:"#fff","stroke-width":2},a), dr=el("circle",{r:7,fill:C.a,stroke:"#fff","stroke-width":2},a);
  const gx=el("line",{stroke:C.ink2,"stroke-width":1.2,"stroke-dasharray":"4 4"},b), gy=el("line",{stroke:C.ink2,"stroke-width":1.2,"stroke-dasharray":"4 4"},b), d2=el("circle",{r:8,fill:C.b,stroke:"#fff","stroke-width":2.5},b);
  const out=document.getElementById("thOut");
  function render(){ const v=+sl.value, c=at(v); document.getElementById("thV").textContent=fmtN(v);
    vl.setAttribute("x1",A.x(v)); vl.setAttribute("x2",A.x(v)); dp.setAttribute("cx",A.x(v)); dp.setAttribute("cy",A.y(c[1])); dr.setAttribute("cx",A.x(v)); dr.setAttribute("cy",A.y(c[2]));
    d2.setAttribute("cx",B.x(c[2])); d2.setAttribute("cy",B.y(c[1]));
    gx.setAttribute("x1",B.x(c[2])); gx.setAttribute("x2",B.x(c[2])); gx.setAttribute("y1",B.y(c[1])); gx.setAttribute("y2",H-m.b);
    gy.setAttribute("x1",m.l); gy.setAttribute("x2",B.x(c[2])); gy.setAttribute("y1",B.y(c[1])); gy.setAttribute("y2",B.y(c[1]));
    out.innerHTML=`Threshold ${fmtN(v)}: precision <b>${pct(c[1])}</b>, recall <b>${pct(c[2])}</b>. ${fmtN(c[4])} 5s caught, ${fmtN(c[5])} false alarms, ${fmtN(K3.P-c[4])} 5s missed.`; }
  let stop=()=>{}; const glide=v=>{ const v0=+sl.value; stop(); stop=tween(1100,t=>{ sl.value=lerp(v0,v,t); render(); }); };
  sl.oninput=render; document.getElementById("th90").onclick=()=>glide(K3.t90); document.getElementById("th0").onclick=()=>glide(0); render();
})();

/* ---------- C7 ROC ---------- */
(function(){
  const s=document.getElementById("rocSvg"), W=560,H=400,m={l:54,r:16,t:14,b:46};
  const {x,y}=plotFrame(s,W,H,m,[0,1],[0,1],"false positive rate (1 − specificity)","true positive rate (recall)",[0,.2,.4,.6,.8,1],[0,.2,.4,.6,.8,1]);
  el("line",{x1:x(0),y1:y(0),x2:x(1),y2:y(1),stroke:"#9aa3b5","stroke-width":2,"stroke-dasharray":"6 5"},s);
  const pth=R=>R.map((p,i)=>(i?"L":"M")+x(p[0]).toFixed(1)+" "+y(p[1]).toFixed(1)).join("");
  const area=R=>pth(R)+`L${x(1)} ${y(0)} L${x(0)} ${y(0)} Z`;
  const cp=el("clipPath",{id:"rocClip"},s), cr=el("rect",{x:m.l,y:m.t,height:H-m.t-m.b,width:0},cp);
  const aS=el("path",{d:area(K3.roc_sgd),fill:"rgba(103,65,217,.16)","clip-path":"url(#rocClip)"},s), aR=el("path",{d:area(K3.roc_rf),fill:"rgba(0,184,148,.16)","clip-path":"url(#rocClip)",opacity:0},s);
  const pS=el("path",{d:pth(K3.roc_sgd),fill:"none",stroke:C.acc,"stroke-width":3},s), pR=el("path",{d:pth(K3.roc_rf),fill:"none",stroke:"#00a383","stroke-width":3,opacity:0},s);
  el("line",{x1:x(0.58),x2:x(0.66),y1:y(0.2),y2:y(0.2),stroke:C.acc,"stroke-width":3},s); txt(s,x(0.68),y(0.2)+5,"SGD",{"font-size":14,"font-weight":600,fill:C.ink});
  const lR=el("g",{opacity:0},s); el("line",{x1:x(0.58),x2:x(0.66),y1:y(0.11),y2:y(0.11),stroke:"#00a383","stroke-width":3},lR); txt(lR,x(0.68),y(0.11)+5,"Random Forest",{"font-size":14,"font-weight":600,fill:C.ink});
  const dot=el("circle",{r:8,fill:C.b,stroke:"#fff","stroke-width":2.5},s), sl=document.getElementById("rocS"), out=document.getElementById("rocOut");
  const CU=K3.curve, at=v=>{ let i=CU.findIndex(c=>c[0]>=v); if(i<=0) return CU[Math.max(0,i)]; const a=CU[i-1], b=CU[i], t=(v-a[0])/(b[0]-a[0]); return a.map((q,j)=>lerp(q,b[j],t)); };
  let rf=false, auc=false;
  function render(){ const c=at(+sl.value); dot.setAttribute("cx",x(c[3])); dot.setAttribute("cy",y(c[2]));
    out.innerHTML=`SGD at threshold ${fmtN(+sl.value)}: recall <b>${pct(c[2])}</b> of the 5s, false positive rate <b>${pct(c[3])}</b> of the non-5s.<br>Lower the threshold: both rise.`+
      (auc?`<br>AUC: SGD <b>${K3.auc_sgd.toFixed(4)}</b>`+(rf?`, Random Forest <b>${K3.auc_rf.toFixed(4)}</b>`:"")+" (1 = perfect, 0.5 = random).":"")+
      (rf?`<br>Random Forest at its default threshold: precision ${pct(K3.rf_prec)}, recall ${pct(K3.rf_rec)}.`:""); }
  sl.oninput=render;
  const rb=document.getElementById("rocRF"); rb.onclick=()=>{ rf=rb.getAttribute("aria-pressed")!=="true"; rb.setAttribute("aria-pressed",rf?"true":"false");
    const L=pR.getTotalLength(); pR.setAttribute("stroke-dasharray",L); tween(rf?1400:300,t=>{ const k=rf?t:1-t; pR.setAttribute("opacity",k>0?1:0); pR.setAttribute("stroke-dashoffset",L*(1-k)); lR.setAttribute("opacity",k); aR.setAttribute("opacity",auc?k:0); }); render(); };
  const ab=document.getElementById("rocAUC"); ab.onclick=()=>{ auc=ab.getAttribute("aria-pressed")!=="true"; ab.setAttribute("aria-pressed",auc?"true":"false"); aR.setAttribute("opacity",rf?1:0);
    tween(1000,t=>cr.setAttribute("width",(W-m.l-m.r)*(auc?t:1-t))); render(); };
  render();
})();

/* ---------- C8 OvR / OvO ---------- */
(function(){
  const pk=document.getElementById("mcPick"), s=document.getElementById("mcSvg"), out=document.getElementById("mcOut"), O=K3.ovo;
  let cur=0, mode="ovr", stop=()=>{};
  const sel=el("rect",{width:62,height:62,fill:"none",stroke:C.acc,"stroke-width":3,rx:3},pk);
  O.forEach((o,i)=>{ const im=digit(pk,o.img,(i%2)*70+3,Math.floor(i/2)*70+3,56,{style:"image-rendering:pixelated;cursor:pointer"}); im.addEventListener("click",()=>{ cur=i; place(); draw(0); }); });
  function place(){ sel.setAttribute("x",(cur%2)*70); sel.setAttribute("y",Math.floor(cur/2)*70); }
  function draw(t){ s.innerHTML=""; const o=O[cur];
    if(mode==="ovr"){ const sc=o.ovr, mx=Math.max(...sc.map(Math.abs)), win=sc.indexOf(Math.max(...sc)), x0=390, sx=v=>x0+v/mx*220;
      el("line",{x1:x0,x2:x0,y1:10,y2:370,stroke:"#9aa3b5","stroke-width":1.5},s);
      sc.forEach((v,d)=>{ const k=Math.max(0,Math.min(1,t*1.6-d*0.06)), e=ease(k), yy=14+d*36;
        txt(s,20,yy+20,`${d}-detector`,{"font-size":15,fill:C.ink});
        const w=sx(v*e)-x0; el("rect",{x:Math.min(x0,x0+w),y:yy,width:Math.abs(w),height:26,rx:3,fill:t>=1&&d===win?C.b:(v>0?C.acc:"#b8c0cf")},s);
        if(k>0.5) txt(s,v>0?x0+w+6:x0+w-6,yy+19,v.toFixed(2),{"font-size":12.5,fill:C.ink2,"text-anchor":v>0?"start":"end"}); });
      out.innerHTML=t<1?"Each of the 10 detectors scores the image…":`Highest score: the <b>${win}-detector</b>. Prediction: <b>${win}</b> (true label ${o.y}${win===o.y?"":": a mistake"}).<br><br>10 binary classifiers, each trained on all the data: "my digit" against "the rest".`; }
    else { const CS=29, X0=36, Y0=30, shown=Math.floor(t*45+0.001), votes=Array(10).fill(0);
      for(let d=0;d<10;d++){ txt(s,X0+d*CS+CS/2,Y0-8,d,{"text-anchor":"middle","font-size":13,fill:C.ink2}); txt(s,X0-10,Y0+d*CS+CS/2+5,d,{"text-anchor":"end","font-size":13,fill:C.ink2}); }
      o.duels.forEach(([a,b,w],i)=>{ const x=X0+b*CS, y=Y0+a*CS, on=i<shown; if(on) votes[w]++;
        el("rect",{x:x+1,y:y+1,width:CS-2,height:CS-2,rx:2,fill:on?(w===o.pred?"rgba(244,114,48,.85)":"#c8d3e6"):"#f5f6fa"},s);
        if(on) txt(s,x+CS/2,y+CS/2+5,w,{"text-anchor":"middle","font-size":13,"font-weight":600,fill:w===o.pred?"#fff":C.ink}); });
      txt(s,X0,Y0+10*CS+22,`each cell: winner of row vs column`,{"font-size":12.5,fill:C.ink2}); txt(s,X0,Y0+10*CS+40,`${shown} of 45 duels played`,{"font-size":12.5,fill:C.ink2});
      const bx=380; txt(s,bx,22,"wins per digit",{"font-size":13,fill:C.ink2}); const mv=Math.max(1,...votes);
      votes.forEach((v,d)=>{ const yy=34+d*32; txt(s,bx,yy+18,d,{"font-size":14,"font-weight":600}); el("rect",{x:bx+18,y:yy+3,height:20,rx:3,width:v*24,fill:t>=1&&d===o.pred?C.b:C.acc},s); if(v) txt(s,bx+24+v*24,yy+18,v,{"font-size":12.5,fill:C.ink2}); });
      out.innerHTML=t<1?"Running 45 duels, one per pair of digits…":`<b>${o.pred}</b> wins the most duels (${votes[o.pred]} of its 9). Prediction: <b>${o.pred}</b> (true label ${o.y}${o.pred===o.y?"":": a mistake"}).<br><br>N × (N − 1) / 2 = 10 × 9 / 2 = <b>45</b> classifiers, each trained only on its two digits.`; } }
  function play(){ stop(); stop=tween(mode==="ovr"?1500:3200,t=>draw(t)); }
  const bo=document.getElementById("mcOvr"), bv=document.getElementById("mcOvo");
  bo.onclick=()=>{ mode="ovr"; bo.setAttribute("aria-pressed","true"); bv.setAttribute("aria-pressed","false"); play(); };
  bv.onclick=()=>{ mode="ovo"; bv.setAttribute("aria-pressed","true"); bo.setAttribute("aria-pressed","false"); play(); };
  document.getElementById("mcGo").onclick=play; place(); draw(0);
  out.textContent="Pick a test digit, then press Run it.";
})();

/* ---------- C10 error analysis ---------- */
(function(){
  const s=document.getElementById("eaSvg"), M=K3.cm10, X0=46,Y0=46,CS=40, ex=document.getElementById("eaEx"), out=document.getElementById("eaOut");
  txt(s,X0+5*CS,14,"predicted",{"text-anchor":"middle","font-size":13,fill:C.ink2}); txt(s,12,Y0+5*CS,"actual",{"text-anchor":"middle","font-size":13,fill:C.ink2,transform:`rotate(-90 12 ${Y0+5*CS})`});
  const rs=M.map(r=>r.reduce((a,b)=>a+b,0)), mxC=Math.max(...M.flat()), R=M.map((r,a)=>r.map((v,b)=>a===b?0:v/rs[a])), mxR=Math.max(...R.flat());
  const cells=[];
  for(let a=0;a<10;a++){ txt(s,X0-8,Y0+a*CS+CS/2+5,a,{"text-anchor":"end","font-size":14,"font-weight":600}); txt(s,X0+a*CS+CS/2,Y0-8,a,{"text-anchor":"middle","font-size":14,"font-weight":600});
    for(let b=0;b<10;b++){ const r=el("rect",{x:X0+b*CS+1,y:Y0+a*CS+1,width:CS-2,height:CS-2,rx:2,style:"cursor:pointer"},s), t=txt(s,X0+b*CS+CS/2,Y0+a*CS+CS/2+4,"",{"text-anchor":"middle","font-size":10.5,"pointer-events":"none"});
      r.addEventListener("click",()=>pick(a,b)); cells.push({a,b,r,t}); } }
  const selR=el("rect",{width:CS+2,height:CS+2,fill:"none",stroke:C.b,"stroke-width":3.5,rx:3,opacity:0},s);
  let u=0, stop=()=>{};
  function paint(t){ u=t; cells.forEach(c=>{ const v1=Math.sqrt(M[c.a][c.b]/mxC), v2=R[c.a][c.b]/mxR, v=lerp(v1,v2,t);
      c.r.setAttribute("fill",mix("#ffffff",C.ink,Math.min(1,v)));
      const dark=v>0.55; c.t.setAttribute("fill",dark?"#fff":C.ink);
      c.t.textContent= t<0.5 ? (M[c.a][c.b]>0?M[c.a][c.b]:"") : (c.a===c.b?"":(R[c.a][c.b]*100).toFixed(1)); c.t.setAttribute("opacity",Math.abs(t-0.5)*2); }); }
  const bc=document.getElementById("eaCount"), be=document.getElementById("eaErr");
  function setMode(err){ bc.setAttribute("aria-pressed",err?"false":"true"); be.setAttribute("aria-pressed",err?"true":"false"); const u0=u; stop(); stop=tween(1100,t=>paint(lerp(u0,err?1:0,t))); }
  bc.onclick=()=>setMode(false); be.onclick=()=>setMode(true);
  function pick(a,b){ selR.setAttribute("x",X0+b*CS-1); selR.setAttribute("y",Y0+a*CS-1); selR.setAttribute("opacity",1);
    const L=K3.ex[`${a}${b}`]||[]; ex.innerHTML="";
    out.innerHTML=`Actual <b>${a}</b>, predicted <b>${b}</b>: <b>${fmtN(M[a][b])}</b> images (${pct(M[a][b]/rs[a])} of all ${a}s).`+(a===b?" Correct.":"");
    L.forEach((k,i)=>{ const im=digit(ex,k,(i%6)*92+4,Math.floor(i/6)*118+6,84,{opacity:0}); tween(350,t=>{ im.setAttribute("opacity",t); },null); });
    if(!L.length) txt(ex,10,40,"No examples.",{"font-size":15,fill:C.ink2}); }
  document.querySelectorAll(".eaGo").forEach(b=>b.onclick=()=>{ const c=b.dataset.c; pick(+c[0],+c[1]); });
  paint(0); pick(3,5);
})();

