// A simulated paper width, independent of display DPI. All widths are in mm
// on that sheet until converted to CSS pixels. Focus cannot bypass either floor.
const InkScale=(()=>{
 const fade=(x,a,b)=>{const k=sat((x-a)/(b-a));return k*k*(3-2*k)};
 const sizeOf=u=>typeof u==='number'?u:Math.hypot(u[0],u[1]);
 function frame(sheetMM,cssWidth,focus,objects){
   const mm=sheetMM/cssWidth;
   const ref=objects[focus]*mm;
   const fine=Math.max(.41,Math.min(.91,.0071*ref),1.1*mm);
   return {sheetMM,cssWidth,mm,focus,fine,ref,
     forObject(id){
       const main=focus===id,span=objects[id]*mm;
       const pen=fine*(main?1:1.16);
       // The attention centre sets the maximum descriptive density in the whole image.
       const detail=main?span/pen:Math.min(.63*span/pen,.65*ref/fine);
       return {id,main,span,pen,detail,mm,contrast:main?1:.76};
     }}
 }
 function micro(o,widthPx,lengthPx){
   // Dry channels need both a paper-scale brush and several screen samples across.
   return Math.min(fade(widthPx*o.mm,Math.max(1.15,o.pen*2),Math.max(2.3,o.pen*3.4)),
     fade(lengthPx*o.mm,7,15),fade(widthPx,4,8),fade(o.detail,57,93))
 }
 function polish(p,microLevel){
   // Quantise wetness for the atlas. A narrow mark is allowed to be dark but not frayed.
   if(microLevel>=.99)return p;
   const level=Math.round(5*microLevel)/5;
   return {...p,gesture:{...p.gesture,dry:p.gesture.dry*level,
     tail:!level&&p.gesture.tail==='split'?'round':p.gesture.tail}}
 }
 function building(v,S,o){
   const d=o.detail,strokes=[];
   for(const s of v.strokes){
     const id=s.p.id,k=s.p.kind;
     let f=1,boost=1;
     if(id.startsWith('瓦染')){
       // At small scale a single broad wash stands for the whole roof.
       const n=Number(id.at(-1)),many=fade(d,80,106),few=fade(d,44,75);
       if(n===3)boost=1+2.9*(1-few)+.7*(1-many);
       else if(n===1||n===5){f=few;boost=1+.6*(1-many)}
       else f=many
     }else if(/^垄|^斑|墙影|残痕|枯痕|棂|格|复脊|斜檐复/.test(id)){
       // Do not keep a random subset of a window grid. Use the projected common pitch.
       const pitch=Math.abs(v.project([.136,0,0])[0])*S;
       f=fade(d,98,127);
       if(/棂|格/.test(id))f*=fade(pitch*o.mm,o.pen*1.7,o.pen*3);
     }else if(/窗|通风|柱|瓦口|基|阶|束|枋|楣|槛|隙|瓦阴|檐底/.test(id)&&!id.includes('暗窗'))f=fade(d,64,101);
     else if(/暗窗|洞|檐下|阴/.test(id))f=fade(d,40,69);
     else if(/染/.test(id))f=fade(d,47,81);
     else if(s.p.level)f=fade(d,46,73);
     if(/^擦/.test(id))f=fade(d,68,104);
     if(id.endsWith('门'))f=fade(d,51,76);
     if(id.endsWith('入')){f=fade(d,12,26);boost=1.4-.4*fade(d,26,55)}
     if(/面/.test(id)&&s.p.f)f=fade(d,24,58);
     // Defer late texture groups together, before spending strokes on isolated tiles.
     if(s.p.level===2)f*=fade(d,106+Math.max(0,s.rank-36)*1.12,125+Math.max(0,s.rank-36)*1.12);
     if(f<.035)continue;
     const raw=sizeOf(s.width)*S*.68,span=s.seen*S;
     if(s.p.level&&k!=='wash'&&span*o.mm<o.pen*2.5)continue;
     const ratio=boost*Math.max(1,o.pen/(Math.max(raw,.001)*o.mm));
     const qi=micro(o,raw,span);
     let width=typeof s.width==='number'?s.width*ratio:mul(s.width,ratio);
     strokes.push({...s,width,p:polish(s.p,qi),opacity:s.opacity*o.contrast*f,detail:qi})
   }
   return {...v,strokes}
 }
 // For rock studies, classify marks by their scale and role on the paper.
 function rock(pens,k,o){
   const selected=[];
   for(const p of pens){
     const len=p.path.slice(1).reduce((s,x,i)=>s+norm(sub(x,p.path[i])),0);
     const span=len*k,raw=p.width*.68*k;
     const main=len>205||p.kind==='wash'&&p.width>120;
     const feature=p.kind==='dry'&&len<190;
     const edge=main?0:feature?86:len>98?46:100;
     const q=micro(o,raw,span);
     const f=main?1:fade(o.detail,edge,edge+34)*fade(span*o.mm,2*o.pen,4.2*o.pen);
     if(f<.03||feature&&(q*f<.095||span*o.mm<6))continue;
     const width=Math.max(p.width,o.pen/(.68*k*o.mm));
     selected.push({...polish(p,q),width,opacity:p.opacity*f*o.contrast*(feature?q:1),detail:q,feature})
   }
   return selected
 }
 return {frame,building,rock,micro}
})();
