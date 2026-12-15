// Compare one committed mark in context. The same candidate paths and the same
// bristle field are used when a previous mark moves. Only the local relation changes.
const Choose=(()=>{
 const W=228,H=144,R=W/760;
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const capText={tip:'尖',press:'按',round:'圆',split:'散',cut:'截'};
 const tracePen=p=>Nib.deposit(p);
 const raster=(p,t)=>Nib.print(p.opacity,t,W,H,R);
 function strip(mask,y,x0=0,x1=760){
   const j=Math.round(y*R)*W;
   let s=0,w=0;
   for(let x=Math.max(0,Math.floor(x0*R));x<Math.min(W,x1*R);x++){
     const a=mask[j+x];s+=(x+.5)*a;w+=a
   }
   return w?s/w/R:null
 }
 function anchor(mask,[x,y],radius){
   let hit=0;
   for(let j=Math.max(0,Math.floor((y-radius)*R));j<Math.min(H,(y+radius)*R);j++)
     for(let i=Math.max(0,Math.floor((x-radius)*R));i<Math.min(W,(x+radius)*R);i++){
       const a=mask[j*W+i];
       if(!a)continue;
       const d=((i+.5)/R-x)**2+((j+.5)/R-y)**2;
       hit=Math.max(hit,Math.min(1,a/75)*sat((1-d/(radius*radius))*1.8))
     }
   return hit
 }
 function crossSections(tex){
   const {widths:w,N}=tex;
   const span=(l,r)=>avg(Array.from(w.slice(Math.floor(l*N),Math.ceil(r*N))));
   let high=0,location=0;
   for(let k=2;k<19;k++){
     const thick=span(k/20-.05,k/20+.05);
     if(thick>high){high=thick;location=k/20}
   }
   return {start:span(0,.035)/Math.max(.001,high),finish:span(.965,1)/Math.max(.001,high),location,high}
 }
 function prepare(t){
   const ink=t.neighbors.map(p=>raster(p,tracePen(p)));
   const [a,b]=ink;
   const gate=t.channels?.map(([lo,y,hi])=>[strip(a,y)??lo,y,strip(b,y)??hi]);
   // The interior of a doorway and the lit shoulder are negative spaces.
   function relation(p,mask,trace){
     let mass=0,overlap=0,contact=0;
     for(let i=0;i<mask.length;i++){
       if(!mask[i])continue;
       const old=Math.max(a[i],b?.[i]||0);
       mass+=mask[i];overlap+=mask[i]*sat(old/123);
       if(old>62&&mask[i]>42)contact++
     }
     const shared=overlap/Math.max(1,mass);
     if(t.relation==='pierce'){
       const alignment=avg(gate.map(([l,y,r])=>{
         const x=strip(mask,y);
         return x===null?0:sat(1-Math.abs(x-mix(l,r,.54))/Math.max(12,.5*(r-l)))
       }));
       return {value:.78*alignment+.22*sat(1-4*shared),shared,alignment}
     }
     if(t.relation==='fan'){
       const root=anchor(mask,t.join[0],13);
       const gap=avg([213,223].map(y=>{
         const x=strip(mask,y),l=strip(b,y),r=strip(a,y);
         return x&&l&&r?sat(Math.min(x-l,r-x)/(.45*(r-l))):0
       }));
       return {value:.32*root+.38*gap+.3*sat(1-3.6*shared),shared,alignment:gap}
     }
     if(t.relation==='join'){
       // Compare deposited ink with the actual sill. An intended endpoint
       // on the sill does not count if the brush lifted before it arrived.
       const endZone=steps=>{
         let hit=0;
         for(const {segments} of steps)for(const s of segments){
           if(s.a>.1)hit=Math.max(hit,anchor(a,[s.x,s.y],12))
         }
         return hit
       };
       const count=Math.max(1,Math.ceil(.04*trace.N));
       const join=[endZone(trace.steps.slice(0,count)),endZone(trace.steps.slice(-count))];
       let topClear=1;
       for(let j=0;j<W*Math.ceil(178*R);j++)if(mask[j]>42){
         topClear=sat(1-(178-Math.floor(j/W)/R)/13);break
       }
       return {value:.68*avg(join)+.18*topClear+.14*sat(contact/12),shared,alignment:avg(join)}
     }
     // Scan across both ink bands. A coincident centreline or filled channel loses the gap.
     const rows=t.index===2?[180,203,232,260]:[245,269,294,318];
     const gap=avg(rows.map(y=>{
       const x=strip(mask,y),z=strip(a,y);
       if(x===null||z===null)return 0;
       const d=t.index===2?z-x:x-z;
       if(d<=3)return 0;
       const j=Math.round(y*R)*W;
       let free=0,run=0;
       for(let i=Math.ceil(Math.min(x,z)*R);i<Math.max(x,z)*R;i++){
         run=Math.max(mask[j+i],a[j+i])<32?run+1:0;free=Math.max(run,free)
       }
       return sat(free/(R*17))*sat((105-d)/40)
     }));
     return {value:.75*gap+.25*sat(1-6*shared),shared,alignment:gap}
   }
   function judge(p){
     const tex=tracePen(p),mask=raster(p,tex);
     const support=t.anchors.map((a,i)=>anchor(mask,a,t.slack[i]));
     const near=relation(p,mask,tex);
     const {start,finish,location,high}=crossSections(tex);
     const [head,tail,peak,dry,side]=t.aim;
     const g=p.gesture;
     const belly=Lessons.profiles[t.style][4];
     const form=sat(1-.32*Math.abs(start-head)-.65*Math.abs(finish-tail)
       -(g.tail===Lessons.profiles[t.style][2]?0:.19)-(g.head===Lessons.profiles[t.style][1]?0:.08)
       -.33*belly*Math.abs(location-peak)-.26*Math.abs(g.belly-belly));
     const family=Lessons.profiles[t.style][0];
     const kin=family===p.kind?1:({bone:['fine','beam'],beam:['bone','dry'],dry:['beam']})[family]?.includes(p.kind)?.57:.15;
     const tone=sat(1-.5*Math.abs(g.dry-dry)-.35*Math.abs(g.side-side)-.3*(1-kin)-.48*Math.abs(p.opacity-t.ink));
     const thickness=high*p.width/(t.width*.67);
     const shape=.52*avg(support)+.29*Math.min(...support)+.19*sat(1-Math.max(0,Math.abs(thickness-1)-.27));
     // In a leaf group the new mark belongs with its two companions. A dry
     // texture may be rougher than a boundary stroke but should not obscure it.
     const mate=avg(t.neighbors.map(n=>{
       const broad=n.kind==='wash',rough=n.kind==='dry';
       if(t.relation==='join')return broad?.22:sat(1-.85*Math.abs(.9-p.width/n.width)-.4*g.dry);
       if(t.relation==='keep')return sat(.97-.55*Math.abs(g.dry-(rough?.61:.49))-.4*Math.max(0,p.opacity-n.opacity-.11));
       return sat(1-(n.kind!==p.kind?.42:0)-.67*Math.abs(n.opacity-p.opacity)-.33*Math.abs(n.gesture.dry-g.dry))
     }));
     const relationScore=.65*near.value+.24*tone+.11*mate;
     const total=.21*shape+.43*relationScore+.36*form;
     return {p,total,shape,relation:relationScore,form,
       metrics:{start,finish,location,thickness,support,shared:near.shared,alignment:near.alignment,kin,mate}}
   }
   return {judge,gate}
 }
 function choices(t,seed){
   const r=rng(hash('trial|'+t.index+'|'+seed)),key=hash('毫束|'+t.name+'|'+seed);
   const [base,entry,exit,peak,belly,dry,side]=Lessons.profiles[t.style];
   const kinds=['bone','beam','dry','fine'],ends=['tip','press','round','cut','split'];
   const pick=a=>a[Math.floor(r()*a.length)],vary=x=>(2*r()-1)*x;
   const {judge,gate}=prepare(t);
   const pool=[];
   // Independent sampling of the intention, pace, roll and pressure.
   // A judgement cannot advance the proposal generator.
   for(let i=0;i<96;i++){
     const bend=-1.12+(i%16+r())*.14;
     const range=t.index===4?25:t.index===0?5:8;
     const headAdjust=t.index===4?((i%6)-2.5)*8+vary(4):vary(range);
     const tailAdjust=t.index===4?headAdjust+vary(7):vary(range);
     let path=t.draw(bend,headAdjust,tailAdjust);
     if(i%13===0)path=[path[0],path.at(-1)];
     else if(i%11===0&&path.length>=4)path=[path[0],path[Math.floor(path.length/2)],path.at(-1)];
     const kind=r()<.63?base:pick(kinds);
     const gesture={
       head:r()<.58?entry:pick(ends),tail:r()<.58?exit:pick(ends),peak:sat(peak+vary(.155)),
       belly:sat(belly+vary(.27)),dry:sat(dry+vary(.24)),side:Math.max(-1,Math.min(1,side+vary(.31))),
       headSpan:.14+r()*.11,tailSpan:.25+r()*.22,turns:Nib.corners(path),
       pace:1+vary(.28),lean:vary(1.16),load:1+vary(.16),beat:vary(1),flex:1+vary(.28)
     };
     const p={key,path,kind,gesture,width:t.width*(1+vary(.31)),opacity:sat(t.ink+vary(.18))};
     pool.push(judge(p))
   }
   pool.sort((a,b)=>b.total-a.total);
   const winner=pool[0],p=winner.p;
   const chord=[p.path[0],p.path.at(-1)];
   const direct=judge({...p,path:chord,gesture:{...p.gesture,turns:[]}});
   const alt=judge({...p,gesture:{...p.gesture,tail:['tip','split'].includes(p.gesture.tail)?'cut':'tip'}});
   const alone=pool.slice().sort((a,b)=>b.shape-a.shape)[0];
   const options=[winner,alone,direct,alt];
   // A completed take can be measured, never re-ranked, retouched or discarded.
   function execute(index,take){return judge({...options[index].p,take})}
   return {winner,gate,pool,options,execute}
 }
 return {choices,capText,prepare}
})();
