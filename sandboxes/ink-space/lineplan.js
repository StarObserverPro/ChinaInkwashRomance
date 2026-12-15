// Compare the extent of a gesture before spending pigment. Only designated
// joints may be lifted. Hidden edges already end at their occluders.
const LinePlan=(()=>{
 const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
 const sq=x=>x*x;
 function split(m,cuts){
   if(!cuts.length)return [m];
   const ranges=[],lengths=[0];
   for(let i=1;i<m.path.length;i++)lengths.push(lengths[i-1]+norm(sub(m.path[i],m.path[i-1])));
   let start=0;
   for(const cut of cuts){
     ranges.push([start,cut]);start=m.hidden?.[cut]??cut
   }
   ranges.push([start,m.path.length-1]);
   // Preserve the local rhythm of the original proposal. Only the lift,
   // reloading and new seating of the brush are added at a break.
   const score=m.gesture.rhythm;
   function edge(u,v){
     const i=Math.max(1,score.findIndex(a=>a[0]>=u)),a=score[i-1],b=score[i];
     const t=Wash.smooth((u-a[0])/(b[0]-a[0]));
     return [v,...[1,2,3].map(k=>mix(a[k],b[k],t))]
   }
   return ranges.map(([i,b],j)=>{
     const l=lengths[i]/lengths.at(-1),r=lengths[b]/lengths.at(-1);
     const rhythm=[edge(l,0),...score.filter(a=>a[0]>l&&a[0]<r)
       .map(([u,...rest])=>[(u-l)/(r-l),...rest]),edge(r,1)];
     return {...m,path:m.path.slice(i,b+1),gesture:{...m.gesture,rhythm},
       key:j?m.key*10+j:m.key}
   })
 }
 // No dense target line. For each important landmark keep a small disk to
 // visit and any nearby spaces to avoid. Test the moving brush, not the guide.
 function loss(m,parts,take){
   const traces=parts.map(p=>Hand.write(Hand.plan(p),take).steps);
   const steps=traces.flat();
   function near(x,y){
     let d=Infinity;
     for(const s of steps){
       if(!s.segments.length)continue;
       d=Math.min(d,Math.hypot(x-s.x,y-s.y)-.27*m.width*s.z)
     }
     return d
   }
   let value=0;
   for(const [i,r] of m.hits)value+=sq(Math.max(0,near(...m.path[i])/r-.48));
   for(const [x,y,r] of m.gaps)value+=2.5*sq(Math.max(0,1-near(x,y)/r));
   for(let i=1;i<traces.length;i++){
     const a=traces[i-1].at(-1),b=traces[i][0];
     // A new head on an unbroken edge costs more when the old tail was
     // light, or the gap is wide. A risky continuous stroke can still lose.
     value+=m.hidden?.[m.path.indexOf(parts[i-1].path.at(-1))]?
       .24*Math.max(0,1-a.tx*b.tx-a.ty*b.ty):
       .42*sq(a.z-b.z)+sq(Math.max(0,distance(a,b)/m.width-.17));
   }
   return value
 }
 function choose(m){
   const settings=[[],...m.breaks.map(i=>[i]),m.breaks];
   const count=12;
   const scores=settings.map(cuts=>{
     const parts=split(m,cuts);
     const costs=Array.from({length:count},(_,i)=>loss(m,parts,41+i));
     const mean=costs.reduce((a,b)=>a+b,0)/count;
     const worst=Math.max(...costs);
     return {cuts,mean,worst,cost:mean+.2*(worst-mean)}
   });
   const best=scores.reduce((a,b)=>a.cost<=b.cost?a:b);
   return {scores,count,cuts:best.cuts}
 }
 function writeBank(){
   const sheet=Wash.paper(900,500,1,4,19);
   for(let k=0;k<4;k++){
     for(const group of Arcade.bank)if(group.tier===k){
       for(const m of group.marks)sheet.lay(m);
       sheet.advance(2)
     }
     sheet.advance(5)
   }
   const pic=sheet.picture('plate');
   Journey.cover(pic,'bank',1);
   return Journey.crop(pic,1)
 }
 const bounds=[428,280,436,164];
 const scale=8;
 const local=m=>({...m,path:m.path.map(([x,y])=>[x-bounds[0],y-bounds[1]])});
 function writeBoat(){
   const {boat,live}=LongBoat;
   const env=ReservePlan.envelope(boat,live),[x,y,w,h]=bounds;
   const sheet=Wash.paper(w,h,scale,4,19),reports=[],actions=[];
   for(const g of boat){
     if(g.wait)sheet.advance(g.wait);
     if(g.dry)sheet.dry();
     let allow=!g.dry;
     for(const original of g.marks){
       const step=ReservePlan.pick(sheet,[x,y],env,g,original,true,allow);
       if(step.wait){sheet.advance(step.wait);allow=false}
       const m=step.mark,choice=m.breaks?choose(m):null;
       const parts=choice?split(m,choice.cuts):[m];
       if(choice)reports.push({mark:m,...choice});
       const t=parts.map(p=>sheet.lay(local(p)));
       actions.push({name:g.name,subject:g.subject,role:g.role,key:m.key,parts:parts.length,
         travel:t.reduce((d,a)=>d+a.steps.reduce((v,s)=>v+s.speed,0),0),
         ticks:t.reduce((d,a)=>d+a.N,0),time:t.reduce((d,a)=>d+a.elapsed,0)})
     }
     sheet.advance(2)
   }
   sheet.advance(5);
   const pic=sheet.picture('plate');
   Journey.cover(pic,'boat',scale,x,y);
   const plate=Journey.crop(pic,scale);
   plate.x+=x;plate.y+=y;
   return {plate,reports,actions}
 }
 async function bake(){
   const {plates,old}=await Passage.bake();
   const {plate,reports,actions}=writeBoat();
   return {plates:{far:plates.far,left:plates.left,right:plates.right,rush:plates.rush,ground:plates.ground,
     bank:old.bank,boat:plates.boat,newBank:writeBank(),newBoat:plate},reports,actions}
 }
 function player(canvas,data){
   const a=data.plates,b={...a,bank:a.newBank,boat:a.newBoat};
   return Passage.player(canvas,null,{views:[a,b],entries:[Passage.live,Passage.schedule(LongBoat.live)]})
 }
 return {player,bake,scale,writeBank,writeBoat,split,loss,choose}
})();
