// Before touching the real sheet, compare stochastic trials of the current
// move and of the next marks that would occupy the same patch of paper.
const ReservePlan=(()=>{
 const trials=64;
 const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
 const tone=d=>1-Math.exp(-d);
 const sq=x=>x*x;
 function arc(p){
   const a=[0];
   for(let i=1;i<p.length;i++)a.push(a[i-1]+Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1]));
   return a
 }
 function point(path,a,s,v){
   const d=a.at(-1)*s;
   let k=1;
   while(k+1<a.length&&a[k]<d)k++;
   const span=Math.max(.001,a[k]-a[k-1]),f=(d-a[k-1])/span;
   const [x,y]=path[k-1],[u,w]=path[k];
   return [mix(x,u,f)-(w-y)*v/span,mix(y,w,f)+(u-x)*v/span]
 }
 // The support is deliberately wider than a hairline. The actual hand will
 // not follow a prescribed path exactly. No motor commands are run here.
 function envelope(groups,extra){
   const field=new Float32Array(900*500);
   function stamp(m,sign){
     const path=m.path,ts=arc(path),r=Math.max(1.35,.39*m.width+.84);
     const n=Math.max(1,Math.ceil(ts.at(-1)/Math.min(3,r)));
     const weight=sign*m.opacity*(m.kind==='wash'?.45:1.23)/Math.max(1,r*n/Math.max(1,ts.at(-1)));
     for(let j=0;j<n;j++){
       const [u,v]=point(path,ts,(j+.5)/n,0);
       for(let y=Math.max(0,Math.ceil(v-r));y<500&&y<=v+r;y++){
         for(let x=Math.max(0,Math.ceil(u-r));x<900&&x<=u+r;x++){
           const f=1-(sq(x-u)+sq(y-v))/(r*r);
           if(f>0)field[y*900+x]+=weight*f
         }
       }
     }
   }
   for(const g of [...groups,...extra])for(const m of g.marks)stamp(m,1);
   return {remove:m=>stamp(m,-1),at:(x,y)=>Math.max(0,field[y*900+x]||0)}
 }
 // Control and pace affect the wrist before the hairs make contact. Tempo
 // also sets the dwell available to feed the advancing contact line.
 function expression(m){
   const g=m.gesture;
   const steady=g.control??(m.kind==='dry'?.18:m.kind==='wash'?.27:m.width<=3?.76:.48);
   const pace=g.pace??(m.kind==='dry'?1.21:m.kind==='wash'?1.05:1.13-.42*steady);
   const fling=sat((pace-1)*2.4)*(1-steady);
   return {...m,tempo:clamp(pace,.65,1.46),
     gesture:{...g,control:steady,pace,fling}}
 }
 function options(m,role,allowWait){
   const base=role==='base',strong=role==='finish';
   // Width, pigment load, free water multiplier and optional drying ticks.
   const rows=[
     ['铺足',base?1.16:1.07,base?1.65:1.12,1,0],
     ['原笔',1,1,1,0],
     ['让锋',.84,.89,.9,0],
     ['薄写',.94,base?.62:.74,1,0],
     ['收窄留隙',.74,base?.46:.67,.78,0]
   ];
   if(allowWait&&m.gesture.control>.46)rows.push(['待收再勾',.91,1,.85,7]);
   if(strong)return rows.slice(0,2);
   return rows
 }
 function pick(sheet,offset,env,g,source,preview,allowWait){
   const m=expression(source),path=m.path,a=arc(path),r=rng(hash('space|'+m.key));
   env.remove(source);
   const role=g.role||(m.kind==='wash'?'wash':m.width<3?'detail':'form');
   const plan=options(m,role,allowWait),totals=plan.map(()=>[0,0]);
   const subject=!!g.subject,accent=role==='finish',base=role==='base';
   const useFuture=preview&&!accent;
   const water=m.water??.4,rate=m.kind==='wash'?.78:1.87;
   const desired=base?1.55:accent?1.12:1;
   const q=sheet.W/sheet.w,pitch=Math.round(q*4);
   let overlap=0,moisture=0;
   for(let j=0;j<trials;j++){
     const s=(j+r())/trials,lateral=(r()+r()-1)*.63;
     const [u,v]=point(path,a,s,lateral*m.width+(r()-.5)*1.45);
     const x=clamp(Math.round(u),0,899),y=clamp(Math.round(v),0,499);
     const i=clamp(Math.floor((u-offset[0])*q),0,sheet.W-1);
     const k=clamp(Math.floor((v-offset[1])*q),0,sheet.H-1);
     const idx=Math.floor(k/pitch)*sheet.nx+Math.floor(i/pitch);
     const wet=sat(sheet.top[idx]*1.1+.6*sheet.damp[idx]);
     const before=sheet.fixed[k*sheet.W+i]+sheet.free[idx]+sheet.bound[idx];
     const headroom=Math.exp(-before);
     const next=env.at(x,y)*(.54+r()*.97);
     const later=useFuture?tone(next):0;
     const load=rate*m.opacity*(.76+r()*.48);
     const goal=tone(load*desired*Math.exp(-sq(lateral)*5));
     overlap+=tone(next);moisture+=wet;
     for(let h=0;h<plan.length;h++){
       const [,w,d,b,ticks]=plan[h],damp=wet*(ticks?.24:1);
       const spread=1+.19*damp*b*water;
       const ink=tone(load*d*Math.exp(-5*sq(lateral/(w*spread))));
       // Loss of contrast for later marks: white available before the
       // current stroke, times opacity now, times opacity needed later.
       const lost=headroom*ink*later;
       const priority=base?(g.subject==='man'?3.9:1.25):
         subject?(role==='detail'?.63:g.subject==='man'?1.22:.72):.42;
       const smear=damp*water*m.gesture.control;
       const cost=sq(goal-ink)+priority*sq(lost)+.18*sq(ink*(1-headroom))
         +.009*sq(1-w)+.012*sq(1-d)+.002*(ticks>0)+.42*sq(smear*b);
       totals[h][0]+=cost;totals[h][1]+=cost*cost
     }
   }
   const choices=totals.map(([sum,sumSq],i)=>{
     const mean=sum/trials,sd=Math.sqrt(Math.max(0,sumSq/trials-mean*mean));
     return {i,score:mean+.23*sd,name:plan[i][0]}
   }).sort((a,b)=>a.score-b.score);
   const [action,width,density,moist,wait]=plan[choices[0].i];
   const careful=wait>0||action==='让锋'&&m.gesture.control>.53;
   const free=action==='薄写'&&m.kind==='dry';
   const pace=m.gesture.pace*(careful?.91:free?1.11:1);
   const control=careful?mix(m.gesture.control,1,.28):free?m.gesture.control*.74:m.gesture.control;
   const mark={...m,width:m.width*width,opacity:sat(m.opacity*density),water:sat(water*moist),
     gesture:{...m.gesture,pace,control},tempo:pace};
   return {mark,wait,record:{key:m.key,group:g.name,role,action,overlap:overlap/trials,
     wet:moisture/trials,width,load:density,wait,choices,control,pace}}
 }
 return {envelope,pick,expression,trials}
})();
