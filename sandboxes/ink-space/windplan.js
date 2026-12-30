// A beat lasts four film frames. A choice starts at most one gesture.
// Already started gestures continue, including their release and recoil.
const WindPlan=(()=>{
 const names=['柳梢','芦苇','桥影'];
 // The tip of a rebounding stem crosses its neutral position.
 const level=[0,.34,.7,1,-.23];
 const hold={id:'hold',label:'不添新笔',g:-1,steps:[]};
 const options=[hold];
 for(let g=0;g<3;g++){
   for(const [name,steps] of [['轻动',[1,1,0]],['带过',[1,2,2,1,0]],['掠过',[2,3,2,1,0]],['回锋',[1,2,3,3,2,1,4,0]]]){
     options.push({id:g+'-'+name,label:names[g]+' · '+name,g,steps})
   }
 }
 const idle=()=>({pose:[0,0,0],tail:[[],[],[]],rest:[0,0,0]});
 // Compare the actual ink on a small proof. An offscreen leaf is cheap
 // to ignore. A sharp change deserves more caution than a faint one.
 function measure(bg,gust){
   const proof=surf(225,125),c=proof.getContext('2d',{willReadFrequently:true});
   c.scale(.25,.25);
   return names.map((_,g)=>{
     const images=level.map((_,k)=>{
       c.drawImage(bg,0,0,900,500);
       if(g===2)gust.reflection(c,k);
       else gust.draw(c,g===0?k:0,g===1?k:0);
       return c.getImageData(0,0,225,125).data
     });
     const diff=images.map(a=>images.map(b=>{
       let s=0;
       for(let i=1;i<a.length;i+=4)s+=Math.abs(a[i]-b[i]);
       return s
     }));
     const max=Math.max(1,...diff.flat());
     return {max,delta:diff.map(row=>row.map(n=>Math.sqrt(n/max)))}
   })
 }
 const lengths=[0,5,2];
 function wind(t,g){
   const z=(t-lengths[g]+72)%72;
   const pulse=(at,w)=>Math.max(0,1-Math.abs(z-at)/w);
   return Math.max(1.47*pulse(9,6.8),1.34*pulse(31,7.7),1.06*pulse(55,6.3))
 }
 function targets(t,shift,power){
   return [0,1,2].map(g=>sat(wind(t+shift,g)*power))
 }
 function eligible(state,m){
   return m.g===-1||(!state.tail[m.g].length&&!state.rest[m.g])
 }
 function advance(state,m){
   if(!eligible(state,m))throw Error('Overlapping local drawings');
   const tail=state.tail.slice(),pose=[0,0,0],rest=[0,0,0];
   for(let g=0;g<3;g++){
     const q=m.g===g?m.steps:state.tail[g];
     pose[g]=q[0]||0;tail[g]=q.length?q.slice(1):q;
     rest[g]=q.length===1?2:Math.max(0,state.rest[g]-1)
   }
   return {pose,tail,rest}
 }
 function utility(s,b,world,config,metric,total,discount){
   let read=0,load=0,change=0,active=0;
   const weights=config.focus==='bird'?[1,.85,.73]:[1,.99,1.15];
   for(let g=0;g<3;g++){
     const i=b.pose[g],a=level[i],v=world.visibility[g];
     if(!i&&!s.pose[g])continue;
     const d=metric[g].delta[s.pose[g]][i];
     const size=metric[g].weight;
     // Improvement on doing nothing, measured against this gust's direction
     // and delay. Multiple clear marks saying the same thing compete.
     read+=v*weights[g]*a*(2*world.need[g]-a);
     change+=d*(.08+.065*size)+.024*(i!==s.pose[g]);
     load+=v*size*(.52*Math.abs(a)+.64*d);
     if(i)active++
   }
   const penalty=config.focus==='bird'?1.47:.35;
   const windRead=read*(config.focus==='bird'?.93:1.3);
   const attention=penalty*world.attention*load, overlap=.13*load*load+.095*Math.max(0,active-1);
   total[0]+=discount*windRead;
   total[1]-=discount*attention;
   total[2]-=discount*overlap;
   total[3]-=discount*change;
   return windRead-attention-overlap-change
 }
 function choose(s,t,config,metric,forecast,limit=Infinity){
   const H=config.depth,roots=options.filter(m=>eligible(s,m)&&m.steps.length<=limit);
   // Keep the components of the actual samples, including later choices.
   const totals=new Map(roots.map(m=>[m.id,[0,0,0,0,0]]));
   // Every first action faces exactly the same wind errors, possible
   // release times and proposals. The trial state never writes to live ink.
   const result=InkSearch.compare(roots,{seed:'wind/'+config.seed+'/'+t,trials:H===1?1:24,risk:.23,margin:.036,keep:'hold'},
     r=>{
       const shift=(r()-.5)*1.56,power=.8+.4*r(),intent=r();
       return Array.from({length:H},(_,j)=>{
         const {attention,zoom}=forecast(j,intent);
         return {need:targets(t+j,j?shift:0,j?power:1),attention,
           visibility:[1-.49*zoom,1-.88*zoom,1],order:r(),pace:r()}
       })
     },
     (root,future)=>{
       const total=totals.get(root.id);
       let q=s,score=0,discount=1;
       for(let j=0;j<H;j++){
         const f=future[j];
         let m=root;
         if(j){
           // Cheap continuation policy. Sample an order and a pace, then
           // let the most exposed uncommitted part compete with silence.
           m=hold;let peak=.32+.32*f.pace;
           for(let i=0;i<3;i++){
             const g=(i+Math.floor(f.order*3))%3;
             const demand=f.need[g]*f.visibility[g]-.53*f.attention;
             const kind=demand<.6?0:f.pace<.4?1:2;
             const a=options[1+4*g+kind];
             if(demand>peak&&eligible(q,a)&&a.steps.length<=limit-j){m=a;peak=demand}
           }
         }
         const b=advance(q,m);
         score+=discount*utility(q,b,f,config,metric,total,discount);
         discount*=.87;q=b
       }
       // Reserve space for the return to rest just beyond the horizon.
       const tail=H>1?.026*q.tail.reduce((n,row)=>n+row.length,0):0;
       total[4]-=tail;score-=tail;
       return score
     });
   for(const m of result.list)
     m.parts=totals.get(m.id).map(v=>v/result.trials).concat(-.23*m.risk);
   const next=advance(s,result.best);
   return {next,beat:t,best:result.best,list:result.list,pose:next.pose,trials:result.trials}
 }
 function calibrate(raw){
   const top=Math.max(1,...raw.map(x=>x.max));
   return raw.map(x=>({...x,weight:.44+.56*Math.sqrt(x.max/top)}))
 }
 return {names,hold,options,measure,calibrate,idle,choose,advance,wind}
})();
