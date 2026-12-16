// Concrete plans compete on the same sheet. Low-resolution rollouts are
// disposable. The next decision reads the ordered marks on the actual paper.
const Strategy=(()=>{
 const {groups,probes}=Cliff;
 const cols=76,rows=48,n=cols*rows;
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
 const empty=()=>new Float32Array(n);
 const styles=['墨块起势','随形兼用','勾线立骨'];
 const zoneId={left:0,crest:1,right:2,inside:3,foot:4};
 const pilots=new Map();
 function down(s){
   const ink=empty(),wet=empty(),max=empty(),block=s.scale*10;
   for(let y=0;y<s.H;y++)for(let x=0;x<s.W;x++){
     const j=Math.floor(y/block)*cols+Math.floor(x/block);
     const v=s.fixed[y*s.W+x];
     ink[j]+=v;
     if(v>max[j])max[j]=v
   }
   for(let j=0;j<n;j++)ink[j]=ink[j]/(block*block);
   for(let y=0;y<s.ny;y++)for(let x=0;x<s.nx;x++){
     const j=Math.floor(y*s.cell/block)*cols+Math.floor(x*s.cell/block),i=y*s.nx+x;
     const scale=(s.cell/block)**2;
     ink[j]+=(s.free[i]+s.bound[i])*scale;
     wet[j]+=(s.top[i]+s.damp[i]*.29)*scale
   }
   for(let j=0;j<n;j++)ink[j]=1-Math.exp(-ink[j]-.13*max[j]);
   return {ink,wet}
 }
 function proof(i,k){
   const id=i*2+k;
   if(!pilots.has(id)){
     const g=groups[i],s=Wash.paper(760,480,.5,5);
     for(const m of g.marks)s.lay(m,k+11);
     s.advance(5);
     const {ink,wet}=down(s),sparse=[];
     for(let j=0;j<n;j++)if(ink[j]>.004||wet[j]>.01)sparse.push([j,ink[j],wet[j]]);
     pilots.set(id,sparse)
   }
   return pilots.get(id)
 }
 function seedState(){return {ink:empty(),wet:empty(),used:0,zones:0,pens:0,blocks:0,lines:0,details:0,time:0,blur:0}}
 function charge(s,i,pause){
   const g=groups[i],mass=g.role==='mass',line=g.role==='line';
   const bit=1<<zoneId[g.zone];
   return {...s,used:s.used|1<<i,zones:s.zones|((mass||line)?bit:0),
     pens:s.pens+g.marks.length,blocks:s.blocks+Number(mass),lines:s.lines+Number(line),
     details:s.details+Number(!line&&!mass),time:s.time+Number(pause)}
 }
 function simulate(s,i,k,pause){
   const t=charge(s,i,pause),previous=s.wet;
   t.ink=s.ink.slice();t.wet=previous.slice();
   const fade=pause?0:.84;
   for(let j=0;j<n;j++)t.wet[j]*=fade;
   let softened=0,total=0;
   for(const [j,d,w] of proof(i,k)){
     const wet=sat(t.wet[j]),loss=d*wet*.48;
     softened+=loss;total+=d;
     t.ink[j]+=(1-t.ink[j])*(d-loss);
     t.wet[j]+=w;
     if(loss&&j>cols&&j<n-cols&&j%cols>0&&j%cols<cols-1)
       for(const a of [j-1,j+1,j-cols,j+cols])t.ink[a]+=(1-t.ink[a])*.25*loss
   }
   if(groups[i].role!=='mass')t.blur+=softened/(total||1);
   return t
 }
 function around(a,x,y,r){
   const u=Math.floor(x/10),v=Math.floor(y/10);
   let peak=0,total=0;
   for(let j=-r;j<=r;j++)for(let i=-r;i<=r;i++){
     const c=a[(v+j)*cols+u+i]||0;
     peak=Math.max(peak,c);total+=c
   }
   return [peak,total/(2*r+1)**2]
 }
 function observe(s){
   const a=s.ink;
   const edge=avg(probes.shape.map(([x,y])=>{
     const [peak,tone]=around(a,x,y,3);
     return sat(peak*1.51+tone*.65)
   }));
   const lit=avg(probes.light.map(([x,y])=>around(a,x,y,2)[1]));
   const shade=avg(probes.shade.map(([x,y])=>around(a,x,y,2)[1]));
   const planes=sat(1.38*shade+1.03*(shade-lit))*(1-.64*sat((lit-.34)*2));
   let white=0,flanks=0;
   for(const [x,y] of probes.white){
     const gap=1-sat(1.54*around(a,x,y,0)[1]);
     const left=around(a,x-37,y,2)[0],right=around(a,x+37,y,2)[0];
     flanks+=gap*sat(2.4*Math.min(left,right));white+=gap
   }
   const relevant=probes.white.length;
   return {edge,planes,white:white/relevant,waterfall:flanks/relevant,lit,shade}
 }
 function value(s,style,focus,balance){
   const {edge,planes,white,waterfall}=observe(s);
   const [e,p,f,w]=[[.37,.21,.3,.12],[.24,.48,.17,.11],[.24,.16,.43,.17]][focus];
   // A vacant sheet scores no white corridor unless both banks exist.
   const result=e*edge+p*planes*(style===2?.3:1)+f*waterfall+w*(white-1);
   if(style===null)return result;
   const main=s.blocks+s.lines;
   const zones=Object.values(zoneId).reduce((a,j)=>a+((s.zones>>j)&1),0);
   const opposite=style===0?s.lines:style===2?s.blocks:balance?Math.max(0,Math.abs(s.blocks-s.lines)-1)*.42:0;
   const logic=.062*zones+.049*Math.min(2,s.details)-.0062*s.pens-.008*s.time;
   const expression=style===2?.24*edge+.13*white:style===0?.23*planes:.085*edge+.072*planes;
   const target=style===0?.06:style===2?.94:.5;
   const mismatch=main>1&&(style!==1||balance)?Math.abs(s.lines/main-target):0;
   return result+logic+expression-(style===2?.29:.17)*opposite-.09*mismatch-.15*s.blur
 }
 function options(s,budget){
   const a=[];
   for(let i=0;i<groups.length;i++){
     if(s.used&(1<<i))continue;
     const g=groups[i];
     if(s.pens+g.marks.length>budget)continue;
     if(['accent','texture'].includes(g.role)&&!(s.zones&(1<<zoneId[g.zone])))continue;
     a.push(i)
   }
   return a
 }
 function decision(s,style,focus,budget,seed,balance){
   const evaluate=state=>value(state,style,focus,balance);
   const choices=options(s,budget);
   const stop=evaluate(s),list=[{id:'stop',score:stop}];
   const rollouts=6;
   for(const i of choices){
     const g=groups[i];
     const wet=proof(i,0).some(([j,d])=>d>.1&&s.wet[j]>.28);
     for(const pause of (wet&&g.role!=='mass'?[false,true]:[false])){
       const r=rng(hash([seed,s.used,i].join('/')));
       const trials=[];
       for(let t=0;t<rollouts;t++){
         let a=simulate(s,i,t%2,pause),q=evaluate(a);
         const now=q;
         for(let depth=0;depth<2;depth++){
           const next=options(a,budget);
           if(!next.length)break;
           let candidate=null,score=-Infinity;
           // Sample possible continuations, including the option to stop here.
           for(let j=0;j<Math.min(3,next.length);j++){
             const b=next.splice(Math.floor(r()*next.length),1)[0];
             const u=simulate(a,b,r()<.5?0:1,false),v=evaluate(u);
             if(v>score){candidate=u;score=v}
           }
           q=Math.max(q,score);a=candidate
         }
         trials.push(.43*now+.57*q)
       }
       const mean=avg(trials),risk=Math.sqrt(avg(trials.map(x=>(x-mean)**2)));
       list.push({i,id:g.id,pause,mean,risk,score:mean-.26*risk})
     }
   }
   list.sort((a,b)=>b.score-a.score);
   const best=list[0].score-stop>.009?list[0]:list.find(x=>x.id==='stop');
   return {best,list,stop,rollouts}
 }
 function* paint(style,focus=0,budget=27,seed=19,scale=1,balance=true){
   const s=Wash.paper(760,480,scale,5,seed);
   let state=seedState();
   const log=[],frames=[],water=[];
   let reason='';
   for(let tick=0;tick<groups.length;tick++){
     const d=decision(state,style,focus,budget,seed,balance),move=d.best;
     if(move.id==='stop'){
       reason=d.list.length<=1?'余量不足一组':'再添一组收益太小';
       log.push({...d,reason});break
     }
     const {i,pause}=move,g=groups[i];
     if(pause)s.dry();
     const before=observe(state);
     for(const m of g.marks){
       s.lay(m,1+(hash(seed+'|'+m.key)%97));
       s.advance(2)
     }
     s.advance(5);
     // The proxy's simulated ink is discarded here. An imperfect take stands.
     const next=charge(state,i,pause);
     state={...next,...down(s)};
     const after=observe(state);
     log.push({...d,name:g.name,role:g.role,zone:g.zone,pens:state.pens,before,after});
     frames.push(s.picture());water.push(s.picture('water'));
     yield {image:frames.at(-1),name:g.name,pens:state.pens,style}
   }
   return {style,focus,budget,seed,balance,frames,water,log,reason,metrics:observe(state),
     score:value(state,null,focus),pens:state.pens,blocks:state.blocks,lines:state.lines,stats:s.stats()}
 }
 function run(...args){
   const job=paint(...args);
   let frame=job.next();
   while(!frame.done)frame=job.next();
   return frame.value
 }
 return {run,paint,styles,groups,down,observe,proof}
})();
