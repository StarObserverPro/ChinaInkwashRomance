// One environment, two readings. The region order fixes the scaffold only.
// Texts suggest alternatives. All numerical thresholds are study assumptions.
const Intent=(()=>{
 const catalog={
   rain:{title:'烟雨江南',bank:RainBank,focus:['boat','bridge'],subjects:['舟过雨中','桥连两岸'],
     regions:{
       far:['远山',['湿笔铺岚','重分远近','雨中山纹','天际归鸟'],['rain','rank'],'让远山隔着雨气相接，留住两山之间的气口。'],
       bank:['岸柳',['岸脚与柳干','垂柳接岸','柳丝与远屋','树根与檐角'],['bank','near','stop'],'接住桥脚，留出岸线的断处。'],
       bridge:['石桥',['跨岸留孔','桥面与水痕','短栏分节','桥堍提墨'],['span','wet','beside'],'两岸要接得上，桥洞下仍能过水。'],
       boat:['小舟',['船舷与篙','舟人与水脚','篷骨波纹','笠沿与船头'],['water','stop'],'船要浮在水上，篙和人的方向要读得出。']
     }},
   peak:{title:'白云出岫',bank:PeakBank,focus:['peak','seat'],subjects:['山为主','亭中人看山'],
     regions:{
       far:['远岫',['留出云带','远近相叠','坡脚断续','云下点景'],['veil','rain'],'峰脚与远山之间留出一层云。'],
       peak:['主山',['山肩与大面','皴分转折','背阴短皴','亮坡深树'],['face','veil','near'],'峰肩分向背，山腰收进云里。'],
       ledge:['松石',['托住亭基','松石分层','石纹与枝','松石醒笔'],['near','stop'],'台地托亭，松石给亭内留出视线。'],
       seat:['亭中人',['屋顶与柱','头背与坐姿','亭柱与栏饰','衣褶与檐角'],['seat','beside','rank'],'坐姿朝向山峰，头前的空隙不能被栏柱截断。']
     }}
 };
 const variants=[
   ['取大势',1],['补结构',3],['少笔点醒',9],['结构后点醒',11],['分层细写',7],['细写再提',15]
 ];
 const masks=mask=>[0,1,2,3].filter(i=>mask&(1<<i));
 const sum=a=>a.reduce((x,y)=>x+y,0),avg=a=>sum(a)/a.length, sq=x=>x*x;
 const meanRisk=a=>{
   const mean=avg(a),sd=Math.sqrt(avg(a.map(v=>sq(v-mean))));
   return {mean,sd,value:mean-.32*sd}
 };
 // Expected purpose of a passage, not measurements of recognition by readers.
 // Structure, small repetition, local accent, strength of the core impression.
 function purpose(key,c){
   const main=c.focus===key;
   if(key==='far')return [.54,.04,.09,.86];
   if(key==='bank')return [.85,.18,.2,c.focus==='bridge'?.92:.80];
   if(key==='ledge')return [.56,.13,.15,c.focus==='seat'?.75:.62];
   if(key==='seat')return main?[1,.03,1,1]:[.82,.02,.11,.53];
   if(key==='peak')return main?[1,.97,c.sun?.98:.78,1]:[.25,.04,c.sun?.35:.10,.48];
   if(key==='bridge')return main?[1,.91,.95,1]:[.48,.04,.16,.59];
   return main?[1,.8,1,1]:[.36,.08,.12,.52]
 }
 function offers(key,c){
   const bank=catalog[c.scene].bank[key],out=[];
   let [structure,detail,accent,tone]=purpose(key,c);
   if(c.economy){
     detail*=.16;
     if(key!=='seat')structure*=key===c.focus?.64:.6;
     if(key===c.focus)accent=1
   }
   // A stroke can cluster with its neighbours. The support below is paper
   // spacing for a repeated motif, not a lower bound on a visible line.
   const spacing={bridge:12,seat:7,boat:7,peak:9,bank:8,ledge:8,far:6}[key]*c.cm*10/900;
   for(const [name,mask] of variants){
     if(key==='seat'&&!(mask&2))continue; // the sitter belongs to both pictures
     const groups=masks(mask);
     const pens=sum(groups.map(i=>bank[i].length));
     const fine=Number(!!(mask&4)),dot=Number(!!(mask&8)),shape=Number(!!(mask&2));
     const fits=!fine||spacing>=2.05;
     const salience=tone*(.37+.19*shape+.24*dot+.2*fine);
     out.push({key,name,groups,pens,fits,spacing,salience,tone,shape,fine,dot,structure,detail,accent})
   }
   return out
 }
 // Independent plans compete under identical simulated uncertainty. The
 // simulation is semantic, not a comparison with a fully rendered target.
 function score(parts,c,trial){
   const main=parts.find(v=>v.key===c.focus);
   let q=0;
   for(let i=0;i<parts.length;i++){
     const a=parts[i],{key,shape,fine,dot}=a;
     const v=trial[i],emphasis=a===main;
     const resolution=sat((a.spacing-.96)/1.9);
     const form=sat(.12+.74*shape+.21*dot+.16*fine+v*.08);
     const pattern=fine*resolution*(.93+v*.09);
     const point=sat(.05+.84*dot+.13*fine+v*.09);
     q-=(emphasis?1.65:1)*(.92*sq(a.structure-form)+.82*sq(a.detail-pattern)+.69*sq(a.accent-point));
     if(!emphasis)q-=2.1*sq(Math.max(0,a.salience+.055-main.salience));
     if(key==='seat')q-=fine*(emphasis?.68:.22); // extra bars compete with the head
     if(key==='far'&&c.scene==='rain')q-=.22*fine;
     q-=.006*a.pens
   }
   const [far,slope,third,last]=parts;
   // The span needs banks, the seat needs a high destination for the gaze.
   if(c.scene==='rain')q+=.14*slope.shape*(.5+.5*third.shape)-.13*(third.fine+last.fine>1);
   else q+=.12*last.shape-.18*third.fine*last.dot-.09*far.fine*slope.fine;
   return q
 }
 function plan(c){
   const keys=Object.keys(catalog[c.scene].regions),seed=hash([c.scene,c.seed,'page']);
   const sets=keys.map(k=>offers(k,c)),r=rng(seed);
   const legal=sets.map(a=>a.filter(t=>t.fits));
   const trials=Array.from({length:12},()=>keys.map(()=>2*r()-1));
   const tried=new Map();
   const test=path=>{
     const id=path.map(a=>a.groups.join('')).join('/');
     if(tried.has(id))return;
     if(sum(path.map(a=>a.pens))>c.budget)return;
     tried.set(id,{path,...meanRisk(trials.map(t=>score(path,c,t)))})
   };
   test(legal.map(a=>a[0]));
   for(let i=0;i<384;i++)test(legal.map(a=>a[Math.floor(r()*a.length)]));
   const rank=()=>Array.from(tried.values()).sort((a,b)=>b.value-a.value);
   const first=rank()[0];
   if(!first)throw RangeError('笔数放不下这张试题的基本关系');
   // Compare one-region changes explicitly even if a draw missed one.
   for(let i=0;i<keys.length;i++)for(const z of legal[i])test(first.path.map((a,k)=>k===i?z:a));
   const ordered=rank(),best=ordered[0];
   const parts=best.path.map((a,i)=>{
     const alt=ordered.find(z=>z.path[i]!==a);
     return {...a,other:alt?.path[i].name,excluded:sets[i].filter(x=>!x.fits).map(x=>x.name)}
   });
   return {parts,tried:tried.size,draws:384,trials:trials.length,seed,score:best.value,sd:best.sd}
 }
 // Sample a corridor on the real sheet before every mark. Geometry is
 // available to the planner. The brush only receives an action via Hand.
 function probe(s,m){
   let wet=0,tone=0,dark=0,n=0;
   const p=m.path;
   for(let k=1;k<p.length;k++){
     const [x0,y0]=p[k-1],[x1,y1]=p[k],dx=x1-x0,dy=y1-y0;
     const l=Math.hypot(dx,dy)||1,steps=Math.ceil(l/5);
     for(let i=0;i<steps;i++)for(const f of [-.22,0,.22]){
       const x=Math.floor(x0+dx*(i+.5)/steps-f*m.width*dy/l);
       const y=Math.floor(y0+dy*(i+.5)/steps+f*m.width*dx/l);
       if(x<0||x>=s.w||y<0||y>=s.h)continue;
       const j=Math.floor(y/s.cell)*s.nx+Math.floor(x/s.cell);
       const a=1-Math.exp(-s.fixed[y*s.W+x]-s.bound[j]-s.free[j]);
       wet+=sat(s.top[j]+s.damp[j]*.32);tone+=a;dark+=Number(a>.61);n++
     }
   }
   return {wet:wet/(n||1),tone:tone/(n||1),dark:dark/(n||1)}
 }
 const modes={
   wash:['润笔接染',.93,.97,.12],quiet:['淡墨带过',.51,.70,.45],
   spare:['少水收锋',.33,.92,.74],lift:['略提浓墨',.35,1.19,.85],
   pause:['稍候再提',.31,1.11,.84],rest:['留在此处',0,0,0]
 };
 function decide(c,a,g,m,before,idx){
   const {key}=a,main=c.focus===key,washy=m.kind==='wash',spot=g===3;
   const structure=g<2,fine=g===2;
   const onFig=key==='seat'&&(g===1||spot&&idx<3);
   const x=avg(m.path.map(p=>p[0]));
   const slope=key==='peak',tree=slope&&spot;
   const light=slope&&c.sun&&!tree?(x<313?.76:1.06):1;
   const tone=onFig&&main?1:tree&&c.sun?Math.max(a.tone,.79):a.tone;
   const base=sat(m.opacity*tone*light);
   const dryGoal=key==='bridge'||key==='boat'||onFig;
   const crisp=washy?.13:key==='far'?.29:main||tree?.84:dryGoal?.62:.52;
   const avoidCrowd=!main&&key!=='far'&&key!=='bank'&&key!=='ledge';
   const want=sat(base*(main&&spot?1.15:avoidCrowd?.86:.98)*(1-.28*before.dark));
   const r=rng(hash([c.seed,m.key,'contact']));
   const samples=Array.from({length:12},()=>[r()*2-1,r()*2-1]);
   const candidates=[];
   for(const [id,[name,water,strength,definition]] of Object.entries(modes)){
     if(id==='rest'&&structure)continue;
     if(id==='pause'&&(before.wet<.22||washy))continue;
     if(id==='wash'&&!washy&&m.width<8)continue;
     if(washy&&id!=='wash'&&id!=='quiet'&&id!=='rest')continue;
     const w=id==='wash'?m.water??water:water;
     const density=sat(m.opacity*strength*light*(main?1:Math.sqrt(tone)));
     const estimates=samples.map(([uncertain,reach])=>{
       const wet=sat(before.wet*(1+.23*uncertain))*(id==='pause'?.30:1);
       const bleed=sat(wet*w*(.91+.24*reach));
       const edge=sat(definition*(1-.55*bleed)+.04*uncertain);
       const deposit=sat(density*(1-.32*bleed+.09*reach));
       const contrast=(1-before.tone)*deposit;
       if(id==='rest')return -.42*sq((1-before.tone)*want)-.09*(main?1:.6)*(1-before.dark);
       const target=(1-before.tone)*want;
       const surplus=sq(Math.max(0,contrast-target));
       let q=-1.95*sq(target-contrast)-.39*sq(crisp-edge)-.53*surplus;
       if(washy)q-=.21*sq(1-w);
       if(dryGoal&&!washy)q-=.12*sq(.32-w);
       if(id==='pause')q-=.021;
       if(main&&!washy&&m.width<=10)q-=1.3*sq(bleed);
       if(id==='lift'&&!spot)q-=.011;
       if(!structure)q-=.021+.085*before.dark+(fine?.008:0);
       return q
     });
     candidates.push({id,name,water:w,density,...meanRisk(estimates)})
   }
   candidates.sort((a,b)=>b.value-a.value);
   return candidates
 }
 // Independent readback, never a target for the planner. A failed check
 // should prompt review, not make the brush chase these fixed pixels.
 function readback(scene,image){
   const ctx=image.getContext('2d');
   const darkness=points=>avg(points.map(([x,y])=>{
     const rgba=ctx.getImageData(x-6,y-6,13,13).data;
     let acc=0;
     for(let i=0;i<rgba.length;i+=4)acc+=(249-rgba[i])/235;
     return sat(acc/169)
   }));
   if(scene==='rain')return {
     opening:darkness([[442,255]]),ends:darkness([[338,264],[508,260]]),
     crown:darkness([[431,215]]),boatman:darkness([[605,341],[604,356]])
   };
   return {
     light:darkness([[328,70],[241,200]]),shade:darkness([[347,87],[364,116],[416,151]]),
     trees:darkness([[229,130],[244,132]]),sitter:darkness([[619,310],[608,338],[628,330]]),
     window:darkness([[645,314],[610,306]])
   }
 }
 function* write(c){
   const cfg=catalog[c.scene],layout=plan(c);
   const s=Wash.paper(900,500,1,4,19),decisions=[],panels=[];
   let pens=0;
   for(const a of layout.parts){
     const key=a.key,bank=cfg.bank[key],opening=pens;
     if(key==='bridge'&&c.dry)s.dry();
     const log=[];
     for(const g of a.groups){
       for(const [idx,m] of bank[g].entries()){
         const before=probe(s,m),options=decide(c,a,g,m,before,idx);
         const d=options[0];
         let entry=before;
         if(d.id==='pause'){s.advance(12);entry=probe(s,m)}
         if(d.id!=='rest'){
           s.lay(m,1,{water:d.water,density:d.density});pens++
         }
         const after=probe(s,m);
         const row={key,group:g,mark:m.key,kind:m.kind,at:m.path[0],end:m.path.at(-1),before,entry,after,options,
           number:d.id==='rest'?null:pens};
         log.push(row);decisions.push(row)
       }
       s.advance(2);
       yield {key,g,pens}
     }
     if(key===layout.parts.at(-1).key)s.advance(5);
     panels.push({key,added:pens-opening,pens,log,image:s.picture()})
   }
   return {c,layout,panels,pens,decisions,ledger:s.stats(),observed:readback(c.scene,panels.at(-1).image)}
 }
 function run(c){
   const it=write(c);let a=it.next();while(!a.done)a=it.next();return a.value
 }
 return {catalog,plan,write,run,probe,decide,modes}
})();
