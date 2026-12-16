const Reserve=(()=>{
 const el=id=>document.getElementById(id),canvas=el('view');
 const state={ready:false,playing:false,t:0,mode:2,stage:2,resources:null,player:null,last:null};
 const text=(id,s)=>{if(el(id).textContent!==s)el(id).textContent=s};
 const pct=v=>Math.round(v*100)+'%';
 function press(key,value){
   document.querySelectorAll('[data-'+key+']').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset[key])===value))
 }
 function paper(c){
   const g=c.getContext('2d');g.fillStyle='#f9f6eb';g.fillRect(0,0,c.width,c.height);
   return g
 }
 function inspect(){
   if(!state.ready)return;
   const id=el('area').value,range=el('inspect'),log=state.resources.log;
   range.max=log[id].length;
   const n=Number(range.value),m=log[id][n-1];
   text('pen','第 '+n+' / '+range.max+' 笔　'+m.group);
   const contrast=id==='boat'?'不留后笔时选「'+log.counter[n-1].action+'」。':'';
   const how=m.role==='finish'?'这一笔独立成形。':'后笔预计交叠程度 '+pct(m.overlap)+'。';
   text('choice',how+'此处纸面湿度估值 '+pct(m.wet)+'。选「'+m.action+'」，笔宽取原计划的 '+pct(m.width)+'，墨量系数 '+m.load.toFixed(2)+'。'+contrast);
   text('reason','控腕强度 '+m.control.toFixed(2)+'，相对行笔速度 '+m.pace.toFixed(2)+'。这笔还比较了'+m.choices.slice(1).map(x=>'「'+x.name+'」').join('、')+'。')
 }
 function compare(stage){
   state.stage=stage;press('stage',stage);
   if(!state.ready)return;
   const res=state.resources;
   [0,2,1].forEach((id,i)=>{
     const c=el('face'+i);paper(c).drawImage(res.photos[id][stage],0,0,c.width,c.height)
   });
   const [after,before]=res.metrics.map(row=>row[stage]);
   text('judge',[
     '先看背后那片灰。这里还要压上肩线、蓑衣和飞起的衣角。落底时就把几块灰分开，让衣褶有深浅可用。',
     '笠檐下留出一线脸，抬起的肘和肩之间留一小块天光。上臂转折稍慢，背后几笔可以顺风扫出。',
     '把准备补的笠沿、脸颊和衣褶叠到当前墨层上，按后笔的覆盖强度加权。后笔落处还可加深的余量，从中图的 '+pct(before.room)+' 增至右图的 '+pct(after.room)+'。这是纸面读数，未做观众辨认测试。',
     '看右图的蓑衣能否一绺一绺分开，再看中图厚实的肩背。撑篙的三段笔在两幅里都可以写足，到了手指处断开。'
   ][stage])
 }
 // Paired gestures use identical starting supplies and brush profiles.
 function sample(k){
   press('m',k);
   const c=el('sample'),g=paper(c);
   const [type,width,path,water]=[
     ['edge',9,[[36,86],[52,59],[77,36],[128,24],[190,23],[258,31],[281,57],[301,79]],.37],
     ['stone',34,[[21,35],[76,36],[121,30],[173,51],[213,62],[272,74],[303,74]],.26],
     ['blade',20,[[27,82],[73,60],[125,37],[171,30],[230,36],[303,72]],.39]
   ][k];
   const [kind,head,tail,peak,belly,dry,side]=Lessons.profiles[type];
   for(const fast of [false,true]){
     const pace=fast?1.42:.72;
     const mark={key:11289+k,kind,width,opacity:.78,path,water,tempo:pace,
       gesture:{head,tail,peak,belly,dry,side,control:fast?.08:.91,fling:fast?.96:0,pace,lean:.44,beat:.48}};
     const s=Wash.paper(340,100,2.5,4,19);
     s.lay(mark);s.advance(3);
     g.drawImage(s.picture('plate'),fast?823:12,0,775,230)
   }
   g.fillStyle='#d9d5c7';g.fillRect(805,24,2,182)
 }
 function ledger(){
   const old=state.mode===0,on=el('extend').checked,b=old?Journey.tiers[3].base:Passage.base;
   const n=on?(old?9:Passage.live.length):0;
   const at=old?Journey.tiers[3].shore-(on?0:9):Passage.shore-(on?0:Passage.live.filter(e=>['boat','rush'].includes(e.layer)).length);
   el('facts').innerHTML=[['全程',b+n],['提前画',b],['途中补',n],['水边一景',at]]
     .map(([label,v])=>'<div class="cell"><small>'+label+'</small><b>'+v+'<em>笔</em></b></div>').join('');
   text('budget',old?'上版沿途补芦叶与水痕。':'提前画好远山 257 笔、桥和对岸 259 笔、船与舟子 152 笔、夹道竹树和石径 356 笔、芦石 51 笔。'+(on?'沿途另写柳竹 14 笔、船和水影 26 笔、芦丛与岸边浅水 17 笔。':'沿途续笔已关闭。'))
 }
 let raf=0,last=0;
 function request(){if(state.ready&&!raf)raf=requestAnimationFrame(update)}
 function update(now){
   raf=0;if(!state.ready)return;
   if(state.playing){
     state.t=Math.min(1,state.t+Math.max(0,Math.min(90,now-last))/22000);last=now;
     if(state.t>=1)state.playing=false
   }
   const {t,mode,player,resources}=state;
   const s=state.last=player.draw(t,mode,el('extend').checked);
   el('pos').value=Math.round(t*1000);
   text('play',state.playing?'停一停':t>=1?'再走一遍':t>0?'接着走':'往水边走');
   text('event',!s.available?'只移动预画图层':s.waiting?'正逐笔补上跳过的部分':s.writing?'正在写 · '+s.writing:
     t===1?'已到水边':t<.023?'先看左上柳梢，再看右侧竹枝':'续笔随行程展开');
   text('status','途中已写 '+s.shown+' / '+s.available+' 笔　这帧新算 '+s.added+' 笔');
   text('runtime',state.source+' 已缓存续笔 '+player.stats.newMarks+' 笔。近舟缩图与续笔像素占 '+(player.stats.bytes/1048576).toFixed(1)+' MiB。');
   el('save').disabled=!!s.waiting;
   if(state.playing||s.waiting)request()
 }
 function seek(t){state.playing=false;state.t=sat(t);request()}
 function choose(k){state.mode=k;press('k',k);ledger();request()}
 function toggle(){
   if(!state.ready)return;
   if(state.t===1)state.t=0;
   state.playing=!state.playing;last=performance.now();request()
 }
 function archive(res){
   const encode=pic=>pic.toDataURL();
   const plates=d=>Object.fromEntries(Object.entries(d).map(([k,a])=>[k,{...a,pic:encode(a.pic)}]));
   return {...res,old:plates(res.old),plates:plates(res.plates),photos:res.photos.map(row=>row.map(encode))}
 }
 async function restore(data){
   const decode=async url=>{const img=new Image();img.src=url;await img.decode();return img};
   const jobs=[];
   for(const item of [...Object.values(data.plates),...Object.values(data.old)])
     jobs.push(decode(item.pic).then(pic=>{item.pic=pic}));
   for(const row of data.photos)row.forEach((s,i)=>jobs.push(decode(s).then(pic=>{row[i]=pic})));
   await Promise.all(jobs);return data
 }
 async function prepare(data){
   state.playing=false;state.ready=false;
   el('loading').hidden=false;el('play').disabled=el('bake').disabled=el('save').disabled=true;
   const start=performance.now();
   const resources=data?await restore(data):await Passage.bake((id,n,all)=>{
     text('message','正在画'+Journey.names[id]+'　'+n+' / '+all+' 笔');
     el('progress').max=all;el('progress').value=n
   });
   state.source=(data?'读取预画图层':'重算图层与选笔')+'用时 '+((performance.now()-start)/1000).toFixed(2)+' 秒。';
   state.resources=resources;state.player=Passage.player(canvas,resources);state.ready=true;
   el('loading').hidden=true;el('play').disabled=el('bake').disabled=false;
   compare(state.stage);inspect();ledger();request()
 }
 el('play').onclick=toggle;
 el('pos').oninput=e=>seek(e.target.value/1000);
 el('extend').onchange=()=>{ledger();request()};
 el('area').onchange=()=>{el('inspect').value=1;inspect()};
 el('inspect').oninput=inspect;
 for(const id of ['boat','far','ground','left','right','rush'])el('area').add(new Option(Journey.names[id],id));
 for(const [key,fn] of Object.entries({t:seek,k:choose,m:sample,stage:compare})){
   document.querySelectorAll('[data-'+key+']').forEach(b=>b.onclick=()=>fn(Number(b.dataset[key])))
 }
 el('save').onclick=()=>{
   const a=document.createElement('a');a.href=canvas.toDataURL();a.download='溪桥候渡.png';a.click()
 };
 el('top').onclick=()=>el('motion').scrollIntoView();
 el('bake').onclick=()=>{el('top').click();prepare(null).catch(fail)};
 function fail(e){
   el('loading').hidden=false;text('message','未能载入，展开下方笔数栏可重新计算。');
   el('bake').disabled=false;console.error(e)
 }
 const data=JSON.parse(el('baked').textContent);el('baked').remove();
 ledger();sample(0);
 const ready=prepare(data).catch(e=>{fail(e);throw e});
 return {ready,state,seek,choose,compare,sample,archive,restore}
})();
