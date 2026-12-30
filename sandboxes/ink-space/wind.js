const Wind=(()=>{
 const $=id=>document.getElementById(id),canvas=$('picture');
 const state={mode:'bird',depth:8,seed:19,pond:null,t:0,running:false};
 const cache=new Map(),seconds=()=>performance.now()/1000;
 const modes=[...document.querySelectorAll('[data-mode]')];
 const plans=[...document.querySelectorAll('[data-depth]')];
 const player=()=>state.mode==='play';
 let start=0,task=0,held=null,epoch=0,last=null,hiddenAt=null,ready=false;
 let film=null,live=null;
 function request(){if(!task)task=requestAnimationFrame(update)}
 function plan(mode=state.mode,depth=state.depth,seed=state.seed){
   const key=mode+'/'+depth+'/'+seed;
   if(!cache.has(key))cache.set(key,Acting.film({focus:mode,depth,seed},state.pond.metric));
   return cache.get(key)
 }
 function select(mode,reset=false){
   if(!ready)return;
   const from=player();
   held=null;last=null;state.mode=mode;
   for(const b of modes)b.setAttribute('aria-pressed',mode===b.dataset.mode);
   for(const b of plans)b.setAttribute('aria-pressed',state.depth===+b.dataset.depth);
   $('film').hidden=$('tracks').hidden=$('policy').hidden=$('next').hidden=player();
   $('game').hidden=!player();canvas.classList.toggle('touch',player());
   if(player()){
     state.running=false;epoch=seconds();$('lens').value=32;
     live=Acting.player({seed:state.seed,depth:8,focus:'bird'},state.pond.metric)
   }else{
     film=plan();
     if(from||reset)state.t=0;
     start=seconds()-state.t
   }
   request()
 }
 function jump(frame){
   if(!ready||player())return;
   state.running=false;state.t=Math.min(287,Math.max(0,frame))/24;request()
 }
 function toggle(){
   if(!ready||player())return;
   if(state.t>=287/24)state.t=0;
   state.running=!state.running;start=seconds()-state.t;request()
 }
 function chart(q){
   const c=$('chart').getContext('2d');
   c.clearRect(0,0,1800,204);
   film.trace.forEach(({pose,beat},i)=>{
     const K=film.read((beat*4+2)/24).k;
     const bird=[.04,.2,.32,.47,.63,.9,1,1,.95,.78,.56,.32][K];
     [bird,...[0,2,1].map(g=>[.04,.34,.61,.95,.29][pose[g]])].forEach((v,j)=>{
       c.fillStyle=j===0?'#954631':'#24574e';
       c.globalAlpha=.063+.91*v;
       c.fillRect(i*25,51*j+4,23,41)
     })
   });
   c.globalAlpha=1;c.strokeStyle='#ad442d';c.lineWidth=4;
   c.strokeRect(q.d.beat*25+1,2,24,199)
 }
 function why({beat,best,list}){
   const alt=best.g<0?list.find(a=>a.g>=0):best;
   const hold=list.find(a=>a.id==='hold');
   const target=$('why');
   $('hops').hidden=player();
   if(!player()){
     const moves=film.trace.filter(a=>a.best.g>=0);
     const bind=(id,x)=>{
       $(id).disabled=!x;
       $(id).onclick=x?()=>jump(x.beat*4):null
     };
     bind('prev',moves.filter(x=>x.beat<beat).at(-1));
     bind('after',moves.find(x=>x.beat>beat))
   }
   if(!alt){
     target.textContent='这一拍没有能起笔并收住的空当。';
     return
   }
   const delta=alt.score-hold.score;
   const result=best.g>=0?'采用这组动作。':delta>0?'领先很小，沿用原稿。':'这一拍先不添笔。';
   const fmt=x=>(x>0?'+':'')+x.toFixed(3);
   target.textContent=alt.label+'　相对「不添新笔」合计 '+fmt(delta)+'，'+result;
   target.appendChild(document.createElement('br'));
   const labels=['交代风势','避让白鹭','画面疏密','换稿','收势','波动'];
   alt.parts.forEach((v,i)=>{
     const item=document.createElement('span');
     item.textContent=labels[i]+' '+fmt(v-hold.parts[i]);
     target.appendChild(item)
   })
 }
 function explain(q){
   if(q.d===last)return;
   last=q.d;
   if(!player())chart(q);
   why(q.d);
   const {beat,best,list,pose}=q.d;
   const active=WindPlan.names.filter((_,i)=>pose[i]).join('、');
   $('caption').textContent='第 '+(beat+1)+' 拍　'+(best.g>=0?best.label:active?'不添新笔，'+active+'接着走':'不添新笔');
   $('stats').textContent='局号 '+state.seed+'　'+list.length+' 个候选 · '+(list.length*q.d.trials)+' 次试演';
   const text=best.g<0?'这一拍沿用已选的安排。':'新起的这一组用 '+best.steps.length+' 拍收回，收势前不换成另一套动作。';
   $('read').textContent=text+(player()?' 交互中只根据已收到的输入推演接下来八拍。':
      ' 此段白鹭蓄势 '+q.timing.best.wait+' 格，喙尖在水面停 '+q.timing.best.hold+' 格。');
   $('rank').replaceChildren(...list.map(a=>{
     const row=document.createElement('tr');if(a.id===best.id)row.className='chosen';
     for(const v of [a.label,a.mean.toFixed(3),a.risk.toFixed(3),a.score.toFixed(3)]){
       const cell=document.createElement('td');cell.textContent=v;row.appendChild(cell)
     }
     return row
   }))
 }
 function update(){
   task=0;if(!ready||document.hidden)return;
   const t=seconds();
   if(!player()&&state.running){
     state.t=Math.min(287/24,t-start);if(state.t>=287/24)state.running=false
   }
   const q=state.q=player()?live.read(t-epoch):film.read(state.t);
   const old=state.shown;
   // An idle hold should incur no draw call, even in interactive mode.
   const movingWater=q.splashes.some(a=>a>=0&&a<3.4)||q.fish.some(a=>a>=0&&a<2.5);
   const changed=!old||q.d.pose.some((v,g)=>v!==old.d.pose[g]);
   if(changed||old.k!==q.k||old.zoom!==q.zoom||old.near!==q.near||movingWater||state.wet)
     state.pond.render(canvas,q);
   state.wet=movingWater;state.shown=q;
   if(!player()){
     $('run').textContent=state.running?'暂停':state.t>=287/24?'重看':'播放';
     $('pos').value=q.frame;$('ind').textContent=(q.frame+1)+' / 288';
     $('hint').textContent=(state.mode==='bird'?'观鹭':'看风')+'　'+Acting.name(q.k)+'　·　'+
        (q.frame<86?'留意柳梢先动，风怎样走到桥下。':q.frame<164?'这一阵风恰好赶上白鹭出击，切换主次看看。':'白鹭已收势，再看两岸和水面。')
   }else{
     $('press').textContent=q.ready?'松手出喙':q.state==='strike'?'点水中':q.state==='return'?'收势':'按住蓄势';
     $('press').classList.toggle('on',!!q.ready);
     $('status').textContent=Acting.name(q.k)+' · 已点水 '+q.serial+' 次';
     $('hint').textContent=q.ready?'白鹭可以一直等，松手才会出喙。':q.state==='strike'?'看掉下的飞沫，和继续散开的水纹。':'按住画面或空格，按钮转红后松手点水。提前松手可以收势。'
   }
   explain(q);
   if(player()||state.running)request()
 }
 function down(id){
   if(!player()||held!==null)return;
   if(live.down(seconds()-epoch))held=id
 }
 function up(id,cancel=false){
   if(held===null||held!==id)return;
   live.up(seconds()-epoch,cancel);held=null
 }
 function bind(){
   for(const b of modes)b.onclick=()=>{if(state.mode!==b.dataset.mode)select(b.dataset.mode)};
   for(const b of plans)b.onclick=()=>{state.depth=+b.dataset.depth;select(state.mode)};
   $('next').onclick=()=>{cache.clear();state.seed++;select(state.mode)};
   $('more').ontoggle=()=>{if($('more').open&&!player()&&state.running)toggle()};
   $('run').onclick=toggle;canvas.onclick=toggle;
   $('pos').oninput=()=>jump(+$('pos').value);
   $('contact').onclick=()=>jump(Acting.contact);
   $('chart').onclick=e=>jump(Math.floor(e.offsetX/$('chart').clientWidth*72)*4);
   $('back').onclick=()=>select('play',true);
   $('lens').oninput=()=>{if(player())live.camera(seconds()-epoch,+$('lens').value/100)};
   for(const target of [$('press'),canvas]){
     target.onpointerdown=e=>{
       if(!player()||e.button!==0)return;
       e.preventDefault();target.setPointerCapture(e.pointerId);down(e.pointerId)
     };
     target.onpointerup=e=>up(e.pointerId);
     target.onlostpointercapture=target.onpointercancel=e=>up(e.pointerId,true);
     target.oncontextmenu=e=>{if(player())e.preventDefault()}
   }
   window.addEventListener('keydown',e=>{
     if(player()&&e.code==='Space'){
       e.preventDefault();if(!e.repeat)down('key')
     }else if(!player()&&!['BUTTON','INPUT'].includes(e.target.tagName)){
       if(e.code==='Space'){e.preventDefault();if(!e.repeat)toggle()}
       if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();jump(state.q.frame+(e.key==='ArrowLeft'?-1:1))}
     }
   });
   window.addEventListener('keyup',e=>{if(e.code==='Space')up('key')});
   window.addEventListener('blur',()=>up(held,true));
   document.onvisibilitychange=()=>{
     if(document.hidden){up(held,true);hiddenAt=seconds()}
     else if(hiddenAt!==null){
       const gap=seconds()-hiddenAt;hiddenAt=null;start+=gap;epoch+=gap;request()
     }
   }
 }
 async function init(){
   const data=JSON.parse($('ground').textContent);
   if(data){
     const image=new Image();image.src=data;await image.decode();state.ground=image
   }else{
     const sheets=await Shores.make(await Crossing.prepare()),bg=surf(1620,900);
     Shores.scene(sheets).render(bg,0,'empty');state.ground=bg
   }
   state.pond=Pond.init(state.ground);
   ready=true;plan();bind();$('wait').hidden=true;
   state.running=!matchMedia('(prefers-reduced-motion: reduce)').matches;
   select('bird');state.plan=plan
 }
 state.ready=init().catch(e=>{$('wait').textContent='未能载入画面';throw e});
 return state
})();
