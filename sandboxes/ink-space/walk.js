const Walk=(()=>{
 const el=id=>document.getElementById(id),canvas=el('view'),ctx=canvas.getContext('2d',{alpha:false});
 const state={ready:false,playing:false,t:0,k:3,player:null,resources:null,last:null};
 const ideas=[
   '桥洞留空，船舷向两端收起，斗笠下靠一根斜篙站稳。先看这几笔能不能让人认出渡口。',
   '给桥添栏，给远岸添屋顶。船上已有了伸手撑篙的动作，篷下仍是一片白。',
   '把舟和桥放在一起读。桥脚入水，柳下有岸石，船上分得出篷骨、两腿和篙影。',
   '走到岸边，再切到「360 重舟」。两幅的船一样细。多花的功夫主要落在桥上撑伞的人、柳梢、屋舍与沿途的竹石。',
   '同样限 360 笔。远山与对岸省下 87 笔，船上添 55 笔，岸石和芦丛添 25 笔。剩下的 7 笔留着。'
 ];
 const time=(n)=>{
   const mins=Math.floor(n/60),secs=n%60;
   return (mins?mins+' 分':'')+(secs?' '+secs+' 秒':'')
 };
 const text=(id,label)=>{if(el(id).textContent!==label)el(id).textContent=label};
 function ledger(){
   const a=Journey.tiers[state.k],s=Number(el('speed').value),n=el('extend').checked?a.counts.live:0;
   const total=a.base+n,shore=a.shore-a.counts.live+n;
   text('seconds',s+' 秒');
   text('caption','全程上限 '+a.limit+' 笔');
   text('idea',ideas[state.k]);
   el('ledger').innerHTML=[['全程实际',total],['预先画好',a.base],['走近时补',n],['水边一景',shore]]
     .map(([label,v])=>'<div class="cell"><small>'+label+'</small><b>'+v+'<em>笔</em></b></div>').join('');
   text('clock','按这个速度，画完沿途全部景物约需 '+time(total*s)+'，只画水边一景约需 '+time(shore*s)+'。调节秒数只改变估算。');
   el('breakdown').replaceChildren();
   for(const [id,groups] of Object.entries(a.groups)){
     const tr=el('breakdown').insertRow();
     const v=id==='live'?n:a.counts[id];
     const list=[...new Set(groups.map(x=>x.name))];
     for(const s of [Journey.names[id],v,v?list.join('、'):'留白'])tr.insertCell().textContent=s
   }
   document.querySelectorAll('[data-k]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.k)===state.k))
 }
 let raf=0,lastTime=0;
 function schedule(){if(!raf&&state.ready)raf=requestAnimationFrame(frame)}
 function frame(now){
   raf=0;
   if(state.playing){
     state.t=Math.min(1,state.t+Math.min(100,now-lastTime)/14000);
     lastTime=now;
     if(state.t===1)state.playing=false
   }
   const {t,k,player,resources}=state,extend=el('extend').checked;
   const res=state.last=player.draw(t,k,extend),num=Journey.tiers[k].counts.live;
   el('pos').value=Math.round(t*1000);
   text('play',state.playing?'停一停':t>=1?'再走一遍':t>0?'接着走':'往水边走');
   text('event',!extend||!num?'仅移动已画好的图层':res.writing?'左下 · 正在写第 '+res.writing+' 笔':
     res.shown===num?'水边 · '+num+' 笔已落定':t<.42?'穿过竹树，留意桥与船的远近':'望向左下，芦叶将要落笔');
   text('status',res.show.length+' 层在画面中　已呈现续笔 '+res.shown+' / '+(extend?num:0)+'　此帧新算 '+res.added+' 笔');
   text('runtime','本次打开共预写 '+resources.made+' 笔，用时 '+(resources.ms/1000).toFixed(1)+' 秒。已生成 '+player.stats.newMarks+' 笔近岸墨迹。各档图层和续笔缓存的 RGBA 像素约占 '+((resources.bytes+player.stats.liveBytes)/1048576).toFixed(1)+' MiB，不含浏览器副本、临时计算及显示缓冲。当前石径分 '+res.strips+' 条投影。');
   if(state.playing||res.waiting)schedule()
 }
 function seek(t){
   state.playing=false;state.t=sat(t);el('pos').value=state.t*1000;schedule()
 }
 function choose(k){state.k=k;ledger();schedule()}
 el('play').onclick=()=>{
   if(state.t===1)state.t=0;
   state.playing=!state.playing;lastTime=performance.now();schedule()
 };
 el('pos').oninput=e=>seek(e.target.value/1000);
 el('speed').oninput=ledger;
 el('extend').onchange=()=>{ledger();schedule()};
 document.querySelectorAll('[data-t]').forEach(b=>b.onclick=()=>seek(Number(b.dataset.t)));
 document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>choose(Number(b.dataset.k)));
 el('save').onclick=()=>{
   const a=document.createElement('a');a.href=canvas.toDataURL();a.download='溪桥候渡.png';a.click()
 };
 ledger();
 el('progress').max=Journey.tiers[3].base;
 const ready=Journey.prepare(({plates,id,k,made})=>{
   text('message','正在画'+Journey.names[id]+'　'+made+' / '+el('progress').max+' 笔');
   el('progress').value=made;
   // Let the user see the composition growing while the plates are loaded.
   const q=canvas.width/900;ctx.setTransform(q,0,0,q,0,0);
   const cam=Journey.camera(0);
   for(const [key,foot] of [['far',0],['bank',282],['boat',397],['rush',470],['ground',0],['left',430],['right',430]]){
     const a=plates[key===id?k:3][key];
     if(!a)continue;
     const m=foot?Journey.project(cam,foot,foot!==430):{x:0,y:0,k:1};
     ctx.drawImage(a.pic,m.x+a.x*m.k,m.y+a.y*m.k,a.w*m.k,a.h*m.k)
   }
 }).then(resources=>{
   state.resources=resources;state.player=Journey.player(canvas,resources);state.ready=true;
   el('loading').hidden=true;el('play').disabled=false;el('save').disabled=false;frame(performance.now())
 }).catch(e=>{text('message','画面未能生成，请重新打开。');console.error(e);throw e});
 return {state,ready,choose,seek}
})();
