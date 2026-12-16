const Turn=(()=>{
 const $=id=>document.getElementById(id),buttons=s=>[...document.querySelectorAll(s)];
 const canvas=$('view');
 const app={u:.62,mode:2,lens:0,scene:null};
 let task=0,dirty=0;
 const wet=()=>Number($('wet').checked);
 function paint(){
   dirty=0;
   const {scene,mode,u,lens}=app,hold=+$('memory').value/18;
   const report=app.last=scene.render(canvas,u,mode,lens,hold,wet());
   scene.inspect($('proof'),u,hold,wet());
   $('path').value=u*1000;
   $('angle').textContent=(u*52).toFixed(1)+'°';
   $('amount').textContent=$('memory').value+'°';
   for(const b of buttons('[data-mode]'))b.setAttribute('aria-pressed',mode===+b.dataset.mode);
   for(const b of buttons('[data-u]'))b.setAttribute('aria-pressed',Math.abs(u-b.dataset.u)<.001);
   $('lens').textContent=lens?'回看全舟':'近看篷口';
   $('lens').setAttribute('aria-pressed',!!lens);
   $('tuning').disabled=mode!==2;
   $('guide').textContent=mode===0?'只移动整张船影。靠近以后，船头和船尾仍然并排，篷里始终看不见。':
     mode===1?'从一个视点看船。篷口打开的同时，船侧按透视缩短。各面已有的笔迹随遮挡显露。':
     u<.08?'看披风右边的旧拱线。开始转身，它旁边会露出一道窄窄的新面。':
     u<.42?'沿迎面的篷骨，从左下角向上写。侧篷的旧线暂时留着，两种方向在篷脚相接。':
     u<.72?'鱼篓从篷里露出来，篷侧还可以看见。试着调下面的角度，观察船尾和肩背。':
     '看两只脚之间露出的船板，再顺着篙找到入水点。切换「单一透视」可比较船尾的朝向。';
   $('action').textContent=mode!==2?'下图保留当前角度下的分笔试验。选择「留墨换面」看合成效果。':
      [report.active.length?'续写　'+report.active.join('、'):'',
       wet()&&report.fading.length?'洇开　'+report.fading.map(s=>s.split(' · ')[0]).join('、'):'']
      .filter(Boolean).join('　　 ')||(u<.08?'篷口还藏在侧面。':'这一段已经收笔，往回拖可以倒看。')
 }
 function refresh(){
   if(!dirty)dirty=requestAnimationFrame(paint)
 }
 function stop(){
   cancelAnimationFrame(task);task=0;
   $('run').textContent='从头走近';$('slow').textContent='慢放这段'
 }
 function seek(u){stop();app.u=sat(u);refresh()}
 function play(slow){
   if(task){stop();return}
   if(slow)app.mode=2;
   const start=performance.now(),duration=slow?19500:14400;
   $(slow?'slow':'run').textContent='暂停';
   function step(now){
     const u=sat((now-start)/duration);
     app.u=slow?u*.75:Wash.smooth(u);
     paint();
     if(u===1)stop();else task=requestAnimationFrame(step)
   }
   step(start)
 }
 async function start(){
   app.plates=await Crossing.prepare();app.scene=Crossing.scene(app.plates);
   $('plates').remove();
   for(const b of buttons('[data-mode]'))b.onclick=()=>{app.mode=+b.dataset.mode;refresh()};
   for(const b of buttons('[data-u]'))b.onclick=()=>seek(+b.dataset.u);
   $('path').oninput=()=>seek(+$('path').value/1000);
   $('wet').onchange=refresh;$('memory').oninput=refresh;
   $('lens').onclick=()=>{app.lens=1-app.lens;refresh()};
   $('run').onclick=()=>play(false);$('slow').onclick=()=>play(true);
   let anchor;
   canvas.onpointerdown=e=>{
     if(!e.isPrimary)return;
     stop();anchor={x:e.clientX,u:app.u};canvas.setPointerCapture(e.pointerId)
   };
   canvas.onpointermove=e=>{
     if(anchor&&canvas.hasPointerCapture(e.pointerId))seek(anchor.u+1.5*(e.clientX-anchor.x)/canvas.clientWidth)
   };
   canvas.onlostpointercapture=()=>{anchor=null};
   document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
   paint();$('loading').remove();return true
 }
 app.ready=start().catch(e=>{$('loading').textContent='画卷未能展开，请尝试新版浏览器。';throw e});
 return app
})();
