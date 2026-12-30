const Reach=(()=>{
 const $=id=>document.getElementById(id);
 const canvas=$('view'),play=$('play'),path=$('path'),frame=$('frame');
 const modes=[...document.querySelectorAll('[data-mode]')];
 const stops=[...document.querySelectorAll('[data-stop]')];
 const app={u:0,mode:'view',scene:null};
 let sliding=false,playing=false,tick=0,drag=null,lastTime=0,dir=1;
 function paint(){
   const {u,mode,scene}=app;
   if(!scene)return;
   const preview=!!(playing||drag||sliding);
   const width=preview?1080:1620;
   if(canvas.width!==width){canvas.width=width;canvas.height=width*5/9}
   scene.render(canvas,u,mode,preview);
   play.textContent=playing?'暂停':u===1?'沿岸返回':u>0?(dir<0?'继续返回':'接着走'):'沿岸走';
   path.value=Math.round(u*1000);
   $('position').textContent=Math.round(100*u)+'%';
   for(const b of modes)b.setAttribute('aria-pressed',b.dataset.mode===mode);
   for(const b of stops)b.setAttribute('aria-pressed',Math.abs(+b.dataset.stop-u)<.015);
   $('note').textContent=mode==='old'?'上稿《移舟换面》贴近舟子，主要看船篷和披风。':
     u<.24?'左右拖动画面，看看老柳身后藏着什么。':
     u<.74?'看桥洞里的远岸，拱下露出的一面正从左换到右。':
     '石阶落到水里。回望桥头，还认得那柄小红伞吗？'
 }
 function update(t){
   tick=0;
   if(playing){
     if(lastTime)app.u=sat(app.u+dir*Math.min(t-lastTime,130)/14500);
     lastTime=t;
     if(app.u===1&&dir>0||app.u===0&&dir<0)playing=false
   }
   paint();if(playing)request()
 }
 function request(){if(!tick)tick=requestAnimationFrame(update)}
 function seek(u){playing=false;app.u=sat(u);dir=1;request()}
 function toggle(){
   playing=!playing;
   if(app.u===1)dir=-1;
   if(app.u===0)dir=1;
   lastTime=0;request()
 }
 play.onclick=toggle;
 path.oninput=()=>{sliding=true;seek(+path.value/1000)};
 path.onchange=()=>{sliding=false;request()};
 for(const b of modes)b.onclick=()=>{app.mode=b.dataset.mode;request()};
 for(const b of stops)b.onclick=()=>seek(+b.dataset.stop);
 canvas.onpointerdown=e=>{
   if(!e.isPrimary)return;
   canvas.setPointerCapture(e.pointerId);
   drag=[e.clientX,app.u,canvas.clientWidth];seek(app.u)
 };
 canvas.onpointermove=e=>{
   if(drag&&e.isPrimary)seek(drag[1]+(e.clientX-drag[0])/(.8*drag[2]))
 };
 canvas.onlostpointercapture=()=>{drag=null;request()};
 document.addEventListener('keydown',e=>{
   if(e.target.tagName==='INPUT'||e.target.tagName==='BUTTON')return;
   if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
     e.preventDefault();seek(app.u+(e.key==='ArrowLeft'?-.025:.025))
   }else if(e.code==='Space'){e.preventDefault();toggle()}
 });
 $('expand').hidden=!document.fullscreenEnabled;
 $('expand').onclick=()=>frame.requestFullscreen().catch(()=>{$('expand').hidden=true});
 $('close').onclick=()=>document.exitFullscreen();
 async function init(){
   const packed=JSON.parse($('assets').textContent);
   if(packed){
     const decode=async ([key,src])=>{
       const image=new Image();image.src=src;await image.decode();return [key,image]
     };
     app.plates=Object.fromEntries(await Promise.all(Object.entries(packed).map(decode)))
   }else app.plates=await Shores.make(await Crossing.prepare());
   app.scene=Shores.scene(app.plates);
   paint();$('loading').hidden=true;play.disabled=false
 }
 app.ready=init().catch(error=>{$('loading').textContent='画面未能载入，请重新打开文件。';throw error});
 return app
})();
