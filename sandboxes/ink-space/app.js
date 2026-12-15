const $=s=>document.getElementById(s),each=(s,f)=>document.querySelectorAll(s).forEach(f);
const app={type:'house',seed:19,yaw:32,tilt:19,zoom:1,u:.58,land:true,follow:false,orbit:false,source:false,proof:true,count:64,playing:false,progress:1};
const paper=paperTexture(),sheet=$('sheet'),ctx=sheet.getContext('2d');
let world,scan,last=0,w,h,dpr,ref=scanFixture();
function resize(){
 w=sheet.clientWidth;h=sheet.clientHeight;
 dpr=Math.min(2,Math.max(1,devicePixelRatio),2400/w,2200/h);
 sheet.width=Math.round(w*dpr);sheet.height=Math.round(h*dpr);
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.imageSmoothingQuality="medium";paint()
}
function controls(){
 let flat=app.type==='scan';
 document.body.classList.toggle('work',Studio.active());$('studio').hidden=!Studio.active();
 for(let k of ['orbit','follow','land'])$(k).hidden=flat||k==='land'&&app.type!=='house';
 for(let k of ['source','upload','fixture','proof'])$(k).hidden=!flat;
 for(let k of ['orbit','follow','land','source','proof']){
   $(k).classList.toggle('active',app[k]);$(k).setAttribute('aria-pressed',!!app[k])
 }
 $('detail').hidden=!app.follow||flat;
 each('[data-scene]',el=>el.classList.toggle('active',el.dataset.scene===app.type));
 $('play').textContent=app.playing?'停笔':'逐笔画';
 $('orbit').textContent=app.orbit?'停转':'环看';
 $('source').textContent=app.source?'只看墨画':'对照原图';
 $('tip').textContent=flat?'双尺度寻边 · 试选笔路':'拖动旋转 · 滚轮缩放';
 sheet.style.cursor=flat||Studio.active()?'default':'grab'
}
function report(limit,desc,msg){
 let n=Math.min(limit,Math.ceil(app.playing?app.progress:app.count));
 $('num').innerHTML=n+' <small>笔</small>';
 $('budget').max=Math.max(1,limit);$('budget').value=Math.max(1,n);
 $('play').disabled=$('budget').disabled=!limit;
 each('[data-n]',el=>{el.disabled=+el.dataset.n>limit;el.classList.toggle('active',n===+el.dataset.n)});
 $('readout').textContent=desc;$('take').textContent=msg;
}
// The mark is located by original path length. It never slides to the nearest visible end.
function markedPoint(detail,u) {
 if(!detail||detail.t<u)return null;
 for(const path of detail.runs)for(let j=1;j<path.length;j++){
   const a=path[j-1],b=path[j];
   if(a[2]<=u&&u<=b[2]){
     const [x,y]=between(a,b,(u-a[2])/(b[2]-a[2]));
     const [dx,dy]=unit([b[0]-a[0],b[1]-a[1]]);
     return [x,y,dy,-dx]
   }
 }
 return null
}
function pin(c,x,y,r){
 c.save();c.strokeStyle='#fff9e7';c.lineWidth=r*.43;c.fillStyle='#b5321d';
 c.beginPath();c.arc(x,y,r,0,2*PI);c.fill();c.stroke();c.restore()
}
function sample(detail,S,ox,oy){
 const item=world.pens.find(s=>s.id===(world.cube?'横11':'檐1'));
 const c=$('sample').getContext('2d');c.clearRect(0,0,680,98);
 const tex=detail?.tex??(item.gesture?Nib.texture(item):inkTexture(item.key,item.kind,true));
 c.drawImage(tex,0,1,680,96);
 $('what').textContent=world.cube?'方体 · 前上棱':'山居 · 前檐长笔';
 pin(c,app.u*680,12,7);
 const lens=$('lens').getContext('2d'),point=markedPoint(detail,app.u);
 lens.fillStyle=baseColor;lens.fillRect(0,0,680,158);
 const where='原笔 '+Math.round(app.u*100)+'%';
 if(point){
   const x=ox+point[0]*S,y=oy+point[1]*S,zoom=5.8;
   const local=Math.min(zoom*S,184/item.width);
   lens.save();lens.translate(340,79);lens.scale(local,local);lens.translate(-point[0],-point[1]);
   for(const run of detail.runs)stroke(lens,detail.tex,run,detail.width,detail.opacity,detail.t);
   lens.restore();
   const radius=Math.min(65,detail.width*local*.35+7);
   pin(lens,340+radius*point[2],79+radius*point[3],7);
   const offset=4+.35*detail.width*S;
   pin(ctx,x+offset*point[2],y+offset*point[3],3.3);
   $('why').textContent=where+'　·　局部放大　·　点上图换位置'
 }else{
   lens.fillStyle='#716b5b';lens.font='26px "Noto Serif CJK SC", serif';lens.textAlign='center';
   lens.fillText(detail&&detail.t<app.u?'尚未画到这里':'这一段在视野之外',340,88);
   $('why').textContent=where+'　·　朱点保留在原笔上'
 }
}
function inscription(c){
 if(w<730||app.follow)return;
 c.save();let x=w*.059,y=h*.147;
 c.fillStyle='#333c35'; c.textAlign='center';c.font='500 31px STKaiti,KaiTi,"Noto Serif CJK SC",serif';
 [...'溪山小筑'].forEach((a,i)=>c.fillText(a,x,y+i*41));
 c.translate(x,y+151);c.rotate(.035);c.fillStyle='#a4432e';c.fillRect(-10,0,20,24);
 c.fillStyle=baseColor;c.font='bold 16px "Noto Serif CJK SC",serif';c.fillText('墨',0,18);c.restore()
}
function paintFlat(c,n){
 let both=app.source,vertical=both&&w<730;let bw=w*(both&&!vertical?.45:.89),bh=h*(vertical?.29:.66);
 let ratio=Math.min(bw/ref.width,bh/ref.height),rw=ref.width*ratio,rh=ref.height*ratio;
 let cx=w*(both&&!vertical?.738:.5),cy=h*(vertical?.626:.49);
 if(both){
   let left=w*(vertical?.5:.26),up=h*(vertical?.323:.49);
   c.drawImage(ref,left-rw/2,up-rh/2,rw,rh);
 }
 let chosen=((app.proof&&scan.proof)||scan.strokes).slice(0,Math.ceil(n));
 chosen.forEach((p,i)=>{
   let pts=p.path.map(([u,v])=>[cx+(u-.5)*rw,cy+(v-.5)*rh]);
   const broad=['dry','wash'].includes(p.kind);
   stroke(c,p.gesture?Nib.texture({...p,key:i+app.seed}):inkTexture(i+app.seed,p.kind,i<10),pts,Math.max(1,p.width*Math.max(rw,rh)*(broad?1.64:2.32)),p.opacity,sat(n-i))
 });
 report(scan.strokes.length,chosen.length?scan.examined+' 条候选  ·  '+(app.proof?'每笔试墨四次':'按原笔宽落墨'):'未找到可画的结构，请换一张图',chosen.at(-1)?.role||'')
}
function liveView(){
 const v=observe(world,((app.yaw%360+360)%360)*PI/180,app.tilt*PI/180);
 const S=Math.min(w/(world.cube?5.25:7.35),h/(world.cube?6.95:7.85))*app.zoom;
 const sides=v.panels.flat().map(pt=>pt[0]);
 const span=(Math.max(...sides)-Math.min(...sides))*S;
 const paper=InkScale.frame(Studio.paperMM,w,'subject',{subject:span}).forObject('subject');
 const view=InkScale.building(v,S,paper);
 return {view,S,paper}
}
function paint(){
 if(!w)return;
 const c=ctx,n=app.playing?app.progress:app.count;
 c.fillStyle=baseColor;c.fillRect(0,0,w,h);
 if(Studio.active())Studio.paint(c,w,h);
 else if(app.type==='scan')paintFlat(c,n);
 else{
   const land=app.type==='house'&&app.land&&app.zoom>.55;
   if(land){c.save();if(app.follow)c.globalAlpha=.18;c.drawImage(scenery(sheet.width,sheet.height),0,0,w,h);c.restore();inscription(c)}
   const {view,S,paper}=liveView();
   let ox=w*(land?.521:.5),oy=h*(land?.505:w<=690?.46:.467)+S*(world.cube?1.46:1.5)*cos(app.tilt*PI/180);

   let res=renderWorld(c,view,S,ox,oy,n,app.follow,!land);
   let lastPen=res.chosen.at(-1)?.p;
   report(Math.min(80,view.strokes.length),lastPen?brushNames[lastPen.kind]+'　'+lastPen.role:'起笔',Math.round(((app.yaw%360)+360)%360)+'°  /  '+Math.round(app.tilt)+'°');
   $('tip').textContent=paper.span.toFixed(1)+' mm　·　拖动旋转或缩放';
   if(app.follow)sample(res.detail,S,ox,oy)
 }
 c.fillStyle=c.createPattern(paper,'repeat');c.fillRect(0,0,w,h);
}
function home(){app.yaw=32;app.tilt=19;app.zoom=1;app.orbit=false;app.playing=false}
function load(type,reset=true){
 if(Studio.active()||['study','scale'].includes(type))window.scrollTo(0,0);
 if(reset){home();app.follow=false;app.source=false;app.count=type==='box'?9:type==='scan'?10:64}
 app.type=type;app.playing=false;if(stock.size>475)stock.clear();
 if(Studio.active())Studio.load(reset);
 else if(type==='scan'){scan=dressPaper(scanInk(ref,app.seed),app.seed,ref.width,ref.height);app.count=Math.min(scan.strokes.length,app.count)||10}
 else world=dressModel(model(type,app.seed),app.seed);
 controls();resize()
}
let queue=false;
function tick(t){
 queue=false;
 let elapsed=Math.min(.08,(t-last)/1000);last=t;
 if(app.orbit)app.yaw=(app.yaw+elapsed*15)%360;
 if(app.playing){
   app.progress+=elapsed*mix(2.3,10,sat(app.progress/25));
   if(app.progress>=app.count){app.playing=false;controls()}
 }
 paint();if(app.orbit||app.playing)request()
}
function request(){if(!queue){queue=true;requestAnimationFrame(tick)}}
function setN(x){
 app.count=+x;app.playing=false;controls();paint()
}
each('[data-scene]',b=>b.onclick=()=>load(b.dataset.scene));
each('[data-n]',b=>b.onclick=()=>setN(b.dataset.n));
$('budget').oninput=e=>setN(e.target.value);
$('play').onclick=()=>{
 if(app.playing){setN(Math.max(1,Math.ceil(app.progress)));return}
 app.count=Math.min(app.count,+$('budget').max);app.playing=true;app.progress=.01;last=performance.now();controls();request()
};
$('reset').onclick=()=>{if(Studio.active()){app.seed=19;Studio.reset();load(app.type);return}home();controls();paint()};
for(let k of ['land','source','follow','orbit','proof'])$(k).onclick=()=>{app[k]=!app[k];controls();request()};
$('shuffle').onclick=()=>{app.seed+=17;load(app.type,false)};
$('fixture').onclick=()=>{ref=scanFixture();load('scan',false)};
$('help').onclick=()=>$('details').showModal();
$('save').onclick=()=>{let a=document.createElement('a');a.download='Ink-'+app.type+'-'+app.seed+'.png';a.href=(Studio.active()?Studio.exportPicture():sheet).toDataURL('image/png');a.click()};
$('file').onchange=async ev=>{
 let f=ev.target.files[0];if(!f)return;
 try{
   let img=await createImageBitmap(f),k=Math.min(1,1500/Math.max(img.width,img.height));
   ref=surf(Math.max(1,Math.round(img.width*k)),Math.max(1,Math.round(img.height*k)));
   let c=ref.getContext('2d');c.fillStyle='#fff';c.fillRect(0,0,ref.width,ref.height);c.drawImage(img,0,0,ref.width,ref.height);img.close();
   app.source=true;load('scan',false)
 }catch(e){$('readout').textContent='图片读取失败，请使用 PNG 或 JPEG'}
 ev.target.value=''
};
$('sample').onpointerdown=$('sample').onpointermove=e=>{
 if(e.type==='pointermove'&&!e.buttons)return;
 const b=$('sample').getBoundingClientRect();
 app.u=Math.min(.987,Math.max(.013,(e.clientX-b.left)/b.width));request()
};
const taps=new Map();
function rotate(dx,dy){app.yaw+=dx;app.tilt=Math.max(4,Math.min(64,app.tilt+dy));app.orbit=false;controls();request()}
function zoom(r){app.zoom=Math.min(3,Math.max(.085,app.zoom*r));request()}
sheet.onpointerdown=e=>{
 if(app.type==='scan'||Studio.active())return;
 taps.set(e.pointerId,[e.clientX,e.clientY]);sheet.setPointerCapture(e.pointerId)
};
sheet.onpointermove=e=>{
 if(!taps.has(e.pointerId))return;
 let old=taps.get(e.pointerId),next=[e.clientX,e.clientY];
 if(taps.size===1)rotate((next[0]-old[0])*.36,(next[1]-old[1])*.24);
 else{let p=Array.from(taps).find(([id])=>id!==e.pointerId)[1];zoom(norm(sub(p,next))/Math.max(.01,norm(sub(p,old))))}
 taps.set(e.pointerId,next)
};
sheet.onlostpointercapture=sheet.onpointerup=sheet.onpointercancel=e=>taps.delete(e.pointerId);
sheet.onwheel=e=>{if(app.type!=='scan'&&!Studio.active()){e.preventDefault();zoom(Math.exp(-.001*e.deltaY))}};
sheet.onkeydown=e=>{if(app.type==='scan'||Studio.active())return;
 let v=({ArrowRight:[5,0],ArrowLeft:[-5,0],ArrowUp:[0,5],ArrowDown:[0,-5]})[e.key];if(v){e.preventDefault();rotate(...v)}
};
window.onresize=resize;Studio.bind();load('study');
// Keep a small, inspectable record of the strokes. No source image bytes or local path.
function scoreSheet(){
 const n=app.playing?app.progress:app.count;
 if(Studio.active())return Studio.record();
 const result={version:2,scene:app.type,seed:app.seed,budget:n};
 if(app.type==='scan'){
   const pens=app.proof&&scan.proof||scan.strokes;
   result.proof=app.proof;
   result.strokes=pens.slice(0,Math.ceil(n)).map((p,i)=>({
     ...p,key:i+app.seed,initialKind:scan.strokes[i].kind,initialWidth:scan.strokes[i].width
   }))
 }else{
   const {view,paper}=liveView();
   result.sheetMM=Studio.paperMM;result.projectedMM=paper.span;result.fineMM=paper.pen;
   result.camera={yaw:app.yaw,tilt:app.tilt,zoom:app.zoom};
   result.strokes=view.strokes.slice(0,Math.ceil(n)).map(({p,runs,opacity,width,detail})=>({
     id:p.id,key:p.key,gesture:p.gesture,note:p.note,role:p.role,kind:p.kind,path:p.path,width:p.width,transverse:p.v,
     projectedWidth:width,detail,opacity,visible:runs.map(run=>[run[0][2],run.at(-1)[2]])
   }))
 }
 return result
}
$('export').onclick=()=>{
 const a=document.createElement('a'),data=JSON.stringify(scoreSheet(),null,2);
 a.download='Ink-'+app.type+'-'+app.seed+'.json';
 a.href=URL.createObjectURL(new Blob([data],{type:'application/json'}));
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)
};
