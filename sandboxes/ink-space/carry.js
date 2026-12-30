const Carry=(()=>{
 const $=id=>document.getElementById(id),canvas=$('view');
 const state={data:null,player:null,t:1,z:2.55,mode:1};
 function archive(d){
   const plates=Object.fromEntries(Object.entries(d.plates).map(([k,a])=>[k,{...a,pic:a.pic.toDataURL()}]));
   return {...d,plates}
 }
 async function restore(d){
   await Promise.all(Object.values(d.plates).map(async a=>{
     const pic=new Image();pic.src=a.pic;await pic.decode();a.pic=pic
   }));
   return d
 }
 async function init(){
   const pack=JSON.parse($('baked').textContent);$('baked').remove();
   state.data=pack?await restore(pack):await LinePlan.bake();
   state.player=LinePlan.player(canvas,state.data);
   start();
   return true
 }
 const list=selector=>[...document.querySelectorAll(selector)];
 const steps=[0,15,20,25];
 const labels=['石径','桥岸','近舟','看人'];
 let trip=0,work=0,queue=0;
 function stop(){
   cancelAnimationFrame(trip);trip=0;
   $('play').textContent='沿径走近'
 }
 function move(x){
   cancelAnimationFrame(queue);
   const t=sat(x/15),z=1+1.55*Wash.smooth((x-15)/5)+2.75*Wash.smooth((x-20)/5);
   Object.assign(state,{t,z,pos:x});
   $('track').value=x;
   const s=state.last=state.player.draw(t,state.mode,true,z);
   if(s.waiting&&!trip)queue=requestAnimationFrame(()=>move(x));
   for(const button of list('[data-mode]'))button.setAttribute('aria-pressed',+button.dataset.mode===state.mode);
   for(const button of list('[data-at]'))button.setAttribute('aria-pressed',+button.dataset.at===x);
   const where=steps.indexOf(x);
   $('place').textContent=where>=0?labels[where]:x<15?'沿径 '+Math.round(100*t)+'%':'放大 '+z.toFixed(1)+'×';
   $('caption').textContent=state.mode===0?'上稿《给后笔留白》　看篙旁的手、肩后的短纹与脚边的船舷。':
     (s.writing?'正在续笔 · '+s.writing:t<1?'旧墨随景移动。走到水边，留意新添的笠绳、系缆和水纹。':
      z<1.6?'桥栏写到持伞人身前让开。过了人，再顺着桥拱接上。':
      z<3.5?'从肩后看向披风尖，再沿下缘看回来。船篷里添了一只鱼篓。':
      '看前袖怎样顺肘落到腕边，又怎样从袖底回到腋下。脚后的内舷让开两足。')
 }
 function walk(){
   if(trip){stop();return}
   const begin=state.resume?state.pos:0;
   state.resume=false;
   const then=performance.now();
   $('play').textContent='停一停';
   function frame(now){
     const x=begin+(now-then)/1000;
     if(x>=25){stop();move(25);return}
     trip=requestAnimationFrame(frame);move(x)
   }
   frame(then)
 }
 function group(m,cuts){
   let total=0;
   const strokes=LinePlan.split(m,cuts).map(p=>{
     const trace=Wash.stroke(p,1),start=total;
     total+=trace.elapsed;
     return {trace,start,p}
   });
   return {total,strokes}
 }
 // Report the point actually reached by the loaded brush. The dry plate
 // is a context layer, never a target for the writing hand.
 function drawLine(canvas,group,u,ghost){
   const {cx,cy,k}=state.view,W=canvas.width,H=canvas.height;
   const c=canvas.getContext('2d');
   c.resetTransform();c.clearRect(0,0,W,H);
   c.setTransform(k,0,0,k,W/2-k*cx,H/2-k*cy);
   if(ghost){
     const a=state.data.plates.newBoat;
     c.globalAlpha=.16;c.drawImage(a.pic,a.x,a.y,a.w,a.h);c.globalAlpha=1
   }
   let last;
   for(const {trace,start,p} of group.strokes){
     const done=u===1?1:sat((u*group.total-start)/trace.elapsed);
     if(!done)break;
     Nib.paint(c,p,trace,Math.min(8,Math.ceil(k)),done);
     last=trace.steps[Math.max(0,Math.floor(done*trace.N)-1)]
   }
   if(last&&u<1){
     c.beginPath();c.arc(last.x,last.y,8/k,0,2*Math.PI);
     c.fillStyle='#b54129';c.fill();c.strokeStyle='#fff';c.lineWidth=2.2/k;c.stroke()
   }
   c.resetTransform()
 }
 function chart(trace,u){
   const plot=$('chart'),{width:w,height:h}=plot;
   const c=plot.getContext('2d');
   c.clearRect(0,0,w,h);
   for(const [key,color] of [['v','#236d5e'],['z','#a44731']]){
     const top=Math.max(...trace.steps.map(s=>s[key]));
     c.beginPath();c.strokeStyle=color;c.lineWidth=3;
     for(const s of trace.steps)c.lineTo(w*s.end/trace.elapsed,h-9-(h-18)*s[key]/top);
     c.stroke()
   }
   c.fillStyle='#eeeee6aa';c.fillRect(w*u,0,w*(1-u),h);
   c.fillStyle='#213731';c.fillRect(w*u-1,0,2,h)
 }
 function paint(u){
   state.u=u;
   const [a,b]=state.pair;
   drawLine($('single'),a,u,$('ghost').checked);
   drawLine($('many'),b,u,$('ghost').checked);
   chart(a.strokes[0].trace,u);
   $('progress').value=u*1000;$('percent').textContent=Math.round(100*u)+'%'
 }
 function hold(){
   cancelAnimationFrame(work);work=0;$('rewind').textContent='慢放行笔'
 }
 function trial(index){
   hold();state.index=index;
   const r=state.data.reports[index],m=r.mark;
   const other=r.cuts.length?r.cuts:m.breaks;
   const pair=state.pair=[group(m,[]),group(m,other)];
   const pts=pair.flatMap(o=>o.strokes.flatMap(x=>x.trace.steps));
   const x=pts.map(p=>p.x),y=pts.map(p=>p.y);
   const a=Math.min(...x),b=Math.min(...y),w=Math.max(...x)-a,h=Math.max(...y)-b;
   state.view={cx:a+w/2,cy:b+h/2,k:Math.min(905/(w+3*m.width),342/(h+3*m.width))};
   list('[data-item]').forEach((b,i)=>b.setAttribute('aria-pressed',index===i));
   $('takeA').textContent=r.cuts.length?'':'画中采用';
   $('takeB').textContent=r.cuts.length?'画中采用':'';
   $('phrase').textContent=m.notes.join('，')+'。';
   const cost=s=>s.cost<.005?'＜0.005':s.cost.toFixed(2);
   $('info').textContent='共试 '+r.scores.length+' 种走法，每种 '+r.count+' 次。连写代价 '+cost(r.scores[0])+'，分段代价 '+cost(r.cuts.length?r.scores.find(s=>s.cuts.join()===other.join()):r.scores.at(-1))+'。'+
     (other.length<m.breaks.length?'这一稿在船腹过半处重新落笔。换一批试写，接笔处可能改变。':m.hidden?'前脚和后脚各挡住一截。留下两处空隙，船板才在脚后。':'比较转折能否带到、空白能否留下，以及重起时笔势能否接上。');
   paint(1)
 }
 function replay(){
   if(work){hold();return}
   const from=state.u>=1?0:state.u;
   const then=performance.now();$('rewind').textContent='暂停行笔';
   function frame(now){
     const u=sat(from+(now-then)/5800);
     paint(u);
     if(u===1)hold();else work=requestAnimationFrame(frame)
   }
   frame(then)
 }
 function start(){
   for(const b of list('[data-at]'))b.onclick=()=>{stop();state.resume=false;move(+b.dataset.at)};
   for(const b of list('[data-mode]'))b.onclick=()=>{state.mode=+b.dataset.mode;move(state.pos)};
   $('play').onclick=()=>{
     if(trip){stop();state.resume=true;$('play').textContent='继续走近';move(state.pos)}
     else walk()
   };
   $('track').oninput=e=>{stop();state.resume=+e.target.value<25;move(+e.target.value)};
   state.data.reports.forEach(({mark},i)=>{
     const b=document.createElement('button');b.dataset.item=i;b.textContent=mark.name;
     b.onclick=()=>trial(i);$('names').appendChild(b)
   });
   $('rewind').onclick=replay;
   $('progress').oninput=e=>{hold();paint(e.target.value/1000)};
   $('ghost').onchange=()=>paint(state.u);
   trial(0);move(20);$('loading').remove()
 }
 const ready=init().catch(e=>{$('loading').textContent='未能打开画卷，请用新版浏览器重试。';throw e});
 return {state,ready,archive,trial,paint,move}
})();
