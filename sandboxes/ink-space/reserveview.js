// Reuse the old crossing without reinterpreting the bridge, the willow
// across the water or the houses. New pigment moves with the layer it meets.
const Passage=(()=>{
 const flatten=g=>g.flatMap(v=>v.marks);
 const count=g=>flatten(g).length;
 const fresh={far:Ridge.far,boat:Ferry.boat,left:Fore.left,right:Fore.right,ground:Fore.ground,rush:Fore.rush};
 const extra={left:Fore.willow,right:Fore.bamboo,boat:Ferry.live,rush:Fore.live};
 const pause=()=>new Promise(resolve=>setTimeout(resolve,0));
 const stages=['笠里与衣背','双臂与肩','蓑衣与篙','衣褶与面目'];
 function schedule(boatLive=Ferry.live){
   const list=[];
   function add(id,group,start,end){
     const length=m=>m.path.slice(1).reduce((d,p,i)=>d+Math.hypot(p[0]-m.path[i][0],p[1]-m.path[i][1]),0);
     const weight=m=>.7+Math.min(1.5,Math.sqrt(length(m)/80)/m.gesture.pace);
     const sum=flatten(group).reduce((v,m)=>v+weight(m),0);
     let time=start;
     for(const g of group)for(const mark of g.marks){
       const span=(end-start)*weight(mark)/sum;
       list.push({mark:ReservePlan.expression(mark),layer:id,name:g.name,start:time,span});
       time+=span
     }
   }
   add('left',Fore.willow,.023,.124);
   add('right',Fore.bamboo,.134,.253);
   add('boat',boatLive.filter(g=>g.subject!=='water'),.273,.492);
   add('rush',Fore.live.slice(0,1),.505,.685);
   add('boat',boatLive.filter(g=>g.subject==='water'),.698,.862);
   add('rush',Fore.live.slice(1),.873,.994);
   return list
 }
 const live=schedule();
 const counts=Object.fromEntries(Object.entries(fresh).map(([id,list])=>[id,count(list)]));
 counts.bank=Journey.tiers[3].counts.bank;
 const base=Object.values(counts).reduce((a,b)=>a+b);
 const total=base+live.length;
 const shore=total-counts.ground-counts.left-counts.right-count(extra.left)-count(extra.right);
 const face=[558,302,88,82];
 function faceFrom(pic,q,ox,oy){
   const [x,y,w,h]=face,c=surf(w*q,h*q);
   c.getContext('2d').drawImage(pic,-(x-ox)*q,-(y-oy)*q);
   return c
 }
 function opacity(pic,rect){
   const q=pic.width/face[2],a=pic.getContext('2d').getImageData(...rect.map(v=>Math.round(v*q))).data;
   let sum=0,dark=0;
   for(let i=3;i<a.length;i+=4){sum+=a[i]/255;dark+=Number(a[i]>=204)}
   return {mean:4*sum/a.length,dark:4*dark/a.length}
 }
 function shift(m,x,y){
   return {...m,path:m.path.map(([u,v])=>[u-x,v-y])}
 }
 // Common reference mask. Its weights depend on the planned details only,
 // never on how dark either competing version turns out to be.
 function testMask(){
   const [x,y,w,h]=face,sheet=Wash.paper(w,h,4,4,19);
   for(const g of Ferry.boat)if(g.subject==='man'&&g.role==='detail'){
     for(const m of g.marks)sheet.lay(shift(ReservePlan.expression(m),x,y))
   }
   return sheet.picture('plate')
 }
 function room(pic,mask){
   const alpha=c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data;
   const a=alpha(pic),b=alpha(mask);
   let value=0,n=0;
   for(let i=3;i<a.length;i+=4){value+=(1-a[i]/255)*b[i];n+=b[i]}
   return value/n
 }
 async function layer(id,preview){
   const group=fresh[id],boat=id==='boat',far=id==='far';
   const [ox,oy,w,h,q]=boat?[428,280,436,164,4]:[0,0,900,500,1.5];
   const sheet=Wash.paper(w,h,q,4,19),env=ReservePlan.envelope(group,extra[id]||[]);
   const photos=[],log=[];
   let n=0;
   for(const g of group){
     if(g.wait)sheet.advance(g.wait);
     if(g.dry)sheet.dry();
     let allowWait=!g.dry;
     for(const m of g.marks){
       const step=ReservePlan.pick(sheet,[ox,oy],env,g,m,preview,allowWait);
       if(step.wait){sheet.advance(step.wait);allowWait=false}
       log.push(step.record);
       sheet.lay(ox?shift(step.mark,ox,oy):step.mark);
       if(++n%32===0)await pause()
     }
     sheet.advance(2);
     if(boat&&g.subject==='man'&&['base','finish'].includes(g.role)){
       photos.push(faceFrom(sheet.picture('plate'),q,ox,oy))
     }
     if(boat&&g.name.includes('后臂'))photos.push(faceFrom(sheet.picture('plate'),q,ox,oy))
   }
   sheet.advance(5);
   const pic=sheet.picture(far?'ink':'plate');
   if(boat)photos.push(faceFrom(pic,q,ox,oy));
   Journey.cover(pic,id,q,ox,oy);
   if(id==='left'){
     // Do not let a mountain show through the narrow unpainted side of a trunk.
     const c=pic.getContext('2d');c.save();c.scale(q,q);
     c.globalCompositeOperation='destination-over';c.fillStyle='#f9f6eb';
     c.fill(new Path2D('M146 0 Q145 61 118 110 L94 172 L100 221 L91 266 L78 309 L76 366 L97 383 L106 336 L109 296 Q130 244 127 196 L128 146 L153 103 L177 46 L181 0Z'));
     c.restore()
   }
   const plate=far?{pic,x:0,y:0,w,h}:Journey.crop(pic,q);
   plate.x+=ox;plate.y+=oy;
   return {plate,photos,log}
 }
 // The counterfactual changes the future-overlap term for the boat only.
 async function bake(notify=()=>{}){
   const start=performance.now(),res=await Journey.prepare(({id,made})=>notify(id,made,706+base-counts.bank+counts.boat));
   const mask=testMask(),old=res.plates[3],plates={...old},log={},photos=[],metrics=[];
   const oldFaces=res.plates.slice(0,4).map(a=>{
     const {pic,x,y}=a.boat;
     return faceFrom(pic,1.5,x,y)
   });
   photos.push(oldFaces);
   let progress=res.made;
   for(const id of [...Object.keys(fresh),'counter']){
     const alt=id==='counter';
     const a=await layer(alt?'boat':id,!alt);
     log[id]=a.log;
     plates[id]=a.plate;
     progress+=a.log.length;
     if(a.photos.length){
       photos.push(a.photos);
       metrics.push(a.photos.map(p=>({room:room(p,mask),...opacity(p,[39,36,20,23])})))
     }
     notify(alt?'boat':id,progress,res.made+base-counts.bank+counts.boat);
     await pause()
   }
   // Same image references on both paths for the unchanged middle ground.
   delete plates.bank;
   return {old,plates,photos,metrics,ms:performance.now()-start,log}
 }
 function views(res){
   return [res.old,{...res.plates,bank:res.old.bank,boat:res.plates.counter},
     {...res.plates,bank:res.old.bank}]
 }
 function player(canvas,res,custom=null){
   const c=canvas.getContext('2d',{alpha:false}),q=canvas.width/900;
   const sets=custom?.views??views(res),cache=new Map(),stats={newMarks:0,bytes:0};
   // A downsampled copy of the fine boat avoids aliasing in the distance.
   if(!custom)for(const a of sets.slice(1)){
     const s=a.boat,small=surf(Math.round(s.w*1.75),Math.round(s.h*1.75)),g=small.getContext('2d');
     g.imageSmoothingQuality='high';
     g.drawImage(s.pic,0,0,small.width,small.height);
     a.boat={...s,pic:small};stats.bytes+=small.width*small.height*4
   }
   const legacy=Journey.tiers[3].groups.live.flatMap(g=>g.marks).map((mark,i,a)=>({
     mark,start:.52+i*.454/a.length,span:.454/a.length,layer:'rush',name:'旧稿 · 芦叶与水痕'}));
   function draw(t,mode=2,extend=true,zoom=1){
     const cam=Journey.camera(t),layers=sets[mode],entries=extend?(custom?.entries[mode]??(mode?live:legacy)):[];
     const additions={},show=[];
     let added=0,waiting=0,shown=0,writing='';
     for(const e of entries){
       const u=(t-e.start)/e.span;
       if(u<-.94)break;
       if(!cache.has(e.mark.key)){
         if(added){waiting++;continue}
         const seq=Journey.write(e.mark,custom&&e.layer==='boat'?4:2);
         for(const s of seq)stats.bytes+=s.pic.width*s.pic.height*4;
         cache.set(e.mark.key,seq);stats.newMarks++;added++
       }
       if(u<=0)continue;
       const seq=cache.get(e.mark.key);
       (additions[e.layer]??=[]).push(seq[Math.min(7,Math.floor(u*8))]);
       if(u<1)writing=e.name;
       shown++
     }
     const anchor=Journey.project(cam,397);
     const u=Wash.smooth((zoom-1)/1.55),focus=Wash.smooth((zoom-2.55)/2.75);
     c.setTransform(q*zoom,0,0,q*zoom,q*(450-zoom*mix(450,anchor.x+anchor.k*mix(648,601,focus),u)),
       q*(250-zoom*mix(250,anchor.y+anchor.k*mix(353,342,focus),u)));
     c.drawImage(layers.far.pic,0,0,900,500);show.push('far');
     function drawPlate(id,foot,end=true){
       const m=Journey.project(cam,foot,end);
       if(Journey.put(c,layers[id],m))show.push(id);
       for(const a of additions[id]||[])Journey.put(c,a,m)
     }
     drawPlate("bank",282);
     // Request filtered minification of the same fine ink at walking distance.
     if(custom)c.imageSmoothingQuality="medium";
     drawPlate("boat",397);
     if(custom)c.imageSmoothingQuality="low";
     drawPlate("rush",470);
     // The ground plane is projected per screen row. Zoom is used only at
     // the end of the path, where the floor has already left the frame.
     if(zoom===1&&Journey.floor(c,layers.ground,cam,q))show.push('ground');
     drawPlate('left',430,false);drawPlate('right',430,false);
     return {shown,added,waiting,writing,show,available:entries.length}
   }
   return {draw,stats}
 }
 return {bake,layer,player,schedule,stages,live,base,total,shore,counts,views,opacity,face}
})();
