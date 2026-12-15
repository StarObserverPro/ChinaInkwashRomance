// A pinhole view along a known path. One metre in this little scene is
// defined by the eye height and horizon, not by the paper dimensions.
const Journey=(()=>{
 const W=900,H=500,horizon=210,focal=740,eye=1.5,fh=focal*eye;
 const data={...Across,...Skiff,...Landing};
 const names={far:'远山与雁',bank:'桥、对岸与水影',boat:'船、篙和人',ground:'石径',left:'左树',right:'右竹',rush:'岸石与芦丛',live:'近岸续笔'};
 // The fifth view borrows cached plates from different tiers to make
 // the boat the subject under the same 360-mark ceiling.
 const focus={far:1,bank:1,boat:3,ground:2,left:2,right:2,rush:3,live:3};
 const tiers=[36,85,360,720,360].map((limit,i)=>{
   const counts={},groups={};
   for(const [id,list] of Object.entries(data)){
     groups[id]=list.filter(a=>a.tier<=(i===4?focus[id]:i));
     counts[id]=groups[id].reduce((s,a)=>s+a.marks.length,0)
   }
   const total=Object.values(counts).reduce((a,b)=>a+b);
   if(total>limit)throw Error('Too many marks for '+limit);
   return {limit,counts,groups,total,base:total-counts.live,
     shore:total-counts.left-counts.right-counts.ground}
 });
 function crop(image,scale){
   const {width:w,height:h}=image,ctx=image.getContext('2d');
   const bits=ctx.getImageData(0,0,w,h).data;
   let x=w,y=h,right=0,bottom=0;
   for(let j=0;j<h;j++)for(let i=0;i<w;i++){
     if(!bits[(j*w+i)*4+3])continue;
     x=Math.min(x,i);right=Math.max(right,i);y=Math.min(y,j);bottom=j
   }
   const pic=surf(right-x+1,bottom-y+1);
   pic.getContext('2d').drawImage(image,-x,-y);
   return {pic,x:x/scale,y:y/scale,w:pic.width/scale,h:pic.height/scale}
 }
 // Preserve paper *inside* the hull and inside the stonework if other
 // layers cross them. The arch and the space between the legs stay open.
 function cover(image,id,scale,ox=0,oy=0){
   if(id!=='boat'&&id!=='bank')return;
   const c=image.getContext('2d');
   c.save();c.scale(scale,scale);c.translate(-ox,-oy);c.globalCompositeOperation='destination-over';
   c.fillStyle='#f9f6eb';
   c.fill(new Path2D(id==='boat'
     ?'M550 372 L629 381 Q629 348 657 348 L706 350 Q719 356 726 369 L770 357 Q748 398 654 398 L603 397 Q573 391 550 372Z'
     :'M280 268 L358 218 Q420 168 470 202 L548 261 L512 264 Q490 212 436 211 Q383 211 349 268Z'));
   c.restore()
 }
 const pause=()=>new Promise(resolve=>setTimeout(resolve,0));
 async function prepare(notify=()=>{}){
   const plates=tiers.map(()=>({})),start=performance.now();
   let made=0,bytes=0;
   for(const [id,list] of Object.entries(data)){
     if(id==='live')continue;
     const scale=['left','right','boat','rush','ground'].includes(id)?1.5:1;
     const sheet=Wash.paper(W,H,scale,4,19);
     for(let k=0;k<4;k++){
       const groups=list.filter(a=>a.tier===k);
       if(!groups.length){plates[k][id]=plates[k-1][id];continue}
       for(const a of groups){
         for(const m of a.marks){sheet.lay(m);made++}
         sheet.advance(2);
         if(a.marks.length>9)await pause()
       }
       sheet.advance(5);
       const pic=sheet.picture(id==='far'?'ink':'plate');
       cover(pic,id,scale);
       const layer=id==='far'?{pic,x:0,y:0,w:W,h:H}:crop(pic,scale);
       plates[k][id]=layer;bytes+=layer.pic.width*layer.pic.height*4;
       notify({plates,id,k,made});
       await pause()
     }
   }
   for(const [id,k] of Object.entries(focus)){
     if(id!=='live')plates[4][id]=plates[k][id]
   }
   return {plates,made,bytes,ms:performance.now()-start}
 }
 function camera(t){
   // The curve eases at each end. Ripple is tied to distance, so a
   // stopped viewer does not shake, and reversing does not change the view.
   const u=Wash.smooth(t),stride=sin(PI*u);
   return {z:6*u,x:stride*(-.34*sin(2*PI*u)+.025*sin(PI*9*u)),
     cy:horizon+1.85*stride*sin(PI*17*u)}
 }
 function project(cam,foot,end=true){
   const base=fh/(foot-horizon),d=base+(end?6:0)-cam.z;
   if(d<=.01)return null;
   const k=base/d;
   return {x:450*(1-k)-focal*cam.x/d,y:cam.cy-horizon*k,k}
 }
 function put(c,a,m){
   if(!m||!a)return false;
   const x=m.x+a.x*m.k,y=m.y+a.y*m.k,w=a.w*m.k,h=a.h*m.k;
   if(x+w<0||x>W||y+h<0||y>H)return false;
   c.drawImage(a.pic,x,y,w,h);return true
 }
 // Map the existing marks onto a horizontal plane. Row boundaries
 // coincide with physical pixel rows, including at fractional zoom.
 function floor(c,a,cam,q){
   const near=fh/(a.y-horizon)-cam.z;
   if(near<=0)return 0;
   const height=c.canvas.height;
   const top=Math.max(0,Math.floor((cam.cy+fh/near)*q));
   if(top>=height)return 0;
   c.save();c.resetTransform();
   let strips=0;
   for(let i=top;i<height;i+=2){
     const h=Math.min(2,height-i),v=i/q-cam.cy;
     const y0=fh/(fh/v+cam.z),y1=fh/(fh/(v+h/q)+cam.z);
     const k=v/y0,x=450+(a.x-450)*k-cam.x*v/eye;
     const scale=a.pic.height/a.h;
     c.drawImage(a.pic,0,(y0+horizon-a.y)*scale,a.pic.width,(y1-y0)*scale,
       x*q,i,a.w*k*q,h);strips++
   }
   c.restore();return strips
 }
 // A single hand trajectory is integrated once. For the reveal store only
 // its small local footprints. No full sheet is diffused in the frame loop.
 function write(mark){
   const trace=Wash.stroke(mark),[x,y,w,h]=Nib.bounds(trace),q=2;
   return Nib.sequence(mark.opacity,trace,w*q,h*q,q,x,y,8)
     .map(pic=>({x,y,w,h,pic}))
 }
 function player(canvas,resources){
   const c=canvas.getContext('2d',{alpha:false}),q=canvas.width/W;
   const cache=new Map(),stats={newMarks:0,liveBytes:0};
   const live=tiers.map(a=>a.groups.live.flatMap(g=>g.marks));
   function draw(t,k,extend=true){
     const before=performance.now();
     const a=resources.plates[k],cam=camera(t),show=[],list=extend?live[k]:[];
     let added=0,shown=0,writing=0,waiting=0;
     c.setTransform(q,0,0,q,0,0);
     c.drawImage(a.far.pic,0,0,W,H);show.push('far');
     for(const [id,foot] of [['bank',282],['boat',397],['rush',470]]){
       if(put(c,a[id],project(cam,foot)))show.push(id)
     }
     const where=project(cam,470);
     for(const [i,m] of list.entries()){
       const f=(t-.52)/.454*list.length-i;
       if(f<-.95)break;
       if(!cache.has(m.key)){
         if(added){waiting++;continue}
         const frames=write(m);
         stats.newMarks++;added++;
         for(const s of frames)stats.liveBytes+=s.pic.width*s.pic.height*4;
         cache.set(m.key,frames)
       }
       if(f<=0)continue;
       put(c,cache.get(m.key)[Math.min(7,Math.floor(f*8))],where);
       shown++;
       if(f<1)writing=i+1
     }
     const strips=floor(c,a.ground,cam,q);
     if(strips)show.push('ground');
     for(const id of ['left','right']){
       if(put(c,a[id],project(cam,430,false)))show.push(id)
     }
     return {added,shown,writing,waiting,show,strips,ms:performance.now()-before}
   }
   return {draw,stats}
 }
 return {names,tiers,prepare,player,camera,project,crop,cover,put,floor,write}
})();
