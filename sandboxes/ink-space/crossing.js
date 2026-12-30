const Crossing=(()=>{
 async function prepare(){
   const cached=JSON.parse(document.getElementById('plates').textContent);
   if(cached)return Promise.all(cached.map(async src=>{
     const img=new Image();img.src=src;await img.decode();return img
   }));
   const sheets=[];
   for(const groups of [Ridge.far,Arcade.bank,[...Fore.rush,...Fore.live]]){
     const sheet=Wash.paper(900,500,1.5,4,19);
     for(const g of groups){
       if(g.dry)sheet.dry();
       if(g.wait)sheet.advance(g.wait);
       for(const m of g.marks)sheet.lay(m);
       sheet.advance(2)
     }
     sheet.advance(5);
     sheets.push(sheet.picture('plate'));
     await new Promise(r=>setTimeout(r,0))
   }
   return sheets
 }
 function scene(plates){
   const {sets,events,tip,soles}=BoatHull.create(),{deck,far,bottom,front,end,round}=BoatHull;
   const {camera,draw,ease}=TurnInk;
   const paper=paperTexture(),reed=plates[2],flat=surf(2160,1400);
   const bow=round(front),back=round(end);
   const seed=rng(49818);
   const glints=Array.from({length:47},(_,i)=>[seed()*950-18,187+seed()**1.1*335,seed()**1.6*69+6,seed()*.18+.036,seed()*.93+.36]);
   function view(u,strength=1){
     const angle=u*52*PI/180,p=(9+7*u)*PI/180,proj=camera(angle,p);
     const left=proj([front,0,-23]),right=proj([front,0,23]);
     const span=Math.max(0,right[0]-left[0]),s=span/46;
     // At the aperture the two projections agree. The barrel behind the
     // rim keeps part of its old facing. No image-space history or feedback.
     const delay=strength*18*PI/180*ease(0,.69,s),held=camera(angle-delay,p);
     const roof=q=>{
       const h=[front,q[1],q[2]],a=proj(h),b=held(h),c=held(q);
       return [a[0]+c[0]-b[0],a[1]+c[1]-b[1],c[2]]
     };
     // A single fold at the rib also carries the stern timbers and their
     // attached mooring. The projected profiles meet, not just the ink.
     const boat=q=>q[0]>front?roof(q):proj(q);
     const upper=camera(angle-delay*.59,p),origin=[-62,0,0];
     const a=proj(origin),b=upper(origin);
     const torso=q=>{
       const f=upper(q);
       return [f[0]+a[0]-b[0],f[1]+a[1]-b[1],f[2]]
     };
     const person=q=>{
       const a=proj(q),b=torso(q),w=ease(0,24,-q[1]);
       return a.map((v,i)=>mix(v,b[i],w))
     };
     // Visible width is measured separately at the face, the bow and
     // the canopy. A zoom alone can never trigger another brush action.
     const width=(project,x,y,r)=>sat((project([x,y,r])[0]-project([x,y,-r])[0])/(2*r));
     const exposed={mouth:s,cheek:width(torso,-85,-54,4),prow:width(proj,-101,-5,15)};
     return {proj,roof,boat,person,torso,s,span,angle,p,delay,exposed}
   }
   function paint(c,u,amount,grow=true,wet=1){
     const {s,span,proj,roof,boat,person,torso,delay,exposed}=view(u,amount),active=[],done=[],fading=[];
     const layer=(id,v=boat)=>{
       for(const a of sets[id]){
         const m=a.m,bearing=exposed[m.face||'mouth'];
         const z=draw(c,a,m.pole?torso:v,bearing,m.turnOut?wet:1,grow);
         if(grow&&m.turnIn&&z>0)(z<1?active:done).push(m.name);
         if(grow&&m.turnOut&&s>m.turnOut[0]&&s<m.turnOut[1])fading.push(m.name)
       }
     };
     function shape(points,fill){
       c.beginPath();for(const p of points)c.lineTo(p[0],p[1]);
       c.closePath();
       if(fill){c.fillStyle=fill;c.fill()}
     }
     function grad(a,b,palette){
       const t=c.createLinearGradient(a[0],a[1],b[0],b[1]);
       palette.forEach((v,i)=>t.addColorStop(i/(palette.length-1),v));return t
     }
     layer('water');
     layer('echo');
     shape([...deck,...far.slice().reverse()].map(boat),'#f6f2e5');
     layer('deck');
     const le=proj([front,0,-23]),ri=proj([front,0,23]),mo=proj([front,-39,0]);
     const outline=back.slice(11).map(roof).concat(bow.slice(11).reverse().map(proj));
     const outer=[...back.map(roof),...bow.slice().reverse().map(proj)];
     shape(outer,'#f5f0e2');
     // Barrel silhouette. Its far underside is occluded by the roof.
     shape(outline,grad(mo,ri,['#f9f6ed','#eeeade','#c5ccc2']));
     layer('roof',roof);
     if(span>.05){
       c.save();shape(bow.map(proj),grad(le,ri,['#94a09c','#efebdb','#78837c']));
       c.clip();
       layer('inside');c.restore()
     }
     layer('fold',roof);
     layer('mouth');
     shape([...deck,...bottom.slice().reverse()].map(boat),
       grad(proj([0,-1,26]),proj([0,18,20]),['#e2dfcf','#f3efe1','#a5b0a8']));
     layer('hull');
     layer('rail');
     // Preserve reserved paper under the hat and windward cloth.
     const man=sets.man.map(a=>a.m);
     const part=name=>man.find(m=>m.name===name).xyz;
     const cloth=part('披风外沿'),sleeve=part('前袖'),hem=part('下摆'),hat=part('斗笠');
     shape([...cloth, ...hem,...sleeve.slice().reverse()].map(person),'#f8f5ea');
     shape(hat.map(person),'#f5f2e6');
     layer('man',person);layer('puddle',torso);
     return {s,span,exposed,active,done,fading,delay,tip:torso(tip),feet:soles.map(proj)}
   }
   const g=flat.getContext('2d');g.setTransform(6,0,0,6,1080,877);
   const straight=paint(g,0,1);
   function render(canvas,u,mode=2,lens=0,strength=1,wet=1){
     const c=canvas.getContext('2d',{alpha:false}),q=canvas.width/900;
     c.setTransform(q,0,0,q,0,0);c.globalAlpha=1;
     c.fillStyle='#f9f6eb';c.fillRect(0,0,900,500);
     const zoom=1+.67*lens;
     c.save();c.translate(450,250);c.scale(zoom,zoom);
     const pos=view(u,mode===2?strength:0).proj;
     const k=(1.36+.93*ease(0,.61,u))*(1-lens)+2.25*lens,bx=453+6*u,by=311-14*u;
     const target=pos([4,-17,0]);
     c.translate(-mix(450,bx+k*target[0],lens),-mix(250,by+k*target[1],lens));
     c.globalAlpha=.63;c.drawImage(plates[0],-21-11*u,-6,977,408);
     c.globalAlpha=.52;c.drawImage(plates[1],30-127*u,-8,936+37*u,291+5*u);
     for(const [x,y,w,o,t] of glints){
       const a=x-u*(y-178)*.16;
       c.globalAlpha=o;c.fillStyle='#66766f';c.beginPath();
       c.moveTo(a,y);c.quadraticCurveTo(a+.6*w,y-t,a+w,y-.3);c.quadraticCurveTo(a+w*.5,y+t,a,y);c.fill()
     }
     c.globalAlpha=1;c.save();c.translate(bx,by);c.scale(k,k);
     let report=straight;
     if(mode===0)c.drawImage(flat,-180,-877/6,360,1400/6);
     else report=paint(c,u,mode===2?strength:0,mode===2,wet);
     c.restore();
     c.globalAlpha=.77;c.drawImage(reed,-71+24*u,147,717,398);
     c.restore();c.globalAlpha=.9;
     c.fillStyle=c.createPattern(paper,'repeat');c.fillRect(0,0,900,500);c.globalAlpha=1;
     return report
   }
   // Matched study of the old side and the advancing end grain. This
   // inspection uses exactly the retained envelopes on the main sheet.
   function inspect(canvas,u,strength=1,wet=1){
     const c=canvas.getContext('2d'),q=canvas.width/800;
     const {s,roof,proj}=view(u,strength);
     c.setTransform(q,0,0,q,0,0);c.fillStyle='#f9f6eb';c.fillRect(0,0,800,220);
     c.fillStyle='#cccec2';c.fillRect(400,0,1,220);
     for(const near of [false,true]){
       c.save();c.beginPath();c.rect(near?401:0,0,399,220);c.clip();
       const anchor=proj([front,-17,near?0:23]);
       const scale=near?3.96:3.62;
       c.translate(near?600:68,110);c.scale(scale,scale);c.translate(-anchor[0],-anchor[1]);
       if(near)for(const a of sets.mouth)draw(c,a,proj,s,wet);
       else for(const a of [...sets.fold,...sets.roof])if(a.m.turnOut)draw(c,a,roof,s,wet);
       c.restore()
     }
     c.globalAlpha=.8;c.fillStyle=c.createPattern(paper,'repeat');c.fillRect(0,0,800,220);c.globalAlpha=1
   }
   return {render,paint,view,events,sets,inspect}
 }
 return {prepare,scene}
})();
