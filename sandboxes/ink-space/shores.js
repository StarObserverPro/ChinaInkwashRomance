const Shores=(()=>{
 const {paper,scale}=RiverInk;
 async function make(plates){
   const [ridge,oldBank,reed]=plates;
   const later=()=>new Promise(resolve=>setTimeout(resolve,0));
   const hills={distant:Valley.distant(),middle:Valley.middle(),bank:Valley.bank()};
   await later();
   const water=River.make(),village=Haven.make(),arch=Span.make();
   await later();
   return {ridge,oldBank,reed,...hills,...water,village,...arch,...Quay.make(),...Willow.make(),...Shoal.make()}
 }
 function scene(p){
   const boat=Crossing.scene([p.ridge,p.oldBank,p.reed]);
   // Five near layers have large transparent margins. Keep them off the
   // animated path and only resample the parts with pigment.
   const stamps=new Map();
   function trim(src,x,y,w,h){
     const img=paper(w,h),ctx=img.getContext('2d');
     ctx.drawImage(src,-x,-y,900,500);stamps.set(src,{img,x,y,w,h})
   }
   trim(p.trunk,565,0,335,500);trim(p.veil,565,0,335,290);
   trim(p.point,580,285,320,215);trim(p.stone,0,280,245,220);
   trim(p.grass,0,240,200,260);
   const bank=paper(1030,280),g=bank.getContext('2d');
   const boatImage=paper(420,270),b=boatImage.getContext('2d');
   const paperGrain=paperTexture(),quay=Quay.create(p);
   const bankShadow=River.mirror(1030,148,965),boatShadow=River.mirror(420,176,757);
   const shore=(u)=>{
     g.clearRect(0,0,1030,280);
     g.drawImage(p.village,7+u*19,-1,900,500);
     Span.draw(g,p,u);
     g.drawImage(p.bank,0,0,1040,306)
   };
   // The hull moves on its own water plane. Reflect a small surface around
   // the projected waterline so it never leaves a ghost after hiding the boat.
   // At movement resolution, decimate long runs of brush samples. Retain endpoints and always use all samples when at rest.
   const bands=Object.values(boat.sets).flat().map(art=>{
     const points=art.points,step=Math.max(1,Math.floor(points.length/60));
     return {art,points,quick:points.filter((_,i)=>i%step===0||i===points.length-1)}
   });
   function vessel(c,u,quick){
     const bx=526-129*u,by=327+32*u,k=.936+.47*u;
     b.setTransform(scale,0,0,scale,0,0);b.clearRect(0,0,420,270);b.translate(210,141);
     if(quick)for(const a of bands)a.art.points=a.quick;
     let report;
     try{report=boat.paint(b,u,1)}
     finally{if(quick)for(const a of bands)a.art.points=a.points}
     c.save();c.translate(bx,by);c.scale(k,k);
     // A point at screen height y reflects around its local water level
     // y0(x). Apply compression and shear before disturbing the surface.
     const slope=Math.tan(u*52*PI/180)*sin((9+7*u)*PI/180);
     boatShadow(c,-210,-35,.57,s=>{
       s.translate(210,35+1.8*(21+u*4));
       s.transform(1,-1.8*slope,0,-.8,0,0);s.drawImage(boatImage,-210,-141,420,270)
     });
     c.drawImage(boatImage,-210,-141,420,270);
     c.restore();return report
   }
   function render(canvas,u,mode='view',quick=false){
     u=sat(u);
     if(mode==='old')return boat.render(canvas,u,2);
     const c=canvas.getContext('2d',{alpha:false}),q=canvas.width/900;
     c.setTransform(q,0,0,q,0,0);c.globalAlpha=1;
     c.fillStyle='#f9f6eb';c.fillRect(0,0,900,500);
     function place(image,x,y,w,h,d=1){
       const stamp=stamps.get(image);
       c.globalAlpha=d;
       if(stamp)c.drawImage(stamp.img,x+stamp.x,y+stamp.y,stamp.w,stamp.h);
       else c.drawImage(image,x,y,w,h);
       c.globalAlpha=1
     }
     place(p.distant,-6-6*u,0,1010,265,.79);
     place(p.ridge,-29-12*u,-14,860,466,.67);
     place(p.middle,-1-29*u,-u*4,1010+12*u,267+5*u,.93);
     place(p.wash,-2-69*u,210,1060,320);
     shore(u);
     c.save();
     const depth=1+.059*u;
     c.translate(-2-94*u,258+3*u);c.scale(depth,depth);c.translate(0,-258);
     bankShadow(c,0,256,.76,s=>{
       s.scale(1,-.88);s.drawImage(bank,0,-256,1030,280)
     });
     place(bank,0,0,1030,280);
     c.restore();
     c.save();c.beginPath();c.rect(0,257+3*u,900,250);c.clip();
     place(p.ripples,-9-112*u,210,1080,320+22*u);c.restore();
     quay(c,u);
     const result=mode==='empty'?null:vessel(c,u,quick);
     c.save();c.translate(868+132*u,434+49*u);c.scale(1+.146*u,1+.146*u);c.translate(-868,-434);
     place(p.point,0,0,900,500);
     place(p.trunk,0,0,900,500);
     place(p.veil,1.25*u,0,900,500);c.restore();
     c.save();c.translate(-65+65*u,398+12*u);c.scale(1+.13*u,1+.13*u);c.translate(0,-398);
     place(p.stone,0,0,900,500);
     place(p.grass,3*u,1*u,900,500);c.restore();
     c.globalAlpha=.99;c.fillStyle=c.createPattern(paperGrain,'repeat');c.fillRect(0,0,900,500);c.globalAlpha=1;
     return result
   }
   return {render}
 }
 return {make,scene}
})();
