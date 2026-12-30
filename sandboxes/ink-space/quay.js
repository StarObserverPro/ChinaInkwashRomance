// At the near landing a single projected corner joins the treads, risers
// and end stones. Their ink is written in local coordinates only once.
const Quay=(()=>{
 const {paper,brush,bleed}=RiverInk;
 function make(){
   const base=paper(410,162),slab=paper(300,116),post=paper(240,126),ends=paper(85,116);
   function stones(image,width,seed,isSide){
     const {pool,mark,shape,r,leaves}=brush(image,seed);
     for(let j=0;j<4;j++){
       let y=26*j+1;
       const h=10+j;
       const line=[[0,y+.6],[width*.33,y],[width*.53,y+1.3],[width*.56,y+.37],[width,y],[width,y+h],[0,y+h]];
       shape(line,isSide?'#929e93':'#d5d4c2');
       pool(21,y+9,42,11,.34);
       mark(line.slice(0,5),3.6,.77,'dry');
       mark([[0,y+h-.57],[width*.25,y+h-.83],[width,y+h]],3.8,.79);
       for(let i=0;i<width*.34;i++){
         let X=r()*width,Y=y+2+r()*(h-1);
         mark([[X-5,Y-1],[X+3,Y+r()],[X+r()*18,Y]],.86+5*r(),.12+r()*.37,'dry')
       }
       for(let i=0;i<width/39;i++){
         let X=i*(48+r()*4)+r()*37+10;
         mark([[X,y],[X+1.25,y+h*.37],[X-2,y+h]],1.11+r()*1.84,.72,'dry');
         if(r()<.46)leaves(X,y+h-3,4+r()*8,1+r()*1.7,.47)
       }
       const Y=y+14;
       shape([[0,Y],[width,Y],[width,Y+10],[0,Y+10]],'#e8e6d5');
       for(let i=0;i<width*.24;i++){
         let x=r()*width,y=Y+2+r()*5;
         mark([[x-11,y-1],[x-4,y+1],[x+17,y-.2]],1+6*r(),.11+r()*.24,'dry')
       }
       for(let i=0;i<12;i++){
         let x=r()*width;
         mark([[x-3,Y+1],[x,Y+6],[x+2,Y+9]],1.3,.68,'dry')
       }
       mark([[0,Y+1.1],[width*.68,Y+.5],[width,Y+.9]],2.56,.48);
       mark([[0,y],[1.6,y+4],[.4,y+h]],3.2,.89,'bone')
     }
   }
   stones(slab,300,7431,false);stones(ends,85,6361,true);
   const {mark,shape,leaves,pool,r,dot}=brush(post,4591);
   for(let i=0;i<57;i++){
     let x=107+r()*136,y=85-r()*19;
     pool(x,y,15,12,.24);
     leaves(x,y,6+r()*12,3+r()*5,.78);
     if(r()<.75){
       let h=15+r()*36,t=r()*55-32;
       mark([[x,y+4],[x+t*.4,y-h*.7],[x+t,y-h]],1.3+r()*3,.76,'bone')
     }
   }
   for(const [x,y,h,w] of [[39,96,46,10],[107,93,46,12]]){
     const l=x-w*.5,t=y-h;
     shape([[l,t],[l+w,t-1],[l+w-1,y],[l-1,y]],'#939682');
     mark([[l,t],[l-1,t+13],[l-1,y+1]],5,.93);
     mark([[l+w,t-1],[l+w-1,t+24],[l+w,y]],4,.86,'dry');
     for(let i=0;i<8;i++){
       let u=l+w*r();
       mark([[u,t],[u-1,t+r()*10+11],[u,y]],r()*2,.51,'dry')
     }
     dot(x,t,w*.57,1.94,.93,-.04);
     dot(x+.52,t-.44,w*.44,1.18,.85,-.06,'#e5ddc9');
     for(let i=0;i<4;i++)
       mark([[l-2,t+9+2*i],[l+5,t+11+2*i],[l+w+2,t+9+i]],2.81,.89,'bone')
   }
   mark([[41,63],[50,70],[59,77],[68,79],[76,77],[83,73],[95,65],[105,60]],2.6,.91,'bone');
   mark([[43,65],[48,79],[46,87],[42,90],[41,76]],2.54,.82);
   const bed=brush(base,847);
   bed.pool(164,127,149,19,.46);
   bed.shape([[33,121],[53,97],[91,76],[127,58],[387,53],[410,137],[59,135]],'#78877e');
   for(let i=0;i<57;i++){
     let x=15+88*r(),y=119-(x-15)*.36+r()*12,h=4+13*r(),w=4+r()*12;
     const path=[[x-w,y],[x-w*.53,y-h*.71],[x,y-h],[x+w*.78,y-h*.46],[x+w,y]];
     bed.shape(path,'#9ba296');
     bed.mark(path,1+r()*3,.82,'dry');
     bed.mark([[x-w*.51,y-h*.74],[x,y-3],[x+w,y]],5+r()*9,.65,'dry');
     bed.mark([[x-w*2,y],[x+1,y+.62],[x+w*1.7,y-.4]],2+r()*2,.69);
     if(r()<.37)bed.leaves(x,y-h,w*.84,h*.34,.76)
   }
   for(let i=0;i<17;i++){
     let x=43+24*r(),y=99,h=7+r()*23,drift=37*(r()-.74);
     bed.mark([[x,y],[x+.31*drift,y-.67*h],[x+drift,y-h]],1.3+r()*2,.58+r()*.29,'bone')
   }
   for(let i=0;i<17;i++){
     let x=30+r()*100,y=128+r()*15;
     bed.mark([[x-31,y],[x+8,y+.46],[x+r()*90,y-.47]],r()*2+1,.42)
   }
   return {base:bleed(base,.82,.2),slab:bleed(slab,.48,.13),ends:bleed(ends,.42,.15),post:bleed(post,.56,.21)}
 }
 function create(p){
   const a=paper(410,162),c=a.getContext('2d'),echo=River.mirror(410,90,679);
   function draw(ctx,u){
     c.clearRect(0,0,410,162);
     // z is distance away from the front edge on the paper. A stair
     // recedes sideways more strongly as we round the tree.
     const skew=-.14-.63*u;
     c.drawImage(p.base,0,0,410,162);
     for(let j=0;j<=3;j++){
       let h=10+j,x=63+j*15,y=136-16*j;
       const patch=(source,Y,W,H,X,top,xx,xy,yx,yy)=>{
         c.save();c.transform(xx,xy,yx,yy,X,top);
         c.drawImage(source,0,Y*1.8,W*1.8,H*1.8,0,0,W,H);c.restore()
       };
       patch(p.slab,26*j+15,300,10,x,y-h,1,0,skew*5.9,-2.3);
       patch(p.ends,26*j+1,85,h,x,y-h,skew*.70,-.27,0,1);
       patch(p.slab,26*j+1,300,h,x,y-h,1,0,0,1);
     }
     c.drawImage(p.post,95+skew*18,-19,240,126);
     ctx.save();ctx.translate(768-133*u,355+17*u);ctx.scale(1+.069*u,1+.069*u);
     echo(ctx,0,0,.58,s=>{s.scale(1,-.78);s.drawImage(a,0,-135,410,162)});
     ctx.drawImage(a,0,-136,410,162);
     ctx.restore()
   }
   return draw
 }
 return {make,create}
})();
