// Water is shared by the objects it reflects. Leave a path of unmarked
// paper below the arch. Dark water lies mostly at the two banks.
const River=(()=>{
 const {paper,brush,bleed}=RiverInk;
 function make(){
   const wash=paper(1060,320),ripples=paper(1080,320),point=paper(900,500);
   const plain=brush(wash,2577),{r,pool,mark,dot}=brush(ripples,7553);
   // Coordinates here start at y=210 on the main sheet.
   for(const [x,y,w,h,d] of [[105,65,282,44,.26],[84,96,317,97,.14],[3,195,239,89,.23],[895,85,431,96,.25],[656,54,216,30,.18],[968,186,295,126,.14],[198,314,408,104,.17],[782,284,285,116,.21],[324,21,375,17,.096]]){
     plain.pool(x,y,w,h,d,'52,88,86',.012)
   }
   // Broken strokes gather in the shadow of a bank or under a roof.
   // The wide intervals in between are just paper.
   for(const [cx,cy,w,h,count] of [[115,57,140,12,26],[237,91,97,36,17],[511,64,96,19,24],[723,89,165,49,42],[912,132,206,82,28],[78,163,118,60,24],[225,235,125,34,12],[654,247,119,43,14],[372,45,61,16,8],[458,180,129,40,6],[400,292,170,23,8]]){
     for(let i=0;i<count;i++){
       const x=cx+(r()+r()-1)*w*1.36,y=cy+(r()+r()-1)*h*1.39;
       const wide=.66+sat(y/213)*.85,L=(8+r()**2*69)*wide,H=.15+r()*1.53;
       const p=[[x-L*.54,y],[x-L*.24,y-H*.55],[x+L*.11,y+H*.27],[x+L*.55,y+H*.11]];
       if(r()<.54)plain.pool(x,y,L*1.62,H*7,.019+r()*.088,'38,74,72',-.018);
       if(r()<.45)plain.mark(p,H*5,.041+r()*.095,'wash');
       if(r()<.31)dot(x,y,L*.79,.15+H*.81,.33+r()*.6,(r()-.5)*.037,'#fffdf1');
       else mark(p,H*1.61*wide,.11+r()*.41,r()<.4?'dry':'beam');
       if(r()<.41)mark([[x+L*.23,y+H*1.6],[x+L*.87,y+H]],H*1.1,r()*.47,'fine')
     }
   }
   // A few groups of broken highlights disappear at the far waterline.
   for(let i=0;i<76;i++){
     const x=9+r()*1030,y=38+r()**2*216;
     if(Math.abs(x-435)<139&&r()<.8)continue;
     dot(x,y,2+r()**2*(12+y*.051),.25+.63*r(),.2+r()*.65,-.019,'#fffef9')
   }
   landing(brush(point,2227));
   return {wash:bleed(wash,.83,.13),ripples:bleed(ripples,.35,.2),point:bleed(point,1,.21)}
 }
 function landing(b){
   const {r,pool,mark,shape,leaves}=b;
   pool(868,457,189,53,.47);
   // A rock lip below the willow roots and a mostly dry, broken edge.
   for(let i=0;i<28;i++){
     const x=725+r()*214,y=468+r()*27;
     mark([[x-64,y],[x-14,y-2],[x+26,y+1]],r()*4+.9,r()*.46,'dry')
   }
   for(const [x,y,w,h] of [[870,453,168,48],[798,454,84,28],[881,470,171,40],[758,469,66,20],[826,484,88,29],[899,501,138,57],[721,477,39,11],[677,481,23,6],[799,501,57,20]]){
     const p=[[x-w*.62,y],[x-w*.37,y-h*.69],[x-w*.16,y-h],[x+w*.31,y-h*.79],[x+w*.53,y-h*.48],[x+w*.63,y+1]];
     shape(p,'#c0c1b0');
     shape([p[0],p[1],[x+.03*w,y-h*.79],[x+w*.08,y-3]],'#6b7770');
     mark(p,4.3+r()*2,.88,'dry');
     mark([p[1],[x+.03*w,y-h*.79],[x+w*.17,y-h*.55],[x+w*.11,y-h*.18]],3,.74);
     for(let i=0;i<18;i++){
       let u=r(),l=x-w*.47+w*u;
       mark([[l+8,y-h*(.48+r()*.31)],[l-4,y-h*.26],[l-13,y-.2]],r()*11,.32+r()*.49,'dry')
     }
     mark([p[0],[x-w*.18,y+1.6],[x+w*.41,y-1]],4+r()*6,.82);
     if(h>12)leaves(x+w*.26,y-h*.74,w*.18,h*.21,.82)
   }
   for(const [x,y,H] of [[756,453,47],[801,437,62],[876,450,36],[829,479,41],[894,474,77]]){
     leaves(x,y,23,9,.86);
     for(let i=0;i<15;i++){
       let side=r()-.5,dx=side*77,h=H*(1.11-Math.abs(side))*(.32+r()*.72);
       mark([[x+r()*12,y],[x+dx*.26,y-h*.52],[x+dx*.72,y-h*.99],[x+dx,y-h*.91]],1+r()*3,.39+r()*.58,'bone')
     }
   }
 }
 // Reflections have a much lower spatial bandwidth than the ink above.
 // Precompute an anisotropic displacement field in water coordinates.
 // The source changes with the camera, the ripples stay on the water.
 function mirror(w,h,seed){
   const source=surf(w,h),s=source.getContext('2d',{willReadFrequently:true});
   const target=surf(w,h),c=target.getContext('2d'),data=c.createImageData(w,h);
   const r=rng(seed),grid=Float32Array.from({length:65536},()=>r()-.5);
   function n(x,y){
     const i=x|0,j=y|0,k=i+j*237;
     return mix(mix(grid[k&65535],grid[(k+1)&65535],x-i),
        mix(grid[(k+237)&65535],grid[(k+238)&65535],x-i),y-j)
   }
   const index=new Int32Array(w*h),gain=new Float32Array(w*h);
   for(let y=0,k=0;y<h;y++)for(let x=0;x<w;x++,k++){
     const u=y/h,wide=n(x*.019,y*.35),v=n(x*.068,y*.79),f=n(x*.154,y*.93);
     const a=wide+.53*v+.27*f;
     const X=x+Math.round((2+u*23)*(v+.49*wide));
     const Y=y+Math.round((4+u*35)*a);
     if(X<0||X>=w||Y<0||Y>=h)continue;
     index[k]=(Y*w+X)*4;
     gain[k]=sat((1-u)**.74*(.69+a*.68+v*.36+.39*n(x*.025,y*.15))*(.88+.19*r()))
   }
   function paint(ctx,x,y,d,fill){
     s.clearRect(0,0,w,h);
     s.save();fill(s);s.restore();
     const src=s.getImageData(0,0,w,h).data,dst=data.data;
     for(let i=0,j=0;i<index.length;i++,j+=4){
       const a=index[i];
       dst[j]=src[a];dst[j+1]=src[a+1];dst[j+2]=src[a+2];dst[j+3]=src[a+3]*gain[i]
     }
     c.putImageData(data,0,0);
     ctx.save();ctx.globalAlpha=d;ctx.drawImage(target,x,y);ctx.restore()
   }
   return paint
 }
 return {make,mirror}
})();
