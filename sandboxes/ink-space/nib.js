// A raster is a record of all contacts so far. The paper has no access to
// planning points. Replaying a time prefix leaves the earlier deposits intact.
const Nib=(()=>{
 const deposit=p=>Hand.write(Hand.plan(p),p.take||0);
 function imprint(a,trace,W,H,scale,x0,y0,start,end){
   const {wash,steps}=trace;
   for(let i=start;i<end;i++)for(const s of steps[i].segments){
     const x=(s.x0-x0)*scale,y=(s.y0-y0)*scale,dx=(s.x-s.x0)*scale,dy=(s.y-s.y0)*scale;
     const d2=dx*dx+dy*dy||1;
     const R=s.rad*scale;
     const blur=.62+R*(wash?.86:.12);
     const rad=R+.63*blur;
     const l=Math.max(0,Math.floor(x+Math.min(dx,0)-rad)),r=Math.min(W,Math.ceil(x+Math.max(dx,0)+rad));
     const t=Math.max(0,Math.floor(y+Math.min(dy,0)-rad)),b=Math.min(H,Math.ceil(y+Math.max(dy,0)+rad));
     for(let j=t;j<b;j++)for(let k=l;k<r;k++){
       const X=k+.5-x,Y=j+.5-y,u=sat((X*dx+Y*dy)/d2);
       const d=(X-u*dx)**2+(Y-u*dy)**2;
       if(d>rad*rad)continue;
       const pixel=j*W+k;
       const edge=sat((rad-Math.sqrt(d))/blur);
       const layer=s.a*edge*sat(R*2.35);
       const prev=a[pixel]/255;
       a[pixel]=255*(Math.max(prev,layer)+(R<.55?.72:.16)*Math.min(prev,layer)*(1-Math.max(prev,layer)));
     }
   }
 }
 function grain(a,opacity,{dry,wash},W,scale,x0,y0){
   const ox=Math.round(x0*scale),oy=Math.round(y0*scale);
   for(let i=0;i<a.length;i++)if(a[i]){
     let h=Math.imul((i%W)+ox,374761393)+Math.imul(Math.floor(i/W)+oy,668265263);
     h=Math.imul(h^(h>>>13),1274126177);h=((h^(h>>>16))>>>0)/4294967296;
     const f=a[i]/255;
     a[i]=255*opacity*sat(f+(h-.5)*(.064+dry*(.82-.66*f))*(wash?.42:1)*sat(f*5))
   }
   return a
 }
 function print(opacity,trace,W,H,scale,progress=1,x0=0,y0=0){
   const a=new Uint8ClampedArray(W*H);
   imprint(a,trace,W,H,scale,x0,y0,0,Math.min(trace.N,Math.floor(trace.N*progress)));
   return grain(a,opacity,trace,W,scale,x0,y0)
 }
 // Keep a running, untextured footprint. Each tuft is deposited once.
 function sequence(opacity,trace,W,H,scale,x0,y0,n){
   const a=new Uint8ClampedArray(W*H);
   return Array.from({length:n},(_,i)=>{
     imprint(a,trace,W,H,scale,x0,y0,Math.floor(trace.N*i/n),Math.floor(trace.N*(i+1)/n));
     return imageOf(grain(a.slice(),opacity,trace,W,scale,x0,y0),W,H)
   })
 }
 // The spatial viewer transports a cached print. Turns on the study sheet
 // and scanned images use direct paper contact, without a UV strip.
 function texture(p){
   const key='hand|'+p.key+'|'+p.kind+'|'+JSON.stringify(p.gesture);
   if(!stock.has(key)){
     if(stock.size>=560)stock.delete(stock.keys().next().value);
     const long=!p.level||p.length>3.8;
     const N=long?740:300,H=long?122:64;
     const q={...p,width:H/2,opacity:1,path:[[.012*N,H/2],[1.018*N,H/2]]};
     const a=print(1,deposit(q),N,H,1),img=imageOf(a,N,H,1,p.kind==='wash');
     img.penSpan=2;stock.set(key,img)
   }
   return stock.get(key)
 }
 // Fit an actual print into a box without changing its aspect ratio.
 function bounds(trace){
   let l=Infinity,t=Infinity,r=-Infinity,b=-Infinity;
   for(const step of trace.steps)for(const s of step.segments){
     const d=s.rad*1.8+2;
     l=Math.min(l,s.x0-d,s.x-d);t=Math.min(t,s.y0-d,s.y-d);
     r=Math.max(r,s.x0+d,s.x+d);b=Math.max(b,s.y0+d,s.y+d)
   }
   if(!Number.isFinite(l))return [0,0,1,1];
   return [Math.floor(l),Math.floor(t),Math.ceil(r)-Math.floor(l),Math.ceil(b)-Math.floor(t)]
 }
 function paint(c,p,trace,scale=2,done=1){
   const [x,y,w,h]=trace.bounds??=bounds(trace);
   const W=Math.ceil(w*scale),H=Math.ceil(h*scale);
   if(done===1&&trace.image&&trace.image.width===W&&trace.image.height===H){
     c.drawImage(trace.image,x,y,w,h);return
   }
   const result=imageOf(print(p.opacity,trace,W,H,scale,done,x,y),W,H,1,p.kind==='wash');
   if(done===1)trace.image=result;
   c.drawImage(result,x,y,w,h)
 }
 function imageOf(a,W,H,opacity=1,green=false){
   const canvas=surf(W,H),ctx=canvas.getContext('2d'),data=ctx.createImageData(W,H);
   for(let j=0;j<a.length;j++)if(a[j]){
     const i=j*4;
     data.data[i]=green?28:19;data.data[i+1]=green?42:26;data.data[i+2]=green?37:25;
     data.data[i+3]=a[j]*opacity;
   }
   ctx.putImageData(data,0,0);return canvas
 }
 function arc(path){
   const t=[0];
   for(let i=1;i<path.length;i++)t.push(t.at(-1)+norm(sub(path[i],path[i-1])));
   return t.map(x=>x/Math.max(1e-8,t.at(-1)))
 }
 function corners(path){
   const t=arc(path),out=[];
   for(let i=1;i<path.length-1;i++){
     if(dot(unit(sub(path[i],path[i-1])),unit(sub(path[i+1],path[i])))<.72)out.push(t[i])
   }
   return out
 }
 return {bounds,sequence,paint,deposit,imageOf,texture,print,arc,corners}
})();
