// The texture is indexed by original brush travel, never by camera position.
// The bristle field only depends on the seed. Changing pressure keeps the same paper noise.
const Nib=(()=>{
 const fields=new Map();
 function field(key,N,H){
   const id=key+'|'+N;
   if(fields.has(id))return fields.get(id);
   const r=rng(hash('毫'+key)),wave=noise(r,5),pull=noise(r,10),pulse=noise(r,41);
   const filaments=noise(r,97),clumps=noise(r,21),dryness=noise(r,6);
   const creases=Array.from({length:15},()=>[.12+.73*r(),.1+.79*r(),.035+.21*r(),.005+.023*r(),r()]);
   const t=[];
   for(let x=0;x<N;x++){
     const u=(x+.5)/N;
     const live=creases.filter(a=>Math.abs(a[1]-u)<a[2]);
     t.push([wave(u),pull(u),pulse(u),dryness(u),live])
   }
   const obj={t,filaments,clumps};
   if(fields.size>=40)fields.delete(fields.keys().next().value);
   fields.set(id,obj);return obj
 }
 function end(d,mode,span){
   if(d<0)return 0;
   const x=sat(d/span);
   switch(mode){
    case 'tip':return x**.88;
    case 'round':return Math.sqrt(1-(1-sat(3.1*x))**2);
    case 'press':return Math.min(1,.56+6*x)+.19*Math.exp(-((x-.24)**2)/.029);
    case 'split':return .24+.76*Math.sqrt(x);
    default:return 1;
   }
 }
 function deposit(p,small=false,light=false){
   const g=p.gesture,N=small?156:light?268:528,H=small?36:light?52:96;
   const {t,filaments,clumps}=field(p.key,N,H);
   const alpha=new Uint8ClampedArray(N*H),widths=new Float32Array(N);
   const {peak,belly,dry,side,turns=[]}=g;
   const wash=p.kind==='wash',rough=p.kind==='dry'||p.kind==='beam';
   const grit=wash?.42:rough?1.22:.82,rand=rng(hash('纹'+p.key));
   const headSpan=g.headSpan||.18,tailSpan=g.tailSpan||.34;
   const fst=g.head==='tip',lst=g.tail==='tip';
   for(let x=0;x<N;x++){
     const u=(x+.5)/N,[s,q,b,v,gaps]=t[x];
     const pa=u<peak?u/peak:(1-u)/(1-peak);
     const arch=.32+.68*Math.pow(sin(PI*.5*pa),.94);
     let turn=0;
     for(const j of turns)turn+=Math.exp(-(((j-u)/.036)**2));
     const thick=.686*mix(1,arch,belly)*(1+grit*(.115*s+.065*q+.037*b)+turn*.19);
     const drift=grit*(.078*s+.044*q+.021*b)+side*.06*(1-arch);
     const wet=.99+.13*v+.1*turn-.12*u-.29*dry*u;
     let range=0;
     for(let y=0;y<H;y++){
       const random=rand(),z=(y+.5)/H*2-1,strokeV=(z-drift)/thick;
       const a=u-(fst?0:side*.021*strokeV),b0=1-u+(lst?0:side*.012*strokeV);
       const w=end(a,g.head,headSpan)*end(b0,g.tail,tailSpan);
       if(w<.002)continue;
       const k=strokeV/w;
       if(Math.abs(k)>1.32)continue;
       const pos=.5+.424*k+.019*q+.011*s+.005*b;
       const f=filaments(pos),cl=clumps(pos);
       const dist=1-Math.abs(k)+grit*(.04*f+.045*cl+.021*b+.04*(random-.5));
       const coverage=sat(.52+dist/(wash?.36:.105));
       let gap=0;
       for(let j=0;j<gaps.length;j++){
         const [at,where,len,spread,amount]=gaps[j];
         gap+=sat((1-Math.abs(pos-at)/spread)*3)*sat((1-Math.abs(u-where)/len)*4)*(.8+amount)
       }
       const cut=(g.tail==='split'?sat((u-.66)/.34):g.head==='split'?sat(1-u/.2):0)*sat(dry*6);
       const ragged=sat(1-(dry+.69*cut)*(1.26*f+.77*cl+.55*(random-.38)+1.47*gap+.3*u));
       const ink=sat(wet*(1-.55*(Math.abs(side)+side*k))*(.99+.13*cl+.09*f+.14*(random-.5)));
       const value=sat(coverage*ink*ragged+.077*Math.exp(-Math.abs(dist)*7)*(1-dry));
       alpha[y*N+x]=255*value;
       range+=sat(value*3)
     }
     widths[x]=range/H
   }
   return {N,H,alpha,widths}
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
 function texture(p){
   const key='sweep|'+p.key+'|'+p.kind+'|'+JSON.stringify(p.gesture);
   if(!stock.has(key)){
     if(stock.size>=560)stock.delete(stock.keys().next().value);
     const {alpha,N,H}=deposit(p,false,p.length!==undefined&&p.level>0&&p.length<3.8||p.role&&!p.length);
     stock.set(key,imageOf(alpha,N,H,1,p.kind==='wash'))
   }
   return stock.get(key)
 }
 function arc(path){
   const t=[0];
   for(let i=1;i<path.length;i++)t.push(t.at(-1)+norm(sub(path[i],path[i-1])));
   return t.map(x=>x/Math.max(1e-8,t.at(-1)))
 }
 // Map the texture through a joined strip. A turn uses a shared cross-section
 // to avoid a gap at the outer corner and double inking at the inner corner.
 function print(p,tex,W,H,scale,progress=1){
   const buffer=new Uint8ClampedArray(W*H);
   const {N,H:M,alpha}=tex;
   const path=p.path,travel=arc(path),sections=[];
   let prev;
   function triangle(a,b,c){
     const ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1];
     const det=ux*vy-uy*vx;
     if(Math.abs(det)<1e-6)return;
     const l=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),r=Math.min(W,Math.ceil(Math.max(a[0],b[0],c[0])));
     const t=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),bt=Math.min(H,Math.ceil(Math.max(a[1],b[1],c[1])));
     for(let y=t;y<bt;y++)for(let x=l;x<r;x++){
       const dx=x+.5-a[0],dy=y+.5-a[1];
       const s=(dx*vy-dy*vx)/det,q=(dy*ux-dx*uy)/det;
       if(s<-.00001||q<-.00001||s+q>1.00001)continue;
       const u=(1-s-q)*a[2]+s*b[2]+q*c[2],v=(1-s-q)*a[3]+s*b[3]+q*c[3];
       if(u>progress)continue;
       const tx=sat(u)*(N-1.001),ty=sat(v)*(M-1.001),i=tx|0,j=ty|0,idx=i+j*N;
       const a0=mix(alpha[idx],alpha[idx+1],tx-i),a1=mix(alpha[idx+N],alpha[idx+N+1],tx-i);
       buffer[y*W+x]=Math.max(buffer[y*W+x],mix(a0,a1,ty-j)*p.opacity)
     }
   }
   for(let i=0;i<path.length;i++){
     let dir=i<path.length-1?unit(sub(path[i+1],path[i])):prev;
     const tangent=prev?unit(add(prev,dir)):dir;
     const span=.5*p.width/Math.max(.57,dot(tangent,dir));
     const [x,y]=path[i];
     const pair=[-1,1].map(sign=>[(x-sign*span*tangent[1])*scale,(y+sign*span*tangent[0])*scale,travel[i],(sign+1)/2]);
     if(i){
       const [a,b]=sections.at(-1);
       triangle(a,b,pair[0]);triangle(pair[0],b,pair[1])
     }
     sections.push(pair);prev=dir;
     if(travel[i]>=progress)break
   }
   return buffer
 }
 function corners(path){
   const t=arc(path),out=[];
   for(let i=1;i<path.length-1;i++){
     if(dot(unit(sub(path[i],path[i-1])),unit(sub(path[i+1],path[i])))<.72)out.push(t[i])
   }
   return out
 }
 return {deposit,imageOf,texture,print,arc,corners}
})();
