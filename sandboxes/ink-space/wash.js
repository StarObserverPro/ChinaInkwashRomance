// Transport is deliberately separate from motion. The clock can be changed
// while replaying the same contact positions, pressure and roll by step.
const Wash=(()=>{
 const F=n=>new Float32Array(n);
 const limit=(n,a,b)=>Math.max(a,Math.min(b,n));
 const smooth=x=>sat(x)*sat(x)*(3-2*sat(x));
 function stroke(mark,take=1,opts={}){
   const g=mark.gesture,command=Hand.plan(mark);
   const trace=Hand.write(command,take);
   const water=opts.water??mark.water??(mark.kind==='wash'?.91:limit(.74-.8*g.dry,.15,.8));
   const clock=opts.clock||(()=>1), speedScale=opts.speed??mark.tempo??1;
   const density=opts.density??mark.opacity;
   const penWidth=mark.width;
   const supply=rng(hash('feed|'+mark.key+'|'+take));
   const wetNoise=noise(supply,7), dragNoise=noise(supply,9);
   const tufts=Array.from({length:55},(_,i)=>{
     const u=(i+.5)/Math.min(55,Math.max(15,Math.round(9+Math.sqrt(mark.width)*5)));
     const load=sat(water*(.93+.12*supply()+.16*wetNoise(u)));
     return {load,bridge:load,reach:load,group:dragNoise(u),hold:supply(),on:load>.34}
   });
   let history=0,elapsed=0,reserve=water;
   const rich=mark.kind==='wash';
   for(const step of trace.steps){
     const {z,u,segments}=step;
     const timeScale=speedScale*clock(u);
     const dt=1/timeScale;
     const v=step.speed/command.rate*timeScale;
     const dwell=limit(1/Math.max(.15,v),.19,4);
     const s0=elapsed;elapsed+=dt;
     history+=Math.min(1,.38*dt)*(dwell-history);
     // A longer residence feeds the footprint. Its supply is finite.
     reserve=Math.max(.016*water,reserve-(.11+.24*(1-water))*z*dt/trace.N);
     let count=0,left=0,right=0,contact=0;
     for(const s of segments){
       const t=tufts[s.tuft],k=s.side;
       const velocity=Math.hypot(s.x-s.x0,s.y-s.y0)/command.rate*timeScale;
       const where=sat(k*step.roll);
       const refill=reserve*(1+.24*t.group-.33*where);
       const a=1-Math.exp(-.23*dt);
       t.load+=a*(refill-t.load)-.007*z*(1+.5*where)*dt;
       t.load=sat(t.load);
       // Different filling and retreat time scales approximate a pinning window.
       // These are dimensionless contact states, not measured contact angles.
       const need=.08+.165*velocity+.11*where+.14*t.group+.12*t.hold-.13*z;
       const feed=t.load*(.77+.29*dwell);
       t.reach+=sat(.41*dt)*(sat(.47+1.64*(feed-need))-t.reach);
       const release=t.reach<t.bridge?.14:.38;
       t.bridge+=sat(dt*release)*(t.reach-t.bridge);
       if(t.on&&t.bridge<.21)t.on=false;
       else if(!t.on&&t.bridge>.46)t.on=true;
       const supply=sat((t.on?.55:.035)+.57*t.reach+.23*t.bridge);
       const catchUp=sat(t.load*history*.95);
       const land=sat(.04+1.09*t.bridge+.44*catchUp);
       const spread=(.67+.53*land+.23*catchUp)*(rich?1.02:1);
       const previous=s.a;
       s.rad*=spread*(.52+.48*supply);
       s.a=sat(previous*(.8+.31*land+.11*history)*supply);
       // Preserve directional streaks when several tufts lose contact together.
       if(s.a<.038)s.a=0;
       const amount=s.a*s.rad;
       if(k<0)left+=amount;else right+=amount;
       contact+=t.bridge;count++
     }
     Object.assign(step,{start:s0,end:elapsed,v,left,right,
       connected:count?contact/count:0,water:sat((.51+.26*history+.22*z)*reserve)})
   }
   trace.width=penWidth;trace.dry=1-water;
   trace.elapsed=elapsed;trace.water=water;trace.density=density;
   return trace
 }
 // Only the first, immobilized fraction lives at full paper resolution.
 // A coarse grid holds surface water, damp fibres, mobile and bound pigment.
 function paper(w=760,h=480,scale=1,pitch=4,seed=1307){
   const W=Math.round(w*scale),H=Math.round(h*scale);
   const cell=Math.round(scale*pitch),nx=Math.ceil(W/cell),ny=Math.ceil(H/cell),n=nx*ny;
   const fixed=F(W*H),top=F(n),damp=F(n),free=F(n),bound=F(n),permeability=F(n),grain=F(n);
   const r=rng(seed);
   const waterChange=F(n),inkChange=F(n);
   const initialized=F(n);
   let total=0,added=0,drained=0;
   for(let j=0;j<n;j++){
     permeability[j]=.49+.5*r();
     grain[j]=.7+.6*r()
   }
   function transfer(i,j){
     const wi=top[i],wj=top[j],minW=Math.min(wi,wj);
     if(wi+wj<.00005)return;
     const k=.5*(permeability[i]+permeability[j]);
     const diff=(wi-wj)*k*(.088+.067*sat(minW*1.65));
     waterChange[i]-=diff;waterChange[j]+=diff;
     // An upwind flux carries pigment. A separate exchange is possible only
     // where neighbouring cells have mobile surface water in common.
     const drag=diff>0?free[i]/(.065+wi):free[j]/(.065+wj);
     const wet=sat(minW*2.3);
     const ink=diff*.84*drag+(free[i]-free[j])*k*.091*wet;
     inkChange[i]-=ink;inkChange[j]+=ink
   }
   function advance(ticks){
     for(let tick=0;tick<ticks;tick++){
       waterChange.fill(0);inkChange.fill(0);
       for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
         const j=y*nx+x;
         if(x+1<nx)transfer(j,j+1);
         if(y+1<ny)transfer(j,j+nx)
       }
       for(let j=0;j<n;j++){
         const film=top[j]+waterChange[j],wet=damp[j],ink=free[j]+inkChange[j];
         if(film+wet+ink<1e-10)continue;
         const wick=film*grain[j]*mix(.106,.019,sat(wet*1.6));
         const evap=film*.014+wet*.018;
         top[j]=film*.986-wick;damp[j]=wet*.982+wick;drained+=evap;
         const set=ink*mix(.208,.018,sat(film*1.65+wet*.29))*grain[j];
         bound[j]+=set;free[j]=ink-set
       }
     }
   }
   function dry(){
     for(let i=0;i<n;i++){
       bound[i]+=free[i];free[i]=0;
       drained+=top[i]+damp[i];top[i]=damp[i]=0
     }
   }
   function deposit(mark,trace,progress=1){
     const [l,t,bw,bh]=trace.bounds??=Nib.bounds(trace);
     const x=Math.max(0,Math.floor(l*scale)),y=Math.max(0,Math.floor(t*scale));
     const a=Math.min(W,Math.ceil((l+bw)*scale))-x,b=Math.min(H,Math.ceil((t+bh)*scale))-y;
     if(a<=0||b<=0)return;
     const mask=Nib.print(1,trace,a,b,scale,progress,x/scale,y/scale);
     const end=Math.floor(trace.N*progress);
     // A sparse footprint look-up interpolates local dwell within this stroke.
     const local=F(n),weight=F(n);
     const f=scale/cell;
     for(let q=0;q<end;q++){
       const s=trace.steps[q];
       for(const seg of s.segments){
         const dx=(seg.x-seg.x0)*f,dy=(seg.y-seg.y0)*f;
         const runs=Math.max(1,Math.ceil(Math.abs(dx)+Math.abs(dy)));
         for(let i=0;i<=runs;i++){
           const px=(seg.x0*f+dx*i/runs)|0,py=(seg.y0*f+dy*i/runs)|0;
           if(px<0||px>=nx||py<0||py>=ny)continue;
           const j=py*nx+px;
           local[j]+=s.water;weight[j]++
         }
       }
     }
     initialized.fill(0);
     const volume=F(n),pigment=F(n);
     for(let v=0;v<b;v++){
       const row=Math.floor((v+y)/cell)*nx;
       for(let u=0;u<a;u++){
         if(!mask[v*a+u])continue;
         const cover=mask[v*a+u]/255,j=row+Math.floor((u+x)/cell);
         const water=weight[j]?local[j]/weight[j]:trace.water*.83;
         const spread=sat(.8*top[j]+.45*damp[j]+.8*water-.158);
         const mobile=sat(.028+.889*spread**1.38);
         const mass=cover*(trace.density**1.09)*(trace.wash?.78:2.17);
         fixed[(v+y)*W+u+x]+=mass*(1-mobile);
         pigment[j]+=mass*mobile;
         volume[j]+=water*(.34+.94*cover);
         total+=mass;initialized[j]=1
       }
     }
     for(let j=0;j<n;j++)if(initialized[j]){
       const amount=volume[j]/(cell*cell);
       top[j]+=amount;free[j]+=pigment[j]/(cell*cell);added+=amount
     }
   }
   function lay(mark,take=1,opts={}){
     const trace=stroke(mark,take,opts);
     deposit(mark,trace);return trace
   }
   const boundInk=()=>Float32Array.from(free,(v,i)=>v+bound[i]);
   function read(g,x,y){
     const X=limit(x,0,nx-1.001),Y=limit(y,0,ny-1.001),a=X|0,b=Y|0,j=b*nx+a;
     return mix(mix(g[j],g[j+1],X-a),mix(g[j+nx],g[j+nx+1],X-a),Y-b)
   }
   function picture(mode='ink'){
     if(mode==='water'){
       const layer=surf(nx,ny),ctx=layer.getContext('2d'),pix=ctx.createImageData(nx,ny);
       for(let i=0;i<n;i++){
         const a=1-Math.exp(-top[i]*1.5),b=1-Math.exp(-damp[i]*1.9),j=4*i;
         pix.data[j]=mix(mix(249,193,b),26,a);
         pix.data[j+1]=mix(mix(246,116,b),103,a);
         pix.data[j+2]=mix(mix(235,51,b),110,a);
         pix.data[j+3]=255
       }
       ctx.putImageData(pix,0,0);
       return layer
     }
     const out=surf(W,H),c=out.getContext('2d'),pix=c.createImageData(W,H);
     const ink=boundInk(),rand=rng(181);
     for(let y=0;y<H;y++)for(let x=0;x<W;x++){
       const i=y*W+x,j=4*i,u=(x+.5)/cell-.5,v=(y+.5)/cell-.5;
       const grit=rand()+rand()-1,dx=grit*.19+(read(grain,u*.71,v*.79)-1)*1.47;
       const dy=(rand()-.5)*.29+(read(permeability,u,v)-.75)*1.32;
       const loose=read(ink,u+dx,v+dy);
       const deep=1-Math.exp(-(fixed[i]+loose*(1+.19*grit)));
       // A moving plate carries ink coverage only. Paper stays with the viewer.
       if(mode==='plate'){
         pix.data[j]=14;pix.data[j+1]=23;pix.data[j+2]=23;
         pix.data[j+3]=255*deep;continue
       }
       pix.data[j]=249-235*deep+grit*5;
       pix.data[j+1]=246-223*deep+grit*5;
       pix.data[j+2]=235-212*deep+grit*5;
       pix.data[j+3]=255
     }
     c.putImageData(pix,0,0);return out
   }
   function stats(){
     const sum=a=>a.reduce((s,v)=>s+v,0);
     const visible=sum(fixed)+(sum(free)+sum(bound))*cell*cell;
     return {total,visible,added,accounted:sum(top)+sum(damp)+drained,
       mobile:sum(free)*cell*cell,fixed:sum(fixed)+sum(bound)*cell*cell}
   }
   return {w,h,W,H,scale,nx,ny,cell,fixed,top,damp,free,bound,deposit,lay,dry,advance,picture,stats}
 }
 return {paper,stroke,smooth}
})();
