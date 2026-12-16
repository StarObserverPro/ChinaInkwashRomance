// A stroke is written once. Store bristle envelopes, the travelled time and
// the depth of each portion. The camera never re-solves a hand trajectory.
const TurnInk=(()=>{
 const ease=(a,b,u)=>Wash.smooth((u-a)/(b-a));
 function camera(a,p,d=600){
   const ca=cos(a),sa=sin(a),cp=cos(p),sp=sin(p);
   function project([x,y,z]){
     const h=z*ca-x*sa,k=d/(d-h*cp+y*sp);
     return [(x*ca+z*sa)*k,(y*cp+h*sp)*k,k]
   }
   return project
 }
 function build(m){
   const t=Wash.stroke(m),arc=Nib.arc(m.path),dry=m.kind==='dry';
   const points=[],r=rng(m.key+122);
   let i=1;
   for(let j=0;j<t.N;j++){
     const s=t.steps[j];
     while(i<arc.length-1&&s.u>arc[i])i++;
     const f=sat((s.u-arc[i-1])/(arc[i]-arc[i-1]||1));
     const p=between(m.path[i-1],m.path[i],f),q=between(m.xyz[i-1],m.xyz[i],f);
     const dx=s.x-p[0],dy=s.y-p[1],a=m.axes||[0,1];
     q[a[0]]+=dx;q[a[1]]+=dy;
     let lo=1e6,hi=-1e6,av=0,n=0;
     for(const u of s.segments)if(u.a>.04){
       const y=(u.y-s.y)*s.tx-(u.x-s.x)*s.ty;
       lo=Math.min(lo,y-u.rad);hi=Math.max(hi,y+u.rad);av+=u.a;n++
     }
     if(!n){hi=lo=0}
     const w=Math.min(.97*m.width,Math.max(0,(hi-lo)/2));
     points.push({q,w:w*(dry?.85:1)*(.96+.08*r()),off:(lo+hi)*.5,u:(j+1)/t.N,
       ink:av/Math.max(1,n),grain:r()})
   }
   // The old, mobile ink lies in the local wash plane. Only this small
   // bounded print is diffused, keeping the sheet, sky and other marks dry.
   let stain=null;
   if(m.turnOut||m.stain){
     const scale=4,radius=m.stain||Math.min(6,1.7*m.width+1),pad=Math.ceil(2*radius);
     const [x0,y0,w0,h0]=Nib.bounds(t),x=x0-pad,y=y0-pad,w=w0+2*pad,h=h0+2*pad;
     const raw=Nib.imageOf(Nib.print(1,t,w*scale,h*scale,scale,1,x,y),w*scale,h*scale,1,true);
     const a=m.axes||[0,1],z=m.xyz[0].slice();
     z[a[0]]+=x-m.path[0][0];z[a[1]]+=y-m.path[0][1];
     const end=z.slice(),bottom=z.slice();
     end[a[0]]+=w;bottom[a[1]]+=h;
     stain={pic:Damp.spread(raw,radius*scale,m.key),origin:z,end,bottom}
   }
   if(dry)for(const p of points){
     p.fibres=new Float32Array(14);
     for(let k=1;k<=13;k++)
       p.fibres[k]=.058*sin(27*p.u+k*7)+.039*sin(54*p.u+k*3)+.023*sin(118*p.u+k)
   }
   return {m,points,stain}
 }
 function draw(c,art,project,s,wet,grow=true){
   const {m,points,stain}=art,progress=m.turnIn?(grow?ease(...m.turnIn,s):1):1;
   if(progress<=0)return 0;
   const melt=m.turnOut?(grow?ease(...m.turnOut,s):1):0;
   const opacity=m.opacity*(m.show?m.show(s):1);
   if(stain&&wet>0){
     const v=m.turnOut?melt:(m.tint??1);
     if(v>.001){
       const a=project(stain.origin),b=project(stain.end),d=project(stain.bottom);
       c.save();c.globalAlpha=sat(opacity*wet*v*(m.turnOut?1.37:.68));
       c.transform(b[0]-a[0],b[1]-a[1],d[0]-a[0],d[1]-a[1],a[0],a[1]);
       c.drawImage(stain.pic,0,0,1,1);c.restore()
     }
   }
   const alpha=opacity*(1-melt*(1-.09*wet));
   if(alpha<.004)return progress;
   const n=Math.max(2,Math.ceil(points.length*progress)),xy=[];
   for(let i=0;i<n;i++)xy.push(project(points[i].q));
   const dry=m.kind==='dry',wash=m.kind==='wash';
   for(let i=0;i<n;i++){
     const p=xy[i],a=xy[Math.max(0,i-1)],b=xy[Math.min(i+1,n-1)],u=points[i];
     const x=b[0]-a[0],y=b[1]-a[1],len=Math.sqrt(x*x+y*y)||1;
     const size=Math.sqrt(p[2]);p[3]=-y/len*size;p[4]=x/len*size;
     p[5]=u.w*(.69+.31*u.ink);p[6]=u.off*.48;
     p[0]+=p[3]*p[6];p[1]+=p[4]*p[6]
   }
   c.fillStyle=m.color||(wash?'#394e49':'#142422');
   function band(left,right,f,k,tuft=0){
     // Shared gaps make the fibres break into clusters rather than a comb.
     function split(j){
       return tuft?points[j].fibres[tuft]:0
     }
     c.globalAlpha=sat(alpha*f);c.beginPath();
     for(let i=0;i<n;i++){
       const p=xy[i],w=p[5]*(left+split(i)+(k?points[i].grain*k:0));
       c.lineTo(p[0]+p[3]*w,p[1]+p[4]*w)
     }
     for(let i=n-1;i>=0;i--){
       const p=xy[i],w=p[5]*(right+split(i)-(k?points[i].grain*k:0));
       c.lineTo(p[0]+p[3]*w,p[1]+p[4]*w)
     }
     c.closePath();c.fill()
   }
   if(wash){
     band(-1.36,1.35,.075,.08);band(-1.17,1.13,.12,.05);band(-1.01,.96,.145,.06);
     band(-.82,.78,.34,.07);band(-.68,.42,.29,.08)
   }else if(dry){
     band(-1,1,.12,.21);
     for(let i=0;i<13;i++){
       const v=.5+.5*cos(131*m.key+3.34*i),l=-.99+i*.152+.091*sin(i*17);
       band(l,l+.06+.17*v,.21+.46*v,.135,i+1)
     }
   }else{
     band(-1.05,1.07,.24,.025);band(-.91,.86,.87,.035);band(-.74,.31,.47,.03)
   }
   c.globalAlpha=1;
   return progress
 }
 return {camera,build,draw,ease}
})();
