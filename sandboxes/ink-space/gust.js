// Replacement impressions for the near willow and reeds, and only the
// broken edge of the arch reflection. The stem roots stay on the same paper.
const Gust=(()=>{
 const ink='#192f2d',light='#415b52';
 // Stem and tip take different arcs. 0 resting, 1 stir, 2 bend, 3 gust,
 // 4 spring back. The planner can hold or revisit any impression.
 const load=[0,.155,.46,.79,-.245],flick=[0,.34,.55,.91,-.145];
 function impression(x,y,w,h,paint){
   const s=surf(2*w,2*h),c=s.getContext('2d');
   c.setTransform(2,0,0,2,-2*x,-2*y);paint(c);
   return ctx=>ctx.drawImage(s,x,y,w,h)
 }
 function nib(c){
   function pen(path,width,d,tone=ink){
     const sides=[[],[]];
     for(let i=0;i<path.length;i++){
       const [x,y]=path[i],a=path[Math.max(0,i-1)],b=path[Math.min(path.length-1,i+1)];
       const u=b[0]-a[0],v=b[1]-a[1],r=width(i/(path.length-1))/(Math.hypot(u,v)||1);
       sides[0].push([x+v*r,y-u*r]);sides[1].push([x-v*r,y+u*r])
     }
     c.save();c.globalAlpha=sat(d);c.fillStyle=tone;c.beginPath();
     for(const p of sides[0].concat(sides[1].reverse()))c.lineTo(...p);
     c.closePath();c.fill();c.restore()
   }
   function brush(path,w,d,kind='dry',id=1){stroke(c,inkTexture(id,kind),path,w,d)}
   return {pen,brush}
 }
 // Integrate the changing tangent; the length does not grow with wind.
 function shoot(x,y,len,n,theta){
   const p=[[x,y]];
   for(let i=1;i<=n;i++){
     const a=theta((i-.5)/n);
     x+=cos(a)*len/n;y+=sin(a)*len/n;p.push([x,y])
   }
   return p
 }
 function willow(c,k){
   const {pen,brush}=nib(c),r=rng(6987),wind=load[k],tip=flick[k];
   const twig=[[777,85],[754,80],[741,81],[719,86],[705,94],[689,95],[677,98],[666,96],[648,101],[633,109]];
   brush(twig,5.1,.56,'dry');brush(twig,2.7,.82,'bone');
   pen(twig,t=>1.09*(1-t)+.13,.77);
   function tassel(j,len,dir,shade,phase,flex){
     const base=twig[j],bow=wind*flex;
     const stem=shoot(...base,len,56,t=>PI*.5+dir*Math.exp(-t*5.4)
       +.14*sin(8*t+phase)+.083*cos(14*t+phase)+bow*(.17+1.01*t)+.25*(tip-wind)*t);
     const vein=noise(r,7);
     pen(stem,t=>(.17+.58*(1-t))*(1+.22*vein(t)),shade);
     brush(stem,1.7,.61*shade,'fine');
     let n=0;
     // Leaves launch in pairs, with gaps between sprays.
     for(let i=5+Math.floor(3*r());i<55;i+=2+Math.floor(r()*3)){
       if(i>13&&i<45&&r()<.13){i+=3;continue}
       const [x,y]=stem[i],t=i/56;
       const side=(++n%2===0?1:-1),spread=(.2+r()*.52)*side;
       const L=(11+r()*13)*(.81+.26*t),a=r(),f=r();
       const leaf=shoot(x,y,L,10,u=>PI/2+spread*(1.18-u*1.23)+.19*sin(phase+t*8)
           +(.31+.7*t)*bow+tip*(.1+.48*u)+(.08+.15*f)*sin(u*5));
       const w=.63+a*1.12,alpha=shade*(.46+.5*f);
       pen(leaf,u=>w*sin(PI*u)**.86*(.86+.29*cos(PI*u)),alpha,a<.3?light:ink);
       brush(leaf,w*2.67,.5*alpha,'dry',n%3);
       if(a>.71)brush(leaf.slice(0,8),.78,.79*shade,'fine')
     }
   }
   tassel(7,72,.28,.53,4.2,.78);
   tassel(9,66,.58,.88,2,.91);
   tassel(8,118,.67,.76,1,1.13);
   tassel(4,104,.56,.88,2.8,.92);
   tassel(3,79,-.16,.71,4.1,1.11);
   tassel(5,116,.17,.88,4.6,1)
 }
 function reeds(c,k){
   const {pen,brush}=nib(c),r=rng(8277),wind=load[k],tip=flick[k];
   function plume(x,y,len,dir,bend,scale,grade){
     const p=shoot(x,y,len,47,t=>dir+bend*t**1.49+.081*sin(5.2*t)-wind*(.11*t+.79*t*t));
     pen(p,t=>scale*(1.12-.72*t),grade);
     brush(p,3.19*scale,.52*grade);
     const head=shoot(...p.at(-1),40*scale,25,t=>dir+bend-.045+t*.39-wind*.79-tip*.34*t);
     brush(head,16*scale,.57*grade,'wash');
     brush(head,5.4*scale,.79*grade,'dry');
     pen(head,t=>scale*(.56+.69*sin(t*PI)),.72*grade);
     for(let i=0;i<43;i++){
       const t=.03+.93*r(),s=i%2?1:-1,b=r(),u=dir+bend+.36*t-wind*.8-tip*.26;
       const filament=shoot(...head[Math.floor(24*t)],(8+r()*15)*(1.2-.52*t)*scale,7,
         f=>u+s*(.27+.86*b)*(1.06-f)+f*.25);
       pen(filament,f=>scale*(.11+.51*sin(PI*f)),grade*(.32+.52*r()),i%3===0?light:ink)
     }
     return p
   }
   const near=plume(31,447,142,-1.33,.98,1.14,.93);
   const far=plume(45,449,114,-1.21,1.24,.91,.8);
   for(let i=0;i<9;i++){
     let x=17+r()*42;
     brush([[x,449],[x+3,439+r()*5],[x+11,429+r()*7]],.9+r()*4,.55);
     brush([[x-3,449],[x+2,449.8],[x+12,448]],4,.33)
   }
   for(const [p,i,a,l,h,w] of [
      [near,9,-2.1,89,.65,2.2],[near,15,-.88,102,.99,2.36],
      [near,26,-1.61,69,.49,1.35],[far,6,-.47,108,.79,2.1],
      [far,17,-.77,79,1.13,2.6],[near,2,-1.38,92,.82,2.82]]){
     const q=shoot(...p[i],l,24,t=>a+h*t+sin(5*t)*.14-wind*(.35+t*.76)-tip*t*.18);
     pen(q,t=>w*(1.32-.77*t)*sin(PI*t)**.72,.81);
     brush(q,w*2.6,.62,'dry')
   }
 }
 function water(c,k,bg){
   const random=rng(852),{pen,brush}=nib(c),wind=[0,.41,.76,1,-.39][k];
   const power=Math.abs(wind),shear=[0,1.5,5,12,15][k];
   for(const side of [-1,1]){
     // Each streak only takes ink from one bank of the reflected opening.
     for(let i=0;i<34;i++){
       const t=.07+.89*random(),y=257+52*t,x=348+side*64*Math.sqrt(1-t*t)-shear;
       const l=11+57*random(),h=.21+random()*1.72;
       const shift=(random()-.37)*wind*(14+t*14),J=.12+random()*.88;
       const a=x-.52*l,b=x+.48*l;
       const path=[[a,y],[a+l*.31,y-h*.25],[b-l*.23,y+h*.41],[b,y-.16]];
       if(bg){
         c.save();c.beginPath();c.moveTo(a,y);
         c.bezierCurveTo(a+l*.29,y-h*1.69,b-l*.37,y+h*.05,b,y);
         c.bezierCurveTo(b-l*.27,y+h*1.38,a+l*.21,y+h*.57,a,y);c.clip();
         c.globalAlpha=.58+.41*power;
         c.drawImage(bg,-shift,0,900,500);c.restore()
       }
       pen(path,t=>h*.49*sin(PI*t),power*(.26+.43*J),i%3===0?'#2b4341':'#fffdf4');
       if(i%6===1)brush(path,2.26,.28*power,'dry')
     }
   }
 }
 function make(bg){
   const states=[0,1,2,3,4];
   // The five printed sheets need only their painted bounds.
   const branches=states.map(k=>{
     const left=[608,600,580,552,618][k];
     return impression(left,72,784-left,162,c=>willow(c,k))
   });
   const grasses=states.map(k=>{
     const top=[302,298,278,262,308][k];
     return impression(0,top,182,458-top,c=>reeds(c,k))
   });
   const shadows=states.map(k=>k?impression(230,254,212,60,c=>water(c,k,bg)):()=>{});
   return {
     draw(c,willowState=0,reedState=0){branches[willowState](c);grasses[reedState](c)},
     reflection(c,state=0){shadows[state](c)}
   }
 }
 return {make}
})();
