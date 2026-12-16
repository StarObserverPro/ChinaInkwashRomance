// The planner can see a subject. The hand receives only a starting position,
// velocity commands, vertical effort and roll. Nothing pulls it to a target.
const Hand=(()=>{
 const bell=x=>Math.exp(-x*x);
 const turn=(a,b)=>Math.atan2(a[0]*b[1]-a[1]*b[0],dot(a,b));
 // Optional score indexed by travel, not by the number of guide segments.
 // Each row gives position, relative pace, pressure gain and extra roll.
 function rhythmAt(rows,u,k){
   let j=1;
   while(j<rows.length-1&&rows[j][0]<u)j++;
   const a=rows[j-1],b=rows[j],t=sat((u-a[0])/(b[0]-a[0]));
   return mix(a[k],b[k],t*t*(3-2*t))
 }
 function plan(p){
   const {path,width,key,kind,gesture:g}=p;
   const score=g.rhythm;
   if(score&&(score.length<2||score[0][0]!==0||score.at(-1)[0]!==1||
      score.some((a,i)=>a.length!==4||a.some(v=>!Number.isFinite(v))||
      a[1]<.22||a[2]<0||(i&&a[0]<=score[i-1][0]))))throw Error('Invalid rhythm '+key);
   const r=rng(hash('wrist|'+key)),signed=()=>r()*2-1;
   const wash=kind==='wash',cut=kind==='dry',leaf=kind==='bone'&&g.belly>.42;
   const span=path.slice(1).reduce((d,b,i)=>d+norm(sub(b,path[i])),0);
   // Discard small intermediate stations. Keep the change of bearing of a
   // corner, but do not issue a command to pass through that point.
   const runs=[];
   let start=path[0];
   for(let j=1;j<path.length;j++){
     const b=path[j],v=sub(b,start),L=norm(v);
     if(L<1e-6)continue;
     if(!score&&j+1<path.length&&L<span/8&&dot(unit(v),unit(sub(path[j+1],b)))>.72)continue;
     const n=runs.length,dir=unit(v),angle=n?turn(runs[n-1].dir,dir):0;
     if(n)runs[n-1].stop=angle;
     runs.push({dir,L,angle,stop:0});start=b
   }
   // A slower, supported wrist damps unintended lateral drift, effort
   // changes and roll. It never compares a position with a guide point.
   const control=sat(g.control??0),fling=sat(g.fling??0);
   const drift=1-.68*control+.35*fling,effort=1-.58*control+.24*fling;
   const pace=g.pace??(.98+.22*signed()),load=g.load??1;
   const flick=leaf?1.55:g.tail==='tip'?1.23:1;
   const speed=score?Math.min(1.45,.45+.18*Math.sqrt(width))*pace:
     Math.max(1.1,Math.min(8,span/38,Math.sqrt(width)*.84))*pace;
   const give=Math.min(span*.07,width*.76+span*.015)*drift;
   // Each phrase costs time. Feed-forward drive integrates to an approximate
   // distance. Deliberate lateral force is applied before the wrist rotates.
   const drive=[],lean=g.lean??signed(),beat=g.beat??signed();
   let along=0;
   for(let i=0;i<runs.length;i++){
     const {dir,L,angle,stop}=runs[i];
     const bend=i?angle:0,swing=stop;
     const slow=sat(Math.abs(bend)*.85),brake=sat(Math.abs(swing)*.85);
     // A slower passage takes more contact ticks. Integrate reciprocal
     // pace so that a sustained change survives distance normalisation.
     let duration=1;
     if(score){
       duration=0;
       for(let j=0;j<8;j++)duration+=.125/rhythmAt(score,(along+L*(j+.5)/8)/span,1)
     }
     const steps=Math.max(3,Math.round(L*duration/speed*(1+.12*signed())+2.5*(slow+brake)));
     const arch=signed(),bias=signed(),lift=signed();
     // A change of grip acts on the handle for several ticks. The two
     // components need not peak together, and leave a different pressure
     // history even when their net transverse impulse happens to cancel.
     const events=[];
     const beats=Math.round(steps/(wash?30:leaf?20:16));
     for(let n=0;n<beats;n++){
       events.push({at:steps*(n+.23+.6*r())/beats,duration:1.1+r()*2.5,
         turn:signed(),push:signed(),twist:signed()})
     }
     const velocities=[];
     let dist=0;
     for(let j=0;j<steps;j++){
       const a=(j+.5)/steps,u=(along+L*a)/Math.max(span,.001);
       const v=(1-.64*slow*bell(a*steps/3)-.69*brake*bell((1-a)*steps/3))
         *(1-.44*bell(u/.065))*(1+(flick-1)*u**3)*(1+.27*arch*(2*a-1));
       const speedWeight=score?Math.max(.05,v)*rhythmAt(score,u,1):v;
       velocities.push(speedWeight);dist+=speedWeight
     }
     let l=0;
     for(let j=0;j<steps;j++){
       const a=(j+.5)/steps,f=velocities[j]/dist,u=(along+L*(l+f*.5))/span;
       l+=f;
       const pre=brake*bell((1-a)*steps/3.2),post=slow*bell(a*steps/3);
       let push=0,veer=0,twist=0;
       for(const e of events){
         const age=(j-e.at)/e.duration;
         push+=e.push*bell(age);veer+=e.turn*age*bell(age*.78);twist+=e.twist*bell(age-.7)
       }
       const drag=1+(wash?.012:.015)*bias*drift;
       const fore=f*L*drag,side=f*(give*L/span*(lean*(2.9-5.3*u)+beat*(1.4-7*u+6*u*u))
         +Math.min(give,L*.09)*(arch*(1-2*a)*1.7+bias*.35));
       const steer=(score?0:!cut?.63:.38)*(Math.sign(swing)*pre-Math.sign(bend)*post)
          +veer*(wash?.15:leaf?.29:cut?.71:.46)*drift;
       // Carry the old direction out of a bend and anticipate the next.
       // No new starting position, no correction towards the end point.
       let dx=dir[0]*fore-dir[1]*(side+steer*fore),dy=dir[1]*fore+dir[0]*(side+steer*fore);
       if(score){
         const before=runs[i-1]?.dir||dir,after=runs[i+1]?.dir||dir;
         dx+=.34*fore*((after[0]-dir[0])*pre+(before[0]-dir[0])*post);
         dy+=.34*fore*((after[1]-dir[1])*pre+(before[1]-dir[1])*post)
       }
       const pa=sat(u<g.peak?u/Math.max(.01,g.peak):(1-u)/Math.max(.01,1-g.peak));
       const depth=1-g.belly*(1-(.1+.9*Math.sin(pa*PI*.5)));
       const accents=(wash?.08:leaf?.12:cut?.26:.21)*(bell((u-.13)/.075)+beat*bell((u-.76)/.15)
           -(1-beat*.65)*bell((u-.36-.12*lean)/.095)+lift*.59);
       const entry=sat(u/(g.headSpan??(score?Math.min(.14,2*width/span):.14)));
       const exit=sat((1-u)/(g.tailSpan??(score?Math.min(.23,3.5*width/span):.27)));
       const land=g.head==='tip'?entry:g.head==='press'?(.56+.56*sat(6*entry)):g.head==='round'?.49+.51*sat(3.3*entry):1;
       const rise=g.tail==='tip'?exit**.86:g.tail==='split'?.38+.62*exit:g.tail==='round'?.66+.34*sat(4*exit):1;
       const pressure=load*Math.max(.11,depth+accents*effort+(wash?.12:leaf?.25:cut?.52:.36)*push*effort+.14*post-.26*pre)*land*rise;
       const roll=g.side+twist*(wash?.15:leaf?.29:.6)*effort+.24*lean*(.5-u)*drift+.16*arch*(1-2*a)*effort+.52*(post*Math.sign(bend)-pre*Math.sign(swing));
       drive.push(score?{dx,dy,pressure:pressure*rhythmAt(score,u,2),roll:roll+rhythmAt(score,u,3),u}:
         {dx,dy,pressure,roll,u});
     }
     along+=L
   }
   // Shoulder and elbow lead a sustained movement. Exchange *velocity*
   // between neighbouring ticks; preserve total impulse in each direction.
   // Little is exchanged through a deliberate stop or acute reversal.
   if(score){
     const fx=new Float64Array(drive.length),fy=fx.slice();
     for(let k=0;k<(g.swingTicks??10);k++){
       for(let j=1;j<drive.length;j++){
         const a=drive[j-1],b=drive[j];
         const d=Math.hypot(a.dx,a.dy)*Math.hypot(b.dx,b.dy);
         const w=.225*sat(.65+.55*(a.dx*b.dx+a.dy*b.dy)/(d||1));
         fx[j]=w*(b.dx-a.dx);fy[j]=w*(b.dy-a.dy)
       }
       for(let j=1;j<drive.length;j++){
         drive[j-1].dx+=fx[j];drive[j].dx-=fx[j];
         drive[j-1].dy+=fy[j];drive[j].dy-=fy[j]
       }
     }
   }
   return {origin:path[0].slice(0,2),drive,width,key,kind,head:g.head,tail:g.tail,dry:g.dry,
     flex:g.flex??1,rate:speed,span,drift,stability:effort};
 }
 // Discrete damped springs. Positions and velocities persist across every
 // change of direction. Tufts on the trailing side carry less ink and slip
 // later. Lifting relaxes the load at a different time for each tuft.
 function write({origin,drive,width,key,kind,head,tail,dry,flex,rate,span,drift=1,stability=1},take=0){
   // Independent realisation of an already chosen motor programme. A new
   // seating of the brush changes compliance, friction and motor effort.
   const env=rng(hash('paper|'+key+'|'+take));
   const effort=noise(env,7),rotation=noise(env,6),pull=noise(env,8);
   if(take)flex*=.85+.34*env();
   const r=rng(hash('bristles|'+key+(take?'|'+take:''))),grain=noise(r,9),wash=kind==='wash';
   const count=Math.min(55,Math.max(15,Math.round(9+Math.sqrt(width)*5)));
   const tufts=[];
   for(let j=0;j<count;j++){
     const k=(j+.35+.3*r())/count,b=2*k-1,clump=grain(k);
     tufts.push({index:j,b,clump,trim:r(),ink:.94+.23*r()+.14*clump,slip:.74+.29*r()+.15*clump,
       x:0,y:0,vx:0,vy:0,exposure:r(),broken:0,gap:0})
   }
   const N=drive.length,steps=[],widths=new Float32Array(N);
   let [x,y]=origin,vx=0,vy=0,z=0,vz=0,roll=0;
   let tx=0,ty=0,wet=1;
   for(let i=0;i<N;i++){
     let {dx,dy,pressure,roll:spin,u}=drive[i];
     if(take){
       const angle=rotation(u)*.085*drift;
       const v=dx;
       dx-=dy*angle;dy+=v*angle;
       pressure*=1+.24*effort(u)*stability;spin+=.37*pull(u)*stability
     }
     // The wrist drives velocity. In particular, no position servo at the end.
     const gain=1-Math.exp(-(kind==="bone"?.57:.84)/flex);
     vx+=gain*(dx-vx);vy+=gain*(dy-vy);
     x+=vx;y+=vy;
     const speed=Math.hypot(vx,vy),v=speed/(rate+.0001);
     if(!i){tx=vx/(speed||1);ty=vy/(speed||1);roll=spin;z=pressure*(head==="press"?1.1:.86)}
     vz=.37*vz+.45*(pressure-z);z=Math.max(0,z+vz);
     roll+=.32*(spin-roll);
     const curl=tx*vy-ty*vx;
     const follow=1-Math.exp(-.72/(flex*(.57+z)));
     tx+=follow*(vx/(speed||1)-tx);ty+=follow*(vy/(speed||1)-ty);
     const mag=Math.hypot(tx,ty)||1;tx/=mag;ty/=mag;
     const drag=Math.min(width*.28,span*.04)*z*flex;
     const force=Math.min(1.42,z*(1.12-.16*Math.min(2,v)));
     const diameter=width*(wash?.7:.63)*force;
     const yaw=Math.min(.82,Math.max(-.82,roll*.7+curl/(rate+.1)*.45));
     const split=sat(dry*4)*(tail==='split'?sat((u-.57)/.43):head==='split'?sat(1-u/.23):0);
     let lo=1e8,hi=-1e8;
     const segments=[];
     wet*=Math.exp(-speed/Math.max(span,1)*(.055+.44*dry));
     const tooth=sat(dry*3.4)*sat((v+.57*u-.72*force)*.84);
     for(const f of tufts){
       const {b,clump,slip,trim}=f;
       const limit=(.08+.53*trim+.33*Math.abs(b))*(.26+.5*split);
       const contact=tail==='tip'?sat((pressure-.006*(trim+Math.abs(b)))*14):sat((pressure-limit+.43-.37*split)*3);
       // Separation grows with tangential pull. Wet fibres come together
       // again under compression. The tip and belly have different compliance.
       const tension=sat(.55*v+.28*roll*b+.56*u-.45*force);
       f.gap+=.29*((dry*(.023+.21*tension)+.31*split)*(clump+.83*(trim-.5)+.75*f.broken)-f.gap);
       const opening=f.gap;
       const gather=tail==='tip'?sat((1-u)*6):1;
       const thrust=Math.max(.01,force)*(.08*clump+.095*(trim-.5));
       const across=diameter*.5*(b+gather*opening)+width*.15*force*roll;
       const sweep=-drag*slip+diameter*(.34*b*yaw+thrust-.12*b*b-.06*b*split);
       const aimX=x-ty*across+tx*sweep,aimY=y+tx*across+ty*sweep;
       if(!i){f.x=aimX-vx;f.y=aimY-vy}
       const x0=f.x,y0=f.y;
       const stiffness=Math.min(.88,(.59+.25*(1-z))*slip/flex);
       const friction=1/(1+.32*z*(1.1-slip)+.025*r());
       f.vx=(.29*f.vx+stiffness*(aimX-f.x))*friction;
       f.vy=(.29*f.vy+stiffness*(aimY-f.y))*friction;
       f.x+=f.vx;f.y+=f.vy;
       const walk=Math.hypot(f.vx,f.vy);
       const pale=sat(.52*(Math.abs(roll)+b*roll));
       const rough=wash?0:dry;
       // Temporary loss of contact. Adjacent bristles dry at different rates.
       f.exposure+=walk/Math.max(3,width)*(.54+r()*.85);
       if(f.exposure>1){f.exposure%=1;f.broken=(r()-.44)*1.22}
       const deficit=rough*(1.28*v+1.21*u-1.38*force+.85*clump+1.15*f.broken+1.08*(trim-.5)-.25);
       const supply=sat(1.12-deficit-split*(trim+.03));
       f.ink+=.072*(wet-f.ink)-.007*force*supply*(.45+rough);
       const ink=sat((.81+.45*force-.23*v)*f.ink*(1-.94*pale)*supply*(.93+.12*trim+.11*clump));
       const spread=wash?.044:.007;
       const rad=Math.max(0,(.7+.59*trim+.23*clump)*diameter/count*(1.22+.22*force-.87*rough-.36*tension*rough)
         +width*force*spread*(1-rough))*(.6+.4*contact);
       // Intermittent catches on the paper, strongest on the unloaded
       // side. When a bunch lifts it leaves a dry gap until it lands.
       const loss=tooth*sat(dry*1.78)*sat(.33+f.broken+.47*trim+.32*pale);
       const a=ink*contact*sat(1.14-loss*(.82+.65*trim));
       if(a>.005&&rad>.001){
         const offset=(f.y-y)*tx-(f.x-x)*ty;
         if(a>.085){lo=Math.min(lo,offset-rad);hi=Math.max(hi,offset+rad)}
         segments.push({x0,y0,x:f.x,y:f.y,rad,a,tuft:f.index,side:b})
       }
     }
     widths[i]=Math.max(0,hi-lo)/width;
     steps.push({x,y,z,u,roll,speed,tx,ty,segments})
   }
   return {steps,N,widths,dry,wash,width,key}
 }
 return {plan,write}
})();
