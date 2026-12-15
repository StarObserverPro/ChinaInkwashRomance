// Work in one virtual sheet at a fixed resolution. The viewport changes
// only the scale of the resulting ink, never the duration of a command.
function paperPen(p,i,seed,w,h){
  const kind=p.kind, broad=kind==='dry'||kind==='wash';
  const width=p.width*320*(broad?1.64:2.32);
  const path=p.path.map(([x,y])=>[x*w,y*h]);
  const gesture=p.gesture??{head:broad?'press':'round',tail:kind==='dry'?'split':'tip',
    side:broad?.55:.18,dry:({wash:.04,dry:.66,beam:.3,bone:.16,fine:.12})[kind],peak:.42,belly:broad?.33:.2};
  return {path,kind,width,key:i+seed,opacity:p.opacity,gesture}
}
const paperCache=new WeakMap();
function layPaper(c,p,i,seed,w,h,progress){
  let m=paperCache.get(p);
  if(!m){
    const q={...paperPen(p,i,seed,w,h),take:1};
    m={q,trace:Nib.deposit(q)};paperCache.set(p,m)
  }
  Nib.paint(c,m.q,m.trace,4,progress)
}
// Choose gestures on the existing proof in drawing order. Only earlier marks
// may affect a choice, so a longer budget cannot rewrite the first ten marks.
function dressPaper(scan,seed=19,sourceWidth=1,sourceHeight=1){
  const scale=320/Math.max(1,sourceWidth,sourceHeight);
  const W=Math.round(sourceWidth*scale),H=Math.round(sourceHeight*scale);
  const earlier=[],caps=['tip','round','press','cut','split'];
  const support={tip:.18,round:.81,press:1,cut:.96,split:.48};
  const dryness={bone:.15,fine:.10,beam:.28,wash:.04,dry:.71};
  const slant={bone:.10,fine:.06,beam:.52,wash:.46,dry:.61};
  for(const [i,p] of (scan.proof||[]).entries()){
    const path=p.path.map(([x,y])=>[x*W,y*H]), turns=Nib.corners(path);
    const broad=p.kind==='wash'||p.kind==='dry';
    const width=p.width*320*(broad?1.64:2.32);
    const segments=[];
    for(let j=1;j<path.length;j++){
      const a=path[j-1],b=path[j],v=sub(b,a);
      if(norm(v))segments.push({a,b,dir:unit(v),len:norm(v),width,broad,opacity:p.opacity});
    }
    if(!segments.length)continue;
    const longest=segments.reduce((a,b)=>a.len>b.len?a:b);
    // Meet a transverse edge anywhere along it. An existing wash is not a joint.
    function capGoal(point,tangent,goal){
      let contact=0;
      for(const s of earlier){
        if(s.broad)continue;
        const d=sub(point,s.a),k=dot(d,s.dir);
        const distance=norm(sub(d,mul(s.dir,Math.min(s.len,Math.max(0,k)))));
        const near=sat(1-distance/(1+.6*(width+s.width)));
        const crossing=1-Math.abs(dot(tangent,s.dir));
        contact=Math.max(contact,near*(.35+.65*crossing)*(.5+.5*s.opacity));
      }
      return mix(goal,broad?.28:.91,contact);
    }
    const head=capGoal(path[0],segments[0].dir,p.kind==='fine'?.32:broad?.86:.72);
    const tail=capGoal(path.at(-1),segments.at(-1).dir,p.kind==='dry'?.45:.15);
    // Which side of the longest run is already crowded? Leave its edge lighter.
    const {dir,a,len}=longest,normal=[-dir[1],dir[0]];
    let pressure=0;
    for(const s of earlier){
      if(s.broad||Math.abs(dot(dir,s.dir))<.92)continue;
      const d=sub(s.a,a),u=dot(dir,d),v=dot(dir,sub(s.b,a));
      const overlap=Math.min(len,Math.max(u,v))-Math.max(0,Math.min(u,v));
      if(overlap<=0)continue;
      const gap=dot(normal,d);
      pressure+=Math.sign(gap)*sat(1-Math.abs(gap)/(width+s.width+1))*overlap/len*s.opacity;
    }
    const crowd=sat(Math.abs(pressure)*2);
    const sign=Math.sign(pressure)||1;
    const side=sign*mix(slant[p.kind],.83,crowd);
    const dry=sat(dryness[p.kind]+crowd*.13);
    const belly=turns.length?.07:broad?.44:mix(.38,.09,sat(len/72));
    const peak=turns.length?Math.max(.2,Math.min(.7,turns[0])):.41;
    const r=rng(hash(seed+'|paper|'+i)),candidates=[];
    // Stratify the five cap shapes, vary pressure and ink, then test the two
    // best estimates against the actual bristle field at both ends of the pen.
    for(let k=0;k<15;k++){
      const first=caps[k%5],last=caps[(k+2*Math.floor(k/5))%5];
      const g={head:first,tail:last,turns,peak:.2+.5*r(),belly:sat(belly+.5*r()-.25),
        dry:sat(dry+.44*r()-.22),side:Math.max(-1,Math.min(1,side+.68*r()-.34))};
      const loss=(g.side-side)**2+(g.dry-dry)**2+(g.belly-belly)**2+.5*(g.peak-peak)**2;
      const estimate=loss+2*((head-support[first])**2+(tail-support[last])**2);
      candidates.push({g,loss,estimate});
    }
    let best=Infinity;
    for(const {g,loss} of candidates.sort((a,b)=>a.estimate-b.estimate).slice(0,2)){
      const {widths,N}=Nib.deposit({path,width,kind:p.kind,key:i+seed,gesture:g});
      const windowSize=Math.max(1,Math.ceil(N*.06));
      const endWidth=offset=>{
        let sum=0;
        for(let j=0;j<windowSize;j++)sum+=widths[offset+j];
        return sum/(windowSize*.686);
      };
      const score=loss+2*((head-endWidth(0))**2+(tail-endWidth(N-windowSize))**2);
      if(score<best){best=score;p.gesture=g}
    }
    earlier.push(...segments);
  }
  return scan;
}
