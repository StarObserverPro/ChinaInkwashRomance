// Choose a gesture once in model space. The camera only clips the resulting pen.
// This stage estimates width and ink analytically, without rendering each proposal.
function dressModel(m,seed){
  const edge=p=>!p.level || (p.base!=='wash' && /窗[\d-]|通风|柱|棂|格|枋|楣|门槛/.test(p.id));
  const rib=p=>/棂|^垄/.test(p.id);
  const members=[],eaves=new Map();
  const records=m.pens.map(p=>{
    if(/^檐[\d-]/.test(p.id))eaves.set(p.f,p);
    let distance=0,prev=null;
    const turns=[],segments=[];
    for(let i=1;i<p.path.length;i++){
      const a=p.path[i-1],b=p.path[i],v=sub(b,a),len=norm(v);
      if(!len)continue;
      const dir=mul(v,1/len);
      if(prev&&dot(prev,dir)<.85)turns.push(distance/p.length);
      const segment={p,a,len,dir};
      segments.push(segment);
      if(edge(p)||rib(p))members.push(segment);
      distance+=len;
      prev=dir;
    }
    return {p,turns,segments};
  });
  // Points on the same building member remain contacts even if a view hides it.
  function joint(p,point,dir){
    let ink=0;
    for(const s of members){
      if(s.p===p||Math.abs(dot(dir,s.dir))>.86)continue;
      const x=point[0]-s.a[0],y=point[1]-s.a[1],z=point[2]-s.a[2];
      const t=x*s.dir[0]+y*s.dir[1]+z*s.dir[2];
      const extra=t-Math.max(0,Math.min(s.len,t));
      const gapSquared=x*x+y*y+z*z-t*t+extra*extra;
      if(gapSquared<(.32*(s.p.width+p.width))**2)ink+=s.p.opacity*s.p.width/p.width;
    }
    return ink;
  }
  // Preserve a white channel between overlapping parallel bars or tile seams.
  function spacing(p,line){
    let gap=Infinity;
    for(const s of members){
      if(s.p===p||s.p.f!==p.f||Math.abs(dot(line.dir,s.dir))<.96)continue;
      const d=sub(s.a,line.a),t=dot(d,line.dir),end=t+s.len*dot(s.dir,line.dir);
      if(Math.min(t,end)>=line.len||Math.max(t,end)<=0)continue;
      gap=Math.min(gap,norm(sub(d,mul(line.dir,t)))-.34*s.p.width);
    }
    return gap;
  }
  const tipStrength={tip:.06,round:.68,press:1,cut:.85,split:.28};
  const endings=Object.keys(tipStrength);
  const dryLevel={bone:.18,beam:.30,fine:.12,wash:.05,dry:.72};
  const slant={bone:.13,beam:.64,fine:.09,wash:.52,dry:.56};
  for(const {p,turns,segments} of records){
    if(!segments.length)continue;
    const frame=edge(p),thin=rib(p),wash=p.base==='wash',rough=p.base==='dry';
    const closed=norm(sub(p.path[0],p.path.at(-1)))<.001;
    const start=closed?1:frame?joint(p,p.path[0],segments[0].dir):0;
    const finish=closed?1:frame?joint(p,p.path.at(-1),segments.at(-1).dir):0;
    const room=thin?spacing(p,segments[0]):Infinity;
    const beam=/^檐[\d-]|^横11$/.test(p.id);
    const eave=thin&&eaves.get(p.f);
    const lead=eave?eave.width*eave.opacity*(1-.35*(eave.gesture?.dry??.33)):0;
    const kind=beam?'beam':(frame||thin?p.base:p.kind);
    const dryness=beam?.33:dryLevel[kind];
    const angle=slant[kind];
    const belly=turns.length?.09:rough?.32:thin?.16:.12;
    const direction=p.f?.n[0]<0?-1:1;
    const head=start ? (start>1.5 ? .66 : .9) : (rough ? .82 : wash ? .52 : .72);
    const tail=finish ? (finish>1.5 ? .65 : .83) : (rough ? .25 : wash ? .50 : .14);
    const random=rng(hash(seed+'|mount|'+p.id));
    let best=Infinity,chosen;
    for(let i=0;i<20;i++){
      // Stratify by entry. The remaining dimensions vary independently.
      const first=endings[i%5],last=endings[Math.floor(random()*5)];
      const dry=sat(dryness+(random()-.5)*.42);
      const side=direction*sat(angle+(random()-.5)*.58);
      const swell=sat(belly+(random()-.5)*.4),peak=.2+.55*random();
      const width=p.width*(.79+.39*random()),opacity=sat(p.opacity*(.87+.19*random()));
      const pressure=1-.35*dry;
      const load=pressure*width*opacity/(p.width*p.opacity);
      const stopCost=(cap,goal,joined)=>{
        const support=tipStrength[cap]*load;
        return (support-goal)**2+(joined&&support<.33?.9:0);
      };
      const jointCost=stopCost(first,head,start)+stopCost(last,tail,finish);
      const blankCost=Math.max(0,(.36*width+.36*p.width-room)/p.width);
      const bodyCost=(swell-belly)**2+(side*direction-angle)**2+(dry-dryness)**2;
      // A secondary seam must not outweigh the main eave.
      const emphasis=thin?Math.max(0,lead?pressure*width*opacity/lead-.55:width*opacity/p.width-.85):0;
      const loss=2*jointCost+3*blankCost**2+bodyCost+emphasis**2+
        (peak-(rough?.30:.45))**2*.3+2*(load-(1-.35*dryness))**2;
      if(loss<best){
        best=loss;
        chosen={kind,width,opacity,gesture:{head:first,tail:last,peak,belly:swell,dry,side,turns}};
      }
    }
    Object.assign(p,chosen);
    p.note=turns.length?'在转角稍顿，让前后两段相接':
      beam?(m.cube?'前棱提重，行笔中留出飞白':'长檐提重，行笔中留出飞白'):
      thin?'控制笔腹宽度，给相邻细线留缝':
      start&&finish?'两端接住相邻构件，交会处少积墨':
      wash?'铺开淡墨，留出勾线的分量':
      rough?'起处着力，逐渐放松，露出枯痕':
      start?'起笔搭住已有线条，梢头渐提':
      finish?'收笔接住邻线':'行笔稳住粗细，末段提锋';
  }
  return m;
}
