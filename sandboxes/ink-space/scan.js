/* Two-scale contour tracing and seeded short-horizon stroke selection, all in paper space. */
(() => {
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  // The detector keeps the full chain as evidence. Pass only widely spaced
  // local means to the hand. A bend costs the same travel as an open run.
  function cues(points, travel, start, end, spacing) {
    const count=Math.max(1,Math.round((travel[end]-travel[start])/spacing));
    const step=(travel[end]-travel[start])/count, path=[points[start]];
    let i=start;
    for(let k=1;k<count;k++){
      const t=travel[start]+k*step, radius=step*.52;
      while(i<end&&travel[i]<t-radius)i++;
      let x=0,y=0,sum=0;
      for(let j=i;j<=end&&travel[j]<t+radius;j++){
        const weight=1-Math.abs(travel[j]-t)/radius;
        x+=weight*points[j][0];y+=weight*points[j][1];sum+=weight;
      }
      if(sum>0)path.push([x/sum,y/sum]);
    }
    path.push(points[end]);
    return path;
  }

  window.scanInk = function(source, seed=19, limit=80) {
    const scale=320/Math.max(source.width,source.height,1);
    const w=Math.round(source.width*scale), h=Math.round(source.height*scale), n=w*h;
    if (Math.min(w,h)<6) return {strokes:[],examined:0,trials:0};
    const c=document.createElement('canvas'); c.width=w; c.height=h;
    const ctx=c.getContext('2d');
    ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
    ctx.imageSmoothingQuality='high';ctx.drawImage(source,0,0,w,h);
    const rgb=ctx.getImageData(0,0,w,h).data, gray=new Float32Array(n);
    for (let i=0;i<n;i++) gray[i]=.2126*rgb[4*i]+.7152*rgb[4*i+1]+.0722*rgb[4*i+2];
    if(gray.every(v=>v===gray[0]))
      return {strokes:[],examined:0,trials:0};
    const xy=i=>[i%w,Math.floor(i/w)], candidates=[];
    const out=(x,y)=>x<1||y<1||x>=w-1||y>=h-1;
    function add(path,support,level,kind,width,opacity,role,score) {
      const norm=path.map(([x,y])=>[(x+.5)/w,(y+.5)/h]);
      candidates.push({support,score,stroke:{path:norm,kind,width:width/320,role,opacity,level}});
    }
    // Reward visible supports from the four outer margins at the coarsest level.
    const sil=new Uint8Array(n);
    for(let axis of [0,1]) for(let i=0;i<(axis?w:h);i++) for(let sign of [-1,1]){
      const m=axis?h:w;
      for(let k=0;k<m;k++){
        const j=sign===1?k:m-1-k, index=axis?j*w+i:i*w+j;
        if(gray[index]<198){
          for(let d=-4;d<=4;d++) if(j+d>=0 && j+d<m) sil[index+d*(axis?w:1)]=1;
          break;
        }
      }
    }
    const dirs=[];
    for (let dy=-2;dy<=2;dy++) for (let dx=-2;dx<=2;dx++) {
      const r=Math.hypot(dx,dy);
      if(r && r<=2.25) dirs.push([dx,dy,dx/r,dy/r,r]);
    }
    for (const coarse of [true,false]) {
      const l=gray.slice(), tmp=gray.slice(), dx=new Float32Array(n),dy=new Float32Array(n),g=new Float32Array(n);
      for(let pass=0;pass<(coarse?5:1);pass++) {
        for(let i=1;i<n-1;i++) tmp[i]=i%w && i%w<w-1 ? (l[i-1]+2*l[i]+l[i+1])*.25 : l[i];
        for(let i=w;i<n-w;i++) l[i]=(tmp[i-w]+2*tmp[i]+tmp[i+w])*.25;
      }
      for(let i=w;i<n-w;i++) {
        const a=l[i+1]-l[i-1],b=l[i+w]-l[i-w],s=Math.hypot(a,b);
        dx[i]=a/(s||1);dy[i]=b/(s||1);g[i]=s;
      }
      const active=new Uint8Array(n), seeds=[];
      for(let i=2*w;i<n-2*w;i++) {
        if(i%w<2||i%w>=w-2||g[i]<(coarse?5:11)) continue;
        const j=Math.round(dx[i])+Math.round(dy[i])*w;
        if(g[i]>=g[i-j]&&g[i]>g[i+j]) {active[i]=1;seeds.push(i);}
      }
      function follow(i,sign) {
        const chain=[];let tx=-dy[i]*sign,ty=dx[i]*sign;
        while(true) {
          let best=0,j=0,ux,uy;
          for(const [a,b,vx,vy,r] of dirs) {
            const k=i+a+b*w;
            if(!active[k]||out(i%w+a,Math.floor(i/w)+b))continue;
            const along=vx*tx+vy*ty, side=dx[i]*dx[k]+dy[i]*dy[k];
            if(along<-.12||side<-.22)continue;
            const score=1.4*along+side+.25*Math.min(1,g[k]/40)-1.05*(r-1);
            if(score>best) {best=score;j=k;ux=vx;uy=vy;}
          }
          if(!j)return chain;
          i=j;active[i]=0;chain.push(i);tx=ux;ty=uy;
        }
      }
      seeds.sort((a,b)=>g[b]-g[a]);
      for(const start of seeds) {
        if(!active[start]) continue;
        active[start]=0;
        const ids=[...follow(start,-1).reverse(),start,...follow(start,1)];
        if(ids.length<(coarse?12:6))continue;
        const pts=ids.map(xy), travel=[0], last=ids.length-1;
        for(let i=1;i<=last;i++){
          const [x,y]=pts[i], [u,v]=pts[i-1];
          travel.push(travel[i-1]+Math.hypot(x-u,y-v));
        }
        // Break at an abrupt local turn or when the hand needs another pass.
        // A continuous arc may turn through any total angle.
        const passLength=coarse?240:84, shortest=coarse?11:5;
        for(let first=0;first<last;) {
          let end=first+1;
          while(end<last){
            const len=travel[end]-travel[first];
            if(len>=passLength&&travel[last]-travel[end]>shortest)break;
            if(len>=shortest&&end-first>=5&&end+5<=last){
              const [x,y]=pts[end], [u,v]=pts[end-5], [a,b]=pts[end+5];
              if((x-u)*(a-x)+(y-v)*(b-y)<.18*Math.hypot(x-u,y-v)*Math.hypot(a-x,b-y))break;
            }
            end++;
          }
          const len=travel[end]-travel[first];
          if(len>=shortest) {
            const seg=ids.slice(first,end+1);
            let power=0,outer=0,continuity=0;
            for(let i=first+1;i<=end;i++){
              const a=ids[i-1],b=ids[i],ds=travel[i]-travel[i-1];
              power+=ds*clamp((g[a]+g[b])/(coarse?180:290),0,1);
              outer+=ds*(sil[a]+sil[b])*.5;
              // Discount jumps and conflicting normals, ignoring small rotations.
              continuity+=Math.min(ds,Math.SQRT2)*clamp((dx[a]*dx[b]+dy[a]*dy[b])/.8,0,1);
            }
            power/=len;outer/=len;continuity/=len;
            const level=coarse&&len>=26 ? 0 : len>=15 ? 1 : 2;
            const role=['循大轮廓转折','顺明暗交界勾线','提锋补小转折'][level];
            const score=Math.pow(len,.77)*(.21+power)*(coarse?1.24:1)*(1+2.35*Math.sqrt(outer))*(.34+.66*continuity);
            add(cues(pts,travel,first,end,coarse?13:6),seg,level,level===0?'bone':level===1?'beam':'fine',
                [1.19,.92,.66][level]*(.85+.5*power),.29+.64*power,role,score);
          }
          first=end;
        }
      }
      if (!coarse)continue;
      // The longest dark chord through each sample suggests the direction of a broad stroke.
      const probes=Array.from({length:16},(_,i)=>[Math.cos(i*Math.PI/16),Math.sin(i*Math.PI/16)]);
      for(let y=5;y<h-4;y+=7) for(let x=5;x<w-4;x+=7) {
        const p=y*w+x;
        if(l[p]>178)continue;
        const chord=([a,b],cap)=>{
          const side=s=>{
            let i=0;
            for(;i<cap;i++) {
              const X=Math.round(x+a*s*(i+1)),Y=Math.round(y+b*s*(i+1));
              if(out(X,Y)||l[X+Y*w]>Math.min(190,l[p]+58)) break;
            }
            return i;
          };
          return [side(-1),side(1)];
        };
        let best=0,pair,axis,strength=0,xx=0,yy=0,xy2=0;
        for(let v=-6;v<=6;v+=2)for(let u=-6;u<=6;u+=2){
          if(out(x+u,y+v))continue;
          const k=p+u+w*v, gx=gray[k+1]-gray[k-1],gy=gray[k+w]-gray[k-w];
          xx+=gx*gx;yy+=gy*gy;xy2+=gx*gy;
        }
        for(const d of probes) {
          const q=chord(d,34),len=q[0]+q[1];
          const align=(xx*d[1]**2+yy*d[0]**2-2*xy2*d[0]*d[1])/(xx+yy||1);
          const merit=len*(.035+align**4*4.5);
          if(merit>strength){strength=merit;best=len;pair=q;axis=d;}
        }
        if(best<12)continue;
        const [a,b]=axis, breadth=chord([-b,a],8), width=1+2*Math.min(...breadth);
        if(width<3)continue;
        const line=[];
        for(let i=-pair[0];i<=pair[1];i++)line.push(Math.round(x+a*i)+w*Math.round(y+b*i));
        const ink=1-l[p]/255, wash=width>8;
        add([xy(line[0]),xy(line.at(-1))],line,best>=25?1:2,wash?'wash':'dry',
            Math.min(14,width*.78),(.16+.51*ink)*(wash?.73:1),wash?'沿暗面铺淡墨':'横锋擦出暗带',
            Math.sqrt(best*width)*ink);
      }
    }

    // Compare short bundles against the existing marks. Scores concern image coverage only.
    let state=seed>>>0,trials=0;
    const rand=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296);
    const masks=[new Uint8Array(n),new Uint8Array(n)],strokes=[],early=new Uint8Array(n);
    const broad=s=>s.kind==='wash'||s.kind==='dry';
    candidates.sort((a,b)=>b.score-a.score);
    while(strokes.length<limit) {
      const count=strokes.length, depth=count<10?0:count<30?1:2;
      const wash=count>=10&&count%4===2;
      const pool=[];
      for(const mode of [depth, 3]) {
       for(const c of candidates) {
        const wide=broad(c.stroke);
        if(c.used||c.stroke.level>mode||(mode<3 && wide!==wash))continue;
        const mask=mode===0?early:masks[+wide],fresh=c.support.filter(i=>!mask[i]);
        if(fresh.length<c.support.length*(mode===0?.59:.36)){if(mode)c.used=true;continue;}
        const joins=depth?0:[c.support[0],c.support.at(-1)].filter(i=>{
          const [x,y]=xy(i);
          for(let a=-11;a<=11;a+=11)for(let b=-11;b<=11;b+=11)
            if(!out(x+a,y+b)&&early[i+a+b*w])return true;
          return false;
        }).length;
        pool.push({c,fresh,value:c.score*(fresh.length/c.support.length)**(depth?1.35:.7)*(1+.9*joins*joins)});
        if(pool.length===18) break;
       }
       if(pool.length)break;
      }
      if(!pool.length)break;
      let pick,max=-1;
      for(let i=0;i<32;i++) {
        const a=pool[Math.floor(rand()**2*pool.length)],b=pool[Math.floor(rand()*pool.length)];
        const set=new Set(a.fresh), unique=b.fresh.filter(k=>!set.has(k)).length;
        const score=a.value*(.9+.2*rand())+.23*b.value*unique/b.fresh.length;
        trials++;
        if(score>max){max=score;pick=a.c;}
      }
      pick.used=true;
      const s=pick.stroke, wide=broad(s), r=wide?Math.ceil(s.width*245):2;
      for(const i of pick.support) {
        const [x,y]=xy(i);
        if(depth===0)for(let dy=-7;dy<=7;dy++)for(let dx=-7;dx<=7;dx++)
          if(!out(x+dx,y+dy))early[i+dx+dy*w]=1;
        for(let dy=-r;dy<=r;dy++)for(let dx=-r;dx<=r;dx++)
          if(!out(x+dx,y+dy))masks[+wide][i+dx+dy*w]=1;
      }
      strokes.push(s);
    }
    return {strokes,examined:candidates.length,trials,proof:fitInk(strokes,seed,w,h,gray)};
  };
})();

// A tonal reference drawn independently from the scanner; no paths or labels are passed to scanInk.
window.scanFixture = function() {
  const c=document.createElement('canvas'); c.width=960;c.height=640;
  const g=c.getContext('2d');g.scale(3,3);g.lineJoin='round';
  function shape(fill,points,width=0) {
    g.beginPath();points.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));
    if(width){g.lineWidth=width;g.strokeStyle=fill;g.stroke();}
    else {g.fillStyle=fill;g.fill();}
  }
  const ink='#353634',wood='#66503b',stone='#918d80',paper='#fffcef';
  const sky=g.createLinearGradient(0,0,0,200);sky.addColorStop(0,'#d7dcda');sky.addColorStop(1,'#faf7e9');
  g.fillStyle=sky;g.fillRect(0,0,320,214);
  shape('#cfd7d3',[[0,112],[24,85],[52,96],[85,80],[191,115],[261,83],[307,73],[320,82],[320,134],[0,134]]);
  shape('#eee9d9',[[0,133],[320,130],[320,214],[0,214]]);
  shape('#dedbcd',[[26,161],[102,146],[253,137],[282,147],[217,179],[148,171],[93,166]]);
  shape(paper,[[78,82],[216,100],[216,169],[78,151]]);
  shape('#bcb6a3',[[216,100],[248,53],[272,69],[272,139],[216,169]]);
  shape('#79786d',[[78,144],[216,162],[272,132],[272,139],[216,169],[78,151]]);
  shape('#b8ad96',[[78,83],[216,101],[216,116],[78,98]]);
  const y=x=>151+(x-78)*18/138;
  const panel=(x,w,top,bottom,color)=>shape(color,[[x,y(x)-top],[x+w,y(x+w)-top],[x+w,y(x+w)-bottom],[x,y(x)-bottom]]);
  for(const [x,w] of [[78,3],[212,4],[124,2],[168,2]])panel(x,w,64,6,wood);
  panel(128,38,49,3,wood);panel(131,32,46,3,'#282923');panel(146,1,46,3,'#7f6e52');
  panel(125,44,51,48,ink);panel(137,19,54,51,'#9c5a39');
  for(const X of [91,176]) {
    panel(X,28,43,18,wood);panel(X+2,24,41,20,'#424740');
    for(let i=1;i<=4;i++)panel(X+5*i,1,41,20,'#b09b76');
    panel(X,28,31,30,'#b09b76');panel(X-2,32,19,17,ink);
  }
  shape('#403f39',[[237,111],[252,103],[252,119],[237,127]]);
  shape('#514334',[[216,101],[249,52],[273,70]],3);
  shape('#464c4b',[[56,73],[71,76],[85,58],[96,28],[254,48],[242,79],[228,99],[222,100]]);
  for(let i=0;i<40;i++) {
    const x=96+4*i;shape('#606563',[[x,29+i*.5],[x-12,59+i*.5],[x-26,79+i*.58]],1.3);
  }
  shape('#2c2e2d',[[54,70],[68,74],[221,97],[231,95],[224,104],[64,81]]);
  shape(ink,[[90,23],[97,28],[252,48],[260,44]],5);
  shape(ink,[[224,101],[242,77],[253,48],[265,64],[280,71]],5);
  for(let i=0;i<3;i++) {
    const x=124-4*i,Y=157+4*i;
    shape(i%2?stone:'#aaa596',[[x,Y],[x+43,Y+5],[x+43,Y+10],[x-4,Y+4]]);
    shape('#645e54',[[x-4,Y+4],[x+43,Y+10]],1);
  }
  for(const [x,Y] of [[48,158],[64,153],[48,164],[258,163],[275,152],[284,149]]) {
    for(let i=0;i<8;i++) {
      const t=i*2.43+x,L=7+7*Math.sin(1.78*i+x);
      shape(i%2?'#7d8364':'#5c6751',[[x,Y],[x+6*Math.sin(t),Y-L*.63],[x+14*Math.sin(t),Y-L-3],[x+5*Math.sin(t),Y-L*.45]]);
    }
  }
  return c;
};

// Evaluate the real bristle footprint on a small proof. Geometry and order stay fixed.
// Only compare alternatives against the ink already present at this step.
function fitInk(strokes,seed,w,h,gray){
 const previous=new Float32Array(w*h);
 const target=Float32Array.from(gray,v=>sat((222-v)/230));
 // On the outline look for a ridge of contrast, not for a large area of darkness.
 const contour=new Float32Array(w*h);
 for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){
   const j=y*w+x,g=Math.hypot(gray[j+1]-gray[j-1],gray[j+w]-gray[j-w]);
   contour[j]=.065+.46*sat(g/158)+.04*target[j]
 }
 // A contour is useful across a small neighbourhood. Give it equal
 // credit on either side of a ridge instead of chasing the exact pixel.
 const support=contour.slice();
 for(let j=0;j<contour.length;j++){
   if(contour[j]<.18)continue;
   for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
     const x=j%w+dx,y=Math.floor(j/w)+dy;
     if(x>=0&&y>=0&&x<w&&y<h&&dx*dx+dy*dy<=5)
       support[y*w+x]=Math.max(support[y*w+x],contour[j])
   }
 }
 const out=[];
 for(let i=0;i<strokes.length;i++){
   const pen=strokes[i],pts=pen.path.map(([u,v])=>[u*w,v*h]);
   const broad=pen.kind==='wash'||pen.kind==='dry';
   const alternate={bone:'beam',beam:'bone',fine:'bone',dry:'wash',wash:'dry'}[pen.kind];
   const bounds=pts.reduce(([l,t,r,b],[x,y])=>[Math.min(l,x),Math.min(t,y),Math.max(r,x),Math.max(b,y)],[w,h,0,0]);
   const pad=Math.ceil(pen.width*320*2+8);
   const x=Math.max(0,Math.floor(bounds[0])-pad),y=Math.max(0,Math.floor(bounds[1])-pad);
   const W=Math.min(w,Math.ceil(bounds[2])+pad)-x,H=Math.min(h,Math.ceil(bounds[3])+pad)-y;
   let best=null;
   for(const [k,width,opacity] of [[pen.kind,1,1],[pen.kind,.75,.89],[pen.kind,1.35,1.19],[alternate,1.07,1.1]]){
     const variant={...pen,kind:k,width:pen.width*width,opacity:sat(pen.opacity*opacity)};
     const draft=paperPen(variant,i,seed,w,h);
     const alpha=Nib.print(draft.opacity,Nib.deposit(draft),W,H,1,1,x,y);
     let delta=0;
     for(let v=0;v<H;v++)for(let u=0;u<W;u++){
       const coverage=alpha[v*W+u]/255;
       if(!coverage)continue;
       const j=(y+v)*w+x+u,old=previous[j],amount=coverage*(1-old);
       // A light support along a structural line is permitted even on a pale wall.
       const goal=broad?.62*target[j]:support[j];
       delta+=amount*(2*(goal-old)-amount);
     }
     if(!best||delta>best.delta)best={variant,alpha,delta};
   }
   for(let v=0;v<H;v++)for(let u=0;u<W;u++){
     const j=(y+v)*w+x+u;
     previous[j]+=best.alpha[v*W+u]/255*(1-previous[j])
   }
   out.push(best.variant)
 }
 return out
}
