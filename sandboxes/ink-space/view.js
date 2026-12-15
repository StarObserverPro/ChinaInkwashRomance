// Orthographic camera and front-surface tests. A hidden interval never resets brush travel.
function observe(m,theta,elev){
 const right=[cos(theta),0,-sin(theta)], down=[sin(elev)*sin(theta),-cos(elev),sin(elev)*cos(theta)];
 const eye=[cos(elev)*sin(theta),sin(elev),cos(elev)*cos(theta)];
 const project=a=>[dot(a,right),dot(a,down),dot(a,eye)];
 // Index triangles by screen-space region to keep per-stroke depth queries local.
 const panels=[],bins=new Map(),cell=x=>Math.floor(x*3);
 function tri(p,q,r){
   const u=sub(q,p),v=sub(r,p),det=u[0]*v[1]-v[0]*u[1];
   if(Math.abs(det)<1e-7)return;
   const item=[p,u,v,det];
   for(let x=cell(Math.min(p[0],q[0],r[0]));x<=cell(Math.max(p[0],q[0],r[0]));x++)
     for(let y=cell(Math.min(p[1],q[1],r[1]));y<=cell(Math.max(p[1],q[1],r[1]));y++){
       const key=x*64+y;
       if(!bins.has(key))bins.set(key,[]);
       bins.get(key).push(item)
     }
 }
 const polys=m.faces.map(f=>f.poly.map(project));
 for(const f of m.faces){
   if(!f.grid&&dot(f.n,eye)<.0001)continue;
   const poly=polys[f.i];
   if(dot(f.n,eye)>0)panels.push(poly);
   if(f.skirt)panels.push(f.skirt.map(project));
   if(f.grid){
     const grid=f.grid.map(row=>row.map(project));
     for(let j=1;j<grid.length;j++)for(let k=1;k<grid[j].length;k++){
       const a=grid[j-1],b=grid[j];
       tri(a[k-1],a[k],b[k]);tri(a[k-1],b[k],b[k-1])
     }
   }else for(let i=2;i<poly.length;i++)tri(poly[0],poly[i-1],poly[i])
 }
 function visible(a){
   const triangles=bins.get(cell(a[0])*64+cell(a[1]));
   if(!triangles)return true;
   for(let j=0;j<triangles.length;j++){
     let [p,u,v,d]=triangles[j],x=a[0]-p[0],y=a[1]-p[1];
     let s=(x*v[1]-y*v[0])/d;
     if(s<-.00001||s>1.00001)continue;
     let t=(y*u[0]-x*u[1])/d;
     if(t>=-.00001&&s+t<1.00001&&p[2]+u[2]*s+v[2]*t>a[2]+.017)return false;
   }
   return true;
 }
 let strokes=[];
 for(const p of m.pens){
   let facing=p.f?dot(p.f.n,eye):1;
   if(p.adjacent)facing=Math.max(...p.adjacent.map(n=>dot(n,eye)));
   if(facing<.0001)continue;
   let proj=p.path.map(project),runs=[],current=null,dist=0,seen=0;
   let faceClip=p.soffit?p.f.skirt.map(project):p.f&&p.v?polys[p.f.i]:null;
   let transverse=p.v&&project(p.v);
   for(let k=1;k<proj.length;k++){
     let a=proj[k-1],b=proj[k],d=norm(sub(b,a)),span=Math.hypot(b[0]-a[0],b[1]-a[1]);
     if(d<.00001)continue;
     let point=t=>[mix(a[0],b[0],t),mix(a[1],b[1],t),(dist+d*t)/p.length];
     const slope=k<=10?1:-1;
     const vergeVisible=p.verge&&(p.verge*eye[0]>0||eye[1]+slope*.69*eye[2]>0);
     let inside=t=>(!p.verge||vergeVisible)&&visible(between(a,b,t));
     let N=Math.ceil(d*8),on=inside(0),first=0;
     if(!on)current=null;
     function append(t,t2){
       if(t2-t<.00001||span<.0001)return;
       if(!current){current=[point(t)];runs.push(current)}
       current.push(point(t2));seen+=span*(t2-t);
     }
     for(let i=1;i<=N;i++){
       let v=inside(i/N); if(v===on)continue;
       let lo=(i-1)/N,hi=i/N;
       for(let j=0;j<8;j++){let mid=(lo+hi)/2;if(inside(mid)===on)lo=mid;else hi=mid}
       let cross=(lo+hi)/2;
       if(on)append(first,cross);
       current=null;first=cross;on=v
     }
     if(on)append(first,1);
     dist+=d
   }
   if(!runs.length||seen<.035)continue;
   const opacity=p.opacity*sat(facing*8)*sat(seen/.14);
   if(opacity<.012)continue;
   const rank=p.priority+(p.level?43:8)*(1-sat(facing*3.1))**2;
   let width=transverse?mul(transverse,p.width):p.width*(.74+.26*sat(seen/p.length));
   strokes.push({rank,p,runs,opacity,width,faceClip,seen})
 }
 strokes.sort((a,b)=>a.rank-b.rank);
 return {project,strokes,panels}
}
function polygon(c,pts){
 c.beginPath();for(let i=0;i<pts.length;i++)c.lineTo(pts[i][0],pts[i][1]);c.closePath()
}
function renderWorld(c,v,S,ox,oy,budget,track,plain){
 c.save();c.translate(ox,oy);c.scale(S,S);
 if(!plain){
   if(!track)footing(c,v.project);
   c.fillStyle=baseColor;
   for(const panel of v.panels){polygon(c,panel);c.fill()}
 }
 let target=app.type==='box'?'横11':'檐1',detail=null;
 const chosen=v.strokes.slice(0,Math.ceil(budget));
 // Pale masses go behind the contour regardless of the order in which the user reveals them.
 const queue=chosen.map((s,i)=>[s,sat(budget-i)]).sort((a,b)=>+(b[0].p.kind==='wash')-+(a[0].p.kind==='wash'));
 for(const [{p,opacity,runs,width,faceClip,seen},t] of queue){
   const tex=p.gesture?Nib.texture(p):inkTexture(p.key,p.kind,p.level===0||p.length>3.8);
   c.save();if(faceClip){polygon(c,faceClip);c.clip()}
   for(let run of runs)stroke(c,tex,run,width,opacity*(track&&p.id!==target?.24:1),t);
   if(p.id===target)detail={p,runs,tex,t,seen,width,opacity};
   c.restore()
 }
 c.restore();
 return {detail,chosen}
}
