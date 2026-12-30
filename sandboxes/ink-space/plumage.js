// White egret. The paper drawing is 900 x 500. Drafts share foot and shoulder anchors.
// Control points record the bend of a neck and radius of the brush envelope.
// A new bend is a new drawing, never an interpolated cutout.
const Egret=(()=>{
 const keys=[
  ['静候',0, .116,[351,335,10],[343,314,7.5],[332,290,5.6],[336,271,5.4],[353,263,5.9]],
  ['回望',0, .254,[352,338,10],[348,319,7.5],[333,299,5.4],[339,280,5.2],[358,275,5.6]],
  ['低头',0, .43,[354,340,10],[351,322,8],[339,304,6],[348,289,5],[370,290,5.4]],
  ['瞄准',1,.72,[355,344,10],[360,331,7],[349,313,5.7],[358,302,5.2],[377,307,5.7]],
  ['蓄势',1,.78,[359,350,10],[363,338,7],[347,321,5.8],[352,311,5.4],[367,316,6]],
  ['出喙',2,.90,[362,356,10],[373,349,7.2],[375,338,5.2],[386,336,5.4],[397,342,6.1]],
  ['下探',2,.971,[365,366,10],[381,365,7.4],[394,367,5.5],[404,370,5],[412,377,5.6]],
  ['触水',2,.971,[366,371,11],[384,374,7],[399,378,5.7],[412,383,5.5],[419,390,6]],
  ['离水',2,.82,[366,367,10],[385,368,7.3],[400,367,5.4],[408,369,5.1],[417,374,5.6]],
  ['抬颈',1,.31,[361,356,11],[374,348,7],[377,335,5.9],[387,329,5.5],[401,330,5.8]],
  ['仰首',0,-.255,[356,344,10],[367,333,7.6],[359,310,5.5],[359,294,5.6],[377,286,5.8]],
  ['收颈',0,.012,[354,340,10],[353,316,7],[338,301,5.6],[341,281,5.5],[359,270,6]]
 ];
 const point=k=>{let [,,a,...pts]=keys[k],[x,y]=pts.at(-1);return [x+49*cos(a)-1.5*sin(a),y+49*sin(a)+1.5*cos(a)]};
 const hit=point(7);
 function curve(p,n=8){
   const out=[];
   for(let i=1;i<p.length;i++){
     const a=p[Math.max(0,i-2)],b=p[i-1],d=p[i],e=p[Math.min(i+1,p.length-1)];
     for(let j=0;j<n;j++){
       const u=j/n,v=1-u;
       out.push(b.map((x,k)=>x+(d[k]-x)*u*u*(3-2*u)+.5*u*v*(v*(d[k]-a[k])-u*(e[k]-x))))
     }
   }
   out.push(p.at(-1));return out
 }
 function ribbon(line,factor=1,skew=0){
   const a=[],b=[];
   line.forEach(([x,y,r],i)=>{
     const s=line[Math.max(i-1,0)],t=line[Math.min(i+1,line.length-1)];
     const dx=t[0]-s[0],dy=t[1]-s[1],m=Math.hypot(dx,dy)||1;
     a.push([x+dy*r*(factor+skew)/m,y-dx*r*(factor+skew)/m]);
     b.push([x-dy*r*(factor-skew)/m,y+dx*r*(factor-skew)/m])
   });
   return [a,b]
 }
 const pale='#fffdf2',black='#182f2e';
 function sheet(x,y,w,h){
   const a=surf(3*w,3*h),c=a.getContext('2d');
   c.setTransform(3,0,0,3,-3*x,-3*y);
   return [(dest)=>dest.drawImage(a,x,y,w,h),c]
 }
 function tools(c){
   function fill(p,color,d=1){
     c.save();c.fillStyle=color;c.globalAlpha=d;c.beginPath();p.forEach(([x,y])=>c.lineTo(x,y));c.closePath();c.fill();c.restore()
   }
   function brush(p,w,o=1,key=3,kind='bone'){
     const q=curve(p,5).map(([x,y])=>[x,y]);
     stroke(c,inkTexture(key,kind),q,w,o)
   }
   function ink(p,color=black,d=1){
     const [a,b]=ribbon(curve(p));fill(a.concat(b.reverse()),color,d)
   }
   function oval(x,y,w,h,angle,col,d=1){
     c.save();c.fillStyle=col;c.globalAlpha=d;c.beginPath();c.ellipse(x,y,w,h,angle,0,2*PI);c.fill();c.restore()
   }
   return {fill,brush,ink,oval}
 }
 function legs(){
   const [a,c]=sheet(274,360,68,76),{ink,brush,oval}=tools(c);
   for(const [path,z] of [[[[297,369,2.5],[294,379,1.7],[287,397,1.3],[286.3,399,1.8],[289,407,.87],[294,424,.62]],.75],
      [[[322,369,2.4],[324,380,1.54],[321,396,1.2],[320.6,398,1.84],[320,400,1.35],[318,427,.79]],1]]){
      ink(path,black,z);brush(path,2.8,z*.81,1,'dry');
      oval(path[3][0],path[3][1],1.79,1.94,.07,black,z*.7);
      const [x,y]=path.at(-1);
      oval(x,y,.95,1.11,0,black);
      brush([[x-4,y+.36],[x+1,y+.44],[x+7,y-.18]],2.7,.38,1,'wash')
   }
   return a
 }
 const pitch=[-.08,.062,.238];
 function wing(m,detail){
   const [stamp,c]=sheet(227,313,118,84),{brush,ink,fill}=tools(c);
   c.translate(311,368);c.rotate(pitch[m]);c.translate(-311,-368);
   // The top and bottom vanes leave the same two narrow streaks of paper
   // in the tail at both scales. Keep the long, trailing edge a single stroke.
   ink([[282,366,.3],[266,369,3.38],[253,374,2.18],[242,378,.05]],'#233634',.96);
   ink([[271,372,.05],[259,376,1.76],[247,378,.12]],black,.92);
   brush([[256,371],[276,372],[304,372],[321,364]],8,.37,2,'dry');
   const cover=curve([[255,368],[269,361],[286,351],[302,345],[319,346],
     [328,352],[322,362],[307,370],[289,372],[277,371]]);
   fill(cover,pale);
   ink([[252,367,.04],[278,357,.38],[297,347,.78],[316,345,.49],[329,352,.06]],black,.72);
   ink([[324,357,.08],[316,363,.78],[298,368,1.23],[278,369,.07]],black,.84);
   brush([[323,360],[306,368],[286,370],[262,367]],4.77,.42,2,'dry');
   ink([[278,369,.05],[264,369.8,.43],[251,368.2,.1]],'#4f6663',.78);
   ink([[311,352,.04],[290,357,1.03],[273,363,1.14],[251,368,.05]],'#879892',.7);
   ink([[311,346,.16],[289,346,.68],[263,353,.55],[239,361-2*m,.045]],'#516a63',.91);
   if(detail){
     brush([[325,352],[310,349],[295,353],[274,363],[261,365]],5.7,.17,7,'dry');
     ink([[324,355,.07],[310,355,.59],[296,361,.83],[274,366,.04]],'#72847f',.79);
     ink([[323,350,.04],[314,350,.5],[307,349,.15],[302,350,.02]],black,.85);
     ink([[315,356,.04],[306,357,.4],[297,358,.08]],'#516662',.83);
     ink([[297,362,.04],[287,365,.59],[270,367,.18],[256,367,.03]],'#687c76',.78);
     ink([[301,346,.06],[280,351,.41],[257,360,.34],[244,362,.02]],'#49615d',.76);
     brush([[311,349],[287,347],[268,350],[253,354]],1.8,.56,2,'fine');
   }
   return stamp
 }
 // A single paper reserve joins the underside to the throat and the
 // shoulder to the nape. The two contour strokes have no joint at the root.
 function neck(k,detail){
   const [,m,angle,...p]=keys[k],[X,Y]=p.at(-1),s=sin(angle),v=cos(angle);
   const tip=point(k);
   const top=Math.floor(Math.min(Y-12,...p.map(q=>q[1]-14),tip[1]-5,Y-36*s-9,327));
   const [stamp,c]=sheet(242,top,Math.ceil(tip[0]-237),Math.ceil(Math.max(tip[1]+6,396))-top);
   const {brush,ink,fill,oval}=tools(c);
   const turn=([x,y])=>[311+(x-311)*cos(pitch[m])-(y-368)*sin(pitch[m]),
     368+(x-311)*sin(pitch[m])+(y-368)*cos(pitch[m])];
   const face=(x,y)=>[X+v*x-s*y,Y+s*x+v*y];
   const start=[[329,359,14],[333,361,15],[333,365,15]][m];
   const path=curve([start,...p],10),[back,front]=ribbon(path);
   // Individual brush knots along either edge. Skip tightly folded offsets
   // at the elbow so the inside of the bend cannot double back on itself.
   const upper=[[256,371],[279,355],[295,344],[310,341],[322,343]].map(turn);
   const lower=[[253,373],[277,373],[300,379.7],[317,381.2]].map(turn);
   const first=m===2?[4,11,19,25,31,38,43]:[6,10,15,21,27,33,39,43];
   upper.push(...first.map(i=>back[i]),face(-6.9,-4),face(.5,-6.7),face(8,-5),face(14,-1.4));
   lower.push(...[3,7,12,18,24,30,36,41].map(i=>front[i]),face(-3,5.8),face(5,5.1),face(13,1.44));
   // Let the brush turn around the shoulder with a little momentum.
   for(const lane of [upper,lower]){
     const original=lane.slice();
     for(let i=2;i<lane.length-3;i++){
       const j=i-1,h=i+1,amount=i<9?.154:.09;
       lane[i]=lane[i].map((v,d)=>mix(v,(original[j][d]+original[h][d])/2,amount*2))
     }
   }
   const spine=curve(upper),breast=curve(lower);
   fill(spine.concat(breast.slice().reverse()),pale);
   // The grey underside is washed in a single pass from flank to chin.
   const inner=breast.map(([x,y],i)=>{
     const t=i/(breast.length-1),w=(6.4-4*t)*sin(Math.PI*t)**.66;
     const u=breast[Math.max(0,i-1)],v=breast[Math.min(breast.length-1,i+1)];
     const dx=v[0]-u[0],dy=v[1]-u[1],h=Math.hypot(dx,dy)||1;
     return [x+w*dy/h,y-w*dx/h]
   });
   fill(breast.concat(inner.reverse()),'#879994',.28);
   if(detail)brush(lower.slice(1,-2),7,.22,5,'wash');
   const flank=lower.slice(1,6).map(([x,y])=>[x,y-3.4]);
   brush(flank,10,.18,7,'dry');
   const outline=(p,w,color,offset)=>{
     // Taper and turns share the same rhythm at the two scales.
     ink(p.map(([x,y],i)=>{
       const t=i/(p.length-1),force=.66+.19*sin(12*t+offset)+.19*cos(23*t+offset);
       return [x,y,w*force*(.16+.84*sat(i/2))*(i===p.length-1?.27:1)]
     }),color,.96);
     if(detail)brush(p,2.17,.62,4,'dry')
   };
   outline(upper,.91,black,0);
   outline(lower,1.04,'#213735',2);
   if(detail){
     const along=lower.slice(2,6).map(([x,y],i)=>[x-1,y-1.8,.02+.37*sin(i*PI/3)]);
     ink(along,'#4a655f',.83);
     if(m<2)ink([[front[8][0]-2,front[8][1],.08],[front[5][0],front[5][1]+3,.62],[334,378.7,.04]],'#4d635d',.68);
     ink(upper.slice(4,8).map(([x,y],i)=>[x+2,y+2.2,[.02,.54,.28,.02][i]]),'#52635e',.68)
   }
   c.translate(X,Y);c.rotate(angle);
   // The trailing crest settles one drawing after the head.
   const drift=[1,0,0,1,2,2,2,0,-3,-6,-4,-1][k];
   ink([[-32,6-m*2+drift,.02],[-19,-.8+drift*.32,.62],[-6,-4,1.09],[3,-5,.09]],black,.92);
   if(detail)ink([[-25,7-m*2+drift,.03],[-14,.7+drift*.23,.43],[-6,-.88,.05]],black,.78);
   fill([[9,-2],[49,1.5],[14,2.8],[7,1]],'#263a36');
   fill([[9,.36],[43,1.63],[14,2.4],[8,1.22]],'#ba833b');
   ink([[5,-1,.1],[12,-1.6,.53],[34,0,.32],[49,1.5,.04]]);
   oval(6,-1,3.7,1.8,.18,'#bc963b',.89);
   oval(4,-1.25,1.65,1.65,0,black);
   if(detail)oval(4.5,-1.74,.49,.49,0,pale);
   return stamp
 }
 function make(){
   const feet=legs();
   function impressions(detail){
     const wings=[0,1,2].map(m=>wing(m,detail));
     const necks=keys.map((_,i)=>neck(i,detail));
     return (c,k)=>{feet(c);necks[k](c);wings[keys[k][1]](c)}
   }
   const close=impressions(true),far=impressions(false);
   function show(c,k,detail=true){(detail?close:far)(c,k)}
   return {show}
 }
 return {make,keys,hit,point}
})();
