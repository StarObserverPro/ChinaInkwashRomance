// The longboat at the old landing. Dimensions are in the drawing's paper
// units. y points down. Deck y=0, water y=18. Positive z faces the bank.
const BoatHull=(()=>{
 const {ease,build}=TurnInk;
 const arch=(x,z,r=23)=>[x,-8-Math.sqrt(Math.max(0,r*r-z*z))*1.34,z];
 const round=(x,r=23)=>[[x,0,-r],...Array.from({length:23},(_,i)=>{
   const a=PI*i/22;return [x,-8-1.34*r*sin(a),-r*cos(a)]
 }),[x,0,r]];
 const front=-12,end=70;
 const deck=[[-130,-17,0],[-122,-12,7],[-112,-8,13],[-97,-5,18],[-76,-3,22],
   [-46,-1.6,24],[-14,-1,26],[19,-1.6,26],[47,-2,25],[71,-4,23],[93,-7,19],[109,-11,13],[123,-16,6],[133,-21,0]];
 const bottom=[[-130,-17,0],[-120,-2,4],[-110,7,9],[-91,14,14],[-61,17.5,18],
   [-26,18,20],[12,18,20],[50,17.5,18],[80,15,16],[99,10,11],[116,-1,6],[133,-21,0]];
 const far=deck.map(([x,y,z])=>[x,y,-z]);
 const xy=[0,1],zy=[2,1],xz=[0,2];
 function create(){
   const man=Oarsman.make(),sets={},events=[];
   for(const p of [man.tip,...man.soles,...man.marks.flatMap(m=>m.xyz)])p[0]-=7;
   let key=501000;
   function place(layer,m){
     (sets[layer]??=[]).push(build(m));
     if(m.turnIn||m.turnOut)events.push(m)
   }
   function pen(layer,w,o,pts,opt={}){
     const axes=opt.axes||xy,kind=opt.kind||'bone',wash=kind==='wash',dry=kind==='dry';
     const path=pts.map(p=>axes.map(k=>p[k]));
     const m={kind,key:key++,width:w,opacity:o,path,xyz:pts,water:wash?.85:dry?.2:.42,
       gesture:{head:opt.head||'round',tail:opt.tail||'tip',peak:.39,belly:.23,dry:dry?.58:wash?.08:.18,
         side:dry?.6:.17,control:wash?.48:.83,pace:dry?1.15:.97,beat:.24,lean:.15,flex:.9,
         rhythm:opt.score||[[0,.82,.88,0],[.31,1.1,1.07,.07],[.58,.86,.87,-.11],[.86,1.11,1,.09],[1,1.04,.72,0]]},...opt};
     place(layer,m)
   }
   const wash=(l,w,o,p,opt={})=>pen(l,w,o,p,{kind:'wash',tail:'round',...opt});
   const rub=(l,w,o,p,opt={})=>pen(l,w,o,p,{kind:'dry',...opt});
   const side=(z,...ps)=>ps.map(([x,y])=>[x,y,z]);
   const face=(x,...ps)=>ps.map(([z,y])=>[x,y,z]);
   const gate=(a,b,name)=>({turnIn:[a,b],name});
   const melt=(a,b,name,stain)=>({turnOut:[a,b],name,stain});
   // The ripples that intersect the hull belong to the horizontal water plane.
   const seed=rng(1788);
   for(let i=0;i<10;i++){
     const x=seed()*245-126,z=32+seed()**2*100,v=7+seed()*36;
     pen('water',.65+seed()*1.45,.13+seed()*.29,
       [[x,18,z],[x+v*.43,18,z+.7],[x+v,18,z-.35]],{axes:xz,head:'tip'})
   }
   wash('water',12,.21,[[-103,18,13],[-59,18,22],[21,18,21],[77,18,12],[105,18,6]],{axes:xz,head:'tip',tail:'tip'});
   rub('water',4.5,.33,[[-99,18,13],[-60,18,23],[4,18,27],[48,18,24],[102,18,8]],{axes:xz});
   // Short reflections grouped at the water line, on a broken lower plane.
   const reflection=()=>seed()-.5;
   for(let j=0;j<36;j++){
     const x=reflection()*182,y=20+seed()**2*15,z=21+reflection()*9;
     const l=5+seed()*24;
     const v=sat(1-(y-20)/19);
     const p=[[x-l*.53,y,z],[x,y+reflection()*2,z+1],[x+l*.46,y+reflection(),z]];
     if(j%4===0)wash('echo',6+seed()*6,v*.26,p,{tail:'tip',head:'tip'});
     else pen('echo',.5+seed()*2.7,v*(.18+.27*seed()),p,{head:'tip'})
   }
   for(const [j,r] of [6,13,22].entries()){
     const [x,y,z]=man.tip;
     const pts=Array.from({length:22},(_,i)=>{
       const t=(.08+j*.57+i/26)*PI*2;return [x+r*1.19*cos(t),y,z+r*sin(t)]
     });
     pen('puddle',2.55-.53*j,.69-.14*j,pts,{axes:xz})
   }
   // The far rail can be seen between the figure's legs.
   pen('deck',2.35,.62,far);
   wash('deck',11,.24,[[-112,-6,-11],[-81,-1,-14],[-31,0,-18],[30,0,-17],[118,-9,-6]],{axes:xz});
   for(const [x,y,z] of man.soles)
     rub('deck',4.5,.46,[[x-13,y,z-2],[x-4,y,z],[x+8,y,z+.4]],{axes:xz});
   pen('deck',1.38,.52,[[-118,-8,-1],[-97,-4,-3],[-84,-2,-3],[-59,0,-3]],{axes:xz});
   pen('deck',1.43,.62,[[-45,0,11],[-27,0,12],[-4,0,12]],{axes:xz});
   pen('deck',2.1,.66,[[-103,-6,-14],[-104,-4,-2],[-105,-6,14]],
     {axes:zy,face:'prow',...gate(.51,.702,'船头 · 横板')});
   pen('deck',1.64,.55,[[-89,-3,-18],[-90,-2,-3],[-90,-3,18]],{axes:zy,face:'prow',...gate(.71,.816,'船头 · 榫缝')});
   // Wet and dry planes of the barrel vault. The whole arch is carried by
   // its own coordinate system. A few reed strokes continue around its crown.
   const rib=(l,x,r,w,o,opt={})=>pen(l,w,o,round(x,r),{axes:zy,...opt});
   for(const z of [-13,0,12,18,21]){
     const pts=[front-1,5,28,53,end].map((x,i)=>{
       const p=arch(x,z);p[1]+=[0,-.5,1,1.5,0][i];return p
     });
     wash('roof',z>10?13:17,z===0?.13:.19,pts,{stain:3})
   }
   wash('roof',12,.32,side(22,[-11,-8],[11,-11],[35,-9],[69,-9]),{stain:5});
   rub('roof',9,.27,side(16,[-10,-31],[14,-29],[48,-29],[67,-30]));
   rub('roof',7,.38,side(21,[-12,-13],[10,-11],[37,-11],[67,-13]));
   pen('roof',2.7,.78,side(0,[-13,-39],[10,-39.5],[29,-38],[50,-38],[71,-39]));
   pen('roof',3.5,.87,side(23,[-13,-1],[1,-1],[23,-1.5],[52,-3],[71,-3.4]));
   // This broad brush used to be the near outline. As it turns, its water
   // is carried along the weave instead of darkening the replacement line.
   pen('roof',4.15,.84,side(19,[19,-24],[30,-23.6],[43,-22.2],[57,-22.8],[70,-24]),
     {...melt(.11,.57,'篷侧 · 竹篾洇开',6.4)});
   pen('roof',1.43,.63,side(21,[4,-16],[17,-15],[27,-15.4],[45,-15]));
   pen('roof',1.38,.5,side(12,[18,-34],[28,-33.4],[43,-32.5],[64,-34]));
   rub('roof',5.4,.77,side(23,[-10,-7],[12,-7],[31,-6]),melt(.26,.65,'篷脚 · 旧墨沉下',6));
   for(const x of [29,49,70]){
     const pts=round(x).slice(10);
     pen('roof',x===70?3.9:2.42,x===70?.83:.64,pts,{axes:zy});
     if(x===70)rub('roof',5.4,.52,round(x-2).slice(11,22),{axes:zy})
   }
   // The opening hides a basket. It belongs to the inside of the canopy,
   // so it is clipped by the arch and appears by disocclusion.
   wash('inside',14,.39,face(-11,[-17,-4],[-12,-22],[0,-29],[13,-24],[17,-8]),{axes:zy});
   pen('inside',1.9,.44,face(-11,[-17,-4],[-14,-18],[-8,-26],[-1,-29],[5,-28]),
     {axes:zy,...gate(.295,.48,'篷里 · 背光的竹骨')});
   const creel=(w,o,...p)=>pen('inside',w,o,face(-5,...p),{axes:zy});
   wash('inside',8,.33,face(-5,[0,-8],[6,-9],[14,-7]),{axes:zy});
   creel(1.86,.86,[-1,-2],[-4,-9],[-3,-13],[0,-15],[9,-15],[12,-12],[13,-9],[10,-2],[-1,-2]);
   creel(1.56,.87,[-2,-13],[-1,-19],[2,-21],[7,-20],[10,-15]);
   creel(1.46,.65,[-3,-11],[4,-10],[12,-11]);
   creel(1.25,.66,[-3,-7],[4,-6],[13,-8]);
   pen('inside',1.35,.68,face(-5,[2,-15],[1,-10],[2,-5],[3,-2]),{axes:zy,...gate(.523,.65,'鱼篓 · 竖篾')});
   rib('mouth',front,23,4.2,.95,{tail:'round',...gate(.014,.216,'篷口 · 迎面的拱线')});
   rib('mouth',front,20,1.96,.80,gate(.19,.335,'篷口 · 内圈'));
   rub('mouth',4.6,.61,round(front,22).slice(0,10),{axes:zy,show:s=>ease(.12,.32,s)});
   pen('mouth',2.28,.72,face(front,[-22,-2],[-13,-1],[5,-1],[23,-2]),{axes:zy,...gate(.414,.513,'篷口 · 门槛')});
   // Retain one near-side trace of the original viewpoint for a little longer.
   // Both its beginnings and the new rib meet the same front post.
   pen('fold',3.93,.88,side(23,[-12,-2],[-12,-17],[-8,-29],[-2,-35],[6,-37],[16,-35],[22,-29],[26,-17],[27,-2]),
     {...melt(.025,.49,'旧篷口 · 留影',6.9),show:s=>1-.82*ease(.52,.78,s)});
   // Hull. Line and grisaille live on separate, depth-bearing planks.
   wash('hull',11,.28,[[-116,-3,10],[-92,7,15],[-45,12,21],[11,13,22],[63,10,20],[105,-1,12]]);
   rub('hull',7,.5,[[-125,-10,4],[-94,3,19],[-66,6,22],[-37,7,24],[-15,9,23]]);
   rub('hull',8,.45,[[15,11,22],[65,6,22],[95,-.7,19],[119,-12,7]]);
   pen('hull',1.6,.47,[[-110,-3,13],[-78,2,21],[-20,5,25],[34,4,24],[93,-2,17],[114,-9,11]]);
   pen('hull',4.82,.86,bottom,{head:'press'});
   pen('rail',3.35,.95,deck,{tail:'round'});
   pen('rail',1.5,.56,[[-125,-16,4],[-100,-8,16],[-56,-4,24],[-17,-3,25],[11,-3,25]]);
   pen('rail',3.5,.85,[[-114,-9,10],[-115,-15,10],[-115,-19,10]],{tail:'round'});
   pen('rail',4.2,.94,[[98,-7,14],[97,-15,14],[98,-19,14]]);
   pen('rail',2.2,.79,[[93,-18,14],[97,-20,14],[103,-19,14]]);
   pen('rail',1.76,.81,[[97,-16,14],[95,-9,20],[92,3,21],[94,9,22],[98,10,22],[99,7,21],[96,-5,20],[99,-17,14]]);
   for(const m of man.marks){
     if(m.turnOut)m.name='披风 · 内褶化淡';
     if(m.turnIn){m.name='笠下 · 侧脸';m.face='cheek';m.turnIn=[.205,.365]}
     place('man',m)
   }
   return {sets,events,tip:man.tip,soles:man.soles}
 }
 return {create,front,end,deck,far,bottom,round}
})();
