// Keep the atmospheric passes of Across. Resolve only the boundaries that
// describe a change of plane: rail to deck, dark arch to water, tile to wall.
const Arcade=(()=>{
 const bank=Across.bank.map(g=>({...g,marks:g.marks.slice()}));
 const at=name=>bank.find(g=>g.name===name).marks;
 const notes=[
   '写到持伞人身前就收笔，越过人再起。柱头接住横栏，柱脚顺着桥面落。',
   '从左桥脚写过拱顶，带到右侧渐轻。拱下留出水面，背光处只加一段。',
   '顺山墙上到屋脊，折下来再沿檐底走。白墙下缘隐进堤岸。'
 ];
 let key=450000;
 function line(w,d,xy,rhythm,extra={}){
   const path=[];
   for(let i=0;i<xy.length;i+=2)path.push([xy[i],xy[i+1]]);
   return {key:key++,kind:'beam',width:w,opacity:d,path,water:.38,
     gesture:{head:'round',tail:'tip',peak:.37,belly:.21,dry:.16,side:.2,
       control:.77,pace:.91,beat:.14,lean:.09,rhythm,...extra}};
 }
 const sweep=[[0,.82,.93,.08],[.26,1.12,1,0],[.52,.73,1.09,-.1],[.72,.92,.94,.06],[1,1.21,.76,.16]];
 const fold=[[0,1,.88,.1],[.3,.89,.97,0],[.42,.64,1.1,-.1],[.69,1.09,.93,.12],[1,1.2,.81,.18]];
 const arch=at('桥脚留一孔');
 arch[0]=line(8,.82,[249,275,292,252,351,214,385,194,409,186,435,184,459,189,488,209,535,246,589,277],sweep,{dry:.25,tailSpan:.058});
 arch[1]=line(11,.8,[342,285,349,261,363,243,380,228,402,218,427,213,449,215,468,224,486,242,501,269,506,284],
   [[0,.71,1.1,-.12],[.25,1,.91,.04],[.5,.82,.82,-.03],[.67,1,1.03,0],[.83,1.12,.84,.12],[1,1.26,.69,.19]],{dry:.24,control:.82,tailSpan:.14});
 // The traveller crosses in front of the railing. Its two visible lengths
 // need separate starts. The shorter echoed line at the crown is omitted.
 const walk=at('桥面与水脚');
 const left=line(3.9,.76,[263,255,298,236,331,216,361,197,367,193],sweep);
 const right=line(4.1,.77,[376,189,399,178,420,172,436,171,454,175,481,186,510,207,540,232,579,259],
   [[0,.8,.9,0],[.22,.69,1.15,-.09],[.4,.88,.89,.08],[.7,1.11,.9,.05],[1,1.12,.83,.15]],{tailSpan:.058});
 walk.splice(0,1,left,right);
 at('桥洞背水的一面').splice(1,1);
 // Read the actual wrist motion, never adjust the strokes already made.
 function height(mark){
   const trace=Hand.write(Hand.plan(mark),1).steps;
   return x=>trace.reduce((a,b)=>Math.abs(a.x-x)<Math.abs(b.x-x)?a:b).y
 }
 const up=height(left),down=height(right),deck=height(arch[0]);
 const posts=at('桥栏随坡起伏');
 posts.forEach((m,i)=>{
   const x=m.path[0][0],y=(x<370?up:down)(x);
   posts[i]={...m,path:[[x,y-2-(i%3)],[x+1,deck(x)+1]],gesture:{...m.gesture,control:.8,pace:.81}}
 });
 const close=at('桥拱收口');
 close.splice(13,3);
 close.splice(1,4,line(3.5,.69,[345,282,352,258,367,238,389,223,414,215,442,214,461,220,477,233],sweep,{dry:.25}));
 // One stroke folds over each gable and then along the eave. The older tile wash
 // sits just under the ridge. Leave the next tier for doors and windows.
 const roof=at('堤后露出屋顶'),walls=at('屋檐下的门与白墙');
 roof[0]=line(5.5,.75,[585,246,599,239,610,229,620,240,626,245,653,246,669,245,679,243],fold,{tailSpan:.13});
 roof[2]=line(3.5,.68,[610,229,626,231,641,229,649,226,660,236,676,244],sweep);
 roof[1]={...roof[1],path:[[612,232],[651,235],[677,245]],width:16,water:.45};
 roof.splice(3,1);
 walls.splice(0,8,
   line(3.1,.67,[597,241,597,255,598,267]),
   line(2.6,.55,[625,244,626,259,626,270]),
   ...walls.slice(3,7));
 const small=at('坡脚遮墙');
 small.splice(8,1);
 walls.splice(6,4,
   line(3.4,.65,[674,243,688,235,702,249,724,251,741,249,749,246],fold),
   walls[7],
   line(2.9,.58,[688,235,705,237,724,236,749,248],sweep,{tailSpan:.11}),
   line(2.8,.57,[685,236,685,255,686,265]));
 return {bank,notes}
})();
