// Five authored drawing problems. The guide describes salient geometry, not a target bitmap.
// Every mark, including the previous strokes, is drawn by the same brush.
const Lessons=(()=>{
 const curve=(a,b,c,d,n=24)=>Array.from({length:n+1},(_,i)=>{
   const t=i/n,r=1-t;
   return a.map((x,k)=>x*r**3+3*b[k]*t*r*r+3*c[k]*t*t*r+d[k]*t**3)
 });
 const profiles={
   leaf:['bone','round','tip',.46,.7,.065,.08],
   blade:['bone','press','tip',.34,.88,.08,.1],
   twig:['bone','round','tip',.33,.18,.16,.16],
   joint:['beam','press','round',.35,.06,.14,.36],
   pale:['wash','round','round',.45,.14,.04,-.58],
   stone:['dry','press','split',.39,.14,.63,.73],
   edge:['beam','round','tip',.39,.28,.29,.45],
   cut:['dry','press','tip',.24,.63,.58,.76],
   bar:['bone','cut','cut',.52,.04,.12,.08]
 };
 const names=['兰叶','墨竹','折带','斧劈','门框'];
 function sheet(index,shift=0){
   const layers=[],r=rng(435);
   function put(type,width,opacity,path){
     const [kind,head,tail,peak,belly,dry,side]=profiles[type];
     const p={key:1082+layers.length,kind,width,opacity,path,
       gesture:{head,tail,peak,belly,dry,side,turns:Nib.corners(path)}};
     layers.push(p);return p
   }
   const pos=(x,y,dx,dy)=>[x+dx,y+dy];
   const leaf=(x,y,dx,dy,w,ink,sag=0)=>put('blade',w,ink,
     curve([x,y],pos(x,y,dx*.31,dy*.22+sag),pos(x,y,dx*.68,dy*.59+sag),[x+dx,y+dy]));
   function ground(x,y,size){
     for(let i=0;i<15;i++){
       const l=x+size*(r()-.71),v=y+r()*31;
       put('stone',2+13*r(),.12+.46*r(),[[l,v],[l+size*.17*r(),v-3*r()],[l+size*(.19+.28*r()),v+r()*6]])
     }
     for(let i=0;i<20;i++){
       const l=x+(r()-.5)*size,v=y-14*r();
       put('cut',5+r()*11,.2+.64*r(),[[l,v],[l+5+13*r(),v-5*r()]])
     }
   }
   const basics={index,name:names[index],layers,shift};
   if(index===0){
     ground(255,418,290);
     // Slender secondary leaves and a flower stem to the left of the three long leaves.
     put('leaf',16,.46,curve([265,426],[220,236],[125,232],[22,326]));
     put('leaf',13,.64,curve([250,424],[216,306],[121,314],[65,367]));
     put('leaf',19,.73,curve([259,425],[339,311],[513,268],[659,361]));
     put('leaf',10,.49,curve([259,423],[410,230],[563,260],[623,298]));
     put('leaf',11,.47,curve([246,421],[288,347],[465,308],[492,417]));
     put('twig',9,.53,curve([252,421],[214,236],[154,252],[119,188]));
     put('twig',6,.63,curve([217,328],[187,275],[114,272],[104,254]));
     for(const [x,y,k] of [[119,188,1],[108,259,.76]]){
       for(const [dx,dy,w,sw] of [[-72,-25,21,7],[-34,-54,26,-7],[39,-45,19,-8],[48,6,18,-7],[-38,24,17,1]]){
         put('leaf',w*k,.46+.22*r(),curve([x,y],[x+dx*k*.4,y+dy*k*.2+sw],[x+dx*k*.66,y+dy*k*.7+sw],[x+dx*k,y+dy*k]))
       }
       for(let i=0;i<6;i++)put('joint',4+r()*4,.95,[[x-9+r()*18,y-8+r()*14],[x+r()*10,y-8+r()*15]])
     }
     const A=put('leaf',30,.89,curve([249,421],[220,183],[471,22],[704,164]));
     const B=put('leaf',24,.91,curve([247,421],[499+shift*114,202],[345+shift*66,65],[161,69]));
     function atY(p,y){
       const n=p.path.findIndex(v=>v[1]<=y),a=p.path[n-1],b=p.path[n];
       return mix(a[0],b[0],(y-a[1])/(b[1]-a[1]))
     }
     const channels=[319,284,248].map(y=>[atY(A,y),y,atY(B,y)]);
     return {...basics,title:'第三叶从哪里穿过？',topic:'破凤眼',move:'挪动第二叶',
       prompt:'前两叶相交，根部围出一道空隙。第三叶从根部穿出去，避开上方的交点。',
       source:'《国画基础》· 兰花',ref:0,relation:'pierce',neighbors:[A,B],channels,
       width:24,ink:.97,aim:[.5,.055,.46,.1,.13],style:'leaf',
       anchors:[[255,422],[355,231],[552,43]],slack:[16,116,28],
       draw:(k,s,e)=>curve([255+s,422],[265+k*112,276],[395+k*113,71],[552+e,43]),
       geom:'从根部引出长弧',near:'穿过两叶间的空隙',cap:'根部聚锋，叶尖提起'}
   }
   if(index===1){
     for(let j=0;j<3;j++){
       const x=[107,191,132][j],dx=[-50,130,64][j],w=[25,19,36][j],o=[.24,.35,.74][j];
       const point=t=>[x+t*dx,484-t*510];
       for(let k=0;k<4;k++){
         const f=[0,.26,.58,.87,1][k],t=[.26,.58,.87,1][k];
         const a=point(f),b=point(t-.008);
         put('pale',w,o,[a,b]);put('bar',2.9,o*.8,[add(a,[w*.22,0]),add(b,[w*.22,0])]);
         put('joint',6,o*1.22,[[b[0]-.44*w,b[1]-3],b,[b[0]+.38*w,b[1]-4]])
       }
     }
     put('twig',14,.95,[[169,192],[205,154],[285,128],[367,154],[453,143],[541,95]]);
     put('twig',7,.87,[[454,144],[482,134],[520,112],[547,92]]);
     put('twig',6,.85,[[174,190],[136,212],[63,223]]);
     put('twig',5,.84,[[360,77],[371,61],[395,54]]);
     put('twig',9,.93,[[200,163],[247,183],[299,225],[333,237]]);
     put('twig',7,.85,[[365,154],[419,190],[463,197],[513,198]]);
     put('twig',6,.84,[[280,129],[319,94],[391,63]]);
     for(const [x,y,dx,dy,w] of [[170,192,-94,60,26],[165,192,-136,10,25],[66,222,-14,95,24],
       [247,182,4,102,26],[261,194,-46,102,26],[302,225,-13,154,28],[318,232,56,126,33],
       [314,96,22,-71,26],[334,85,97,-55,22],[357,78,98,9,23],[541,95,142,24,25],[539,96,94,-50,26],
       [517,114,55,-85,22],[454,144,89,34,22],[506,198,137,-30,26],[508,200,177,30,31]]){
       leaf(x,y,dx,dy,w, .66+.33*r(),(r()-.65)*17)
     }
     const A=leaf(425,193,202,87+58*shift,39,.89,-10);
     const B=leaf(411,188,15-shift*11,188,31,.81,5);
     return {...basics,title:'一笔怎样撇出竹叶？',topic:'成组出叶',move:'挪动右叶',
       prompt:'叶根要接枝，按出叶腹后渐提。两侧已有叶子，留意第三片会不会与它们挤成一束。',
       source:'《国画基础》· 竹叶',ref:1,relation:'fan',neighbors:[A,B],join:[[420,193]],
       width:42,ink:.98,aim:[.53,.04,.34,.1,.13],style:'blade',
       anchors:[[420,193],[490,278],[549,394]],slack:[12,61,65],
       draw:(k,s,e)=>curve([420+s,193],[487+48*k,242],[537+59*k,315],[549+52*k+e,394-23*k]),
       geom:'根接细枝，叶身挺出',near:'叶腹分开，疏密有别',cap:'实按入纸，渐提成尖'}
   }
   if(index===2||index===3){
     ground(392,393,487);
     const block=(x,y,w,h,opacity)=>{
       const at=(u,v)=>[x+w*u,y+h*v],tr=pts=>pts.map(p=>at(...p));
       put('pale',h*.79,.29*opacity,tr([[.23,.1],[.21,.56],[.11,.99]]));
       put('edge',9,opacity,tr([[0,.99],[.03,.55],[.17,.19],[.45,0],[.62,.06],[.78,0],[1,.81]]));
       put('stone',14,opacity,tr([[.18,.21],[.5,.29],[.72,.19],[.61,.91]]));
       for(let k=0;k<9;k++){
         const t=.14+r()*.72;
         put('cut',w*(.03+.18*r()),opacity*(.32+.52*r()),tr([[t,.3],[t-.05,.45],[t-.13,.64+r()*.3]]))
       }
     };
     block(31,277,172,106,.53);block(554,263,172,127,.63);
     put('pale',236,.34,[[396,201],[361,299],[312,398]]);
     put('pale',174,.26,[[518,172],[554,232],[584,361]]);
     put('edge',15,.94,[[96,402],[113,352],[163,324],[178,246],[223,211],[247,124],[333,97],[368,105],[460,75],[528,103]]);
     put('stone',19,.83,[[520,102],[552,135],[563,209],[591,227],[590,268],[621,303],[639,382]]);
     put('edge',9,.81,[[172,260],[238,234],[270,218],[296,185],[344,147],[444,118]]);
     put('twig',7,.81,[[247,124],[324,147],[380,138]]);
     put('stone',22,.65,[[112,354],[192,349],[235,327],[242,291]]);
     for(let i=0;i<27;i++){
       const x=200+r()*223,y=239+r()*106;
       put(i%3?'cut':'stone',6+r()*28,r()*.56+.18,[[x,y],[x-17,y+18],[x-22-r()*18,Math.min(399,y+34+43*r())]])
     }
     put('edge',8,.66,[[459,74],[530,104],[557,154]]);
     put('cut',31,.65,[[532,137],[552,206],[541,241]]);
     put('stone',27,.43,[[585,232],[571,320],[564,385]]);
     put('cut',20,.73,[[269,233],[183,311]]);
     put('twig',9,.8,[[195,302],[181,325],[139,349]]);
     const A=put('stone',20,.88,[[329,146],[471,118],[501+shift*24,160],[526+shift*38,260],[552+shift*34,341]]);
     const B=put('cut',39,.83,[[438,219],[393+shift*39,289],[356+shift*40,341]]);
     if(index===2)return {...basics,title:'一笔能交代两个面吗？',topic:'折带皴',move:'挪动右侧石纹',
       prompt:'横行写出石肩，在转角顿一顿，再向下折。要能辨出肩面与侧壁，两道石纹之间还得见白。',
       source:'《中国山水画法基础》· 折带皴',ref:2,relation:'keep',neighbors:[A],
       width:34,ink:.89,aim:[.92,.41,.4,.68,.69],style:'stone',
       anchors:[[224,225],[451,166],[498,357]],slack:[24,42,43],
       draw:(k,s,e)=>[[224+s,225],[295,209],[333,191],[453+k*37,165],[467+k*42,201],[483+k*42,288],[496+k*34+e,358]],
       geom:'横肩和落差都要读得出',near:'两道折线之间留白',cap:'枯笔横行，转折稍顿'}
     put('stone',28,.84,[[224,225],[304,204],[453,165],[472,215],[494,358]]);
     return {...basics,title:'斧劈落在哪一侧？',topic:'小斧劈皴',move:'挪动左侧短皴',
       prompt:'从石肩下缘切入阴面。让笔腹在上段铺开，往下逐渐收窄，把相邻两道皴之间的亮缝留下。',
       source:'《中国山水画法基础》· 小斧劈皴',ref:2,relation:'keep',neighbors:[B],
       width:55,ink:.94,aim:[.65,.06,.23,.56,.72],style:'cut',
       anchors:[[452,206],[445,283],[396,370]],slack:[16,32,40],
       draw:(k,s,e)=>[[453+s,206],[451+16*k,252],[432+34*k,299],[396+37*k+e,370]],
       geom:'顺着石坡向下切',near:'深浅相邻，分出两道皴',cap:'侧锋按入，末梢收薄'}
   }
   // A doorway and sill, with a similar silhouette to the ink-space house.
   ground(370,405,498);
   put('pale',132,.46,[[56,155],[720,155]]);
   for(let j=0;j<4;j++)put('pale',83,.81,[[18+5*j,30+30*j],[300,38+29*j],[735-4*j,27+31*j]]).gesture={...putCap()};
   function putCap(){return {head:'split',tail:'split',dry:.2,side:.47,peak:.36,belly:.12}}
   for(let i=0;i<31;i++){
     const x=40+i*22;
     put(i%4?'stone':'edge',3+11*r(),.51+.39*r(),[[x,21+48*r()],[x-10,125-r()*18]])
   }
   put('edge',22,.96,[[21,116],[266,126],[510,127],[737,119]]);
   put('bar',8,.88,[[46,141],[438,150],[709,141]]);
   for(const x of [93,526]){
     put('pale',141,.56,[[x+67,207],[x+67,330]]);
     put('bar',10,.94,[[x,333],[x,205],[x+139,206],[x+139,333]]);
     for(let k=1;k<6;k++)put('bar',5,.87,[[x+22*k,207],[x+22*k,334]]);
     put('edge',12,.96,[[x-12,334],[x+163,332]]);
     put('bar',5,.8,[[x,266],[x+139,265]]);
   }
   for(let x of [56,265,497,701])put('joint',18,.93,[[x,132],[x+3,400]]);
   for(let y of [408,419])put('stone',13,.77,[[68,y],[323,y-6],[702,y-2]]);
   const inside=put('pale',207,.45,[[375,191],[378,385]]);
   inside.gesture.head='cut';inside.gesture.tail='cut';
   const A=put('joint',19,.92,[[264,389+shift*19],[486,388+shift*19]]);
   const B=put('edge',9,.88,[[280,167],[508,167]]);
   return {...basics,title:'门框转两次，能接上门槛吗？',topic:'屋宇勾勒',move:'挪动门槛',
     prompt:'先沿左柱上行，折过门楣，再下到右侧。两脚接住门槛，门楣与横枋之间留一条白。',
     source:'《中国山水画法基础》· 屋宇',ref:3,relation:'join',neighbors:[A,B],
     width:15,ink:.96,aim:[.94,.94,.48,.14,.16],style:'bar',
     anchors:[[298,388],[298,194],[457,194],[457,388]],slack:[33,19,19,33],
     draw:(k,s,e)=>[[298,388+s],[298+k*8,194+k*12],[457+k*5,194+k*12],[457,388+e]],
     geom:'左右两柱和门楣相连',near:'柱脚接槛，门楣让开横枋',cap:'两端稳住，过角稍顿'}
 }
 return {sheet,profiles,names}
})();
