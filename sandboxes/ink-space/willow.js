// A bank-side willow. Work down the weight-bearing boughs first, then
// write the pendant shoots in two planes so the village can show through.
const Willow=(()=>{
 function make(){
   const trunk=surf(1620,900),veil=surf(1620,900),r=rng(226943);
   const dev=()=>r()*2-1,ink='#14201e',ash='#394136',leaf='#2d3f35';
   let c=trunk.getContext('2d');c.scale(1.8,1.8);
   // The third coordinate carries the breadth of the wet footprint.
   function spine(nodes){
     const path=[];
     for(let i=0;i+1<nodes.length;i++){
       const a=nodes[i-1]||nodes[i],b=nodes[i],e=nodes[i+1],f=nodes[i+2]||e;
       const n=Math.ceil(Math.hypot(e[0]-b[0],e[1]-b[1])*.92);
       for(let j=0;j<n;j++){
         const t=j/n,s=1-t;
         path.push(b.map((v,k)=>mix(v,e[k],t*t*(3-2*t))+
           .41*s*t*(s*(e[k]-a[k])-t*(f[k]-b[k]))))
       }
     }
     path.push(nodes[nodes.length-1]);
     return path.map(([x,y,w],i)=>{
       const a=path[i-1]||path[i],b=path[i+1]||path[i],dx=b[0]-a[0],dy=b[1]-a[1];
       const d=Math.max(.01,Math.hypot(dx,dy));
       return [x,y,w,-dy/d,dx/d]
     })
   }
   function band(path,offset,width,opacity,col,start=0,end=1,fray=.12){
     const a=start*(path.length-1)|0,b=Math.ceil(end*(path.length-1)),n=b-a;
     if(n<1)return;
     const drift=noise(r,1+(n/9|0)),pressure=noise(r,1+(n/6|0));
     const turn=dev()*.12;
     c.beginPath();
     for(const side of [-1,1])for(let j=0;j<=n;j++){
       const i=side<0?j:n-j,[x,y,w,nx,ny]=path[a+i],t=i/n;
       const fade=Math.min(1,t*13+.27,(1-t)*6+.04);
       const q=w*(offset+fray*(drift(t)*.63+turn*t)+
         side*width*.5*fade*(1+fray*(pressure(t)+dev()*.6)));
       c.lineTo(x+nx*q,y+ny*q)
     }
     c.closePath();c.globalAlpha=sat(opacity);c.fillStyle=col;c.fill()
   }
   // Wash once, use the side of the brush for the shaded edge, and let
   // broken strokes of differing lengths follow the twist of the trunk.
   function bough(a,d=1){
     const p=spine(a),span=Math.max(...a.map(q=>q[2]));
     band(p,0,1.12,.13*d,ash,0,1,.13);
     band(p,0,1,.27*d,ash,0,1,.085);
     band(p,.24,.58,.43*d,ink,0,1,.17);
     band(p,-.40,.14,.56*d,ink,0,1,.13);
     for(let i=0;i<Math.min(130,2.8*span+p.length*.06);i++){
       let t=r()*.95;
       const z=dev()*.47;
       band(p,z,(.75+2.9*r()**3)/Math.max(10,span),(.17+r()*.42)*d,
         z<0&&r()<.36?'#e7dfc2':ink,t,Math.min(1,t+.025+r()**2*.36),.095)
     }
     // Leave paper under the wood, so the far roofs pass behind it.
     if(span>=8){
       c.globalCompositeOperation='destination-over';
       band(p,0,.87,.99,'#f4eeda',0,1,.07);
       c.globalCompositeOperation='source-over'
     }
     return p
   }
   function stroke(a,d=.72,color=ink){
     const p=spine(a);
     band(p,0,1.16,d*.22,color,0,1,.18);
     band(p,.03,.91,d,color,0,1,.16)
   }
   function moss(x,y,n,w,dx,dy,d){
     for(let i=0;i<n;i++){
       const u=r(),a=x+u*dx+dev()*w,b=y+u*dy+dev()*w;
       const size=w*(.14+.88*r()**2);
       stroke([[a,b,size*.63],[a+size*.52,b-size*.2,size],[a+size*1.47,b-size*.4,.3]],d*(.35+r()*.59))
     }
   }
   function twig(a){stroke(a,.68)}
   // Receding roots and the dry spar breaking off to the right.
   bough([[868,410,22],[884,411,14],[888,422,8],[909,428,2]],.8);
   bough([[867,249,17],[886,207,11],[885,183,10],[891,168,8],[890,150,7],[902,118,4],[916,105,.5]],.86);
   twig([[888,185,4],[877,164,3],[877,151,2.4],[872,146,1],[873,136,.1]]);
   bough([[870,184,12],[865,138,10],[871,112,7],[896,91,7],[906,66,4],[921,58,0]],.89);
   twig([[866,126,4],[857,108,2.4],[841,98,1.1],[840,89,.2]]);
   // The root flares towards the bank. A band of paper is left in the bark.
   bough([[874,450,11],[862,435,49],[868,417,48],[858,395,35],[852,374,33],[858,350,34],
     [869,332,32],[873,306,35],[879,274,31],[875,248,34],[862,214,25],[858,193,23],
     [864,169,27],[857,135,24],[830,105,18],[819,69,17],[804,46,14],
     [787,34,11],[760,30,8],[747,21,7],[724,21,4],[699,11,.2]]);
   bough([[865,396,19],[846,411,15],[839,430,10],[827,437,8],[808,438,3],[798,446,0]]);
   bough([[857,405,15],[860,431,12],[858,439,8],[848,453,0]]);
   bough([[869,404,16],[880,423,11],[880,436,9],[889,448,4],[910,449,1]],.78);
   twig([[844,412,3],[831,419,2.3],[829,429,1.5],[820,435,.3]]);
   // A few incisive returns over knots and exposed roots.
   for(const a of [
     [[840,399,1],[834,378,3],[835,361,4.8],[840,353,2],[838,348,.1]],
     [[850,381,1],[844,362,3],[848,349,2],[864,327,5],[866,309,.1]],
     [[853,396,4],[845,381,2.3],[844,366,.3]],
     [[875,334,.1],[886,314,3],[886,298,2.5],[893,275,.3]],
     [[874,303,.2],[881,276,5],[882,264,2],[879,257,.2]],
     [[863,280,2],[860,265,3.6],[863,253,5],[860,235,.3]],
     [[864,256,.5],[857,245,4],[858,232,2.4],[847,211,.1]],
     [[850,214,.1],[846,201,3.4],[847,189,2.2],[853,165,.1]],
     [[858,187,.5],[855,172,4],[856,159,2.5],[850,137,.1]],
     [[876,177,1],[878,165,4],[870,138,.2]],
     [[846,134,2],[832,121,3],[826,111,.1]],
     [[817,93,2],[813,69,2.5],[809,62,.2]]
   ])twig(a);
   bough([[860,153,19],[846,130,15],[816,111,12],[794,102,10],[771,81,9],
     [765,64,7.5],[749,55,6],[727,53,4],[709,39,3.7],[685,36,3],[657,45,2],[634,47,.2]]);
   bough([[812,108,8],[795,92,6],[772,88,4],[761,82,3],[739,81,2],[719,93,.1]]);
   bough([[828,100,10],[809,78,6.5],[798,58,5],[792,55,3],[783,39,1.6],[773,34,.2]],.85);
   bough([[804,46,10],[812,27,7],[834,9,6],[833,-5,4],[842,-25,.1]]);
   bough([[818,26,5.8],[836,19,4],[846,23,4.7],[868,20,2.6],[886,29,.2]],.85);
   twig([[787,36,5],[781,26,3.5],[775,10,3],[761,-4,.4]]);
   twig([[761,60,3],[748,48,2],[738,43,1.3],[734,36,.2]]);
   twig([[724,20,2.7],[702,23,2.3],[690,20,1],[662,23,.2]]);
   twig([[708,40,2.1],[691,43,1.8],[676,55,.7],[667,58,.1]]);
   twig([[731,54,2],[713,55,1.2],[699,64,.2]]);
   twig([[800,108,1.6],[783,109,1],[776,114,.2]]);
   twig([[898,84,4],[884,79,2.5],[868,80,1],[855,76,.2]]);
   twig([[855,352,6],[838,333,4],[836,321,2],[822,307,.4]]);
   twig([[836,328,2],[826,325,1.2],[811,327,.1]]);
   for(const m of [[837,414,15,6,12,-9,.93],[857,342,14,5,-12,12,.82],[854,290,8,4,7,-12,.65],
     [875,248,19,5,4,-14,.91],[847,190,10,4,4,-13,.83],[840,128,14,5,16,6,.86],
     [803,103,12,4,-16,-7,.79],[818,82,9,4,-2,-13,.81],[770,85,8,3,-5,-7,.74],
     [759,27,13,4,15,3,.79],[643,46,6,3,10,-3,.73],[826,323,9,3,9,-5,.73]])moss(...m);


   // Spalled bark and a hollow under the old cut branch.
   const old=spine([[859,315,4],[867,296,12],[865,278,16],[857,261,7],[860,250,1]]);
   band(old,0,.84,.79,ink,0,1,.22);
   band(old,.14,.33,.78,ink,0,1,.34);
   band(old,-.44,.29,.67,'#d6cead',.21,.88,.19);
   twig([[853,314,1],[855,300,3],[857,296,3],[857,283,4],[862,276,.1]]);
   twig([[857,257,1],[854,266,3],[849,271,5],[848,275,3.4],[853,288,1.2],[852,294,.1]]);
   twig([[851,271,2],[857,273,3],[858,278,2],[854,283,.1]]);
   twig([[848,183,4],[845,177,3],[846,169,.4]]);
   for(const m of [[851,272,11,5,5,15,.91],[851,289,4,5,4,17,.83],
     [874,312,8,5,9,-8,.94],[858,344,9,4,-9,12,.85],
     [834,364,12,5,3,-6,.77],[886,320,7,4,4,-6,.76],[881,401,14,6,-8,-16,.75],
     [821,109,18,4,6,4,.91],[816,64,14,4,-8,-7,.91],[757,53,12,4,-6,-4,.81],
     [865,167,10,6,14,-22,.87],[805,100,9,6,-11,-7,.74]])moss(...m);

   function willow(x,y,length,drift,d,size){
     const bow=4+6*r(),lift=4+r()*7,wave=dev()*5;
     const pos=t=>[x+t*drift-bow*sin(t*PI*.91)+wave*sin(t*6),
       y+t*length-lift*sin(PI*Math.min(1,t*2.4))];
     const shoot=Array.from({length:10},(_,i)=>[...pos(i/9),mix(size*1.21,.1,i/9)]);
     stroke(shoot,d*.73);
     for(let t=.036+r()*.10;t<.97;){
       const side=r()<.44?1:-1,n=2+(r()*4|0),tone=d*(.61+.49*r()),k=size*(.61+.68*r());
       for(let i=0;i<n;i++){
         const u=Math.min(1,t+r()*.12),[a,b]=pos(u);
         const height=(11+16*r())*k*(1-.34*u),bend=(i%2?-1:1)*side;
         const slant=bend*(2.5+6*r())*k+drift*.061,l=(.94+2.21*r())*k;
         stroke([[a,b,.26],[a+slant*.64,b+height*.29,l],
           [a+slant*.94,b+height*.58,l*.69],[a+slant+dev()*1.4,b+height,.05]],
           tone*(.58+.52*r()),r()<.62?leaf:ink)
       }
       t+=(8+r()**1.4*29)/length
     }
   }
   function curtain(x,y,n,span,w,h,d,size){
     for(let i=0;i<n;i++){
       const u=i/Math.max(1,n-1),reach=span*u;
       willow(x+reach,y+u*w+dev()*2,h*(.46+.58*r()),-10+dev()*14,
         d*(.54+.6*r()),size*(.72+.35*r()))
     }
   }
   curtain(648,45,6,28,-5,90,.5,.83);
   curtain(681,37,4,24,3,95,.4,.87);
   curtain(705,21,6,31,0,94,.39,.89);
   curtain(756,32,7,36,10,93,.52,.92);
   curtain(834,20,9,41,3,79,.5,.88);
   curtain(876,79,6,33,6,123,.43,1);
   curtain(751,84,4,27,1,104,.48,1);
   curtain(793,101,6,27,11,135,.45,.96);
   c=veil.getContext('2d');c.scale(1.8,1.8);
   curtain(736,18,3,21,9,109,.71,.94);
   curtain(636,46,4,12,0,99,.82,.98);
   curtain(666,53,4,15,-2,126,.71,.93);
   curtain(706,58,3,17,-4,61,.74,.93);
   curtain(732,82,6,24,0,105,.84,1.07);
   curtain(774,108,5,15,0,110,.76,1.08);
   curtain(811,110,4,20,14,68,.81,1.04);
   curtain(854,22,6,22,3,87,.85,1.14);
   curtain(891,86,5,23,-8,142,.89,1.15);
   // Let a little ink wick sideways at the tooth of the paper. Keep the
   // finest tips readable and let dry gaps break the heavier body strokes.
   function paper(canvas){
     const ctx=canvas.getContext('2d'),w=630,h=844;
     const pixels=ctx.getImageData(canvas.width-w,0,w,h),src=pixels.data.slice(),out=pixels.data;
     const grain=Float32Array.from({length:w*h},dev);
     for(let y=3;y<h-3;y++){
       for(let x=3;x<w-3;x++){
         const k=y*w+x,i=4*k;
         const g=grain[k],f=grain[k+w]+grain[k-1]+grain[k+w-1]+g;
         const a=src[i+3],j=i+4*((f>.25?1:-1)+w*(grain[k+1]>0?1:-1));
         const bleed=(.12+.06*g)*src[j+3]+(.06+.03*grain[k-w])*src[2*j-i+3];
         if(!a&&!bleed)continue;
         const from=a?i:src[j+3]?j:2*j-i;
         out[i+3]=(a*(.815+.036*g+.023*f)+bleed)*(a>8&&f< -2.64?.66:1);
         for(let ch=0;ch<3;ch++)out[i+ch]=src[from+ch]*(.98+.14*g)+2*f
       }
     }
     ctx.putImageData(pixels,canvas.width-w,0)
   }
   paper(trunk);paper(veil);
   return {trunk,veil}
 }
 return {make}
})();
