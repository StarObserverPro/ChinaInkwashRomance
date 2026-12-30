// Shared ink for the reach. Large masses are laid on transparent sheets.
// Displace and granulate the pigment once, never the finished projection.
const RiverInk=(()=>{
 const scale=1.8;
 function paper(w=900,h=500){
   const a=surf(Math.round(w*scale),Math.round(h*scale));
   a.getContext('2d').scale(scale,scale);return a
 }
 function brush(a,seed){
   const c=a.getContext('2d'),r=rng(seed);
   function mark(p,w,d,kind='beam'){
     stroke(c,inkTexture(Math.floor(r()*14),kind),p,w,d)
   }
   function shape(p,fill,d=1){
     c.save();c.globalAlpha=d;c.fillStyle=fill;c.beginPath();
     for(const point of p)c.lineTo(...point);
     c.closePath();c.fill();c.restore()
   }
   function pool(x,y,w,h,d,col='41,60,56',angle=0){
     c.save();c.translate(x,y);c.rotate(angle);c.scale(w,h);
     const g=c.createRadialGradient(0,0,0,0,0,1);
     g.addColorStop(0,'rgba('+col+','+d+')');g.addColorStop(1,'rgba('+col+',0)');
     c.fillStyle=g;c.fillRect(-1,-1,2,2);c.restore()
   }
   function dot(x,y,w,h,d,angle=-.1,color='#1d302f'){
     c.save();c.fillStyle=color;c.globalAlpha=sat(d);
     c.beginPath();c.ellipse(x,y,w,h,angle,0,PI*2);c.fill();c.restore()
   }
   // Split a loaded brush into a cluster of attached and broken leaf marks.
   function leaves(x,y,w,h,d){
     pool(x,y,w*1.47,h*1.8,.44*d);
     for(let i=0;i<8+w*2;i++){
       let t=r()*PI*2,m=r()**.59,X=x+cos(t)*w*m,Y=y+sin(t)*h*m;
       let b=(.54+r())*(.38+w*.095);
       dot(X,Y,b,b*(.36+r()*.69),d*(.12+r()*.76),r()*1.2-.8);
       if(r()<.53)dot(X+b,Y-b*.81,b*.45,b*.68,d*.56)
     }
   }
   function pine(x,y,h,d,lean=0){
     const bend=(r()-.5)*.14,stem=t=>[x+h*t*(lean+bend*sin(t*5)),y-t*h];
     mark([stem(0),stem(.34),stem(.62),stem(.85),stem(1)],.7+h*.055,d,'bone');
     for(let i=0;i<9;i++){
       const t=.36+.07*i,base=stem(t),side=(i%2?1:-1);
       const w=(1.18-t)*(.19+r()*.33)*h;
       const X=base[0]+side*w,Y=base[1]-h*(r()*.13-.024);
       mark([base,[X-side*w*.43,Y+.065*h],[X,Y]],.43+h*.023,d*.92);
       leaves(X,Y,h*(.054+r()*.105),h*(.046+r()*.026),d)
     }
     leaves(...stem(1),h*.14,h*.069,d)
   }
   return {c,r,mark,shape,pool,dot,leaves,pine}
 }
 function bleed(a,amount=1,depth=.26){
   const w=a.width,h=a.height,c=a.getContext('2d'),r=rng(5426+w);
   const src=c.getImageData(0,0,w,h),out=c.createImageData(w,h);
   const start=src.data,end=out.data;
   const field=Array.from({length:65536},()=>r()-.5);
   function n(x,y){
     const i=x|0,j=y|0,k=i+j*251;
     return mix(mix(field[k&65535],field[(k+1)&65535],x-i),
       mix(field[(k+251)&65535],field[(k+252)&65535],x-i),y-j)
   }
   for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i+=4){
     const slow=n(x*.045,y*.052),b=n(x*.18,y*.24),f=n(x*.53,y*.67);
     let X=x+Math.round(amount*(2.28*b+2.7*slow+1.5*f));
     let Y=y+Math.round(amount*(1.94*f+2.54*n(y*.23,x*.14)+3.1*n(y*.044,x*.054)));
     if(X<0||Y<0||X>=w||Y>=h)continue;
     const j=(Y*w+X)*4;
     if(!start[j+3])continue;
     const l=(1+depth*(slow+b*.68+f*.57+.39*(r()-.5)));
     end[i]=start[j];end[i+1]=start[j+1];end[i+2]=start[j+2];
     end[i+3]=start[j+3]*l
   }
   c.putImageData(out,0,0);return a
 }
 return {scale,paper,brush,bleed}
})();

const Valley=(()=>{
 const {paper,brush,bleed}=RiverInk;
 function mountain(b,line,foot,d,trees=0){
   const {c,r,mark,pool,pine,shape,leaves}=b;
   const x0=line[0][0],L=line.at(-1)[0]-x0;
   const heights=[noise(r,13),noise(r,45),noise(r,118)];
   function crest(x){
     const t=(x-x0)/L;
     let j=1;while(j<line.length-1&&line[j][0]<x)j++;
     const a=line[j-1],b=line[j];
     return mix(a[1],b[1],sat((x-a[0])/(b[0]-a[0])))+
       heights[0](t)*4.6+heights[1](t)*1.85+heights[2](t)*1.1
   }
   const top=Array.from({length:Math.ceil(L)+1},(_,i)=>[x0+i,crest(x0+i)]);
   const low=Math.min(...top.map(p=>p[1]));
   const tint=c.createLinearGradient(0,low,0,foot);
   tint.addColorStop(0,'#314241');tint.addColorStop(.52,'#50645edd');tint.addColorStop(1,'#778b8300');
   shape([...top,[x0+L,foot],[x0,foot]],tint,d*.74);
   for(let i=0;i<L*.24;i++){
     let x=x0+r()*L,y=crest(x)+2,h=foot-y;
     if(h<8)continue;
     const len=h*(.26+r()*.72),dx=len*(.34+r()*.46),w=3+r()*20;
     const s=crest(x+4)>crest(x)?1:-1;
     const p=[[x,y],[x+s*dx*.22,y+len*.36],[x+s*dx*.38,y+len*.53],[x+s*dx,y+len]];
     mark(p,w,d*(.06+r()*.32),'wash');
     if(r()<.48){
       mark(p,1.8+w*.24,d*(.18+r()*.4),'dry');
       for(let k=0;k<3;k++){
         const t=r()*dx*.18;
         mark(p.slice(0,3).map(([X,Y])=>[X+t+r()*3,Y+r()*9]),r()*2+.38,d*(.19+r()*.57),'fine')
       }
     }
     if(r()<.39)pool(x,y+6,10+w,10+w*.4,.23*d)
   }
   for(let i=0;i<L*.12;i++){
     const x=x0+r()*L,y=crest(x);
     if(y>foot-8)continue;
     if(r()<.41)mark(top.slice(Math.floor(x-x0),Math.floor(x-x0)+r()*22+3),1.2+r()*2.8,d*.64,'dry');
     leaves(x,y+r()*5,1+r()*6,1+r()*2,d*.72);
     if(r()<trees)pine(x,y+3,7+16*r(),d*1.16,(r()-.5)*.48)
   }
 }
 function distant(){
   const p=paper(1010,265),b=brush(p,1271);
   mountain(b,[[-7,96],[62,69],[80,52],[114,62],[136,74],[174,96],[216,105],[250,143],[355,171],[413,207]],218,.18);
   mountain(b,[[224,194],[344,164],[369,149],[383,153],[428,129],[477,147],[517,175],[572,178],[640,203]],221,.13);
   mountain(b,[[475,176],[540,155],[590,110],[642,124],[680,89],[742,66],[759,48],[790,72],[837,111],[922,86],[1017,63]],218,.14);
   return bleed(p,1,.31)
 }
 function middle(){
   const p=paper(1010,267),b=brush(p,237),{r,mark,shape,pool,pine,leaves}=b;
   mountain(b,[[306,218],[403,187],[446,184],[495,167],[536,156],[572,159],[605,183],[663,184],[730,223]],226,.235,.13);
   // A pale tower sets a much smaller scale behind the roofs.
   const x=564;
   pool(x,161,42,20,.14);
   for(let i=0;i<5;i++){
     const w=4.2+i*.96,y=117+i*7.4;
     shape([[x-w,y+2],[x+w,y+2],[x+w,y+10],[x-w,y+10]],'#f3f0e4',.84);
     mark([[x-w*.91,y+1],[x-w*.91,y+9]],1.6,.34);
     mark([[x+w*.76,y],[x+w*.7,y+9]],2.42,.46);
     mark([[x+.3,y+2],[x+.35,y+7]],2.27,.48);
     shape([[x-w*1.63,y],[x-w*.73,y-.9],[x,y-(i?3.4:5.4)],[x+w*.8,y-1],[x+w*1.67,y-.48],[x+w*.91,y+2],[x-w,y+2]],'#213432',.55);
     mark([[x-w*1.62,y-2],[x-w,y+.71],[x+1,y+1.48],[x+w,y+.22],[x+w*1.66,y-2]],1.88,.38,'bone')
   }
   mark([[x,113],[x,106]],1.3,.55);
   leaves(x,154,17,6,.41);pine(x+14,160,19,.44,.05);
   mountain(b,[[-5,84],[25,61],[44,58],[70,76],[82,118],[104,128],[119,143],[166,152],[187,167],[238,182],[317,213]],236,.56,.43);
   mountain(b,[[647,215],[718,164],[750,169],[819,156],[842,140],[868,145],[898,130],[970,88],[1020,76]],235,.35,.22);
   for(let i=0;i<36;i++){
     let x=r()*940;
     pool(x,178+r()*38,75+r()*95,5+r()*12,.11+r()*.5,'250,248,237',-.033)
   }
   // A distant thread of water must still be visible through the bridge.
   for(const [a,b,y] of [[120,421,226],[378,627,219],[60,324,235],[454,709,231]]){
     pool((a+b)*.5,y-2,(b-a)*.56,6,.21);
     mark([[a,y],[(a+b)/2,y-2],[b,y]],3.1,.32);
     for(let i=0;i<23;i++){
       const u=r(),h=sin(PI*u)*(2+r()*6);
       leaves(mix(a,b,u),y-h*.55,4+r()*7,h*.66,.21)
     }
   }
   return bleed(p,.9,.25)
 }
 function bank(){
   const p=paper(1040,306),b=brush(p,726),{r,pool,mark,pine,shape,leaves}=b;
   for(const [X,Y,L,H] of [[0,254,286,29],[455,258,139,10],[775,251,365,32]]){
     pool(X+L/2,Y-3,L*.58,H*.77,.37);
     const edge=Array.from({length:26},(_,i)=>[X+i*L/25,Y-H*(.48+.5*cos(i*.13))*(.54+r()*.61)]);
     shape([...edge,[X+L,Y],[X,Y+1]],'#c6ccbf',.89);
     for(let i=0;i<L/5;i++){
       let x=r(),l=X+x*L,y=Y-r()*4,w=5+r()*46,h=3+r()*H*(1-x);
       mark([[l-w*.7,y],[l-w*.24,y-h*.68],[l+.22*w,y-h*.93],[l+w*.62,y]],1+r()*4,.26+r()*.5,'dry');
       mark([[l,y-h*.64],[l+w*.66,y]],h*.82,.34+r()*.48,'wash');
       leaves(l,y-h*.88,3+r()*8,r()*4,.41+r()*.45)
     }
     for(let i=0;i<13;i++){
       const x=X+r()*L;
       mark([[x-52,Y+r()*3],[x+1,Y+r()*4],[x+28,Y+1]],.61+r()*4,.19+r()*.55)
     }
   }
   for(const [x,y,h,s] of [[2,235,70,.15],[36,243,52,-.18],[65,238,89,.07],[102,239,62,-.18],[134,245,42,.31],[155,244,27,.13],[243,248,18,.13],[489,254,26,.26],[510,249,33,.05],[956,242,80,-.07],[918,240,65,-.33],[895,241,44,.07]]){
     pine(x,y,h,.71+r()*.26,s)
   }
   for(let i=0;i<50;i++){
     let x=r()*181,y=239-(1-x/181)*r()*49;
     leaves(x,y,6+r()*15,3+r()*8,.21+r()*.62)
   }
   return bleed(p,.86,.25)
 }
 return {distant,middle,bank}
})();
