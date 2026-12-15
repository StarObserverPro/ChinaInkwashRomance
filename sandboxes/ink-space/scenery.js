// Fixed, two-dimensional mounting. It is excluded from the architectural stroke count.
const baseColor='#f8f5eb';
let scenicCache;
function scenery(w,h){
 if(scenicCache&&scenicCache.width===w&&scenicCache.height===h)return scenicCache;
 const img=surf(w,h),c=img.getContext('2d'),r=rng(72090);
 const W=1540,H=Hfrom(w,h),base=Math.min(H*.8,.505*H+590);
 function Hfrom(a,b){return 1540*b/a}
 c.scale(w/W,w/W);
 function line(pts,width,alpha,kind='dry'){
   stroke(c,inkTexture(Math.floor(r()*10),kind),pts,width,alpha)
 }
 function mountain(y,amp,peaks,alpha){
   let a=noise(r,11),b=noise(r,56),d=noise(r,273);
   const points=[];
   for(let x=-3;x<W+5;x+=2){
     let t=sat(x/W),high=0;
     for(let [at,rise,reach] of peaks)high+=rise*Math.exp(-(((t-at)/reach)**2));
     points.push([x,y-amp*(high+.125*a(t)+.052*b(t)+.023*d(t))+(r()-.5)*2])
   }
   let col=c.createLinearGradient(0,y-amp*1.4,0,y+amp*.07);
   col.addColorStop(0,'rgba(70,90,88,'+alpha+')');col.addColorStop(1,'rgba(70,90,88,0)');
   c.fillStyle=col;polygon(c,[...points,[W+3,y+amp*.1],[-3,y+amp*.1]]);c.fill();
   for(let j=0;j<260;j++){
     let [x,top]=points[Math.floor(r()*points.length)];
     let btm=top+(y-top)*(.18+r()*.82),dx=(r()-.45)*50;
     line([[x,top],[x+dx*.28,mix(top,btm,.47)],[x+dx,btm]],4+r()*29,alpha*(.038+.16*r()),'wash')
   }
 }
 mountain(H*.61,H*.31,[[.08,.61,.12],[.22,.65,.12],[.82,.92,.14],[.935,.77,.082]],.24);
 mountain(H*.64,H*.29,[[.025,.89,.16],[.23,.47,.09],[.74,.4,.13],[.93,.84,.11]],.24);
 mountain(H*.69,H*.18,[[.02,.93,.2],[.14,.33,.09],[.93,.89,.12]],.36);
 for(let i=0;i<240;i++){
   let x=r()*W, y=base+H*(-.15+.23*r());
   line([[x,y],[x+12+r()**2*214,y+(r()-.5)*3]],1+r()*4.5,.05+r()*.12);
 }
 for(let i=0;i<140;i++){
   let x=266+r()*956,y=base+((r()+r())*.5-.5)*Math.min(160,H*.135);
   line([[x-24,y],[x+32+r()*163,y-4*r()]],r()**2*19+2,.06+r()**3*.4,i%4?'dry':'wash')
 }
 // Clumps of low bank stones and grass.
 for(let j=0;j<26;j++){
   let side=j%2?-1:1,x=785+side*(270+r()*230),y=base+(r()-.54)*Math.min(150,H*.13),s=5+r()**2*39;
   line([[x-s,y],[x-.35*s,y-.58*s],[x+.35*s,y-.48*s],[x+s,y]],s*.22+.8,.24+r()*.5,'bone');
   line([[x-.1*s,y-.35*s],[x+.9*s,y]],s*.85,.24+r()*.56);
   for(let k=0;k<7;k++){
      let dx=(r()-.5)*44,dy=4+r()**2*32;
      line([[x,y],[x+.26*dx,y-.65*dy],[x+dx,y-dy]],1+r()*4,.29+r()*.54,'fine')
   }
 }
 function tree(x,y,size,opacity){
   c.save();c.translate(x,y);c.scale(size,size);
   function branch(x,y,angle,L,d,thick){
     let pts=[[x,y]];
     for(let k=0;k<4;k++){angle=Math.min(.13,Math.max(-3.25,angle+(r()-.51)*.57));x+=cos(angle)*L/4;y+=sin(angle)*L/4;pts.push([x,y])}
     line(pts,thick*1.65,opacity,'bone');
     if(d>1)line(pts.map(([x,y])=>[x+thick*.26,y]),thick*.75,opacity*.72);
     if(d){
       branch(x,y,angle*.65-.53+(r()-.5)*.5,L*(.66+r()*.17),d-1,thick*.69);
       branch(x,y,angle+(r()<.5?-1:1)*(.47+r()*.86),L*(.45+r()*.29),d-1,thick*.55);
       if(r()<.6)branch(...pts[2],angle+(r()-.5)*2.7,L*.54,d-1,thick*.51)
     }else{
       for(let k=0;k<21;k++){
         let dx=(r()+r()-1)*47,dy=(r()+r()-1)*28;
         line([[x+dx,y+dy],[x+dx+3+r()*12,y+dy-12*r()]],3+r()*10,opacity*(.26+.67*r()),k%4?'beam':'wash')
       }
     }
   }
   branch(0,0,-1.8,124,5,16);
   c.restore()
 }
 tree(1288,base-36,Math.min(.8,H/1010),.44);
 tree(367,base-17,Math.min(1.09,H/840),.92);
 tree(303,base-11,Math.min(.79,H/1250),.77);
 for(let j=0;j<5;j++){
   let x=935+r()*164,y=H*(.16+r()*.09),s=4+r()*9;
   line([[x-s,y-s*.33],[x-.25*s,y-s*.13],[x,y+s*.19],[x+.25*s,y-.31*s],[x+s,y-.7*s]],2+r(),.65,'bone')
 }
 scenicCache=img;return img
}

// Contact strokes follow the building footprint. The bank behind them stays on paper.
function footing(c,project){
 const r=rng(2751),corners=[];
 for(const x of [-2.16,2.16])for(const z of [-1.38,1.38])corners.push(project([x,0,z]));
 const mid=project([0,0,0]),bottom=Math.max(...corners.map(p=>p[1]));
 const touch=(x,y,l,t,a,k='dry',rise=0)=>stroke(c,inkTexture(Math.floor(r()*10),k),[[x,y],[x+l*.4,y+rise*.45-.035*r()],[x+l,y+rise]],t,a);
 for(let i=0;i<70;i++){
   const y=mix(mid[1]-.35,bottom+.31,r()),x=mid[0]+(r()+r()-1)*3.6;
   touch(x-1.3,y,.8+r()*2.9,.045+.38*r(),.07+.33*r()**2,i%4?'dry':'wash',.052*(r()-.5))
 }
 for(const [i,j] of [[0,1],[0,2],[1,3],[2,3]]){
   const a=corners[i],b=corners[j];
   for(let n=0;n<22;n++){
     const f=r(),p=between(a,b,f),d=sub(b,a),k=.09+r()*.2;
     touch(p[0]-.13,p[1]+r()*.19,d[0]*k+.17,.1+r()*.24,.12+r()*.47,n%3?'dry':'wash',d[1]*k)
   }
   for(let n=0;n<11;n++){
     const p=between(a,b,r());
     touch(p[0]-.08,p[1]+r()*.065,.065+r()*.18,.03+r()*.11,.35+r()*.48,'beam',-.07*r());
   }
 }
}
