// Right-bank settlement. The dark parts of the eaves belong to the roofs,
// the light gables hold out the washes behind them. Keep the air between trees.
const Haven=(()=>{
 function make(){
  const S=1.8, plate=surf(900*S,500*S), c=plate.getContext('2d',{willReadFrequently:true});
  c.scale(S,S);
  const R=rng(60014), j=n=>(R()*2-1)*n, ink='#101d1d', plaster='#faf6ea';
  function fill(tone,col=ink){c.globalAlpha=Math.min(1,tone);c.fillStyle=col;c.fill()}
  function area(a,col,...p){
   c.beginPath();for(let i=0;i<p.length;i+=2)c.lineTo(p[i],p[i+1]);fill(a,col)
  }
  // One stroke, given its turning points and local pressure.
  function drag(a,w,p,col=ink){
   const left=[],right=[];
   let drift=j(.2),gain=.84;
   for(let i=3;i<p.length;i+=3){
    const x=p[i-3],y=p[i-2],dx=p[i]-x,dy=p[i+1]-y,d=Math.hypot(dx,dy)||.01,n=Math.ceil(d/1.36);
    for(let k=i===3?0:1;k<=n;k++){
     const t=k/n;
     drift=drift*.78+j(.08+.018*w);gain=gain*.64+.36+j(.17);
     const v=mix(p[i-1],p[i+2],t)*w*.5*gain;
     for(let s of [-1,1]){
      const b=(drift+s*v)/d;
      (s<0?left:right).push([x+t*dx-b*dy,y+t*dy+b*dx])
     }
    }
   }
   c.beginPath();for(const [x,y] of left.concat(right.reverse()))c.lineTo(x,y);fill(a,col)
  }
  function shutter(x,y,w,h,t){
   const X=x+j(.33);
   area(.67*t,ink,x,y,x+w,y-.17,X+w,y+h,X,y+h+.38);
   dash(.82*t,.8,x-.8,y,x+w+1.4,y-.29);
   dash(.75*t,.9,x-.79,y+h,x+w+1.2,y+h-.11);
   if(w>3.4)dash(.69*t,.63,x+w*.47,y+.25,X+w*.46,y+h,plaster)
  }
  const dash=(a,w,x,y,X,Y,col)=>drag(a,w,[x,y,.72,x*.64+X*.36,y*.64+Y*.36,1.13,X,Y,.22],col);
  function dab(a,x,y,rx,ry,angle,col){
   c.beginPath();c.ellipse(x,y,rx,ry,angle,0,2*PI);fill(a,col)
  }
  function tuft(x,y,s,t){
   // Let several broken clusters share a single, much paler wash.
   const h=s*(.54+R()*.49);
   for(let i=0;i<7;i++)dab(t*.095,x+j(s*.53),y+j(.52*h),s*(.41+R()*.48),h*(.34+R()*.37),j(.5));
   for(let k=0;k<13;k++){
    const b=R()*2*PI,r=R()**.62, X=x+r*s*cos(b),Y=y+r*h*sin(b),g=t*(.24+R()*.48);
    const w=s*(.12+R()*.21);
    dab(.42*g,X,Y,w*1.26,w*.96,j(.8));
    for(let i=0;i<9;i++){
     const l=(.78+R())*(.51+.11*s);
     dab(g*(.32+R()*.63),X+j(w),Y+j(w*.85),l*(.56+.63*R()),l*(.29+.48*R()),j(1.05))
    }
   }
  }
  function tree(x,y,h,t,lean=0){
   const w=.044*h;
   const stem=[x,y,1.34,x-1,y-.15*h,.96,x+lean*.42,y-.37*h,.8,x+lean*.32,y-.52*h,.73,
    x+lean*.86,y-.73*h,.43,x+lean,y-.96*h,.03];
   drag(.77*t,w,stem);drag(.33*t,1.77*w,stem);
   const crown=[];
   for(let i=0;i<8;i++){
    const u=i/8,z=.34+.44*u,s=i%2?-1:1;
    const a=x+z*lean,b=y-z*h,X=a+s*h*(.273+j(.128))*(1-u*.4),Y=b-h*(.11+R()*.18);
    drag(t*.87,w*(.5-.21*u),[a,b,1,a+(X-a)*.3,b-.07*h,.92,X+(a-X)*.27,Y+.045*h,.55,X,Y,.13]);
    for(let k=0;k<3;k++)dash(.6*t,.6+R()*.32,(a+X)/2,(b+Y)/2,X+j(.11*h),Y+j(.08*h));
    crown.push([X,Y,h*(.076+R()*.113),t*(.55+.48*R())])
   }
   for(const p of crown)tuft(...p);
  }
  function house(x,y,h,len,side,t,high=false){
   c.save();c.translate(x,y);c.scale(side,1);
   const g=h*.37, r=-h, e=-h*.66, q=1+j(.98), b=g+len;
   area(.66+.33*t,plaster,-g,0,-g,e,.2,r,len,r+q,b,e+q,b,0);
   // The water-facing side recedes into the shadow of the eave.
   area(.16*t,ink,g,e-.8,b,e+q-1,b,.2,g,-.4);
   for(let i=0;i<13;i++){
    const u=R()*(b+g)-g;
    dash(t*(.045+.057*R()),2+R()*6,u,0,u+j(.8),-h*R()*.62)
   }
   drag(.36*t,h*.19,[g-1,e+2,.6,b*.7,e+3,1,b+1,e+q+2,.45]);
   // Tile wash, restrained broken ridging and the turning sweep of the gutter.
   area(t*.73,ink,-1,r+1,len+1,r+1+q,len+g*.57,r+.24*h,b+4,e-1,b,e+q+1,g,e+1);
   drag(t*.67,2,[.4,r-2,.49,4,r,1,len*.57,r+1.2,.83,len-3,r+q,.94,len+1,r+q-2,.39]);
   for(let i=0;i<len;i+=1.1+R()*2.1){
    const a=i/len;
    drag(t*(.17+.5*R()),.88+R()*2.36,[i,r+1+q*a,.67,i+.41*g,r+.19*h+q*a,1,g+i,e+q*a-1,.48],R()<.08?plaster:ink)
   }
   drag(.9*t,3,[-g-3,e+1,.27,-g*.44,r+.21*h,.95,.5,r-1,1,g*.41,r+.17*h,.9,g,e,1.08,
       g+len*.37,e+1.3,.82,b-3,e+q,.95,b+4,e-2,.27]);
   drag(.84*t,1,[-g,e,1,-g+.3,e*.55,.92,-g-.4,-1,.17]);
   dash(t*.55,1.2,g,e,g-.42,-2);dash(t*.9,1.48,b,e,b+.28,0);
   if(high){
    const o=-g-1;
    const cap=[o,e-3,1,o+g*.52,e-4,.87,o+g*.5,r-2,.88,.5*g,r-2,1,.5*g,e-4,.84,g+1,e-4,.82];
    area(.96,plaster,o,e-3,o+g*.52,e-4,o+g*.5,r-2,.5*g,r-2,.5*g,e-4,g+1,e-4,g,e+3,0,e+5,-g,e+1);
    drag(t*.86,1.7,cap);dash(.8*t,2.7,-g*.72,r-2,g*.63,r-2.3)
   }
   if(h>27){
    const u=-g*.17,y0=e-1;
    shutter(u-h*.04,y0,h*.082,h*.12,t);
    dash(.67*t,.95,u-3,y0,u+3,y0-.1)
   }
   const count=Math.max(1,Math.floor(len/10));
   for(let i=0;i<count;i++){
    const u=g+len*(i+.43)/count,f=R(),y0=e+h*.15;
    if(f<.19)continue;
    if(f>.63){
     shutter(u-h*.057,y0,h*.116,-y0,t);dash(.74*t,h*.044,u-1,y0-.24,u-.83,0)
    }else{
     shutter(u-h*.069,y0,h*.13,h*.202,t)
    }
   }
   if(h>32){
    dash(t*.8,1.33,g,-h*.23,b+.3,-h*.236);
    drag(t*.73,2.3,[g,-h*.34,.47,g+len*.31,-h*.296,1,b,-h*.32,.55,b+3,-h*.35,.23])
   }
   c.restore()
  }
  function bank(x,y,len,h,t){
   drag(.27*t,h*1.28,[x-4,y-4,.16,x+.3*len,y-h*.54,.78,x+.72*len,y-h*.53,.9,x+len,y-2,.09]);
   let k=0;
   while(k<len){
    const a=x+k,w=5+R()*14,b=y-j(1.2)-1,d=h*(.6+j(.23))*Math.min(1,.21+Math.min(k,len-k)/20);
    const v=b-d;
    area(t*(.18+.35*R()),ink,a-1,b,a+1,v+1,a+.47*w,v-1,a+w,v+.3*d,a+w+3,b);
    drag(.77*t,.55+R()*1.44,[a-1,b,.46,a+.9,v+1,.98,a+.48*w,v,.83,a+w,v+.28*d,.21]);
    for(let i=0;i<6;i++){
     const X=a+R()*w;
     dash(t*(.09+R()*.52),R()*2.6+.2,X,v+j(1.48),X+j(4),b)
    }
    k+=w;
   }
   drag(.8*t,2.07,[x-7,y,.12,x+.2*len,y-.84,.99,x+.57*len,y+.5,.69,x+len-4,y-.4,.9,x+len+6,y,.15]);
   for(let i=0;i<len*.6;i++){
    const X=x+R()*len;
    dab(t*(.2+.62*R()),X,y-2-R()*h,1.9*R()+.41,.52+R()*.91,j(.4))
   }
  }
  function steps(x,y,w,d){
   area(.95,plaster,x,y,x+.4*w,y-d,x+w,y-d,x+w*.87,y);
   for(let i=0;i<7;i++){
    const a=i/7,X=x+.41*w*a,Y=y-d*a;
    dash(.83-R()*.31,1.6+R(),X,Y-j(.55),x+w*(.88+.12*a),Y+.07)
   }
   dash(.61,1.2,x+w,y-d,x+w*.87,y)
  }
  // Several openings between roof groups leave space for the river to enter.
  for(let k=0;k<36;k++)tuft(545+R()*380,211+j(8),14+R()*14,.093+R()*.107);
  tree(611,232,51,.36,3);tree(754,223,43,.27,-7);tree(813,235,71,.31,8);
  house(609,226,33,27,-1,.52);house(632,221,27,26,-1,.44,true);
  house(684,228,41,40,-1,.57,true);house(746,228,42,35,-1,.56);
  house(839,233,29,41,1,.51);
  tree(563,239,53,.41,-11);
  c.save();c.translate(0,18.64);c.scale(1,.92);
  tree(698,233,80,.56,14);tree(715,233,66,.44,12);c.restore();
  house(768,237,47,29,-1,.83);house(810,237,55,36,1,.76,true);
  tree(794,241,73,.71,-9);tree(885,230,69,.53,-8);
  house(604,239,34,28,-1,.74);
  house(648,239,57,36,1,.93);house(687,239,31,23,1,.91,true);
  house(836,243,38,44,1,.88);
  tree(620,242,60,.87,-14);
  for(const [x,y,r] of [[555,236,11],[574,234,14],[601,237,6],[631,240,8],[713,235,9],[725,234,12],[789,230,16],[816,236,13],[880,239,11]]){
   tuft(x,y,r,.64);tuft(x+8,y+4,.63*r,.75)
  }
  bank(527,247,113,12,.58);bank(688,245,129,12,.72);bank(836,247,90,18,.72);
  bank(565,255,103,19,.82);bank(677,253,55,15,.86);bank(764,255,152,17,.85);
  steps(659,255,25,18);steps(746,250,27,13);
  for(const x of [573,577,639,696,788,824]){
   const h=R()*13+9;
   dash(.87,1.5+R(),x+.8,257,x+j(1),257-h)
  }
  for(const [x,y,r] of [[536,243,8],[585,243,11],[597,248,12],[644,241,8],[707,242,6],[788,245,12],[877,243,10]]){
   tuft(x,y,r,.79)
  }
  // A small waterside gate, the second stair in shadow and a mooring pole.
  area(.85,plaster,635,237,635,222,644,218,654,221,654,238);
  drag(.89,2.1,[632,222,.26,638,221,1,643,218,.72,651,221,1.14,657,221,.16]);
  drag(.68,1.22,[635,239,.19,635,223,1,645,222,.62,653,223,.99,654,238,.49]);
  shutter(640,224,7.3,13,.93);
  dash(.82,1.4,639,224,638.5,237);
  dash(.7,1.6,650,224,650.36,238);
  dash(.42,.93,681,254,680,229);
  drag(.77,1.58,[727,242,.32,744,241,1,750,241,.72]);
  drag(.56,2.3,[723,249,.17,742,246,1,749,246,.72]);
  drag(.69,1.68,[747,250,.26,760,249,.96,777,248,.66]);
  dash(.83,1.2,743,252,742,236);dash(.83,1.5,766,252,768,226);
  for(let i=0;i<50;i++){
   const x=529+R()*353;
   if(x>659&&x<689||x>728&&x<786)continue;
   const y=(x<565?247:255)+j(1.35);
   dash(.46*R()+.13,.37+R(),x,y,x+2+R()*10,y+j(.74))
  }
  // Ink collects unevenly along fibres. Work on the occupied rectangle only.
  const w=720,h=260, block=c.getImageData(900,220,w,h),dst=block.data,src=dst.slice();
  for(let y=2;y<h-2;y++)for(let x=2;x<w-2;x++){
   const i=(y*w+x)*4,k=i+4*(Math.round(j(.76)+.26*sin(y*.19+x*.36))+w*Math.round(j(.73)+.17*sin(x*.31)));
   const a=src[i+3],b=src[k+3],edge=.43+j(.17),v=1+j(.045);
   if(!a&&!b)continue;
   const f=a*(1-edge),g=b*edge;
   for(let u=0;u<3;u++)dst[i+u]=v*(src[i+u]*f+src[k+u]*g)/(f+g);
   dst[i+3]=(f+g)*(.965+j(.094))*sat((y-3)/14)*sat((251-y)/8)
  }
  c.putImageData(block,900,220);
  return plate
 }
 return {make}
})();
