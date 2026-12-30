// Two projected mouths share a waterline. The soffit is only the part
// of the near opening that the far one no longer covers.
const Span=(()=>{
 const {paper,brush,bleed}=RiverInk;
 const center=345,foot=257,rx=74,ry=67;
 const series=(n,fn)=>Array.from({length:n+1},(_,i)=>fn(i/n));
 const arch=(t,q=0)=>[center-(rx+q)*cos(t*PI),foot-(ry+q)*sin(t*PI)+.81*sin(8*PI*t)];
 const bow=x=>foot-9-88*Math.pow(.5+.5*cos((x-center)*PI/193),1.14)+.9*sin(x*.078);
 const walk=lift=>series(72,t=>[center-191+382*t,bow(center-191+382*t)-lift]);
 function parapet(b,back){
   const {mark,dot,r}=b;
   const rail=walk(10.5);
   mark(rail,back?1.55:2.6,back?.55:.81,'bone');
   mark(walk(8.4),1.35,back?.17:.48,'dry');
   for(let i=0;i<=14;i++){
     const x=center-174+i*24.86+r()*1.5,y=bow(x);
     if(i===0||i===14)continue;
     if(r()<.21&&i%3)continue;
     mark([[x-.6,y-14],[x-.6+r(),y-5],[x,y+2]],back?2.35:3.6,back?.51:.89);
     dot(x-.29,y-13,back?1.2:1.84,back?1:1.47,.84);
     mark([[x-3,y-1],[x+3,y]],1.7,back?.37:.72)
   }
 }
 function make(){
   const facade=paper(565,275),underside=paper(565,275),rim=paper(565,275);
   const far=brush(underside,3548),b=brush(facade,5471),hand=brush(rim,1870);
   const {mark,pool,r,shape,c,dot}=b;
   const inside=series(70,t=>arch(1-t)),line=[...walk(0),[534,251],...inside,[155,251]];
   const plane=[...walk(0),[527,248],[center+rx,263],...inside,[center-rx,263],[155,250]];
   far.shape(plane,'#6d7b74');
   far.c.save();far.c.clip();
   far.mark(series(72,t=>arch(t,8)),35,.56,'wash');
   for(let i=0;i<39;i++){
     let t=r();
     far.mark([arch(t,-2),arch(t-.015,13),arch(t-.021,28)],r()*3+1,.32+r()*.58,'dry')
   }
   far.c.restore();
   far.mark(walk(1),3.1,.66);parapet(far,true);
   const tint=c.createLinearGradient(0,158,0,256);
   for(const [z,col] of [[0,'#f2efe1'],[.2,'#b1b7ab'],[.63,'#d6d7c7'],[1,'#71817b']])tint.addColorStop(z,col);
   shape(line,tint);
   c.save();c.clip();
   for(const s of [-1,1]){
     pool(center+s*110,foot,58,53,.51);
     pool(center+s*87,foot-41,60,30,.24);
     for(let i=0;i<55;i++){
       let x=center+s*r()*183,y=foot-r()*90,L=6+r()*38;
       mark([[x,y],[x+s*L*.54,y-1],[x+s*L,y]],1+r()*9,.06+r()*.32,'dry')
     }
     for(let row=0;row<11;row++){
       let y=254-row*8.13,x=center-4+12*(row%2);
       while(Math.abs(x-center)<182){
         let w=s*(11+r()*17),j=r()*2;
         if(r()<.67){
           mark([[x,y-6],[x+.38,y+j],[x+w,y+j-1]],1.4+r()*.73,.28+r()*.53,'dry');
           if(r()<.56)mark([[x,y-3],[x+w,y-3]],6+r()*3,.12+r()*.34,'beam')
         }
         x+=w
       }
     }
   }
   mark(series(70,t=>arch(t,6)),20,.47,'wash');
   c.restore();
   mark(walk(0),6.8,.66);
   mark(walk(-3),2,.9,'dry');
   mark(series(70,t=>arch(t,10)),3.6,.58,'dry');
   mark(series(70,t=>arch(t)),5.68,.88,'bone');
   mark(series(70,t=>arch(t,3)),2.6,.73,'dry');
   for(let i=0;i<=30;i++){
     const t=i/30;
     mark([arch(t,1),arch(t,9+r()*3)],.8+r()*1.8,.39+r()*.52,'fine');
     if(r()<.41)mark([arch(t,6),arch(t+.034,6)],7.4,.32,'beam')
   }
   for(const s of [-1,1]){
     for(let i=0;i<22;i++){
       const x=center+s*(77+r()*114),y=foot+r()*3-1;
       const w=r()*22+5,h=r()*12;
       mark([[x-w,y],[x-w*.41,y-h*.77],[x+2,y-h],[x+w*.54,y]],r()*3+1,.35+r()*.52,'dry');
       mark([[x-w*.23,y-h*.7],[x+4,y+2]],h,.5);
       if(r()<.31)b.leaves(x,y-3-h,3+r()*5,r()*4,.78)
     }
     mark([[center+s*70,foot],[center+s*134,foot+1.48],[center+s*204,foot]],4.2,.81);
     mark([[center+s*73,foot-2],[center+s*84,foot-4],[center+s*106,foot-3]],2.8,.85)
   }
   // One dot of vermilion. A very small figure gives the arch its scale.
   const x=center-40,y=bow(x)-2;
   mark([[x-2,y-6],[x-5,y+1],[x-7,y+.88]],2.4,.96,'bone');
   mark([[x+1,y-6],[x+3,y+1],[x+5,y]],2.6,.98,'bone');
   mark([[x,y-16],[x-1,y-8],[x-4,y-4]],9.6,1);
   dot(x+.8,y-16.2,2.29,2.62,.99);dot(x+.5,y-18.6,1.5,1.07,.93);
   mark([[x,y-12],[x+4,y-8],[x+6,y-13]],3.5,.96);
   mark([[x+5,y-9],[x+3,y-25]],1.51,.92,'bone');
   shape([[x-10,y-18],[x-5,y-21],[x+3,y-24],[x+11,y-22],[x+16,y-19],[x+2,y-19]],'#a74931');
   mark([[x-10,y-18],[x+3,y-19.6],[x+16,y-19]],1.53,.81);
   parapet(hand,false);
   return {facade:bleed(facade,.55,.11),underside:bleed(underside,.4,.045),rim:bleed(rim,.43,.11)}
 }
 function draw(c,p,u){
   const d=mix(23,-21,u),backY=-5.2;
   c.save();
   c.drawImage(p.underside,d,backY,565,275);
   // The walkway connects the two parapets. Its width stays attached to
   // both edges on the steep parts, even as the view crosses the axis.
   const edge=walk(.6);
   c.fillStyle='#d5d5c7';c.beginPath();
   edge.forEach(([x,y])=>c.lineTo(x+d,y+backY));
   edge.reverse().forEach(([x,y])=>c.lineTo(x,y));c.fill();
   c.drawImage(p.facade,0,0,565,275);
   c.drawImage(p.rim,0,0,565,275);c.restore()
 }
 return {make,draw,center,foot}
})();
