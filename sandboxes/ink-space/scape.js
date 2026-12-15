// A quiet hanging wash behind the moving subjects. No dry hatching at this scale.
let riverCache;
function riverPaper(W,H){
  if(riverCache&&riverCache.width===W&&riverCache.height===H)return riverCache;
  const paper=surf(W,H),c=paper.getContext('2d'),r=rng(9274);
  c.scale(W/760,H/480);
  c.fillStyle='#f8f5eb';c.fillRect(0,0,760,480);
  const tone=(a,pale=false)=>'rgba('+(pale?'248,245,235,':'50,73,70,')+sat(a)+')';
  function mark(path,size,density,kind='wash'){
    stroke(c,inkTexture(2+Math.floor(r()*5),kind),path,size,density)
  }
  function sweep(x,y,span,size,density){
    const dy=(r()-.5)*2.4;
    mark([[x,y],[x+span*.35,y+dy],[x+span,y+dy*.6]],size,density)
  }
  // The large turns of each ridge are laid out by hand. The pigment pools
  // under the crest before trailing away into the river mist.
  function ridge(points,base,ink,roughness){
    const coarse=noise(r,26),grain=noise(r,129),crest=[];
    let j=1;
    for(let x=points[0][0];x<points.at(-1)[0];x+=1.25){
      if(x>points[j][0])j++;
      const [a,h]=points[j-1],[b,k]=points[j],t=(x-a)/(b-a),s=(x+20)/800;
      const y=mix(h,k,t*.53+.47*t*t*(3-2*t))+roughness*(.58*coarse(s)+.32*grain(s)+.13*(r()-.5));
      crest.push([x,y]);
    }
    const top=Math.min(...points.map(p=>p[1]));
    c.save();c.beginPath();
    for(const [x,y] of crest)c.lineTo(x,y);
    c.lineTo(crest.at(-1)[0],base);c.lineTo(crest[0][0],base);c.closePath();c.clip();
    const tint=c.createLinearGradient(0,top,0,base);
    for(const [u,d] of [[0,.92],[.36,.76],[.7,.23],[1,0]])tint.addColorStop(u,tone(ink*d));
    c.fillStyle=tint;c.fillRect(-20,top-20,800,base-top+22);
    for(let i=0;i<crest.length;i+=5+Math.floor(r()*12)){
      const [x,y]=crest[i],length=(base-y)*(.13+.68*r()),slope=(r()-.6)*length*.38;
      if(length>2)mark([[x,y-6],[x+slope*.31,y+.47*length],[x+slope,y+length]],10+46*r(),ink*(.09+r()*.37))
    }
    c.restore();
  }
  function fog(x,y,w,h,a){
    c.save();c.translate(x,y);c.scale(w,h);
    const tint=c.createRadialGradient(0,0,0,0,0,1);
    tint.addColorStop(0,tone(a,true));tint.addColorStop(.54,tone(a*.59,true));tint.addColorStop(1,tone(0,true));
    c.fillStyle=tint;c.fillRect(-1,-1,2,2);c.restore()
  }
  ridge([[-10,99],[46,121],[94,171],[136,148],[162,149],[209,185],[327,202],[395,155],[429,146],[473,100],[490,107],[503,84],[516,80],[537,125],[560,139],[668,177],[777,96]],236,.12,9);
  ridge([[311,234],[382,183],[430,184],[484,146],[538,158],[575,102],[584,109],[598,58],[611,46],[623,52],[644,113],[662,122],[678,90],[715,106],[777,166]],241,.155,11);
  ridge([[412,229],[469,195],[510,185],[547,140],[562,145],[602,164],[636,111],[653,85],[667,79],[680,136],[698,142],[735,87],[777,70]],252,.17,8);
  fog(521,169,189,21,.8);fog(667,195,173,25,.7);
  ridge([[-10,56],[18,87],[30,88],[65,151],[91,145],[123,181],[145,177],[175,208],[253,239]],262,.156,10);
  ridge([[-10,157],[11,153],[37,183],[59,177],[88,198],[125,199],[187,251]],277,.185,7);
  ridge([[435,246],[521,213],[564,218],[613,184],[658,203],[734,163],[777,164]],255,.128,5);
  fog(304,216,299,42,.88);
  // A long, pale waterline with quiet horizontal reflections.
  for(let i=0;i<36;i++){
    const x=r()*805-68,y=242+101*r();
    sweep(x,y,20+r()*139,.8+r()**2*5,.026+.09*r())
  }
  for(const [x,y,span] of [[377,244,153],[501,247,143],[628,250,174],[718,241,68]]){
    sweep(x,y,span,4,.092);sweep(x-9,y+3,span*.55,1.9,.14)
  }
  // A low tongue of shore below the house and a second bank in the foreground.
  function bank(x,y,span,depth,alpha){
    for(let j=0;j<23;j++){
      const t=r(),size=(.1+.64*r())*(1-t*.52);
      sweep(x+(span*(1-size))*r(),y+(t-.5)*depth,span*size,2+depth*.49*r(),(.07+.24*r())*alpha)
    }
    for(let k=0;k<4;k++)sweep(x+span*.084*r(),y+depth*.3+5*r(),span*(.47+r()*.54),1+5*r(),alpha*.31)
  }
  bank(-36,264,209,27,.7);bank(63,283,318,19,.48);
  bank(183,290,220,10,.56);bank(-23,293,187,26,.62);
  bank(356,373,444,31,.53);bank(572,350,235,21,.74);
  // Trunks share a sweeping lean. One or two broad marks describe each crown.
  function pine(x,y,k,d,lean=1){
    c.save();c.translate(x,y);c.scale(k*lean,k);
    const bough=(pts,s)=>mark(pts,s,d,'bone');
    bough([[0,0],[-8,-17],[-7,-34],[-19,-53],[-25,-71],[-35,-91]],6);
    bough([[-8,-32],[-21,-41],[-45,-40],[-52,-45]],3.1);
    bough([[-19,-54],[-8,-61],[11,-67],[21,-67]],3.2);
    bough([[-23,-66],[-54,-62],[-69,-68]],2.7);
    for(const [a,b,w] of [[-56,-45,50],[16,-68,60],[-64,-69,41],[-36,-87,69],[-26,-97,33]]){
      for(let j=0;j<5;j++){
        const start=a+(r()-.86)*w*.64,drop=b+r()*9-10;
        mark([[start,drop],[start+w*.28,drop-3],[start+w*(.32+.39*r()),drop-1]],6+r()*15,d*(.37+.4*r()))
      }
    }
    c.restore()
  }
  pine(32,270,.72,.19);pine(131,275,.6,.29,-.85);pine(122,281,1.04,.56);
  for(const [x,y,k] of [[54,278,31],[105,282,19],[166,283,13],[650,356,19],[700,359,31]]){
    for(let i=0;i<6;i++){
      const dx=(r()-.5)*k*1.3;
      mark([[x,y],[x+dx*.4,y-k*.31],[x+dx,y-k*(.36+.63*r())]],.8+3.5*r(),.13+.29*r(),'fine')
    }
  }
  for(const [x,y,k] of [[35,286,.9],[367,287,.47],[596,365,1.25],[745,358,1]]){
    mark([[x-53*k,y],[x-12*k,y-6*k],[x+17*k,y-4*k],[x+40*k,y+3*k]],3.8*k,.33,'bone');
    mark([[x-15*k,y-4*k],[x-7*k,y+5*k],[x+46*k,y+9*k]],9*k,.26);
  }
  riverCache=paper;return paper
}
