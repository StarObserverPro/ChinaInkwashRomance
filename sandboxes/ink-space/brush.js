// A stroke is sampled once in its own (travel, transverse) coordinates.
const PI=Math.PI, cos=Math.cos,sin=Math.sin, sat=t=>Math.min(1,Math.max(0,t)),mix=(a,b,t)=>a+(b-a)*t;
function rng(s){return ()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^s>>>15,1|s);t^=t+Math.imul(t^t>>>7,61|t);return ((t^t>>>14)>>>0)/4294967296}}
function hash(s){let a=2166136261;for(let c of String(s))a=Math.imul(a^c.charCodeAt(0),16777619);return a>>>0}
function surf(w,h){let c=document.createElement('canvas'); c.width=w;c.height=h;return c}
function noise(r,n){let v=Array.from({length:n+2},()=>r()*2-1);return t=>{t=sat(t)*n;let i=t|0,u=t-i;return mix(v[i],v[i+1],u*u*(3-2*u))}}
const brushNames={bone:'中锋勾线',dry:'散锋枯擦',wash:'淡墨铺染',beam:'侧锋提墨',fine:'细笔提收'};
const stock=new Map();
function inkTexture(id,kind,wide=false){
  const key=kind+'-'+id+'-'+wide;
  if(stock.has(key))return stock.get(key);
  const r=rng(hash(key)), W=wide?768:320,H=wide?88:48;
  const paper=surf(W,H),cx=paper.getContext('2d'),data=cx.createImageData(W,H);
  const [drag,dry,slant,soft,roll]=({
    bone:[.29,.15,.22,.085,.34], fine:[.14,.10,.23,.08,.28],
    dry:[.42,.61,.52,.13,.19], beam:[.39,.3,.5,.09,.24], wash:[.105,.045,.51,.33,.08]
  })[kind];
  const press=noise(r,5), pulse=noise(r,18), fray=noise(r,140), sway=noise(r,6), edge=noise(r,60);
  const fibres=noise(r,73), groups=noise(r,24), wet=noise(r,7), grain=noise(r,259);
  const taper=.08+r()*.2,lean=(r()-.5)*.016, sign=(kind==='beam'||kind==='wash')?1:r()>.5?1:-1;
  const knots=Array.from({length:17},()=>[r()*.8+.1,r()*.76+.03,r()*.24+.05,r()*.018+.004,r()*.7+.2]);
  if(kind==='beam'&&wide)knots.push([.44,.55,.21,.04,2.5],[.67,.74,.17,.028,2.1],[.66,.3,.14,.012,1.6]);
  const tones=kind==='wash'?[41,52,50]:[19,25,24];
  for(let x=0;x<W;x++){
    const u=(x+.5)/W, P=press(u),D=pulse(u),R=fray(u);
    const body=.648*(1+drag*(.86*P+.34*D+.13*R)-u*roll+.11*Math.exp(-((u-.047)**2)/.0009));
    const drift=(kind==='wash'?.28:.9)*(.085*sway(u)+.031*D+.018*edge(u)+.011*R);
    const active=kind==='wash'?[]:knots.filter(q=>Math.abs(u-q[1])<q[2]);
    const fade=.96-.15*u+.14*wet(u)+.034*D;
    for(let y=0;y<H;y++){
      let v=((y+.5)/H*2-1-drift)/body;
      const pos=sat(.5+.42*v+.014*D+.009*sin(19*u+v*3));
      let a=u+lean*v-.004*groups(pos),b=1-u+lean*v+.012*groups(pos);
      if(a<0||b<0)continue;
      const width=.08+.92*Math.pow(Math.min(1,a/.023,b/(kind==='wash'?.079:taper)),kind==='fine'?.68:.36);
      const inkSide=v/width,delta=1-Math.abs(inkSide)+.048*grain(u)+.033*R+.028*(r()-.5)+.05*fibres(pos);
      if(delta<-.52)continue;
      const g=r(),f=fibres(pos),cl=groups(pos);
      let gap=0;
      for(let k=0;k<active.length;k++){
        const q=active[k],dp=Math.abs(pos-q[0]);if(dp>q[3])continue;
        gap+=sat((1-dp/q[3])*3)*sat((1-Math.abs(u-q[1])/q[2])*3)*q[4];
      }
      let broken=1-dry*(1.34*f+.91*cl+.57*(g-.5)+2.65*gap+.34*u);
      let intensity=fade*(1-slant*(.47+.55*sign*inkSide))*(.97+.14*cl+.095*f+.12*g);
      let coverage=sat(delta/(soft+.015)+.55);
      let alpha=coverage*sat(intensity)*sat(broken)+.115*Math.exp(-Math.abs(delta)*6)*(.45+.55*g);
      let ix=(y*W+x)*4;
      data.data[ix]=tones[0];data.data[ix+1]=tones[1];data.data[ix+2]=tones[2];data.data[ix+3]=sat(alpha)*255;
    }
  }
  cx.putImageData(data,0,0);
  stock.set(key,paper);return paper
}
// Paths use the original object-space arc length even when parts are hidden.
function stroke(c,tex,path,width,opacity,progress=1){
  if(opacity<.008||progress<=0)return;
  let total=0,lengths=[];
  for(let i=1;i<path.length;i++){
    let a=path[i-1],b=path[i];let len=Math.hypot(b[0]-a[0],b[1]-a[1]);
    lengths.push(len);total+=len
  }
  if(total<.0001)return;
  let distance=0;
  const feather=.34/Math.max(.1,Math.abs(c.getTransform().a));
  c.save();c.globalAlpha=sat(opacity);
  for(let i=1;i<path.length;i++){
    let p=path[i-1],q=path[i],L=lengths[i-1],start=p[2]??distance/total;
    distance+=L;let end=q[2]??distance/total;
    if(start>=progress||L<.00001||end-start<.00001)continue;
    let dx=(q[0]-p[0])/L,dy=(q[1]-p[1])/L;
    let [wx,wy]=typeof width==='number'?[-dy*width,dx*width]:width;
    let frac=sat((progress-start)/(end-start)),overlap=i===path.length-1||frac<1?0:Math.min(feather,L*.007);
    c.save();c.transform(dx,dy,wx,wy,p[0],p[1]);
    c.drawImage(tex,tex.width*start,0,tex.width*(end-start)*frac,tex.height,0,-.5*(tex.penSpan||1),L*frac+overlap,tex.penSpan||1);c.restore();
  }
  c.restore()
}
function paperTexture(){
 let t=surf(700,700),p=t.getContext('2d'),im=p.createImageData(700,700),r=rng(9087);
 for(let i=0;i<im.data.length;i+=4){
  let v=r()+r()+r();im.data[i]=im.data[i+1]=im.data[i+2]=v<1.5?37:255;im.data[i+3]=Math.abs(v-1.5)*10;
 }
 p.putImageData(im,0,0);
 for(let i=0;i<10000;i++){
  let x=r()*700,y=r()*700,a=r()*PI,L=1+r()**4*15;
  p.strokeStyle=r()>.5?'rgba(106,85,56,.028)':'rgba(255,255,255,.089)';p.lineWidth=r()*.6+.24;p.beginPath();p.moveTo(x,y);p.quadraticCurveTo(x+L*.4*cos(a+.3),y+L*.45*sin(a+.3),x+L*cos(a),y+L*sin(a));p.stroke()
 }
 return t
}
