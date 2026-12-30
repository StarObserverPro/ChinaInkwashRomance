const Studio=(()=>{
 const active=()=>app.type==='study'||app.type==='scale';
 const source=[
   'https://ggys.zykj.edu.cn/attachment/sites/item/2024_08/19_20/3ff619bc76781196.pdf#page=7',
   'https://ggys.zykj.edu.cn/attachment/sites/item/2024_08/19_20/3ff619bc76781196.pdf#page=9',
   'https://m.qplll.net/File/Course/QP_COURSE_PDF/%E4%B8%AD%E5%9B%BD%E5%B1%B1%E6%B0%B4%E7%94%BB%E6%B3%95%E5%9F%BA%E7%A1%80.pdf#page=21',
   'https://m.qplll.net/File/Course/QP_COURSE_PDF/%E4%B8%AD%E5%9B%BD%E5%B1%B1%E6%B0%B4%E7%94%BB%E6%B3%95%E5%9F%BA%E7%A1%80.pdf#page=43'
 ];
 const settings={solo:false,lesson:2,move:0,choice:0,before:false,guide:false,focus:'house',width:250,dist:.95,adapt:true};
 let lesson,study,written,take=1,house,rocks,base,scaleResult,action=0,progress=1;
 const stash=new WeakMap(),bankMarks=new Map();
 let drawBounds;
 function exportPicture(){
   const [x,y,bw,bh]=drawBounds.map(v=>Math.round(v*dpr));
   const image=surf(bw,bh);
   image.getContext('2d').drawImage(sheet,x,y,bw,bh,0,0,bw,bh);
   return image
 }
 const on=(selector,yes)=>each(selector,b=>{
   const selected=yes(b);b.classList.toggle('active',selected);b.setAttribute('aria-pressed',selected)
 });
 function reset(){
   Object.assign(settings,{solo:false,move:0,choice:0,before:false,guide:false,focus:'house',width:250,dist:.95,adapt:true})
 }
 function bind(){
   each('[data-case]',el=>el.onclick=()=>{
     Object.assign(settings,{lesson:+el.dataset.case,move:0,before:false,choice:0});load();paint()
   });
   each('[data-option]',el=>el.onclick=()=>{
     settings.choice=+el.dataset.option;settings.before=false;stop();realize();showStudy();paint()
   });
   let timer=0;
   function move(){
     clearTimeout(timer);
     if(app.type!=='study'||settings.move===+$('shift').value/100)return;
     settings.move=+$('shift').value/100;load();paint()
   }
   $('shift').oninput=()=>{clearTimeout(timer);timer=setTimeout(move,90)};
   $('shift').onchange=move;
   $('guide').onclick=()=>{settings.solo=false;settings.guide=!settings.guide;showStudy();paint()};
   $('before').onclick=()=>{stop();settings.solo=false;settings.before=!settings.before;showStudy();paint()};
   $('solo').onclick=()=>{stop();settings.before=false;settings.solo=!settings.solo;settings.guide=false;showStudy();paint()};
   $('initial').onclick=()=>{stop();settings.before=false;take=1;realize();showStudy();paint()};
   $('again').onclick=()=>{take++;realize();$('redo').click()};
   $('redo').onclick=()=>{
     stop();settings.before=false;showStudy();
     const start=performance.now(),token=action;
     function play(t){
       if(token!==action||app.type!=='study')return;
       const a=sat((t-start)/1850);
       progress=a;paint();
       if(a<1)requestAnimationFrame(play)
     }
     requestAnimationFrame(play)
   };
   each('[data-focus]',el=>el.onclick=()=>{settings.focus=el.dataset.focus;paint()});
   each('[data-dist]',el=>el.onclick=()=>{settings.dist=+el.dataset.dist/100;paint()});
   $('sheetWidth').oninput=e=>{settings.width=+e.target.value;request()};
   $('distance').oninput=e=>{settings.dist=+e.target.value/100;request()};
   $('adapt').onclick=()=>{settings.adapt=true;paint()};
   $('unscaled').onclick=()=>{settings.adapt=false;paint()};
 }
 function stop(){action++;progress=1}
 function load(){
   stop();bankMarks.clear();
   const flat=app.type==='study';
   $('scaleBox').hidden=flat;$('studyBox').hidden=!flat;
   if(flat){
     lesson=Lessons.sheet(settings.lesson,settings.move);
     study=Choose.choices(lesson,app.seed);
     take=1;realize();base=null;showStudy()
   }else{
     house=dressModel(model('house',app.seed),app.seed);
     const t=Lessons.sheet(3,0);
     rocks=[...t.layers,Choose.choices(t,app.seed).execute(0,1).p]
   }
 }
 function realize(){written=study.execute(settings.choice,take)}
 function showStudy(){
   const q=written,p=q.p,g=p.gesture;
   on('#solo',()=>settings.solo);$('initial').disabled=take===1;
   on('[data-case]',b=>+b.dataset.case===lesson.index);
   on('[data-option]',b=>+b.dataset.option===settings.choice);
   on('#guide',()=>settings.guide);on('#before',()=>settings.before);
   $('question').textContent=lesson.title;
   $('moveName').textContent=lesson.move;$('shift').value=100*settings.move;
   $('task').textContent=lesson.prompt;
   const c=$('brushView').getContext('2d');
   c.clearRect(0,0,720,150);
   const ink=trace(p),[x,y,w,h]=Nib.bounds(ink),k=Math.min(710/w,145/h);
   c.save();c.translate(360,75);c.scale(k,k);c.translate(-x-w/2,-y-h/2);
   paintMark(c,p);c.restore();
   $('cap').innerHTML='<span>'+Choose.capText[g.head]+'入</span><span>'+(g.dry>.4&&Math.abs(g.side)>.45?'侧锋枯擦':brushNames[p.kind])+'</span><span>'+Choose.capText[g.tail]+'收</span>';
   $('rates').innerHTML=[['取形',lesson.geom,q.shape],['邻笔',lesson.near,q.relation],['起收',lesson.cap,q.form]].map(
     ([label,hint,v])=>'<div class="pair"><strong>'+label+'</strong><span>'+hint+'</span><em>'+Math.round(100*v)+'</em></div>').join('');
   $('book').innerHTML='第 '+take+' 遍　·　<a target="_blank" rel="noopener" href="'+source[lesson.ref]+'">'+lesson.source+'</a>　分数记录这一遍的墨迹。'
 }
 function trace(p){
   if(!stash.has(p))stash.set(p,Nib.deposit(p));
   return stash.get(p)
 }
 function paintMark(c,p,done=1){
   Nib.paint(c,p,trace(p),2,done)
 }
 function chops(c,chars,x,y){
   c.save();c.fillStyle='#344339';c.textAlign='center';
   c.font='500 23px STKaiti,KaiTi,"Noto Serif CJK SC",serif';
   [...chars].forEach((s,i)=>c.fillText(s,x,y+i*30));
   const top=y+chars.length*30-10;
   c.translate(x,top);c.rotate(-.048);c.fillStyle='#a13d25';c.fillRect(-9,0,18,20);c.font='bold 13px "Noto Serif CJK SC",serif';c.fillStyle=baseColor;c.fillText('墨',0,15);c.restore()
 }
 function drawStudy(c){
   if(settings.solo){
     const p=written.p,[x,y,w,h]=Nib.bounds(trace(p)),k=Math.min(690/w,407/h);
     c.save();c.translate(380,240);c.scale(k,k);c.translate(-x-w/2,-y-h/2);
     Nib.paint(c,p,trace(p),Math.min(6,Math.max(2,k*1.5)),progress);
     c.restore();return
   }
   if(!base){
     base=surf(1520,960);
     const b=base.getContext('2d');b.scale(2,2);
     for(const p of lesson.layers)paintMark(b,p)
   }
   c.drawImage(base,0,0,760,480);
   if(!settings.before)paintMark(c,written.p,progress);
   if(settings.guide){
     c.save();c.lineWidth=1.6;c.strokeStyle='#a4361d';c.setLineDash([5,3]);
     for(const [x,y] of lesson.anchors){c.beginPath();c.arc(x,y,10,0,2*PI);c.stroke()}
     c.strokeStyle='#157269';c.setLineDash([]);c.lineWidth=2;
     for(const [l,y,r] of study.gate||[]){c.beginPath();c.moveTo(l,y);c.lineTo(r,y);c.stroke()}
     c.restore()
   }
   if(lesson.index!==4)chops(c,['幽兰','清风','折带','斧劈'][lesson.index],lesson.index===0?53:687,44)
 }
 function drawScale(c,css){
   const {dist,width,focus,adapt}=settings;
   const v=observe(house,32*PI/180,19*PI/180);
   const S=43*dist,k=.436*dist;
   const points=v.panels.flat();
   const span=Math.max(...points.map(p=>p[0]))-Math.min(...points.map(p=>p[0]));
   const frame=InkScale.frame(width,760*css,focus,{house:span*S*css,rock:695*k*css});
   const a=frame.forObject('house'),b=frame.forObject('rock');
   const plan=adapt?InkScale.building(v,S*css,a):v;
   const stone=adapt?InkScale.rock(rocks,k*css,b):rocks;
   c.drawImage(riverPaper(1520,960),0,0,760,480);
   const x=276,y=288-.48*S;
   c.save();c.translate(x,y);c.scale(S,S);
   c.fillStyle=baseColor;
   for(const panel of v.panels){polygon(c,panel);c.fill()}
   c.restore();
   renderWorld(c,plan,S,x,y,plan.strokes.length,false,true);
   c.save();c.translate(520,369);c.scale(k,k);c.translate(-378,-397);
   // Draw over an opaque core, so the background bank does not show through a pale stone.
   c.fillStyle=baseColor;polygon(c,[[102,394],[180,250],[252,132],[458,83],[522,104],[560,215],[630,378]]);c.fill();
   // Cache only stable ink. Opacity fades remain continuous as the camera moves.
   for(const p of stone){
     const code=p.key+'|'+p.gesture.dry+'|'+p.width.toFixed(1);
     if(!bankMarks.has(code)){
       if(bankMarks.size>=190)bankMarks.delete(bankMarks.keys().next().value);
       bankMarks.set(code,{...p,opacity:1})
     }
     c.globalAlpha=p.opacity;paintMark(c,bankMarks.get(code));
   }
   c.restore();
   chops(c,'溪山清远',48,36);
   const bars=plan.strokes.filter(s=>/棂|格/.test(s.p.id)).length;
   const dry=stone.filter(p=>p.feature??(p.kind==='dry')).length;
   const beam=plan.strokes.find(s=>s.p.id==='檐1');
   scaleResult={paperMM:width,focus,scale:dist,adaptive:adapt,displayWidth:frame.cssWidth,
     fineMM:frame.fine,house:{widthMM:a.span,lines:plan.strokes.length,bars,eaveDetail:beam?.detail??1},
     stone:{widthMM:b.span,lines:stone.length,dry},strokes:plan.strokes.map(s=>({
       id:s.p.id,kind:s.p.kind,gesture:s.p.gesture,key:s.p.key,opacity:s.opacity,width:s.width
     })),rockStrokes:stone};
   const label=a=>a.toFixed(1)+' mm';
   $('paperVal').textContent=(width/10).toFixed(1)+' 厘米';
   $('sheetWidth').value=width;$('distance').value=100*dist;
   on('[data-focus]',el=>el.dataset.focus===focus);on('[data-dist]',el=>+el.dataset.dist===Math.round(100*dist));
   on('#adapt',()=>adapt);on('#unscaled',()=>!adapt);
   $('benchmark').textContent=adapt?(focus==='house'?'以小屋':'以岸石')+'为准　细笔约 '+frame.fine.toFixed(2)+' mm':'对照画法　整组笔迹等比缩放';
   const report=(name,w,n,line)=>'<div class="pair"><strong>'+name+'</strong><span>'+label(w)+'　'+n+' 笔</span></div><p>'+line+'</p>';
   $('objects').innerHTML=report('小屋',a.span,plan.strokes.length,
     (bars?'窗棂可分':'省去细棂')+'，'+(scaleResult.house.eaveDetail>.35?'檐口留飞白':'檐口用整墨'))+
     report('岸石',b.span,stone.length,dry?'保留 '+dry+' 道短皴':'留石肩和大面，省去短皴')
 }
 function drawFrame(c,w,h){
   const stacked=matchMedia('(max-width:760px),(max-aspect-ratio:4/5)').matches;
   const bw=stacked?w:w*(w<=890?.59:w<=1120?.61:.63);
   const s=Math.min(bw/760,(stacked?h:Math.max(90,h-105))/480);
   const x=stacked?0:w*.017,y=stacked?0:35;
   drawBounds=[x+(bw-s*760)/2,y+(h-s*480)/2,760*s,480*s];
   c.save();c.translate(drawBounds[0],drawBounds[1]);c.scale(s,s);
   c.beginPath();c.rect(0,0,760,480);c.clip();
   if(app.type==='study')drawStudy(c);else drawScale(c,s);
   c.restore()
 }
 function record(){
   const a={version:4,scene:app.type,seed:app.seed};
   if(app.type==='scale')return {...a,...scaleResult};
   return {...a,topic:lesson.topic,shift:settings.move,view:settings.choice,
     source:source[lesson.ref],gate:study.gate,anchors:lesson.anchors,prior:lesson.layers,
     take,solo:settings.solo,strokes:settings.before?[]:[written.p],written,
     command:Hand.plan(written.p),variants:study.options,trials:study.pool}
 }
 return {active,load,bind,paint:drawFrame,record,reset,exportPicture,get paperMM(){return settings.width}}
})();
