const Flow=(()=>{
 const $=id=>document.getElementById(id);
 const all=sel=>Array.from(document.querySelectorAll(sel));
 const on=(el,yes)=>el.setAttribute('aria-pressed',String(yes));
 const choose=(field,key)=>all('[data-'+field+']').forEach(b=>on(b,b.dataset[field]===String(key)));
 const paper='#f9f6eb',ink='#23372f',red='#a23d27',teal='#276863';
 const sizes=['全山','阴阳面','瀑口'],wait=()=>new Promise(resolve=>setTimeout(resolve,14));
 const pct=x=>Math.round(100*x)+'%';
 const waterLegend='青色为纸面自由水，赭色为纤维中尚存的水。';
 const state={tab:'forms',focus:0,budget:27,seed:19,index:1,large:false,wet:false,step:-1,results:[],working:false,rows:[],pair:0,prewet:false};
 let token=0,playback=0;
 function draw(c,img){
   const ctx=c.getContext('2d');
   ctx.fillStyle=paper;ctx.fillRect(0,0,c.width,c.height);
   if(img)ctx.drawImage(img,0,0,c.width,c.height)
 }
 $('panels').innerHTML=Strategy.styles.map((title,i)=>'<article id="card'+i+'"><div class="row"><div class="label"><span class="index">'+['一','二','三'][i]+'</span><h2>'+title+'</h2></div><button id="select'+i+'">看笔序</button></div><canvas class="land" id="art'+i+'" width="760" height="480" aria-label="'+title+'，点按放大"></canvas><div class="status" id="report'+i+'"></div></article>').join('');
 function traceText(a,j){
   const step=a.log[j],d=step.best;
   const change=step.after,pre=step.before;
   const gains=[['轮廓',change.edge-pre.edge],['明暗',change.planes-pre.planes],['瀑口',change.waterfall-pre.waterfall]];
   gains.sort((l,r)=>Math.abs(r[1])-Math.abs(l[1]));
   let lead=gains[0];
   const note=Math.abs(lead[1])<.015?'这一组主要改变局部笔墨。':'这一组落下，'+lead[0]+'一项'+(lead[1]>=0?'增加':'减少')+'了 '+Math.round(100*Math.abs(lead[1]))+' 分。';
   const sameZone=step.list.find(x=>x.i!==undefined&&x.id!==d.id&&Strategy.groups[x.i].zone===step.zone&&
     ['line','mass'].includes(step.role)&&['line','mass'].includes(Strategy.groups[x.i].role));
   const next=sameZone||step.list.find(x=>x.id!==d.id&&x.id!=='stop');
   const other=next?(sameZone?'同一处也可用':'另一个候选是')+'「'+Strategy.groups[next.i].name+'」，试写得分低 '+(100*(d.score-next.score)).toFixed(1)+' 分。':'';
   const stop=j===a.frames.length-1?'　停在 '+a.pens+' 笔，'+a.reason+'。':'';
   return (d.pause?'等前一层干透后，':'')+'「'+step.name+'」用 '+Strategy.groups[d.i].marks.length+' 笔。'+note+other+stop
 }
 function refresh(){
   const {results,index,large,wet,step}=state,a=results[index];
   $('panels').classList.toggle('large',large);
   for(let i=0;i<3;i++){
     const q=results[i];$('card'+i).classList.toggle('selected',i===index);
     $('select'+i).textContent=large?'三幅并看':i===index?'正在看':'看笔序';
     if(!q)continue;
     const j=i===index&&step>=0?step:q.frames.length-1;
     draw($('art'+i),wet?q.water[j]:q.frames[j]);
     const m=q.log[j].after;
     $('report'+i).innerHTML=q.log[j].pens+' 笔　·　'+(j+1)+' 组　·　'+(j===q.frames.length-1?'已停笔':q.log[j].name)+'<br>山势 '+pct(m.edge)+'　分面 '+pct(m.planes)+'　瀑口 '+pct(m.waterfall)
   }
   if(!a)return;
   const j=step>=0?step:a.frames.length-1;
   $('trackTitle').textContent=Strategy.styles[index]+'　·　第 '+(j+1)+' 组';
   $('sequence').innerHTML=a.log.slice(0,a.frames.length).map((d,k)=>'<button class="'+(j===k?'current':'')+'" data-step="'+k+'">'+(d.best.pause?'<span>等干 </span>':'')+d.name+'</button>').join('');
   all('[data-step]').forEach(b=>b.onclick=()=>{stop();state.step=+b.dataset.step;refresh()});
   $('decision').textContent=traceText(a,j);
   if(results.filter(Boolean).length===3){
     const order=[...results].sort((a,b)=>b.score-a.score);
     const best=order[0],close=best.score-order[1].score<.025;
     const summary=close?'「'+Strategy.styles[best.style]+'」和「'+Strategy.styles[order[1].style]+'」的共同得分接近，可以并看。':
       '按「'+sizes[state.focus]+'」给三幅成稿打分，当前「'+Strategy.styles[best.style]+'」得分最高。';
     $('summary').innerHTML=wet?'<span class="legend">'+waterLegend+'</span>':summary+' <small>　只比较本题的形体与留白。点画面放大。</small>'
   }
 }
 function stop(){clearTimeout(playback);playback=0;$('play').textContent='逐组回看'}
 for(let i=0;i<3;i++){
   function select(big){
     if(!state.results[i])return;
     stop();Object.assign(state,{index:i,large:big,step:-1});refresh()
   }
   $('art'+i).onclick=()=>select(!state.large);
   $('select'+i).onclick=()=>select(false)
 }
 $('all').onclick=()=>{stop();state.large=false;state.step=-1;refresh()};
 $('showWater').onclick=()=>{
   state.wet=!state.wet;on($('showWater'),state.wet);
   $('showWater').textContent=state.wet?'看墨迹':'看纸上水分';refresh()
 };
 $('play').onclick=()=>{
   if(playback){stop();return}
   const a=state.results[state.index];if(!a)return;
   state.step=0;$('play').textContent='暂停';
   function advance(){
     refresh();
     if(state.step+1===a.frames.length){stop();return}
     playback=setTimeout(()=>{state.step++;advance()},900)
   }
   advance()
 };
 async function start(){
   const id=++token;stop();
   Object.assign(state,{results:[],step:-1,working:true,large:false});
   for(let i=0;i<3;i++){
     draw($('art'+i));$('report'+i).textContent='等待试写'
   }
   $('panels').classList.remove('large');
   for(const k of ['sequence','decision','summary'])$(k).textContent='';
   $('trackTitle').textContent='看笔序';
   $('working').textContent='正在试笔…';
   $('export').disabled=$('play').disabled=true;
   if(state.tab==='forms')$('save').disabled=true;
   await wait();
   for(let i=0;i<Strategy.groups.length;i++){
     if(id!==token)return;
     Strategy.proof(i,0);Strategy.proof(i,1);
     if(i%3===0)await wait()
   }
   for(const i of [1,0,2]){
     const job=Strategy.paint(i,state.focus,state.budget,state.seed,1,$('balance').checked);
     let step;
     do{
       await wait();
       if(id!==token)return;
       if(state.tab!=='forms'){await new Promise(resolve=>setTimeout(resolve,160));continue}
       step=job.next();
       if(!step.done){
         draw($('art'+i),step.value.image);
         $('report'+i).textContent=step.value.name+'　·　'+step.value.pens+' 笔'
       }
     }while(!step?.done);
     state.results[i]=step.value;refresh()
   }
   $('working').textContent='第 '+(1+(state.seed-19)/17)+' 局　·　三幅已成';
   state.working=false;$('play').disabled=$('export').disabled=$('save').disabled=false;
   refresh()
 }
 $('rerun').onclick=()=>{state.seed+=17;start()};
 $('balance').onchange=start;
 all('[data-focus]').forEach(b=>b.onclick=()=>{
   const i=+b.dataset.focus;if(i===state.focus)return;
   choose('focus',i);state.focus=i;start()
 });
 $('budget').oninput=e=>$('budgetVal').textContent=e.target.value;
 $('budget').onchange=e=>{state.budget=+e.target.value;start()};
 $('swatches').innerHTML=Samples.names.map((c,i)=>'<div class="sample"><h2>'+c+'</h2><canvas id="pen'+i+'" width="1140" height="300"></canvas><div class="stats" id="stats'+i+'"></div></div>').join('');
 let at=.54;
 function spot(){
   if(!state.rows.length)return;
   const vals=[];
   state.rows.forEach((d,i)=>{
     const c=$('pen'+i),a=c.getContext('2d');
     a.fillStyle=paper;a.fillRect(0,0,c.width,c.height);a.drawImage(d.image,0,0);
     a.lineWidth=2.6;a.strokeStyle=teal;a.beginPath();
     let nearest=d.steps[0];
     d.steps.forEach(s=>{
       if(Math.abs(s.x/760-at)<Math.abs(nearest.x/760-at))nearest=s;
       a.lineTo(s.x*1.5,282-37*Math.min(2,s.v/2))
     });
     a.stroke();
     a.strokeStyle=red;a.lineWidth=1.5;a.beginPath();
     a.moveTo(nearest.x*1.5,25);a.lineTo(nearest.x*1.5,293);a.stroke();
     const bias=(nearest.left-nearest.right)/(nearest.left+nearest.right||1);
     vals.push('速度 '+nearest.v.toFixed(2)+'　液桥 '+pct(nearest.connected)+'　偏墨 '+(bias>0?'+':'')+bias.toFixed(2));
     $('stats'+i).innerHTML='中段长白缝　<span>'+pct(d.gap)+'</span><br>两侧偏墨　<span>'+(d.balance>0?'+':'')+d.balance.toFixed(2)+'</span>'
   });
   $('local').innerHTML=vals.map((x,i)=>Samples.names[i]+'　'+x).join('<br>')
 }
 for(let i=0;i<3;i++){
   const el=$('pen'+i);
   el.onpointerdown=el.onpointermove=e=>{
     const b=el.getBoundingClientRect();at=sat((e.clientX-b.left)/b.width);spot()
   }
 }
 function swatches(){
   $('compareWet').textContent=+$('water').value<60?'换成饱水笔':'换成少水笔';
   state.rows=[0,1,2].map(mode=>Samples.horizontal({mode,water:+$('water').value/100,
     density:+$('density').value/100,side:+$('lean').value/100}));
   spot()
 }
 function change(id,v){$(id).value=v;$(id).nextElementSibling.textContent=v}
 $('resetPen').onclick=()=>{change('water',26);change('density',80);change('lean',42);swatches()};
 $('compareWet').onclick=()=>{change('water',+$('water').value<60?89:26);swatches()};
 function layers(recompute=true){
   const type=state.pair,delay=+$('delay').value;
   if(recompute)state.crosses=[false,true].map(dry=>Samples.cross({type,dry,delay}));
   for(let j=0;j<2;j++)draw($(j?'dry':'now'),state.crosses[j][state.prewet?'water':'image']);
   const note=['看斜笔进入淡墨处，边缘有没有比两端更开。','第二笔带水多，观察第一层还能移动的深墨。','第二笔是清水。它能移动浮墨，已固定的墨留在纸上。','横笔先铺清水。下面的斜笔只有穿过湿区时才明显扩散。'];
   $('layersNote').textContent=state.prewet?waterLegend:note[type];
   $('prewet').textContent=state.prewet?'回到墨迹':'看第二笔落下前的水分'
 }
 $('prewet').onclick=()=>{state.prewet=!state.prewet;layers(false)};
 all('[data-pair]').forEach(b=>b.onclick=()=>{state.pair=+b.dataset.pair;choose('pair',state.pair);layers()});
 for(const id of ['water','density','lean','delay']){
   $(id).oninput=e=>e.target.nextElementSibling.textContent=e.target.value;
   $(id).onchange=id==='delay'?()=>layers():swatches
 }
 all('[data-tab]').forEach(b=>b.onclick=()=>{
   stop();state.tab=b.dataset.tab;choose('tab',state.tab);
   for(const i of ['forms','layers','motion'])$(i).hidden=state.tab!==i;
   $('save').disabled=state.tab==='forms'&&state.working;
   if(state.tab==='motion'&&!state.rows.length)swatches();
   if(state.tab==='layers'&&!state.crosses)layers()
 });
 $('help').onclick=()=>$('more').showModal();$('close').onclick=()=>$('more').close();
 function save(data,name){const a=document.createElement('a');a.download=name;a.href=data;a.click()}
 $('export').onclick=()=>{
   const data=state.results.map(({frames,water,...report})=>report);
   const url=URL.createObjectURL(new Blob([JSON.stringify({version:1,groups:Strategy.groups,results:data},null,2)],{type:'application/json'}));
   save(url,'Ink-Plans-'+state.seed+'.json');setTimeout(()=>URL.revokeObjectURL(url),5000)
 };
 return {state,start,draw,save,paper,ink,red}
})();
// Produce clean plates straight from the simulation, independent of page layout.
function plate(which=Flow.state.tab){
 const {state,paper,red,ink}=Flow;
 let many=which==='forms'&&!state.large;
 const w=many?1860:which==='motion'?1460:1420,h=many?696:which==='motion'?950:which==='layers'?728:928;
 const c=surf(w,h),g=c.getContext('2d');
 g.fillStyle=paper;g.fillRect(0,0,w,h);
 function label(t,x,y,size,col=ink,align='left'){
   g.font='500 '+size+'px STKaiti,KaiTi,"Noto Serif CJK SC",serif';g.fillStyle=col;g.textAlign=align;g.fillText(t,x,y)
 }
 g.fillStyle=red;g.fillRect(64,48,8,36);
 label('水 墨 江 山',91,79,28);
 label(which==='forms'?'溪山留瀑　·　'+(state.wet?'纸上水分':'一山三写'):which==='motion'?'一笔疾徐　·　笔中水 '+document.getElementById('water').value+' / 100':'湿纸叠墨　·　'+Samples.crosses[state.pair],w-64,79,30,red,'right');
 if(which==='forms'){
   const list=many?state.results:[state.results[state.index]];
   const space=many?596:1240;
   list.forEach((s,i)=>{
     const j=!many&&state.step>=0?state.step:s.frames.length-1;
     const left=many?36+i*space:90;
     g.drawImage((state.wet?s.water:s.frames)[j],left,105,space,space*480/760);
     if(many){
       label(Strategy.styles[s.style],left+space/2,548,33,ink,'center');
       const caption=s.log[j].pens+' 笔　·　'+s.log.filter(v=>v.best.pause).length+' 次等干';
       label(caption,left+space/2,601,23,'#637065','center')
     }
   })
 }else if(which==='motion'){
   const items=state.rows;
   items.forEach((d,i)=>{
     const y=113+i*245;
     label(Samples.names[i],65,y+105,28);
     g.drawImage(d.image,210,y,1110,242);
     g.beginPath();g.lineWidth=2.1;g.strokeStyle='#477268';
     for(const q of d.steps)g.lineTo(210+1110*q.x/760,y+228-Math.min(3.9,q.v)*11);
     g.stroke();
   });
   label('沿笔程的相对速度用青线标出。三遍的提按、接触位置、初始水量和墨浓度相同。',w/2,907,23,'#515e58','center')
 }else{
   state.crosses.forEach((q,j)=>{
     g.drawImage(state.prewet?q.water:q.image,30+j*680,116,680,482);
     label(j?'干后再写':'相隔 '+document.getElementById('delay').value+' 步',368+680*j,643,29,ink,'center')
   })
 }
 return c
}
document.getElementById('save').onclick=()=>Flow.save(plate().toDataURL(),'Ink-'+Flow.state.tab+'.png');
Flow.start();
