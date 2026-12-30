const Reader=(()=>{
 const $=id=>document.getElementById(id),buttons=sel=>Array.from(document.querySelectorAll(sel));
 const set=(el,yes)=>el.setAttribute('aria-pressed',String(yes));
 const defaults={cm:26,budget:69,seed:19,sun:true,dry:false,economy:false};
 const state={scene:'rain',...defaults,results:[],partial:false,region:'bridge',expanded:false,busy:true};
 const cfg=()=>Intent.catalog[state.scene];
 const keys=()=>Object.keys(cfg().regions),round=x=>Math.round(x*100);
 const tick=()=>new Promise(done=>setTimeout(done,8));
 let generation=0;
 $('spread').innerHTML=[0,1].map(i=>'<article id="column'+i+'"><div class="subject"><h2 id="name'+i+'"></h2><small id="count'+i+'"></small></div><canvas id="art'+i+'" width="900" height="500" tabindex="0" role="button" aria-label="放大或收回此画"></canvas><div class="foot" id="foot'+i+'"></div></article>').join('');
 function resize(i){
   $('spread').classList.toggle('large');
   [0,1].forEach(j=>$('column'+j).classList.toggle('show',j===i))
 }
 for(const i of [0,1]){
   $('art'+i).onclick=()=>resize(i);
   $('art'+i).onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();resize(i)}}
 }
 function source(){
   const order=state.expanded?Object.keys(Reading.table):cfg().regions[state.region][2];
   $('all').textContent=state.expanded?'只看相关段落':'全部十二则';
   $('rules').innerHTML=order.map(id=>{
     const a=Reading.table[id];
     const refs=a.refs.map(ref=>{
       const [caption,url]=Reading.sources[ref];
       return '<a href="'+url+'" target="_blank" rel="noopener">'+caption+' ↗</a>'
     }).join(' ');
     return '<section class="rule"><h3>'+a.title+'</h3><p>'+a.read+'</p><p><span class="red">本题试法　</span>'+a.tryIt+'</p>'+refs+'</section>'
   }).join('')
 }
 function summary(result){
   return cfg().focus.map(k=>{
     const p=result.panels.find(q=>q.key===k);
     return cfg().regions[k][0]+' '+p.added+' 笔'
   }).join('　·　')
 }
 function draw(i,row=null){
   const result=state.results[i];if(!result)return;
   const panel=result.panels[state.partial?keys().indexOf(state.region):3];
   const g=$('art'+i).getContext('2d');g.drawImage(panel.image,0,0);
   if(row){
     const [x,y]=row.at;
     g.beginPath();g.arc(x,y,10,0,2*Math.PI);g.lineWidth=2.6;g.strokeStyle='#b04225';g.stroke();
     g.beginPath();g.arc(x,y,3,0,2*Math.PI);g.fillStyle='#b04225';g.fill()
   }
   $('count'+i).textContent=(state.partial?'此时 ':'共 ')+panel.pens+' 笔　·　'+(state.partial?'画到'+cfg().regions[panel.key][0]:'点画面放大');
   $('foot'+i).textContent=state.partial?'刚画完「'+cfg().regions[panel.key][0]+'」，本段用了 '+panel.added+' 笔。':summary(result)
 }
 function inspect(i,mark){
   const a=state.results[i],r=a.panels.find(p=>p.key===state.region).log[mark];
   const [winner,next]=r.options;
   const water=x=>x<.035?'纸干':x<.24?'纸微潮':x<.6?'底尚湿':'湿处较多';
   let note='沿笔路，落笔前'+water(r.before.wet)+'，湿度 '+round(r.before.wet)+'，已有墨色 '+round(r.before.tone)+'。';
   if(winner.id==='rest')note+='这一笔省下，原墨保留。';
   else{
     if(winner.id==='pause')note+='再等 12 步，湿度降到 '+round(r.entry.wet)+'。';
     if(r.entry.wet>.12&&winner.water<=.38)note+='仍有水，少水笔接在湿底上。';
     if(r.entry.wet<.035&&winner.water<=.38)note+='落在干处，笔锋收住。';
     if(r.entry.wet>.12&&winner.water>.72)note+='湿笔接湿，允许墨色连成面。';
     note+='落下时笔中水 '+round(winner.water)+'，墨浓度 '+round(winner.density)+'。'
   }
   if(next)note+='另一选择是「'+next.name+'」。';
   $('record'+i).textContent=note;draw(i,r)
 }
 function analyze(){
   const key=state.region,[name,names,,goal]=cfg().regions[key];
   $('regions').innerHTML=keys().map(k=>'<button data-region="'+k+'" aria-pressed="'+(k===key)+'">'+cfg().regions[k][0]+'</button>').join('');
   buttons('[data-region]').forEach(b=>b.onclick=()=>{state.region=b.dataset.region;state.expanded=false;analyze()});
   $('goal').textContent=goal;source();
   $('partial').textContent=state.partial?'看成稿':'只看到这里';
   $('partial').disabled=state.busy||key===keys()[3]&&!state.partial;
   if(state.busy){$('result').textContent='正在落笔…';return}
   $('result').innerHTML=state.results.map((a,i)=>{
     const o=a.observed;
     return cfg().subjects[i]+'　'+(state.scene==='rain'?
       '桥洞 '+round(o.opening)+'，桥脚 '+round(o.ends)+'，拱顶 '+round(o.crown)+'，舟人 '+round(o.boatman):
       '亮坡 '+round(o.light)+'，坡上树点位置 '+round(o.trees)+'，背阴 '+round(o.shade)+'，坐者 '+round(o.sitter)+'，人旁空隙 '+round(o.window))
   }).join('<br>');
   $('comparison').innerHTML=state.results.map((a,i)=>{
     const part=a.layout.parts.find(s=>s.key===key),p=a.panels.find(s=>s.key===key);
     const kept=part.groups.filter(g=>p.log.some(r=>r.group===g&&r.number));
     const miss=names.filter((_,j)=>!kept.includes(j));
     const skipped=p.log.length-p.added;
     const opts=p.log.map((r,n)=>'<option value="'+n+'">'+(r.number?'第 '+r.number+' 笔':'省笔')+'　'+names[r.group]+' · '+r.options[0].name+'</option>').join('');
     let why=miss.length?'留下「'+kept.map(g=>names[g]).join('、')+'」，省去「'+miss.join('、')+'」。':'四组都用到了。';
     if(part.excluded.length)why+='重复细节的参考间隔约 '+part.spacing.toFixed(1)+' mm，低于这次试设的 2.05 mm。';
     if(skipped)why+='在入选的笔组里又省了 '+skipped+' 笔。';
     return '<article><div class="row"><span class="red">'+cfg().subjects[i]+'　·　'+name+' '+p.added+' 笔</span><small>'+part.name+'</small></div><p class="verdict">'+why+'</p><select aria-label="查'+cfg().subjects[i]+'的单笔" id="choice'+i+'">'+opts+'</select><p class="ledger" id="record'+i+'"></p></article>'
   }).join('');
   for(const i of [0,1]){
     draw(i);
     const el=$('choice'+i);
     const log=state.results[i].panels.find(s=>s.key===key).log;
     if(key==='seat')el.value=String(log.findIndex(r=>r.group===1));
     el.onchange=()=>inspect(i,+el.value);
     el.onfocus=()=>inspect(i,+el.value);
     el.onblur=()=>draw(i);
     inspect(i,+el.value);draw(i)
   }
 }
 function update(){
   const rain=state.scene==='rain';
   $('title').textContent=rain?'同一场雨，先看桥还是舟？':'山很高，看山的人很小';
   $('question').textContent=rain?'两边的舟都在近处。调换主次，看看桥洞、船舷和水纹各留下了什么。':'一处画山的气势，一处画人在亭中望山。看明暗、皴纹和柱间的空白怎样变化。';
   for(const k of ['cm','budget']){
     $(k).value=state[k];$(k).nextElementSibling.textContent=state[k]+(k==='cm'?' cm':' 笔')
   }
   buttons('[data-scene]').forEach(b=>set(b,b.dataset.scene===state.scene));
   buttons('[data-economy]').forEach(b=>set(b,!!+b.dataset.economy===state.economy));
   buttons('[data-condition]').forEach((b,i)=>{
     b.textContent=(rain?['湿底画桥','干底画桥']:['左侧见光','阴天漫光'])[i];set(b,!!i===(rain?state.dry:!state.sun))
   });
   $('save').disabled=$('json').disabled=state.busy
 }
 async function start(){
   const id=++generation;
   state.busy=true;state.results=[];state.partial=false;state.expanded=false;
   $('spread').classList.remove('large');$('comparison').innerHTML='';
   update();analyze();
   const c=cfg();
   for(const i of [0,1]){
     $('name'+i).innerHTML='<span>'+(i?'乙':'甲')+'</span>'+c.subjects[i];
     $('count'+i).textContent='备纸';$('foot'+i).textContent='';
     $('art'+i).getContext('2d').clearRect(0,0,900,500)
   }
   $('progress').textContent='正在比较笔组…';
   await tick();if(id!==generation)return;
   const {scene,cm,budget,seed,sun,dry,economy}=state;
   const it=c.focus.map(focus=>Intent.write({scene,focus,cm,budget,seed,sun,dry,economy}));
   while(!state.results[0]||!state.results[1]){
     if(id!==generation)return;
     for(const i of [0,1])if(!state.results[i]){
       const f=it[i].next();
       if(f.done){state.results[i]=f.value;draw(i)}
       else $('count'+i).textContent=c.regions[f.value.key][0]+'　·　已画 '+f.value.pens+' 笔'
     }
     await tick()
   }
   if(id!==generation)return;
   state.busy=false;update();analyze();
   $('progress').textContent='第 '+(1+(state.seed-19)/17)+' 局　·　每幅抽样 384 次'
 }
 function exportPlate(){
   const c=cfg(),canvas=surf(1900,784),g=canvas.getContext('2d');
   g.fillStyle='#f9f6eb';g.fillRect(0,0,1900,784);
   function label(s,x,y,pt,color='#203730',align='left'){
     g.font='500 '+pt+'px STKaiti,KaiTi,"Noto Serif CJK SC",serif';g.fillStyle=color;g.textAlign=align;g.fillText(s,x,y)
   }
   g.fillStyle='#a53620';g.fillRect(58,45,7,35);
   label('水 墨 江 山　·　'+c.title,86,74,30);
   label('纸宽 '+state.cm+' 厘米　　每幅至多 '+state.budget+' 笔　　'+(state.scene==='rain'?(state.dry?'干底画桥':'湿底画桥'):(state.sun?'左侧见光':'阴天漫光'))+'　　'+(state.economy?'少笔点醒':'层层交代'),1838,73,24,'#744a39','right');
   state.results.forEach((a,i)=>{
     const x=35+i*930;
     g.drawImage(a.panels[3].image,x,106);
     label(c.subjects[i],x+450,659,34,'#203730','center');
     label(summary(a)+'　·　全幅 '+a.pens+' 笔',x+450,718,23,'#52645b','center')
   });
   return canvas
 }
 function report(){
   const r=state.results.map(({panels,...rest})=>rest);
   return {version:1,scene:state.scene,regions:cfg().regions,actions:cfg().bank,readings:Reading,results:r}
 }
 function download(url,file){const a=document.createElement('a');a.href=url;a.download=file;a.click()}
 $('save').onclick=()=>download(exportPlate().toDataURL(),'Ink-'+state.scene+'.png');
 $('json').onclick=()=>{
   const url=URL.createObjectURL(new Blob([JSON.stringify(report(),null,2)],{type:'application/json'}));
   download(url,'Ink-'+state.scene+'-'+state.seed+'.json');setTimeout(()=>URL.revokeObjectURL(url),5000)
 };
 $('partial').onclick=()=>{state.partial=!state.partial;analyze()};
 $('read').onclick=()=>{state.expanded=true;source();$('reading').scrollIntoView({behavior:'smooth'})};
 $('back').onclick=()=>window.scrollTo({top:0,behavior:'smooth'});
 $('all').onclick=()=>{state.expanded=!state.expanded;source()};
 buttons('[data-condition]').forEach((b,i)=>b.onclick=()=>{
   if(state.scene==='rain')state.dry=!!i;else state.sun=!i;start()
 });
 buttons('[data-economy]').forEach((b,i)=>b.onclick=()=>{state.economy=!!i;start()});
 buttons('[data-scene]').forEach(b=>b.onclick=()=>{
   state.scene=b.dataset.scene;state.region=state.scene==='rain'?'bridge':'peak';start()
 });
 for(const name of ['budget','cm']){
   $(name).oninput=e=>e.target.nextElementSibling.textContent=e.target.value+(name==='cm'?' cm':' 笔');
   $(name).onchange=e=>{state[name]=+e.target.value;start()}
 }
 $('reset').onclick=()=>{Object.assign(state,defaults);start()};
 $('again').onclick=()=>{state.seed+=17;start()};
 start();
 return {state,start,exportPlate,report}
})();
