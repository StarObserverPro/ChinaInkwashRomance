// Anchors and pose indices are shared by the authored and interactive paths.
// Times below are in 24 fps film frames, wind choices in four-frame beats.
const Acting=(()=>{
 const fps=24,beat=4,beats=72,frames=beat*beats,contact=138;
 const smooth=t=>sat(t)**2*(3-2*sat(t));
 const pose=(keys,f)=>keys.reduce((k,[j,next])=>f>=j?next:k,0);
 const name=k=>Egret.keys[k][0];
 // Pick an exposure sheet as a whole. Contact and the order of force
 // transfer are non-negotiable; the surrounding waits can vary.
 function take(cfg,salt,zoom){
   const types=['疾点','停喙','凝望'];
   const variants=[2,4,6].flatMap((hold,i)=>[9,15,23].map(wait=>({
     id:i+'-'+wait,label:types[i]+' · 蓄势 '+wait+' 格',hold,wait,
     keys:[[0,5],[1,6],[2,7],[2+hold,8],[5+hold,9],[8+hold,10],[16+hold,11],[28+hold,1],[42+hold,0]]
   })));
   const report=InkSearch.compare(variants,{seed:cfg.seed+'/pose/'+salt,trials:24,risk:.21},
     r=>({read:1.6*r(),catch:4*r(),visibility:sat(zoom+.3*r()-.15)}),
     (v,f)=>{
       const short=cfg.focus==='wind',target=(short?2.6:5.9)-.85*f.visibility+f.read-.8;
       const ahead=(short?10:18)+f.catch+(1-f.visibility)*4;
       const lost=Math.max(0,target-v.hold);
       return -.053*(v.hold-target)**2-.15*lost-.006*(v.wait-ahead)**2
     });
   return report
 }
 function salient(k){
   return [0,.14,.24,.44,.76,1,1,1,.98,.89,.6,.27][k]
 }
 function lens(t,focus){
   const peak=focus==='bird'?.81:.23;
   return .02+peak*smooth((t-1.6)/4.05)*smooth((10.8-t)/3.8)
 }
 function detail(prev,z){return z>.48||prev&&z>=.34}
 function film(cfg,metric){
   const timing=take(cfg,'film',lens(contact/fps,cfg.focus)),start=contact-2;
   const prep=[[0,0],[35,1],[55,2],[69,1],[83,2],[99,3],[start-timing.best.wait,4]];
   const at=f=>f<start?pose(prep,f):pose(timing.best.keys,f-start);
   const trace=[],levels=[];let s=WindPlan.idle(),near=false;
   for(let f=0;f<frames;f++){
     near=detail(near,lens(f/fps,cfg.focus));levels.push(near)
   }
   for(let i=0;i<beats;i++){
     const d=WindPlan.choose(s,i,cfg,metric,j=>{
       const f=(i+j)*beat;let attention=0;
       for(let h=0;h<beat;h++)attention=Math.max(attention,salient(at(f+h)));
       return {attention,zoom:lens(f/fps,cfg.focus)}
     },beats-i);
     trace.push(d);s=d.next
   }
   function read(t){
     const f=Math.min(frames-1,Math.max(0,Math.floor(t*fps+1e-6)));
     return {frame:f,k:at(f),zoom:lens(t,cfg.focus),near:levels[f],d:trace[Math.floor(f/beat)],
       splashes:[t-contact/fps],fish:[t-1.27,t-3.16],timing}
   }
   return {read,trace,timing}
 }
 function player(cfg,metric){
   let active='rest',since=0,last=0,contacts=[],fish=[],clock=0,serial=0;
   let zoom=.32,near=false,timing=take(cfg,'game1',zoom);
   let s=WindPlan.idle(),nextBeat=0,d=null;
   const prep=[[0,1],[.12,2],[.29,3],[.54,4]];
   const unwind=(k,e)=>Math.max(0,k-1-Math.floor(e*9));
   function snapshot(t){
     const e=t-since;
     if(active==='watch')return pose(prep,e);
     if(active==='return')return unwind(last,e);
     return active==='strike'?pose(timing.best.keys,e*fps+1e-6):0
   }
   function runBeat(i){
     const now=i*beat/fps;
     d=WindPlan.choose(s,i,cfg,metric,(j,guess)=>{
       const at=now+j*beat/fps;
       let k=snapshot(at);
       if(j&&active==='watch'){
         // A trial may foresee release or withdrawal. Neither can emit
         // a real contact. No look-ahead into the user's input stream.
         const release=Math.max(now,since+.54)+(guess-.2)*1.9;
         if(guess<.2){
           const cancel=now+guess*3;
           if(at>=cancel)k=unwind(snapshot(cancel),at-cancel)
         }
         else if(at>=release)k=pose(timing.best.keys,(at-release)*fps)
       }
       return {attention:salient(k),zoom}
     });
     s=d.next
   }
   function read(t){
     t=Math.max(clock,t);clock=t;
     // Clock jumps consume even the beats missed by the display. The only
     // persistent events are committed once by up(), at absolute times.
     while(nextBeat*beat<=t*fps+1e-6)runBeat(nextBeat++);
     const k=snapshot(t);
     if((active==='strike'||active==='return')&&!k)active='rest';
     return {k,d,near,zoom,state:active,ready:active==='watch'&&k===4,
       splashes:contacts.filter(x=>x<=t).map(x=>t-x),fish:fish.map(x=>t-x),timing,
       serial:serial-(contacts.at(-1)>t?1:0)}
   }
   function down(t){
     if(read(t).state!=='rest')return false;
     timing=take(cfg,'game'+(serial+1),zoom);
     since=clock;active='watch';fish=[clock];return true
   }
   function up(t,cancel=false){
     const q=read(t);if(active!=='watch')return;
     since=clock;last=q.k;
     if(!cancel&&q.ready){
       serial++;
       contacts=contacts.filter(x=>clock-x<3.4).concat(clock+2/fps);
       active='strike'
     }else active='return'
   }
   function camera(t,z){
     read(t);zoom=sat(z);near=detail(near,zoom);
     if(active==='watch')timing=take(cfg,'game'+(serial+1),zoom)
   }
   return {read,down,up,camera}
 }
 return {fps,beat,beats,frames,contact,film,player,detail,name}
})();
