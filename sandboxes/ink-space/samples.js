// Controlled comparisons. Clock changes contact duration only; wet paint
// and pigment strength are independent. For the crossing, keep the second
// application identical and alter only the state of the first on the paper.
const Samples=(()=>{
 const regimes=[
   u=>1,
   u=>1+1.30*Wash.smooth((u-.25)/.14)*(1-Wash.smooth((u-.65)/.13)),
   u=>1-.72*Wash.smooth((u-.25)/.14)*(1-Wash.smooth((u-.65)/.13))
 ];
 const names=['原速','中段疾行','中段放慢'];
 function pen(key,kind,width,opacity,path,g={}){
   return {key,kind,width,opacity,path,gesture:{head:'press',tail:'split',peak:.28,
     side:.42,dry:.23,belly:.13,pace:1,lean:.06,beat:.42,load:.98,...g}}
 }
 // Measure gaps on the actual image. Ignore the exterior, and discard single
 // pinholes: a candidate must have ink on both banks and run along the stroke.
 function gaps(img){
   const {width:w,height:h}=img,c=img.getContext('2d'),p=c.getImageData(0,0,w,h).data;
   const sample=(x,y)=>(249-p[(y*w+x)*4])/235;
   let prior=[],missing=0,area=0;
   for(let x=Math.round(w*.4);x<w*.62;x++){
     let top=0,end=h-1;
     while(top<h&&sample(x,top)<.16)top++;
     while(end>=top&&sample(x,end)<.16)end--;
     const next=[];
     if(end-top>5){
       area+=end-top+1;
       for(let y=top;y<end;y++){
         if(sample(x,y)>.10)continue;
         const first=y;
         while(y<end&&sample(x,y)<=.10)y++;
         if(y-first<2)continue;
         let run=1;
         for(const a of prior)if(a.end>=first-1&&a.first<=y+1)run=Math.max(run,1+a.run);
         if(run>=Math.ceil(.008*w))missing+=y-first;
         next.push({first,end:y,run})
       }
     }
     prior=next
   }
   return missing/Math.max(1,area)
 }
 function horizontal({water=.26,density=.8,mode=1,side=.42,take=1,scale=1.5}={}){
   const p=pen(844,'beam',91,density,[[58,101],[202,77],[338,87],[481,76],[610,93],[723,71]],
     {side,dry:.18,tail:'tip',tailSpan:.16,headSpan:.06});
   const s=Wash.paper(760,180,scale,4);
   const t=s.lay(p,take,{clock:regimes[mode],water,density});
   s.advance(13);
   const image=s.picture();
   let a=0,b=0,c=0,h=0;
   for(const k of t.steps)if(k.u>=.39&&k.u<=.65){
     a+=k.left;b+=k.right;c+=k.connected;h++
   }
   return {image,water:s.picture('water'),gap:gaps(image),balance:(a-b)/(a+b||1),
     bridge:c/h,steps:t.steps.map(({x,y,v,u,connected,left,right,start,end})=>({x,y,v,u,connected,left,right,start,end})),ledger:s.stats()}
 }
 const crosses=['浓破淡','淡破浓','水破墨','墨破水'];
 function cross({type=0,delay=4,dry=false,scale=1.5,take=1}={}){
   const s=Wash.paper(480,340,scale,4);
   const first=pen(843,'wash',142,1,[[65,158],[147,144],[272,172],[425,137]],
     {head:'round',tail:'round',side:.49,dry:.02,peak:.49,belly:.38});
   const second=pen(50,'beam',37,1,[[279,38],[259,94],[216,180],[176,245],[123,305]],
     {head:'press',tail:'tip',side:-.29,dry:.13,belly:.31,peak:.5});
   const [base,top]=[[.39,.88],[.94,.13],[.94,0],[0,.88]][type];
   s.lay(first,take,{water:.97,density:base});
   s.advance(delay);
   if(dry)s.dry();
   const before=s.stats();
   const water=s.picture('water');
   s.lay(second,take,{water:type===1||type===2?.97:.62,density:top});
   s.advance(22);
   return {image:s.picture(),water,after:s.picture('water'),before,ledger:s.stats()}
 }
 return {horizontal,cross,names,crosses}
})();
