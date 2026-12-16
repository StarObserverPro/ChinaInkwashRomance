// The travel score stays on the original paper. Each station acquires a
// depth on a fold, brim, limb or shaft, with y down and z towards the bank.
const Oarsman=(()=>{
 function make(){
   const marks=[];
   const [base,back,cloth,legs,face,finish]=LongBoat.boat.filter(g=>g.subject==='man').map(g=>g.marks);
   function place(m,z,opt={},adjust=null){
     if(Array.isArray(z)&&z.length!==m.path.length)throw Error('Missing depth '+m.key);
     const xyz=m.path.map(([x,y],i)=>{
       const p=[x-652,y-378,Array.isArray(z)?z[i]:z];
       return adjust?adjust(p,i):p
     });
     marks.push({...m,...opt,xyz})
   }
   // Both grips and the water contact are stations along a single pole.
   // A short gap in the ink at each grip lets the fingers pass over it.
   const upper=[-39,-66,2],lower=[-84,-26,15.5];
   const pole=y=>between(upper,lower,(y-upper[1])/(lower[1]-upper[1]));
   const tip=pole(18),soles=[[-76,0,5],[-36,0,-7]];
   place(base[0],[4,4,4,6,7]);
   place(base[1],[9,12,13,11]);
   place(base[2],[1,0,-2,-4]);
   place(base[3],[5,6,6,5]);
   place(base[4],[0,0,2]);
   place(base[5],[5,4,7,7]);
   // The high sleeve falls behind the shoulder. Its opening follows the wrist.
   const high=([x,y,z])=>[x+2,y,z+3],low=([x,y,z])=>[x-5,y,z-2];
   place(back[0],[-4,-2,0,1,2,3,2,0,-3],{},([x,y,z])=>[x+2*sat((x+56)/7),y,z]);
   place(back[1],[-2,-1,-1],{},high);
   place(back[2],[-1,0,.3,0,-1,-1,-1],{},high);
   place(back[3],.2,{},high);
   // Feet bear weight on the same horizontal plank. Ease the old painted
   // offsets out over the shins instead of adding a kink at either ankle.
   place(legs[0],[5,5,5,5,5,5,5,6,6],{},([x,y,z])=>[x,Math.min(0,y+3*sat((y+13)/10)),z]);
   place(legs[1],5.5,{},([x,y,z])=>[x,y+2,z]);
   place(legs[2],[-5,-6,-7,-7,-7,-7,-7,-6,-4],{},([x,y,z])=>[x,Math.min(0,y-3*sat((y+10)/12)),z]);
   place(legs[3],-6,{},([x,y,z])=>[x,y-2,z]);
   // Shoulder turns into the long outside edge. The return is a little
   // closer than the outgoing stroke. It rejoins the waist at the elbow.
   place(cloth[0],[2,4,4,3,2,3,5,6,6,7,8,9,9,8,6]);
   place(cloth[2],[7,5,4,5,6,7,7,7,7,7,6,4,2,0,-1,-2,-2]);
   place(cloth[3],[2,5,6,7,8,9,8,7]);
   place(cloth[4],[6,6,7,8],{turnOut:[.27,.71]});
   place(cloth[7],[4,3,2,2,2,3,4,4]);
   place(cloth[8],[5,6,7]);
   place(cloth[9],[6,7,8,8]);
   place(cloth[10],[4,4,3,2]);
   const sleeve=([x,y,z])=>[x-5*sat((-x-63)/14),y,z-2*sat((-x-63)/14)];
   place(cloth[1],[6,7,9,12,15,17,18,17,15,13,10,8],{},sleeve);
   place(cloth[5],[17,18,17,16],{},sleeve);
   place(cloth[6],[14,13,10],{},sleeve);
   place(face[0],[0,-1,0,0,0,0,1,2,3],{},([x,y,z],i)=>[x,y+(i===0 ? .75 : 0),z]);
   place(face[1],[8,9,7,5,4],{},([x,y,z])=>[x,y+.65*sat((-y-58)/4),z]);
   place(face[2],[8,6,4],{},([x,y,z],i)=>[x,y+(i===0 ? 1.5 : 0),z]);
   place(face[3],[1,1,1]);
   place(face[4],[3,2,2]);
   place(face[5],[1,2,3],{},([x,y,z])=>[x,y+1,z]);
   place(face[6],[4,4,3]);
   // A small part of the far cheek comes round the nose. It is nearly
   // edge-on from shore, then opens into a separate contour at the bow.
   place({...face[0],key:479900,width:1.32,opacity:.76,
     path:[[574,322],[574,324],[574,325],[575,328],[577,330]]},
     [-4,-5,-5,-3,1],{turnIn:[.37,.62]});
   const strings=LongBoat.live.find(g=>g.subject==='man').marks;
   place(strings[0],[8,9,8,6],{},([x,y,z])=>[x,y+1.7,z]);
   place(strings[1],[8,8,7],{},([x,y,z])=>[x,y+1.7,z]);
   // Brim stations span both halves of the cone. A single circuit retains
   // the dry tip and the slightly flattened rim from the original drawing.
   const brim=([x,y,z])=>[x,y-1.4,z];
   place(finish[0],[-9,-7,-4,-1,0,1,3,5,6,9,12,11,5,-9],{},brim);
   place(finish[1],[3,4,1],{},brim);
   place(finish[2],[1,6,10],{},brim);
   place(finish[3],[-1,0,1,2],{},brim);
   for(const [j,ys] of [[4,[-93,-80,-66.35]],[5,[-64,-48,-26.5]],[6,[-24,-6,5,18]]]){
     const m=finish[j];
     place(m,0,{pole:true},(_,i)=>pole(ys[i]))
   }
   place(face[7],[17,18,18,18,18,18,17],{},low);
   place(face[8],18.7,{},low);
   return {marks,tip,soles}
 }
 return {make}
})();
