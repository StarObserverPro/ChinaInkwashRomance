// Paired rollouts: all root choices see the same sequence of uncertain
// inputs. Only the returned first decision is committed by the caller.
const InkSearch=(()=>{
 function compare(choices,{seed,trials=24,risk=.26,margin=0,keep},forecast,evaluate){
   if(!choices.length||!Number.isInteger(trials)||trials<1)throw Error('Empty search');
   const scenarios=Array.from({length:trials},(_,i)=>forecast(rng(hash(seed+'/'+i)),i));
   const list=choices.map(a=>{
     let sum=0,square=0;
     for(let i=0;i<trials;i++){
       const v=evaluate(a,scenarios[i],i);
       if(!Number.isFinite(v))throw Error('Invalid outcome: '+a.id);
       sum+=v;square+=v*v
     }
     const mean=sum/trials,sd=Math.sqrt(Math.max(0,square/trials-mean*mean));
     return {...a,mean,risk:sd,score:mean-risk*sd}
   }).sort((a,b)=>b.score-a.score);
   const hold=list.find(x=>x.id===keep);
   const best=hold&&list[0].score-hold.score<=margin?hold:list[0];
   return {best,list,trials}
 }
 return {compare}
})();
