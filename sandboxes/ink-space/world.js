const add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),mul=(a,k)=>a.map(v=>v*k);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+(a[2]??0)*(b[2]??0),norm=a=>Math.hypot(...a);
const unit=a=>mul(a,1/(norm(a)||1)),between=(a,b,k)=>add(a,mul(sub(b,a),k));
function model(type,seed){
 const cube=type==='box', faces=[], pens=[],r=rng(seed), signs=[1,-1];
 const X=[1,0,0],Y=[0,1,0],Z=[0,0,1];
 function face(poly,n){let f={poly,n:unit(n),i:faces.length};faces.push(f);return f}
 function pen(f,id,role,kind,width,opacity,priority,path,v=null){
   const data={id,role,kind,width,opacity,priority,path,v,f,level:priority<11?0:priority<33?1:2};
   pens.push(data);return data
 }
 if(cube){
   const b=1.39,base=-b+1.48,top=b+1.48;
   for(let j of [0,2,1])for(let q of signs){
    const n=mul([X,Y,Z][j],q),u=j===0?Z:X,v=j===1?Z:Y;
    const point=(s,t)=>add([0,1.48,0],add(mul(n,b),add(mul(u,s),mul(v,t))));
    const f=face([point(-b,-b),point(-b,b),point(b,b),point(b,-b)],n);
    if(j===1&&q<0)continue;
    let shade=j===1?.08:j===2?.17:.38;
    for(let k=0;k<4;k++){
      let x=-1.13+k*.72;
      pen(f,'面'+j+q+'-'+k,'按面铺开，保留纸白','wash',1.48,shade*(1-r()*.28),12+k*4+r(),[point(x,b-.045),point(x+.06,-b+.07)],u)
    }
    for(let k=0;k<18;k++){
      let x=r()*2.6-1.3;
      pen(f,'擦'+j+q+'-'+k,'沿面露出枯痕',k%5?'dry':'fine',.02+r()*.28,shade*(.6+r()),34+r()*32,[point(x,b-r()*.9),point(x+.05,-b+r()*1.65)],u)
    }
   }
   for(let a of signs)for(let d of signs){
    const p=[a*b,top,d*b];
    pen(null,'竖'+a+d,'折下立角','bone',.086,.93,5+r(),[p,[a*b,base,d*b]]).adjacent=[mul(X,a),mul(Z,d)];
    let end=d===1?top:base;
    pen(null,'横'+a+d,'横棱提按',a===1?'beam':'bone',a===1?.14:.09,.96,(d>0?1:8)+r(),[[-b,end,a*b],[b,end,a*b]]).adjacent=[mul(Z,a),mul(Y,d)];
    pen(null,'纵'+a+d,'退入深处的棱线','bone',.084,.91,(d>0?3:8)+r(),[[a*b,end,b],[a*b,end,-b]]).adjacent=[mul(X,a),mul(Y,d)];
   }
 }else{
   const a=2.16,b=1.38,ax=2.56,bz=1.84, ridge=3.24,h=1.97;
   // Use the same piecewise slopes for ink and for occlusion.
   function profile(t,fn){
     const i=Math.floor(t*10);
     return mix(fn(i/10),fn((i+1)/10),t*10-i)
   }
   const tile=(x,z)=>[x,h+profile(Math.abs(z)/bz,t=>(ridge-h)*(1-t)-.095*sin(PI*t))
                            +profile(Math.abs(x)/ax,t=>.155*t**5),z];
   const cross=z=>Array.from({length:21},(_,i)=>tile(ax*(i/10-1),z));
   const rake=(x,q,y0=0)=>Array.from({length:11},(_,i)=>add(tile(x,q*i*bz/10),[0,y0,0]));
   for(let q of signs){
     let wall=(x,y)=>[x,y,b*q], s=q===1?'前':'后';
     let f=face([wall(-a,0),wall(a,0),wall(a,2.23),wall(-a,2.23)],mul(Z,q));
     let line=(id,label,k,w,o,p,pts,v)=>pen(f,s+id,label,k,w,o,p,pts.map(t=>wall(...t)),v);
     line('足','勒住墙脚','bone',.079,.74,7.3,[[-a,.02],[a,.02]]);
     line('基','础石拖擦','dry',.24,.59,15,[[-a-.04,.09],[a+.06,.09]],Y);
     line('阴','檐下投影，压出挑檐','wash',.93,.87,12,[[-a,1.7],[a,1.7]],Y);
     line('枋','梁下藏锋','beam',.126,.93,13,[[-a,1.83],[a,1.83]]);
     for(let j of signs){
       let x=j*1.39;
       line('窗'+j,'虚勾窗框','bone',.067,.9,16+r(),[[x-.41,.61],[x-.41,1.47],[x+.41,1.47],[x+.41,.61],[x-.41,.61]]);
       line('暗窗'+j,'窗内留暗','wash',1.34,.98,21+r(),[[x,1.47],[x,.57]],X);
       line('窗台'+j,'横笔托窗','beam',.13,.94,25+r(),[[x-.48,.6],[x+.48,.6]]);
       for(let i=-2;i<=2;i++){
         line('棂'+j+'-'+i,'疏密穿插的窗棂','fine',i?.044:.068,.92,26+r()*9,[[x+i*.136,1.47],[x+i*.136,.6]]);
       }
       line('格'+j,'横棂收住竖线','fine',.046,.96,33+r(),[[x-.38,1.12],[x+.38,1.12]]);
       line('柱'+j,'按笔立柱','beam',.105,.95,18+r(),[[j*2.03,2.08],[j*2.03,.04]]);
       line('残痕'+j,'墙根积墨','wash',.7,.22,33+r()*6,[[j*1.99,1.53],[j*1.91,.11]],X)
     }
     line('门','一笔转出门楣','bone',.094,.97,8.5,[[-.45,.04],[-.45,1.65],[.42,1.65],[.42,.04]]);
     line('入','敞门深处，实按后收','wash',1.49,1,14,[[.01,1.64],[.01,.05]],X);
     line('隙','门扇的暗缝','beam',.28,.99,22,[[-.18,.05],[-.18,1.65]],X);
     line('楣','横勒门头','beam',.148,.95,24,[[-.61,1.64],[.58,1.64]]);
     line('门槛','进门一道石槛','bone',.085,.77,23,[[-.59,.09],[.58,.09]]);
     for(let i=0;i<10;i++){
       let x=(r()-.5)*4;
       line('斑'+i,'墙面水痕','dry',.04+r()*.3,.1+r()*.28,47+r()*24,[[x,.4+r()],[x+.08,r()*.3]],X);
     }
     for(let i=0;i<4;i++){
       let z=(b+.1+i*.115)*q;
       pen(f,s+'阶'+i,'石阶前后错开',i%2?'dry':'bone',.061+i*.024,.79,24+i*4,[[-.58-i*.07,.018,z],[.55+i*.1,.018,z]])
     }
     // Roof panels use a local tangent, the two roof edges instead use a view-facing width.
     const grid=Array.from({length:11},(_,i)=>cross(q*bz*i/10));
     let roof=face([...grid[0],...rake(ax,q).slice(1,-1),...grid[10].slice().reverse(),...rake(-ax,q).slice(1,-1).reverse()], [0,1,q*.69]);
     roof.grid=grid;
     pen(roof,'檐'+q,'长檐 · 按下铺毫，带枯锋横出','beam',.224,1,q>0?1:1.3,cross(q*bz));
     pen(roof,'瓦口'+q,'檐口压住屋面','dry',.182,.74,12.9,cross(q*1.77),unit([0,-.55,q]));
     for(let i=0;i<7;i++){
       let x=[-2.25,-1.57,-.93,-.08,.49,1.4,2.22][i];
       pen(roof,'瓦染'+q+'-'+i,'顺坡搭染瓦面','wash',2.36,.56+r()*.21,11.1+i/7,rake(x,q),X)
     }
     pen(roof,'瓦阴'+q,'檐边接暗','wash',1.24,.68,13.4,cross(1.62*q),unit([0,-.68,q]));
     for(let i=0;i<33;i++){
       let x=-2.48+i*.154+(r()-.5)*.066, u=[0,1,5,12,13,21,26,30,31].includes(i);
       let start=.035+r()**2*.96,end=1.84-r()**2*.69;
       pen(roof,'垄'+q+'-'+i,'瓦垄成组，留出断白',u?'beam':'dry',u?.082:.105+r()*.103,.55+r()*.34,
           (u?24:42)+r()*(u?10:24),Array.from({length:5},(_,j)=>tile(x,q*mix(start,end,j/4))),X)
     }
     for(let i=0;i<11;i++){
       let z=.1+r()*1.65;
       let from=r()*3.3-2.48;
       pen(roof,'斑'+q+'-'+i,'碎墨连成瓦面','dry',.14+r()*.31,.44+r()*.28,46+r()*20,[tile(from,z*q),tile(Math.min(from+.4+r()*1.6,2.48),z*q)],unit([0,-.69,q]))
     }
   }
   pen(null,'脊','起笔定屋脊','bone',.145,.95,2,cross(0));
   pen(null,'复脊','干笔再提屋脊','dry',.103,.84,21,cross(0).map(p=>add(p,[0,.054,0])));
   for(let q of signs){
     let side=(z,y)=>[a*q,y,z];
     const f=face([side(-b,0),side(b,0),side(b,2.24),side(0,3.2),side(-b,2.24)],mul(X,q));
     const line=(id,label,k,w,o,p,pts,v)=>pen(f,'山'+q+id,label,k,w,o,p,pts.map(t=>side(...t)),v);
     // The two slopes can be made with a single turn at the ridge.
     const verge=[...rake(q*ax,1).reverse(),...rake(q*ax,-1).slice(1)];
     pen(null,'斜檐'+q,'一折分开两坡','beam',.121,.99,3,verge).verge=q;
     f.skirt=[...verge,side(-b,2.22),side(0,3.19),side(b,2.22)];
     for(let j of signs){
       pen(null,'角'+q+j,'落笔立墙角','bone',.084,.91,5+r(),[side(b*j,2.228),side(b*j,0)]).adjacent=[mul(X,q),mul(Z,j)];

       pen(f,'斜檐复'+q+j,'山墙侧锋见厚度','dry',.185,.9,16+r(),rake(q*ax,j,-.092));
       pen(f,'檐底'+q+j,'斜角接住屋檐','wash',1.31,.93,15+r(),rake(q*ax,j,-.065),unit([-.45*q,-.19,-j*.37])).soffit=true
     }
     line('檐下','屋架下留一层暗墨','wash',1.38,.41,14,[[-b,2.41],[b,2.33]],Y);
     line('底','折笔收墙脚','bone',.082,.83,7.6,[[-b,.01],[b,.01]]);
     line('基','墙脚散墨','dry',.31,.62,19,[[-b,.1],[b,.12]],Y);
     for(let i=0;i<4;i++){
       let z=-1+i*.67;
       line('染'+i,'留出迎光白墙','wash',1.64,.25+r()*.14,17+i,[[z,3.21-.69*Math.abs(z)],[z+.08,.04]],Z);
     }
     line('束','分开山墙与屋架','dry',.09,.61,24,[[-b,1.91],[b,1.91]]);
     line('通风','山墙小窗','bone',.06,.86,26,[[-.31,1.98],[-.31,2.35],[.3,2.35],[.3,1.98],[-.31,1.98]]);
     line('洞','侧锋点窗','beam',.53,.89,27,[[-.31,2.17],[.31,2.17]],Y);
     for(let i=0;i<17;i++){
       let z=(r()-.5)*2.5, y=r()*1.4;
       line('枯痕'+i,'墙下苔迹','dry',.045+r()*.29,.15+r()*.34,34+r()*45,[[z,.05],[z+.06,y+.13]],Z)
     }
   }
 }
 return plan({pens,faces,cube},seed)
}
// Pick a reproducible gesture and order before observing any camera movement.
function plan(m,seed){
 for(const p of m.pens){
   const r=rng(hash(p.id+':'+seed));
   p.length=p.path.slice(1).reduce((v,b,i)=>v+norm(sub(b,p.path[i])),0);
   p.key=hash(seed+'|'+p.id);p.base=p.kind;
   if(!p.level)continue;
   let best=-1e8;
   for(let i=0;i<24;i++){
     let k=p.base;
     if(r()<.28) k=({dry:'beam',fine:'bone',beam:'dry',bone:'fine',wash:'wash'})[k];
     const w=(.74+.62*r()),a=.80+.28*r(),grain={fine:.15,beam:.32,bone:.18,dry:.85,wash:.09};
     const density={fine:.69,beam:.95,bone:.8,dry:.57,wash:.51};
     const score=-Math.abs(density[k]*a*w-density[p.base])-.28*Math.abs(grain[k]-grain[p.base])
            -.36*Math.max(0,p.width*w/(p.length+.001)-.54)+.37*r();
     if(score>best){best=score;p.kind=k;p.w=w;p.a=a}
   }
   p.width*=p.w;p.opacity=sat(p.opacity*p.a);p.priority+=r()*Math.min(8,p.priority*.18)
 }
 m.pens.sort((a,b)=>a.priority-b.priority);
 return m
}
