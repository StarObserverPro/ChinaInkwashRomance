const Pond=(()=>{
 function init(bg){
   const gust=Gust.make(bg),bird=Egret.make(),[x,y]=Egret.hit;
   const silhouette=surf(600,520),d=silhouette.getContext('2d');
   const echo=surf(600,150),g=echo.getContext('2d');
   const splashSeed=rng(210);
   const drops=Array.from({length:9},(_,i)=>[(i%2?1:-1)*(24+61*splashSeed()),28+114*splashSeed(),.51+.7*splashSeed(),.044*splashSeed()]);
   let previous=-1;
   function reflection(k,near){
     const stamp=k+(near?12:0);
     if(previous===stamp)return;
     d.setTransform(2,0,0,2,-432,-440);d.clearRect(216,220,300,260);
     bird.show(d,k,near);
     g.clearRect(0,0,600,150);
     const r=rng(18);
     for(let i=0;i<149;){
       const h=Math.min(149-i,.68+r()*4.1);
       g.globalAlpha=(.17+.29*r())*(1-i/150);
       g.drawImage(silhouette,0,416-(i+h)*2,600,h*2,(r()-.5)*(6+.24*i),i,600,h);
       i+=h+.71*r()
     }
     previous=stamp
   }
   function arc(c,X,Y,w,h,t0,len,alpha,width,color){
     c.save();c.translate(X,Y);c.strokeStyle=color;c.lineCap='round';
     for(let i=0;i<5;i++){
       let a=t0+len*i/5,b=a+len/5;
       c.globalAlpha=sat(alpha*(.5+.44*sin(PI*(i+.4)/5)));
       c.beginPath();c.lineWidth=width*(.46+.6*sin((i+.45)*PI/5));c.ellipse(0,0,w,h,-.027,a,b);c.stroke()
     }
     c.restore()
   }
   function ring(c,X,Y,age,size,intensity){
     const life=age/2.75;
     if(life<=0||life>=1)return;
     const radius=2+size*(1-(1-life)**2.1),a=Math.pow(1-life,1.11)*intensity;
     arc(c,X,Y,radius*1.03,radius*.177,.26,2.62,a,1.37,'#223d3a');
     arc(c,X,Y,radius,radius*.18,3,2.77,a*.88,1.1,'#2f4c43');
     arc(c,X,Y+.94,radius*.91,radius*.183,1.67,1.6,a,1.51,'#fffef7')
   }
   function splash(c,t){
     if(t<0||t>3.33)return;
     ring(c,x,y,t+.013,81,.85);ring(c,x+1,y,t-.138,60,.65);ring(c,x-1,y,t-.38,43,.47);
     for(const [vx,vy,w,delay] of drops){
       const z=t-delay,land=vy/292;
       if(z<0)continue;
       if(z>land){ring(c,x+land*vx,y+land*vx*.057,(z-land)*3,11,.39);continue}
       c.save();c.translate(x+z*vx,y-z*(vy-292*z));c.rotate(Math.atan2(-vy+584*z,vx));
       c.beginPath();c.ellipse(0,0,w*2.16,w*.63,0,0,PI*2);c.fillStyle='rgba(40,65,60,.69)';c.fill();c.restore()
     }
   }
   function render(canvas,q){
     let c=canvas.getContext('2d',{alpha:false}),scale=canvas.width/900,z=1+.62*q.zoom;
     c.setTransform(scale,0,0,scale,0,0);c.fillStyle='#f9f6eb';c.fillRect(0,0,900,500);
     c.translate(450,250);c.scale(z,z);c.translate(-450+55*q.zoom,-250-80*q.zoom);
     c.drawImage(bg,0,0,900,500);
     const [willow,reed,water]=q.d.pose;
     gust.reflection(c,water);
     reflection(q.k,q.near);
     c.drawImage(echo,216,428,300,75);
     for(const [X,Y] of [[294,424],[318,427]]){
       arc(c,X,Y,15,2.1,.3,3.54,.52,.83,'#314944');
       arc(c,X,Y,9,1.32,3.8,3.09,.7,1.22,'#2f403c')
     }
     for(const t of q.fish){
       ring(c,x+6,y-1,t*1.32,35,.54);ring(c,x+5,y-1,t*1.32-.28,19,.5)
     }
     bird.show(c,q.k,q.near);
     for(const t of q.splashes)splash(c,t);
     gust.draw(c,willow,reed)
   }
   return {render,bird,metric:WindPlan.calibrate(WindPlan.measure(bg,gust))}
 }
 return {init}
})();
