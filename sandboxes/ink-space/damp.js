// Make one dry-down of a transparent, single-colour ink patch in object space.
// Keep 1.5 radii of blank paper around it. The camera only mixes cached prints.
const Damp=(()=>{
 function spread(sourceCanvas,radiusPx,seed=13){
   const {width:w,height:h}=sourceCanvas,out=document.createElement('canvas');
   out.width=w;out.height=h;
   if(!w||!h)return out;
   const ctx=out.getContext('2d');
   if(!(radiusPx>0)){ctx.drawImage(sourceCanvas,0,0);return out}
   const pix=sourceCanvas.getContext('2d').getImageData(0,0,w,h),a=pix.data;
   const pitch=Math.max(1,Math.round(radiusPx/4)),nx=Math.ceil(w/pitch)+2;
   const ny=Math.ceil(h/pitch)+2,field=()=>new Float32Array(nx*ny);
   const wet=field(),ink=field(),early=field(),dw=field(),di=field(),wick=field(),grain=field();
   let state=seed|0;
   const noise=()=>((state=Math.imul(state,1664525)+1013904223)>>>0)/4294967296-.5;
   let r=0,g=0,b=0,total=0;
   for(let y=0;y<h;y++){
     const row=(1+Math.floor(y/pitch))*nx+1;
     for(let x=0;x<w;x++){
       const i=(x+y*w)*4,f=a[i+3]/255;
       if(!f)continue;
       ink[row+Math.floor(x/pitch)]+=f;
       total+=f;r+=a[i]*f;g+=a[i+1]*f;b+=a[i+2]*f
     }
   }
   if(!total)return out;
   r/=total;g/=total;b/=total;
   for(let j=0;j<ink.length;j++){
     ink[j]/=pitch*pitch;wet[j]=Math.sqrt(ink[j]);
     wick[j]=1+.9*noise();grain[j]=noise()
   }
   // Symmetric water flux with a finite wetting front. Pigment rides the
   // advancing film and concentrates near the margin as the film thins.
   function exchange(i,j,k){
     let u=wet[i],v=wet[j];
     if(u+v<.0001)return;
     if(v>u){const t=i;i=j;j=t;const z=u;u=v;v=z}
     const water=(u-v)*k*(wick[i]+wick[j])*Math.min(1,.035+3*(u+v));
     const dye=ink[i]*Math.min(.245,2.08*water/u);
     dw[i]-=water;dw[j]+=water;di[i]-=dye;di[j]+=dye
   }
   const steps=Math.max(1,Math.round(1.12*(radiusPx/pitch)**2));
   for(let t=0;t<steps;t++){
     for(let y=1;y<ny-1;y++)for(let i=y*nx+1;i<(y+1)*nx-1;i++){
       exchange(i,i+1,.084);exchange(i,i+nx,.068)
     }
     for(let j=0;j<ink.length;j++){
       wet[j]+=dw[j];ink[j]+=di[j];dw[j]=di[j]=0
     }
     if(t===Math.min(1,steps-1))early.set(ink)
   }
   function sample(grid,x,y){
     const u=x|0,v=y|0,i=u+nx*v,dx=x-u,dy=y-v;
     return (grid[i]*(1-dx)+grid[i+1]*dx)*(1-dy)+
       (grid[i+nx]*(1-dx)+grid[i+nx+1]*dx)*dy
   }
   // Avoid full-resolution reads outside the damp footprint.
   const active=new Uint8Array(nx*ny);
   for(let i=0;i<ink.length;i++)if(ink[i]||early[i]){
     for(let j=i-nx;j<=i+nx;j+=nx)active[j-1]=active[j]=active[j+1]=1
   }
   // Three drying times. Some pigment stays in the original fibres, some
   // settles in the first two ticks, the rest follows the receding margin.
   for(let y=0;y<h;y++){
     const v=(y+.5)/pitch+.5,row=(1+Math.floor(y/pitch))*nx+1;
     let fibre=0;
     for(let x=0;x<w;x++){
       if(!active[row+Math.floor(x/pitch)])continue;
       const i=(x+y*w)*4,u=(x+.5)/pitch+.5;
       const tooth=noise(),dx=.56*sample(grain,u,v)+.16*tooth;
       fibre=.79*fibre+.21*noise();
       const dy=.52*(sample(wick,u,v)-1)+.29*fibre;
       const fixed=.06*a[i+3];
       const loose=(88*sample(early,u+dx*.45,v+dy*.5)+151*sample(ink,u+dx,v+dy))*(1+.16*tooth+.28*fibre);
       const amount=fixed+loose;
       if(!amount)continue;
       a[i]=(fixed*a[i]+loose*r)/amount;a[i+1]=(fixed*a[i+1]+loose*g)/amount;
       a[i+2]=(fixed*a[i+2]+loose*b)/amount;a[i+3]=amount
     }
   }
   ctx.putImageData(pix,0,0);
   return out
 }
 return {spread}
})();
