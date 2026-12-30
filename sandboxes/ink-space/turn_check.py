"""Exercise the moving seam, stroke caches, reversible path and controls."""
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

from turn_bake import freeze


def verify(page, source=None):
    failures = []
    page.on('pageerror', lambda e: failures.append(str(e)))
    path = source.resolve() if source else freeze(page)
    page.goto(path.as_uri())
    page.evaluate('Turn.ready')
    check = page.evaluate("""()=>{
      const t=Turn.scene,c=surf(720,400),p=c.getContext('2d',{willReadFrequently:true});
      function pixels(u,mode=2,lens=0,strength=1,wet=1){
        t.render(c,u,mode,lens,strength,wet);
        return p.getImageData(0,0,c.width,c.height).data
      }
      function digest(a){
        let h=5381;
        for(let i=0;i<a.length;i+=4)h=(Math.imul(h,33)^a[i])|0;
        return h
      }
      const wet=pixels(.45),dry=pixels(.45,2,0,1,0);
      let changed=0,far=0;
      for(let i=0;i<wet.length;i+=4)if(Math.abs(wet[i]-dry[i])>2){
        changed++;if(i<4*c.width*80)far++
      }
      let gap=0,slip=0,peak=0,growth=0,solves=0,prev=-1,monotone=true;
      const list=Object.values(t.sets).flat(),points=list.map(x=>x.points);
      const write=Hand.write,spread=Damp.spread;
      Hand.write=(...a)=>{solves++;return write(...a)};
      Damp.spread=(...a)=>{solves++;return spread(...a)};
      const forward=[],backward=[];
      try{
        for(let j=0;j<=80;j++){
          const u=j/80,a=t.view(u),r=t.render(c,u);
          for(const q of BoatHull.round(BoatHull.front)){
            const [x,y]=a.proj(q),[v,w]=a.roof(q);
            gap=Math.max(gap,Math.hypot(x-v,y-w))
          }
          const shaft=t.sets.man.filter(x=>x.m.pole).flatMap(x=>x.m.xyz).map(a.torso);
          const [x,y]=shaft[0],[v,w]=r.tip;
          for(const [i,k] of shaft)
            slip=Math.max(slip,Math.abs((i-x)*(w-y)-(k-y)*(v-x))/Math.hypot(w-y,v-x));
          if(r.span<prev||!Number.isFinite(r.span))monotone=false;
          prev=r.span;peak=Math.max(peak,r.active.length);growth=r.done.length;
          if(j%10===0)forward.push(digest(p.getImageData(0,0,c.width,c.height).data))
        }
        for(let j=80;j>=0;j-=10)backward.push(digest(pixels(j/80)));
      }finally{
        Hand.write=write;Damp.spread=spread
      }
      const modes=new Set([0,1,2].map(i=>digest(pixels(1,i))));
      const a=t.render(c,.43,2,0),b=t.render(c,.43,2,1);
      const sameZoom=a.active.join()===b.active.join()&&a.done.join()===b.done.join();
      return {gap,slip,peak,growth,solves,changed,far,monotone,span:prev,
        reversible:forward.join()===backward.reverse().join()&&new Set(forward).size===9,
        modes:modes.size,sameZoom,retained:list.every((a,i)=>a.points===points[i]),
        strokes:list.length,spread:t.events.filter(m=>m.turnOut).length}
    }""")
    print(json.dumps(check, indent=2), flush=True)
    assert check['gap'] < 1e-7 and check['slip'] < 1e-7
    assert check['changed'] > 90 and check['far'] == 0
    assert check['monotone'] and check['span'] > 34
    assert check['solves'] == 0 and check['retained'] and check['reversible']
    assert check['modes'] == 3 and check['sameZoom']
    assert 0 < check['peak'] <= 3 and check['growth'] == 8
    page.set_viewport_size({'width': 390, 'height': 844})
    for j in [0, 1, 2]:
        page.locator(f'[data-mode="{j}"]').click()
        page.wait_for_function(f'Turn.mode==={j}')
    page.locator('#lens').click()
    page.locator('#wet').uncheck()
    page.locator('#memory').press('Home')
    page.locator('[data-u="1"]').click()
    page.wait_for_function('Turn.last.delay===0&&Turn.u===1&&Turn.lens===1')
    page.locator('#slow').click()
    page.wait_for_function('Turn.u>0&&Turn.u<.25')
    page.locator('#slow').click()
    page.locator('#run').click()
    page.wait_for_function('Turn.u>0&&Turn.u<.2')
    page.locator('#run').click()
    page.locator('#path').press('End')
    page.wait_for_function('Turn.u===1&&Turn.last.done.length===8')
    assert page.evaluate('document.documentElement.scrollWidth<=390')
    assert not failures, failures


if __name__ == '__main__':
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        try:
            verify(browser.new_page(), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
        finally:
            browser.close()
