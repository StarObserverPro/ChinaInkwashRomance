"""Exercise the offline plates, the live brush and the one-variable boat comparison."""
from pathlib import Path
import json
import sys

from playwright.sync_api import sync_playwright

from reserve_bake import freeze


def verify(page, path=None):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    path = path.resolve() if path else freeze(page)
    page.goto(path.as_uri())
    page.wait_for_function("Reserve.state.last", timeout=90000)
    assert page.evaluate("!!document.getElementById('baked')") is False
    result = page.evaluate("""() => {
      const {player:p,resources:r}=Reserve.state,c=document.getElementById('view');
      const ctx=c.getContext('2d');
      const keys=[...Object.entries(r.log).filter(([id])=>id!=='counter')
        .flatMap(([,a])=>a.map(s=>s.key)),...Passage.live.map(e=>e.mark.key),
        ...Journey.tiers[3].groups.bank.flatMap(g=>g.marks.map(m=>m.key))];
      const all=[...Ridge.far,...Ferry.boat,...Ferry.live,...Object.values(Fore).flat()]
        .flatMap(g=>g.marks);
      const views=Passage.views(r);
      function hashImage(){
        const data=ctx.getImageData(0,0,c.width,c.height).data;
        let h=0;
        for(let i=0;i<data.length;i+=4)h=Math.imul(h^data[i],16777619);
        return h
      }
      function walk(reverse){
        let total=0,peak=0,delayed=0;
        const checkpoints=[],times=[],names=new Set();
        for(let j=0;j<=528;j++){
          const t=reverse?528-j:j,start=performance.now(),s=p.draw(t/528,2);
          ctx.getImageData(810,450,1,1);
          times.push(performance.now()-start);total+=s.added;
          peak=Math.max(peak,s.added);delayed+=s.waiting;
          if(s.writing)names.add(s.writing);
          if(t%66===0)checkpoints.push(hashImage())
        }
        times.sort((a,b)=>a-b);
        return {total,peak,delayed,checkpoints,groups:names.size,
          p50:times[264],p95:times[502],max:times.at(-1)}
      }
      const forward=walk(false),back=walk(true);
      const jump=Passage.player(surf(450,250),r);
      const burst=Array.from({length:58},()=>jump.draw(1,2));
      const optional=jump.draw(1,2,false);
      const command={...Ferry.boat[1].marks[0]},g=command.gesture;
      const a=Hand.plan({...command,gesture:{...g,control:.95,pace:.73}});
      const b=Hand.plan({...command,gesture:{...g,control:.04,pace:1.35}});
      return {forward,back,stats:p.stats,
        stable:views[0].bank===views[2].bank&&views[1].far===views[2].far,
        total:Passage.total,shore:Passage.shore,unique:new Set(keys).size,
        valid:all.every(m=>m.path.flat().every(Number.isFinite)&&Hand.plan(m).drive.length>0),
        moves:[a.drive.length,b.drive.length],
        seek:burst.every((s,i)=>s.added<=1&&s.shown===Math.min(i+1,57))&&!optional.shown,
        score:Object.values(r.log).flat().every(s=>s.choices.every(x=>Number.isFinite(x.score))
          &&s.action===s.choices[0].name),metrics:r.metrics,
        differences:r.log.boat.filter((m,i)=>m.action!==r.log.counter[i].action).length,
        finish:r.log.boat.filter(m=>m.role==='finish').every(m=>m.width>=1),
        waits:r.log.boat.filter(m=>m.wait>0).length,
        sameOrder:r.log.boat.every((m,i)=>m.key===r.log.counter[i].key)}
    }""")
    print(json.dumps(result, indent=2))
    assert result['valid'] and result['score'] and result['stable']
    assert result['seek'] and result['finish'] and result['sameOrder']
    assert result['moves'][0] > result['moves'][1]
    assert result['unique'] == result['total'] == 1132 and result['shore'] == 762
    assert result['differences'] > 0 and result['waits'] > 0
    f, b = result['forward'], result['back']
    assert f['total'] == 57 and f['peak'] == 1 and f['delayed'] == b['total'] == 0
    assert f['groups'] == 9
    assert f['checkpoints'] == b['checkpoints'][::-1] and len(set(f['checkpoints'])) == 9
    after, before = result['metrics']
    assert after[2]['room'] > before[2]['room'] and after[2]['dark'] < before[2]['dark']
    page.set_viewport_size({'width': 390, 'height': 844})
    page.locator('[data-t="1"]').click()
    page.wait_for_function("Reserve.state.last.shown===57")
    for i in [0, 1, 2]:
        page.locator(f'[data-k="{i}"]').click()
        page.wait_for_function(f"Reserve.state.last.shown==={9 if i == 0 else 57}")
        page.locator(f'[data-m="{i}"]').click()
    page.locator('#extend').uncheck()
    page.wait_for_function("Reserve.state.last.shown===0")
    page.locator('[data-stage="3"]').click()
    assert page.evaluate("document.documentElement.scrollWidth<=390 && Reserve.state.stage===3")
    assert not errors, errors


if __name__ == '__main__':
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=sys.argv[1] if len(sys.argv)>1 else None)
        try:
            verify(browser.new_page(), Path(sys.argv[2]) if len(sys.argv)>2 else None)
        finally:
            browser.close()
