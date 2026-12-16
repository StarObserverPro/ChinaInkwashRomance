"""Playwright regression for brush continuity, repeatable ink and the two-up viewer."""
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

from carry_bake import freeze


def verify(page, path=None):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    source = path.resolve() if path else freeze(page)
    page.goto(source.as_uri())
    page.evaluate("Carry.ready")
    page.wait_for_function("!Carry.state.last.waiting")
    report = page.evaluate("""()=>{
      const {data}=Carry.state,canvas=surf(630,350),p=LinePlan.player(canvas,data);
      const c=canvas.getContext('2d',{willReadFrequently:true});
      const digest=()=>{
        const bytes=c.getImageData(0,0,canvas.width,canvas.height).data;
        let h=5381;
        for(let j=0;j<bytes.length;j+=4)h=Math.imul(h,33)^bytes[j];
        return h
      };
      const picks=data.reports.map(({mark,cuts,scores})=>{
        const again=LinePlan.choose(mark);
        const valid=again.cuts.join()===cuts.join()&&scores.length===again.scores.length&&
          again.scores.every((q,k)=>Math.abs(scores[k].cost-q.cost)<1e-6);
        // Report sensitivity, including the hull which has no prescribed split.
        const probe=scores.map(({cuts})=>{
          const parts=LinePlan.split(mark,cuts);
          const xs=Array.from({length:15},(_,i)=>LinePlan.loss(mark,parts,100+i));
          return {cuts,cost:.8*xs.reduce((sum,x)=>sum+x,0)/xs.length+.2*Math.max(...xs)}
        }).sort((a,b)=>a.cost-b.cost);
        const parts=LinePlan.split(mark,cuts);
        const traces=parts.map(m=>Wash.stroke(m,1));
        const grows=traces.every(t=>t.steps.every((s,i)=>s.end>s.start&&
          (!i||s.start===t.steps[i-1].end)&&Number.isFinite(s.x+s.y+s.z+s.v+s.water)));
        const action=data.actions.find(a=>a.key===mark.key);
        return {name:mark.name,valid:valid&&grows&&action.parts===parts.length,
          cuts,other:probe[0].cuts,ticks:action.ticks}
      });
      const f=[],r=[];
      let peak=0,queued=0;
      for(let j=0;j<=360;j++){
        const s=p.draw(j/360,1,true);
        peak=Math.max(peak,s.added);queued+=s.waiting;
        if(j%60===0)f.push(digest())
      }
      const n=p.stats.newMarks;
      for(const z of [1,2.55,5.3,2.55,1])p.draw(1,1,true,z);
      for(let j=360;j>=0;j-=60){p.draw(j/360,1,true);r.push(digest())}
      const repeated=p.stats.newMarks===n&&f.join()===r.reverse().join()&&new Set(f).size===f.length;
      let old;
      do old=p.draw(1,0,true);while(old.waiting);
      const different=digest()!==f.at(-1);
      p.draw(1,1,true);
      return {picks,peak,queued,n,repeated,different,restored:digest()===f.at(-1)}
    }""")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert all(r['valid'] for r in report['picks'])
    by_name = {r['name']: r for r in report['picks']}
    for name in ['披风外沿', '前袖', '下摆']:
        assert by_name[name]['cuts'] == by_name[name]['other'] == []
    assert by_name['脚后内舷']['cuts'] == by_name['脚后内舷']['other'] == [2, 5]
    assert report['peak'] == 1 and report['queued'] == 0
    assert report['repeated'] and report['different'] and report['restored']
    page.set_viewport_size({'width': 390, 'height': 844})
    for k in [0, 1]:
        page.locator(f'[data-mode="{k}"]').click()
        for t in [0, 15, 20, 25]:
            page.locator(f'[data-at="{t}"]').click()
            page.wait_for_function(f"Carry.state.mode==={k}&&Carry.state.pos==={t}&&!Carry.state.last.waiting")
    page.locator('#play').click()
    page.wait_for_function("Carry.state.t<.2")
    page.locator('#play').click()
    for j in range(len(report['picks'])):
        page.locator(f'[data-item="{j}"]').click()
        assert page.evaluate(f"Carry.state.index==={j}&&Carry.state.u===1")
    page.locator('#ghost').uncheck()
    page.locator('#rewind').click()
    page.wait_for_function("Carry.state.u>.01&&Carry.state.u<.9")
    page.locator('#rewind').click()
    page.locator('#progress').press('End')
    assert page.evaluate("document.documentElement.scrollWidth<=390&&Carry.state.u===1")
    assert not errors, errors


if __name__ == '__main__':
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        try:
            verify(browser.new_page(), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
        finally:
            browser.close()
