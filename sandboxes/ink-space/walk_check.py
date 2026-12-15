"""Offline route checks. Run python walk_check.py [path/to/chromium]."""
import json
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def verify(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(bundle(walk=True).as_uri())
    page.wait_for_function("Walk.state.ready", timeout=90000)
    result = page.evaluate("""() => {
      const {resources:r,player:p}=Walk.state,c=document.getElementById('view');
      const all=Object.values(Journey.tiers[3].groups).flatMap(g=>g.flatMap(x=>x.marks));
      const answer={valid:all.every(m=>m.path.flat().every(Number.isFinite)&&Hand.plan(m).drive.length>0),
        keys:new Set(all.map(m=>m.key)).size,ms:r.ms,bytes:r.bytes,prepared:r.made};
      answer.budgets=Journey.tiers.map(x=>[x.limit,x.total,x.shore,x.counts.boat]);
      answer.shared=r.plates[4].boat===r.plates[3].boat&&r.plates[4].bank===r.plates[1].bank;
      answer.off=p.draw(1,3,false);
      // A synchronous read in this benchmark forces the browser to resolve
      // pending drawing commands. Include it in the reported timings.
      function lap(reverse,k=3,extend=true){
        const times=[],made=[],fingerprints=[];
        for(let i=0;i<=336;i++){
          const t=reverse?336-i:i,start=performance.now(),s=p.draw(t/336,k,extend);
          const ctx=c.getContext('2d');
          ctx.getImageData(c.width/2,c.height/2,1,1);
          times.push(performance.now()-start);made.push(s.added);
          if(t%48===0){
            const bits=ctx.getImageData(0,0,c.width,c.height).data;
            let h=0;
            for(let j=0;j<bits.length;j+=4)h=Math.imul(h^bits[j],16777619);
            fingerprints.push(h)
          }
        }
        times.sort((a,b)=>a-b);
        return {total:made.reduce((a,b)=>a+b),peak:Math.max(...made),
          p50:times[168],p95:times[320],p99:times[333],max:times.at(-1),fingerprints}
      }
      answer.trip=lap(false);answer.back=lap(true);
      answer.final=p.draw(1,3);answer.stats=p.stats;
      answer.compare=[];
      for(const k of [1,3,3,1]){
        const {total,p50,p95,p99}=lap(false,k,true);
        answer.compare.push({tier:k,total,p50,p95,p99})
      }
      const q=Journey.player(surf(450,250),r),events=[];
      for(let i=0;i<10;i++)events.push(q.draw(1,4));
      answer.seek=events.map(e=>[e.added,e.shown]);
      const m=Journey.tiers[3].groups.live[0].marks[0],tr=Wash.stroke(m);
      const [x,y,w,h]=Nib.bounds(tr);
      const frames=Nib.sequence(m.opacity,tr,w,h,1,x,y,8);
      answer.exact=frames.every((pic,i)=>{
        const a=Nib.print(m.opacity,tr,w,h,1,(i+1)/8,x,y);
        const out=pic.getContext('2d').getImageData(0,0,w,h).data;
        return a.every((v,j)=>v===out[j*4+3])
      });
      return answer
    }""")
    print(json.dumps(result, indent=2))
    assert result['valid'] and result['exact'] and result['shared']
    assert result['keys'] == 715 and result['prepared'] == 706
    assert all(0 < s <= n <= m for m, n, s, _ in result['budgets'])
    assert result['budgets'][4] == [360, 347, 209, 107]
    assert result['off']['added'] == result['off']['shown'] == 0
    assert result['trip']['total'] == 9 and result['trip']['peak'] == 1
    assert result['back']['total'] == 0
    assert all(d['total']==0 for d in result['compare'])
    assert result['trip']['fingerprints'] == result['back']['fingerprints'][::-1]
    assert len(set(result['trip']['fingerprints'])) == 8
    assert result['final']['show'] == ['far', 'bank', 'boat', 'rush']
    assert result['seek'] == [[1, i] for i in range(1, 10)] + [[0, 9]]
    page.set_viewport_size({'width': 390, 'height': 844})
    page.locator('[data-k="4"]').click()
    page.locator('[data-t="1"]').click()
    page.wait_for_function("Walk.state.last.shown===9 && Walk.state.t===1")
    page.locator('#extend').uncheck()
    page.wait_for_function("Walk.state.last.shown===0")
    assert page.evaluate("document.documentElement.scrollWidth<=390")
    assert '338' in page.locator('#ledger').inner_text()
    page.locator('#play').click()
    page.wait_for_function("Walk.state.t>0 && Walk.state.t<1")
    page.locator('#play').click()
    assert not page.evaluate("Walk.state.playing")
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=sys.argv[1] if len(sys.argv)>1 else None)
        try:
            verify(browser.new_page(viewport={'width': 1160, 'height': 900}))
        finally:
            browser.close()
