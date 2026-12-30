"""python wind_check.py [chromium] [path/to/Ink-Wind.html]"""
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

from wind_bake import freeze


def check(page, path):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(path.as_uri())
    page.evaluate("Wind.ready")
    page.wait_for_function("!!Wind.q")
    print(page.evaluate("""()=>{
      const ok=(q,n)=>{if(!q)throw Error(n)};
      const metric=Wind.pond.metric, cfg={focus:'bird',depth:8,seed:19};
      ok(metric.every(m=>m.max>0),'blank ink');
      const starts=p=>p.trace.filter(x=>x.best.g>=0).length;
      const exposed=p=>p.trace.slice(31,37).filter(x=>x.pose.some(v=>v)).length;
      const near=Wind.plan('bird',8),far=Wind.plan('wind',8),short=Wind.plan('wind',1);
      ok(JSON.stringify(near.trace)===JSON.stringify(Acting.film(cfg,metric).trace),'repeat');
      for(const a of [near,far,short,Wind.plan('bird',1)]){
        ok(a.trace.length===72&&a.timing.list.length===9,'sheet length');
        ok(a.read(137/24).k===6&&a.read(138/24).k===7&&a.read(138/24).splashes[0]===0,'contact');
        ok(a.trace.some(t=>t.best.id==='hold')&&starts(a)>0,'live hold and move');
        ok(a.trace.every(x=>x.list.some(m=>m.id==='hold')&&x.list.every(m=>Number.isFinite(m.score))),'options');
        ok(a.trace.every(x=>x.list.every(m=>Math.abs(m.parts.reduce((s,v)=>s+v,0)-m.score)<1e-8)),'explanation');
        const end=a.trace.at(-1).next;
        ok(!end.pose.some(Boolean)&&!end.tail.some(x=>x.length),'unfinished gesture')
      }
      ok(near.read(138/24).near&&!far.read(138/24).near,'scale');
      ok(exposed(near)<exposed(far),'attention');
      ok(far.trace.some((q,i)=>q.best.id!==short.trace[i].best.id),'horizon');
      ok(far.trace.some(q=>q.list.some(x=>x.risk>.001)),'no uncertainty');
      ok(short.trace.every(q=>q.trials===1)&&far.trace.every(q=>q.trials===24),'sample count');
      // Hold camera, seed, weather, policy and start state constant.
      const fixedLens=attention=>{
        let state=WindPlan.idle(),starts=[];
        for(let i=20;i<47;i++){
          const d=WindPlan.choose(state,i,cfg,metric,()=>({zoom:.5,attention}));
          if(d.best.g>=0)starts.push([i+1,d.best.label]);
          state=d.next
        }
        return starts
      };
      const control=[0,.5,1].map(fixedLens);
      ok(control[0].length>control[2].length,'attention at fixed zoom');
      const move=WindPlan.options.find(m=>m.g===0&&m.steps.length===8);
      const state=WindPlan.advance(WindPlan.idle(),move);
      let rejected=false;
      try{WindPlan.advance(state,move)}catch{rejected=true}
      ok(rejected&&WindPlan.advance(state,WindPlan.hold).pose[0]===2,'uninterruptible return');
      let a=surf(900,500),c=a.getContext('2d');
      const foot=(i,near)=>{
        c.clearRect(0,0,900,500);Wind.pond.bird.show(c,i,near);
        return c.getImageData(281,399,47,33).data
      };
      const fixed=foot(0,false);
      ok(fixed.some(v=>v>0),'no feet');
      for(const side of [true,false])for(let i=0;i<12;i++){
        ok(foot(i,side).every((v,j)=>v===fixed[j]),'foot slide')
      }
      const sample=t=>{Wind.pond.render(a,near.read(t));return a.toDataURL()};
      const first=sample(138/24);
      ok(first!==sample(10)&&first===sample(138/24),'seek');
      const p=Acting.player(cfg,metric);
      p.down(0);p.up(.17);
      ok(!p.read(.61).splashes.length&&p.read(.61).state==='rest','abort');
      p.down(1);p.camera(2,.9);
      ok(p.read(4).ready&&p.read(4).near&&!p.read(4).serial,'hold');
      p.camera(4,.4);ok(p.read(4).near,'scale hold');
      p.camera(4,.3);ok(!p.read(4).near,'scale return');
      p.up(4);ok(!p.read(4.06).serial,'early impact');
      const q=p.read(4.09);
      ok(q.k===7&&q.splashes.length===1&&q.serial===1&&!p.down(4.1),'strike');
      ok(p.read(5.2).splashes.length===1&&p.read(7).state==='rest','recovery');
      p.down(7);p.up(8,true);
      ok(p.read(9).serial===1,'cancel');
      const low=Acting.player(cfg,metric),high=Acting.player(cfg,metric);
      for(const game of [low,high])game.down(0);
      for(let i=1;i<360;i++)high.read(i/120);
      for(const game of [low,high])game.up(3);
      for(let i=361;i<480;i++)high.read(i/120);
      ok(JSON.stringify(low.read(4))===JSON.stringify(high.read(4)),'display frequency');
      p.down(9);p.up(10);
      const late=p.read(10.93);
      ok(late.serial===2&&late.splashes.length===1&&Math.abs(late.splashes[0]-(.93-2/24))<1e-6,'skipped display');
      return {control,starts:[starts(near),starts(short),starts(far)],busy:[exposed(near),exposed(far)]}
    }"""))
    page.click("#contact")
    page.wait_for_function("Wind.q.frame===138")
    page.click('[data-mode="wind"]')
    page.wait_for_function("Wind.q.frame===138&&!Wind.q.near")
    page.click('[data-depth="1"]')
    page.wait_for_function("Wind.q.d.trials===1")
    page.click("#next")
    page.wait_for_function("Wind.seed===20&&Wind.q.frame===138")
    page.click("#more summary")
    page.click("#prev")
    page.wait_for_function("Wind.q.frame<138&&Wind.q.d.best.g>=0")
    assert "交代风势" in page.inner_text("#why")
    page.click("#after")
    page.wait_for_function("Wind.q.frame>=138")
    for width in [390, 320]:
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.click('[data-mode="play"]')
    page.keyboard.down("Space")
    page.wait_for_function("Wind.q.ready")
    page.keyboard.up("Space")
    page.wait_for_function("Wind.q.serial===1")
    assert page.evaluate("Wind.q.splashes.length===1&&Wind.q.d.trials===24")
    page.click('[data-mode="bird"]')
    page.wait_for_function("Wind.q.frame===0")
    assert not errors, errors
    print("OK: timing, focus, replay, touch layout, live controls")


if __name__ == "__main__":
    with sync_playwright() as playwright:
        b = playwright.chromium.launch(executable_path=sys.argv[1] if len(sys.argv)>1 else None)
        try:
            t = b.new_page(reduced_motion="reduce")
            check(t, Path(sys.argv[2]).resolve() if len(sys.argv)>2 else freeze(t))
        finally:
            b.close()
