"""Optional browser checks for ink-space. Requires Python Playwright and Chromium."""

from pathlib import Path
import json
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def verify(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(Path(__file__).with_name("index.html").resolve().as_uri())
    assert page.evaluate("scoreSheet().strokes.length") == 64
    page.locator('[data-n="10"]').click()
    first = page.evaluate("scoreSheet().strokes")
    assert len(first) == 10 and first[-1]["id"] == "前门"
    page.locator('[data-n="64"]').click()
    assert page.evaluate("scoreSheet().strokes.slice(0,10)") == first
    page.locator("#follow").click()
    page.wait_for_function("()=>$('why').innerText.includes('58%')")
    # Move the pin. It must disappear and reappear at the same brush coordinate.
    page.locator("#sample").click(position={"x": 85, "y": 20})
    page.wait_for_function("()=>Math.abs(app.u-.25)<.01")
    cycle = page.evaluate("""()=>{
      const turn=yaw=>{
        app.yaw=yaw;paint();
        return [sheet.toDataURL(),$('lens').toDataURL(),$('why').innerText]
      };
      const a=turn(32), b=turn(180), c=turn(392);
      return [a[0]===c[0], a[1]===c[1], a[1]!==b[1],b[2]]
    }""")
    assert all(cycle[:3]) and "保留" in cycle[3], cycle
    angles = page.evaluate("""()=>{
      let tests=0;
      const box=model("box",19);
      for(const tilt of [5,19,42,63])for(let yaw=0;yaw<360;yaw+=5){
        const view=m=>observe(m,yaw*PI/180,tilt*PI/180).strokes;
        const edges=view(box).filter(item=>!item.p.level);
        if(edges.length!==(yaw%90?9:7))throw Error('box '+yaw+' '+tilt+' '+edges.length);
        for(const item of view(world).slice(0,64)){
          if(item.opacity<.008||item.seen<=0)throw Error("invisible stroke");
          let u=-1;
          for(const run of item.runs)for(const p of run){
            if(!p.every(Number.isFinite)||p[2]<u-1e-7||p[2]>1.00001)throw Error("travel");
            u=p[2]
          }
        }
        tests++
      }
      return tests
    }""")
    hidden = page.evaluate("""()=>{
      const v=observe(world,115*PI/180,19*PI/180);
      const front=v.strokes.find(s=>s.p.id==='檐1');
      return [.58,.83,.95].map(u=>!!markedPoint({...front,t:1},u))
    }""")
    assert hidden == [True, False, True], hidden
    page.locator('[data-scene="box"]').click()
    edges = page.evaluate("scoreSheet().strokes.map(s=>s.id)")
    assert len(edges) == 9 and "横1-1" in edges and "纵1-1" in edges, edges
    page.locator('[data-scene="scan"]').click()
    page.locator('[data-n="64"]').click()
    chosen = page.evaluate("scoreSheet().strokes")
    assert len(chosen) == 64
    page.locator("#proof").click()
    initial = page.evaluate("scoreSheet().strokes")
    assert [p["path"] for p in initial] == [p["path"] for p in chosen]
    changed = sum(a != b for a,b in zip(initial, chosen))
    assert changed
    choices = {"changed_brush":0, "wide":0, "narrow":0, "original":0}
    for a,b in zip(initial, chosen):
        if a["kind"] != b["kind"]:
            choices["changed_brush"] += 1
        elif b["width"] > a["width"]:
            choices["wide"] += 1
        elif b["width"] < a["width"]:
            choices["narrow"] += 1
        else:
            choices["original"] += 1
    info = page.evaluate("""()=>{
      const rerun=scanInk(ref,19,10);
      return [scan.examined, scan.trials, JSON.stringify(rerun.proof)===JSON.stringify(scan.proof.slice(0,10)),
         scanInk(surf(80,80),19).strokes.length]
    }""")
    assert info[2:] == [True, 0], info
    with page.expect_download() as event:
        page.locator("#help").click()
        page.locator("#export").click()
    result = json.loads(event.value.path().read_text(encoding="utf-8"))
    assert result["strokes"] == initial and "data:" not in json.dumps(result)
    page.keyboard.press("Escape")
    image = page.locator("#sheet").screenshot()
    page.locator("#file").set_input_files({"name":"ink.png","mimeType":"image/png","buffer":image})
    page.wait_for_function("()=>app.source&&ref.width===1100&&scan.strokes.length>0")
    page.set_viewport_size({"width":390,"height":844})
    page.goto(bundle().as_uri())
    page.wait_for_function("()=>document.documentElement.scrollWidth===390")
    assert page.evaluate("scoreSheet().strokes.length") == 64
    page.locator('[data-scene="house"]').click()
    page.locator('[data-n="8"]').click()
    page.locator("#play").click()
    page.wait_for_function("()=>!app.playing&&app.progress>=8")
    assert not errors, errors
    print(dict(views=angles, box=edges, scan_candidates=info[0], scan_trials=info[1],
               proof_changes=changed, choices=choices, cycle=cycle[:3]))


if __name__ == "__main__":
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=sys.argv[1] if len(sys.argv)>1 else None)
        try:
            verify(browser.new_page(viewport={"width":1100, "height":740}))
        finally:
            browser.close()
