"""Optional browser checks for ink-space. Requires Python Playwright and Chromium."""

from pathlib import Path
import json
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def check_studio(page):
    assert page.evaluate("scoreSheet().trials.length") == 96
    comparisons=page.evaluate("""()=>{
      const all=[];
      for(let i=0;i<5;i++){
        const ex=Lessons.sheet(i,0),a=Choose.choices(ex,19);
        const [best,shape,chord,cap]=a.options;
        if(a.pool.length!==96||a.pool.some(c=>!Number.isFinite(c.total)||c.total>best.total))throw Error('ranking');
        if(JSON.stringify(best.p.path)!==JSON.stringify(cap.p.path)||best.p.key!==cap.p.key)throw Error('cap control');
        if((i===2||i===4)&&best.shape<chord.shape+.24)throw Error('lost corner');
        if(i===1&&best.form<cap.form+.18)throw Error('lost tip');
        all.push(a.options.map(q=>[q.shape,q.relation,q.form].map(s=>Math.round(100*s))))
      }
      return all
    }""")
    # Recompute after moving a previous leaf only. The 96 proposals must remain identical.
    shift = page.evaluate("""()=>{
      const out=[];
      for(const seed of [19,36,53]){
        const row=[],sets=[];
        for(const f of [-1,0,1]){
          const study=Choose.choices(Lessons.sheet(0,f),seed);
          const p=study.winner.p;
          row.push(Math.round(p.path[Math.floor(p.path.length/2)][0]));
          sets.push(study.pool.map(q=>JSON.stringify(q.p)).sort().join('|'))
        }
        if(new Set(sets).size!==1||row[2]-row[0]<35)throw Error('neighbor response');
        out.push(row)
      }
      return out
    }""")
    # Re-seating the brush must not change a single command, or reselect
    # a better-fitting trial. A replay recovers the same paper bit for bit.
    freehand = page.evaluate("""()=>{
      const p=scoreSheet().strokes[0],a=Hand.plan(p);
      if ('path' in a || 'anchors' in a) throw Error('subject leaked into execution');
      const ink=Hand.write(a,1),replay=Hand.write(a,1),next=Hand.write(a,2);
      const print=(m,t=1)=>Nib.print(p.opacity,m,760,480,1,t);
      const copy=print(replay),full=print(ink),prior=print(ink,.55),second=print(next);
      if(full.some((v,i)=>v!==copy[i]||v<prior[i]))throw Error('lost deposited ink');
      if(!prior.some(x=>x)||!prior.some((v,i)=>v!==full[i]))throw Error('time prefix');
      const changed=full.reduce((n,x,i)=>n+(Math.abs(x-second[i])>12),0);
      const prefix=Math.floor(.55*ink.N),other=structuredClone(a);
      for(const d of other.drive.slice(prefix)){d.dx*=-1;d.dy*=.1;d.pressure*=.4}
      const edit=Hand.write(other,1);
      if(JSON.stringify(ink.steps.slice(0,prefix))!==JSON.stringify(edit.steps.slice(0,prefix)))
        throw Error('future command altered dried ink');
      $('solo').click();$('again').click();
      const q=scoreSheet();
      if(q.take!==2||!q.solo||JSON.stringify(q.command)!==JSON.stringify(a)||changed<100)
        throw Error('repeat changed plan or produced no different impression');
      $('initial').click();$('solo').click();
      if(JSON.stringify(p)!==JSON.stringify(scoreSheet().strokes[0]))throw Error('take reset');
      return {steps:ink.N,changed}
    }""")
    print(dict(freehand=freehand))
    page.locator('#before').click()
    assert page.evaluate("scoreSheet().strokes.length")==0
    page.locator('[data-option="3"]').click()
    assert page.evaluate("scoreSheet().view")==3
    page.locator('#guide').click()
    page.locator('[data-case="4"]').click()
    assert len(page.evaluate("scoreSheet().strokes[0].path"))==4
    page.locator('[data-scene="scale"]').click()
    states=page.evaluate("""()=>{
       const pull=(paper,distance,focus)=>{
         $('sheetWidth').value=paper;$('sheetWidth').oninput({target:$('sheetWidth')});
         $('distance').value=distance;$('distance').oninput({target:$('distance')});
         document.querySelector('[data-focus="'+focus+'"]').click();
         const q=scoreSheet();return [q.house,q.stone]
       };
       return [pull(250,17,'house'),pull(250,116,'house'),pull(250,116,'rock'),
               pull(167,29,'house'),pull(333,29,'house')]
    }""")
    tiny,house,stone,narrow,wide=states
    assert tiny[0]['lines']<=13 and not tiny[0]['bars'] and not tiny[1]['dry']
    assert tiny[0]['eaveDetail']==0 and house[0]['eaveDetail']>.4
    assert house[0]['widthMM']==stone[0]['widthMM']
    assert house[0]['bars']>stone[0]['bars'] and house[1]['dry']<stone[1]['dry']
    assert narrow[0]['lines']<wide[0]['lines']
    page.locator('[data-dist="17"]').click()
    page.locator('#unscaled').click()
    assert page.evaluate("scoreSheet().house.lines")>tiny[0]['lines']
    page.locator('#reset').click()
    print(dict(study=comparisons,orchid_x=shift,sheet=states))


def verify(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(Path(__file__).with_name("index.html").resolve().as_uri())
    check_studio(page)
    page.locator('[data-scene="house"]').click()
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
    changed = sum((a["width"],a["kind"]) != (b["width"],b["kind"]) for a,b in zip(initial, chosen))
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
      const rerun=dressPaper(scanInk(ref,19,10),19,ref.width,ref.height);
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
    page.locator('[data-scene="house"]').click()
    assert page.evaluate("scoreSheet().strokes.length") == 64
    assert page.evaluate("()=>{app.zoom=.085;paint();return scoreSheet().strokes.length}")<20
    page.locator('#reset').click()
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
