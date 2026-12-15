"""Read-only paired tests on the offline Reserve study. Requires Playwright."""
import argparse
import base64
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

PROBE = """() => {
  const {resources:r,player:p} = Reserve.state;
  // Render every pending addition before taking the terminal frame.
  let pending = 0;
  for (let i=0; i<=Passage.live.length; i++) {
    pending = p.draw(1,2,true).waiting;
    if (!pending) break;
  }
  if (pending) throw Error('unfinished frame');
  const png = c => c.toDataURL().split(',')[1];
  const frame = png(document.getElementById('view'));
  const mean = a => a.reduce((x,y)=>x+y,0)/a.length;
  const shoulder = [2,1].map(index => {
    const src=r.photos[index][3], c=surf(src.width,src.height), q=c.width/88;
    const ctx = c.getContext('2d');ctx.drawImage(src,0,0);
    if (q!==4) throw Error('unexpected scale');
    const d = ctx.getImageData(39*q,36*q,20*q,23*q).data;
    const a = Array.from(d.filter((_,i)=>i%4===3),v=>v/255).sort((x,y)=>x-y);
    return {mean:mean(a),dark:mean(a.map(v=>+(v>=.8))),p99:a[Math.ceil(.99*a.length)-1]};
  });
  const source = Ferry.boat[1].marks[0];
  if (source.key!==420004) throw Error('hat mark changed');
  const trials=[];
  for (const control of [.1,.9]){
    const mark={...source,gesture:{...source.gesture,pace:1,fling:0,control}};
    const runs=[.72,1.42].map(speed=>Array.from({length:24},(_,i)=>
      Wash.stroke(mark,i+1,{speed}).steps));
    const pose = a=>JSON.stringify(a.map(b=>b.map(({x,y,z,roll})=>[x,y,z,roll])));
    if (pose(runs[0])!==pose(runs[1])) throw Error('transport affected motion');
    for (let i=0;i<2;i++){
      const run=runs[i],ends=run.map(a=>a.at(-1));
      const mx=mean(ends.map(s=>s.x)),my=mean(ends.map(s=>s.y));
      const rms=Math.sqrt(mean(ends.map(s=>(s.x-mx)**2+(s.y-my)**2)));
      trials.push({control,speed:[.72,1.42][i],rms,bridge:mean(run.flat().map(s=>s.connected))});
    }
  }
  return {frame,shoulder,trials,prepaint:Passage.base,additions:Passage.live.length};
}"""


def probe(source, folder, chromium=None):
    folder.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium)
        page = browser.new_page()
        page.goto(source.resolve().as_uri())
        page.wait_for_function("Reserve.state.ready", timeout=120000)
        data = page.evaluate(PROBE)
        browser.close()
    (folder / "ferry.png").write_bytes(base64.b64decode(data.pop("frame")))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    print(json.dumps(probe(args.html, args.folder, args.chromium), indent=2))
