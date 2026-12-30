"""Exercise the offline reach, both ends of the arch and reversible seeking."""
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

from reach_bake import freeze


def verify(page, source=None):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    path = source.resolve() if source else freeze(page)
    page.goto(path.as_uri())
    page.evaluate("Reach.ready")
    report = page.evaluate("""()=>{
      const canvas=surf(900,500),ctx=canvas.getContext('2d',{willReadFrequently:true});
      let solves=0;
      const write=Hand.write,spread=Damp.spread;
      Hand.write=(...args)=>{solves++;return write(...args)};
      Damp.spread=(...args)=>{solves++;return spread(...args)};
      function frame(u,mode='empty',quick=false){
        Reach.scene.render(canvas,u,mode,quick);
        return ctx.getImageData(0,0,900,500).data
      }
      function diff(a,b,from=0,to=500){
        let count=0;
        for(let i=from*3600;i<to*3600;i+=4)
          if(Math.abs(a[i]-b[i])>3)count++;
        return count
      }
      function patch(a,x,y){
        let total=0;
        for(let j=-3;j<=3;j++)
          for(let i=-3;i<=3;i++)total+=a[4*((j+y)*900+x+i)];
        return Math.round(total/49)
      }
      try{
        const left=frame(0),on=frame(.52,'view'),off=frame(.52);
        frame(.6,'view',true);
        const right=frame(1);
        frame(.24,'old');
        const again=frame(.52,'view'),last=frame(0);
        return {
          leftArch:[patch(left,284,235),patch(left,403,235)],
          rightArch:[patch(right,206,237),patch(right,332,237)],
          changed:diff(on,off),aboveBoat:diff(on,off,0,209),
          foot:diff(left,right,277,500),replay:diff(on,again)+diff(left,last),
          solves
        }
      }finally{ Hand.write=write;Damp.spread=spread }
    }""")
    print(json.dumps(report), flush=True)
    assert report['leftArch'][0] + 38 < report['leftArch'][1]
    assert report['rightArch'][1] + 38 < report['rightArch'][0]
    assert report['aboveBoat'] == report['replay'] == report['solves'] == 0
    assert report['changed'] > 3500 and report['foot'] > 15000
    page.set_viewport_size({'width': 390, 'height': 736})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator('[data-mode=empty]').click()
    page.locator('[data-stop="1"]').click()
    page.wait_for_function("Reach.mode==='empty' && Reach.u===1 && document.getElementById('play').textContent==='沿岸返回'")
    page.locator('#play').click()
    page.wait_for_function("Reach.u < .996")
    page.locator('#play').click()
    page.locator('[data-mode=old]').click()
    page.wait_for_function("document.querySelector('[data-mode=old]').getAttribute('aria-pressed')==='true'")
    page.locator('[data-mode=view]').click()
    page.locator('[data-stop="0"]').click()
    rect = page.locator('#view').bounding_box()
    page.mouse.move(rect['x']+16, rect['y']+40)
    page.mouse.down()
    page.mouse.move(rect['x']+rect['width']*.55, rect['y']+40, steps=3)
    page.mouse.up()
    page.wait_for_function("Reach.u>.5 && Reach.u<.8 && document.getElementById('view').width===1620")
    assert not errors, errors
    print("Offline controls, drag and mobile width OK")


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        try:
            verify(browser.new_page(), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
        finally:
            browser.close()
