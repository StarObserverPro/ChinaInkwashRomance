"""Text-led planning. Run python intent_check.py [path/to/chromium]."""

import json
import math
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def ready(page):
    page.wait_for_function("()=>!Reader.state.busy", timeout=90000)
    result = page.evaluate("Reader.report().results")
    for a in result:
        moves = a["decisions"]
        ledger = a["ledger"]
        assert math.isclose(ledger["total"], ledger["visible"], rel_tol=1e-6)
        assert math.isclose(ledger["added"], ledger["accounted"], rel_tol=1e-6)
        assert [m["number"] for m in moves if m["number"]] == list(range(1, a["pens"] + 1))
        assert a["pens"] <= len(moves) <= a["c"]["budget"]
        for row in moves:
            opts = row["options"]
            assert all(x["value"] >= y["value"] for x, y in zip(opts, opts[1:]))
            if not row["number"]:
                assert row["group"] >= 2 and row["before"] == row["after"]
            if opts[0]["id"] == "pause":
                assert row["before"]["wet"] >= .22
    print(result[0]["c"], [(a["pens"], a["observed"]) for a in result])
    return result


def region(a, key):
    return [d for d in a["decisions"] if d["key"] == key and d["number"]]


def test(page):
    page.goto(bundle(intent=True).as_uri())
    boat, bridge = ready(page)
    assert len(region(boat, "boat")) > len(region(bridge, "boat"))
    assert len(region(boat, "bridge")) < len(region(bridge, "bridge"))
    assert bridge["observed"]["crown"] > boat["observed"]["crown"]
    assert boat["observed"]["boatman"] > bridge["observed"]["boatman"]
    assert all(a["observed"]["opening"] < .09 < a["observed"]["ends"] for a in (boat, bridge))
    assert region(bridge, "bridge")[0]["options"][0]["id"] == "pause"
    # Trial summaries and pixel readouts must be repeatable.
    assert page.evaluate("""() => {
      const a=Reader.state.results[0],b=Intent.run(a.c);
      return JSON.stringify(a.decisions)===JSON.stringify(b.decisions) &&
             a.panels.at(-1).image.toDataURL()===b.panels.at(-1).image.toDataURL()
    }""")
    page.click("#partial")
    assert page.evaluate("Reader.state.partial")
    page.select_option("#choice1", "1")
    page.click("#partial")
    page.click("#art1")
    assert page.locator("#art0").is_hidden()
    page.click("#art1")
    with page.expect_download() as doc:
        page.click("#json")
    exported = json.loads(doc.value.path().read_text(encoding="utf-8"))
    assert exported["results"] == [boat, bridge]
    book = exported["readings"]
    assert all(str(key) in book["sources"] for e in book["table"].values() for key in e["refs"])
    with page.expect_download() as png:
        page.click("#save")
    assert png.value.path().read_bytes().startswith(b"\x89PNG")
    page.click('[data-condition="1"]')
    _, dry = ready(page)
    first = region(dry, "bridge")[0]
    assert first["before"]["wet"] == 0 and first["options"][0]["id"] != "pause"
    assert first["mark"] == region(bridge, "bridge")[0]["mark"]
    page.click("#reset")
    page.click('[data-scene="peak"]')
    peak, seat = ready(page)
    assert len(region(peak, "peak")) > len(region(seat, "peak"))
    for a in (peak, seat):
        o = a["observed"]
        assert o["light"] < o["shade"] and o["window"] < o["sitter"]
        assert all(m["group"] != 2 for m in region(a, "seat"))
    assert seat["observed"]["sitter"] > peak["observed"]["sitter"]
    assert peak["observed"]["trees"] > peak["observed"]["light"] + .2
    page.click('[data-condition="1"]')
    flat, _ = ready(page)
    assert flat["observed"]["shade"] != peak["observed"]["shade"]
    page.click("#reset")
    page.click('[data-economy="1"]')
    terse, _ = ready(page)
    assert len(region(terse, "peak")) < len(region(peak, "peak"))
    # Check unsupported motifs, multiple seeds and compatibility between
    # adjacent feature groups, on both scenes and at both paper sizes.
    assert page.evaluate("""() => {
      let restricted=false, allowed=false;
      for(const [scene,row] of Object.entries(Intent.catalog))
      for(const focus of row.focus)for(const seed of [19,36,53])
      for(const cm of [16,35])for(const budget of [40,85]){
        const plan=Intent.plan({scene,focus,seed,cm,budget,sun:true});
        if(plan.parts.reduce((s,p)=>s+p.pens,0)>budget)return false;
        for(const p of plan.parts){
          if(p.fine && (!p.shape||p.spacing<2.05))return false;
          if(p.key==='seat' && !p.shape)return false;
          if(p.excluded.length)restricted=true;
          if(p.fine)allowed=true
        }
      }
      return restricted && allowed
    }""")
    page.set_viewport_size({"width": 390, "height": 844})
    page.click('[data-region="seat"]')
    page.click("#all")
    assert page.locator(".rule").count() == 12
    assert page.evaluate("document.documentElement.scrollWidth === 390")
    page.locator("#cm").fill("16")
    page.locator("#budget").fill("40")
    page.click('[data-scene="rain"]')
    page.click("#again")
    left, right = ready(page)
    assert left["c"]["seed"] == 36 and right["c"]["budget"] == 40 and left["c"]["cm"] == 16
    assert page.evaluate("document.documentElement.scrollWidth === 390")


if __name__ == "__main__":
    with sync_playwright() as pl:
        browser = pl.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        test(page)
        browser.close()
        assert not errors, errors
        print("PASS")
