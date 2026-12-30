"""Offline regression checks. python flow_check.py [path/to/chromium]"""

import json
from math import isclose
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def ledger(d):
    assert isclose(d["total"], d["visible"], rel_tol=1e-6, abs_tol=1e-7)
    assert isclose(d["added"], d["accounted"], rel_tol=1e-6, abs_tol=1e-7)
    assert min(d.values()) >= 0


def ready(page, focus, limit):
    page.wait_for_function("() => !Flow.state.working", timeout=90000)
    data = page.evaluate("Flow.state.results.map(({frames,water,...r})=>r)")
    assert len(data) == 3
    paths = []
    for i, a in enumerate(data):
        ledger(a["stats"])
        assert a["style"] == i and a["focus"] == focus and a["budget"] == limit
        assert 0 < a["pens"] <= limit and a["log"][-1]["best"]["id"] == "stop"
        moves = a["log"][:-1]
        pens = [d["pens"] for d in moves]
        assert pens == sorted(set(pens)) and pens[-1] == a["pens"]
        assert all(d["before"] == e["after"] for d, e in zip(moves[1:], moves))
        path = [("+" if m["best"]["pause"] else "") + m["best"]["id"] for m in moves]
        assert len(set(s.lstrip("+") for s in path)) == len(path)
        print(focus, limit, i, a["pens"], round(a["score"], 3), *path, a["reason"])
        paths.append(path)
    return data, paths


def check(page):
    page.goto(bundle(flow=True).as_uri())
    data, main = ready(page, 0, 27)
    assert data[0]["blocks"] > data[2]["blocks"] and data[0]["lines"] < data[2]["lines"]
    assert data[1]["blocks"] and data[1]["lines"]
    check = page.evaluate("""() => {
      const a=Strategy.run(1,0,27,19);
      return a.frames.at(-1).toDataURL()===Flow.state.results[1].frames.at(-1).toDataURL()
        && JSON.stringify(a.log)===JSON.stringify(Flow.state.results[1].log)
    }""")
    assert check
    page.click("#art1")
    page.click('[data-step="0"]')
    assert page.evaluate("Flow.state.large && Flow.state.step===0")
    page.click("#showWater")
    assert page.evaluate("Flow.state.wet && plate().width===1420")
    page.click("#showWater")
    page.click("#all")
    with page.expect_download() as output:
        page.click("#export")
    assert json.loads(output.value.path().read_text(encoding="utf-8"))["results"] == data
    page.uncheck("#balance")
    _, free = ready(page, 0, 27)
    assert free[1] != main[1] and free[::2] == main[::2]
    page.check("#balance")
    page.click('[data-focus="1"]')
    _, shade = ready(page, 1, 27)
    page.click('[data-focus="2"]')
    _, gap = ready(page, 2, 27)
    assert main != shade and shade != gap
    for limit in (12, 36, 8):
        page.locator("#budget").fill(str(limit))
        ready(page, 2, limit)

    page.set_viewport_size({"width": 390, "height": 844})
    for tab in ("forms", "motion", "layers"):
        page.click(f'[data-tab="{tab}"]')
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        assert page.evaluate("plate().toDataURL().length") > 10000
        if tab == "motion":
            read = "()=>Flow.state.rows.map(d=>[d.gap,d.bridge,d.balance,d.ledger])"
            dry = page.evaluate(read)
            assert page.evaluate("""() => {
                const rows=Flow.state.rows.map(r=>JSON.stringify(r.steps.filter(d=>d.u<.25)));
                return rows[0]===rows[1] && rows[0]===rows[2]
            }""")
            page.click("#compareWet")
            wet = page.evaluate(read)
            for x in dry + wet:
                ledger(x[3])
            assert dry[1][0] > max(wet[1][0], dry[2][0]) + .05
            assert dry[1][1] < dry[2][1] < wet[1][1]
            assert abs(dry[2][2]) < abs(dry[1][2])
            page.click("#resetPen")
            assert page.evaluate(read) == dry
    for i in range(4):
        page.click(f'[data-pair="{i}"]')
        pair = page.evaluate("Flow.state.crosses.map(d=>[d.before,d.ledger])")
        for before, after in pair:
            ledger(before)
            ledger(after)
            if i == 2:
                assert before["total"] == after["total"]
            if i == 3:
                assert before["total"] == 0
        assert pair[1][0]["mobile"] == 0
        assert pair[0][1]["total"] == pair[1][1]["total"]
        assert pair[0][1]["mobile"] > pair[1][1]["mobile"]
    page.click("#prewet")
    page.locator("#delay").fill("76")
    assert page.evaluate("Flow.state.prewet && Flow.state.crosses[0].before.added>0")


if __name__ == "__main__":
    with sync_playwright() as pl:
        browser = pl.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        check(page)
        browser.close()
        assert not errors, errors
        print("PASS")
