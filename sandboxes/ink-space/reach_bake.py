"""Freeze one set of painted sheets in the offline reach study."""
import json
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def freeze(page):
    path = bundle(reach=True)
    page.goto(path.as_uri())
    page.evaluate("Reach.ready")
    data = page.evaluate("""Object.fromEntries(Object.entries(Reach.plates)
                            .map(([k,v])=>[k,v.toDataURL()]))""")
    marker = '<script type="application/json" id="assets">'
    packed = json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    raw = path.read_text(encoding='utf-8')
    assert raw.count(marker+'null') == 1 and '</script>' not in packed
    path.write_text(raw.replace(marker+'null', marker+packed), encoding='utf-8')
    return path


if __name__ == '__main__':
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        try:
            print(freeze(browser.new_page()))
        finally:
            browser.close()
