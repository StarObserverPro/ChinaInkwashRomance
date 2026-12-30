"""Pack a single background computed by the existing river renderer."""
import json
import sys

from playwright.sync_api import sync_playwright

from bundle import bundle


def freeze(page):
    path = bundle(wind=True)
    page.goto(path.as_uri())
    page.evaluate("Wind.ready")
    data = page.evaluate("Wind.ground.toDataURL()")
    marker = '<script type="application/json" id="ground">'
    raw = path.read_text(encoding="utf-8")
    assert raw.count(marker+"null") == 1 and data.startswith("data:image/png")
    path.write_text(raw.replace(marker+"null", marker+json.dumps(data)), encoding="utf-8")
    return path


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
        try:
            print(freeze(browser.new_page()))
        finally:
            browser.close()
