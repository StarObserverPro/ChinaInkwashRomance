"""Bundle the demo as an offline HTML file. Run with Python 3, no dependencies."""

from pathlib import Path
import re
import sys


def bundle(flow=False, *, intent=False, walk=False, reserve=False, carry=False, turn=False, reach=False, wind=False):
    folder = Path(__file__).resolve().parent
    if sum((flow, intent, walk, reserve, carry, turn, reach, wind)) > 1:
        raise ValueError("Choose one of --wind, --reach, --turn, --carry, --reserve, --walk, --flow, --intent.")
    name, entry, title = {
        "house": ("index", "app", "House"),
        "flow": ("flow", "flow", "Flow"),
        "turn": ("turn", "turn", "Turn"),
        "wind": ("wind", "wind", "Wind"),
        "reach": ("reach", "reach", "Reach"),
        "carry": ("carry", "carry", "Carry"),
        "reserve": ("reserve", "reserve", "Reserve"),
        "walk": ("walk", "walk", "Walk"),
        "intent": ("intent", "reader", "Intent"),
    }["wind" if wind else "reach" if reach else "turn" if turn else "carry" if carry else "reserve" if reserve else "walk" if walk else "intent" if intent else "flow" if flow else "house"]
    template = (folder / f"{name}.html").read_text(encoding="utf-8")
    files = re.findall(r'<script src="([a-z]+\.js)"></script>', template)
    assert files and files[-1] == f"{entry}.js"
    scripts = "\n".join((folder / name).read_text(encoding="utf-8") for name in files)
    includes = "\n".join(f'<script src="{name}"></script>' for name in files)
    assert includes in template and "</script>" not in scripts
    output = folder / ".build" / f"Ink-{title}.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace(includes, f"<script>\n{scripts}\n</script>"), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(bundle("--flow" in sys.argv, intent="--intent" in sys.argv, walk="--walk" in sys.argv, reserve="--reserve" in sys.argv, carry="--carry" in sys.argv, turn="--turn" in sys.argv, reach="--reach" in sys.argv, wind="--wind" in sys.argv))
