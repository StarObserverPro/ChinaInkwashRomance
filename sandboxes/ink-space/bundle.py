"""Bundle the demo as an offline HTML file. Run with Python 3, no dependencies."""

from pathlib import Path
import re
import sys


def bundle(flow=False):
    folder = Path(__file__).resolve().parent
    template = (folder / ("flow.html" if flow else "index.html")).read_text(encoding="utf-8")
    files = re.findall(r'<script src="([a-z]+\.js)"></script>', template)
    assert files and files[-1] == ("flow.js" if flow else "app.js")
    scripts = "\n".join((folder / name).read_text(encoding="utf-8") for name in files)
    includes = "\n".join(f'<script src="{name}"></script>' for name in files)
    assert includes in template and "</script>" not in scripts
    output = folder / ".build" / ("Ink-Flow.html" if flow else "Ink-House.html")
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace(includes, f"<script>\n{scripts}\n</script>"), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(bundle("--flow" in sys.argv))
