"""Measure display tones in local copies. No network requests or source edits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image


def measure(path, spec, edge=900, paper_q=98):
    with Image.open(path) as raw:
        if list(raw.size) != spec["size"]:
            raise ValueError(f"{path}: expected {spec['size']}, found {raw.size}")
        x0, y0, x1, y1 = spec["box"]
        src = raw.crop((x0, y0, x1, y1)).convert("RGB")
    w, h = src.size
    scale = edge / max(w, h)
    W, H = round(w * scale), round(h * scale)
    rgb = np.asarray(src.resize((W, H), Image.Resampling.LANCZOS))
    luma = rgb @ np.array([.2126, .7152, .0722])

    def rect(box):
        x, y, u, v = box
        def col(a):
            return max(0, min(W, round((a - x0) * W / w)))

        def row(b):
            return max(0, min(H, round((b - y0) * H / h)))

        return np.s_[row(y):row(v), col(x):col(u)]

    mask = np.ones(luma.shape, dtype=bool)
    for box in spec["exclude"]:
        mask[rect(box)] = False
    paper = float(np.percentile(luma[mask], paper_q))
    if paper <= 0:
        raise ValueError("No usable paper reference")
    d = np.clip(1 - luma / paper, 0, 1)
    d[~mask] = np.nan

    def scores(a):
        a = a[np.isfinite(a)]
        n = max(1, int(np.ceil(len(a) * .01)))
        return {"avg": float(a.mean()), "tail": float(np.partition(a, -n)[-n:].mean()),
                "light": float((a <= .10).mean()),
                **{f"d{k}": float((a >= k/100).mean()) for k in range(30, 81, 5)}}

    return {"paper": paper, "whole": scores(d),
            "regions": {k: scores(d[rect(b)]) for k, b in spec["regions"].items()}}, d


def collect(folder, spec_path, edge=900, paper_q=98):
    data = {}
    for spec in json.loads(spec_path.read_text(encoding="utf-8")):
        path = folder / spec["file"]
        if not path.is_file():
            continue
        digest = sha256(path.read_bytes()).hexdigest()
        result, _ = measure(path, spec, edge, paper_q)
        data[spec["id"]] = {"sha256": digest, "match": digest == spec.get("sha256"), **result}
    if not data:
        raise ValueError("No matching input files")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("tone_refs.json"))
    parser.add_argument("--edge", type=int, default=900, choices=range(100, 4501), metavar="100..4500")
    parser.add_argument("--paper", type=float, default=98)
    args = parser.parse_args()
    print(json.dumps(collect(args.folder, args.manifest, args.edge, args.paper),
                     indent=2, ensure_ascii=False))
