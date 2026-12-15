"""Compare six placements of the last stroke of stone B on one shared paper state."""

import argparse
from dataclasses import asdict, replace
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

from replay import LIVE, ROOT, contact_frames, digest, image_of, read_json, write_json

sys.path.insert(0, str(LIVE))
from brush_api import BrushStock, PaperSpec, PaperState, StrokeRequest, render_stroke
from wet_dry import load_engine


SOURCE = ROOT / "input-B.json"
CALIBRATION = LIVE / "results/wet-dry/calibration.json"
LEVELS = (12, 24, 36)  # Opacity in 1/255 units, before quantisation.
OFFSETS = (0, -2, -4, -6, -8, -10)  # mm on paper, x only
ANGLES = (0, -4, -8, -12, -16, -20)  # degrees in paper coordinates


def last_request(program, engine, seed):
    """Replay 1–5 once. Keep the same post-lift clock, brush and paper for every 6."""
    strokes = program["strokes"]
    if [s["id"] for s in strokes] != list(range(1, 7)) or strokes[-1]["stock"]["mode"] != "carry":
        raise ValueError("This exercise requires the six strokes of B with a carried last stroke")
    p = program["paper"]
    paper = PaperState.blank(PaperSpec(tuple(p["size_mm"]), tuple(p["shape_px"])))
    brush = lift = None
    for stroke in strokes:
        stock = stroke["stock"]
        if stock["mode"] == "dip":
            brush = BrushStock(tuple(stock["water_mg"]), tuple(stock["pigment_mg"]))
        elif stock["mode"] != "carry" or brush is None:
            raise ValueError("Expected dip or carry with a previous brush")
        frames = contact_frames(stroke["frames"], lift)
        request = StrokeRequest(frames, program["contact_width_mm"], brush, paper,
                                seed=seed + stroke["id"], technique=stroke["technique"], hand=program["hand"])
        if stroke["id"] == 6:
            return request
        result = render_stroke(request, engine=engine)
        paper, brush, lift = result.paper, result.brush, frames[-1].time_s


def measure(old, drawn):
    """Visible change can include rewetting. It is not a pigment segmentation."""
    delta = drawn - old
    rows = []
    for level in LEVELS:
        new = delta * 255 >= level
        overlap = new & (old * 255 >= level)
        rows.append(dict(level=level, changed_px=int(new.sum()), overlap_px=int(overlap.sum())))
    return rows


def move(frames, dx, angle, scale):
    """Translate, pivot and scale about the final point (paper y down)."""
    end = np.asarray(frames[-1].xy_mm)
    a = np.deg2rad(angle)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return tuple(replace(f, xy_mm=tuple(end + [dx, 0] + scale * (rotation @ (f.xy_mm - end)))) for f in frames)


def no_ink(request, engine):
    # Zero load keeps the wait and the integration steps for this trajectory.
    idle = tuple(replace(f, load=0.) for f in request.frames)
    control = render_stroke(replace(request, frames=idle), engine=engine)
    if control.brush != request.brush:
        raise ValueError("Zero-load control transferred material")
    return control.opacity


def study(seed, pivot_dx, shorten_at):
    engine = load_engine(CALIBRATION, track_contact_water=True, contact_cell_samples=3)
    request = last_request(read_json(SOURCE), engine, seed)
    baseline = render_stroke(request, engine=engine)
    renamed = render_stroke(replace(request, technique="标签对照"), engine=engine)
    np.testing.assert_array_equal(renamed.opacity, baseline.opacity)

    if pivot_dx is None:
        suffix = ""
        order = [(dx, 0, 1.) for dx in OFFSETS]
    elif shorten_at is None:
        suffix = f"-pivot{pivot_dx}"
        order = [(pivot_dx, angle, 1.) for angle in ANGLES]
    else:
        suffix = f"-short{pivot_dx}at{shorten_at}"
        order = [(pivot_dx, shorten_at, scale) for scale in (1., .9, .8, .7, .6, .5)]
    out = ROOT / ".build" / f"gap-{seed}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    # Rigid motions share the same clock. Shortening can change the quadrature.
    old = no_ink(request, engine)
    image_of(old).save(out / "control.png")
    random.Random(seed).shuffle(order)
    sheet = Image.new("L", (3 * 256, 2 * 302), 235)
    pen = ImageDraw.Draw(sheet)
    readings = {}
    for i, (dx, angle, scale) in enumerate(order):
        code = chr(ord("A") + i)
        trial = replace(request, frames=move(request.frames, dx, angle, scale))
        result = baseline if (dx, angle, scale) == (0, 0, 1.) else render_stroke(trial, engine=engine)
        if scale == 1.:
            control = old
            np.testing.assert_allclose(result.ledger.pigment_to_paper_mg, baseline.ledger.pigment_to_paper_mg,
                                       rtol=1e-7, atol=1e-8)
        else:
            control = no_ink(trial, engine)
        plate = image_of(result.opacity)
        plate.save(out / f"{code}.png")
        x, y = 8 + 256 * (i % 3), 302 * (i // 3)
        pen.text((x, y + 3), code, fill=20)
        sheet.paste(plate, (x, y + 20))
        # Same crop of the 240 x 160 plate, enlarged for pixel inspection only.
        crop = plate.crop((95, 96, 175, 134)).resize((240, 114), Image.Resampling.NEAREST)
        sheet.paste(crop, (x, y + 182))
        readings[code] = dict(dx_mm=dx, angle_deg=angle, path_scale=scale,
                              counts=measure(control, result.opacity),
                              ledger=asdict(result.ledger), png_sha256=digest(out / f"{code}.png"))
    sheet.save(out / "compare.png")
    write_json(out / "readings.json", dict(
        seed=seed, engine="live wetdry", input_sha256=digest(SOURCE),
        text_sha256=digest(ROOT / "teaching-text.md"), calibration_sha256=digest(CALIBRATION),
        brush_before=asdict(request.brush), label_control_equal=True, variants=readings,
    ))
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=read_json(SOURCE)["seed"])
    parser.add_argument("--pivot-dx", choices=OFFSETS, type=int,
                        help="Keep this x shift in mm and compare six path angles about the endpoint")
    parser.add_argument("--shorten-at", choices=ANGLES, type=int,
                        help="Keep this path angle in degrees and vary length at fixed end and timing")
    args = parser.parse_args()
    if args.shorten_at is not None and args.pivot_dx is None:
        parser.error("--shorten-at requires --pivot-dx")
    study(args.seed, args.pivot_dx, args.shorten_at)
