"""Dependency-free SVG charts for portable reports.

Conventions (validated categorical palette, see docs/architecture.md § Reports):
categorical slots in fixed order (blue, orange, aqua, yellow); state uses the
status palette *with* a distinct marker shape and a legend label, never colour
alone; 2px lines, >= 8px markers with a 2px surface ring, bars <= 24px with
square baselines; hairline recessive grid; text always in ink tokens. Every
mark carries an SVG ``<title>`` so hovering shows its exact value, and every
chart in a report is accompanied by a table with the same numbers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape

STYLE = """<style>
.viz{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--good:#0aac23;--serious:#f18a59;--critical:#dc3c3d;}
@media (prefers-color-scheme: dark){.viz{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;
--axis:#474747;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;}}
.viz .bg{fill:var(--surface)} .viz text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
fill:var(--ink2);font-size:12px} .viz .title{fill:var(--ink);font-size:14px;font-weight:600}
.viz .sub{font-size:11.5px} .viz .grid{stroke:var(--grid);stroke-width:1} .viz .axis{stroke:var(--axis);stroke-width:1}
.viz .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.viz .ring{stroke:var(--surface);stroke-width:2} .viz .lbl{fill:var(--ink)}
.viz .f-s1{fill:var(--s1)} .viz .f-s2{fill:var(--s2)} .viz .f-s3{fill:var(--s3)} .viz .f-s4{fill:var(--s4)}
.viz .k-s1{stroke:var(--s1)} .viz .k-s2{stroke:var(--s2)} .viz .k-s3{stroke:var(--s3)} .viz .k-s4{stroke:var(--s4)}
.viz .f-good{fill:var(--good)} .viz .f-serious{fill:var(--serious)} .viz .f-critical{fill:var(--critical)}
.viz .k-critical{stroke:var(--critical);stroke-width:2.5;stroke-linecap:round}
</style>"""


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0]
    if hi <= lo:
        hi = lo + (abs(lo) or 1.0)
    raw = (hi - lo) / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks: list[float] = []
    v = start
    while v <= hi + step * 0.5 and len(ticks) < 50:
        ticks.append(round(v, 10))
        v += step
    return ticks


def fmt(v: float | None, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 10000:
        return f"{v / 1000:,.1f}K"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:,.{max(0, digits - 1)}f}".rstrip("0").rstrip(".") if digits > 1 else f"{v:.0f}"
    return f"{v:.{digits}g}"


@dataclass
class Frame:
    width: int = 720
    height: int = 340
    left: int = 70
    right: int = 24
    top: int = 58
    bottom: int = 52
    parts: list[str] = field(default_factory=list)

    @property
    def pw(self) -> float:
        return self.width - self.left - self.right

    @property
    def ph(self) -> float:
        return self.height - self.top - self.bottom

    def add(self, s: str) -> None:
        self.parts.append(s)

    def svg(self, title: str, subtitle: str, desc: str) -> str:
        head = (
            f'<svg class="viz" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'role="img" aria-label="{escape(title)}">{STYLE}<title>{escape(title)}</title>'
            f'<desc>{escape(desc)}</desc><rect class="bg" width="{self.width}" height="{self.height}"/>'
            f'<text class="title" x="16" y="24">{escape(title)}</text>'
            f'<text class="sub" x="16" y="42">{escape(subtitle)}</text>'
        )
        return head + "".join(self.parts) + "</svg>"


def _marker(cx: float, cy: float, shape: str, cls: str, tip: str) -> str:
    t = f"<title>{escape(tip)}</title>"
    if shape == "circle":
        return f'<circle class="{cls} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="5">{t}</circle>'
    if shape == "triangle":
        pts = f"{cx:.1f},{cy - 6:.1f} {cx + 6:.1f},{cy + 5:.1f} {cx - 6:.1f},{cy + 5:.1f}"
        return f'<polygon class="{cls} ring" points="{pts}">{t}</polygon>'
    if shape == "cross":  # failures: an x drawn with the critical status colour
        return (
            f'<g><path class="k-critical" d="M{cx - 5:.1f},{cy - 5:.1f}L{cx + 5:.1f},{cy + 5:.1f}'
            f'M{cx + 5:.1f},{cy - 5:.1f}L{cx - 5:.1f},{cy + 5:.1f}"/>{t}</g>'
        )
    return f'<rect class="{cls} ring" x="{cx - 5:.1f}" y="{cy - 5:.1f}" width="10" height="10">{t}</rect>'


def search_progress(
    points: Sequence[dict],
    best_curve: Sequence[tuple[float, float | None]],
    *,
    title: str,
    subtitle: str,
    y_label: str,
    x_label: str = "cumulative attempts consumed",
) -> str:
    """Trial outcomes (shape+status colour) plus the best-feasible-so-far step line (slot 1).

    ``points``: dicts with x, y (None for failures, drawn on the baseline), state in
    {feasible, infeasible, failed}, tip. Gaps in ``best_curve`` (None) mean "no feasible yet".
    """
    fr = Frame()
    ys = [p["y"] for p in points if p.get("y") is not None] + [y for _, y in best_curve if y is not None]
    xs = [p["x"] for p in points] + [x for x, _ in best_curve]
    xmax = max(xs) if xs else 1
    ymax = max(ys) if ys else 1.0
    yt = nice_ticks(0.0, ymax * 1.05)
    xt = nice_ticks(0.0, xmax, n=min(8, int(xmax) or 1))
    y_top = yt[-1] or 1.0
    x_top = xt[-1] or 1.0

    def X(v: float) -> float:
        return fr.left + fr.pw * (v / x_top)

    def Y(v: float) -> float:
        return fr.top + fr.ph * (1 - v / y_top)

    for t in yt:
        fr.add(
            f'<line class="grid" x1="{fr.left}" x2="{fr.left + fr.pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
            f'<text x="{fr.left - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{fmt(t)}</text>'
        )
    for t in xt:
        fr.add(f'<text x="{X(t):.1f}" y="{fr.top + fr.ph + 18}" text-anchor="middle">{fmt(t)}</text>')
    fr.add(f'<line class="axis" x1="{fr.left}" x2="{fr.left + fr.pw}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    fr.add(f'<text x="{fr.left + fr.pw / 2:.1f}" y="{fr.height - 10}" text-anchor="middle">{escape(x_label)}</text>')
    fr.add(
        f'<text transform="translate(16 {fr.top + fr.ph / 2:.1f}) rotate(-90)" text-anchor="middle">'
        f"{escape(y_label)}</text>"
    )
    # best-so-far as a step path broken where no feasible incumbent exists
    segs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    prev_y = None
    for x, y in best_curve:
        if y is None:
            if cur:
                segs.append(cur)
                cur = []
            prev_y = None
            continue
        if prev_y is not None:
            cur.append((X(x), Y(prev_y)))
        cur.append((X(x), Y(y)))
        prev_y = y
    if cur:
        segs.append(cur)
    for seg in segs:
        d = "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in seg)
        fr.add(f'<path class="line k-s1" d="{d}"/>')
    shape = {"feasible": ("circle", "f-good"), "infeasible": ("triangle", "f-serious"), "failed": ("cross", "")}
    for p in points:
        sh, cls = shape.get(p["state"], ("square", "f-s4"))
        y = p["y"] if p.get("y") is not None else 0.0
        fr.add(_marker(X(p["x"]), Y(y), sh, cls, p["tip"]))
    if not any(y is not None for _, y in best_curve):
        fr.add(
            f'<text class="lbl" x="{fr.left + fr.pw / 2:.1f}" y="{fr.top + 20}" text-anchor="middle">'
            "no feasible configuration was observed</text>"
        )
    # legend (>= 2 series => legend always present)
    lx, ly = fr.left + fr.pw - 360, 36
    fr.add(
        f'<path class="line k-s1" d="M{lx},{ly}L{lx + 18},{ly}"/><text x="{lx + 24}" y="{ly + 4}">best feasible so far</text>'
    )
    fr.add(_marker(lx + 156, ly, "circle", "f-good", "feasible") + f'<text x="{lx + 166}" y="{ly + 4}">feasible</text>')
    fr.add(
        _marker(lx + 230, ly, "triangle", "f-serious", "infeasible")
        + f'<text x="{lx + 240}" y="{ly + 4}">infeasible</text>'
    )
    fr.add(_marker(lx + 308, ly, "cross", "", "failed") + f'<text x="{lx + 318}" y="{ly + 4}">failed</text>')
    return fr.svg(title, subtitle, f"{len(points)} trials; step line shows the best feasible objective so far")


def hbars(rows: Sequence[tuple[str, float, str]], *, title: str, subtitle: str, x_label: str) -> str:
    """Single-series horizontal bars (slot 1) with value labels at the tips. rows: (label, value, tip)."""
    n = max(1, len(rows))
    fr = Frame(height=max(160, 70 + 34 * n + 40), left=210)
    vmax = max((v for _, v, _ in rows), default=1.0) or 1.0
    xt = nice_ticks(0.0, vmax)
    top = xt[-1] or 1.0
    band = fr.ph / n
    for t in xt:
        x = fr.left + fr.pw * t / top
        fr.add(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{fr.top}" y2="{fr.top + fr.ph}"/>'
            f'<text x="{x:.1f}" y="{fr.top + fr.ph + 18}" text-anchor="middle">{fmt(t)}</text>'
        )
    for i, (label, v, tip) in enumerate(rows):
        h = min(24.0, band * 0.6)
        y = fr.top + band * i + (band - h) / 2
        w = fr.pw * v / top
        r = min(4.0, w / 2)
        d = (
            f"M{fr.left},{y:.1f}H{fr.left + w - r:.1f}Q{fr.left + w:.1f},{y:.1f} {fr.left + w:.1f},{y + r:.1f}"
            f"V{y + h - r:.1f}Q{fr.left + w:.1f},{y + h:.1f} {fr.left + w - r:.1f},{y + h:.1f}H{fr.left}Z"
        )
        fr.add(f'<path class="f-s1" d="{d}"><title>{escape(tip)}</title></path>')
        fr.add(f'<text x="{fr.left - 8}" y="{y + h / 2 + 4:.1f}" text-anchor="end">{escape(label)}</text>')
        fr.add(f'<text class="lbl" x="{fr.left + w + 6:.1f}" y="{y + h / 2 + 4:.1f}">{fmt(v)}</text>')
    fr.add(f'<line class="axis" x1="{fr.left}" x2="{fr.left}" y1="{fr.top}" y2="{fr.top + fr.ph}"/>')
    fr.add(f'<text x="{fr.left + fr.pw / 2:.1f}" y="{fr.height - 10}" text-anchor="middle">{escape(x_label)}</text>')
    return fr.svg(title, subtitle, f"{len(rows)} categories")


def arm_comparison(arms: Sequence[dict], *, title: str, subtitle: str, x_label: str) -> str:
    """Pooled value as a bar plus every repetition as a dot, one row per arm (categorical slots in order).

    ``arms``: dicts with label, pooled (float|None), reps (list[float|None]), slot ('s1'...), tip.
    """
    n = max(1, len(arms))
    fr = Frame(height=70 + 56 * n + 48, left=170)
    vals = [a["pooled"] for a in arms if a.get("pooled") is not None]
    vals += [v for a in arms for v in a["reps"] if v is not None]
    vmax = max(vals, default=1.0) or 1.0
    xt = nice_ticks(0.0, vmax * 1.08)
    top = xt[-1] or 1.0
    band = fr.ph / n
    for t in xt:
        x = fr.left + fr.pw * t / top
        fr.add(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{fr.top}" y2="{fr.top + fr.ph}"/>'
            f'<text x="{x:.1f}" y="{fr.top + fr.ph + 18}" text-anchor="middle">{fmt(t)}</text>'
        )
    for i, a in enumerate(arms):
        y = fr.top + band * i + band / 2
        h = min(24.0, band * 0.5)
        if a.get("pooled") is not None:
            w = fr.pw * a["pooled"] / top
            r = min(4.0, w / 2)
            yy = y - h / 2
            d = (
                f"M{fr.left},{yy:.1f}H{fr.left + w - r:.1f}Q{fr.left + w:.1f},{yy:.1f} {fr.left + w:.1f},{yy + r:.1f}"
                f"V{yy + h - r:.1f}Q{fr.left + w:.1f},{yy + h:.1f} {fr.left + w - r:.1f},{yy + h:.1f}H{fr.left}Z"
            )
            fr.add(f'<path class="f-{a["slot"]}" opacity="0.35" d="{d}"><title>{escape(a["tip"])}</title></path>')
            fr.add(
                f'<text class="lbl" x="{fr.left + w + 8:.1f}" y="{y - h / 2 - 4:.1f}">pooled {fmt(a["pooled"])}</text>'
            )
        for j, v in enumerate(a["reps"]):
            if v is None:
                continue
            fr.add(
                _marker(
                    fr.left + fr.pw * v / top,
                    y,
                    "circle",
                    f"f-{a['slot']}",
                    f"{a['label']} repetition {j + 1}: {fmt(v, 4)}",
                )
            )
        fr.add(f'<text x="{fr.left - 8}" y="{y + 4:.1f}" text-anchor="end">{escape(a["label"])}</text>')
    fr.add(f'<line class="axis" x1="{fr.left}" x2="{fr.left}" y1="{fr.top}" y2="{fr.top + fr.ph}"/>')
    fr.add(f'<text x="{fr.left + fr.pw / 2:.1f}" y="{fr.height - 10}" text-anchor="middle">{escape(x_label)}</text>')
    return fr.svg(title, subtitle, "bars: pooled value; dots: individual repetitions")


def grouped_bars(
    groups: Sequence[str],
    series: Sequence[tuple[str, Sequence[float | None]]],
    *,
    title: str,
    subtitle: str,
    y_label: str,
    reference: float | None = None,
) -> str:
    """Vertical grouped columns: categorical slots in fixed order (max 4 series), legend always present."""
    slots = ["s1", "s2", "s3", "s4"]
    if len(series) > 4:
        raise ValueError("at most four series per grouped chart; facet instead")
    fr = Frame(width=max(720, 120 + 120 * len(groups)), height=380, bottom=70)
    vals = [v for _, vs in series for v in vs if v is not None] + ([reference] if reference is not None else [])
    lo = min(0.0, min(vals, default=0.0))
    hi = max(vals, default=1.0) or 1.0
    yt = nice_ticks(lo, hi * 1.08)
    y0, y1 = yt[0], yt[-1]

    def Y(v: float) -> float:
        return fr.top + fr.ph * (1 - (v - y0) / ((y1 - y0) or 1))

    for t in yt:
        fr.add(
            f'<line class="grid" x1="{fr.left}" x2="{fr.left + fr.pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
            f'<text x="{fr.left - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{fmt(t)}</text>'
        )
    gw = fr.pw / max(1, len(groups))
    bw = min(24.0, (gw * 0.75) / max(1, len(series)) - 2)
    for gi, g in enumerate(groups):
        gx = fr.left + gw * gi + (gw - (bw + 2) * len(series)) / 2
        for si, (name, vs) in enumerate(series):
            v = vs[gi]
            x = gx + si * (bw + 2)
            if v is None:
                fr.add(
                    f'<text x="{x + bw / 2:.1f}" y="{Y(0) - 4:.1f}" text-anchor="middle">–<title>{escape(name)}: '
                    f"no feasible result</title></text>"
                )
                continue
            ytop, ybase = (Y(v), Y(0)) if v >= 0 else (Y(0), Y(v))
            fr.add(
                f'<rect class="f-{slots[si]}" x="{x:.1f}" y="{ytop:.1f}" width="{bw:.1f}" '
                f'height="{max(0.5, ybase - ytop):.1f}" rx="0"><title>{escape(g)} · {escape(name)}: {fmt(v, 4)}'
                f"</title></rect>"
            )
        fr.add(
            f'<text x="{fr.left + gw * gi + gw / 2:.1f}" y="{fr.top + fr.ph + 18}" text-anchor="middle">'
            f"{escape(g)}</text>"
        )
    if reference is not None:
        fr.add(
            f'<line class="axis" x1="{fr.left}" x2="{fr.left + fr.pw}" y1="{Y(reference):.1f}" '
            f'y2="{Y(reference):.1f}" stroke-dasharray="0"/>'
        )
    fr.add(f'<line class="axis" x1="{fr.left}" x2="{fr.left + fr.pw}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    fr.add(
        f'<text transform="translate(16 {fr.top + fr.ph / 2:.1f}) rotate(-90)" text-anchor="middle">'
        f"{escape(y_label)}</text>"
    )
    lx: float = fr.left
    for si, (name, _) in enumerate(series):
        fr.add(
            f'<rect class="f-{slots[si]}" x="{lx}" y="{fr.height - 26}" width="12" height="12" rx="2"/>'
            f'<text x="{lx + 18}" y="{fr.height - 16}">{escape(name)}</text>'
        )
        lx += 30 + 7.5 * len(name)
    return fr.svg(title, subtitle, f"{len(groups)} groups x {len(series)} series")
