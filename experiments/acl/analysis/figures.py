"""Render the two 600 dpi manuscript figures from results.csv."""
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "production" / "analysis"
INK, FAINT, GRID = "#171717", "#444444", "#DDDDDD"
# Okabe–Ito palette. Orange gives the stacked bars higher luminance contrast.
BLUE, VERMILION, ORANGE = "#0072B2", "#D55E00", "#E69F00"
ORDERS = ("original", "reversed")
DPI = 600
SCALE = DPI / 72


@lru_cache
def font(size, bold):
    for base, reg, heavy in [
        ("C:/Windows/Fonts", "times.ttf", "timesbd.ttf"),
        ("/usr/share/fonts/truetype/liberation2", "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
        ("/System/Library/Fonts/Supplemental", "Times New Roman.ttf", "Times New Roman Bold.ttf"),
    ]:
        path = Path(base) / (heavy if bold else reg)
        if path.exists():
            return ImageFont.truetype(str(path), round(size * SCALE))
    raise RuntimeError("Install Times New Roman or Liberation Serif.")


class Chart:
    """Draw in typographic points at the intended print size."""
    def __init__(self, folder, name, w, h):
        self.file = folder / (name + ".png")
        self.image = Image.new("RGB", (round(w*SCALE), round(h*SCALE)), "white")
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, label, size=8, bold=False, color=INK, align="left"):
        face = font(size, bold)
        anchor = {"left": "lm", "right": "rm", "center": "mm"}[align]
        pos = (round(x*SCALE), round(y*SCALE))
        l, t, r, b = self.draw.textbbox(pos, label, font=face, anchor=anchor)
        if min(l, t) < 0 or r > self.image.width or b > self.image.height:
            raise ValueError(f"Label outside image: {label}")
        self.draw.text(pos, label, font=face, anchor=anchor, fill=color)

    def line(self, x, y, u, v, color=GRID, width=.5):
        self.draw.line([round(i*SCALE) for i in (x,y,u,v)], fill=color, width=max(1, round(width*SCALE)))

    def box(self, x, y, w, h, color):
        self.draw.rectangle([round(i*SCALE) for i in (x,y-h/2,x+w,y+h/2)], fill=color)

    def mark(self, x, y, i):
        if i:
            self.box(x-2.2, y, 4.4, 4.4, VERMILION)
        else:
            self.draw.ellipse([round(z*SCALE) for z in (x-2.5,y-2.5,x+2.5,y+2.5)], fill=BLUE)

    def legend(self, x, y):
        for i, label in enumerate(("Original", "Reversed")):
            self.mark(x+48*i, y, i)
            self.text(x+6+48*i, y, label, 8)

    def save(self):
        self.image.save(self.file, format="PNG", dpi=(DPI, DPI))



def breakdown(folder, get):
    chart = Chart(folder, "fig1_omissions", 470, 176)
    for x, color, title in ((117, BLUE, "Unaddressed loss"), (236, ORANGE, "Engaged omission")):
        chart.box(x, 8, 12, 7, color)
        chart.text(x+16, 8, title, 9.5)
    baseline = 152
    for i, order in enumerate(ORDERS):
        left = 27 + 228*i
        right = left + 207
        chart.text((left+right)/2, 27, ("(a) Original judge order", "(b) Reversed judge order")[i],
                   10, True, align="center")
        for tick in range(0, 51, 10):
            y = baseline - tick*2.2
            chart.line(left, y, right, y, GRID if tick else INK)
            if not i:
                chart.text(left-5, y, f"{tick}%", 8.5, align="right")
        for j, (group, title) in enumerate(zip(("overall","E0","E1","E2"), ("Overall","None","Limited","Extended"))):
            x = left + (24, 82, 131, 180)[j]
            total, low, high = get(order, "attrition", group)
            loss = get(order, "loss", group)[0]
            engaged = get(order, "engaged_omission", group)[0]
            if not math.isclose(loss + engaged, total, abs_tol=2e-6) or high > 50:
                raise ValueError("Check decomposition and axis range")
            bottom = baseline
            for value, fill, color in ((loss, BLUE, "white"), (engaged, ORANGE, INK)):
                h = 2.2 * value
                chart.box(x-16, bottom-h/2, 32, h, fill)
                chart.text(x, bottom-h/2, f"{value:.1f}", 9.2, color=color, align="center")
                bottom -= h
            # The interval describes total attrition, not either component.
            chart.line(x, baseline-2.2*high, x, baseline-2.2*low, INK, .8)
            for limit in (low, high):
                chart.line(x-3, baseline-2.2*limit, x+3, baseline-2.2*limit, INK, .8)
            chart.text(x, 163, title, 9, align="center")
    chart.save()


def stakeholders(folder, get):
    roles = ("Parents", "Providers and staff", "Ministry of Health", "Physicians", "Researchers")
    end = 23 + len(roles) * 24
    chart = Chart(folder, "fig2_stakeholders", 232, end + 16)
    chart.text(2, 8, "Stakeholder coverage (%)", 9.2, True)
    chart.legend(140, 8)

    def axis(value):
        return 84 + (value - 60) / 30 * 139

    for tick in range(60, 91, 5):
        x = axis(tick)
        chart.line(x, 20, x, end)
        chart.text(x, end + 9, str(tick), 7.6, color=FAINT, align="center")
    for j, role in enumerate(roles):
        y = 33 + 24 * j
        chart.text(2, y, role, 8.6)
        for i, order in enumerate(ORDERS):
            v = y - 3.8 + i * 7.6
            mean, low, high = get(order, "coverage", role)
            if not 60 <= low <= high <= 90:
                raise ValueError("Interval outside axis")
            color = (BLUE, VERMILION)[i]
            chart.line(axis(low), v, axis(high), v, color, 1.2)
            for limit in (low, high):
                chart.line(axis(limit), v - 1.9, axis(limit), v + 1.9, color, 1)
            chart.mark(axis(mean), v, i)
    chart.save()


def render(folder):
    with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        data = {(r["group"], r["metric"]): r for r in csv.DictReader(f)}

    def get(order, metric, group):
        row = data[group, metric]
        return [float(row[order + "_" + k]) for k in ("mean", "low95", "high95")]

    breakdown(folder, get)
    stakeholders(folder, get)


if __name__ == "__main__":
    render(ROOT)
