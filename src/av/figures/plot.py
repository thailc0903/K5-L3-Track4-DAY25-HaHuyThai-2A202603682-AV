"""Render the delay sweep CSV as a PNG (requires Pillow)."""

import csv
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    windows_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    try:
        return ImageFont.truetype(str(windows_fonts / name), size)
    except OSError:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(name, size)


def main():
    folder = Path(__file__).resolve().parent
    with (folder.parent / "results" / "delay_sweep.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    groups = [
        ("pure_pursuit", False, "Pure pursuit", "#16697A"),
        ("stanley", False, "Stanley", "#B45309"),
        ("mpc", False, "MPC không bù trễ", "#7C3AED"),
        ("mpc", True, "MPC có bù trễ", "#15803D"),
    ]
    background, ink, grid = "#FFFFFF", "#182334", "#DDE4EC"
    canvas = Image.new("RGB", (1440, 630), background)
    draw = ImageDraw.Draw(canvas)
    regular = font(18)
    draw.text((50, 32), "Sai số bám đường theo độ trễ actuator", font=font(32, True), fill=ink)
    draw.text((50, 82), "CTE rms (m) · Đường trống, seed tuning đầu tiên", font=regular, fill=ink)

    ymin, ymax = 156, 454
    maximum = max(float(row["cte_rms"]) for row in rows)
    tick = 10 ** math.floor(math.log10(max(maximum / 4, 0.001)))
    tick *= math.ceil(maximum / (4 * tick))
    ceiling = 4 * tick
    speeds = sorted({float(row["v_set"]) for row in rows})
    for panel, speed in enumerate(speeds):
        left = 90 + panel * 460
        right = left + 385
        draw.text(((left + right) / 2, 132), f"{speed:g} m/s", font=font(22, True), fill=ink, anchor="mm")
        for level in range(5):
            y = ymax - level * (ymax - ymin) / 4
            draw.line((left, y, right, y), fill=grid)
            if panel == 0:
                draw.text((left - 12, y), f"{level * tick:g}".replace(".", ","),
                          font=regular, fill=ink, anchor="rm")
        for index in range(4):
            x = left + index * (right - left) / 3
            draw.line((x, ymin, x, ymax), fill=grid)
            draw.text((x, ymax + 22), f"{index / 10:.1f}".replace(".", ","),
                      font=regular, fill=ink, anchor="mm")
        draw.text(((left + right) / 2, 510), "Trễ actuator (s)", font=regular, fill=ink, anchor="mm")

        for kind, compensated, _, color in groups:
            series = sorted(
                (row for row in rows if row["kind"] == kind and float(row["v_set"]) == speed
                 and ((float(row["comp_delay"] or 0) > 0) == compensated
                      or (compensated and float(row["delay"]) == 0))),
                key=lambda row: float(row["delay"]),
            )
            points = [(left + float(row["delay"]) / 0.3 * (right - left),
                       ymax - float(row["cte_rms"]) / ceiling * (ymax - ymin)) for row in series]
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            for (x, y), row in zip(points, series):
                if row["completed"] == "0":
                    draw.line((x - 7, y - 7, x + 7, y + 7), fill=color, width=3)
                    draw.line((x - 7, y + 7, x + 7, y - 7), fill=color, width=3)
                else:
                    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=background, outline=color, width=3)

    for index, (_, _, label, color) in enumerate(groups):
        x = 80 + index * 325
        draw.line((x, 560, x + 27, 560), fill=color, width=4)
        draw.text((x + 38, 560), label, font=regular, fill=ink, anchor="lm")
    draw.text((80, 595), "Dấu × chỉ lượt không hoàn thành. Hai đường MPC dùng chung điểm ở trễ 0 s.",
              font=regular, fill=ink, anchor="lm")
    canvas.save(folder / "cte_theo_tre.png", optimize=True)


if __name__ == "__main__":
    main()
