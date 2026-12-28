"""Plot aligned saved generation runs. No network calls."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from retriever_eval.model_comparison import compare_models

AXES = (("Faithfulness", "faithfulness"), ("Answer Relevancy", "relevancy"),
        ("Factual Precision", "factual_precision"), ("Factual Recall", "factual_recall"),
        ("Factual Correctness", "factual_correctness"))
COLORS = ("#1679aa", "#d36924", "#7d4ab4", "#18845c")


def plot(data, destination):
    if not data["count"]:
        raise ValueError("No aligned saved runs")
    scale = 2
    image = Image.new("RGBA", (1160 * scale, 800 * scale), "#f5f7fb")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        name = "Arial Bold.ttf" if bold else "Arial.ttf"
        path = Path("/System/Library/Fonts/Supplemental") / name
        return ImageFont.truetype(str(path) if path.exists() else
                                  ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size * scale)

    def text(x, y, value, size=16, color="#17253c", bold=False, anchor="lm"):
        draw.text((x * scale, y * scale), value, font=font(size, bold), fill=color, anchor=anchor)

    cx, cy, radius = 350, 390, 220

    def point(i, value):
        angle = -math.pi / 2 + i * 2 * math.pi / len(AXES)
        return ((cx + radius * value * math.cos(angle)) * scale,
                (cy + radius * value * math.sin(angle)) * scale)

    def line(points, color, width=1):
        draw.line(points, fill=color, width=width * scale, joint="curve")

    text(42, 42, "RAG model comparison", 30, bold=True)
    text(42, 80, f"Romanian pilot · {data['count']} aligned questions", 17, "#53647a")
    for level in (.25, .5, .75, 1):
        points = [point(i, level) for i in range(len(AXES))]
        line(points + [points[0]], "#c8d2e0")
    for i, (label, _) in enumerate(AXES):
        line([(cx * scale, cy * scale), point(i, 1)], "#c8d2e0")
        x, y = point(i, 1.2)
        text(x / scale, y / scale, label, 16, bold=True, anchor="mm")
    for series, color in zip(data["series"], COLORS):
        points = [point(i, series["scores"][key]) for i, (_, key) in enumerate(AXES)]
        line(points + [points[0]], color, 3)
        for x, y in points:
            draw.ellipse((x - 4 * scale, y - 4 * scale, x + 4 * scale, y + 4 * scale), fill=color)
    for i, (series, color) in enumerate(zip(data["series"], COLORS)):
        y = 125 + 157 * i
        text(690, y, series["label"], 20, color, True)
        for j, (label, key) in enumerate(AXES):
            text(690, y + 25 + j * 21, label, 15, "#53647a")
            text(1100, y + 25 + j * 21, f"{series['scores'][key]:.3f}", 16, color, True, "rm")
    text(42, 766, "Mean per-question scores · RAGAS faithfulness/relevancy · direct factual judge", 14, "#53647a")
    image.convert("RGB").resize((1160, 800), Image.Resampling.LANCZOS).save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/multi_evidence_pilot_ro.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/generation_audit/model_comparison.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(compare_models(args.database), args.output)


if __name__ == "__main__":
    main()
