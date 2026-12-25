"""Render the README figure from the two published M3 Pro timing sessions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, TEAL = "#152c43", "#495f74", "#00766b"
SESSIONS = [
    ("Quantization", [
        ("ONNX Runtime FP32", "onnx_fp32"),
        ("ONNX Runtime INT8", "onnx_int8"),
        ("PyTorch FP32", "torch_cpu_distilled"),
    ]),
    ("Low-rank factorization", [
        ("PyTorch dense", "torch_cpu_dense"),
        ("PyTorch uniform", "torch_cpu_uniform"),
        ("PyTorch adaptive", "torch_cpu_adaptive"),
    ]),
]


def main():
    fig, ax = plt.subplots(figsize=(11, 4.65), dpi=160)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.axis("off")
    ax.set(xlim=(0, 1100), ylim=(465, 0))

    def label(x, y, text, size=12, color=INK, align="left", weight="normal"):
        ax.text(x, y, text, fontsize=size, color=color, ha=align, va="center", weight=weight)

    label(22, 32, "Time to rerank 20 abstracts", 17, weight="bold")
    label(1076, 32, "Apple M3 Pro  /  CPU  /  milliseconds", 12, MUTED, "right")
    ax.axhline(61, xmin=0.02, xmax=0.98, color="#bac8d2", lw=0.8)
    for i, (title, rows) in enumerate(SESSIONS, 1):
        path = ROOT / "results" / f"milestone{i}" / "benchmark_summary.json"
        measurements = json.loads(path.read_text(encoding="utf-8"))["variants"]
        header = 90 + (i - 1) * 193
        label(22, header, f"Session {i}   /   {title}", 12, weight="bold")
        baseline = measurements[rows[0][1]]["pooled"]["p50_ms"]
        label(940, header, "Median", 11, MUTED, "right")
        label(1076, header, "p95", 11, MUTED, "right")
        for j, (name, key) in enumerate(rows):
            metrics = measurements[key]["pooled"]
            y = header + (j + 1) * 44
            median = metrics["p50_ms"]
            color = TEAL if j == 1 else MUTED
            label(22, y, name, color=color)
            width = median * 1.92
            ax.barh(y, width, height=19, left=272, color=color)
            if j == 1:
                delta = (median / baseline - 1) * 100
                reference = rows[0][0].split()[-1]
                label(288 + width, y, f"{delta:+.1f}% vs. {reference}", 11, TEAL, weight="bold")
            label(940, y, f"{median:.1f}", 13, color, "right", "bold")
            label(1076, y, f"{metrics['p95_ms']:.1f}", 13, INK, "right")
        ax.axhline(header + 161, xmin=0.02, xmax=0.98, color="#dce4ea", lw=0.8)
    fig.savefig(ROOT / "docs" / "figures" / "latency.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
