"""Generate the architecture diagram as an SVG (matplotlib, no PNG)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.svg"

BOXES = [
    # (x, y, w, h, title, subtitle)
    (0.05, 0.62, 0.20, 0.28, "Documents", "data/docs/*.txt\n(synthetic)"),
    (0.05, 0.12, 0.20, 0.28, "User / Client", "CLI or HTTP\nPOST /ask"),
    (0.32, 0.62, 0.20, 0.28, "Chunking", "800 chars, 100 overlap\npage-aware"),
    (0.59, 0.62, 0.20, 0.28, "Retrieval", "TF-IDF cosine\n+ keyword rerank"),
    (0.86, 0.62, 0.11, 0.28, "Index", "in-memory\nTF-IDF matrix"),
    (0.32, 0.12, 0.20, 0.28, "RAG Assistant", "orchestrates\nask() pipeline"),
    (0.59, 0.12, 0.20, 0.28, "LLM", "Mock (offline)\nor OpenAI / Claude"),
    (0.86, 0.12, 0.11, 0.28, "Answer", "text + citations\n(doc, page)"),
]

ARROWS = [
    ((0.25, 0.76), (0.32, 0.76)),  # documents -> chunking
    ((0.52, 0.76), (0.59, 0.76)),  # chunking -> retrieval
    ((0.79, 0.76), (0.86, 0.76)),  # retrieval -> index
    ((0.25, 0.26), (0.32, 0.26)),  # user -> assistant
    ((0.52, 0.26), (0.59, 0.26)),  # assistant -> llm
    ((0.79, 0.26), (0.86, 0.26)),  # llm -> answer
    ((0.69, 0.62), (0.69, 0.40)),  # retrieval -> assistant (top-k chunks)
    ((0.42, 0.40), (0.42, 0.62)),  # assistant -> retrieval (query)
]


def main() -> None:
    """Draw the diagram and save it as an SVG."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("RAG Document Assistant — Architecture", fontsize=14, pad=16)

    for x, y, w, h, title, subtitle in BOXES:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                facecolor="#eaf2fb", edgecolor="#2f6db3", linewidth=1.4,
            )
        )
        ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top",
                fontsize=11, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.15, subtitle, ha="center", va="top",
                fontsize=9, color="#333333")

    for (x1, y1), (x2, y2) in ARROWS:
        ax.add_patch(
            FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                            mutation_scale=14, color="#2f6db3", linewidth=1.4)
        )

    ax.text(0.69, 0.51, "top-k chunks", ha="center", fontsize=8, color="#2f6db3")
    ax.text(0.42, 0.51, "query", ha="center", fontsize=8, color="#2f6db3")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="svg", bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
