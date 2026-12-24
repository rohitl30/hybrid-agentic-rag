"""Publication-quality matplotlib charts generated strictly from measured benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PIPELINE_LABELS = {
    "bm25_only": "BM25 Only",
    "dense_only": "Dense Only\n(TF-IDF + SVD)",
    "hybrid_rrf": "Hybrid RRF",
    "agentic_hybrid_rerank": "Agentic Hybrid\n+ Rerank (LangGraph)",
}

PALETTE = {
    "bm25_only": "#4E79A7",
    "dense_only": "#F28E2B",
    "hybrid_rrf": "#59A14F",
    "agentic_hybrid_rerank": "#8B5CF6",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
        }
    )


def generate_benchmark_charts(
    results_json_path: str | Path = "results/benchmark_results.json",
    charts_dir: str | Path = "docs/assets",
) -> list[Path]:
    """Generate retrieval, end-to-end quality, and latency Pareto charts."""
    _apply_style()
    data = json.loads(Path(results_json_path).read_text(encoding="utf-8"))
    summary = data["summary"]
    meta = data["metadata"]

    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    modes = [row["mode"] for row in summary]
    labels = [PIPELINE_LABELS.get(m, m) for m in modes]

    # 1. Retrieval Comparison (Recall@5, MRR, NDCG@5)
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=180)
    x = np.arange(len(modes))
    width = 0.25
    metrics = [
        ("recall_at_5", "Recall@5", "#2563EB"),
        ("mrr", "MRR", "#0EA5E9"),
        ("ndcg_at_5", "NDCG@5", "#10B981"),
    ]
    for i, (key, name, color) in enumerate(metrics):
        vals = [row[key] for row in summary]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color, edgecolor="white")
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Retrieval Quality Across Pipelines (Golden Eval Set)", pad=28)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
    )
    ax.text(
        0.99,
        -0.16,
        f"n={meta['answerable_queries']} answerable queries | {meta['num_chunks']} chunks / {meta['num_docs']} docs | backend: {meta['embedding_backend']}",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#64748B",
    )
    plt.tight_layout()
    p1 = out_dir / "retrieval_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. End-to-End Metrics (Citation Grounding, Keyword Coverage, Abstention Accuracy)
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=180)
    e2e_metrics = [
        ("citation_grounding_rate", "Citation Grounding", "#7C3AED"),
        ("keyword_coverage", "Keyword Coverage", "#F59E0B"),
        ("abstention_accuracy", "Abstention Accuracy", "#EC4899"),
    ]
    for i, (key, name, color) in enumerate(e2e_metrics):
        vals = [row[key] for row in summary]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color, edgecolor="white")
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("End-to-End Generation Quality & Safety Metrics", pad=28)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
    )
    ax.text(
        0.99,
        -0.16,
        f"n={meta['num_queries']} total ({meta['unanswerable_queries']} unanswerable) | generator: {meta['llm_provider']}",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#64748B",
    )
    plt.tight_layout()
    p2 = out_dir / "end_to_end_metrics.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Quality vs Latency Pareto Scatter
    fig, ax = plt.subplots(figsize=(10.4, 5.8), dpi=180)
    # Place each annotation cleanly outside the central dot cluster using axes-fraction anchors
    label_anchors = {
        "bm25_only": (0.04, 0.22, "left"),
        "dense_only": (0.04, 0.78, "left"),
        "hybrid_rrf": (0.42, 0.84, "left"),
        "agentic_hybrid_rerank": (0.58, 0.22, "left"),
    }
    composite_scores = []
    for row in summary:
        comp = (row["recall_at_5"] + row["mrr"] + row["ndcg_at_5"] + row["abstention_accuracy"]) / 4.0
        composite_scores.append(comp)
        m = row["mode"]
        ax.scatter(
            row["p50_latency_ms"],
            comp,
            s=280,
            color=PALETTE.get(m, "#334155"),
            edgecolor="white",
            linewidth=2,
            zorder=4,
        )
        # Draw P50 -> P95 horizontal latency bar
        ax.plot(
            [row["p50_latency_ms"], row["p95_latency_ms"]],
            [comp, comp],
            color=PALETTE.get(m, "#334155"),
            alpha=0.45,
            linewidth=3,
            zorder=3,
        )
        ax.scatter(
            row["p95_latency_ms"],
            comp,
            s=55,
            marker="|",
            color=PALETTE.get(m, "#334155"),
            zorder=3,
        )
        ax_x, ax_y, ha = label_anchors.get(m, (0.5, 0.5, "center"))
        ax.annotate(
            f"{PIPELINE_LABELS.get(m, m).replace(chr(10), ' ')}\nP50={row['p50_latency_ms']:.1f}ms | P95={row['p95_latency_ms']:.1f}ms | Q={comp:.3f}",
            xy=(row["p50_latency_ms"], comp),
            xycoords="data",
            xytext=(ax_x, ax_y),
            textcoords="axes fraction",
            ha=ha,
            va="center",
            fontsize=8.4,
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#CBD5E1", "alpha": 0.96},
            arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.0, "shrinkB": 10},
        )

    ax.set_xlabel("Latency (ms) — Circle = P50, Whisker End = P95")
    ax.set_ylabel("Composite Quality (mean of R@5, MRR, NDCG@5, Abst. Acc)")
    ax.set_title("Quality vs. Latency Tradeoff (Local CPU)", pad=14)
    min_y = max(0.0, min(composite_scores) - 0.06)
    max_y = min(1.02, max(composite_scores) + 0.05)
    ax.set_ylim(min_y, max_y)
    ax.set_xlim(-4, max(row["p95_latency_ms"] for row in summary) + 10)
    plt.tight_layout()
    p3 = out_dir / "latency_tradeoff.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    return generated
