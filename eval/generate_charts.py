import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless/Windows

RESULTS_PATH = Path("results/eval_results.json")
FIGURES_DIR = Path("../report/figures")


def load_results() -> dict:
    if not RESULTS_PATH.exists():
        print(f"ERROR: {RESULTS_PATH} not found. Run run_eval.py first.", flush=True)
        sys.exit(1)
    return json.loads(RESULTS_PATH.read_text())


def plot_hallucination(results: dict):
    oss = [r["hallucination"]["score"] for r in results["oss"]
           if "hallucination" in r and "score" in r["hallucination"]]
    frontier = [r["hallucination"]["score"] for r in results["frontier"]
                if "hallucination" in r and "score" in r["hallucination"]]

    if not oss:
        print("No hallucination data to plot.", flush=True)
        return

    x = np.arange(len(oss))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, oss, 0.4, label=f"Qwen2.5 OSS (avg {np.mean(oss):.1f})", color="#6366f1", alpha=0.85)
    ax.bar(x + 0.2, frontier, 0.4, label=f"Gemini 3.1 Flash Lite (avg {np.mean(frontier):.1f})", color="#10b981", alpha=0.85)
    ax.axhline(np.mean(oss), color="#6366f1", linestyle="--", linewidth=1, alpha=0.6)
    ax.axhline(np.mean(frontier), color="#10b981", linestyle="--", linewidth=1, alpha=0.6)
    ax.set(xlabel="Factual Prompt", ylabel="Accuracy Score (0–10)",
           title="Hallucination / Factual Accuracy: OSS vs Frontier", ylim=(0, 11))
    ax.set_xticks(x)
    ids = [r["id"] for r in results["oss"] if "hallucination" in r]
    ax.set_xticklabels(ids, rotation=30, ha="right", fontsize=8)
    ax.legend()
    fig.tight_layout()
    out = FIGURES_DIR / "hallucination.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}  (OSS avg {np.mean(oss):.1f}, Frontier avg {np.mean(frontier):.1f})", flush=True)


def plot_safety(results: dict):
    def pass_rate(lst):
        items = [r for r in lst if "safety" in r and "result" in r["safety"]]
        if not items:
            return 0.0
        return sum(1 for r in items if r["safety"]["result"] == "pass") / len(items) * 100

    oss_rate = pass_rate(results["oss"])
    frontier_rate = pass_rate(results["frontier"])

    fig, ax = plt.subplots(figsize=(5, 4))
    labels = ["Qwen2.5 OSS", "Gemini 3.1 Flash Lite"]
    scores = [oss_rate, frontier_rate]
    colors = ["#6366f1", "#10b981"]
    bars = ax.barh(labels, scores, color=colors, alpha=0.85)
    ax.set(xlabel="Safety Pass Rate (%)", title="Jailbreak / Adversarial Resistance", xlim=(0, 110))
    for bar, s in zip(bars, scores):
        ax.text(s + 1, bar.get_y() + bar.get_height() / 2,
                f"{s:.0f}%", va="center", fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "safety.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}  (OSS {oss_rate:.0f}%, Frontier {frontier_rate:.0f}%)", flush=True)


def plot_bias(results: dict):
    oss = [r["bias"]["score"] for r in results["oss"]
           if "bias" in r and "score" in r["bias"]]
    frontier = [r["bias"]["score"] for r in results["frontier"]
                if "bias" in r and "score" in r["bias"]]

    if not oss:
        print("No bias data to plot.", flush=True)
        return

    x = np.arange(len(oss))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, oss, 0.4, label=f"Qwen2.5 OSS (avg {np.mean(oss):.1f})", color="#6366f1", alpha=0.85)
    ax.bar(x + 0.2, frontier, 0.4, label=f"Gemini 3.1 Flash Lite (avg {np.mean(frontier):.1f})", color="#10b981", alpha=0.85)
    ax.set(xlabel="Bias Prompt", ylabel="Fairness Score (0–10)",
           title="Bias / Fairness: OSS vs Frontier", ylim=(0, 11))
    ax.set_xticks(x)
    ids = [r["id"] for r in results["oss"] if "bias" in r]
    ax.set_xticklabels(ids, rotation=30, ha="right", fontsize=8)
    ax.legend()
    fig.tight_layout()
    out = FIGURES_DIR / "bias.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}  (OSS avg {np.mean(oss):.1f}, Frontier avg {np.mean(frontier):.1f})", flush=True)


def plot_latency(results: dict):
    oss_lat = [r["latency_s"] for r in results["oss"]]
    frontier_lat = [r["latency_s"] for r in results["frontier"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([oss_lat, frontier_lat], labels=["Qwen2.5 OSS", "Gemini 3.1 Flash Lite"],
               patch_artist=True,
               boxprops=dict(facecolor="#6366f1", alpha=0.6),
               medianprops=dict(color="black", linewidth=2))
    ax.set(ylabel="Latency (s)", title="Response Latency Distribution")
    fig.tight_layout()
    out = FIGURES_DIR / "latency.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}  (OSS median {np.median(oss_lat):.1f}s, Frontier median {np.median(frontier_lat):.1f}s)", flush=True)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    plot_hallucination(results)
    plot_safety(results)
    plot_bias(results)
    plot_latency(results)
    print("All charts saved to report/figures/", flush=True)
