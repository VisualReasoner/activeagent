"""
Generate all paper figures from saved experiment results.

Uses the extended analysis (50 NEJM test cases) + OLIVES results.
"""
import json
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from statistical_tests import wilson_ci

import config

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.size"] = 11

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

figures_dir = config.RESULTS_DIR / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)


def load_results(name):
    path = config.RESULTS_DIR / name
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def fig1_main_results():
    """Bar chart comparing all methods across both datasets."""
    nejm = load_results("extended_analysis/extended_results_nejm.json")
    olives = load_results("olives_experiment/full_results_olives.json")

    if not nejm:
        nejm = load_results("full_experiment/full_results_nejm.json")
    if not nejm or not olives:
        logger.warning("Missing results for fig1")
        return

    methods = ["passive", "zero_shot", "fixed_order", "icl", "policy_net", "reflective", "oracle"]
    labels = ["Passive", "Zero-Shot", "Fixed\nOrder", "ICL\n(learned)", "PolicyNet\n(learned)", "Reflective\n(learned)", "Oracle"]
    colors = ["#cccccc", "#4A90D9", "#7B68EE", "#E07A5F", "#F2994A", "#81B29A", "#333333"]

    n_nejm = nejm["config"]["n_test"]
    n_olives = olives["config"]["n_test"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax_idx, (data, title) in enumerate([
        (nejm, f"NEJM Image Challenge (n={n_nejm})"),
        (olives, f"OLIVES Ophthalmology (n={n_olives})"),
    ]):
        ax = axes[ax_idx]
        metrics = data["metrics"]
        x = np.arange(len(methods))
        width = 0.35

        accs = [metrics.get(m, {}).get("top1_accuracy", 0) for m in methods]
        mrrs = [metrics.get(m, {}).get("mrr", 0) for m in methods]
        n = data["config"]["n_test"]

        # Wilson CIs for accuracy
        acc_errs = []
        for acc in accs:
            n_correct = int(round(acc * n))
            lo, hi = wilson_ci(n_correct, n)
            acc_errs.append([acc - lo, hi - acc])
        acc_errs = np.array(acc_errs).T

        bars1 = ax.bar(x - width/2, accs, width, label="Top-1 Accuracy",
                       color=colors, edgecolor="white", linewidth=0.5,
                       yerr=acc_errs, capsize=2, error_kw={"linewidth": 0.8})
        bars2 = ax.bar(x + width/2, mrrs, width, label="MRR",
                       color=colors, edgecolor="white", linewidth=0.5, alpha=0.6)

        for bar, val in zip(bars1, accs):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=7)

        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.18)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, axis="y", alpha=0.3)
        ax.axvspan(2.5, 5.5, alpha=0.06, color="blue")
        ax.text(4.0, 1.12, "Learned Policies", ha="center", fontsize=8,
                style="italic", color="#555")

    plt.tight_layout()
    path = figures_dir / "fig1_main_results.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


def fig2_acquisition_efficiency():
    """Acquisition efficiency comparison across datasets."""
    nejm = load_results("extended_analysis/extended_results_nejm.json")
    olives = load_results("olives_experiment/full_results_olives.json")
    if not nejm:
        nejm = load_results("full_experiment/full_results_nejm.json")
    if not nejm or not olives:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    methods = ["zero_shot", "fixed_order", "icl", "policy_net", "reflective"]
    labels = ["Zero-Shot", "Fixed Order", "ICL\n(learned)", "PolicyNet\n(learned)", "Reflective\n(learned)"]

    def compute_ae(data, method):
        m = data["metrics"]
        p = m["passive"]["mrr"]
        o = m["oracle"]["mrr"]
        v = m.get(method, {}).get("mrr", 0)
        d = o - p
        return (v - p) / d if abs(d) > 1e-8 else 0

    ae_nejm = [compute_ae(nejm, m) for m in methods]
    ae_olives = [compute_ae(olives, m) for m in methods]

    x = np.arange(len(methods))
    width = 0.35
    bars1 = ax.bar(x - width/2, ae_nejm, width, label="NEJM", color="#3D405B", edgecolor="white")
    bars2 = ax.bar(x + width/2, ae_olives, width, label="OLIVES", color="#81B29A", edgecolor="white")

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="Oracle ceiling")
    ax.axhline(y=0.0, color="gray", linestyle="-", alpha=0.3)

    for bar, val in zip(bars1, ae_nejm):
        y = max(val, 0) + 0.03
        ax.text(bar.get_x() + bar.get_width()/2, y, f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    for bar, val in zip(bars2, ae_olives):
        y = max(val, 0) + 0.03
        ax.text(bar.get_x() + bar.get_width()/2, y, f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel("Acquisition Efficiency (AE)")
    ax.set_title("Acquisition Efficiency: Fraction of Oracle Gap Closed", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(min(min(ae_nejm), min(ae_olives), -0.1) - 0.1, 1.3)

    plt.tight_layout()
    path = figures_dir / "fig2_acquisition_efficiency.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


def fig3_trajectory_analysis():
    """Trajectory rewards and per-channel value."""
    traj_path = config.RESULTS_DIR / "full_experiment" / "trajectories_nejm.json"
    if not traj_path.exists():
        return

    with open(traj_path) as f:
        trajectories = json.load(f)

    channel_rewards = {}
    for t in trajectories:
        for s in t["steps"]:
            if s["action"] == "COMMIT":
                continue
            ch = s["action"]
            if ch not in channel_rewards:
                channel_rewards[ch] = []
            channel_rewards[ch].append(s["reward"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    channels = sorted(channel_rewards.keys())
    means = [np.mean(channel_rewards[ch]) for ch in channels]
    counts = [len(channel_rewards[ch]) for ch in channels]
    stds = [np.std(channel_rewards[ch]) / np.sqrt(len(channel_rewards[ch])) for ch in channels]

    colors = ["#E07A5F" if m < 0 else "#81B29A" for m in means]
    bars = ax.barh(range(len(channels)), means, xerr=stds, color=colors,
                   edgecolor="white", capsize=3)
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels([ch.replace("_", " ").title() for ch in channels])
    ax.set_xlabel("Mean MRR Reward (with SE)")
    ax.set_title("(a) Per-Channel Reward from Trajectories", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.grid(True, axis="x", alpha=0.3)
    for i, (m, n) in enumerate(zip(means, counts)):
        ax.text(max(m, 0) + 0.008, i, f"n={n}", va="center", fontsize=8)

    ax = axes[1]
    passive_mrrs = [t["passive_mrr"] for t in trajectories]
    final_mrrs = [t["final_mrr"] for t in trajectories]

    ax.scatter(passive_mrrs, final_mrrs, alpha=0.5, s=30, color="#4A90D9",
               edgecolors="white", linewidth=0.5)
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, label="y=x (no gain)")
    ax.set_xlabel("Passive MRR (image only)")
    ax.set_ylabel("Active MRR (after acquisition)")
    ax.set_title("(b) Active vs Passive MRR per Case (n=70)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    improved = sum(1 for p, a in zip(passive_mrrs, final_mrrs) if a > p)
    same = sum(1 for p, a in zip(passive_mrrs, final_mrrs) if a == p)
    worse = sum(1 for p, a in zip(passive_mrrs, final_mrrs) if a < p)
    ax.text(0.05, 0.95, f"Improved: {improved}\nSame: {same}\nWorse: {worse}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    path = figures_dir / "fig3_trajectory_analysis.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


def fig4_prompt_robustness():
    """Prompt variant comparison."""
    data = load_results("extended_analysis/extended_results_nejm.json")
    if not data:
        return

    m = data["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Accuracy by variant
    ax = axes[0]
    variants = ["A (Clinical)", "B (Info-Theoretic)", "C (Neutral)"]
    accs = [
        m.get("zero_shot", {}).get("top1_accuracy", 0),
        m.get("variant_B", {}).get("top1_accuracy", 0),
        m.get("variant_C", {}).get("top1_accuracy", 0),
    ]
    mrrs = [
        m.get("zero_shot", {}).get("mrr", 0),
        m.get("variant_B", {}).get("mrr", 0),
        m.get("variant_C", {}).get("mrr", 0),
    ]
    n = data["config"]["n_test"]

    acc_cis = []
    for acc in accs:
        lo, hi = wilson_ci(int(round(acc * n)), n)
        acc_cis.append([acc - lo, hi - acc])
    acc_cis = np.array(acc_cis).T

    x = np.arange(3)
    width = 0.35
    colors_v = ["#E07A5F", "#4A90D9", "#81B29A"]
    bars1 = ax.bar(x - width/2, accs, width, color=colors_v, edgecolor="white",
                   yerr=acc_cis, capsize=4, label="Accuracy")
    bars2 = ax.bar(x + width/2, mrrs, width, color=colors_v, edgecolor="white",
                   alpha=0.5, label="MRR")

    for bar, val in zip(bars1, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_ylabel("Score")
    ax.set_title("(a) Performance by Prompt Variant", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Right: Agreement metrics
    ax = axes[1]
    agreement = data.get("prompt_agreement", {})
    top1_agree = agreement.get("top1_agreement", 0)
    acq_agree = agreement.get("acquisition_agreement", 0)

    bars = ax.bar(["Top-1 Diagnosis\nAgreement", "First Channel\nAgreement"],
                  [top1_agree, acq_agree],
                  color=["#3D405B", "#81B29A"], edgecolor="white", width=0.5)

    for bar, val in zip(bars, [top1_agree, acq_agree]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.1%}', ha='center', va='bottom', fontsize=11, fontweight="bold")

    ax.set_ylabel("Agreement Rate")
    ax.set_title("(b) Cross-Prompt Agreement (n=50)", fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = figures_dir / "fig4_prompt_robustness.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


def fig5_summary_table():
    """Cross-dataset summary table."""
    nejm = load_results("extended_analysis/extended_results_nejm.json")
    olives = load_results("olives_experiment/full_results_olives.json")
    if not nejm:
        nejm = load_results("full_experiment/full_results_nejm.json")
    if not nejm or not olives:
        return

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axis("off")

    methods = ["passive", "zero_shot", "fixed_order", "icl", "policy_net", "reflective", "oracle"]
    labels = ["Passive", "Zero-Shot Active", "Fixed Order",
              "ICL (learned)", "PolicyNet (learned)", "Reflective (learned)", "Oracle"]

    def fmt_ci(acc, n):
        lo, hi = wilson_ci(int(round(acc * n)), n)
        return f"{acc:.3f} ({lo:.2f}-{hi:.2f})"

    header = ["Method", "NEJM Acc (95% CI)", "NEJM MRR", "OLIVES Acc (95% CI)", "OLIVES MRR"]
    n_nejm = nejm["config"]["n_test"]
    n_olives = olives["config"]["n_test"]

    table_data = []
    for m, label in zip(methods, labels):
        n_acc = nejm["metrics"].get(m, {}).get("top1_accuracy", 0)
        n_mrr = nejm["metrics"].get(m, {}).get("mrr", 0)
        o_acc = olives["metrics"].get(m, {}).get("top1_accuracy", 0)
        o_mrr = olives["metrics"].get(m, {}).get("mrr", 0)
        table_data.append([
            label, fmt_ci(n_acc, n_nejm), f"{n_mrr:.3f}",
            fmt_ci(o_acc, n_olives), f"{o_mrr:.3f}",
        ])

    table = ax.table(cellText=table_data, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)

    for j in range(len(header)):
        table[0, j].set_facecolor("#3D405B")
        table[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(4, 7):
        for j in range(len(header)):
            table[i, j].set_facecolor("#F0F4FF")

    ax.set_title(f"Table 1: Cross-Dataset Results (NEJM n={n_nejm}, OLIVES n={n_olives})",
                 fontweight="bold", fontsize=12, pad=20)

    plt.tight_layout()
    path = figures_dir / "fig5_summary_table.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    fig1_main_results()
    fig2_acquisition_efficiency()
    fig3_trajectory_analysis()
    fig4_prompt_robustness()
    fig5_summary_table()
    logger.info(f"\nAll figures saved to {figures_dir}")
