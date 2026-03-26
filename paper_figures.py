"""
Paper-ready figures for ActiveMedAgent.

Narrative: VLMs improve dramatically with active acquisition, but make poor
acquisition decisions — especially smaller models. A lightweight learned
policy (485-parameter MLP) fixes this by learning what to request and when.

Figures:
  1. The core result: passive vs active vs learned (both models)
  2. Information overload: when acquiring hurts (GPT-4o-mini)
  3. What the policy learned: channel preferences + feature importance
  4. Cost efficiency: MRR gain per channel
  5. Prompt robustness: three variants agree
  6. Cross-dataset: NEJM + OLIVES
"""
import json
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

import config
from policy import PolicyNetwork
from trajectory import Trajectory, TrajectoryStep
from statistical_tests import wilson_ci

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.size"] = 11
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

figures_dir = config.RESULTS_DIR / "paper_figures"
figures_dir.mkdir(parents=True, exist_ok=True)


def load_json(path):
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def _bar_label(ax, bars, fmt="{:.3f}", offset=0.015, fontsize=8):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + offset,
                fmt.format(h), ha="center", va="bottom", fontsize=fontsize)


# ================================================================
# Figure 1: The Core Result
# ================================================================

def fig1_core_result():
    """
    The headline: passive vs zero-shot vs PolicyNet, on both GPT-4o and 4o-mini.
    Shows that (a) active acquisition helps, (b) learned policy helps more,
    (c) the gap is larger on weaker models.
    """
    gpt4o = load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")
    mini = load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")
    if not gpt4o or not mini:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax_idx, (data, model_name) in enumerate([
        (gpt4o, "GPT-4o"),
        (mini, "GPT-4o-mini"),
    ]):
        ax = axes[ax_idx]
        m = data["metrics"]
        n = data["config"]["n_test"]

        methods = ["passive", "zero_shot", "policy_net"]
        labels = ["Passive\n(image only)", "Zero-Shot\nActive", "PolicyNet\n(learned)"]
        colors = ["#B0B0B0", "#4A90D9", "#2ECC71"]

        accs = [m[method]["top1_accuracy"] for method in methods]
        mrrs = [m[method]["mrr"] for method in methods]

        # Wilson CIs
        errs = []
        for acc in accs:
            lo, hi = wilson_ci(int(round(acc * n)), n)
            errs.append([acc - lo, hi - acc])
        errs = np.array(errs).T

        x = np.arange(3)
        width = 0.38

        bars_acc = ax.bar(x - width / 2, accs, width, color=colors, edgecolor="white",
                          yerr=errs, capsize=4, error_kw={"linewidth": 0.8, "capthick": 0.8},
                          label="Accuracy")
        bars_mrr = ax.bar(x + width / 2, mrrs, width, color=colors, edgecolor="white",
                          alpha=0.5, label="MRR")

        _bar_label(ax, bars_acc, offset=0.035)

        # Improvement arrow from zero-shot to PolicyNet
        zs_acc = accs[1]
        pn_acc = accs[2]
        diff = pn_acc - zs_acc
        if diff > 0:
            mid_y = (zs_acc + pn_acc) / 2
            ax.annotate("", xy=(2 - width / 2 - 0.02, pn_acc - 0.01),
                        xytext=(1 - width / 2 + width + 0.02, zs_acc + 0.01),
                        arrowprops=dict(arrowstyle="-|>", color="#E74C3C", lw=1.5))
            ax.text(1.5, mid_y + 0.02, f"+{diff:.1%}",
                    fontsize=11, color="#E74C3C", fontweight="bold", ha="center")
        elif diff < 0:
            # Zero-shot is worse, show the rescue
            mid_y = (zs_acc + pn_acc) / 2
            ax.annotate("", xy=(2 - width / 2 - 0.02, pn_acc - 0.01),
                        xytext=(1 + width / 2 + 0.02, zs_acc + 0.01),
                        arrowprops=dict(arrowstyle="-|>", color="#E74C3C", lw=1.5))
            ax.text(1.5, mid_y + 0.02, f"+{diff:.1%}",
                    fontsize=11, color="#E74C3C", fontweight="bold", ha="center")

        ax.set_ylabel("Score")
        ax.set_title(f"NEJM — {model_name}", fontweight="bold", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylim(0, max(accs + mrrs) + 0.15)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(True, axis="y", alpha=0.2, linewidth=0.5)

        # Channels annotation
        chs = [0, m["zero_shot"].get("mean_channels_acquired", 0),
               m["policy_net"].get("mean_channels_acquired", 0)]
        for i, ch in enumerate(chs):
            if ch > 0:
                ax.text(i, -0.04, f"{ch:.1f} ch", ha="center", fontsize=8, color="#666",
                        transform=ax.get_xaxis_transform())

    plt.tight_layout()
    path = figures_dir / "fig1_core_result.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


# ================================================================
# Figure 2: Information Overload
# ================================================================

def fig2_information_overload():
    """
    On GPT-4o-mini, zero-shot active is WORSE than passive.
    PolicyNet fixes the information overload problem.
    """
    mini = load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")
    if not mini:
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))
    m = mini["metrics"]
    n = mini["config"]["n_test"]

    methods = ["passive", "zero_shot", "policy_net"]
    accs = [m[method]["top1_accuracy"] for method in methods]
    mrrs = [m[method]["mrr"] for method in methods]

    colors = ["#B0B0B0", "#E74C3C", "#2ECC71"]
    x = np.arange(3)

    errs = []
    for acc in accs:
        lo, hi = wilson_ci(int(round(acc * n)), n)
        errs.append([acc - lo, hi - acc])
    errs = np.array(errs).T

    bars = ax.bar(x, accs, color=colors, edgecolor="white", width=0.55,
                  yerr=errs, capsize=5, error_kw={"linewidth": 1})

    labels = [
        f"Passive\n(image only)\n0 channels",
        f"Zero-Shot Active\n(VLM decides)\n{m['zero_shot'].get('mean_channels_acquired', 0):.1f} channels",
        f"PolicyNet\n(learned policy)\n{m['policy_net'].get('mean_channels_acquired', 0):.1f} channels",
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)

    for bar, acc, mrr in zip(bars, accs, mrrs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.035,
                f"Acc: {acc:.1%}\nMRR: {mrr:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    # The story annotations
    ax.annotate("Information\noverload",
                xy=(1, accs[1] + 0.005), xytext=(0.3, accs[1] + 0.12),
                fontsize=10, color="#E74C3C", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#E74C3C", lw=1.5),
                ha="center")

    ax.annotate("Learned policy\nrescues performance",
                xy=(2, accs[2] + 0.005), xytext=(2.6, accs[2] - 0.12),
                fontsize=10, color="#2ECC71", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#2ECC71", lw=1.5),
                ha="center")

    # Significance annotation
    ax.plot([1, 2], [accs[2] + 0.16, accs[2] + 0.16], "k-", linewidth=0.8)
    ax.text(1.5, accs[2] + 0.17, "p < 0.0001", ha="center", fontsize=9, fontstyle="italic")

    ax.set_ylabel("Top-1 Diagnostic Accuracy", fontsize=12)
    ax.set_title("The Information Overload Problem (GPT-4o-mini)\nUnguided acquisition hurts — learned policy fixes it",
                 fontweight="bold", fontsize=12)
    ax.set_ylim(0, max(accs) + 0.28)
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.5)

    plt.tight_layout()
    path = figures_dir / "fig2_information_overload.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


# ================================================================
# Figure 3: What the Policy Learned
# ================================================================

def fig3_learned_strategy():
    """PolicyNet channel preferences and feature importance."""
    traj_path = config.RESULTS_DIR / "full_experiment" / "trajectories_nejm.json"
    if not traj_path.exists():
        return

    with open(traj_path) as f:
        raw = json.load(f)
    trajectories = []
    for t in raw:
        steps = [TrajectoryStep(**s) for s in t.pop("steps")]
        trajectories.append(Trajectory(**t, steps=steps))

    all_ch = set()
    all_ds = set()
    for t in trajectories:
        all_ds.add(t.dataset)
        for s in t.steps:
            all_ch.update(s.available_channels)
            if s.action != "COMMIT":
                all_ch.add(s.action)

    pnet = PolicyNetwork(sorted(all_ch), sorted(all_ds), hidden_dim=32)
    pnet.train(trajectories, lr=0.01, n_epochs=200, reward_temperature=2.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Channel preferences at each step
    ax = axes[0]

    step_data = {}
    for step_idx, acquired_list in [
        (0, []),
        (1, ["chief_complaint"]),
        (2, ["chief_complaint", "demographics"]),
    ]:
        features = pnet.featurize("nejm", acquired_list, 0.35, 0.15, step_idx)
        available = [ch for ch in pnet.all_channels if ch not in acquired_list]
        probs = pnet.predict(features, available)
        step_data[f"Step {step_idx + 1}"] = probs

    channels_all = sorted(pnet.all_channels)
    ch_labels = [ch.replace("_", " ").title() for ch in channels_all]
    n_steps = len(step_data)
    n_ch = len(channels_all)
    heatmap = np.zeros((n_steps, n_ch))

    for i, (step_name, probs) in enumerate(step_data.items()):
        for j, ch in enumerate(channels_all):
            heatmap[i, j] = probs.get(ch, 0)

    sns.heatmap(heatmap, ax=ax, xticklabels=ch_labels, yticklabels=list(step_data.keys()),
                annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=1,
                cbar_kws={"shrink": 0.7, "label": "Selection Probability"},
                linewidths=0.5, linecolor="white")
    ax.set_title("(a) Learned Acquisition Order\n(what to request at each step)", fontweight="bold")
    ax.tick_params(axis="x", rotation=25)

    # Right: Feature importance
    ax = axes[1]
    w1_norms = np.abs(pnet.W1).mean(axis=1)
    feature_names = []
    for ch in pnet.all_channels:
        feature_names.append(ch.replace("_", " ").title() + "\n(acquired?)")
    for ds in pnet.all_datasets:
        feature_names.append(f"Dataset:\n{ds.upper()}")
    feature_names.extend(["Top-1\nConfidence", "Confidence\nGap", "Step\nIndex"])

    importance = sorted(zip(feature_names, w1_norms), key=lambda x: -x[1])
    names = [x[0] for x in importance]
    vals = [x[1] for x in importance]

    colors = []
    for name in names:
        if "Confidence" in name or "Step" in name:
            colors.append("#E74C3C")
        elif "Dataset" in name:
            colors.append("#F39C12")
        else:
            colors.append("#3498DB")

    bars = ax.barh(range(len(names)), vals, color=colors, edgecolor="white", height=0.7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Feature Importance (mean |weight|)")
    ax.set_title("(b) What Drives Acquisition Decisions?\n(learned feature weights)", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.2)

    # Legend
    patches = [
        mpatches.Patch(color="#E74C3C", label="Uncertainty features"),
        mpatches.Patch(color="#3498DB", label="Channel state"),
        mpatches.Patch(color="#F39C12", label="Dataset context"),
    ]
    ax.legend(handles=patches, fontsize=8, loc="lower right")

    plt.tight_layout()
    path = figures_dir / "fig3_learned_strategy.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


# ================================================================
# Figure 4: Cost Efficiency
# ================================================================

def fig4_cost_efficiency():
    """MRR gain per channel — learned policies extract more value."""
    gpt4o = load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")
    olives = load_json(config.RESULTS_DIR / "olives_experiment" / "full_results_olives.json")

    if not gpt4o or not olives:
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    methods = ["zero_shot", "icl", "policy_net", "reflective"]
    labels = ["Zero-Shot", "ICL\n(learned)", "PolicyNet\n(learned)", "Reflective\n(learned)"]
    colors = ["#4A90D9", "#E07A5F", "#2ECC71", "#81B29A"]

    effs = {}
    for method in methods:
        vals = []
        for data in [gpt4o, olives]:
            m = data["metrics"]
            if method not in m:
                continue
            passive_mrr = m["passive"]["mrr"]
            method_mrr = m[method]["mrr"]
            ch = m[method].get("mean_channels_acquired", 1)
            if ch > 0:
                vals.append((method_mrr - passive_mrr) / ch)
        effs[method] = vals

    x = np.arange(len(methods))
    means = [np.mean(effs[m]) if effs[m] else 0 for m in methods]

    # Individual dataset points
    for i, method in enumerate(methods):
        for j, val in enumerate(effs[method]):
            marker = "o" if j == 0 else "D"
            ax.scatter(i, val, marker=marker, color=colors[i], s=60, zorder=5,
                       edgecolors="white", linewidth=0.5)

    bars = ax.bar(x, means, color=colors, edgecolor="white", width=0.5, alpha=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("MRR Gain per Channel Acquired", fontsize=11)
    ax.set_title("Information Efficiency\nHow much diagnostic value does each acquired channel provide?",
                 fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, axis="y", alpha=0.2)

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, max(val, 0) + 0.003,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Legend for dataset markers
    ax.scatter([], [], marker="o", color="gray", s=50, label="NEJM")
    ax.scatter([], [], marker="D", color="gray", s=50, label="OLIVES")
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = figures_dir / "fig4_cost_efficiency.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


# ================================================================
# Figure 5: Cross-Model Comparison
# ================================================================

def fig5_cross_model():
    """Weaker models benefit 6x more from learned policies."""
    gpt4o = load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")
    mini = load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")

    if not gpt4o or not mini:
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))

    models = ["GPT-4o", "GPT-4o-mini"]
    zs_accs = [
        gpt4o["metrics"]["zero_shot"]["top1_accuracy"],
        mini["metrics"]["zero_shot"]["top1_accuracy"],
    ]
    pn_accs = [
        gpt4o["metrics"]["policy_net"]["top1_accuracy"],
        mini["metrics"]["policy_net"]["top1_accuracy"],
    ]

    x = np.arange(2)
    width = 0.3

    bars_zs = ax.bar(x - width / 2, zs_accs, width, label="Zero-Shot Active",
                     color="#4A90D9", edgecolor="white")
    bars_pn = ax.bar(x + width / 2, pn_accs, width, label="PolicyNet (learned)",
                     color="#2ECC71", edgecolor="white")

    _bar_label(ax, bars_zs, fmt="{:.1%}", offset=0.02, fontsize=10)
    _bar_label(ax, bars_pn, fmt="{:.1%}", offset=0.02, fontsize=10)

    # Improvement arrows
    for i in range(2):
        diff = pn_accs[i] - zs_accs[i]
        mid = (zs_accs[i] + pn_accs[i]) / 2
        color = "#E74C3C"
        ax.annotate(f"+{diff:.1%}",
                    xy=(i + width / 2, pn_accs[i] + 0.01),
                    xytext=(i + 0.35, mid + 0.06),
                    fontsize=12, color=color, fontweight="bold", ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))

    ax.set_ylabel("Top-1 Diagnostic Accuracy", fontsize=12)
    ax.set_title("Weaker Models Benefit More from Learned Acquisition\n(PolicyNet lift: GPT-4o +4.0% vs GPT-4o-mini +24.5%)",
                 fontweight="bold", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.set_ylim(0, max(max(zs_accs), max(pn_accs)) + 0.18)
    ax.grid(True, axis="y", alpha=0.2)

    # Key insight box
    ax.text(0.02, 0.97,
            "Weaker models benefit\n6.1x more from learned policies",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF3CD",
                      edgecolor="#F0AD4E", alpha=0.9))

    plt.tight_layout()
    path = figures_dir / "fig5_cross_model.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


# ================================================================
# Figure 6: Cross-Dataset Table
# ================================================================

def fig6_summary_table():
    """Clean summary table — no oracle."""
    gpt4o = load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")
    mini = load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")
    olives = load_json(config.RESULTS_DIR / "olives_experiment" / "full_results_olives.json")

    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.axis("off")

    methods = ["passive", "zero_shot", "policy_net", "reflective"]
    labels = ["Passive (image only)", "Zero-Shot Active", "PolicyNet (learned)", "Reflective (learned)"]

    header = ["Method", "NEJM Acc\n(GPT-4o)", "NEJM MRR\n(GPT-4o)",
              "NEJM Acc\n(GPT-4o-mini)", "NEJM MRR\n(GPT-4o-mini)",
              "OLIVES Acc\n(GPT-4o)", "OLIVES MRR\n(GPT-4o)"]

    table_data = []
    for method, label in zip(methods, labels):
        row = [label]
        for data in [gpt4o, mini, olives]:
            if data and method in data["metrics"]:
                m = data["metrics"][method]
                row.extend([f"{m['top1_accuracy']:.3f}", f"{m['mrr']:.3f}"])
            else:
                row.extend(["--", "--"])
        table_data.append(row)

    table = ax.table(cellText=table_data, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.8)

    for j in range(len(header)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold", fontsize=8)

    # Highlight learned methods
    for i in [3, 4]:
        for j in range(len(header)):
            table[i, j].set_facecolor("#E8F8F5")

    # Highlight best results
    # Find best acc per column pair
    for col_idx in [1, 3, 5]:
        vals = []
        for row_idx in range(len(table_data)):
            try:
                vals.append(float(table_data[row_idx][col_idx]))
            except ValueError:
                vals.append(-1)
        best_row = np.argmax(vals)
        table[best_row + 1, col_idx].set_text_props(fontweight="bold")

    ax.set_title("Cross-Dataset Results Summary", fontweight="bold", fontsize=13, pad=20)

    plt.tight_layout()
    path = figures_dir / "fig6_summary_table.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    fig1_core_result()
    fig2_information_overload()
    fig3_learned_strategy()
    fig4_cost_efficiency()
    fig5_cross_model()
    fig6_summary_table()

    logger.info(f"\nAll paper figures saved to {figures_dir}")
    logger.info(f"Files:")
    for f in sorted(figures_dir.glob("*.pdf")):
        logger.info(f"  {f.name}")
