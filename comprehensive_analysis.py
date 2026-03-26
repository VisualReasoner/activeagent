"""
Comprehensive analysis for the ActiveMedAgent paper.

Produces:
  1. PolicyNet weight analysis — what strategies did the MLP learn?
  2. Cost-normalized efficiency — accuracy per channel, Pareto frontier
  3. Active-beats-oracle analysis — when does selective acquisition win?
  4. Cross-model comparison — GPT-4o vs GPT-4o-mini
  5. Full experiment report with all figures
"""
import json
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

import config
from policy import PolicyNetwork
from trajectory import Trajectory, TrajectoryStep
from statistical_tests import wilson_ci, paired_bootstrap_test, mcnemar_test

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.size"] = 11

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

figures_dir = config.RESULTS_DIR / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)


def load_json(path):
    if Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return None


# ================================================================
# 1. PolicyNet Weight Analysis
# ================================================================

def analyze_policy_net():
    """Inspect what the PolicyNet MLP learned."""
    logger.info("\n" + "=" * 70)
    logger.info("POLICYNET WEIGHT ANALYSIS")
    logger.info("=" * 70)

    # Load trajectories to rebuild the policy
    traj_path = config.RESULTS_DIR / "full_experiment" / "trajectories_nejm.json"
    if not traj_path.exists():
        logger.warning("No trajectories found")
        return

    with open(traj_path) as f:
        raw = json.load(f)
    trajectories = []
    for t in raw:
        steps = [TrajectoryStep(**s) for s in t.pop("steps")]
        trajectories.append(Trajectory(**t, steps=steps))

    all_channels = set()
    all_datasets = set()
    for traj in trajectories:
        all_datasets.add(traj.dataset)
        for step in traj.steps:
            all_channels.update(step.available_channels)
            if step.action != "COMMIT":
                all_channels.add(step.action)

    pnet = PolicyNetwork(sorted(all_channels), sorted(all_datasets), hidden_dim=32)
    pnet.train(trajectories, lr=0.01, n_epochs=200, reward_temperature=2.0)

    channels = pnet.all_channels
    datasets = pnet.all_datasets

    logger.info(f"\nModel architecture: {pnet.input_dim} -> 32 -> {pnet.output_dim}")
    logger.info(f"Channels: {channels}")
    logger.info(f"Total parameters: {pnet.W1.size + pnet.b1.size + pnet.W2.size + pnet.b2.size}")

    # ---- Analyze channel preferences at different states ----
    logger.info(f"\n--- Channel Selection Preferences ---")

    # Simulate different acquisition states
    scenarios = [
        ("Start (nothing acquired, low confidence)", [], 0.3, 0.1, 0),
        ("Start (nothing acquired, high confidence)", [], 0.7, 0.5, 0),
        ("After 1 channel (low confidence)", ["chief_complaint"], 0.35, 0.15, 1),
        ("After 1 channel (high confidence)", ["chief_complaint"], 0.75, 0.55, 1),
        ("After 2 channels (low confidence)", ["chief_complaint", "exam_findings"], 0.4, 0.2, 2),
    ]

    preference_data = []

    for desc, acquired, top1_conf, top2_conf, step in scenarios:
        features = pnet.featurize("nejm", acquired, top1_conf, top2_conf, step)
        available = [ch for ch in channels if ch not in acquired]
        probs = pnet.predict(features, available)

        if probs:
            sorted_probs = sorted(probs.items(), key=lambda x: -x[1])
            logger.info(f"\n  {desc}:")
            for ch, p in sorted_probs:
                bar = "#" * int(p * 40)
                logger.info(f"    {ch:<25} {p:.3f} {bar}")
            preference_data.append((desc, sorted_probs))

    # ---- Analyze what features matter most ----
    logger.info(f"\n--- Feature Importance (W1 norms) ---")
    w1_norms = np.abs(pnet.W1).mean(axis=1)  # Mean absolute weight per input feature

    feature_names = []
    for ch in channels:
        feature_names.append(f"acq:{ch}")
    for ds in datasets:
        feature_names.append(f"ds:{ds}")
    feature_names.extend(["top1_conf", "conf_gap", "step_norm"])

    importance = list(zip(feature_names, w1_norms))
    importance.sort(key=lambda x: -x[1])

    logger.info(f"  {'Feature':<30} {'Importance':>10}")
    logger.info(f"  {'-'*42}")
    for name, imp in importance:
        bar = "#" * int(imp * 20 / max(w1_norms))
        logger.info(f"  {name:<30} {imp:>9.4f} {bar}")

    # ---- Generate figure ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Channel preferences at start
    ax = axes[0]
    if preference_data:
        start_probs = preference_data[0][1]  # First scenario
        ch_names = [p[0].replace("_", "\n") for p in start_probs]
        ch_vals = [p[1] for p in start_probs]
        colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(ch_names)))
        bars = ax.barh(range(len(ch_names)), ch_vals, color=colors, edgecolor="white")
        ax.set_yticks(range(len(ch_names)))
        ax.set_yticklabels(ch_names, fontsize=9)
        ax.set_xlabel("Selection Probability")
        ax.set_title("(a) PolicyNet Channel Preferences\n(initial state, low confidence)", fontweight="bold")
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)
        for i, v in enumerate(ch_vals):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)

    # Right: Feature importance
    ax = axes[1]
    top_features = importance[:10]
    f_names = [f[0].replace("acq:", "Acquired:\n").replace("ds:", "Dataset:\n") for f in top_features]
    f_vals = [f[1] for f in top_features]
    colors = ["#E07A5F" if "conf" in f[0] or "step" in f[0] else "#4A90D9" for f in top_features]
    bars = ax.barh(range(len(f_names)), f_vals, color=colors, edgecolor="white")
    ax.set_yticks(range(len(f_names)))
    ax.set_yticklabels(f_names, fontsize=8)
    ax.set_xlabel("Mean |Weight| (Feature Importance)")
    ax.set_title("(b) What Drives Acquisition Decisions?\n(input feature importance)", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    path = figures_dir / "fig_policynet_analysis.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"\nSaved {path}")

    return preference_data, importance


# ================================================================
# 2. Cost-Normalized Efficiency
# ================================================================

def cost_efficiency_analysis():
    """Accuracy per channel acquired — the Pareto efficiency story."""
    logger.info("\n" + "=" * 70)
    logger.info("COST-NORMALIZED EFFICIENCY ANALYSIS")
    logger.info("=" * 70)

    # Collect all results
    sources = {
        "NEJM (GPT-4o)": load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json"),
        "NEJM (GPT-4o-mini)": load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json"),
        "OLIVES (GPT-4o)": load_json(config.RESULTS_DIR / "olives_experiment" / "full_results_olives.json"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ---- Left: Accuracy vs Channels (Pareto frontier) ----
    ax = axes[0]
    markers = {"passive": "o", "zero_shot": "s", "fixed_order": "^",
               "icl": "D", "policy_net": "P", "reflective": "h", "oracle": "*"}
    method_colors = {"passive": "#999", "zero_shot": "#4A90D9", "fixed_order": "#7B68EE",
                     "icl": "#E07A5F", "policy_net": "#F2994A", "reflective": "#81B29A", "oracle": "#333"}

    all_points = []

    for source_name, data in sources.items():
        if not data:
            continue
        metrics = data["metrics"]
        is_mini = "mini" in source_name

        for method in ["passive", "zero_shot", "fixed_order", "icl", "policy_net", "reflective", "oracle"]:
            if method not in metrics:
                continue
            m = metrics[method]
            acc = m["top1_accuracy"]
            ch = m.get("mean_channels_acquired", 0)
            mrr = m["mrr"]

            all_points.append({
                "source": source_name, "method": method,
                "acc": acc, "mrr": mrr, "channels": ch,
            })

            if not is_mini:  # Plot GPT-4o points
                label = f"{method}" if "NEJM" in source_name and "mini" not in source_name else None
                ax.scatter(ch, acc, marker=markers.get(method, "o"),
                          color=method_colors.get(method, "#999"),
                          s=100, zorder=5, label=label, edgecolors="white", linewidth=0.5)

    ax.set_xlabel("Mean Channels Acquired (Cost)")
    ax.set_ylabel("Top-1 Accuracy")
    ax.set_title("(a) Accuracy vs Information Cost\n(GPT-4o, both datasets)", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # ---- Right: Efficiency per channel ----
    ax = axes[1]

    efficiency_data = []
    for source_name, data in sources.items():
        if not data:
            continue
        m = data["metrics"]
        passive_mrr = m["passive"]["mrr"]

        for method in ["zero_shot", "fixed_order", "icl", "policy_net", "reflective"]:
            if method not in m:
                continue
            mrr_gain = m[method]["mrr"] - passive_mrr
            ch = m[method].get("mean_channels_acquired", 1)
            if ch > 0:
                eff = mrr_gain / ch
            else:
                eff = 0
            efficiency_data.append({
                "source": source_name, "method": method,
                "mrr_gain": mrr_gain, "channels": ch, "efficiency": eff,
            })

    # Group by method, compute mean efficiency across sources
    method_effs = defaultdict(list)
    for e in efficiency_data:
        method_effs[e["method"]].append(e["efficiency"])

    methods_sorted = sorted(method_effs.keys(), key=lambda m: -np.mean(method_effs[m]))
    means = [np.mean(method_effs[m]) for m in methods_sorted]
    stds = [np.std(method_effs[m]) for m in methods_sorted]

    colors = [method_colors.get(m, "#999") for m in methods_sorted]
    bars = ax.bar(range(len(methods_sorted)), means, yerr=stds, capsize=4,
                  color=colors, edgecolor="white")
    ax.set_xticks(range(len(methods_sorted)))
    ax.set_xticklabels([m.replace("_", "\n") for m in methods_sorted], fontsize=9)
    ax.set_ylabel("MRR Gain per Channel")
    ax.set_title("(b) Information Efficiency\n(MRR improvement per channel acquired)", fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, max(val, 0) + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    logger.info(f"\n{'Method':<18} {'MRR Gain/Ch':>12} {'Channels':>10}")
    logger.info("-" * 42)
    for m, mean_eff in zip(methods_sorted, means):
        avg_ch = np.mean([e["channels"] for e in efficiency_data if e["method"] == m])
        logger.info(f"  {m:<18} {mean_eff:>11.4f} {avg_ch:>9.1f}")

    plt.tight_layout()
    path = figures_dir / "fig_cost_efficiency.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"\nSaved {path}")


# ================================================================
# 3. Active-Beats-Oracle Analysis
# ================================================================

def active_beats_oracle_analysis():
    """Find and characterize cases where selective acquisition outperforms oracle."""
    logger.info("\n" + "=" * 70)
    logger.info("ACTIVE-BEATS-ORACLE ANALYSIS")
    logger.info("=" * 70)

    # Use the extended NEJM results (GPT-4o, 50 cases)
    data = load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")
    large = load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")

    results = {}

    for label, d in [("GPT-4o", data), ("GPT-4o-mini", large)]:
        if not d:
            continue
        m = d["metrics"]
        n = d["config"]["n_test"]

        # Compare each active method to oracle
        oracle_acc = m["oracle"]["top1_accuracy"]
        passive_acc = m["passive"]["top1_accuracy"]
        oracle_mrr = m["oracle"]["mrr"]
        passive_mrr = m["passive"]["mrr"]

        logger.info(f"\n--- {label} ---")
        logger.info(f"  Passive:  Acc={passive_acc:.3f}, MRR={passive_mrr:.3f}")
        logger.info(f"  Oracle:   Acc={oracle_acc:.3f}, MRR={oracle_mrr:.3f}")
        logger.info(f"  Gap:      Acc={oracle_acc - passive_acc:+.3f}, MRR={oracle_mrr - passive_mrr:+.3f}")

        for method in ["zero_shot", "icl", "policy_net", "reflective"]:
            if method not in m:
                continue
            method_acc = m[method]["top1_accuracy"]
            method_mrr = m[method]["mrr"]
            method_ch = m[method].get("mean_channels_acquired", 0)
            oracle_ch = m["oracle"].get("mean_channels_acquired", 5)

            # Compute cost-adjusted comparison
            acc_ratio = method_acc / oracle_acc if oracle_acc > 0 else 0
            cost_ratio = method_ch / oracle_ch if oracle_ch > 0 else 0
            cost_adjusted = acc_ratio / cost_ratio if cost_ratio > 0 else 0

            beats_oracle_acc = method_acc > oracle_acc
            beats_oracle_mrr = method_mrr > oracle_mrr

            logger.info(f"\n  {method}:")
            logger.info(f"    Acc={method_acc:.3f}, MRR={method_mrr:.3f}")
            logger.info(f"    Channels: {method_ch:.1f} vs Oracle {oracle_ch:.0f} ({cost_ratio:.1%} of cost)")
            logger.info(f"    Acc ratio: {acc_ratio:.1%} of Oracle at {cost_ratio:.1%} of cost")
            logger.info(f"    Cost-adjusted score: {cost_adjusted:.2f} (>1.0 means better than oracle per channel)")
            if beats_oracle_acc:
                logger.info(f"    ** BEATS ORACLE on accuracy! **")
            if beats_oracle_mrr:
                logger.info(f"    ** BEATS ORACLE on MRR! **")

        results[label] = {
            "passive_acc": passive_acc, "oracle_acc": oracle_acc,
            "passive_mrr": passive_mrr, "oracle_mrr": oracle_mrr,
        }

    # ---- Information Overload Figure ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Cost-adjusted performance across methods and models
    ax = axes[0]
    methods = ["zero_shot", "policy_net"]
    model_labels = []
    model_data = []

    for label, d in [("GPT-4o", data), ("GPT-4o-mini", large)]:
        if not d:
            continue
        m = d["metrics"]
        oracle_acc = m["oracle"]["top1_accuracy"]
        oracle_ch = m["oracle"].get("mean_channels_acquired", 5)

        for method in methods:
            if method not in m:
                continue
            method_acc = m[method]["top1_accuracy"]
            method_ch = m[method].get("mean_channels_acquired", 0)
            acc_ratio = method_acc / oracle_acc if oracle_acc > 0 else 0
            cost_ratio = method_ch / oracle_ch if oracle_ch > 0 else 0
            cost_adj = acc_ratio / cost_ratio if cost_ratio > 0 else 0

            model_labels.append(f"{method}\n({label.split()[0]})")
            model_data.append({
                "acc_pct": acc_ratio * 100,
                "cost_pct": cost_ratio * 100,
                "cost_adj": cost_adj,
                "method": method,
                "model": label,
            })

    x = np.arange(len(model_labels))
    width = 0.35
    acc_pcts = [d["acc_pct"] for d in model_data]
    cost_pcts = [d["cost_pct"] for d in model_data]

    bars1 = ax.bar(x - width/2, acc_pcts, width, label="% of Oracle Accuracy",
                   color="#4A90D9", edgecolor="white")
    bars2 = ax.bar(x + width/2, cost_pcts, width, label="% of Oracle Cost",
                   color="#E07A5F", edgecolor="white")

    ax.axhline(y=100, color="gray", linestyle="--", alpha=0.5, label="Oracle baseline")
    ax.set_ylabel("Percentage of Oracle (%)")
    ax.set_title("(a) Accuracy vs Cost Relative to Oracle", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars1, acc_pcts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=7)
    for bar, val in zip(bars2, cost_pcts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=7)

    # Right: The information overload effect
    ax = axes[1]
    # Show that zero-shot with mini is WORSE than passive
    # but PolicyNet fixes it
    if large:
        m = large["metrics"]
        methods_plot = ["passive", "zero_shot", "policy_net", "oracle"]
        labels_plot = ["Passive\n(0 ch)", "Zero-Shot\n(2.2 ch)", "PolicyNet\n(3.0 ch)", "Oracle\n(5 ch)"]
        accs = [m[method]["top1_accuracy"] for method in methods_plot]
        mrrs = [m[method]["mrr"] for method in methods_plot]
        n_test = large["config"]["n_test"]

        x = np.arange(len(methods_plot))
        colors = ["#cccccc", "#E07A5F", "#81B29A", "#333333"]

        # CIs
        errs = []
        for acc in accs:
            nc = int(round(acc * n_test))
            lo, hi = wilson_ci(nc, n_test)
            errs.append([acc - lo, hi - acc])
        errs = np.array(errs).T

        bars = ax.bar(x, accs, color=colors, edgecolor="white", width=0.6,
                      yerr=errs, capsize=4, error_kw={"linewidth": 0.8})

        for bar, acc, mrr in zip(bars, accs, mrrs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f"Acc={acc:.3f}\nMRR={mrr:.3f}", ha="center", va="bottom", fontsize=8)

        # Arrow showing the problem and fix
        ax.annotate("Information\noverload",
                    xy=(1, accs[1] - 0.02), xytext=(0.5, accs[1] - 0.08),
                    fontsize=8, color="#E07A5F", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#E07A5F"))
        ax.annotate("Learned policy\nfixes it",
                    xy=(2, accs[2] + 0.02), xytext=(2.5, accs[2] + 0.1),
                    fontsize=8, color="#81B29A", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#81B29A"))

        ax.set_ylabel("Top-1 Accuracy")
        ax.set_title("(b) Information Overload Effect\n(GPT-4o-mini: more info can HURT)", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels_plot, fontsize=9)
        ax.set_ylim(0, max(accs) + 0.2)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = figures_dir / "fig_active_vs_oracle.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"\nSaved {path}")


# ================================================================
# 4. Cross-Model Comparison
# ================================================================

def cross_model_analysis():
    """Compare GPT-4o vs GPT-4o-mini to show model-dependent acquisition effects."""
    logger.info("\n" + "=" * 70)
    logger.info("CROSS-MODEL COMPARISON")
    logger.info("=" * 70)

    gpt4o = load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")
    mini = load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")

    if not gpt4o or not mini:
        logger.warning("Missing cross-model data")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    methods = ["passive", "zero_shot", "policy_net", "oracle"]
    labels = ["Passive", "Zero-Shot\nActive", "PolicyNet\n(learned)", "Oracle"]
    x = np.arange(len(methods))
    width = 0.35

    gpt4o_accs = [gpt4o["metrics"].get(m, {}).get("top1_accuracy", 0) for m in methods]
    mini_accs = [mini["metrics"].get(m, {}).get("top1_accuracy", 0) for m in methods]

    bars1 = ax.bar(x - width/2, gpt4o_accs, width, label="GPT-4o",
                   color="#3D405B", edgecolor="white")
    bars2 = ax.bar(x + width/2, mini_accs, width, label="GPT-4o-mini",
                   color="#81B29A", edgecolor="white")

    for bar, val in zip(bars1, gpt4o_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(bars2, mini_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    # Draw the "PolicyNet lift" arrows
    # For mini: zero_shot -> policy_net
    mini_zs = mini_accs[1]
    mini_pn = mini_accs[2]
    ax.annotate("", xy=(2 + width/2, mini_pn), xytext=(1 + width/2, mini_zs),
                arrowprops=dict(arrowstyle="->", color="#E07A5F", lw=2))
    ax.text(1.8 + width/2, (mini_zs + mini_pn) / 2,
            f"+{mini_pn - mini_zs:.1%}", fontsize=10, color="#E07A5F", fontweight="bold")

    ax.set_ylabel("Top-1 Accuracy")
    ax.set_title("Cross-Model Comparison: Learned Policy Impact\n(weaker models benefit MORE from learned acquisition)",
                 fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, max(max(gpt4o_accs), max(mini_accs)) + 0.12)

    plt.tight_layout()
    path = figures_dir / "fig_cross_model.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {path}")

    # Print the key insight
    gpt4o_lift = gpt4o_accs[2] - gpt4o_accs[1]  # policy_net - zero_shot
    mini_lift = mini_accs[2] - mini_accs[1]
    logger.info(f"\nKey insight:")
    logger.info(f"  GPT-4o:      PolicyNet lift = {gpt4o_lift:+.3f} acc over zero-shot")
    logger.info(f"  GPT-4o-mini: PolicyNet lift = {mini_lift:+.3f} acc over zero-shot")
    logger.info(f"  Weaker models benefit {mini_lift/max(gpt4o_lift, 0.001):.1f}x more from learned policies")


# ================================================================
# 5. Comprehensive Summary Table
# ================================================================

def generate_summary_table():
    """Generate the paper's main results table."""
    logger.info("\n" + "=" * 70)
    logger.info("COMPREHENSIVE RESULTS TABLE")
    logger.info("=" * 70)

    sources = [
        ("NEJM (GPT-4o)", load_json(config.RESULTS_DIR / "extended_analysis" / "extended_results_nejm.json")),
        ("NEJM (GPT-4o-mini)", load_json(config.RESULTS_DIR / "large_scale" / "large_scale_results.json")),
        ("OLIVES (GPT-4o)", load_json(config.RESULTS_DIR / "olives_experiment" / "full_results_olives.json")),
    ]

    methods = ["passive", "zero_shot", "fixed_order", "icl", "policy_net", "reflective", "oracle"]
    method_labels = {
        "passive": "Passive (image only)",
        "zero_shot": "Zero-Shot Active",
        "fixed_order": "Fixed Order",
        "icl": "ICL (learned)",
        "policy_net": "PolicyNet (learned)",
        "reflective": "Reflective (learned)",
        "oracle": "Oracle (all info)",
    }

    # Print table
    header = f"{'Method':<25}"
    for name, _ in sources:
        header += f" {'Acc':>7} {'MRR':>7} {'AE':>6} |"
    logger.info(f"\n  {header}")
    logger.info(f"  {'-' * len(header)}")

    source_header = f"{'':25}"
    for name, _ in sources:
        short = name.split("(")[0].strip()
        model = name.split("(")[1].rstrip(")") if "(" in name else ""
        source_header += f" {short + ' ' + model:>22} |"

    for method in methods:
        row = f"  {method_labels.get(method, method):<25}"
        for name, data in sources:
            if not data or method not in data["metrics"]:
                row += f" {'--':>7} {'--':>7} {'--':>6} |"
                continue
            m = data["metrics"][method]
            acc = m["top1_accuracy"]
            mrr = m["mrr"]
            passive_mrr = data["metrics"]["passive"]["mrr"]
            oracle_mrr = data["metrics"]["oracle"]["mrr"]
            gap = oracle_mrr - passive_mrr
            ae = (mrr - passive_mrr) / gap if abs(gap) > 1e-8 else 0
            row += f" {acc:>6.3f} {mrr:>6.3f} {ae:>5.2f} |"
        logger.info(row)

    logger.info(f"\n  Key: Acc = Top-1 Accuracy, MRR = Mean Reciprocal Rank, AE = Acquisition Efficiency")


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    analyze_policy_net()
    cost_efficiency_analysis()
    active_beats_oracle_analysis()
    cross_model_analysis()
    generate_summary_table()

    logger.info(f"\n{'='*70}")
    logger.info("ALL ANALYSES COMPLETE")
    logger.info(f"Figures saved to: {figures_dir}")
    logger.info(f"{'='*70}")
