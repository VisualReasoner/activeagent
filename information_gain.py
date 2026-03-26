"""
Information-theoretic computation for ActiveMedAgent.

Provides grounded entropy and expected information gain (EIG) computation
from the agent's reported probability distributions. This transforms the
"information-theoretic framing" from a prompt label into actual computation.

Key concepts:
  - Belief State: The agent's probability distribution over candidate diagnoses
  - Shannon Entropy: H(p) = -sum(p_i * log2(p_i)) — measures diagnostic uncertainty
  - Information Gain: H(before) - H(after) — how much a channel reduced uncertainty
  - Expected Information Gain (EIG): Estimated reduction in entropy from acquiring a channel
  - Value of Information (VoI): Whether acquiring more data is worth the cost

No training required — these are computed analytically from the probability
distributions the agent reports through tool calls at each step.
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BeliefState:
    """
    The agent's probability distribution over candidate diagnoses at a given step.

    Extracted directly from the tool call's `current_differential` parameter,
    so no parsing heuristics are needed.
    """
    step: int
    distribution: dict[str, float]  # {diagnosis_name: probability}
    entropy: float = 0.0
    channel_acquired: str | None = None

    def __post_init__(self):
        self.entropy = compute_entropy(self.distribution)


@dataclass
class BeliefTrajectory:
    """
    Full trajectory of belief states across the acquisition process.

    Tracks how the agent's uncertainty evolves as it acquires information,
    enabling information-theoretic analysis of acquisition quality.
    """
    case_id: str
    states: list[BeliefState] = field(default_factory=list)

    @property
    def initial_entropy(self) -> float:
        return self.states[0].entropy if self.states else 0.0

    @property
    def final_entropy(self) -> float:
        return self.states[-1].entropy if self.states else 0.0

    @property
    def total_information_gain(self) -> float:
        """Total reduction in entropy across all acquisitions."""
        return self.initial_entropy - self.final_entropy

    @property
    def per_step_information_gain(self) -> list[float]:
        """Information gain at each acquisition step."""
        gains = []
        for i in range(1, len(self.states)):
            gains.append(self.states[i - 1].entropy - self.states[i].entropy)
        return gains

    @property
    def entropy_trajectory(self) -> list[float]:
        """Entropy at each step."""
        return [s.entropy for s in self.states]

    @property
    def information_efficiency(self) -> float:
        """
        Information efficiency: actual IG / maximum possible IG.

        Maximum possible IG is going from initial entropy to 0 (perfect certainty).
        Returns ratio in [0, 1].
        """
        if self.initial_entropy < 1e-10:
            return 1.0  # Already certain
        return self.total_information_gain / self.initial_entropy

    def get_channel_information_values(self) -> dict[str, float]:
        """Map each acquired channel to its observed information gain."""
        values = {}
        for i in range(1, len(self.states)):
            ch = self.states[i].channel_acquired
            if ch:
                values[ch] = self.states[i - 1].entropy - self.states[i].entropy
        return values


# ============================================================
# Core Computations
# ============================================================

def compute_entropy(distribution: dict[str, float]) -> float:
    """
    Shannon entropy H(p) = -sum(p_i * log2(p_i)) in bits.

    Handles edge cases: p=0 contributes 0, normalizes if sum != 1.
    """
    probs = np.array(list(distribution.values()), dtype=np.float64)

    # Normalize if needed (VLM probabilities may not sum exactly to 1)
    total = probs.sum()
    if total < 1e-10:
        return 0.0
    probs = probs / total

    # Compute entropy, handling p=0
    entropy = 0.0
    for p in probs:
        if p > 1e-15:
            entropy -= p * math.log2(p)
    return entropy


def compute_kl_divergence(p: dict[str, float], q: dict[str, float]) -> float:
    """
    KL divergence D_KL(p || q) = sum(p_i * log2(p_i / q_i)).

    Measures how much the belief shifted from q (prior) to p (posterior).
    """
    all_keys = set(list(p.keys()) + list(q.keys()))
    p_arr = np.array([p.get(k, 1e-10) for k in all_keys], dtype=np.float64)
    q_arr = np.array([q.get(k, 1e-10) for k in all_keys], dtype=np.float64)

    # Normalize
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()

    # Smoothing to avoid log(0)
    q_arr = np.maximum(q_arr, 1e-10)

    kl = 0.0
    for pi, qi in zip(p_arr, q_arr):
        if pi > 1e-15:
            kl += pi * math.log2(pi / qi)
    return kl


def estimate_expected_information_gain(
    current_distribution: dict[str, float],
    channel_name: str,
    expected_impact: dict[str, str],
    candidates: list[str],
) -> float:
    """
    Estimate expected information gain (EIG) for a candidate channel.

    Uses the agent's stated expected_impact (from tool call) to estimate
    how much the entropy would decrease. This is a lightweight approximation:
    we model two scenarios (positive/negative finding) and compute the
    expected entropy reduction.

    Args:
        current_distribution: Current belief state
        channel_name: Channel being evaluated
        expected_impact: {"if_positive": diagnosis_name, "if_negative": diagnosis_name}
        candidates: All candidate diagnoses

    Returns:
        Estimated information gain in bits
    """
    current_entropy = compute_entropy(current_distribution)

    # Model the positive scenario: the indicated diagnosis gets boosted
    pos_target = expected_impact.get("if_positive", "")
    neg_target = expected_impact.get("if_negative", "")

    # Estimate posterior distributions under each scenario
    pos_posterior = _shift_belief(current_distribution, pos_target, boost=0.3)
    neg_posterior = _shift_belief(current_distribution, neg_target, boost=0.3)

    # Weight scenarios by current probability of the positive-target diagnosis
    p_positive = current_distribution.get(pos_target, 0.5)
    p_negative = 1.0 - p_positive

    expected_posterior_entropy = (
        p_positive * compute_entropy(pos_posterior)
        + p_negative * compute_entropy(neg_posterior)
    )

    eig = current_entropy - expected_posterior_entropy
    return max(0.0, eig)  # EIG should be non-negative


def _shift_belief(
    distribution: dict[str, float],
    target: str,
    boost: float = 0.3,
) -> dict[str, float]:
    """
    Shift probability mass toward a target diagnosis.

    Simple model: add `boost` to target, renormalize.
    Used for EIG estimation only.
    """
    result = dict(distribution)

    # Find best matching key (case-insensitive)
    matched_key = None
    target_lower = target.lower().strip()
    for key in result:
        if target_lower in key.lower() or key.lower() in target_lower:
            matched_key = key
            break

    if matched_key is None:
        return result

    result[matched_key] = result.get(matched_key, 0.0) + boost

    # Renormalize
    total = sum(result.values())
    if total > 0:
        result = {k: v / total for k, v in result.items()}

    return result


# ============================================================
# Stopping Criterion: When Has the Agent Gathered Enough?
# ============================================================

def should_commit(
    trajectory: BeliefTrajectory,
    available_channels: list[str],
    min_steps: int = 0,
) -> tuple[bool, str]:
    """
    Principled stopping criterion based on the agent's belief trajectory.

    CRITICAL DESIGN PRINCIPLE: Never trust raw VLM probabilities from a
    single observation. Weaker models (GPT-4o-mini) routinely assign 0.85
    to wrong diagnoses after seeing just one image. Stopping criteria must
    be grounded in OBSERVED BELIEF DYNAMICS (how beliefs changed after
    seeing evidence), not in the raw probability the VLM reports.

    Three conditions, all requiring evidence of belief stability:

    1. CONVERGENCE: The last acquisition produced negligible IG (< 0.05 bits).
       Requires >= 2 belief states. If new evidence doesn't change the
       agent's mind, further evidence probably won't either.

    2. CONFIRMED DOMINANCE: The top diagnosis has probability >= 0.90 AND
       the gap to #2 is >= 0.40, AND the agent has acquired >= 2 channels.
       Raw first-impression confidence is meaningless — dominance only
       counts after the belief has SURVIVED multiple evidence updates.

    3. DIMINISHING RETURNS: The last 2 acquisitions both had IG < 0.1 bits.
       Requires >= 3 belief states. The agent hit a plateau.

    Returns:
        (should_commit: bool, reason: str)
    """
    n_states = len(trajectory.states)

    if n_states < max(1, min_steps):
        return False, "min_steps not reached"

    if not trajectory.states:
        return False, "no belief states yet"

    # Count actual acquisitions (states with a channel acquired)
    n_acquired = sum(
        1 for s in trajectory.states if s.channel_acquired is not None
    )

    latest = trajectory.states[-1]
    dist = latest.distribution

    if not dist:
        return False, "empty distribution"

    # Normalize
    total = sum(dist.values())
    if total < 1e-10:
        return False, "zero distribution"
    probs = sorted(dist.values(), reverse=True)
    probs = [p / total for p in probs]

    top1_prob = probs[0] if probs else 0
    top2_prob = probs[1] if len(probs) > 1 else 0
    gap = top1_prob - top2_prob

    # Condition 1: CONVERGENCE — last step had negligible IG
    # Requires at least 2 states (before/after an acquisition)
    if n_states >= 2:
        last_ig = (
            trajectory.states[-2].entropy - trajectory.states[-1].entropy
        )
        if last_ig < 0.05 and n_acquired >= 1:
            return True, (
                f"convergence: last IG={last_ig:.3f} bits < 0.05 threshold "
                f"(after {n_acquired} acquisition(s))"
            )

    # Condition 2: CONFIRMED DOMINANCE — high confidence AFTER evidence
    # Must have acquired >= 2 channels. A first-impression 0.85 is not
    # dominance — it's overconfidence. True dominance is when the belief
    # stays dominant after being tested by new evidence.
    if n_acquired >= 2 and top1_prob >= 0.90 and gap >= 0.40:
        return True, (
            f"confirmed dominance: top1={top1_prob:.2f}, gap={gap:.2f} "
            f"(after {n_acquired} acquisitions)"
        )

    # Condition 3: DIMINISHING RETURNS — last 2 acquisitions both low IG
    # Requires at least 3 states
    if n_states >= 3:
        ig_n1 = trajectory.states[-3].entropy - trajectory.states[-2].entropy
        ig_n2 = trajectory.states[-2].entropy - trajectory.states[-1].entropy
        if ig_n1 < 0.1 and ig_n2 < 0.1 and n_acquired >= 2:
            return True, (
                f"diminishing returns: last 2 IGs={ig_n1:.3f}, {ig_n2:.3f} "
                f"(after {n_acquired} acquisitions)"
            )

    # No remaining channels
    if not available_channels:
        return True, "no channels remaining"

    return False, "continue acquiring"


def compute_value_of_information(
    trajectory: BeliefTrajectory,
    n_remaining_channels: int,
) -> float:
    """
    Estimate the value of continuing to acquire information.

    Uses the trajectory's IG history to extrapolate whether the next
    acquisition would be worth it. Returns a score in [0, 1]:
      - Near 0: little value in continuing (should commit)
      - Near 1: high value in continuing (should acquire)

    Method: weighted average of recent IG values, normalized by initial
    entropy. Decays with the number of remaining channels (diminishing
    marginal returns).
    """
    if not trajectory.states or n_remaining_channels == 0:
        return 0.0

    per_step_ig = trajectory.per_step_information_gain
    if not per_step_ig:
        return 0.5  # No history — uncertain, lean toward acquiring

    initial_h = trajectory.initial_entropy
    if initial_h < 1e-10:
        return 0.0  # Already certain

    # Exponentially-weighted recent IG (most recent steps matter more)
    weights = [0.5 ** i for i in range(len(per_step_ig))]
    weights.reverse()  # Most recent gets highest weight
    weighted_ig = sum(w * ig for w, ig in zip(weights, per_step_ig))
    weighted_ig /= sum(weights)

    # Normalize by initial entropy
    normalized_ig = weighted_ig / initial_h

    # Discount by remaining channels (diminishing returns)
    total_channels = len(trajectory.states) + n_remaining_channels
    progress = len(trajectory.states) / total_channels
    discount = 1.0 - (progress * 0.5)  # Mild discount as we acquire more

    voi = normalized_ig * discount
    return max(0.0, min(1.0, voi))


# ============================================================
# Aggregate Information-Theoretic Metrics
# ============================================================

def compute_information_metrics(trajectories: list[BeliefTrajectory]) -> dict:
    """
    Compute aggregate information-theoretic metrics across cases.

    Returns:
        dict with:
          - mean_initial_entropy: Average starting uncertainty
          - mean_final_entropy: Average ending uncertainty
          - mean_total_ig: Average total information gain
          - mean_info_efficiency: Average IG / initial entropy
          - per_channel_mean_ig: Average IG contributed by each channel
          - entropy_reduction_curve: Mean entropy at each step
    """
    if not trajectories:
        return {}

    initial_entropies = [t.initial_entropy for t in trajectories]
    final_entropies = [t.final_entropy for t in trajectories]
    total_igs = [t.total_information_gain for t in trajectories]
    efficiencies = [t.information_efficiency for t in trajectories]

    # Per-channel IG
    channel_igs: dict[str, list[float]] = {}
    for t in trajectories:
        for ch, ig in t.get_channel_information_values().items():
            if ch not in channel_igs:
                channel_igs[ch] = []
            channel_igs[ch].append(ig)

    per_channel_mean_ig = {
        ch: float(np.mean(igs)) for ch, igs in channel_igs.items()
    }

    # Entropy curve (pad shorter trajectories with final entropy)
    max_steps = max(len(t.states) for t in trajectories)
    curves = []
    for t in trajectories:
        curve = t.entropy_trajectory
        # Pad with final value
        curve += [curve[-1]] * (max_steps - len(curve))
        curves.append(curve)

    mean_curve = list(np.mean(curves, axis=0))

    return {
        "mean_initial_entropy": float(np.mean(initial_entropies)),
        "mean_final_entropy": float(np.mean(final_entropies)),
        "mean_total_ig": float(np.mean(total_igs)),
        "mean_info_efficiency": float(np.mean(efficiencies)),
        "per_channel_mean_ig": per_channel_mean_ig,
        "entropy_reduction_curve": mean_curve,
        "n_cases": len(trajectories),
    }
