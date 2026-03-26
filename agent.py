"""
Core ActiveMedAgent — Tool-Use Architecture with Adaptive Context Management.

Two modes of operation:

1. FULL MODE (for capable models: GPT-4o, Claude, Qwen-72B):
   Multi-turn conversation with full history. The VLM sees its own prior
   reasoning and can build on it.

2. CONDENSED MODE (for weaker models: GPT-4o-mini, etc.):
   Each acquisition step is a fresh single-turn call. The VLM receives:
     - Initial image(s)
     - A compact structured acquisition log of all prior steps
     - The latest channel data
     - Available channels + tools
   This keeps context size O(1) per step instead of O(n), preventing
   weaker models from losing track of their own reasoning.

In both modes:
  - There is NO fixed budget. The agent acquires as many channels as it
    needs (0 to all available). If a case needs all 5 NEJM vignettes, it
    gets all 5. If the image alone is sufficient, it commits immediately.
  - The agent decides when to stop via the commit_diagnosis tool.
  - Probability distributions from tool calls are tracked for information-
    theoretic analysis (entropy, IG, KL divergence).
"""
import json
import logging
from dataclasses import dataclass, field

from api_client import BaseVLMClient, VLMResponse
from datasets.base import MedicalCase, ChannelData
from tools import (
    ToolCall, ToolResult, AGENT_TOOLS,
    to_openai_tools, to_anthropic_tools,
    constrain_tools_for_step,
)
from information_gain import (
    BeliefState, BeliefTrajectory,
    compute_entropy, compute_kl_divergence,
    estimate_expected_information_gain,
    should_commit, compute_value_of_information,
)
from prompts import format_available_channels, format_acquired_info
import config

logger = logging.getLogger(__name__)


# ============================================================
# Data Structures
# ============================================================

@dataclass
class AcquisitionStep:
    """Record of a single acquisition decision made via tool call."""
    step: int
    tool_call: ToolCall | None
    requested_channel: str | None       # None if agent committed
    reasoning: str
    differential: list[dict]            # [{name, confidence}, ...]
    committed: bool
    raw_response: str
    latency_ms: float
    entropy: float = 0.0
    information_gain: float = 0.0
    kl_divergence: float = 0.0
    expected_impact: dict = field(default_factory=dict)


@dataclass
class AgentResult:
    """Complete result of an agent's diagnostic process on one case."""
    case_id: str
    dataset: str
    prompt_variant: str
    backend: str
    budget: int                         # max channels available (not a hard limit)
    steps: list[AcquisitionStep] = field(default_factory=list)
    final_ranking: list[dict] = field(default_factory=list)
    acquired_channels: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    committed_early: bool = False
    final_raw_response: str = ""
    belief_trajectory: BeliefTrajectory | None = None


# ============================================================
# System Prompts
# ============================================================

SYSTEM_PROMPT_FULL = """\
You are a medical diagnostic agent. You will be shown a medical image and must \
determine the correct diagnosis from a set of candidates.

You have two tools:

1. request_information — Request one additional data channel to reduce your \
diagnostic uncertainty. You MUST provide:
   - channel_name: exactly one of the available channel names
   - reasoning: why this channel best resolves your current uncertainty
   - current_differential: your FULL ranked differential with calibrated \
probabilities that sum to 1.0 across ALL candidates
   - expected_impact: what you expect (if_positive and if_negative)

2. commit_diagnosis — Submit your final ranked diagnosis. Provide:
   - ranked_diagnoses: ALL candidates with calibrated probabilities summing to 1.0, \
each with key_evidence
   - reasoning: your complete diagnostic reasoning chain

Strategy:
- You have NO fixed budget. Request as many channels as you need — 0, 1, or all.
- If the initial image alone is sufficient for a confident diagnosis, commit immediately.
- If you need more information, request it. Keep requesting until you are confident.
- Commit when your top diagnosis has high probability and is well-separated from \
alternatives, OR when no remaining channel would meaningfully change your differential.
- Your probability estimates MUST sum to 1.0 and reflect genuine calibrated uncertainty."""

SYSTEM_PROMPT_CONDENSED = """\
You are a medical diagnostic agent. Examine the medical image and all acquired \
data below, then decide your next action.

You have two tools:

1. request_information — Request one more data channel. Provide:
   - channel_name: one of the available channels listed below
   - reasoning: why this channel would help
   - current_differential: ranked diagnoses with probabilities summing to 1.0
   - expected_impact: if_positive and if_negative predictions

2. commit_diagnosis — Submit final diagnosis. Provide:
   - ranked_diagnoses: ALL candidates with probabilities summing to 1.0 and key_evidence
   - reasoning: complete reasoning chain

Decide: if remaining channels would meaningfully change your differential, request \
the most informative one. Otherwise, commit your diagnosis."""

SYSTEM_PROMPT_FINAL = """\
You are a medical diagnostic agent. You have gathered information. Now provide \
your final ranked diagnosis using the commit_diagnosis tool.

You MUST:
- Include ALL candidate diagnoses in ranked_diagnoses
- Assign calibrated probabilities summing to 1.0
- Provide specific key_evidence for EACH diagnosis
- Write a thorough reasoning chain synthesizing all acquired evidence"""


# ============================================================
# Context Mode Detection
# ============================================================

def _should_use_condensed(model_name: str) -> bool:
    """Determine if a model should use condensed context mode."""
    if config.CONTEXT_MODE == "full":
        return False
    if config.CONTEXT_MODE == "condensed":
        return True
    # adaptive — check model name
    for pattern in config.CONDENSED_MODELS:
        if pattern in model_name:
            return True
    return False


# ============================================================
# Condensed Acquisition Log Builder
# ============================================================

def _build_acquisition_log(
    steps: list[AcquisitionStep],
    acquired_data: dict[str, str],
) -> str:
    """
    Build a compact structured summary of all prior acquisition steps.

    This replaces the full multi-turn conversation for condensed mode.
    Each step is ~50-80 tokens instead of 300-500 for the full tool call
    response, keeping context manageable for weaker models.

    Example output:
        === ACQUISITION LOG (2 channels acquired) ===
        Step 1: Acquired [dermoscopy]
          Reasoning: Need subsurface structures to distinguish melanoma from BCC
          Data received: [dermoscopy]: (image — see above)
          Updated differential: Melanoma(0.55), BCC(0.30), SCC(0.15)
          Entropy: 1.37 bits | Information gain: 0.19 bits

        Step 2: Acquired [patient_demographics]
          Reasoning: Age and skin type are critical for melanoma risk
          Data received: [demographics]: 34M, Fitzpatrick II
          Updated differential: Melanoma(0.75), BCC(0.15), SCC(0.10)
          Entropy: 1.06 bits | Information gain: 0.31 bits
        === END LOG ===
    """
    if not steps:
        return "(No information acquired yet.)"

    lines = [f"=== ACQUISITION LOG ({len(steps)} channel(s) acquired) ==="]
    for step in steps:
        if step.committed:
            continue
        ch = step.requested_channel or "unknown"
        lines.append(f"Step {step.step + 1}: Acquired [{ch}]")
        if step.reasoning:
            # Truncate reasoning to key point
            reasoning = step.reasoning
            if len(reasoning) > 200:
                reasoning = reasoning[:197] + "..."
            lines.append(f"  Reasoning: {reasoning}")

        # Include the actual data received
        data = acquired_data.get(ch, "")
        if data:
            if len(data) > 300:
                data = data[:297] + "..."
            lines.append(f"  Data received: {data}")

        # Compact differential
        if step.differential:
            diff_str = ", ".join(
                f"{d['name']}({d['confidence']:.2f})"
                for d in step.differential[:5]
            )
            lines.append(f"  Updated differential: {diff_str}")

        lines.append(
            f"  Entropy: {step.entropy:.2f} bits"
            + (f" | IG: {step.information_gain:.2f} bits" if step.information_gain else "")
        )
        lines.append("")

    lines.append("=== END LOG ===")
    return "\n".join(lines)


# ============================================================
# Main Agent Class
# ============================================================

class ActiveMedAgent:
    """
    Tool-use active acquisition agent with adaptive context management.

    No fixed budget — the agent acquires as many or as few channels as it
    needs. Supports two context modes:
      - full: multi-turn conversation (capable models)
      - condensed: single-turn with compressed state (weaker models)
    """

    def __init__(
        self,
        client: BaseVLMClient,
        prompt_variant: str = "A",
        budget: int = None,
        context_mode: str = None,
    ):
        """
        Args:
            client: VLM API client.
            prompt_variant: Prompt variant ID (for tracking, not used in tool mode).
            budget: Max acquisitions. None = unlimited (use all channels if needed).
            context_mode: "full", "condensed", or None (auto-detect from model).
        """
        self.client = client
        self.prompt_variant = prompt_variant
        self.budget = budget  # None means unlimited
        self._commit_hint = ""
        if context_mode is not None:
            self.condensed = (context_mode == "condensed")
        else:
            self.condensed = _should_use_condensed(client.model)

        if self.condensed:
            logger.info(
                f"Using CONDENSED context mode for {client.model} "
                f"(single-turn with compressed state)"
            )

    # ============================================================
    # Main Acquisition Loop
    # ============================================================

    def diagnose(self, case: MedicalCase) -> AgentResult:
        """
        Run the full tool-use acquisition loop.

        The agent has NO fixed budget. It keeps requesting channels until:
          1. It calls commit_diagnosis (confident enough), or
          2. All available channels are exhausted, or
          3. The safety limit is hit (max_steps = number of requestable channels)

        Context mode determines how conversation history is managed:
          - full: growing multi-turn conversation
          - condensed: fresh single-turn call each step with compressed state
        """
        max_steps = len(case.requestable_names)
        if self.budget is not None:
            max_steps = min(max_steps, self.budget)

        result = AgentResult(
            case_id=case.case_id,
            dataset=case.dataset,
            prompt_variant=self.prompt_variant,
            backend=self.client.model,
            budget=max_steps,
        )

        acquired = []
        acquired_data = {}  # channel_name -> data string (for condensed log)
        channel_config = config.CHANNEL_CONFIGS.get(case.dataset, {})
        conversation = []  # only used in full mode
        trajectory = BeliefTrajectory(case_id=case.case_id)
        prev_distribution = None
        initial_images = case.get_initial_images()

        # ---- Build initial message (shared by both modes) ----
        available_str = format_available_channels(channel_config, acquired)
        candidates_str = "\n".join(
            f"  {i + 1}. {c}" for i, c in enumerate(case.candidates)
        )

        if not self.condensed:
            # FULL MODE: build initial user message for multi-turn
            initial_content = self._build_image_content(initial_images)
            initial_text = (
                f"Examine this medical image and determine the diagnosis.\n\n"
                f"Candidate diagnoses (you must rank ALL of these):\n"
                f"{candidates_str}\n\n"
                f"You can request as many information channels as you need "
                f"(or none — commit immediately if confident).\n"
                f"Available information channels:\n{available_str}\n\n"
                f"Use request_information to acquire the most informative "
                f"channel, or commit_diagnosis if already confident."
            )
            initial_content.append({"type": "text", "text": initial_text})
            conversation.append({"role": "user", "content": initial_content})

        # ---- Acquisition Loop ----
        for step_idx in range(max_steps):
            available = [
                n for n in case.requestable_names if n not in acquired
            ]
            if not available:
                logger.debug(
                    f"[{case.case_id}] All channels exhausted at step {step_idx}"
                )
                break

            # Force acquisition on first step; allow commit after that
            step_tools = constrain_tools_for_step(
                budget_remaining=max_steps - step_idx,
                allow_commit=(step_idx > 0),
            )

            if self.condensed:
                # CONDENSED MODE: build a fresh single-turn call each step
                response = self._call_condensed(
                    case=case,
                    initial_images=initial_images,
                    acquired=acquired,
                    acquired_data=acquired_data,
                    steps=result.steps,
                    available=available,
                    candidates_str=candidates_str,
                    channel_config=channel_config,
                    step_tools=step_tools,
                )
            else:
                # FULL MODE: multi-turn call with complete history
                response = self.client.call_with_retry(
                    system_prompt=SYSTEM_PROMPT_FULL,
                    messages=conversation,
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_TOKENS,
                    tools=step_tools,
                )

            result.total_latency_ms += response.latency_ms
            result.total_input_tokens += response.input_tokens
            result.total_output_tokens += response.output_tokens

            # ---- Process tool call ----
            tool_call = response.tool_call

            if tool_call is None:
                # No tool call — fallback
                logger.warning(
                    f"[{case.case_id}] Step {step_idx}: no tool call returned"
                )
                if not available:
                    break
                fallback = available[0]
                acquired.append(fallback)
                result.acquired_channels.append(fallback)

                ch = case.get_channel(fallback)
                if ch and ch.channel_type == "text":
                    acquired_data[fallback] = f"[{fallback}]: {ch.value}"
                else:
                    acquired_data[fallback] = f"[{fallback}]: (image)"

                step = AcquisitionStep(
                    step=step_idx, tool_call=None,
                    requested_channel=fallback,
                    reasoning="(fallback — no tool call produced)",
                    differential=[], committed=False,
                    raw_response=response.text,
                    latency_ms=response.latency_ms,
                )
                result.steps.append(step)

                if not self.condensed:
                    self._deliver_channel_data_as_user_message(
                        case, fallback, conversation, available, acquired,
                        channel_config,
                    )
                continue

            # Add assistant message to conversation (full mode only)
            if not self.condensed:
                conversation.append({
                    "role": "assistant",
                    "content": response.text,
                    "tool_calls": [tool_call],
                })

            # ---- Handle commit_diagnosis ----
            if tool_call.tool_name == "commit_diagnosis":
                args = tool_call.arguments
                ranking = self._extract_ranking_from_commit(args)
                distribution = {d["name"]: d["confidence"] for d in ranking}

                belief = BeliefState(
                    step=step_idx,
                    distribution=distribution,
                    channel_acquired=None,
                )
                trajectory.states.append(belief)

                ig = 0.0
                kl = 0.0
                if prev_distribution is not None:
                    ig = compute_entropy(prev_distribution) - compute_entropy(distribution)
                    kl = compute_kl_divergence(distribution, prev_distribution)

                step = AcquisitionStep(
                    step=step_idx, tool_call=tool_call,
                    requested_channel=None,
                    reasoning=args.get("reasoning", ""),
                    differential=ranking, committed=True,
                    raw_response=response.text,
                    latency_ms=response.latency_ms,
                    entropy=belief.entropy,
                    information_gain=ig, kl_divergence=kl,
                )
                result.steps.append(step)
                result.committed_early = True
                result.final_ranking = ranking
                logger.debug(
                    f"[{case.case_id}] Committed at step {step_idx} "
                    f"after acquiring {len(acquired)} channels "
                    f"(entropy={belief.entropy:.3f} bits)"
                )
                break

            # ---- Handle request_information ----
            elif tool_call.tool_name == "request_information":
                args = tool_call.arguments
                requested = args.get("channel_name", "")
                differential = args.get("current_differential", [])
                expected_impact = args.get("expected_impact", {})
                reasoning = args.get("reasoning", "")

                matched = self._match_channel(requested, available)
                if matched is None:
                    matched = available[0]
                    logger.warning(
                        f"[{case.case_id}] Step {step_idx}: '{requested}' "
                        f"not in {available}, falling back to '{matched}'"
                    )

                # Build distribution from tool call
                distribution = {}
                for d in differential:
                    distribution[d.get("name", "")] = d.get("probability", 0.0)

                # Information-theoretic metrics
                ig = 0.0
                kl = 0.0
                if prev_distribution is not None:
                    ig = compute_entropy(prev_distribution) - compute_entropy(distribution)
                    kl = compute_kl_divergence(distribution, prev_distribution)

                belief = BeliefState(
                    step=step_idx,
                    distribution=distribution,
                    channel_acquired=matched,
                )
                trajectory.states.append(belief)

                eig = estimate_expected_information_gain(
                    distribution, matched, expected_impact, case.candidates,
                )

                logger.debug(
                    f"[{case.case_id}] Step {step_idx}: requesting '{matched}' "
                    f"(H={belief.entropy:.3f}, IG={ig:.3f}, EIG={eig:.3f})"
                )

                step = AcquisitionStep(
                    step=step_idx, tool_call=tool_call,
                    requested_channel=matched, reasoning=reasoning,
                    differential=[
                        {"name": d.get("name", ""),
                         "confidence": d.get("probability", 0.0),
                         "rank": i + 1}
                        for i, d in enumerate(differential)
                    ],
                    committed=False,
                    raw_response=response.text,
                    latency_ms=response.latency_ms,
                    entropy=belief.entropy,
                    information_gain=ig, kl_divergence=kl,
                    expected_impact=expected_impact,
                )
                result.steps.append(step)
                prev_distribution = distribution

                acquired.append(matched)
                result.acquired_channels.append(matched)

                # Store acquired data for condensed log
                ch = case.get_channel(matched)
                if ch and ch.channel_type == "text":
                    acquired_data[matched] = f"[{matched}]: {ch.value}"
                elif ch and ch.channel_type == "image":
                    acquired_data[matched] = f"[{matched}]: (image provided)"
                else:
                    acquired_data[matched] = f"[{matched}]: No data available."

                # ---- Check stopping criterion ----
                # After recording the new belief state, evaluate whether
                # the agent should stop acquiring. This is a principled
                # information-theoretic check, not just a prompt heuristic.
                remaining_channels = [
                    n for n in case.requestable_names if n not in acquired
                ]
                commit_recommended, commit_reason = should_commit(
                    trajectory=trajectory,
                    available_channels=remaining_channels,
                    min_steps=0,  # agent decides — no forced minimum
                )
                voi = compute_value_of_information(
                    trajectory, len(remaining_channels),
                )

                if commit_recommended and remaining_channels:
                    logger.info(
                        f"[{case.case_id}] Stopping criterion triggered at "
                        f"step {step_idx}: {commit_reason} (VoI={voi:.3f})"
                    )
                    # Don't break yet — let the VLM make the decision on
                    # the next iteration. But inject a hint into the
                    # follow-up context.
                    self._commit_hint = (
                        f"\n\nNote: Based on your belief trajectory, additional "
                        f"acquisition has low expected value (VoI={voi:.2f}). "
                        f"The last channel provided only {ig:.3f} bits of "
                        f"information gain. Consider committing your diagnosis."
                    )
                else:
                    self._commit_hint = ""

                # Deliver tool result (full mode only — condensed rebuilds
                # the full state each call)
                if not self.condensed:
                    self._deliver_tool_result(
                        case=case, channel_name=matched,
                        tool_call=tool_call,
                        conversation=conversation,
                        acquired=acquired,
                        channel_config=channel_config,
                    )

        # ---- Final Diagnosis ----
        if not result.committed_early or not result.final_ranking:
            if self.condensed:
                final_ranking, final_response, final_belief = (
                    self._get_final_diagnosis_condensed(
                        case, acquired, acquired_data, result.steps,
                    )
                )
            else:
                final_ranking, final_response, final_belief = (
                    self._get_final_diagnosis_tooluse(
                        case, acquired, conversation,
                    )
                )
            result.final_ranking = final_ranking
            result.final_raw_response = final_response.text
            result.total_latency_ms += final_response.latency_ms
            result.total_input_tokens += final_response.input_tokens
            result.total_output_tokens += final_response.output_tokens
            if final_belief:
                trajectory.states.append(final_belief)

        result.acquired_channels = acquired
        result.belief_trajectory = trajectory
        return result

    # ============================================================
    # Condensed Mode: Single-Turn Call Builder
    # ============================================================

    def _call_condensed(
        self,
        case: MedicalCase,
        initial_images: list[str],
        acquired: list[str],
        acquired_data: dict[str, str],
        steps: list[AcquisitionStep],
        available: list[str],
        candidates_str: str,
        channel_config: dict,
        step_tools: list[dict],
    ) -> VLMResponse:
        """
        Build and execute a single-turn call for condensed mode.

        Each call gets a complete, self-contained context:
          1. Initial image(s)
          2. Any acquired images
          3. Structured acquisition log (compact summary of all prior steps)
          4. All acquired text data
          5. Available channels
          6. Tools

        This keeps context size predictable and prevents weaker models
        from losing track of their reasoning in long multi-turn histories.
        """
        content = []

        # 1. Initial image(s) — always included
        content.extend(self._build_image_content(initial_images))

        # 2. Acquired images — include all visual channels
        for ch_name in acquired:
            ch = case.get_channel(ch_name)
            if ch and ch.channel_type == "image" and ch.value:
                if isinstance(ch.value, list):
                    for img_b64 in ch.value:
                        content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_b64}",
                            },
                        })
                else:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{ch.value}",
                        },
                    })

        # 3. Build the text prompt
        available_str = format_available_channels(channel_config, acquired)
        log_str = _build_acquisition_log(steps, acquired_data)

        # 4. Collect all acquired text data
        text_data_parts = []
        for ch_name in acquired:
            ch = case.get_channel(ch_name)
            if ch and ch.channel_type == "text" and ch.value:
                text_data_parts.append(f"[{ch_name}]: {ch.value}")
            elif ch and ch.channel_type == "image":
                text_data_parts.append(f"[{ch_name}]: (image provided above)")
        acquired_text = "\n".join(text_data_parts) if text_data_parts else "(none)"

        prompt = (
            f"Examine the medical image(s) and all information below.\n\n"
            f"Candidate diagnoses (rank ALL):\n{candidates_str}\n\n"
        )

        if steps:
            prompt += (
                f"Your prior acquisition history:\n{log_str}\n\n"
                f"All acquired data:\n{acquired_text}\n\n"
            )

        commit_hint = getattr(self, '_commit_hint', '')

        if available:
            prompt += (
                f"Remaining channels you can request:\n{available_str}\n\n"
                f"Decide: Would any remaining channel meaningfully change your "
                f"differential? If yes, use request_information. If no, use "
                f"commit_diagnosis with your final ranking."
                f"{commit_hint}"
            )
        else:
            prompt += (
                f"All channels have been acquired. Use commit_diagnosis to "
                f"submit your final ranked diagnosis."
            )

        content.append({"type": "text", "text": prompt})

        return self.client.call_with_retry(
            system_prompt=SYSTEM_PROMPT_CONDENSED,
            user_text=None,
            images=None,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            tools=step_tools,
            messages=[{"role": "user", "content": content}],
        )

    # ============================================================
    # Full Mode: Tool Result Delivery
    # ============================================================

    def _deliver_tool_result(
        self,
        case: MedicalCase,
        channel_name: str,
        tool_call: ToolCall,
        conversation: list[dict],
        acquired: list[str],
        channel_config: dict,
    ):
        """Deliver requested channel data as a tool_result message (full mode)."""
        ch = case.get_channel(channel_name)

        result_images = []
        if ch and ch.channel_type == "image" and ch.value:
            if isinstance(ch.value, list):
                result_images.extend(ch.value)
            else:
                result_images.append(ch.value)

        if ch and ch.channel_type == "text":
            data_str = f"[{channel_name}]: {ch.value}"
        elif ch and ch.channel_type == "image":
            data_str = f"[{channel_name}]: (image provided — see attached)"
        else:
            data_str = f"[{channel_name}]: No data available for this channel."

        available_after = [
            n for n in case.requestable_names if n not in acquired
        ]
        available_after_str = format_available_channels(channel_config, acquired)

        # Include commit hint from stopping criterion (if triggered)
        commit_hint = getattr(self, '_commit_hint', '')

        if available_after:
            follow_up = (
                f"Here is the information you requested:\n{data_str}\n\n"
                f"Integrate this evidence with your prior observations.\n\n"
                f"Remaining channels you can request:\n{available_after_str}\n\n"
                f"Use request_information if another channel would meaningfully "
                f"change your differential, or commit_diagnosis if confident."
                f"{commit_hint}"
            )
        else:
            follow_up = (
                f"Here is the information you requested:\n{data_str}\n\n"
                f"All channels have been acquired. Use commit_diagnosis to "
                f"submit your final ranked diagnosis."
            )

        conversation.append({
            "role": "tool_result",
            "tool_call_id": tool_call.call_id,
            "content": data_str,
            "images": result_images,
            "follow_up": follow_up,
        })

    def _deliver_channel_data_as_user_message(
        self,
        case: MedicalCase,
        channel_name: str,
        conversation: list[dict],
        available_before: list[str],
        acquired: list[str],
        channel_config: dict,
    ):
        """Deliver channel data as a plain user message (fallback, full mode)."""
        ch = case.get_channel(channel_name)
        content = []

        if ch and ch.channel_type == "image" and ch.value:
            if isinstance(ch.value, list):
                for img_b64 in ch.value:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    })
            else:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{ch.value}"},
                })

        if ch and ch.channel_type == "text":
            data_str = f"[{channel_name}]: {ch.value}"
        elif ch and ch.channel_type == "image":
            data_str = f"[{channel_name}]: (image provided above)"
        else:
            data_str = f"[{channel_name}]: No data available."

        available_after = [n for n in case.requestable_names if n not in acquired]
        available_after_str = format_available_channels(channel_config, acquired)

        if available_after:
            text = (
                f"Data received:\n{data_str}\n\n"
                f"Remaining channels:\n{available_after_str}\n\n"
                f"Use request_information or commit_diagnosis."
            )
        else:
            text = (
                f"Data received:\n{data_str}\n\n"
                f"All channels acquired. Use commit_diagnosis."
            )

        content.append({"type": "text", "text": text})
        conversation.append({"role": "user", "content": content})

    # ============================================================
    # Final Diagnosis
    # ============================================================

    def _get_final_diagnosis_tooluse(
        self,
        case: MedicalCase,
        acquired: list[str],
        conversation: list[dict],
    ) -> tuple[list[dict], VLMResponse, BeliefState | None]:
        """Get final diagnosis via tool call (full mode)."""
        text_context = case.get_text_context(acquired)
        acquired_str = format_acquired_info(text_context)
        candidates_str = "\n".join(
            f"  {i + 1}. {c}" for i, c in enumerate(case.candidates)
        )

        final_prompt = (
            f"All information has been gathered. Submit your final diagnosis.\n\n"
            f"Information acquired:\n{acquired_str}\n\n"
            f"Candidate diagnoses (rank ALL):\n{candidates_str}\n\n"
            f"Use commit_diagnosis with calibrated probabilities summing to 1.0 "
            f"and key_evidence for each diagnosis."
        )
        conversation.append({"role": "user", "content": final_prompt})

        commit_tools = constrain_tools_for_step(budget_remaining=0)

        response = self.client.call_with_retry(
            system_prompt=SYSTEM_PROMPT_FINAL,
            messages=conversation,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            tools=commit_tools,
        )

        return self._parse_final_response(response, case, acquired)

    def _get_final_diagnosis_condensed(
        self,
        case: MedicalCase,
        acquired: list[str],
        acquired_data: dict[str, str],
        steps: list[AcquisitionStep],
    ) -> tuple[list[dict], VLMResponse, BeliefState | None]:
        """Get final diagnosis via single-turn call (condensed mode)."""
        content = []

        # Include all images
        content.extend(self._build_image_content(case.get_initial_images()))
        for ch_name in acquired:
            ch = case.get_channel(ch_name)
            if ch and ch.channel_type == "image" and ch.value:
                if isinstance(ch.value, list):
                    for img_b64 in ch.value:
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        })
                else:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{ch.value}"},
                    })

        # Build text
        candidates_str = "\n".join(
            f"  {i + 1}. {c}" for i, c in enumerate(case.candidates)
        )
        log_str = _build_acquisition_log(steps, acquired_data)
        text_data_parts = []
        for ch_name in acquired:
            ch = case.get_channel(ch_name)
            if ch and ch.channel_type == "text" and ch.value:
                text_data_parts.append(f"[{ch_name}]: {ch.value}")
        acquired_text = "\n".join(text_data_parts) if text_data_parts else "(none)"

        prompt = (
            f"Submit your final diagnosis based on all gathered information.\n\n"
            f"Candidate diagnoses (rank ALL):\n{candidates_str}\n\n"
            f"Acquisition history:\n{log_str}\n\n"
            f"All acquired data:\n{acquired_text}\n\n"
            f"Use commit_diagnosis with calibrated probabilities summing to 1.0 "
            f"and key_evidence for each diagnosis."
        )
        content.append({"type": "text", "text": prompt})

        commit_tools = constrain_tools_for_step(budget_remaining=0)

        response = self.client.call_with_retry(
            system_prompt=SYSTEM_PROMPT_FINAL,
            messages=[{"role": "user", "content": content}],
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            tools=commit_tools,
        )

        return self._parse_final_response(response, case, acquired)

    def _parse_final_response(
        self,
        response: VLMResponse,
        case: MedicalCase,
        acquired: list[str],
    ) -> tuple[list[dict], VLMResponse, BeliefState | None]:
        """Parse the final diagnosis response (shared by both modes)."""
        tool_call = response.tool_call
        if tool_call and tool_call.tool_name == "commit_diagnosis":
            ranking = self._extract_ranking_from_commit(tool_call.arguments)
            distribution = {d["name"]: d["confidence"] for d in ranking}
            belief = BeliefState(
                step=len(acquired),
                distribution=distribution,
                channel_acquired=None,
            )
            return ranking, response, belief

        logger.warning(
            f"[{case.case_id}] Final diagnosis: no tool call, "
            f"falling back to text extraction"
        )
        ranking = self._extract_ranking_from_text(response.text, case.candidates)
        return ranking, response, None

    # ============================================================
    # Baseline Conditions
    # ============================================================

    def get_diagnosis_at_state(
        self, case: MedicalCase, acquired: list[str]
    ) -> tuple[list[dict], VLMResponse]:
        """
        Public helper: get a diagnosis given a set of acquired channels.

        Used by TrajectoryCollector to evaluate intermediate states.
        Returns (ranking, response).
        """
        return self._get_final_diagnosis_single(case, acquired)

    def diagnose_passive(self, case: MedicalCase) -> AgentResult:
        """Passive baseline: initial image only, no acquisition."""
        result = AgentResult(
            case_id=case.case_id, dataset=case.dataset,
            prompt_variant=self.prompt_variant,
            backend=self.client.model, budget=0,
        )
        final_ranking, final_response = self._get_final_diagnosis_single(
            case, acquired=[],
        )
        result.final_ranking = final_ranking
        result.final_raw_response = final_response.text
        result.total_latency_ms = final_response.latency_ms
        result.total_input_tokens = final_response.input_tokens
        result.total_output_tokens = final_response.output_tokens
        return result

    def diagnose_oracle(self, case: MedicalCase) -> AgentResult:
        """Oracle baseline: ALL information given upfront."""
        all_channels = list(case.requestable_channels.keys())
        result = AgentResult(
            case_id=case.case_id, dataset=case.dataset,
            prompt_variant=self.prompt_variant,
            backend=self.client.model,
            budget=len(all_channels),
            acquired_channels=all_channels,
        )
        final_ranking, final_response = self._get_final_diagnosis_single(
            case, acquired=all_channels,
        )
        result.final_ranking = final_ranking
        result.final_raw_response = final_response.text
        result.total_latency_ms = final_response.latency_ms
        result.total_input_tokens = final_response.input_tokens
        result.total_output_tokens = final_response.output_tokens
        return result

    def diagnose_fixed_order(
        self, case: MedicalCase, order: list[str] = None
    ) -> AgentResult:
        """Fixed-order baseline: acquire channels in predetermined order."""
        if order is None:
            order = list(case.requestable_channels.keys())
        max_acq = self.budget if self.budget is not None else len(order)
        acquired = order[:max_acq]
        result = AgentResult(
            case_id=case.case_id, dataset=case.dataset,
            prompt_variant=self.prompt_variant,
            backend=self.client.model,
            budget=max_acq,
            acquired_channels=acquired,
        )
        final_ranking, final_response = self._get_final_diagnosis_single(
            case, acquired=acquired,
        )
        result.final_ranking = final_ranking
        result.final_raw_response = final_response.text
        result.total_latency_ms = final_response.latency_ms
        result.total_input_tokens = final_response.input_tokens
        result.total_output_tokens = final_response.output_tokens
        return result

    def _get_final_diagnosis_single(
        self, case: MedicalCase, acquired: list[str]
    ) -> tuple[list[dict], VLMResponse]:
        """Single-turn final diagnosis (for baselines)."""
        images = case.get_all_images_up_to(acquired)
        text_context = case.get_text_context(acquired)
        acquired_str = format_acquired_info(text_context)
        candidates_str = "\n".join(
            f"  {i + 1}. {c}" for i, c in enumerate(case.candidates)
        )

        user_text = (
            f"Provide your diagnosis for this medical image.\n\n"
            f"Available information:\n{acquired_str}\n\n"
            f"Candidate diagnoses (rank ALL):\n{candidates_str}\n\n"
            f"Use commit_diagnosis with calibrated probabilities summing "
            f"to 1.0 and key_evidence for each diagnosis."
        )

        commit_tools = constrain_tools_for_step(budget_remaining=0)

        response = self.client.call_with_retry(
            system_prompt=SYSTEM_PROMPT_FINAL,
            user_text=user_text,
            images=images,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            tools=commit_tools,
        )

        tool_call = response.tool_call
        if tool_call and tool_call.tool_name == "commit_diagnosis":
            ranking = self._extract_ranking_from_commit(tool_call.arguments)
            return ranking, response

        ranking = self._extract_ranking_from_text(response.text, case.candidates)
        return ranking, response

    # ============================================================
    # Helpers
    # ============================================================

    def _build_image_content(self, images: list[str]) -> list[dict]:
        """Build image content blocks for API messages."""
        content = []
        for img_b64 in images:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img_b64}",
                    "detail": "high",
                },
            })
        return content

    def _extract_ranking_from_commit(self, args: dict) -> list[dict]:
        """Extract ranking from commit_diagnosis tool call (structured JSON)."""
        ranked = args.get("ranked_diagnoses", [])
        ranking = []
        for i, entry in enumerate(ranked):
            ranking.append({
                "name": entry.get("name", ""),
                "confidence": entry.get("confidence", 0.0),
                "rank": i + 1,
                "key_evidence": entry.get("key_evidence", ""),
            })
        ranking.sort(key=lambda x: x["confidence"], reverse=True)
        for i, entry in enumerate(ranking):
            entry["rank"] = i + 1
        return ranking

    def _extract_ranking_from_text(
        self, text: str, candidates: list[str]
    ) -> list[dict]:
        """Last-resort fallback: extract ranking from free text."""
        import re
        ranking = []
        pattern = (
            r"(\d+)\.\s*(.+?)\s*"
            r"\((?:confidence|probability|prob|conf):\s*([\d.]+)\)"
        )
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for rank_str, name, conf_str in matches:
                try:
                    ranking.append({
                        "name": name.strip(),
                        "confidence": float(conf_str),
                        "rank": int(rank_str),
                    })
                except ValueError:
                    continue
        if not ranking and candidates:
            for i, candidate in enumerate(candidates):
                if candidate.lower() in text.lower():
                    ranking.append({
                        "name": candidate,
                        "confidence": max(0.1, 1.0 - i * 0.2),
                        "rank": len(ranking) + 1,
                    })
        ranking.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        for i, entry in enumerate(ranking):
            entry["rank"] = i + 1
        return ranking

    def _match_channel(
        self, requested: str, available: list[str]
    ) -> str | None:
        """Match requested channel name to available channels."""
        requested = requested.lower().strip().replace(" ", "_")
        if requested in available:
            return requested
        for ch in available:
            if requested in ch or ch in requested:
                return ch
        req_words = set(requested.split("_"))
        best_match, best_overlap = None, 0
        for ch in available:
            overlap = len(req_words & set(ch.split("_")))
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = ch
        return best_match if best_overlap > 0 else None
