"""
Tool definitions for the ActiveMedAgent tool-use architecture.

Instead of parsing free-form text with regex, the agent makes structured
tool calls through the VLM's native function-calling interface. This:
  1. Eliminates brittle parsing heuristics
  2. Makes the agent a genuine tool-using system (not text completion + post-hoc extraction)
  3. Provides formally verifiable action traces
  4. Enables grounded information-theoretic analysis via structured probability reports
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ============================================================
# Tool Call Data Structures
# ============================================================

@dataclass
class ToolCall:
    """A single tool call extracted from a VLM response."""
    tool_name: str
    arguments: dict[str, Any]
    call_id: str = ""


@dataclass
class ToolResult:
    """Result returned to the VLM after executing a tool."""
    call_id: str
    content: str
    images: list[str] | None = None  # base64-encoded images


# ============================================================
# Tool Definitions (canonical format — translated per backend)
# ============================================================

AGENT_TOOLS = [
    {
        "name": "request_information",
        "description": (
            "Request one additional information channel to reduce diagnostic uncertainty. "
            "Call this when you need more data to distinguish between competing diagnoses. "
            "You must specify which channel to acquire and why it would resolve your "
            "current uncertainty."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "channel_name": {
                    "type": "string",
                    "description": "Exact name of the channel to request (from the available list)",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Why this channel best resolves your current diagnostic uncertainty",
                },
                "current_differential": {
                    "type": "array",
                    "description": "Your current ranked differential diagnosis with calibrated probabilities (must sum to 1.0)",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Diagnosis name"},
                            "probability": {
                                "type": "number",
                                "description": "Posterior probability (0-1), all must sum to 1.0",
                            },
                        },
                        "required": ["name", "probability"],
                    },
                },
                "expected_impact": {
                    "type": "object",
                    "description": "What you expect this information to reveal",
                    "properties": {
                        "if_positive": {
                            "type": "string",
                            "description": "Which diagnosis becomes most likely if this channel shows positive/abnormal findings",
                        },
                        "if_negative": {
                            "type": "string",
                            "description": "Which diagnosis becomes most likely if this channel shows negative/normal findings",
                        },
                    },
                    "required": ["if_positive", "if_negative"],
                },
            },
            "required": ["channel_name", "reasoning", "current_differential", "expected_impact"],
        },
    },
    {
        "name": "commit_diagnosis",
        "description": (
            "Commit to a final ranked diagnosis. Call this ONLY when you have exhausted "
            "your acquisition budget OR when your top diagnosis has probability >= 0.85 "
            "and is well-separated from alternatives."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ranked_diagnoses": {
                    "type": "array",
                    "description": "Final ranked list of all candidate diagnoses with calibrated probabilities summing to 1.0",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "confidence": {
                                "type": "number",
                                "description": "Posterior probability (0-1)",
                            },
                            "key_evidence": {
                                "type": "string",
                                "description": "Most important evidence supporting or refuting this diagnosis",
                            },
                        },
                        "required": ["name", "confidence", "key_evidence"],
                    },
                },
                "reasoning": {
                    "type": "string",
                    "description": "Final diagnostic reasoning chain",
                },
            },
            "required": ["ranked_diagnoses", "reasoning"],
        },
    },
]


# ============================================================
# Schema Translation
# ============================================================

def to_openai_tools(tools: list[dict] = None) -> list[dict]:
    """Convert canonical tool definitions to OpenAI function-calling format."""
    if tools is None:
        tools = AGENT_TOOLS
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]


def to_anthropic_tools(tools: list[dict] = None) -> list[dict]:
    """Convert canonical tool definitions to Anthropic tool-use format."""
    if tools is None:
        tools = AGENT_TOOLS
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["parameters"],
        }
        for t in tools
    ]


def constrain_tools_for_step(budget_remaining: int, allow_commit: bool = True) -> list[dict]:
    """
    Return the appropriate tool subset for the current step.

    - If budget > 0 and channels available: both request_information and commit_diagnosis
    - If budget == 0 or forced final: only commit_diagnosis
    """
    if budget_remaining <= 0:
        return [t for t in AGENT_TOOLS if t["name"] == "commit_diagnosis"]
    tools = list(AGENT_TOOLS)
    if not allow_commit:
        tools = [t for t in tools if t["name"] != "commit_diagnosis"]
    return tools
