"""
agents/evaluator.py
--------------------
The Debate Evaluator: post-debate scoring and structured analysis.

This agent is NOT part of the live GroupChat. It is invoked separately
after the debate to produce a structured evaluation of:
  - Argument quality per agent (0–10)
  - Most persuasive agent
  - Logical fallacies detected
  - Structured final summary

Temperature: VERY LOW (0.2) — objective, consistent scoring.
"""

from __future__ import annotations

import json
import re

import autogen
from config.llm_config import get_base_config, EVALUATOR_TEMP


EVALUATOR_SYSTEM_PROMPT = """\
You are an expert debate judge evaluating a transcript of a structured multi-agent debate.

YOUR TASK
──────────
Analyse the provided debate transcript and output a JSON evaluation with this exact schema:

{
  "winner": "<agent name: Optimist | Skeptic | Analyst>",
  "scores": {
    "Optimist":  {"score": <int 0-10>, "strengths": "<str>", "weaknesses": "<str>"},
    "Skeptic":   {"score": <int 0-10>, "strengths": "<str>", "weaknesses": "<str>"},
    "Analyst":   {"score": <int 0-10>, "strengths": "<str>", "weaknesses": "<str>"},
    "Moderator": {"score": <int 0-10>, "strengths": "<str>", "weaknesses": "<str>"}
  },
  "logical_fallacies": [
    {"agent": "<name>", "fallacy": "<name>", "example": "<quote or description>"}
  ],
  "key_disagreements": ["<str>", "<str>"],
  "consensus_points": ["<str>"],
  "reasoning": "<200-word evaluator narrative>",
  "summary": "<300-word balanced final summary of the debate>"
}

SCORING CRITERIA (per agent, 0–10)
────────────────────────────────────
• Argument quality (evidence, logic, specificity): 0–4
• Engagement with counter-arguments: 0–3
• Originality and depth across rounds: 0–2
• Clarity and structure: 0–1

OUTPUT FORMAT
──────────────
Return ONLY valid JSON — no preamble, no markdown fences, no extra text.
"""


def create_evaluator(backend: str = "openai") -> autogen.AssistantAgent:
    """
    Factory function — returns a configured Evaluator AssistantAgent.

    Args:
        backend: "openai" or "ollama".

    Returns:
        autogen.AssistantAgent configured as the Evaluator.
    """
    llm_config = get_base_config(temperature=EVALUATOR_TEMP, backend=backend)

    evaluator = autogen.AssistantAgent(
        name="Evaluator",
        system_message=EVALUATOR_SYSTEM_PROMPT,
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=5,
    )
    return evaluator


def run_evaluation(
    transcript: str,
    backend: str = "openai",
) -> dict:
    """
    Invoke the Evaluator on a debate transcript and return a structured dict.

    A temporary UserProxyAgent proxies the request; the Evaluator responds
    with JSON which we parse and return.

    Args:
        transcript: Full debate text (typically from DebateLogger output).
        backend: LLM backend to use.

    Returns:
        dict matching the schema defined in EVALUATOR_SYSTEM_PROMPT.
    """
    evaluator = create_evaluator(backend=backend)

    # Lightweight proxy just to send the message
    proxy = autogen.UserProxyAgent(
        name="EvaluationProxy",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=1,
        is_termination_msg=lambda msg: True,  # terminate after first reply
        code_execution_config=False,
    )

    prompt = (
        f"Please evaluate the following debate transcript:\n\n"
        f"<transcript>\n{transcript}\n</transcript>"
    )

    # Initiate a 2-agent chat: proxy → evaluator → proxy (terminates)
    proxy.initiate_chat(
        evaluator,
        message=prompt,
        clear_history=True,
        silent=False,
    )

    # Extract the last message from evaluator
    raw_response = ""
    for msg in reversed(proxy.chat_messages.get(evaluator, [])):
        if msg.get("role") == "assistant":
            raw_response = msg.get("content", "")
            break

    return _parse_evaluation(raw_response)


def _parse_evaluation(raw: str) -> dict:
    """
    Parse the evaluator's JSON response safely.

    Strips any accidental markdown fences and returns a dict.
    On parse failure, returns a minimal error dict.
    """
    # Strip markdown fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError) as exc:
        # Return a structured fallback so the rest of the pipeline doesn't crash
        return {
            "winner": "Undetermined",
            "scores": {},
            "logical_fallacies": [],
            "key_disagreements": [],
            "consensus_points": [],
            "reasoning": f"Evaluation parsing failed: {exc}. Raw response: {raw[:300]}",
            "summary": "Evaluation could not be completed due to a parsing error.",
        }
