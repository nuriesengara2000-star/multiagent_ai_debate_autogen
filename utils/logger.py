"""
utils/logger.py
---------------
Structured Markdown debate logger.

Captures every agent message and organises output into:
    # Round N
    ## Agent Name
    <message text>

Appends evaluation and final summary sections at the end.
"""

import os
import re
import textwrap
from datetime import datetime
from pathlib import Path


class DebateLogger:
    """
    Writes debate transcript to a Markdown file in real-time.

    Usage
    -----
    logger = DebateLogger(output_dir="output", topic="AI Safety")
    logger.log_round_header(1)
    logger.log_message("Moderator", "Welcome to the debate...")
    logger.log_evaluation({...})
    logger.close()
    """

    def __init__(self, output_dir: str = "output", topic: str = "AI and Society"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = self.output_dir / f"debate_log_{timestamp}.md"

        self._current_round = 0
        self._message_count = 0

        # Write file header
        self._write(self._build_header(topic))

    # ── Public API ─────────────────────────────────────────────────────────────

    def log_round_header(self, round_number: int) -> None:
        """Write a top-level Markdown section for a debate round."""
        self._current_round = round_number
        separator = "\n---\n"
        self._write(f"{separator}\n# Round {round_number}\n")

    def log_message(self, agent_name: str, content: str) -> None:
        """
        Log a single agent message.

        Args:
            agent_name: Display name of the speaking agent.
            content: Raw message text.
        """
        if not content or not content.strip():
            return  # Skip empty messages

        self._message_count += 1
        clean = self._sanitise(content)
        block = (
            f"\n## 🗣️ {agent_name}\n\n"
            f"{clean}\n"
        )
        self._write(block)

    def log_evaluation(self, evaluation: dict) -> None:
        """
        Append the structured evaluation section.

        Expected keys: winner, scores (dict), summary, reasoning.
        """
        self._write("\n---\n\n# 📊 Debate Evaluation\n")

        winner = evaluation.get("winner", "Unknown")
        self._write(f"\n**Most Persuasive Agent:** {winner}\n")

        scores = evaluation.get("scores", {})
        if scores:
            self._write("\n## Agent Scores\n")
            self._write("| Agent | Score (0–10) | Strengths |\n")
            self._write("|-------|-------------|----------|\n")
            for agent, data in scores.items():
                score = data.get("score", "N/A")
                strengths = data.get("strengths", "—")
                self._write(f"| {agent} | {score} | {strengths} |\n")

        reasoning = evaluation.get("reasoning", "")
        if reasoning:
            self._write(f"\n## Evaluator Reasoning\n\n{reasoning}\n")

        summary = evaluation.get("summary", "")
        if summary:
            self._write(f"\n# 🏁 Final Summary\n\n{summary}\n")

    def close(self) -> str:
        """Finalise the log and return the output filepath as a string."""
        footer = (
            f"\n---\n\n"
            f"*Debate concluded. Total exchanges logged: {self._message_count}.*\n"
            f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
        )
        self._write(footer)
        return str(self.filepath)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _write(self, text: str) -> None:
        """Append text to the Markdown log file."""
        with open(self.filepath, "a", encoding="utf-8") as fh:
            fh.write(text)

    @staticmethod
    def _build_header(topic: str) -> str:
        return textwrap.dedent(f"""\
            # Multi-Agent AI Debate Transcript

            **Topic:** {topic}
            **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            **System:** AutoGen GroupChat (4 agents)

            ---
        """)

    @staticmethod
    def _sanitise(text: str) -> str:
        """Strip TERMINATE tokens and tidy whitespace."""
        text = re.sub(r"\bTERMINATE\b", "", text)
        # Collapse excessive blank lines
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        return text.strip()
