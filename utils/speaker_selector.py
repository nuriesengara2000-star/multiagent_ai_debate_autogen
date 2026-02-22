"""
utils/speaker_selector.py
--------------------------
Custom speaker-selection logic for the AutoGen GroupChat.

Turn order (per round):
    1. Moderator  — introduces the round / asks a targeted question
    2. Optimist   — presents affirmative argument
    3. Skeptic    — counter-argument / ethical concerns
    4. Analyst    — data-driven perspective
    5. Moderator  — summarises the round, flags repetition

This module also tracks message history to prevent infinite cycles and
detect when the debate should terminate.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import autogen


# ── Constants ──────────────────────────────────────────────────────────────────
AGENT_SEQUENCE = ["Moderator", "Optimist", "Skeptic", "Analyst"]

# Maximum identical-content messages before we force termination
MAX_DUPLICATE_THRESHOLD = 2

# Maximum total turns across all rounds
GLOBAL_MAX_TURNS = 40


class SpeakerSelector:
    """
    Stateful controller for deterministic, round-based speaker ordering.

    AutoGen's `speaker_selection_method` callable receives the last speaker
    and the GroupChat instance. We use that to enforce our fixed rotation.

    Attributes
    ----------
    agents_map : dict[str, ConversableAgent]
        Name → agent object mapping built at construction time.
    round_size : int
        Number of agents in one complete round (= len(AGENT_SEQUENCE)).
    """

    def __init__(self, agents: list["autogen.ConversableAgent"]):
        self.agents_map: dict[str, "autogen.ConversableAgent"] = {
            a.name: a for a in agents
        }
        self.round_size = len(AGENT_SEQUENCE)
        self._turn_index: int = 0          # global turn counter
        self._seen_hashes: dict[str, int] = {}  # content_hash → occurrence count
        self._terminated = False

    # ── Public ─────────────────────────────────────────────────────────────────

    def next_speaker(
        self,
        last_speaker: "autogen.ConversableAgent",
        groupchat: "autogen.GroupChat",
    ) -> "autogen.ConversableAgent":
        """
        Return the next agent to speak.

        Called by AutoGen internals on every turn.
        """
        if self._terminated:
            # Fallback: return Moderator for any final wrap-up
            return self.agents_map["Moderator"]

        # Check for repeated content in the last message
        if groupchat.messages:
            last_content = groupchat.messages[-1].get("content", "")
            self._register_message(last_content)

        # Safety: hard cap on total turns
        if self._turn_index >= GLOBAL_MAX_TURNS:
            self._terminated = True
            return self.agents_map["Moderator"]

        next_name = AGENT_SEQUENCE[self._turn_index % self.round_size]
        self._turn_index += 1
        return self.agents_map[next_name]

    @property
    def current_round(self) -> int:
        """Return the 1-based round number currently underway."""
        return (self._turn_index // self.round_size) + 1

    @property
    def is_terminated(self) -> bool:
        return self._terminated

    def force_terminate(self) -> None:
        self._terminated = True

    # ── Internal ───────────────────────────────────────────────────────────────

    def _register_message(self, content: str) -> None:
        """
        Hash message content; if duplicated beyond threshold, flag termination.
        Short messages (greetings, ACKs) are intentionally excluded.
        """
        if len(content) < 80:
            return
        digest = hashlib.md5(content.strip().lower().encode()).hexdigest()
        self._seen_hashes[digest] = self._seen_hashes.get(digest, 0) + 1
        if self._seen_hashes[digest] > MAX_DUPLICATE_THRESHOLD:
            self._terminated = True
