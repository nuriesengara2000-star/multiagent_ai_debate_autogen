"""
main.py
--------
Entry point for the Multi-Agent Debate System.

Usage
-----
    # Minimal (uses defaults):
    python main.py

    # Custom topic:
    python main.py --topic "Will AGI be developed before 2030?"

    # Custom rounds and backend:
    python main.py --topic "Nuclear energy renaissance" --rounds 4 --backend ollama

    # Skip evaluation (faster):
    python main.py --no-eval

Environment Variables
---------------------
    OPENAI_API_KEY   : Required for openai backend.
    OPENAI_MODEL     : Optional model override (default: gpt-4o).
    OLLAMA_BASE_URL  : Optional Ollama URL (default: http://localhost:11434/v1).

Architecture
------------
    GroupChat (4 agents: Moderator, Optimist, Skeptic, Analyst)
        └── GroupChatManager (uses SpeakerSelector for deterministic turn order)
    Post-debate: Evaluator (2-agent sub-chat) produces structured scoring.
    DebateLogger writes full Markdown transcript to output/.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
import autogen

# ── Local imports ───────────────────────────────────────────────────────────────
from agents import (
    create_moderator,
    create_optimist,
    create_skeptic,
    create_analyst,
    run_evaluation,
)
from utils.logger import DebateLogger
from utils.speaker_selector import SpeakerSelector, AGENT_SEQUENCE


# ── Constants ───────────────────────────────────────────────────────────────────
DEFAULT_TOPIC = (
    "Artificial Intelligence will do more good than harm for humanity over the next 20 years."
)
DEFAULT_ROUNDS = 3
OUTPUT_DIR = "output"


# ── CLI parsing ─────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent AI Debate System using AutoGen."
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=os.environ.get("DEBATE_TOPIC", DEFAULT_TOPIC),
        help="Debate topic / motion.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=int(os.environ.get("DEBATE_ROUNDS", DEFAULT_ROUNDS)),
        help="Number of full debate rounds (Mod → Opt → Ske → Ana → Mod). Default: 3.",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "ollama"],
        default=os.environ.get("LLM_BACKEND", "openai"),
        help="LLM backend to use. Default: openai.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        default=False,
        help="Skip the post-debate evaluation step.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help=f"Directory for debate log output. Default: {OUTPUT_DIR}/",
    )
    return parser.parse_args()


# ── Debate orchestration ────────────────────────────────────────────────────────
def build_initial_prompt(topic: str, rounds: int) -> str:
    """
    Construct the opening message that kicks off the GroupChat.
    Addressed to the Moderator to set context.
    """
    return (
        f"**Debate Topic:** {topic}\n\n"
        f"**Format:** {rounds} rounds. Each round follows the order: "
        f"{' → '.join(AGENT_SEQUENCE)} → [Moderator Round Summary].\n\n"
        f"**Moderator**, please open the debate with a brief introduction of the topic "
        f"and the first focused sub-question for the panel."
    )


def run_debate(args: argparse.Namespace) -> tuple[list[dict], str]:
    """
    Construct agents, configure GroupChat, run the debate.

    Returns:
        (messages, log_filepath)
    """
    topic = args.topic
    rounds = args.rounds
    backend = args.backend

    print(f"\n{'='*60}")
    print(f"  Multi-Agent Debate System")
    print(f"  Topic   : {topic}")
    print(f"  Rounds  : {rounds}")
    print(f"  Backend : {backend}")
    print(f"{'='*60}\n")

    # ── Initialise logger ──────────────────────────────────────────────────────
    logger = DebateLogger(output_dir=args.output_dir, topic=topic)
    logger.log_round_header(0)  # Preamble section

    # ── Create agents ──────────────────────────────────────────────────────────
    print("[1/4] Creating agents...")
    moderator = create_moderator(backend=backend)
    optimist = create_optimist(backend=backend)
    skeptic = create_skeptic(backend=backend)
    analyst = create_analyst(backend=backend)

    all_agents = [moderator, optimist, skeptic, analyst]

    # ── Speaker selector ───────────────────────────────────────────────────────
    print("[2/4] Configuring speaker selector...")
    selector = SpeakerSelector(agents=all_agents)

    # ── Configure GroupChat ────────────────────────────────────────────────────
    print("[3/4] Building GroupChat...")

    # Total turns = (4 agents per round) × rounds + small buffer for summaries
    max_turns = (len(AGENT_SEQUENCE) * rounds) + len(AGENT_SEQUENCE) + 2

    groupchat = autogen.GroupChat(
        agents=all_agents,
        messages=[],
        max_round=max_turns,
        speaker_selection_method=selector.next_speaker,
        # Do not allow the same agent twice in a row (handled by selector too)
        allow_repeat_speaker=False,
    )

    # Shared LLM config for the manager (uses moderator-level temp)
    from config.llm_config import get_base_config, MODERATOR_TEMP
    manager_llm = get_base_config(temperature=MODERATOR_TEMP, backend=backend)

    manager = autogen.GroupChatManager(
        groupchat=groupchat,
        llm_config=manager_llm,
        is_termination_msg=lambda msg: (
            "TERMINATE" in msg.get("content", "")
            or selector.is_terminated
        ),
    )

    # ── Run the debate ─────────────────────────────────────────────────────────
    print("[4/4] Starting debate...\n")
    opening_prompt = build_initial_prompt(topic, rounds)

    # We use a UserProxyAgent as the "host" that kicks off the GroupChat
    host = autogen.UserProxyAgent(
        name="Host",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,   # Host never replies again after opening
        code_execution_config=False,
        is_termination_msg=lambda msg: "TERMINATE" in msg.get("content", ""),
    )

    try:
        host.initiate_chat(
            manager,
            message=opening_prompt,
            clear_history=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"\n⚠️  Debate interrupted: {exc}")
        traceback.print_exc()

    # ── Log all messages ───────────────────────────────────────────────────────
    messages = groupchat.messages
    _log_messages(messages, logger, rounds)

    return messages, logger


def _log_messages(
    messages: list[dict],
    logger: DebateLogger,
    rounds: int,
) -> None:
    """
    Replay GroupChat messages into the DebateLogger, inserting round headers
    based on position in the AGENT_SEQUENCE rotation.
    """
    agents_per_round = len(AGENT_SEQUENCE)
    current_round = 0

    for idx, msg in enumerate(messages):
        # Determine round number (each block of agents_per_round = one round)
        round_num = (idx // agents_per_round) + 1
        if round_num != current_round:
            current_round = round_num
            if current_round <= rounds + 1:
                logger.log_round_header(current_round)

        name = msg.get("name") or msg.get("role", "Unknown")
        content = msg.get("content", "")

        if content and content.strip():
            logger.log_message(name, content)


# ── Evaluation ──────────────────────────────────────────────────────────────────
def conduct_evaluation(
    messages: list[dict],
    logger: DebateLogger,
    backend: str,
) -> dict:
    """
    Build a transcript string and pass it to the Evaluator agent.
    Log structured results.
    """
    print("\n[Evaluator] Analysing debate transcript...")

    # Build plain-text transcript for the evaluator
    transcript_lines = []
    for msg in messages:
        name = msg.get("name") or msg.get("role", "Unknown")
        content = msg.get("content", "").strip()
        if content:
            transcript_lines.append(f"[{name}]: {content}\n")
    transcript = "\n".join(transcript_lines)

    try:
        evaluation = run_evaluation(transcript=transcript, backend=backend)
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️  Evaluation failed: {exc}")
        evaluation = {
            "winner": "Undetermined",
            "scores": {},
            "logical_fallacies": [],
            "key_disagreements": [],
            "consensus_points": [],
            "reasoning": f"Evaluation failed: {exc}",
            "summary": "Evaluation could not be completed.",
        }

    logger.log_evaluation(evaluation)
    return evaluation


# ── Main ────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # Validate API key early
    if args.backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY is not set.\n"
            "Export it with: export OPENAI_API_KEY=<your-key>\n"
            "Or switch to Ollama with --backend ollama"
        )
        sys.exit(1)

    # ── Run debate ─────────────────────────────────────────────────────────────
    messages, logger = run_debate(args)

    # ── Evaluation ─────────────────────────────────────────────────────────────
    evaluation = {}
    if not args.no_eval:
        evaluation = conduct_evaluation(messages, logger, args.backend)

    # ── Close logger ───────────────────────────────────────────────────────────
    log_path = logger.close()

    # ── Final console summary ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Debate complete!")
    print(f"  Transcript saved to: {log_path}")
    if evaluation.get("winner"):
        print(f"  Most persuasive agent: {evaluation['winner']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
