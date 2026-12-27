"""
CLI commands for interactive LLM chat orchestration.

Commands:
    orch : Run the interactive LLM chat orchestration loop.
"""

import argparse

from gpt_llm.orchestration.orchestration import (
    DEFAULT_SYSTEM_PROMPT,
    orchestration,
)
from gpt_llm.parameters import (
    MAX_NEW_TOKENS,
    PENALTY_WINDOW,
    REPETITION_PENALTY,
    TEMPERATURE,
    TOP_K,
    TOP_P,
)


# ============================================================
# ORCHESTRATION / INTERACTIVE CHAT
# ============================================================

def handle_orchestration(args: argparse.Namespace) -> None:
    """
    Handle interactive LLM chat orchestration using the supplied CLI arguments.
    """

    orchestration(
        turns=args.turns,
        checkpoint_path=args.checkpoint,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        penalty_window=args.penalty_window,
        system_prompt=args.system_prompt,
        device=args.device,
    )


# ============================================================
# PARSER REGISTRATION
# ============================================================

def register_orchestration_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """
    Register the `orch` command on the CLI subparser.
    """

    orch_parser = subparsers.add_parser(
        "orch",
        help="Run interactive LLM chat orchestration loop.",
    )

    orch_parser.add_argument(
        "--turns",
        type=int,
        default=None,
        help="Number of chat turns (default: infinite until 'exit' or 'quit').",
    )

    orch_parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to a specific model checkpoint (.pt).",
    )

    orch_parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help=f"Maximum number of new tokens to generate per turn (default: {MAX_NEW_TOKENS}).",
    )

    orch_parser.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE,
        help=f"Sampling temperature (default: {TEMPERATURE}).",
    )

    orch_parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help=f"Top-k sampling cutoff (default: {TOP_K}).",
    )

    orch_parser.add_argument(
        "--top-p",
        type=float,
        default=TOP_P,
        help=f"Nucleus (top-p) sampling threshold (default: {TOP_P}).",
    )

    orch_parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=REPETITION_PENALTY,
        help=f"Repetition penalty factor (default: {REPETITION_PENALTY}).",
    )

    orch_parser.add_argument(
        "--penalty-window",
        type=int,
        default=PENALTY_WINDOW,
        help=f"Token window for repetition penalty (default: {PENALTY_WINDOW}).",
    )

    orch_parser.add_argument(
        "--system-prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt for the chat session.",
    )

    orch_parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device (default: auto, uses cuda if available else cpu).",
    )

    orch_parser.set_defaults(
        func=handle_orchestration,
    )
