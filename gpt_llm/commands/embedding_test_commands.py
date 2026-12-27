
"""
CLI command for testing the tokenizer and embedding pipeline.

Command:
    test-embeddings : Test tokenization, token embeddings, and positional embeddings.
"""

import argparse

import torch

from gpt_llm.embeddings.test_embeddings import test_embeddings


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

DEFAULT_TEXT = "Hello! Explain how a Transformer works."
DEFAULT_MAX_TOKENS = 10
DEFAULT_VECTOR_DIMENSIONS = 8
DEFAULT_DEVICE = "auto"


# ============================================================
# TEST EMBEDDINGS
# ============================================================

def handle_embedding_test(args: argparse.Namespace) -> None:
    """
    Handle embedding testing using the supplied CLI arguments.
    """
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )

    test_embeddings(
        text=args.text,
        max_tokens=args.max_tokens,
        vector_dimensions=args.vector_dimensions,
        device=device,
    )


# ============================================================
# REGISTER EMBEDDING TEST COMMAND
# ============================================================

def register_embedding_test_command(subparsers) -> None:
    """Register the embedding testing command."""

    embedding_parser = subparsers.add_parser(
        "test-embeddings",
        help="Test tokenizer and embedding pipeline.",
        description=(
            "Test tokenization, token embeddings, "
            "and positional embeddings."
        ),
    )

    embedding_parser.add_argument(
        "--text",
        type=str,
        default=DEFAULT_TEXT,
        help="Input text to tokenize and test.",
    )

    embedding_parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of token vectors to display.",
    )

    embedding_parser.add_argument(
        "--vector-dimensions",
        type=int,
        default=DEFAULT_VECTOR_DIMENSIONS,
        help="Number of vector dimensions to display.",
    )

    embedding_parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default=DEFAULT_DEVICE,
        help="Execution device (default: auto, uses cuda if available else cpu).",

    )

    embedding_parser.set_defaults(
        func=handle_embedding_test,
    )
