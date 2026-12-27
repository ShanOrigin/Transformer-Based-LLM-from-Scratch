
"""
CLI commands for tokenizer training and testing.

Commands:
    train-tokenizer : Train BPRT and save tokenizer artifacts.
    test-tokenizer  : Load and test a trained BPRT tokenizer.
"""

import argparse

from gpt_llm.config import CORPUS_PATH, MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import VOCAB_SIZE

from gpt_llm.tokenization.tokenizer.train_tokenizer import train_tokenizer
from gpt_llm.tokenization.tokenizer.test_tokenizer import test_tokenizer


# ============================================================
# TRAIN TOKENIZER
# ============================================================

def handle_train_tokenizer(args: argparse.Namespace) -> None:
    """Handle tokenizer training and artifact generation."""

    train_tokenizer(
        corpus_file=args.corpus,
        vocab_size=args.vocab_size,
        chunk_mb=args.chunk_mb,
        vocab_out=args.vocab_out,
        merges_out=args.merges_out,
        show_progress=not args.quiet,
    )


def register_train_tokenizer_command(subparsers) -> None:
    """Register the tokenizer training command."""

    train_parser = subparsers.add_parser(
        "train-tokenizer",
        help="Train BPRT tokenizer and save vocabulary and merges.",
    )

    train_parser.add_argument(
        "--corpus",
        type=str,
        default=str(CORPUS_PATH),
        help="Path to the training corpus.",
    )

    train_parser.add_argument(
        "--vocab-size",
        type=int,
        default=VOCAB_SIZE,
        help="Target tokenizer vocabulary size.",
    )

    train_parser.add_argument(
        "--chunk-mb",
        type=float,
        default=25.0,
        help="Corpus chunk size in MB during training.",
    )

    train_parser.add_argument(
        "--vocab-out",
        type=str,
        default=str(VOCAB_PATH),
        help="Output path for the vocabulary JSON file.",
    )

    train_parser.add_argument(
        "--merges-out",
        type=str,
        default=str(MERGES_PATH),
        help="Output path for the merges JSON file.",
    )

    train_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable tokenizer training progress output.",
    )

    train_parser.set_defaults(func=handle_train_tokenizer)


# ============================================================
# TEST TOKENIZER
# ============================================================

def handle_test_tokenizer(args: argparse.Namespace) -> None:
    """Handle loading and testing of a trained tokenizer."""

    test_tokenizer(
        prompt=args.prompt,
        vocab_file=args.vocab,
        merges_file=args.merges,
        expected_vocab_size=args.vocab_size,
    )


def register_test_tokenizer_command(subparsers) -> None:
    """Register the tokenizer testing command."""

    test_parser = subparsers.add_parser(
        "test-tokenizer",
        help="Test a trained BPRT tokenizer.",
    )

    test_parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional text prompt to tokenize and decode.",
    )

    test_parser.add_argument(
        "--vocab",
        type=str,
        default=str(VOCAB_PATH),
        help="Path to the trained vocabulary JSON file.",
    )

    test_parser.add_argument(
        "--merges",
        type=str,
        default=str(MERGES_PATH),
        help="Path to the trained merges JSON file.",
    )

    test_parser.add_argument(
        "--vocab-size",
        type=int,
        default=VOCAB_SIZE,
        help="Expected tokenizer vocabulary size.",
    )

    test_parser.set_defaults(func=handle_test_tokenizer)


# ============================================================
# REGISTER ALL TOKENIZER COMMANDS
# ============================================================

def register_tokenizer_commands(subparsers) -> None:
    """Register all tokenizer-related CLI commands."""

    register_train_tokenizer_command(subparsers)
    register_test_tokenizer_command(subparsers)
