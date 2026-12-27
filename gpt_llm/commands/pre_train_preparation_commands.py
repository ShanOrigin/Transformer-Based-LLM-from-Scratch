
import argparse

from gpt_llm.config import (
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    MERGES_PATH,
    VOCAB_PATH,
)

from gpt_llm.parameters import VOCAB_SIZE

from gpt_llm.gpt_model.pre_training.prepare_data import prepare_data


# =============================================================
# 1. PRE-TRAINING DATA PREPARATION HANDLER
# =============================================================

def handle_pretrain_prepare(args: argparse.Namespace) -> None:
    """
    Handle pre-training corpus encoding and token cache generation.

    Delegates the complete preparation process to prepare_data().
    """

    prepare_data(
        corpus_file=args.corpus,
        vocab_file=args.vocab,
        merges_file=args.merges,
        cache_out=args.cache_out,
        chunk_mb=args.chunk_mb,
        vocab_size=args.vocab_size,
        show_progress=not args.no_progress,
    )


# =============================================================
# 2. REGISTER CLI COMMAND
# =============================================================

def register_pretrain_prepare_command(
    subparsers: argparse._SubParsersAction,
) -> None:
    """
    Register the pre-train-prepare command and its arguments.
    """

    prep_parser = subparsers.add_parser(
        "pre-train-prepare",
        help=(
            "Encode the pre-training corpus using BPRT "
            "and cache token IDs as a PyTorch tensor."
        ),
    )

    prep_parser.add_argument(
        "--corpus",
        type=str,
        default=str(CORPUS_PATH),
        help="Path to the source pre-training corpus.",
    )

    prep_parser.add_argument(
        "--vocab",
        type=str,
        default=str(VOCAB_PATH),
        help="Path to the trained tokenizer vocabulary.",
    )

    prep_parser.add_argument(
        "--merges",
        type=str,
        default=str(MERGES_PATH),
        help="Path to the trained tokenizer merge rules.",
    )

    prep_parser.add_argument(
        "--cache-out",
        type=str,
        default=str(CORPUS_TOKENS_CACHED_PATH),
        help="Output path for the pre-tokenized .pt cache.",
    )

    prep_parser.add_argument(
        "--chunk-mb",
        type=float,
        default=25.0,
        help="Approximate text chunk size in MB.",
    )

    prep_parser.add_argument(
        "--vocab-size",
        type=int,
        default=VOCAB_SIZE,
        help="Expected tokenizer vocabulary size.",
    )

    prep_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable corpus encoding progress output.",
    )

    prep_parser.set_defaults(
        func=handle_pretrain_prepare
    )
