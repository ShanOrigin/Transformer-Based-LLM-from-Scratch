
"""
CLI commands for downloading training datasets.

Commands:
    download : Download FineWeb-Edu, SmolTalk, or both datasets.
"""

import argparse

# ============================================================
# DOWNLOAD DATASETS
# ============================================================

def handle_download(args: argparse.Namespace) -> None:
    """
    Handle dataset downloading based on the selected dataset.

    Supported datasets:
        all      : Download FineWeb-Edu and SmolTalk.
        fineweb  : Download only FineWeb-Edu.
        smoltalk : Download only SmolTalk.
    """

    target = args.dataset.lower()

    from gpt_llm.tokenization.corpus.download_datasets import (
        download_fineweb_edu,
        download_smoltalk_chat,
    )


    if target in ("all", "fineweb"):
        download_fineweb_edu(
            target_mb=args.fineweb_mb,
        )

    if target in ("all", "smoltalk"):
        download_smoltalk_chat(
            target_mb=args.smoltalk_mb,
            max_chars_per_dialogue=args.max_chars,
        )

    print("\n[manage.py] Dataset download complete.")


# ============================================================
# REGISTER DOWNLOAD COMMAND
# ============================================================

def register_download_command(subparsers) -> None:
    """Register the dataset download command."""

    download_parser = subparsers.add_parser(
        "download",
        help="Download FineWeb-Edu and SmolTalk datasets locally.",
        description="Stream and save datasets for language model training.",
    )

    download_parser.add_argument(
        "--dataset",
        type=str,
        choices=["all", "fineweb", "smoltalk"],
        default="all",
        help="Select which dataset to download.",
    )

    download_parser.add_argument(
        "--fineweb-mb",
        type=float,
        default=200.0,
        help="Target FineWeb-Edu download size in MB.",
    )

    download_parser.add_argument(
        "--smoltalk-mb",
        type=float,
        default=15.0,
        help="Target SmolTalk download size in MB.",
    )

    download_parser.add_argument(
        "--max-chars",
        type=int,
        default=900,
        help="Maximum formatted dialogue length in characters for SmolTalk.",
    )

    download_parser.set_defaults(
        func=handle_download,
    )
