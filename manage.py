import argparse
import sys

from gpt_llm.config import CORPUS_PATH, MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import VOCAB_SIZE
from gpt_llm.tokenization.corpus.download_datasets import (
    download_fineweb_edu,
    download_smoltalk_chat,
)
from gpt_llm.tokenization.tokenizer.train_tokenizer import train_tokenizer
from gpt_llm.tokenization.tokenizer.test_tokenizer import test_tokenizer

def handle_download(args: argparse.Namespace) -> None:
    """Downloads offline datasets (FineWeb-Edu and/or SmolTalk) to disk."""
    target = args.dataset.lower()

    if target in ("all", "fineweb"):
        download_fineweb_edu(target_mb=args.fineweb_mb)

    if target in ("all", "smoltalk"):
        download_smoltalk_chat(
            target_mb=args.smoltalk_mb,
            max_chars_per_dialogue=args.max_chars,
        )

    print("\n[manage.py] Dataset download complete.")


def handle_train_tokenizer(args: argparse.Namespace) -> None:
    """Delegates tokenizer training and verification to `train_tokenizer()`."""
    train_tokenizer(
        corpus_file=args.corpus,
        vocab_size=args.vocab_size,
        chunk_mb=args.chunk_mb,
        vocab_out=args.vocab_out,
        merges_out=args.merges_out,
    )

def handle_test_tokenizer(args: argparse.Namespace) -> None:
    """Delegates tokenizer verification to `test_tokenizer()`."""
    test_tokenizer(
        prompt=args.prompt,
        vocab_file=args.vocab,
        merges_file=args.merges,
        expected_vocab_size=args.vocab_size,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manage.py",
        description="CLI management utility for the Transformer LLM pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Command 1: download
    dl_parser = subparsers.add_parser(
        "download",
        help="Stream and save FineWeb-Edu and SmolTalk datasets locally.",
    )
    dl_parser.add_argument("--dataset", type=str, choices=["all", "fineweb", "smoltalk"], default="all")
    dl_parser.add_argument("--fineweb-mb", type=float, default=200.0)
    dl_parser.add_argument("--smoltalk-mb", type=float, default=15.0)
    dl_parser.add_argument("--max-chars", type=int, default=900)
    dl_parser.set_defaults(func=handle_download)

    # Command 2: train-tokenizer
    tok_parser = subparsers.add_parser(
        "train-tokenizer",
        help="Train the BPRT tokenizer on the corpus and save vocab/merges.",
    )
    tok_parser.add_argument("--corpus", type=str, default=str(CORPUS_PATH))
    tok_parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    tok_parser.add_argument("--chunk-mb", type=float, default=25.0)
    tok_parser.add_argument("--vocab-out", type=str, default=str(VOCAB_PATH))
    tok_parser.add_argument("--merges-out", type=str, default=str(MERGES_PATH))
    tok_parser.set_defaults(func=handle_train_tokenizer)

    # Command 3: test-tokenizer
    test_tok_parser = subparsers.add_parser(
        "test-tokenizer",
        help="Load saved BPRT artifacts and verify round-trip encoding/decoding.",
    )
    test_tok_parser.add_argument("--prompt", type=str, default=None)
    test_tok_parser.add_argument("--vocab", type=str, default=str(VOCAB_PATH))
    test_tok_parser.add_argument("--merges", type=str, default=str(MERGES_PATH))
    test_tok_parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    test_tok_parser.set_defaults(func=handle_test_tokenizer)

    
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, KeyError, AssertionError) as err:
        print(f"\n[manage.py Error] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

# Download datasets (all parameters):
# python manage.py download --dataset=all --fineweb-mb=200.0 --smoltalk-mb=15.0 --max-chars=900

# Train tokenizer (all parameters):
# python manage.py train-tokenizer --corpus="gpt_llm/tokenization/corpus/data_sets/fineweb_edu_200mb.txt" --vocab-size=8192 --chunk-mb=25.0 --vocab-out="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges-out="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json"

# Test tokenizer (all parameters):
# python manage.py test-tokenizer --prompt=" any prompt" --vocab="vocab file path" --merges="merge file path" --vocab-size="vocab size number" 