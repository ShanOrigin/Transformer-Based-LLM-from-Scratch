import argparse
import sys

from gpt_llm.config import (
    BEST_CHECKPOINT_FILE,
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    FINAL_CHECKPOINT_FILE,
    MERGES_PATH,
    VOCAB_PATH,
)
from gpt_llm.gpt_model.pre_training.prepare_data import prepare_data
from gpt_llm.gpt_model.pre_training.train_model import run_pretraining
from gpt_llm.gpt_model.pre_training.trainer import RESUME_CHECKPOINT_FILE
from gpt_llm.orchestration.orchestration import orchestration
from gpt_llm.parameters import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    EPOCHS,
    LEARNING_RATE,
    STEPS_PER_EPOCH,
    VOCAB_SIZE,
)
from gpt_llm.tokenization.corpus.download_datasets import (
    download_fineweb_edu,
    download_smoltalk_chat,
)
from gpt_llm.tokenization.tokenizer.test_tokenizer import test_tokenizer
from gpt_llm.tokenization.tokenizer.train_tokenizer import train_tokenizer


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
    """Delegates tokenizer training and saving to `train_tokenizer()`."""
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


def handle_pretrain_prepare(args: argparse.Namespace) -> None:
    """Delegates streaming corpus encoding and `.pt` caching to `prepare_data()`."""
    prepare_data(
        corpus_file=args.corpus,
        vocab_file=args.vocab,
        merges_file=args.merges,
        cache_out=args.cache_out,
        chunk_mb=args.chunk_mb,
    )


def handle_pretrain(args: argparse.Namespace) -> None:
    """Delegates GPT pre-training (with automatic pause/resume) to `run_pretraining()`."""
    run_pretraining(
        corpus_file=args.corpus,
        vocab_file=args.vocab,
        merges_file=args.merges,
        token_cache_file=args.cache,
        best_checkpoint_out=args.best_out,
        final_checkpoint_out=args.final_out,
        resume_checkpoint_out=args.resume_path,
        resume=not args.fresh,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        context_size=args.context_size,
        learning_rate=args.lr,
        device=args.device,
    )


def handle_orchestration(args: argparse.Namespace) -> None:
    """Runs the interactive chat orchestration loop."""
    orchestration(
        turns=args.turns,
        checkpoint_path=args.checkpoint,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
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

    # Command 4: pre-train-prepare
    prep_parser = subparsers.add_parser(
        "pre-train-prepare",
        help="Encode the pre-training corpus in streaming chunks and cache tokens to .pt.",
    )
    prep_parser.add_argument("--corpus", type=str, default=str(CORPUS_PATH))
    prep_parser.add_argument("--vocab", type=str, default=str(VOCAB_PATH))
    prep_parser.add_argument("--merges", type=str, default=str(MERGES_PATH))
    prep_parser.add_argument("--cache-out", type=str, default=str(CORPUS_TOKENS_CACHED_PATH))
    prep_parser.add_argument("--chunk-mb", type=float, default=25.0)
    prep_parser.set_defaults(func=handle_pretrain_prepare)

    # Command 5: pre-train
    pt_parser = subparsers.add_parser(
        "pre-train",
        help="Run GPTModel pre-training on the cached/streaming corpus (auto-resumes by default).",
    )
    pt_parser.add_argument("--corpus", type=str, default=str(CORPUS_PATH))
    pt_parser.add_argument("--vocab", type=str, default=str(VOCAB_PATH))
    pt_parser.add_argument("--merges", type=str, default=str(MERGES_PATH))
    pt_parser.add_argument("--cache", type=str, default=str(CORPUS_TOKENS_CACHED_PATH))
    pt_parser.add_argument("--best-out", type=str, default=str(BEST_CHECKPOINT_FILE))
    pt_parser.add_argument("--final-out", type=str, default=str(FINAL_CHECKPOINT_FILE))
    pt_parser.add_argument("--resume-path", type=str, default=str(RESUME_CHECKPOINT_FILE))
    pt_parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing resume checkpoint and start pre-training from Step 0.",
    )
    pt_parser.add_argument("--epochs", type=int, default=EPOCHS)
    pt_parser.add_argument("--steps-per-epoch", type=int, default=STEPS_PER_EPOCH)
    pt_parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    pt_parser.add_argument("--context-size", type=int, default=CONTEXT_SIZE)
    pt_parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    pt_parser.add_argument("--device", type=str, default=None)
    pt_parser.set_defaults(func=handle_pretrain)

    # Command 6: orchestration / interactive chat
    orch_parser = subparsers.add_parser(
        "orch",
        help="Run interactive LLM chat orchestration loop.",
    )
    orch_parser.add_argument(
        "--turns",
        type=int,
        default=None,
        help="Number of chat turns (default: infinite until 'exit').",
    )
    orch_parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to a specific model checkpoint (.pt).",
    )
    orch_parser.add_argument("--max-tokens", type=int, default=120)
    orch_parser.add_argument("--temperature", type=float, default=0.6)
    orch_parser.add_argument("--top-k", type=int, default=30)
    orch_parser.set_defaults(func=handle_orchestration)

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
# python manage.py test-tokenizer --prompt="any prompt" --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json" --vocab-size=8192

# Prepare pre-training token cache (all parameters):
# python manage.py pre-train-prepare --corpus="gpt_llm/tokenization/corpus/data_sets/fineweb_edu_200mb.txt" --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json" --cache-out="gpt_llm/gpt_model/pre_training/cache/fineweb_edu_tokens.pt" --chunk-mb=25.0

# Pre-train (auto-resumes if resume checkpoint exists):
# python manage.py pre-train

# Pre-train fresh from Step 0 (ignores existing resume checkpoint):
# python manage.py pre-train --fresh

# Pre-train (all explicit parameters):
# python manage.py pre-train --corpus="gpt_llm/tokenization/corpus/data_sets/fineweb_edu_200mb.txt" --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json" --cache="gpt_llm/gpt_model/pre_training/cache/fineweb_edu_tokens.pt" --best-out="gpt_llm/gpt_model/model/checkpoints/gpt_v2_pretrain_best.pt" --final-out="gpt_llm/gpt_model/model/checkpoints/gpt_v2_pretrain_final.pt" --resume-path="gpt_llm/gpt_model/model/checkpoints/gpt_v2_pretrain_resume.pt" --epochs=10 --steps-per-epoch=800 --batch-size=16 --context-size=256 --lr=0.0005

# Infinite chat loop (type 'exit' to quit):
# python manage.py orch

# Run for exactly 3 user turns:
# python manage.py orch --turns=3

# Run with all explicit parameters:
# python manage.py orch --turns=3 --checkpoint="gpt_llm/gpt_model/model/checkpoints/gpt_v2_pretrain_final.pt" --max-tokens=120 --temperature=0.6 --top-k=30