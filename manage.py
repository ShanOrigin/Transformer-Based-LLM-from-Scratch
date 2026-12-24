
import argparse
import sys

from gpt_llm.manage.download_dataset_commands import (
    register_download_command,
)
from gpt_llm.manage.train_or_test_tokenizer_commands import (
    register_tokenizer_commands,
)
from gpt_llm.manage.embedding_test_commands import (
    register_embedding_test_command,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the main CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="manage.py",
        description="CLI management utility for the Transformer LLM pipeline.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # Command 1: Download datasets
    register_download_command(subparsers)

    # Command 2: Train or test tokenizer
    register_tokenizer_commands(subparsers)

    # Command 3: Test embeddings
    register_embedding_test_command(subparsers)

    return parser


def main() -> None:
    """Parse arguments and execute the selected command."""

    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)

    except (FileNotFoundError, ValueError, KeyError, AssertionError) as err:
        print(f"\n[manage.py Error] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()


# ============================================================
# COMMAND HELP
# ============================================================

# Display all available commands:
# python manage.py --help

# Display download command arguments:
# python manage.py download --help

# Display tokenizer training arguments:
# python manage.py train-tokenizer --help

# Display tokenizer testing arguments:
# python manage.py test-tokenizer --help

# Display embedding test command help:
# python manage.py test-embeddings --help



# ============================================================
# 1. DOWNLOAD DATASETS
# ============================================================

# Download both datasets (default parameters):
# python manage.py download

# Download both datasets (all parameters):
# python manage.py download --dataset=all --fineweb-mb=200.0 --smoltalk-mb=15.0 --max-chars=900

# Download only FineWeb-Edu:
# python manage.py download --dataset=fineweb

# Download FineWeb-Edu (custom size):
# python manage.py download --dataset=fineweb --fineweb-mb=512.0

# Download only SmolTalk:
# python manage.py download --dataset=smoltalk

# Download SmolTalk (custom size):
# python manage.py download --dataset=smoltalk --smoltalk-mb=512.0

# Download SmolTalk (custom dialogue length):
# python manage.py download --dataset=smoltalk --smoltalk-mb=512.0 --max-chars=1500

# Download both datasets (custom sizes and dialogue length):
# python manage.py download --dataset=all --fineweb-mb=2048.0 --smoltalk-mb=512.0 --max-chars=1500

# Download FineWeb-Edu (custom size):
#python manage.py download --dataset=fineweb --fineweb-mb=200.0

# Download SmolTalk (512 MB):
# python manage.py download --dataset=smoltalk --smoltalk-mb=512.0 --max-chars=1500


# ============================================================
# 2.0 TRAIN TOKENIZER
# ============================================================

# Train tokenizer (all parameters):
# python manage.py train-tokenizer --corpus="corpus file path" --vocab-size=8192 --chunk-mb=25.0 --vocab-out="vocab file path" --merges-out="merges file path"

# Train tokenizer (default parameters):
# python manage.py train-tokenizer

# Train tokenizer (custom corpus):
# python manage.py train-tokenizer --corpus="gpt_llm/tokenization/corpus/data_sets/fineweb_edu.txt"

# Train tokenizer (custom vocabulary size):
# python manage.py train-tokenizer --vocab-size=8192

# Train tokenizer (custom chunk size):
# python manage.py train-tokenizer --chunk-mb=50.0

# Train tokenizer (custom output paths):
# python manage.py train-tokenizer --vocab-out="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges-out="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json"

# Train tokenizer (quiet mode):
# python manage.py train-tokenizer --quiet

# Train English tokenizer using FineWeb-Edu:
#python manage.py train-tokenizer --corpus="gpt_llm/tokenization/corpus/data_sets/fineweb_edu.txt" --vocab-size=8192 --chunk-mb=25.0 --vocab-out="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges-out="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json"


# ============================================================
# 2.1 TEST TOKENIZER
# ============================================================

# Test tokenizer (all parameters):
# python manage.py test-tokenizer --prompt="Your test text" --vocab="vocab file path" --merges="merges file path" --vocab-size=8192

# Test tokenizer (default parameters):
# python manage.py test-tokenizer

# Test tokenizer with a custom prompt:
# python manage.py test-tokenizer --prompt="Hello, how are you?"

# Test tokenizer with a custom vocabulary:
# python manage.py test-tokenizer --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json"

# Test tokenizer with custom merges:
# python manage.py test-tokenizer --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json"

# Test tokenizer with custom vocabulary size:
# python manage.py test-tokenizer --vocab-size=8192

# Test English tokenizer (all parameters):
#python manage.py test-tokenizer --prompt="Explain how a transformer-based language model works." --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json" --vocab-size=8192


# ============================================================
# 3. EMBEDDINGS
# ============================================================

# Run embedding test with all default parameters:
# python manage.py test-embeddings

# Test with a simple sentence:
# python manage.py test-embeddings --text="Hello, how are you?"

# Custom text with 5 tokens and 4 vector dimensions:
# python manage.py test-embeddings --text="Hello world!" --max-tokens=5 --vector-dimensions=4

# Run complete test on CPU:
# python manage.py test-embeddings --text="Explain token embeddings." --max-tokens=10 --vector-dimensions=8 --device=cpu

# Run complete test on CUDA:
# python manage.py test-embeddings --text="Explain positional embeddings." --max-tokens=10 --vector-dimensions=8 --device=cuda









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

# Prepare SFT chat token cache (default parameters):
# python manage.py sft-prepare

# Prepare SFT chat token cache (all explicit parameters):
# python manage.py sft-prepare --sft-data="gpt_llm/tokenization/corpus/data_sets/smoltalk_chat_15mb.jsonl" --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json" --cache-out="gpt_llm/gpt_model/pre_training/cache/smoltalk_sft_tokens.pt" --context-size=256

# SFT train (auto-resumes if SFT resume checkpoint exists):
# python manage.py sft-train

# SFT train fresh from Step 0 (ignores existing SFT resume checkpoint):
# python manage.py sft-train --fresh

# SFT train (all explicit parameters):
# python manage.py sft-train --base-checkpoint="gpt_llm/gpt_model/model/checkpoints/gpt_v2_pretrain_best.pt" --sft-data="gpt_llm/tokenization/corpus/data_sets/smoltalk_chat_15mb.jsonl" --vocab="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_vocab.json" --merges="gpt_llm/tokenization/tokenizer/artifacts/english_tokenizer_merges.json" --cache="gpt_llm/gpt_model/pre_training/cache/smoltalk_sft_tokens.pt" --best-out="gpt_llm/gpt_model/model/checkpoints/gpt_v2_chat_best.pt" --final-out="gpt_llm/gpt_model/model/checkpoints/gpt_v2_chat_final.pt" --resume-path="gpt_llm/gpt_model/model/checkpoints/gpt_v2_chat_resume.pt" --epochs=3 --batch-size=8 --context-size=256 --lr=0.00006

# Infinite chat loop (type 'exit' to quit):
# python manage.py orch

# Run for exactly 3 user turns:
# python manage.py orch --turns=3

# Run with all explicit parameters:
# python manage.py orch --turns=3 --checkpoint="gpt_llm/gpt_model/model/checkpoints/gpt_v2_chat_best.pt" --max-tokens=80 --temperature=0.55 --top-k=30 --top-p=0.9 --repetition-penalty=1.22 --penalty-window=64