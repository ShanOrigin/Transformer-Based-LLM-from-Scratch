
import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
    
from gpt_llm.commands.download_dataset_commands import (
    register_download_command,
)
from gpt_llm.commands.train_or_test_tokenizer_commands import (
    register_tokenizer_commands,
)
from gpt_llm.commands.embedding_test_commands import (
    register_embedding_test_command,
)
from gpt_llm.commands.pre_train_preparation_commands import (
    register_pretrain_prepare_command,
)

from gpt_llm.commands.model_pretraining_commands import (
    register_pretraining_commands,
)
from gpt_llm.commands.orchestration_commands import (
    register_orchestration_command,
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
    
    # Command 4: pre-train-prepare
    register_pretrain_prepare_command(subparsers)

    # Command 5 : model pretraining
    register_pretraining_commands(subparsers)

    # Command 6 : orchestration / interactive chat
    register_orchestration_command(subparsers)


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


# ============================================================
# 4. PRE-TRAIN DATA PREPARATION
# ============================================================

# Prepare and cache the complete pre-training corpus with default parameters:
# python manage.py pre-train-prepare

# Specify a custom corpus file:
# python manage.py pre-train-prepare --corpus="path/to/corpus.txt"

# Use custom tokenizer vocabulary and merges files:
# python manage.py pre-train-prepare --vocab="path/to/vocab.json" --merges="path/to/merges.json"

# Save the tokenized corpus to a custom cache file:
# python manage.py pre-train-prepare --cache-out="path/to/tokens.pt"

# Process the corpus using 50 MB chunks:
# python manage.py pre-train-prepare --chunk-mb=50

# Use custom corpus, cache output, and chunk size:
# python manage.py pre-train-prepare --corpus="path/to/corpus.txt" --cache-out="path/to/tokens.pt" --chunk-mb=50



# ============================================================
# 5. PRE-TRAIN
# ============================================================

# Run GPT pre-training with default settings (1 hour):
# python manage.py pre-train

# Train for 30 minutes:
# python manage.py pre-train --hours=0.5

# Train for 2 hours:
# python manage.py pre-train --hours=2

# Train for 1.5 hours:
# python manage.py pre-train --hours=1.5

# Resume training automatically from the latest checkpoint:
# python manage.py pre-train

# Start a fresh training session:
# python manage.py pre-train --fresh

# Train explicitly using CPU:
# python manage.py pre-train --device=cpu

# Train explicitly using CUDA:
# python manage.py pre-train --device=cuda

# Train explicitly using Apple MPS:
# python manage.py pre-train --device=mps

# Customize batch size and context length:
# python manage.py pre-train --batch-size=16 --context-size=256

# Customize learning rate and weight decay:
# python manage.py pre-train --lr=0.0003 --weight-decay=0.01

# Customize evaluation frequency:
# python manage.py pre-train --eval-interval=100 --eval-batches=10

# Customize checkpoint frequency:
# python manage.py pre-train --checkpoint-interval=50

# Specify custom dataset and cache paths:
# python manage.py pre-train --corpus="path/to/corpus.txt" --cache="path/to/tokens.pt"

# Specify custom checkpoint destinations:
# python manage.py pre-train --best-out="checkpoints/best.pt" --final-out="checkpoints/final.pt" --resume-path="checkpoints/resume.pt"

# Combine custom duration, batch size, and device:
# python manage.py pre-train --hours=1.5 --batch-size=16 --device=cuda

# Stop safely during training:
# Press Ctrl+C
#
# Run the same command again to resume from the latest checkpoint.


