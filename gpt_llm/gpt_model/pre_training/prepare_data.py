from pathlib import Path

from gpt_llm.config import (
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    MERGES_PATH,
    VOCAB_PATH,
)

from gpt_llm.parameters import VOCAB_SIZE

from gpt_llm.gpt_model.pre_training.data_preparation import (
    encode_and_cache_corpus,
)

from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT

from gpt_llm.utils.progress_bar import Progress


# =============================================================
# 1. PREPARE PRE-TRAINING DATASET
# =============================================================

def prepare_data(
    corpus_file: str | Path = CORPUS_PATH,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    cache_out: str | Path = CORPUS_TOKENS_CACHED_PATH,
    chunk_mb: float = 25.0,
    vocab_size: int = VOCAB_SIZE,
    show_progress: bool = True,
) -> Path:
    """
    Load the trained BPRT tokenizer, encode the complete corpus,
    and save its token IDs as a PyTorch tensor.

    Pipeline:
        Raw Text Corpus
            -> Trained BPRT Tokenizer
            -> Token IDs
            -> torch.int32 Tensor
            -> Cached .pt File

    Args:
        corpus_file: Source text corpus.
        vocab_file: Trained tokenizer vocabulary.
        merges_file: Trained tokenizer merge rules.
        cache_out: Destination token cache.
        chunk_mb: Approximate text processing chunk size.
        vocab_size: Expected tokenizer vocabulary size.
        show_progress: Display encoding progress.

    Returns:
        Path to the generated token cache.

    Raises:
        FileNotFoundError: If a required source file is missing.
        RuntimeError: If the loaded tokenizer vocabulary is invalid.
    """

    corpus_path = Path(corpus_file)
    vocabulary_path = Path(vocab_file)
    merges_path = Path(merges_file)
    output_path = Path(cache_out)

    # ---------------------------------------------------------
    # 1. Validate source files
    # ---------------------------------------------------------

    if not corpus_path.is_file():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}"
        )

    if not vocabulary_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer vocabulary not found: {vocabulary_path}"
        )

    if not merges_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer merges not found: {merges_path}"
        )

    if chunk_mb <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if vocab_size <= 0:
        raise ValueError("Vocabulary size must be greater than zero.")

    # ---------------------------------------------------------
    # 2. Display preparation configuration
    # ---------------------------------------------------------

    corpus_size = corpus_path.stat().st_size
    corpus_size_mb = corpus_size / (1024 * 1024)

    print("\n" + "=" * 65)
    print(" PRE-TRAINING DATA PREPARATION ".center(65))
    print("=" * 65)

    print(f"{'Corpus':<25}: {corpus_path}")
    print(f"{'Corpus Size':<25}: {corpus_size_mb:.2f} MB")
    print(f"{'Tokenizer Vocabulary':<25}: {vocabulary_path}")
    print(f"{'Tokenizer Merges':<25}: {merges_path}")
    print(f"{'Vocabulary Size':<25}: {vocab_size:,}")
    print(f"{'Chunk Size':<25}: {chunk_mb:.2f} MB")
    print(f"{'Output Cache':<25}: {output_path}")

    # ---------------------------------------------------------
    # 3. Load trained tokenizer
    # ---------------------------------------------------------

    print("\n[DataPrep] Loading trained BPRT tokenizer...")

    tokenizer = BPRT()

    tokenizer.load(
        vocab_file=vocabulary_path,
        merges_file=merges_path,
    )

    if tokenizer.vocab_size != vocab_size:
        raise RuntimeError(
            "Loaded tokenizer vocabulary does not match "
            "the configured vocabulary size. "
            f"Expected {vocab_size:,}, "
            f"got {tokenizer.vocab_size:,}."
        )

    print(
        f"[DataPrep] Tokenizer loaded successfully "
        f"({tokenizer.vocab_size:,} tokens)."
    )

    # ---------------------------------------------------------
    # 4. Initialize data preparation progress
    # ---------------------------------------------------------

    progress = None

    if show_progress:
        progress = Progress(
            total=corpus_size,
            description="Pre-Training Data Preparation",
            unit="bytes",
        )

        progress.start()

    # ---------------------------------------------------------
    # 5. Encode and cache the complete corpus
    # ---------------------------------------------------------

    print("\n[DataPrep] Starting corpus encoding...")

    try:
        token_tensor = encode_and_cache_corpus(
            corpus_file=corpus_path,
            tokenizer=tokenizer,
            save_path=output_path,
            chunk_mb=chunk_mb,
            vocab_size=vocab_size,
            show_progress=False,
            progress=progress,
        )

        if progress is not None:
            progress.finish()

    except Exception:
        if progress is not None:
            progress.close()

        raise

    # ---------------------------------------------------------
    # 6. Display final cache information
    # ---------------------------------------------------------

    cache_size_mb = output_path.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 65)
    print(" DATA PREPARATION COMPLETED ".center(65))
    print("=" * 65)

    print(f"{'Total Tokens':<25}: {token_tensor.numel():,}")
    print(f"{'Tensor Shape':<25}: {tuple(token_tensor.shape)}")
    print(f"{'Tensor Data Type':<25}: {token_tensor.dtype}")
    print(f"{'Cache Size':<25}: {cache_size_mb:.2f} MB")
    print(f"{'Cache Location':<25}: {output_path}")

    print("\n[SUCCESS] Pre-training token cache is ready.")

    return output_path


# =============================================================
# 2. SCRIPT ENTRY POINT
# =============================================================

if __name__ == "__main__":
    prepare_data()


# =============================================================
# 3. USAGE
# =============================================================

# Run from project root:
# python -m gpt_llm.gpt_model.pre_training.prepare_data

# Prepare a custom corpus:
# prepare_data(corpus_file="path/to/corpus.txt")

# Use a custom chunk size:
# prepare_data(chunk_mb=50.0)

# Save tokens to a custom cache:
# prepare_data(cache_out="path/to/tokens.pt")

# Disable progress display:
# prepare_data(show_progress=False)