"""
Train and save a BPRT tokenizer.

The training workflow owns validation, progress coordination, artifact
verification, and the final summary. The BPRT class owns tokenization
algorithms and reports work through a callback.
"""

from pathlib import Path
from typing import Optional, Tuple

from gpt_llm.config import CORPUS_PATH, MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import SPECIAL_TOKENS, VOCAB_SIZE
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT
from gpt_llm.utils.progress_bar import Progress


def train_tokenizer(
    corpus_file: str | Path = CORPUS_PATH,
    vocab_size: int = VOCAB_SIZE,
    chunk_mb: float = 25.0,
    vocab_out: str | Path = VOCAB_PATH,
    merges_out: str | Path = MERGES_PATH,
    show_progress: bool = True,
) -> Tuple[Path, Path]:
    """
    Train BPRT on a corpus and save vocabulary and merge artifacts.

    Progress is updated from actual BPRT work:
        1. Bytes scanned while reading the corpus.
        2. BPE merges completed while constructing the vocabulary.

    ETA is calculated for the currently active phase. The future merge
    duration cannot be reliably predicted before merge training begins.
    """

    # ---------------------------------------------------------
    # 1. Validate input parameters
    # ---------------------------------------------------------

    corpus_path = Path(corpus_file)
    vocab_path = Path(vocab_out)
    merges_path = Path(merges_out)

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Training corpus not found: {corpus_path}"
        )

    if not corpus_path.is_file():
        raise ValueError(
            f"Corpus path is not a file: {corpus_path}"
        )

    corpus_size_bytes = corpus_path.stat().st_size

    if corpus_size_bytes == 0:
        raise ValueError(
            f"Training corpus is empty: {corpus_path}"
        )

    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError(
            f"Vocabulary size must be at least "
            f"{256 + len(SPECIAL_TOKENS)}."
        )

    if chunk_mb <= 0:
        raise ValueError(
            f"chunk_mb must be greater than zero, got {chunk_mb}."
        )

    if vocab_path.resolve() == merges_path.resolve():
        raise ValueError(
            "Vocabulary and merges output paths must be different."
        )

    chunk_bytes = int(chunk_mb * 1024 * 1024)
    corpus_size_mb = corpus_size_bytes / (1024 * 1024)

    # ---------------------------------------------------------
    # 2. Display training configuration
    # ---------------------------------------------------------

    print("\n========== TOKENIZER TRAINING ==========")
    print(f"Corpus          : {corpus_path}")
    print(f"Corpus Size     : {corpus_size_mb:.2f} MB")
    print(f"Target Vocab    : {vocab_size:,}")
    print(f"Special Tokens  : {len(SPECIAL_TOKENS)}")
    print(f"Chunk Size      : {chunk_mb:.2f} MB")
    print(f"Chunk Bytes     : {chunk_bytes:,}")
    print("Tokenizer       : BPRT")
    print("========================================\n")

    tokenizer = BPRT()
    progress: Optional[Progress] = None

    if show_progress:
        progress = Progress(
            total=None,
            description="Tokenizer Training",
            unit="work",
            refresh_interval=0.1,
        )

    # The first BPRT callback starts Progress after enabling its
    # tokenizer-specific layout, avoiding a generic stages panel.

    # ---------------------------------------------------------
    # 3. Connect BPRT progress callbacks to the shared renderer
    # ---------------------------------------------------------

    def report_progress(
        phase: str,
        current: int,
        total: int,
        current_vocab_size: int,
    ) -> None:
        """Forward real tokenizer workload updates to Progress."""

        if progress is None:
            return

        progress.show_tokenizer_progress(
            phase=phase,
            current=current,
            total=total,
            vocabulary_size=current_vocab_size,
            target_vocab_size=vocab_size,
        )

    try:
        # -----------------------------------------------------
        # 4. Train tokenizer
        # -----------------------------------------------------

        tokenizer.fit(
            corpus_file=corpus_path,
            vocab_size=vocab_size,
            max_train_bytes=chunk_bytes,
            progress_callback=report_progress if progress is not None else None,
        )

        # -----------------------------------------------------
        # 5. Validate the trained vocabulary
        # -----------------------------------------------------

        actual_vocab_size = tokenizer.vocab_size

        if actual_vocab_size != vocab_size:
            raise RuntimeError(
                "BPRT did not produce the requested vocabulary size. "
                f"Expected: {vocab_size:,}, "
                f"Generated: {actual_vocab_size:,}. "
                "The corpus may not contain enough distinct byte-pair merges."
            )

        special_tokens = tokenizer.special_tokens

        expected_special_ids = list(
            range(vocab_size - len(SPECIAL_TOKENS), vocab_size)
        )
        actual_special_ids = list(special_tokens.values())

        if actual_special_ids != expected_special_ids:
            raise RuntimeError(
                "Special token IDs do not match the expected reserved "
                f"vocabulary range. Expected: {expected_special_ids}, "
                f"Generated: {actual_special_ids}."
            )

        # -----------------------------------------------------
        # 6. Save tokenizer artifacts
        # -----------------------------------------------------

        if progress is not None:
            progress.set_status("Saving tokenizer artifacts")

        saved_vocab, saved_merges = tokenizer.save(
            vocab_file=vocab_path,
            merges_file=merges_path,
        )

        # -----------------------------------------------------
        # 7. Verify saved artifacts
        # -----------------------------------------------------

        if not saved_vocab.is_file() or saved_vocab.stat().st_size == 0:
            raise RuntimeError(
                f"Vocabulary artifact was not saved correctly: {saved_vocab}"
            )

        if not saved_merges.is_file() or saved_merges.stat().st_size == 0:
            raise RuntimeError(
                f"Merges artifact was not saved correctly: {saved_merges}"
            )

        if progress is not None:
            progress.show_tokenizer_progress(
                phase="Completed",
                current=1,
                total=1,
                vocabulary_size=tokenizer.vocab_size,
                target_vocab_size=vocab_size,
                force=True,
            )
            progress.finish(status="Completed")

        # -----------------------------------------------------
        # 8. Display final training summary
        # -----------------------------------------------------

        print("\n========== TOKENIZER SUMMARY ==========")
        print(f"Corpus          : {corpus_path.name}")
        print(f"Vocabulary Size : {tokenizer.vocab_size:,}")
        print(f"Merge Rules     : {len(tokenizer._merges):,}")
        print(f"Special Tokens  : {len(tokenizer.special_tokens)}")

        print("\nSpecial Token IDs:")
        for token, token_id in tokenizer.special_tokens.items():
            print(f"  {token:<20} : {token_id}")

        print("\nSaved Artifacts:")
        print(f"  Vocabulary    : {saved_vocab}")
        print(f"  Merges        : {saved_merges}")

        print("\n[Done] Tokenizer training completed successfully.")
        print("=======================================\n")

        return saved_vocab, saved_merges

    except Exception:
        if progress is not None:
            progress.close(status="Failed")
        raise

    finally:
        if progress is not None:
            progress.close()


if __name__ == "__main__":
    train_tokenizer()


# Run from project root:
# python -m gpt_llm.tokenization.tokenizer.train_tokenizer
