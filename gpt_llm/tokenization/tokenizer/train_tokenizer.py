from pathlib import Path
from typing import Tuple

from gpt_llm.config import CORPUS_PATH, MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import VOCAB_SIZE
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT


def train_tokenizer(
    corpus_file: str | Path = CORPUS_PATH,
    vocab_size: int = VOCAB_SIZE,
    chunk_mb: float = 25.0,
    vocab_out: str | Path = VOCAB_PATH,
    merges_out: str | Path = MERGES_PATH,
    show_progress: bool = True,
) -> Tuple[Path, Path]:
    """
    Trains BPRT across the corpus in streaming chunks and saves vocab & merges artifacts.
    """
    chunk_bytes = int(chunk_mb * 1024 * 1024)

    tokenizer = BPRT()
    tokenizer.fit(
        corpus_file=corpus_file,
        vocab_size=vocab_size,
        max_train_bytes=chunk_bytes,
        show_progress=show_progress,
    )
    saved_vocab, saved_merges = tokenizer.save(
        vocab_file=vocab_out,
        merges_file=merges_out,
    )

    print(f"\nSaved Vocab  : {saved_vocab}")
    print(f"Saved Merges : {saved_merges}")
    print(f"Vocab Size   : {tokenizer.vocab_size}")

    return saved_vocab, saved_merges


if __name__ == "__main__":
    train_tokenizer()

# Run from project root:
# python -m gpt_llm.tokenization.tokenizer.train_tokenizer