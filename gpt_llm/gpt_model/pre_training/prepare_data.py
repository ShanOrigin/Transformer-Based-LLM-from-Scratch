from pathlib import Path

from gpt_llm.config import (
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    MERGES_PATH,
    VOCAB_PATH,
)
from gpt_llm.gpt_model.pre_training.data_preparation import encode_and_cache_corpus
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT


def prepare_data(
    corpus_file: str | Path = CORPUS_PATH,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    cache_out: str | Path = CORPUS_TOKENS_CACHED_PATH,
    chunk_mb: float = 25.0,
    show_progress: bool = True,
) -> Path:
    """
    Loads the trained `BPRT` tokenizer, encodes `corpus_file` in streaming chunks,
    and saves the resulting 1D `.pt` token tensor to `cache_out`.
    """
    tokenizer = BPRT()
    tokenizer.load(vocab_file=vocab_file, merges_file=merges_file)

    token_tensor = encode_and_cache_corpus(
        corpus_file=corpus_file,
        tokenizer=tokenizer,
        save_path=cache_out,
        chunk_mb=chunk_mb,
        show_progress=show_progress,
    )

    out_path = Path(cache_out)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Encoded & Cached {token_tensor.size(0):,} tokens ({size_mb:.1f} MB) -> {out_path}")
    return out_path


if __name__ == "__main__":
    prepare_data()

# Run from project root:
# python -m gpt_llm.gpt_model.pre_training.prepare_data