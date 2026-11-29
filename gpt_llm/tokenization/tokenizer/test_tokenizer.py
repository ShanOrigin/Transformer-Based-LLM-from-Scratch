from pathlib import Path
from typing import Optional

from gpt_llm.config import MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import SPECIAL_TOKENS, VOCAB_SIZE
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT

DEFAULT_TEST_PROMPT = (
    "<|system|>You are a helpful assistant.<|endoftext|>\n"
    "<|user|>Hi, my name is Shantanu! BPRT works cleanly in 2026.<|endoftext|>\n"
    "<|assistant|>Hello Shantanu! How can I help you today?<|endoftext|>"
)


def test_tokenizer(
    prompt: Optional[str] = None,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    expected_vocab_size: int = VOCAB_SIZE,
) -> None:
    """
    Loads saved tokenizer artifacts, verifies vocabulary size and special token IDs,
    and runs round-trip encode/decode verification on `prompt`.
    """
    test_text = prompt if prompt is not None else DEFAULT_TEST_PROMPT

    tokenizer = BPRT()
    tokenizer.load(vocab_file=vocab_file, merges_file=merges_file)

    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    assert test_text == decoded, "Round-trip encode/decode mismatch!"
    assert tokenizer.vocab_size == expected_vocab_size, (
        f"Expected vocab size {expected_vocab_size}, got {tokenizer.vocab_size}"
    )

    print("\n[Tokenizer Verification]")
    print(f"  Vocab Size   : {tokenizer.vocab_size}")
    print(f"  Special IDs  : { {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS} }")
    print(f"  Token Count  : {len(encoded)}")
    print(f"  Encoded IDs  : {encoded}")
    print(f"  Decoded Text :\n{decoded}")
    print("  Round-Trip   : OK")


if __name__ == "__main__":
    test_tokenizer()

# Run from project root:
# python -m gpt_llm.tokenization.tokenizer.test_tokenizer