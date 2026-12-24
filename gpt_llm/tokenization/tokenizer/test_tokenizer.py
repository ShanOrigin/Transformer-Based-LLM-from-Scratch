
from pathlib import Path
from typing import Optional

from gpt_llm.config import MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import SPECIAL_TOKENS, VOCAB_SIZE
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT


# =============================================================
# DEFAULT TEST CONFIGURATION
# =============================================================

DEFAULT_TEST_PROMPT = (
    "<|system|>You are a helpful assistant.<|endoftext|>\n"
    "<|user|>Hi, my name is Shantanu! BPRT works cleanly in 2026.<|endoftext|>\n"
    "<|assistant|>Hello Shantanu! How can I help you today?<|endoftext|>"
)


# =============================================================
# TERMINAL DISPLAY HELPERS
# =============================================================

def print_header(title: str) -> None:
    """Print a formatted section heading."""

    print("\n")
    print("=" * 75)
    print(f" {title}".center(75))
    print("=" * 75)


def print_subheader(title: str) -> None:
    """Print a smaller section heading."""

    print(f"\n--- {title} " + "-" * max(0, 65 - len(title)))


# =============================================================
# MAIN TOKENIZER TEST
# =============================================================

def test_tokenizer(
    prompt: Optional[str] = None,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    expected_vocab_size: int = VOCAB_SIZE,
) -> None:
    """
    Test the trained BPRT tokenizer.

    Pipeline:
        Input Text
            -> Load Tokenizer
            -> Encode Text
            -> Token IDs
            -> Decode Token IDs
            -> Round-Trip Validation

    Args:
        prompt: Input text to tokenize. Uses the default prompt if omitted.
        vocab_file: Path to the saved vocabulary artifact.
        merges_file: Path to the saved BPE merges artifact.
        expected_vocab_size: Expected tokenizer vocabulary size.
    """

    test_text = prompt if prompt is not None else DEFAULT_TEST_PROMPT

    # ---------------------------------------------------------
    # 1. Validate input
    # ---------------------------------------------------------

    if not isinstance(test_text, str) or not test_text:
        raise ValueError("Input prompt must be a non-empty string.")

    if expected_vocab_size <= 0:
        raise ValueError("Expected vocabulary size must be positive.")

    # ---------------------------------------------------------
    # 2. Display test configuration
    # ---------------------------------------------------------

    print_header("TOKENIZER TEST CONFIGURATION")

    print(f"{'Tokenizer':<30}: BPRT")
    print(f"{'Expected Vocabulary Size':<30}: {expected_vocab_size:,}")
    print(f"{'Input Length':<30}: {len(test_text):,} characters")
    print(f"{'Special Tokens':<30}: {len(SPECIAL_TOKENS):,}")
    print(f"{'Vocabulary Artifact':<30}: {vocab_file}")
    print(f"{'Merges Artifact':<30}: {merges_file}")

    # ---------------------------------------------------------
    # 3. Display input text
    # ---------------------------------------------------------

    print_header("01. INPUT TEXT")

    print(test_text)

    # ---------------------------------------------------------
    # 4. Initialize tokenizer
    # ---------------------------------------------------------

    print_header("02. TOKENIZER INITIALIZATION")

    tokenizer = BPRT()

    tokenizer.load(
        vocab_file=vocab_file,
        merges_file=merges_file,
    )

    print(f"{'Tokenizer':<30}: BPRT")
    print(f"{'Vocabulary Size':<30}: {tokenizer.vocab_size:,}")
    print(f"{'Expected Vocabulary Size':<30}: {expected_vocab_size:,}")
    print(f"{'Vocabulary Artifact':<30}: {vocab_file}")
    print(f"{'Merges Artifact':<30}: {merges_file}")

    print("\n[SUCCESS] Tokenizer loaded successfully.")

    # ---------------------------------------------------------
    # 5. Special token information
    # ---------------------------------------------------------

    print_header("03. SPECIAL TOKEN INFORMATION")

    print_subheader("SPECIAL TOKENS")

    print(
        f"{'TOKEN':<25}"
        f"{'TOKEN ID':<15}"
    )

    print("-" * 45)

    special_token_ids = {}

    for token in SPECIAL_TOKENS:

        token_id = tokenizer.token_to_id(token)

        special_token_ids[token] = token_id

        print(
            f"{token:<25}"
            f"{str(token_id):<15}"
        )

    # ---------------------------------------------------------
    # 6. Tokenization
    # ---------------------------------------------------------

    print_header("04. TOKENIZATION")

    encoded = tokenizer.encode(test_text)

    if not encoded:
        raise RuntimeError("Tokenizer returned an empty token sequence.")

    total_tokens = len(encoded)
    total_characters = len(test_text)

    unique_tokens = len(set(encoded))

    print(f"{'Input Characters':<30}: {total_characters:,}")
    print(f"{'Total Tokens':<30}: {total_tokens:,}")
    print(f"{'Unique Token IDs':<30}: {unique_tokens:,}")
    print(
        f"{'Average Characters / Token':<30}: "
        f"{total_characters / total_tokens:.2f}"
    )

    # ---------------------------------------------------------
    # 7. Display token stream
    # ---------------------------------------------------------

    print_header("05. TOKEN STREAM")

    print_subheader("TOKENIZATION DETAILS")

    print(
        f"{'POSITION':<12}"
        f"{'TOKEN ID':<12}"
        f"{'TOKEN':<30}"
        f"{'LENGTH':<10}"
    )

    print("-" * 75)

    for index, token_id in enumerate(encoded):

        token = tokenizer.decode([token_id])

        print(
            f"{index:<12}"
            f"{token_id:<12}"
            f"{token!r:<30}"
            f"{len(token):<10}"
        )

    # ---------------------------------------------------------
    # 8. Encoded token IDs
    # ---------------------------------------------------------

    print_header("06. ENCODED TOKEN IDs")

    print_subheader("TOKEN ID SEQUENCE")

    print(encoded)

    # ---------------------------------------------------------
    # 9. Decode token IDs
    # ---------------------------------------------------------

    print_header("07. DECODED TEXT")

    decoded = tokenizer.decode(encoded)

    print_subheader("RECONSTRUCTED TEXT")

    print(decoded)

    # ---------------------------------------------------------
    # 10. Validate tokenizer
    # ---------------------------------------------------------

    print_header("08. TOKENIZER VALIDATION")

    # Verify original text is reconstructed correctly.
    assert test_text == decoded, (
        "Round-trip encode/decode mismatch!"
    )

    # Verify vocabulary size.
    assert tokenizer.vocab_size == expected_vocab_size, (
        f"Expected vocabulary size {expected_vocab_size}, "
        f"got {tokenizer.vocab_size}"
    )

    print("[PASS] Tokenizer loaded successfully.")
    print("[PASS] Vocabulary size matches expected configuration.")
    print("[PASS] Special token IDs retrieved successfully.")
    print("[PASS] Input text successfully tokenized.")
    print("[PASS] Token IDs successfully decoded.")
    print("[PASS] Original text matches decoded text.")

    # ---------------------------------------------------------
    # 11. Tokenizer summary
    # ---------------------------------------------------------

    print_header("09. TOKENIZER SUMMARY")

    print(f"{'Tokenizer':<30}: BPRT")
    print(f"{'Vocabulary Size':<30}: {tokenizer.vocab_size:,}")
    print(f"{'Special Token Count':<30}: {len(SPECIAL_TOKENS):,}")
    print(f"{'Input Characters':<30}: {total_characters:,}")
    print(f"{'Total Tokens':<30}: {total_tokens:,}")
    print(f"{'Unique Token IDs':<30}: {unique_tokens:,}")
    print(
        f"{'Average Characters / Token':<30}: "
        f"{total_characters / total_tokens:.2f}"
    )

    print(f"{'Round-Trip Verification':<30}: PASSED")

    print_header("TOKENIZER TEST COMPLETED")

    print("[SUCCESS] All tokenizer tests passed.")
    print("Tokenizer output is ready for the embedding pipeline.\n")


# =============================================================
# SCRIPT ENTRY POINT
# =============================================================

if __name__ == "__main__":

    test_tokenizer()


# =============================================================
# USAGE EXAMPLES
# =============================================================

# Default tokenizer test:
# python -m gpt_llm.tokenization.tokenizer.test_tokenizer

# Custom input text:
# test_tokenizer(prompt="Hello, how are you?")

# Test programming vocabulary:
# test_tokenizer(prompt="Python supports object oriented programming.")

# Test capitalization:
# test_tokenizer(prompt="computer Computer COMPUTER")

# Test special tokens:
# test_tokenizer(
#     prompt="<|user|>Hello!<|assistant|>How can I help you?"
# )

# Custom vocabulary artifact:
# test_tokenizer(
#     vocab_file="path/to/vocab.json",
#     merges_file="path/to/merges.json",
# )
