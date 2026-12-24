
import torch

from gpt_llm.parameters import (
    VOCAB_SIZE,
    D_MODEL,
    CONTEXT_SIZE,
    INIT_STD,
)

from gpt_llm.config import VOCAB_PATH, MERGES_PATH

from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT

from gpt_llm.embeddings.embedding_table import EmbeddingTable
from gpt_llm.embeddings.positional_embedding import PositionalEmbedding


# =============================================================
# DEFAULT TEST CONFIGURATION
# =============================================================

DEFAULT_TEXT = (
    "<|user|> Hello! How are you? "
    "<|assistant|> I am doing well. How can I help you?"
)

DEFAULT_MAX_TOKENS = 10
DEFAULT_VECTOR_DIMENSIONS = 8
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def print_tensor_info(
    name: str,
    tensor: torch.Tensor,
) -> None:
    """Display important tensor properties."""

    print(f"{name:<25}: {tuple(tensor.shape)}")
    print(f"{'Data Type':<25}: {tensor.dtype}")
    print(f"{'Device':<25}: {tensor.device}")
    print(f"{'Total Elements':<25}: {tensor.numel():,}")


def print_embedding_vectors(
    title: str,
    vectors: torch.Tensor,
    token_ids: list[int],
    tokenizer: BPRT,
    max_tokens: int,
    vector_dimensions: int,
) -> None:
    """
    Display embedding vectors in a readable terminal format.

    Args:
        title: Section title.
        vectors: Tensor containing embedding vectors.
        token_ids: Original token IDs.
        tokenizer: Loaded BPRT tokenizer.
        max_tokens: Maximum number of vectors to display.
        vector_dimensions: Number of dimensions to display per vector.
    """

    print_subheader(title)

    total_tokens = len(token_ids)
    display_count = min(total_tokens, max_tokens)

    print(
        f"Displaying {display_count:,} of "
        f"{total_tokens:,} token vectors."
    )

    print(
        f"Vector dimensions displayed: "
        f"{vector_dimensions:,}"
    )

    for index in range(display_count):

        token_id = token_ids[index]
        token = tokenizer.decode([token_id])

        # Extract the vector for the current token or position.
        vector = vectors[index, :vector_dimensions]

        print(f"\nPosition : {index}")
        print(f"Token ID : {token_id}")
        print(f"Token    : {token!r}")
        print(f"Vector   : {vector.tolist()}")

    remaining = total_tokens - display_count

    if remaining > 0:
        print(f"\n... {remaining:,} additional vectors not displayed.")


# =============================================================
# MAIN EMBEDDING TEST
# =============================================================

def test_embeddings(
    text: str = DEFAULT_TEXT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    vector_dimensions: int = DEFAULT_VECTOR_DIMENSIONS,
    vocab_size: int = VOCAB_SIZE,
    d_model: int = D_MODEL,
    context_size: int = CONTEXT_SIZE,
    init_std: float = INIT_STD,
    device: str = DEFAULT_DEVICE,
) -> None:
    """
    Test the complete tokenizer and embedding pipeline.

    Pipeline:
        Input Text
            -> BPRT Tokenizer
            -> Token IDs
            -> Token Embeddings
            -> Positional Embeddings
            -> Final Position-Aware Embeddings

    Args:
        text: Input text to tokenize and process.
        max_tokens: Maximum token vectors displayed in terminal.
        vector_dimensions: Number of embedding dimensions displayed.
        vocab_size: Tokenizer vocabulary and embedding table size.
        d_model: Embedding dimension.
        context_size: Maximum supported sequence length.
        init_std: Standard deviation for embedding initialization.
        device: PyTorch device, such as cpu or cuda.
    """

    # ---------------------------------------------------------
    # 1. Validate configuration
    # ---------------------------------------------------------

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    if max_tokens < 0:
        raise ValueError("max_tokens cannot be negative.")

    if vector_dimensions <= 0 or vector_dimensions > d_model:
        raise ValueError(
            f"vector_dimensions must be between 1 and {d_model}."
        )

    if vocab_size <= 0 or d_model <= 0 or context_size <= 0:
        raise ValueError("Model dimensions must be positive.")

    if init_std <= 0:
        raise ValueError("init_std must be positive.")

    if device not in ("cpu", "cuda"):
        raise ValueError("device must be either 'cpu' or 'cuda'.")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    # ---------------------------------------------------------
    # 2. Display configuration
    # ---------------------------------------------------------

    print_header("TOKENIZATION AND EMBEDDING INSPECTOR")

    print(f"{'Input Length':<30}: {len(text):,} characters")
    print(f"{'Vocabulary Size':<30}: {vocab_size:,}")
    print(f"{'Model Dimension':<30}: {d_model:,}")
    print(f"{'Context Size':<30}: {context_size:,}")
    print(f"{'Initialization Std':<30}: {init_std}")
    print(f"{'Maximum Display Tokens':<30}: {max_tokens:,}")
    print(f"{'Displayed Vector Dimensions':<30}: {vector_dimensions:,}")
    print(f"{'Execution Device':<30}: {device}")

    # ---------------------------------------------------------
    # 3. Display input text
    # ---------------------------------------------------------

    print_header("01. INPUT TEXT")

    print(text)

    # ---------------------------------------------------------
    # 4. Load trained tokenizer
    # ---------------------------------------------------------

    print_header("02. TOKENIZER INITIALIZATION")

    tokenizer = BPRT()

    tokenizer.load(
        vocab_file=VOCAB_PATH,
        merges_file=MERGES_PATH,
    )

    if tokenizer.vocab_size != vocab_size:
        raise RuntimeError(
            f"Tokenizer vocabulary mismatch. "
            f"Expected {vocab_size:,}, "
            f"got {tokenizer.vocab_size:,}."
        )

    print(f"{'Tokenizer':<30}: BPRT")
    print(f"{'Vocabulary Size':<30}: {tokenizer.vocab_size:,}")
    print(f"{'Vocabulary Artifact':<30}: {VOCAB_PATH}")
    print(f"{'Merges Artifact':<30}: {MERGES_PATH}")
    print("[SUCCESS] Tokenizer loaded.")

    # ---------------------------------------------------------
    # 5. Tokenization
    # ---------------------------------------------------------

    print_header("03. TOKENIZATION")

    token_ids = tokenizer.encode(text)

    if not token_ids:
        raise RuntimeError("Tokenizer returned an empty token sequence.")

    sequence_length = len(token_ids)

    if sequence_length > context_size:
        raise ValueError(
            f"Token sequence length ({sequence_length}) exceeds "
            f"context size ({context_size})."
        )

    print(f"{'Total Tokens':<30}: {sequence_length:,}")
    print(f"{'Sequence Length':<30}: {sequence_length:,}")

    print_subheader("TOKEN STREAM")

    print(
        f"{'POSITION':<12}"
        f"{'TOKEN ID':<12}"
        f"TOKEN"
    )

    print("-" * 75)

    for index, token_id in enumerate(token_ids):

        token = tokenizer.decode([token_id])

        print(
            f"{index:<12}"
            f"{token_id:<12}"
            f"{token!r}"
        )

    # ---------------------------------------------------------
    # 6. Convert token IDs into tensor
    # ---------------------------------------------------------

    print_header("04. TOKEN ID TENSOR")

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device,
    )

    print_tensor_info("Input Token Tensor", input_ids)
    print(f"\n{input_ids}")

    # ---------------------------------------------------------
    # 7. Token embedding
    # ---------------------------------------------------------

    print_header("05. TOKEN EMBEDDING")

    token_embedding = EmbeddingTable(
        vocab_size=vocab_size,
        d_model=d_model,
        init_std=init_std,
    ).to(device)

    token_embedding.eval()

    with torch.no_grad():
        token_vectors = token_embedding(input_ids)

    print_tensor_info(
        "Token Embedding Tensor",
        token_vectors,
    )

    print(f"{'Embedding Parameters':<25}: "
          f"{token_embedding.num_parameters:,}")

    print_embedding_vectors(
        title="TOKEN EMBEDDING VECTORS",
        vectors=token_vectors[0],
        token_ids=token_ids,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        vector_dimensions=vector_dimensions,
    )

    # ---------------------------------------------------------
    # 8. Positional embedding
    # ---------------------------------------------------------

    print_header("06. POSITIONAL EMBEDDING")

    position_embedding = PositionalEmbedding(
        context_size=context_size,
        d_model=d_model,
        init_std=init_std,
    ).to(device)

    position_embedding.eval()

    with torch.no_grad():

        positions = torch.arange(
            sequence_length,
            dtype=torch.long,
            device=device,
        )

        position_vectors = position_embedding.table(positions)

        final_embeddings = position_embedding(token_vectors)

    print_tensor_info(
        "Position Embedding Tensor",
        position_vectors,
    )

    print(f"{'Position Parameters':<25}: "
          f"{position_embedding.num_parameters:,}")

    print_embedding_vectors(
        title="POSITIONAL EMBEDDING VECTORS",
        vectors=position_vectors,
        token_ids=token_ids,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        vector_dimensions=vector_dimensions,
    )

    # ---------------------------------------------------------
    # 9. Final position-aware embeddings
    # ---------------------------------------------------------

    print_header("07. FINAL POSITION-AWARE EMBEDDINGS")

    print_tensor_info(
        "Final Embedding Tensor",
        final_embeddings,
    )

    print_embedding_vectors(
        title="FINAL EMBEDDING VECTORS",
        vectors=final_embeddings[0],
        token_ids=token_ids,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        vector_dimensions=vector_dimensions,
    )

    # ---------------------------------------------------------
    # 10. Validate pipeline
    # ---------------------------------------------------------

    print_header("08. PIPELINE VALIDATION")

    expected_shape = (
        1,
        sequence_length,
        d_model,
    )

    assert token_vectors.shape == expected_shape
    assert position_vectors.shape == (sequence_length, d_model)
    assert final_embeddings.shape == expected_shape

    # Verify that final embeddings equal token + positional embeddings.
    assert torch.allclose(
        final_embeddings,
        token_vectors + position_vectors.unsqueeze(0),
    )

    print("[PASS] Tokenizer vocabulary matches model configuration.")
    print("[PASS] Token IDs are compatible with embedding table.")
    print("[PASS] Token embedding dimensions are correct.")
    print("[PASS] Positional embedding dimensions are correct.")
    print("[PASS] Final embeddings equal token + positional embeddings.")

    # ---------------------------------------------------------
    # 11. Parameter summary
    # ---------------------------------------------------------

    token_parameters = token_embedding.num_parameters
    position_parameters = position_embedding.num_parameters

    total_parameters = token_parameters + position_parameters

    print_header("09. PARAMETER SUMMARY")

    print(f"{'Token Embedding':<30}: {token_parameters:>15,}")
    print(f"{'Positional Embedding':<30}: {position_parameters:>15,}")

    print("-" * 50)

    print(f"{'Total Embedding Parameters':<30}: {total_parameters:>15,}")

    print(f"\n{'Vocabulary Size':<30}: {vocab_size:,}")
    print(f"{'Context Size':<30}: {context_size:,}")
    print(f"{'Model Dimension':<30}: {d_model:,}")
    print(f"{'Sequence Length':<30}: {sequence_length:,}")
    print(f"{'Final Tensor Shape':<30}: {tuple(final_embeddings.shape)}")

    print_header("EMBEDDING PIPELINE COMPLETED")

    print("[SUCCESS] All embedding tests passed.")
    print("Final output is ready for the Transformer.\n")


# =============================================================
# SCRIPT ENTRY POINT
# =============================================================

if __name__ == "__main__":

    test_embeddings()


# =============================================================
# USAGE EXAMPLES
# =============================================================

# Default test:
# python -m gpt_llm.embeddings.test_embeddings

# Custom text:
# test_embeddings(text="Hello, how are you?")

# Display only 5 token vectors:
# test_embeddings(max_tokens=5)

# Display 16 dimensions of each vector:
# test_embeddings(vector_dimensions=16)

# Custom text and display configuration:
# test_embeddings(
#     text="<|user|> Explain machine learning.",
#     max_tokens=8,
#     vector_dimensions=12,
# )

# Run on CPU:
# test_embeddings(device="cpu")
