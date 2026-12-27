
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Sequence
import os

import torch

from gpt_llm.parameters import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    TRAIN_SPLIT,
    VOCAB_SIZE,
)

from gpt_llm.utils.progress_bar import Progress

from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT


# =============================================================
# 1. TOKEN TENSOR PREPARATION
# =============================================================

def prepare_token_tensor(
    token_ids: Sequence[int] | torch.Tensor,
    save_path: str | Path | None = None,
) -> torch.Tensor:
    """
    Convert token IDs into a contiguous torch.int32 tensor.

    Optionally save the tensor to a PyTorch checkpoint file.

    Args:
        token_ids: One-dimensional sequence or tensor of token IDs.
        save_path: Optional destination for the cached tensor.

    Returns:
        A contiguous one-dimensional torch.int32 tensor.
    """

    if isinstance(token_ids, torch.Tensor):

        if token_ids.ndim != 1:
            raise ValueError(
                f"Expected a 1D tensor, got shape {tuple(token_ids.shape)}."
            )

        if token_ids.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError("Token IDs must use an integer tensor dtype.")

        if token_ids.numel() == 0:
            raise ValueError("Cannot prepare an empty token tensor.")

        if token_ids.min().item() < 0:
            raise ValueError("Token IDs cannot be negative.")

        if token_ids.max().item() > torch.iinfo(torch.int32).max:
            raise ValueError("Token ID exceeds the int32 range.")

        tensor_ids = token_ids.to(
            dtype=torch.int32,
            device="cpu",
        ).contiguous()

    else:

        if len(token_ids) == 0:
            raise ValueError("Cannot prepare an empty token sequence.")

        tensor_ids = torch.as_tensor(
            token_ids,
            dtype=torch.int64,
        )

        if tensor_ids.min().item() < 0:
            raise ValueError("Token IDs cannot be negative.")

        if tensor_ids.max().item() > torch.iinfo(torch.int32).max:
            raise ValueError("Token ID exceeds the int32 range.")

        tensor_ids = tensor_ids.to(dtype=torch.int32).contiguous()

    if save_path is not None:

        cache_path = Path(save_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = cache_path.with_name(
            f"{cache_path.name}.tmp"
        )

        try:
            torch.save(tensor_ids, temporary_path)
            os.replace(temporary_path, cache_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    return tensor_ids


# =============================================================
# 2. STREAMING CORPUS ENCODING
# =============================================================

def encode_and_cache_corpus(
    corpus_file: str | Path,
    tokenizer: BPRT,
    save_path: str | Path,
    chunk_mb: float = 25.0,
    vocab_size: int = VOCAB_SIZE,
    show_progress: bool = True,
    progress: Optional[Progress] = None,
) -> torch.Tensor:
    """
    Stream a text corpus, encode it using BPRT, and cache token IDs.

    Token IDs are written incrementally to a temporary binary file.
    This avoids retaining the complete encoded corpus as Python lists
    or multiple intermediate tensors.

    The binary token stream is then memory-mapped as torch.int32
    and saved in PyTorch .pt format.

    Args:
        corpus_file: Source text corpus.
        tokenizer: Loaded BPRT tokenizer.
        save_path: Destination .pt cache file.
        chunk_mb: Approximate text processing chunk size.
        vocab_size: Expected tokenizer vocabulary size.
        show_progress: Display progress when no tracker is supplied.
        progress: Optional externally managed Progress instance.

    Returns:
        Complete one-dimensional torch.int32 token tensor.
    """

    corpus_path = Path(corpus_file)
    cache_path = Path(save_path)

    # ---------------------------------------------------------
    # 1. Validate inputs
    # ---------------------------------------------------------

    if not corpus_path.is_file():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}"
        )

    total_bytes = corpus_path.stat().st_size

    if total_bytes == 0:
        raise ValueError(
            f"Corpus file is empty: {corpus_path}"
        )

    if chunk_mb <= 0:
        raise ValueError(
            f"chunk_mb must be positive, got {chunk_mb}."
        )

    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")

    if tokenizer.vocab_size != vocab_size:
        raise RuntimeError(
            "Tokenizer vocabulary mismatch. "
            f"Expected {vocab_size:,}, "
            f"got {tokenizer.vocab_size:,}."
        )

    chunk_bytes = int(chunk_mb * 1024 * 1024)

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # 2. Initialize encoding statistics
    # ---------------------------------------------------------

    processed_bytes = 0
    total_tokens = 0
    chunks_processed = 0

    raw_temp_path: Path | None = None

    cache_temp_path = cache_path.with_name(
        f"{cache_path.name}.tmp"
    )

    # Create an internal tracker only when one was not supplied.
    owns_progress = False

    if progress is None and show_progress:

        progress = Progress(
            total=total_bytes,
            description="Pre-Training Data Preparation",
            unit="bytes",
            show_percentage=True,
            show_eta=True,
            show_time=True,
            refresh_interval=0.1,
        )

        owns_progress = True

    try:

        # -----------------------------------------------------
        # 3. Stream and encode the corpus
        # -----------------------------------------------------

        with NamedTemporaryFile(
            mode="wb",
            suffix=".bin",
            prefix="token_cache_",
            dir=cache_path.parent,
            delete=False,
        ) as raw_file:

            raw_temp_path = Path(raw_file.name)

            with corpus_path.open(
                "r",
                encoding="utf-8",
            ) as corpus:

                while True:

                    # Read approximately chunk_bytes of text.
                    lines = corpus.readlines(chunk_bytes)

                    if not lines:
                        break

                    text_chunk = "".join(lines)

                    # Encode the current text chunk.
                    encoded_ids = tokenizer.encode(text_chunk)

                    if encoded_ids:

                        # Validate generated token IDs.
                        if min(encoded_ids) < 0:
                            raise ValueError(
                                "Tokenizer produced a negative token ID."
                            )

                        if max(encoded_ids) >= vocab_size:
                            raise ValueError(
                                "Tokenizer produced an ID outside "
                                f"the configured vocabulary size {vocab_size:,}."
                            )

                        # Convert only the current chunk to int32.
                        chunk_tensor = torch.tensor(
                            encoded_ids,
                            dtype=torch.int32,
                        )

                        # Write token IDs directly to disk.
                        chunk_tensor.numpy().tofile(raw_file)

                        chunk_token_count = chunk_tensor.numel()

                        total_tokens += chunk_token_count

                        del chunk_tensor

                    else:
                        chunk_token_count = 0

                    # Update actual processing statistics.
                    processed_bytes += len(
                        text_chunk.encode("utf-8")
                    )

                    chunks_processed += 1

                    # -------------------------------------------------
                    # 4. Progress reporting
                    # -------------------------------------------------

                    if progress is not None:

                        progress.update_data_preparation(
                            processed_bytes=processed_bytes,
                            total_bytes=total_bytes,
                            chunks=chunks_processed,
                            tokens=chunk_token_count,
                        )

        if total_tokens == 0:
            raise ValueError(
                f"Corpus '{corpus_path}' produced zero tokens."
            )

        # -----------------------------------------------------
        # 5. Memory-map the complete token stream
        # -----------------------------------------------------

        token_tensor = torch.from_file(
            str(raw_temp_path),
            shared=False,
            size=total_tokens,
            dtype=torch.int32,
        )

        # -----------------------------------------------------
        # 6. Save the final PyTorch cache
        # -----------------------------------------------------

        torch.save(
            token_tensor,
            cache_temp_path,
        )

        # Atomically replace the destination cache.
        os.replace(
            cache_temp_path,
            cache_path,
        )

        # Complete only internally managed progress trackers.
        if owns_progress and progress is not None:
            progress.finish(
                metrics={
                    "Total Tokens": f"{total_tokens:,}",
                    "Processed Chunks": f"{chunks_processed:,}",
                }
            )

        if show_progress and owns_progress:
            print(
                f"\n[DataPrep] Encoding completed."
                f"\n[DataPrep] Total tokens : {total_tokens:,}"
                f"\n[DataPrep] Cache file   : {cache_path}"
            )

        return token_tensor

    except Exception:

        if owns_progress and progress is not None:
            progress.close(status="Failed")

        raise

    finally:

        # Clean up temporary files.
        if raw_temp_path is not None and raw_temp_path.exists():
            raw_temp_path.unlink()

        if cache_temp_path.exists():
            cache_temp_path.unlink()


# =============================================================
# 3. LOAD CACHED TOKEN TENSOR
# =============================================================

def load_cached_tokens(
    file_path: str | Path,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    Load and validate a cached one-dimensional token tensor.

    Args:
        file_path: Path to the cached .pt token tensor.
        device: Target device for the loaded tensor (e.g., "cpu", "cuda", or None/"auto" to auto-detect).

    Returns:
        A torch.int32 tensor on the requested device.
    """

    if device is None or device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    cache_path = Path(file_path)

    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Cached token tensor not found: {cache_path}"
        )

    loaded_tensor = torch.load(
        cache_path,
        map_location=device,
        weights_only=True,
    )

    if not isinstance(loaded_tensor, torch.Tensor):
        raise TypeError(
            "Cached artifact must contain a PyTorch tensor."
        )

    if loaded_tensor.ndim != 1:
        raise ValueError(
            "Cached token tensor must be one-dimensional, "
            f"got shape {tuple(loaded_tensor.shape)}."
        )

    if loaded_tensor.numel() == 0:
        raise ValueError("Cached token tensor is empty.")

    if loaded_tensor.dtype != torch.int32:
        raise TypeError(
            f"Expected torch.int32, got {loaded_tensor.dtype}."
        )

    return loaded_tensor.contiguous()


# =============================================================
# 4. TRAIN / VALIDATION SPLIT
# =============================================================

def split_train_val(
    token_stream: torch.Tensor,
    train_ratio: float = TRAIN_SPLIT,
    context_size: int = CONTEXT_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Chronologically split the token stream into training and validation data.

    The original token order is preserved. No random shuffling is performed.

    Args:
        token_stream: Complete one-dimensional token stream.
        train_ratio: Fraction allocated to training.
        context_size: Model context length.

    Returns:
        Training and validation token tensors.
    """

    if device is None or device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if token_stream.ndim != 1:
        raise ValueError(
            "token_stream must be one-dimensional, "
            f"got shape {tuple(token_stream.shape)}."
        )

    if not (0.0 < train_ratio < 1.0):
        raise ValueError(
            f"train_ratio must be between 0 and 1, got {train_ratio}."
        )

    if context_size <= 0:
        raise ValueError("context_size must be positive.")

    if token_stream.numel() < context_size + 1:
        raise ValueError(
            f"Token stream must contain at least "
            f"{context_size + 1:,} tokens."
        )

    split_index = int(token_stream.size(0) * train_ratio)

    train_ids = token_stream[:split_index]
    val_ids = token_stream[split_index:]

    minimum_length = context_size + 1

    if train_ids.numel() < minimum_length:
        raise ValueError(
            f"Training split is too small: {train_ids.numel():,} tokens. "
            f"Minimum required: {minimum_length:,}."
        )

    if val_ids.numel() < minimum_length:
        raise ValueError(
            f"Validation split is too small: {val_ids.numel():,} tokens. "
            f"Minimum required: {minimum_length:,}."
        )

    return train_ids, val_ids


# =============================================================
# 5. RANDOM TRAINING BATCH
# =============================================================

def get_random_batch(
    token_stream: torch.Tensor,
    context_size: int = CONTEXT_SIZE,
    batch_size: int = BATCH_SIZE,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample random next-token prediction batches.

    Each input sequence contains context_size tokens.
    Each target sequence contains the corresponding next tokens.

    Returns:
        x_batch: Input token IDs, shape (batch_size, context_size).
        y_batch: Target token IDs, shape (batch_size, context_size).
    """

    if device is None or device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if token_stream.ndim != 1:
        raise ValueError("token_stream must be one-dimensional.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if context_size <= 0:
        raise ValueError("context_size must be positive.")

    number_of_starts = token_stream.size(0) - context_size

    if number_of_starts <= 0:
        raise ValueError(
            f"Token stream length ({token_stream.size(0):,}) must be "
            f"greater than context_size ({context_size:,})."
        )

    start_indices = torch.randint(
        low=0,
        high=number_of_starts,
        size=(batch_size,),
        device=token_stream.device,
    )

    offsets = torch.arange(
        context_size,
        dtype=torch.long,
        device=token_stream.device,
    )

    positions = (
        start_indices.unsqueeze(1)
        + offsets.unsqueeze(0)
    )

    x_batch = token_stream[positions]
    y_batch = token_stream[positions + 1]

    x_batch = x_batch.to(
        device=device,
        dtype=torch.long,
        non_blocking=True,
    )

    y_batch = y_batch.to(
        device=device,
        dtype=torch.long,
        non_blocking=True,
    )

    return x_batch, y_batch
