from pathlib import Path
from typing import List, Sequence, Tuple

import torch

from gpt_llm.parameters import BATCH_SIZE, CONTEXT_SIZE, TRAIN_SPLIT
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT


def prepare_token_tensor(
    token_ids: Sequence[int] | torch.Tensor,
    save_path: str | Path | None = None,
) -> torch.Tensor:
    """
    Converts a flat 1D sequence of integer token IDs into a contiguous `torch.int32`
    tensor (half the RAM/disk footprint of `int64`) and optionally saves it to `.pt`.
    """
    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim != 1:
            raise ValueError(
                f"Expected a 1D tensor of token IDs, got shape {tuple(token_ids.shape)}."
            )
        tensor_ids: torch.Tensor = token_ids.to(dtype=torch.int32).contiguous()
    else:
        if len(token_ids) == 0:
            raise ValueError("Cannot create token tensor from an empty sequence.")
        tensor_ids = torch.tensor(token_ids, dtype=torch.int32)

    if save_path is not None:
        cache_file = Path(save_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensor_ids, cache_file)

    return tensor_ids


def encode_and_cache_corpus(
    corpus_file: str | Path,
    tokenizer: BPRT,
    save_path: str | Path,
    chunk_mb: float = 25.0,
    show_progress: bool = True,
) -> torch.Tensor:
    """
    Streams any-size text file in `chunk_mb` slices, encodes each slice with `tokenizer`,
    combines them into a single 1D `torch.int32` tensor, and caches it to `.pt`.
    """
    c_path = Path(corpus_file)
    if not c_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {c_path}")
    if chunk_mb <= 0:
        raise ValueError(f"chunk_mb must be positive, got {chunk_mb}.")

    total_bytes: int = c_path.stat().st_size
    chunk_bytes: int = int(chunk_mb * 1024 * 1024)
    processed_bytes: int = 0
    total_tokens: int = 0
    last_pct: int = -1

    chunk_tensors: List[torch.Tensor] = []

    with c_path.open("r", encoding="utf-8") as f:
        while True:
            lines = f.readlines(chunk_bytes)
            if not lines:
                break

            text_slice = "".join(lines)
            encoded_slice = tokenizer.encode(text_slice)

            if encoded_slice:
                chunk_tensors.append(torch.tensor(encoded_slice, dtype=torch.int32))
                total_tokens += len(encoded_slice)

            processed_bytes += len(text_slice.encode("utf-8"))
            if show_progress and total_bytes > 0:
                pct = min(100, int((processed_bytes * 100) / total_bytes))
                if pct > last_pct:
                    last_pct = pct
                    print(
                        f"\r\033[K  [DataPrep] Encoding: {pct:3d}% | {total_tokens:,} tokens",
                        end="",
                        flush=True,
                    )

    if show_progress:
        print()

    if not chunk_tensors:
        raise ValueError(f"Corpus file '{c_path}' produced zero tokens.")

    full_tensor = torch.cat(chunk_tensors, dim=0)
    return prepare_token_tensor(token_ids=full_tensor, save_path=save_path)


def load_cached_tokens(file_path: str | Path) -> torch.Tensor:
    """
    Loads a cached 1D token tensor from a `.pt` file.
    """
    cache_path = Path(file_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached token tensor not found: {cache_path}")

    loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, torch.Tensor) or loaded.ndim != 1:
        raise ValueError("Loaded artifact must be a 1D PyTorch tensor.")

    return loaded


def split_train_val(
    token_stream: torch.Tensor,
    train_ratio: float = TRAIN_SPLIT,
    context_size: int = CONTEXT_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Splits a 1D corpus token stream chronologically into training and validation views.
    """
    if token_stream.ndim != 1:
        raise ValueError(
            f"token_stream must be a 1D tensor, got shape {tuple(token_stream.shape)}."
        )
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(
            f"train_ratio must be strictly between 0.0 and 1.0, got {train_ratio}."
        )

    split_index: int = int(token_stream.size(0) * train_ratio)
    train_ids: torch.Tensor = token_stream[:split_index]
    val_ids: torch.Tensor = token_stream[split_index:]

    min_required: int = context_size + 1
    if train_ids.size(0) <= min_required or val_ids.size(0) <= min_required:
        raise ValueError(
            f"Split sizes (train={train_ids.size(0)}, val={val_ids.size(0)}) "
            f"must exceed context_size + 1 ({min_required})."
        )

    return train_ids, val_ids


def get_random_batch(
    token_stream: torch.Tensor,
    context_size: int = CONTEXT_SIZE,
    batch_size: int = BATCH_SIZE,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Samples `batch_size` random windows of length `context_size` and returns
    `(x_batch, y_batch)` cast to `torch.long` on `device`.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if context_size <= 0:
        raise ValueError(f"context_size must be positive, got {context_size}.")

    max_start_offset: int = token_stream.size(0) - context_size - 1
    if max_start_offset <= 0:
        raise ValueError(
            f"token_stream length ({token_stream.size(0)}) must exceed "
            f"context_size + 1 ({context_size + 1})."
        )

    start_indices = torch.randint(low=0, high=max_start_offset, size=(batch_size,))
    offsets = torch.arange(context_size, dtype=torch.long)

    # Vectorized 2D gather: shape (batch_size, context_size)
    grid = start_indices.unsqueeze(1) + offsets.unsqueeze(0)
    x_batch = token_stream[grid].to(dtype=torch.long, device=device)
    y_batch = token_stream[grid + 1].to(dtype=torch.long, device=device)

    return x_batch, y_batch