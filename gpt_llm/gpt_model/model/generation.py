from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Filters next-token logits so only the `top_k` most probable tokens remain
    eligible for sampling, setting all lower logits to `-inf`.

    Args:
        logits (torch.Tensor): Raw next-token scores of shape `(batch_size, vocab_size)`.
        top_k (int): Number of top candidate tokens to keep (must be > 0).

    Returns:
        torch.Tensor: Filtered logits tensor of identical shape `(batch_size, vocab_size)`.

    Raises:
        ValueError: If `top_k <= 0`.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    vocab_size: int = logits.shape[-1]
    k: int = min(top_k, vocab_size)

    # Find the k-th largest logit per sequence as the cutoff threshold
    top_values, _ = torch.topk(logits, k=k, dim=-1)
    cutoff_threshold: torch.Tensor = top_values[:, -1].unsqueeze(-1)

    return logits.masked_fill(logits < cutoff_threshold, float("-inf"))


@torch.no_grad()
def predict_next_token(
    model: nn.Module,
    context_ids: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    """
    Predicts a single next token ID for each sequence in `context_ids`.

    Args:
        model (nn.Module): GPTModel instance returning `(logits, loss)` from `forward()`.
        context_ids (torch.Tensor): 2D integer tensor of shape `(batch_size, seq_len)`
                                    with `seq_len <= context_size`.
        temperature (float): Sampling temperature (> 0).
                             - `< 1.0`: Sharper, more deterministic predictions.
                             - `= 1.0`: Standard unscaled distribution.
                             - `> 1.0`: Flatter, more creative/diverse predictions.
        top_k (Optional[int]): Optional cutoff restricting sampling to top-k tokens.

    Returns:
        torch.Tensor: Sampled next token IDs of shape `(batch_size, 1)`.

    Raises:
        ValueError: If `temperature <= 0`.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    # Forward pass -> logits shape: (batch_size, seq_len, vocab_size)
    logits, _ = model(context_ids)

    # Focus exclusively on the final token position's prediction: (batch_size, vocab_size)
    next_token_logits: torch.Tensor = logits[:, -1, :] / temperature

    # Optionally restrict candidate pool to top-k highest-scoring tokens
    if top_k is not None:
        next_token_logits = apply_top_k_filter(next_token_logits, top_k=top_k)

    # Convert filtered logits into a probability distribution and sample 1 token
    probabilities: torch.Tensor = F.softmax(next_token_logits, dim=-1)
    next_token_id: torch.Tensor = torch.multinomial(probabilities, num_samples=1)

    return next_token_id


@torch.no_grad()
def generate_sequence(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    """
    Autoregressively generates `max_new_tokens` new tokens following `prompt_ids`.

    Enforces a sliding context window of at most `context_size` most recent tokens
    on every step so the PositionalEmbedding table never overflows even when
    `seq_len + max_new_tokens > context_size`.

    Args:
        model (nn.Module): GPTModel instance.
        prompt_ids (torch.Tensor): 2D integer tensor of shape `(batch_size, seq_len)`.
        max_new_tokens (int): Number of new tokens to generate (must be > 0).
        context_size (int): Maximum sequence length supported by the model.
        temperature (float): Sampling temperature (> 0). Defaults to 1.0.
        top_k (Optional[int]): Optional top-k candidate filtering cutoff.

    Returns:
        torch.Tensor: Extended token sequence of shape `(batch_size, seq_len + max_new_tokens)`.

    Raises:
        ValueError: If `max_new_tokens <= 0` or `prompt_ids` is not 2D.
    """
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}.")
    if prompt_ids.ndim != 2:
        raise ValueError(
            f"prompt_ids must be a 2D tensor (batch_size, seq_len), "
            f"got shape {tuple(prompt_ids.shape)}."
        )

    was_training: bool = model.training
    model.eval()

    device: torch.device = next(model.parameters()).device
    generated_ids: torch.Tensor = prompt_ids.to(dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        # Sliding window guard: keep only the most recent `context_size` tokens
        context_window: torch.Tensor = generated_ids[:, -context_size:]

        next_token: torch.Tensor = predict_next_token(
            model=model,
            context_ids=context_window,
            temperature=temperature,
            top_k=top_k,
        )

        # Append predicted token ID to the growing sequence
        generated_ids = torch.cat([generated_ids, next_token], dim=1)

    if was_training:
        model.train()

    return generated_ids