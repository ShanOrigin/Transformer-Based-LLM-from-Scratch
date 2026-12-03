from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Filters next-token logits so only the `top_k` most probable tokens remain
    eligible for sampling, setting all lower logits to `-inf`.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    vocab_size: int = logits.shape[-1]
    k: int = min(top_k, vocab_size)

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
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    logits, _ = model(context_ids)
    next_token_logits: torch.Tensor = logits[:, -1, :] / temperature

    if top_k is not None:
        next_token_logits = apply_top_k_filter(next_token_logits, top_k=top_k)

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
    stop_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Autoregressively generates up to `max_new_tokens` new tokens following `prompt_ids`.
    Stops early if `stop_token_id` (e.g., `<|endoftext|>`) is generated across the batch.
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
        context_window: torch.Tensor = generated_ids[:, -context_size:]

        next_token: torch.Tensor = predict_next_token(
            model=model,
            context_ids=context_window,
            temperature=temperature,
            top_k=top_k,
        )

        generated_ids = torch.cat([generated_ids, next_token], dim=1)

        if stop_token_id is not None and bool((next_token == stop_token_id).all()):
            break

    if was_training:
        model.train()

    return generated_ids