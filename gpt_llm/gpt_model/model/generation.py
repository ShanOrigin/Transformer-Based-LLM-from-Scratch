
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt_llm.parameters import (
    CONTEXT_SIZE,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    REPETITION_PENALTY,
    PENALTY_WINDOW,
)


# =====================================================================
# 1. REPETITION PENALTY
# =====================================================================

def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    penalty: float = REPETITION_PENALTY,
    window_size: int = PENALTY_WINDOW,
) -> torch.Tensor:
    """
    Penalize tokens that have already appeared in the generation history.

    Positive logits are divided by the penalty.
    Negative logits are multiplied by the penalty.

    Args:
        logits: Next-token logits of shape (batch_size, vocab_size).
        generated_ids: Token history of shape (batch_size, sequence_length).
        penalty: Repetition penalty. Values greater than 1 discourage repetition.
        window_size: Number of recent tokens to consider.
                     Zero uses the complete generation history.

    Returns:
        Logits with repetition penalties applied.
    """

    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch_size, vocab_size).")

    if generated_ids.ndim != 2:
        raise ValueError(
            "generated_ids must have shape (batch_size, sequence_length)."
        )

    if logits.size(0) != generated_ids.size(0):
        raise ValueError("Batch sizes of logits and generated_ids must match.")

    if penalty <= 0:
        raise ValueError("Repetition penalty must be greater than zero.")

    if window_size < 0:
        raise ValueError("Penalty window cannot be negative.")

    if penalty == 1.0 or generated_ids.numel() == 0:
        return logits

    vocab_size = logits.size(-1)

    # Keep only the recent token history when a window is configured.
    if window_size > 0:
        recent_ids = generated_ids[:, -window_size:]
    else:
        recent_ids = generated_ids

    # Convert token IDs to the same device and integer type as the logits.
    recent_ids = recent_ids.to(device=logits.device, dtype=torch.long)

    if torch.any(recent_ids < 0) or torch.any(recent_ids >= vocab_size):
        raise ValueError("generated_ids contains token IDs outside the vocabulary.")

    penalized_logits = logits.clone()

    # Apply the penalty independently to each sequence in the batch.
    for batch_idx in range(logits.size(0)):

        # Each token should receive the penalty only once.
        seen_tokens = torch.unique(recent_ids[batch_idx])

        scores = penalized_logits[batch_idx, seen_tokens]

        penalized_logits[batch_idx, seen_tokens] = torch.where(
            scores > 0,
            scores / penalty,
            scores * penalty,
        )

    return penalized_logits


# =====================================================================
# 2. TOP-K FILTER
# =====================================================================

def apply_top_k_filter(
    logits: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """
    Retain only the highest-scoring top-k token candidates.

    All other token logits are replaced with negative infinity.

    Args:
        logits: Next-token logits of shape (batch_size, vocab_size).
        top_k: Maximum number of candidate tokens to retain.

    Returns:
        Filtered logits.
    """

    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch_size, vocab_size).")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    vocab_size = logits.size(-1)

    if vocab_size == 0:
        raise ValueError("Vocabulary dimension cannot be empty.")

    k = min(top_k, vocab_size)

    # Find the kth highest logit for each sequence.
    top_values = torch.topk(
        logits,
        k=k,
        dim=-1,
    ).values

    cutoff = top_values[:, -1].unsqueeze(-1)

    # Preserve tokens tied at the cutoff.
    return logits.masked_fill(
        logits < cutoff,
        float("-inf"),
    )


# =====================================================================
# 3. TOP-P / NUCLEUS FILTER
# =====================================================================

def apply_top_p_filter(
    logits: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """
    Apply nucleus sampling to next-token logits.

    Retains the smallest set of highest-probability tokens whose
    cumulative probability reaches the top_p threshold.

    The first token that crosses the threshold is preserved.

    Args:
        logits: Next-token logits of shape (batch_size, vocab_size).
        top_p: Cumulative probability threshold in the interval (0, 1].

    Returns:
        Filtered logits.
    """

    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch_size, vocab_size).")

    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1].")

    if logits.size(-1) == 0:
        raise ValueError("Vocabulary dimension cannot be empty.")

    if top_p == 1.0:
        return logits

    # Sort candidates by descending probability.
    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1,
    )

    sorted_probabilities = F.softmax(
        sorted_logits,
        dim=-1,
    )

    cumulative_probabilities = torch.cumsum(
        sorted_probabilities,
        dim=-1,
    )

    # Identify tokens beyond the cumulative probability threshold.
    remove_mask = cumulative_probabilities > top_p

    # Preserve the first token that crosses the threshold.
    remove_mask[:, 1:] = remove_mask[:, :-1].clone()
    remove_mask[:, 0] = False

    sorted_logits = sorted_logits.masked_fill(
        remove_mask,
        float("-inf"),
    )

    # Restore the original vocabulary ordering.
    filtered_logits = torch.full_like(
        logits,
        float("-inf"),
    )

    filtered_logits.scatter_(
        dim=-1,
        index=sorted_indices,
        src=sorted_logits,
    )

    return filtered_logits


# =====================================================================
# 4. NEXT TOKEN PREDICTION
# =====================================================================

@torch.no_grad()
def predict_next_token(
    model: nn.Module,
    context_ids: torch.Tensor,
    temperature: float = TEMPERATURE,
    top_k: Optional[int] = TOP_K,
    top_p: Optional[float] = TOP_P,
    repetition_penalty: float = REPETITION_PENALTY,
    penalty_window: int = PENALTY_WINDOW,
    repetition_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Predict and sample one next token for each sequence in a batch.

    Sampling pipeline:

        Context IDs
            |
        GPT Forward Pass
            |
        Next Token Logits
            |
        Repetition Penalty
            |
        Temperature Scaling
            |
        Top-K Filtering
            |
        Top-P Filtering
            |
        Softmax
            |
        Multinomial Sampling
            |
        Next Token IDs

    Args:
        model: GPT model instance.
        context_ids: Model input of shape (batch_size, sequence_length).
        temperature: Controls sampling randomness.
        top_k: Number of highest-scoring candidates to retain.
               None disables top-k filtering.
        top_p: Nucleus probability threshold.
               None disables top-p filtering.
        repetition_penalty: Penalty for previously generated tokens.
        penalty_window: Number of recent tokens used for repetition penalty.
        repetition_ids: Optional complete generation history.
                        If omitted, context_ids are used.

    Returns:
        Next token IDs of shape (batch_size, 1).
    """

    if not isinstance(context_ids, torch.Tensor):
        raise TypeError("context_ids must be a torch.Tensor.")

    if context_ids.ndim != 2:
        raise ValueError("context_ids must be a 2D tensor.")

    if context_ids.size(0) == 0 or context_ids.size(1) == 0:
        raise ValueError("context_ids cannot contain empty dimensions.")

    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive or None.")

    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1] or None.")

    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be greater than zero.")

    if penalty_window < 0:
        raise ValueError("penalty_window cannot be negative.")

    # ---------------------------------------------------------
    # 1. Forward pass
    # ---------------------------------------------------------

    logits, _ = model(context_ids)

    if logits.ndim != 3:
        raise RuntimeError(
            "Model must return logits with shape "
            "(batch_size, sequence_length, vocab_size)."
        )

    # Extract logits corresponding to the final context position.
    next_token_logits = logits[:, -1, :].float()

    # ---------------------------------------------------------
    # 2. Repetition penalty
    # ---------------------------------------------------------

    history_ids = (
        repetition_ids
        if repetition_ids is not None
        else context_ids
    )

    if history_ids.ndim != 2:
        raise ValueError("repetition_ids must be a 2D tensor.")

    if history_ids.size(0) != context_ids.size(0):
        raise ValueError("Repetition history and context batch sizes must match.")

    if repetition_penalty != 1.0:

        next_token_logits = apply_repetition_penalty(
            logits=next_token_logits,
            generated_ids=history_ids,
            penalty=repetition_penalty,
            window_size=penalty_window,
        )

    # ---------------------------------------------------------
    # 3. Temperature scaling
    # ---------------------------------------------------------

    next_token_logits = next_token_logits / temperature

    # ---------------------------------------------------------
    # 4. Top-K filtering
    # ---------------------------------------------------------

    if top_k is not None:

        next_token_logits = apply_top_k_filter(
            logits=next_token_logits,
            top_k=top_k,
        )

    # ---------------------------------------------------------
    # 5. Top-P filtering
    # ---------------------------------------------------------

    if top_p is not None:

        next_token_logits = apply_top_p_filter(
            logits=next_token_logits,
            top_p=top_p,
        )

    # ---------------------------------------------------------
    # 6. Validate sampling distribution
    # ---------------------------------------------------------

    if not torch.isfinite(next_token_logits).any(dim=-1).all():
        raise RuntimeError(
            "Sampling failed: no valid next-token candidates remain."
        )

    probabilities = F.softmax(
        next_token_logits,
        dim=-1,
    )

    if not torch.isfinite(probabilities).all():
        raise RuntimeError("Sampling produced invalid probabilities.")

    # ---------------------------------------------------------
    # 7. Sample next token
    # ---------------------------------------------------------

    next_token_ids = torch.multinomial(
        probabilities,
        num_samples=1,
    )

    return next_token_ids


# =====================================================================
# 5. AUTOREGRESSIVE GENERATION
# =====================================================================

@torch.no_grad()
def generate_sequence(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = MAX_NEW_TOKENS,
    context_size: int = CONTEXT_SIZE,
    temperature: float = TEMPERATURE,
    top_k: Optional[int] = TOP_K,
    top_p: Optional[float] = TOP_P,
    repetition_penalty: float = REPETITION_PENALTY,
    penalty_window: int = PENALTY_WINDOW,
    stop_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate tokens autoregressively using the GPT model.

    Uses a sliding context window so that the model input never exceeds
    the configured context_size.

    Supports independent stopping of sequences within a batch.

    Args:
        model: GPT model instance.
        prompt_ids: Initial token IDs of shape (batch_size, sequence_length).
        max_new_tokens: Maximum number of new tokens to generate.
        context_size: Maximum number of tokens passed to the model.
        temperature: Sampling temperature.
        top_k: Optional top-k filtering.
        top_p: Optional nucleus sampling threshold.
        repetition_penalty: Repetition penalty.
        penalty_window: Recent token history used for repetition penalty.
        stop_token_id: Optional token ID that terminates a sequence.

    Returns:
        Generated token IDs, including the original prompt.
    """

    # ---------------------------------------------------------
    # 1. Validate generation configuration
    # ---------------------------------------------------------

    if not isinstance(prompt_ids, torch.Tensor):
        raise TypeError("prompt_ids must be a torch.Tensor.")

    if prompt_ids.ndim != 2:
        raise ValueError("prompt_ids must be a 2D tensor.")

    if prompt_ids.size(0) == 0 or prompt_ids.size(1) == 0:
        raise ValueError("prompt_ids cannot contain empty dimensions.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")

    if context_size <= 0:
        raise ValueError("context_size must be greater than zero.")

    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive or None.")

    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1] or None.")

    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be greater than zero.")

    if penalty_window < 0:
        raise ValueError("penalty_window cannot be negative.")

    if max_new_tokens == 0:
        return prompt_ids.clone().long()

    # ---------------------------------------------------------
    # 2. Prepare generation state
    # ---------------------------------------------------------

    model_parameters = list(model.parameters())

    if not model_parameters:
        raise ValueError("Model does not contain any parameters.")

    device = model_parameters[0].device

    generated_ids = prompt_ids.to(
        device=device,
        dtype=torch.long,
    )

    # Track independently completed sequences in the batch.
    finished_sequences = torch.zeros(
        generated_ids.size(0),
        dtype=torch.bool,
        device=device,
    )

    # Preserve the original model training/evaluation mode.
    was_training = model.training

    model.eval()

    try:

        # -----------------------------------------------------
        # 3. Autoregressive generation loop
        # -----------------------------------------------------

        for _ in range(max_new_tokens):

            # Use only the latest context_size tokens for the model.
            context_window = generated_ids[:, -context_size:]

            # Predict the next token.
            next_token_ids = predict_next_token(
                model=model,
                context_ids=context_window,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                penalty_window=penalty_window,

                # Keep the full history available for repetition control.
                repetition_ids=generated_ids,
            )

            # -------------------------------------------------
            # 4. Handle completed sequences
            # -------------------------------------------------

            if stop_token_id is not None:

                # Already completed sequences receive the stop token.
                next_token_ids = torch.where(
                    finished_sequences.unsqueeze(1),
                    torch.full_like(next_token_ids, stop_token_id),
                    next_token_ids,
                )

                # Mark sequences that generated the stop token.
                finished_sequences |= (
                    next_token_ids.squeeze(1) == stop_token_id
                )

            # Append the predicted token to the generated sequence.
            generated_ids = torch.cat(
                (generated_ids, next_token_ids),
                dim=1,
            )

            # Stop when every sequence in the batch is complete.
            if stop_token_id is not None and finished_sequences.all():
                break

    finally:

        # Restore the model's original training/evaluation mode.
        model.train(was_training)

    return generated_ids


# =====================================================================
# 6. SCRIPT ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    print("\nGENERATION CONFIGURATION")
    print("=" * 65)

    print(f"{'Context Size':<30}: {CONTEXT_SIZE}")
    print(f"{'Maximum New Tokens':<30}: {MAX_NEW_TOKENS}")
    print(f"{'Temperature':<30}: {TEMPERATURE}")
    print(f"{'Top-K':<30}: {TOP_K}")
    print(f"{'Top-P':<30}: {TOP_P}")
    print(f"{'Repetition Penalty':<30}: {REPETITION_PENALTY}")
    print(f"{'Penalty Window':<30}: {PENALTY_WINDOW}")

    print("\n[SUCCESS] Generation configuration loaded.")
