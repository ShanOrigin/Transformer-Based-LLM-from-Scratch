import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from gpt_llm.config import (
    BEST_CHECKPOINT_FILE,
    CHECKPOINTS_DIR,
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    MERGES_PATH,
    VOCAB_PATH,
)
from gpt_llm.gpt_model.pre_training.data_preparation import (
    encode_and_cache_corpus,
    get_random_batch,
    load_cached_tokens,
    split_train_val,
)
from gpt_llm.parameters import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    EPOCHS,
    EVAL_BATCHES,
    EVAL_INTERVAL,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MIN_LEARNING_RATE,
    PROGRESS_INTERVAL,
    RANDOM_SEED,
    STEPS_PER_EPOCH,
    TRAIN_SPLIT,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT

RESUME_CHECKPOINT_FILE = CHECKPOINTS_DIR / "gpt_v2_pretrain_resume.pt"


def format_duration(seconds: float) -> str:
    """Formats elapsed seconds into a readable `HHh MMm SSs` or `MMm SSs` string."""
    total_sec = max(0, int(round(seconds)))
    hrs, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins:02d}m {secs:02d}s"


def print_progress_bar(
    current: int,
    total: int,
    prefix: str = "",
    suffix: str = "",
    bar_length: int = 28,
) -> None:
    """Prints a clean console progress bar with percentage and step counters."""
    if total <= 0:
        return

    ratio: float = min(max(current / total, 0.0), 1.0)
    filled: int = int(bar_length * ratio)
    bar: str = "█" * filled + "░" * (bar_length - filled)
    percent: float = ratio * 100.0
    print(f"{prefix} |{bar}| {percent:6.2f}% ({current}/{total}) {suffix}")


def get_cosine_warmup_lr(
    current_step: int,
    total_steps: int,
    max_lr: float = LEARNING_RATE,
    min_lr: float = MIN_LEARNING_RATE,
    warmup_ratio: float = WARMUP_RATIO,
) -> float:
    """
    Computes the learning rate at `current_step` using linear warmup from
    0 -> `max_lr` followed by cosine annealing decay from `max_lr` -> `min_lr`.
    """
    warmup_steps: int = max(1, int(total_steps * warmup_ratio))

    if current_step <= warmup_steps:
        return max_lr * (current_step / warmup_steps)

    progress: float = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine_decay: float = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine_decay


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    context_size: int = CONTEXT_SIZE,
    batch_size: int = BATCH_SIZE,
    eval_batches: int = EVAL_BATCHES,
) -> Dict[str, float]:
    """Evaluates average Cross-Entropy loss and perplexity on train and validation splits."""
    was_training: bool = model.training
    model.eval()

    device: torch.device = next(model.parameters()).device
    splits: Dict[str, torch.Tensor] = {"train_loss": train_ids, "val_loss": val_ids}
    metrics: Dict[str, float] = {}

    for metric_name, stream in splits.items():
        total_loss: float = 0.0
        for _ in range(eval_batches):
            x_batch, y_batch = get_random_batch(
                token_stream=stream,
                context_size=context_size,
                batch_size=batch_size,
                device=device,
            )
            _, loss = model(x_batch, targets=y_batch)
            total_loss += float(loss.item())

        metrics[metric_name] = total_loss / eval_batches

    metrics["val_perplexity"] = math.exp(min(metrics["val_loss"], 20.0))

    if was_training:
        model.train()

    return metrics


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    max_grad_norm: float = MAX_GRAD_NORM,
) -> float:
    """Executes one forward pass, backward pass, gradient clipping, and optimizer step."""
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x_batch, targets=y_batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return float(loss.item())


def _load_or_encode_corpus(
    corpus_file: str | Path,
    vocab_file: str | Path,
    merges_file: str | Path,
    cache_path: str | Path = CORPUS_TOKENS_CACHED_PATH,
    chunk_mb: float = 25.0,
) -> torch.Tensor:
    """
    Loads cached encoded corpus tokens from `.pt` if available; otherwise streams
    and encodes `corpus_file` in `chunk_mb` slices using `BPRT` and caches it.
    """
    cache_file = Path(cache_path)
    if cache_file.exists():
        print(f"Loading cached tokenized corpus from '{cache_file}'...")
        return load_cached_tokens(cache_file)

    print(f"Cache not found. Streaming & encoding '{Path(corpus_file).name}' via BPRT...")
    tokenizer = BPRT()
    tokenizer.load(vocab_file=vocab_file, merges_file=merges_file)

    return encode_and_cache_corpus(
        corpus_file=corpus_file,
        tokenizer=tokenizer,
        save_path=cache_file,
        chunk_mb=chunk_mb,
    )


def _save_checkpoint_state(
    model: nn.Module,
    save_path: str | Path,
    optimizer: torch.optim.Optimizer,
    current_step: int,
    best_val_loss: float,
    history: Dict[str, List[float]],
    total_training_seconds: float,
) -> None:
    """Persists model weights, optimizer state, step counter, loss history, and cumulative time."""
    if not hasattr(model, "save"):
        return
    model.save(
        file_path=save_path,
        optimizer_state=optimizer.state_dict(),
        metadata={
            "current_step": current_step,
            "best_val_loss": best_val_loss,
            "history": history,
            "total_training_seconds": total_training_seconds,
        },
    )


def train_model(
    model: nn.Module,
    corpus_file: str | Path = CORPUS_PATH,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    token_cache_file: str | Path = CORPUS_TOKENS_CACHED_PATH,
    checkpoint_save_path: Optional[str | Path] = BEST_CHECKPOINT_FILE,
    resume_checkpoint_path: Optional[str | Path] = RESUME_CHECKPOINT_FILE,
    resume: bool = True,
    epochs: int = EPOCHS,
    steps_per_epoch: int = STEPS_PER_EPOCH,
    batch_size: int = BATCH_SIZE,
    context_size: int = CONTEXT_SIZE,
    train_split: float = TRAIN_SPLIT,
    learning_rate: float = LEARNING_RATE,
    min_learning_rate: float = MIN_LEARNING_RATE,
    warmup_ratio: float = WARMUP_RATIO,
    weight_decay: float = WEIGHT_DECAY,
    max_grad_norm: float = MAX_GRAD_NORM,
    eval_interval: int = EVAL_INTERVAL,
    eval_batches: int = EVAL_BATCHES,
    progress_interval: int = PROGRESS_INTERVAL,
    chunk_mb: float = 25.0,
    seed: int = RANDOM_SEED,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """
    End-to-end Pre-Training Pipeline for GPTModel supporting large streaming corpora,
    automatic pause/resume, cumulative time tracking, and Ctrl+C graceful checkpoint saving.
    """
    torch.manual_seed(seed)

    target_device = torch.device(device) if device is not None else torch.device("cpu")
    model.to(target_device)

    # Step 1: Load cached int32 token stream (or stream-encode corpus) and split train/val
    corpus_tensor: torch.Tensor = _load_or_encode_corpus(
        corpus_file=corpus_file,
        vocab_file=vocab_file,
        merges_file=merges_file,
        cache_path=token_cache_file,
        chunk_mb=chunk_mb,
    )
    train_ids, val_ids = split_train_val(
        token_stream=corpus_tensor,
        train_ratio=train_split,
        context_size=context_size,
    )

    # Step 2: Initialize AdamW optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    total_steps: int = epochs * steps_per_epoch
    current_step: int = 0
    best_val_loss: float = float("inf")
    previous_elapsed_seconds: float = 0.0

    history: Dict[str, List[float]] = {
        "step_train_loss": [],
        "eval_train_loss": [],
        "eval_val_loss": [],
        "eval_steps": [],
    }

    # Step 2.5: Restore model + optimizer + step progress + cumulative time if resuming
    resume_file = Path(resume_checkpoint_path) if resume_checkpoint_path is not None else None
    if resume and resume_file is not None and resume_file.exists():
        checkpoint: Dict[str, Any] = torch.load(
            resume_file, map_location=target_device, weights_only=True
        )
        model.load_state_dict(checkpoint["state_dict"])
        if checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        meta: Dict[str, Any] = checkpoint.get("metadata") or {}
        current_step = int(meta.get("current_step", 0))
        best_val_loss = float(meta.get("best_val_loss", float("inf")))
        previous_elapsed_seconds = float(meta.get("total_training_seconds", 0.0))
        if "history" in meta and isinstance(meta["history"], dict):
            history = meta["history"]
        print(
            f"[Resume] Restored checkpoint from '{resume_file}'\n"
            f"         Step: {current_step}/{total_steps} | "
            f"Best Val Loss: {best_val_loss:.4f} | "
            f"Prior Time: {format_duration(previous_elapsed_seconds)}"
        )

    param_count: int = sum(p.numel() for p in model.parameters())
    print("\n" + "=" * 72)
    print(
        f"GPT Pre-Training | Device: {target_device} | Params: {param_count:,}\n"
        f"Train Tokens: {train_ids.size(0):,} | Val Tokens: {val_ids.size(0):,} | "
        f"Total Steps: {total_steps}"
    )
    print("=" * 72)

    if current_step >= total_steps:
        print(f"Training already reached target {total_steps} steps. Nothing left to run.")
        return {
            "history": history,
            "best_val_loss": best_val_loss,
            "optimizer": optimizer,
            "current_step": current_step,
            "session_seconds": 0.0,
            "total_training_seconds": previous_elapsed_seconds,
        }

    # Step 3: Main Sequential Training Loop with Periodic Validation & Ctrl+C Save
    session_start_time: float = time.perf_counter()
    start_step: int = current_step
    tokens_per_step: int = batch_size * context_size

    try:
        while current_step < total_steps:
            model.train()
            current_step += 1
            epoch: int = ((current_step - 1) // steps_per_epoch) + 1

            scheduled_lr: float = get_cosine_warmup_lr(
                current_step=current_step,
                total_steps=total_steps,
                max_lr=learning_rate,
                min_lr=min_learning_rate,
                warmup_ratio=warmup_ratio,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = scheduled_lr

            x_batch, y_batch = get_random_batch(
                token_stream=train_ids,
                context_size=context_size,
                batch_size=batch_size,
                device=target_device,
            )

            step_loss: float = train_step(
                model=model,
                optimizer=optimizer,
                x_batch=x_batch,
                y_batch=y_batch,
                max_grad_norm=max_grad_norm,
            )
            history["step_train_loss"].append(step_loss)

            if current_step % progress_interval == 0 or current_step == total_steps:
                session_elapsed: float = time.perf_counter() - session_start_time
                steps_done_this_session: int = max(1, current_step - start_step)
                sec_per_step: float = session_elapsed / steps_done_this_session
                tok_per_sec: float = tokens_per_step / max(sec_per_step, 1e-6)
                eta_sec: float = sec_per_step * (total_steps - current_step)
                total_elapsed: float = previous_elapsed_seconds + session_elapsed

                print_progress_bar(
                    current=current_step,
                    total=total_steps,
                    prefix=f"Epoch {epoch}/{epochs}",
                    suffix=(
                        f"lr: {scheduled_lr:.6f} | loss: {step_loss:.4f} | "
                        f"{tok_per_sec:,.0f} tok/s | elapsed: {format_duration(total_elapsed)} | "
                        f"ETA: {format_duration(eta_sec)}"
                    ),
                )

            if current_step % eval_interval == 0 or current_step == total_steps:
                eval_metrics: Dict[str, float] = estimate_loss(
                    model=model,
                    train_ids=train_ids,
                    val_ids=val_ids,
                    context_size=context_size,
                    batch_size=batch_size,
                    eval_batches=eval_batches,
                )
                t_loss: float = eval_metrics["train_loss"]
                v_loss: float = eval_metrics["val_loss"]
                ppl: float = eval_metrics["val_perplexity"]

                history["eval_steps"].append(float(current_step))
                history["eval_train_loss"].append(t_loss)
                history["eval_val_loss"].append(v_loss)

                cumulative_seconds: float = previous_elapsed_seconds + (
                    time.perf_counter() - session_start_time
                )

                saved_note: str = ""
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    if checkpoint_save_path is not None:
                        _save_checkpoint_state(
                            model=model,
                            save_path=checkpoint_save_path,
                            optimizer=optimizer,
                            current_step=current_step,
                            best_val_loss=best_val_loss,
                            history=history,
                            total_training_seconds=cumulative_seconds,
                        )
                        saved_note = " | [Best Checkpoint Saved]"

                # Always update latest resume checkpoint at eval boundaries
                if resume_file is not None:
                    _save_checkpoint_state(
                        model=model,
                        save_path=resume_file,
                        optimizer=optimizer,
                        current_step=current_step,
                        best_val_loss=best_val_loss,
                        history=history,
                        total_training_seconds=cumulative_seconds,
                    )

                print(
                    f"  --> [Eval @ Step {current_step}/{total_steps}] "
                    f"Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | "
                    f"Perplexity: {ppl:.2f} | Total Time: {format_duration(cumulative_seconds)}"
                    f"{saved_note}"
                )

    except KeyboardInterrupt:
        session_seconds = time.perf_counter() - session_start_time
        total_training_seconds = previous_elapsed_seconds + session_seconds
        print(f"\n\n[Paused via Ctrl+C @ Step {current_step}/{total_steps}]")
        if resume_file is not None:
            _save_checkpoint_state(
                model=model,
                save_path=resume_file,
                optimizer=optimizer,
                current_step=current_step,
                best_val_loss=best_val_loss,
                history=history,
                total_training_seconds=total_training_seconds,
            )
            print(f"[Saved Resume Checkpoint] -> {resume_file}")
            print(
                f"[Time Logged] Session: {format_duration(session_seconds)} | "
                f"Cumulative Total: {format_duration(total_training_seconds)}"
            )
            print("Run the same pre-train command again to resume from this exact step.")

    session_seconds = time.perf_counter() - session_start_time
    total_training_seconds = previous_elapsed_seconds + session_seconds

    print("=" * 72)
    print(
        f"Pre-Training Stopped/Complete @ Step {current_step}/{total_steps} | "
        f"Best Val Loss: {best_val_loss:.4f} | "
        f"Total Time: {format_duration(total_training_seconds)}"
    )
    print("=" * 72)

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "optimizer": optimizer,
        "current_step": current_step,
        "session_seconds": session_seconds,
        "total_training_seconds": total_training_seconds,
    }
