import math
import os
import random
import signal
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
    TRAINING_HISTORY_CSV,
    TRAINING_LOSS_PLOT,
    TRAINING_PERPLEXITY_PLOT,
)

from gpt_llm.gpt_model.model.checkpoints import (
    CHECKPOINT_VERSION,
    load_model_checkpoint,
    save_model_checkpoint,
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

from gpt_llm.utils.progress_bar import Progress
from gpt_llm.utils.training_history import (
    save_training_history,
    plot_training_history,
)


# =============================================================
# 1. CHECKPOINT CONFIGURATION
# =============================================================

RESUME_CHECKPOINT_FILE = (
    CHECKPOINTS_DIR / "gpt_v2_pretrain_resume.pt"
)



# =============================================================
# 2. TIME FORMATTING
# =============================================================

def format_duration(seconds: float) -> str:
    """
    Format seconds into a readable duration.

    Example:
        3661 -> 1h 01m 01s
    """

    total_seconds = max(0, int(seconds))

    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"

    return f"{minutes:02d}m {seconds:02d}s"


# =============================================================
# 3. AUTOMATIC DEVICE SELECTION
# =============================================================

def get_training_device(
    device: Optional[torch.device | str] = None,
) -> torch.device:
    """
    Select the requested device or the best available device.

    Priority:
        1. Explicitly requested device.
        2. CUDA GPU.
        3. Apple MPS.
        4. CPU.
    """

    if isinstance(device, str) and device.lower() == "auto":
        device = None

    if device is not None:
        selected_device = torch.device(device)

        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        if (
            selected_device.type == "mps"
            and not (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
        ):
            raise RuntimeError("MPS was requested but is unavailable.")

        return selected_device

    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def configure_device(device: torch.device) -> None:
    """
    Apply safe device-specific performance settings.
    """

    if device.type == "cuda":
        # Enable TensorFloat-32 for faster matrix multiplication
        # on supported NVIDIA GPUs.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


# =============================================================
# 4. TIME-BASED COSINE LEARNING RATE
# =============================================================

def get_time_based_lr(
    elapsed_seconds: float,
    total_seconds: float,
    max_lr: float = LEARNING_RATE,
    min_lr: float = MIN_LEARNING_RATE,
    warmup_ratio: float = WARMUP_RATIO,
) -> float:
    """
    Calculate learning rate using cumulative training time.

    The schedule uses:
        1. Linear warmup.
        2. Cosine decay.
        3. Minimum learning-rate floor.

    Using cumulative time makes the schedule consistent across
    multiple training sessions.
    """

    if total_seconds <= 0:
        raise ValueError("total_seconds must be positive.")

    if not 0 <= warmup_ratio < 1:
        raise ValueError("warmup_ratio must be between 0 and 1.")

    warmup_seconds = total_seconds * warmup_ratio

    if warmup_seconds > 0 and elapsed_seconds < warmup_seconds:
        return max_lr * max(0.0, elapsed_seconds / warmup_seconds)

    decay_duration = max(1.0, total_seconds - warmup_seconds)

    decay_progress = (
        elapsed_seconds - warmup_seconds
    ) / decay_duration

    decay_progress = min(max(decay_progress, 0.0), 1.0)

    cosine_decay = 0.5 * (
        1.0 + math.cos(math.pi * decay_progress)
    )

    return min_lr + (max_lr - min_lr) * cosine_decay


def get_step_based_lr(
    current_step: int,
    total_steps: int,
    max_lr: float = LEARNING_RATE,
    min_lr: float = MIN_LEARNING_RATE,
    warmup_ratio: float = WARMUP_RATIO,
) -> float:
    """Calculate linear-warmup and cosine-decay learning rate by step."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")
    if current_step < 0:
        raise ValueError("current_step cannot be negative.")
    if not 0 <= warmup_ratio < 1:
        raise ValueError("warmup_ratio must be between 0 and 1.")
    if max_lr <= 0 or min_lr < 0 or min_lr > max_lr:
        raise ValueError("Invalid learning-rate values.")

    warmup_steps = int(total_steps * warmup_ratio)

    if warmup_steps > 0 and current_step < warmup_steps:
        return max_lr * (current_step + 1) / warmup_steps

    decay_steps = max(1, total_steps - warmup_steps)
    decay_progress = (current_step - warmup_steps) / decay_steps
    decay_progress = min(max(decay_progress, 0.0), 1.0)

    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    return min_lr + (max_lr - min_lr) * cosine


# =============================================================
# 5. LOSS AND PERPLEXITY EVALUATION
# =============================================================

@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    context_size: int = CONTEXT_SIZE,
    batch_size: int = BATCH_SIZE,
    eval_batches: int = EVAL_BATCHES,
) -> Dict[str, float]:
    """
    Estimate training loss, validation loss, and validation perplexity.

    Evaluation runs without gradient calculation and restores the
    model's previous training/evaluation mode afterwards.
    """

    if eval_batches <= 0:
        raise ValueError("eval_batches must be greater than zero.")

    was_training = model.training
    model.eval()

    device = next(model.parameters()).device

    metrics: Dict[str, float] = {}

    try:
        for metric_name, token_stream in (
            ("train_loss", train_ids),
            ("val_loss", val_ids),
        ):
            total_loss = 0.0

            for _ in range(eval_batches):
                x_batch, y_batch = get_random_batch(
                    token_stream=token_stream,
                    context_size=context_size,
                    batch_size=batch_size,
                    device=device,
                )

                _, loss = model(
                    x_batch,
                    targets=y_batch,
                )

                total_loss += float(loss.item())

            metrics[metric_name] = total_loss / eval_batches

        # Avoid overflow for unusually high loss values.
        metrics["val_perplexity"] = math.exp(
            min(metrics["val_loss"], 20.0)
        )

    finally:
        if was_training:
            model.train()

    return metrics


# =============================================================
# 6. SINGLE TRAINING STEP
# =============================================================

def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    max_grad_norm: float = MAX_GRAD_NORM,
) -> float:
    """
    Execute one complete optimizer step.

    Pipeline:
        Forward Pass
            -> Loss Calculation
            -> Backward Pass
            -> Gradient Clipping
            -> Optimizer Update
    """

    optimizer.zero_grad(set_to_none=True)

    _, loss = model(
        x_batch,
        targets=y_batch,
    )

    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"Non-finite training loss detected: {loss.item()}"
        )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_grad_norm,
    )

    optimizer.step()

    return float(loss.detach().item())


# =============================================================
# 7. LOAD OR PREPARE TOKENIZED CORPUS
# =============================================================

def _load_or_encode_corpus(
    corpus_file: str | Path,
    vocab_file: str | Path,
    merges_file: str | Path,
    cache_path: str | Path = CORPUS_TOKENS_CACHED_PATH,
    chunk_mb: float = 25.0,
) -> torch.Tensor:
    """
    Load the cached token corpus or encode it if the cache is missing.
    """

    cache_file = Path(cache_path)

    if cache_file.is_file():
        print(
            f"[DataPrep] Loading cached token corpus: "
            f"{cache_file}"
        )

        return load_cached_tokens(cache_file)

    corpus_path = Path(corpus_file)

    if not corpus_path.is_file():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}"
        )

    print(
        f"[DataPrep] Token cache not found. "
        f"Encoding corpus: {corpus_path}"
    )

    tokenizer = BPRT()

    tokenizer.load(
        vocab_file=vocab_file,
        merges_file=merges_file,
    )

    return encode_and_cache_corpus(
        corpus_file=corpus_path,
        tokenizer=tokenizer,
        save_path=cache_file,
        chunk_mb=chunk_mb,
    )


# =============================================================
# 8. RANDOM STATE MANAGEMENT
# =============================================================

def _capture_random_states() -> Dict[str, Any]:
    """
    Capture random states required for reproducible resumption.

    Includes:
        - Python random state.
        - PyTorch CPU random state.
        - All CUDA random states, when CUDA is available.
    """

    random_states = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }

    if torch.cuda.is_available():
        random_states["torch_cuda"] = torch.cuda.get_rng_state_all()

    return random_states


def _restore_random_states(
    random_states: Optional[Dict[str, Any]],
) -> None:
    """
    Restore previously saved random states.
    """

    if not random_states:
        return

    python_state = random_states.get("python")

    if python_state is not None:
        random.setstate(python_state)

    cpu_state = random_states.get("torch_cpu")

    if cpu_state is not None:
        torch.set_rng_state(cpu_state.cpu())

    cuda_states = random_states.get("torch_cuda")

    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in cuda_states]
            )


# =============================================================
# 9. ATOMIC CHECKPOINT SAVING
# =============================================================

def _save_checkpoint_state(
    model: nn.Module,
    save_path: str | Path,
    optimizer: torch.optim.Optimizer,
    current_step: int,
    best_val_loss: float,
    history: Dict[str, List[float]],
    total_training_seconds: float,
    duration_hours: float,
    training_config: Dict[str, Any],
) -> Path:
    """
    Save the complete training state using an atomic file replacement.

    The checkpoint contains:
        - Model parameters.
        - Optimizer state.
        - Completed training step.
        - Best validation loss.
        - Training history.
        - Cumulative active training time.
        - Random states.
        - Training configuration.

    A temporary file is written first. The destination is replaced
    only after torch.save finishes successfully.
    """

    metadata = {
        "current_step": current_step,
        "best_val_loss": best_val_loss,
        "history": history,
        "total_training_seconds": total_training_seconds,
        "duration_hours": duration_hours,
        "training_config": training_config,
        "random_states": _capture_random_states(),
    }

    return save_model_checkpoint(
        file_path=save_path,
        config=model.get_config(),
        state_dict=model.state_dict(),
        optimizer_state=optimizer.state_dict(),
        metadata=metadata,
        checkpoint_version=CHECKPOINT_VERSION,
    )


# =============================================================
# 10. RESTORE TRAINING CHECKPOINT
# =============================================================

def _restore_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    training_config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Restore model, optimizer, training metadata, and random states.

    The checkpoint is loaded onto CPU first. Model and optimizer
    state are then restored to the active training device.
    """

    checkpoint = load_model_checkpoint(
        file_path=checkpoint_path,
        device="cpu",
    )

    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            "Unsupported or incompatible training checkpoint version."
        )

    metadata = checkpoint.get("metadata", {})
    saved_config = metadata.get("training_config", {})

    # Validate configuration before mutating model or optimizer state.
    # Duration is excluded so the user can extend an existing run.
    for key, current_value in training_config.items():
        # Older checkpoints do not contain epoch/evaluation fields.
        # Validate every field that was actually stored.
        if key not in saved_config:
            continue

        saved_value = saved_config[key]

        if saved_value != current_value:
            raise RuntimeError(
                f"Training configuration mismatch for '{key}'. "
                f"Checkpoint: {saved_value}, "
                f"Current: {current_value}."
            )

    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    # Ensure optimizer tensors use the active training device.
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)

    _restore_random_states(metadata.get("random_states"))

    return metadata


def _export_training_reports(
    history: Dict[str, List[float]],
    steps_per_epoch: int,
) -> None:
    """Export persistent training metrics and generate report plots."""

    save_training_history(
        history=history,
        output_path=TRAINING_HISTORY_CSV,
        steps_per_epoch=steps_per_epoch,
    )

    plot_training_history(
        csv_path=TRAINING_HISTORY_CSV,
        loss_plot_path=TRAINING_LOSS_PLOT,
        perplexity_plot_path=TRAINING_PERPLEXITY_PLOT,
    )


# =============================================================
# 11. MAIN PRE-TRAINING LOOP
# =============================================================

def train_model(
    model: nn.Module,

    corpus_file: str | Path = CORPUS_PATH,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    token_cache_file: str | Path = CORPUS_TOKENS_CACHED_PATH,

    checkpoint_save_path: Optional[str | Path] = BEST_CHECKPOINT_FILE,
    resume_checkpoint_path: Optional[str | Path] = RESUME_CHECKPOINT_FILE,

    resume: bool = True,

    # Cumulative training target. Default: one hour.
    duration_hours: float = 1.0,

    # Retained for epoch display and compatibility.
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

    # Save the resume checkpoint periodically.
    checkpoint_interval: int = PROGRESS_INTERVAL,

    chunk_mb: float = 25.0,
    seed: int = RANDOM_SEED,

    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    """
    Train until the configured optimizer-step target is reached,
    or stop when the cumulative wall-clock training-time limit expires.

    The epoch/step target is the normal completion condition.
    duration_hours is a hard safety limit, not the planned training length.

    Features:
        - Automatic CUDA, MPS, or CPU selection.
        - Time-based learning-rate schedule.
        - Periodic validation.
        - Training and validation loss tracking.
        - Validation perplexity.
        - Time-based progress display.
        - Atomic checkpoints.
        - Complete optimizer and random-state recovery.
        - Graceful Ctrl+C checkpoint saving.
        - Automatic resume from the last saved step.

    Duration behavior:
        duration_hours=1.0:
            Train until cumulative active training time reaches one hour.

        duration_hours=0.5:
            Train until cumulative active training time reaches 30 minutes.

        If training is resumed, the saved cumulative time is included.
        Increase duration_hours to extend an existing training run.
    """

    # ---------------------------------------------------------
    # 1. Validate training configuration
    # ---------------------------------------------------------

    if duration_hours <= 0:
        raise ValueError("duration_hours must be greater than zero.")

    if epochs <= 0 or steps_per_epoch <= 0:
        raise ValueError("epochs and steps_per_epoch must be positive.")

    total_steps = epochs * steps_per_epoch

    if batch_size <= 0 or context_size <= 0:
        raise ValueError("Batch size and context size must be positive.")

    if not 0 < train_split < 1:
        raise ValueError("train_split must be between zero and one.")

    if eval_interval <= 0:
        raise ValueError("eval_interval must be positive.")

    if eval_batches <= 0:
        raise ValueError("eval_batches must be positive.")

    if progress_interval <= 0 or checkpoint_interval <= 0:
        raise ValueError(
            "Progress and checkpoint intervals must be positive."
        )

    if learning_rate <= 0 or min_learning_rate < 0:
        raise ValueError("Invalid learning-rate configuration.")

    if min_learning_rate > learning_rate:
        raise ValueError(
            "min_learning_rate cannot exceed learning_rate."
        )

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    # ---------------------------------------------------------
    # 2. Configure runtime and device
    # ---------------------------------------------------------

    target_device = get_training_device(device)

    configure_device(target_device)

    model.to(target_device)

    # Seed before training when starting a new run.
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    total_training_seconds_target = duration_hours * 3600.0

    # This configuration is checked when restoring a checkpoint.
    # duration_hours is deliberately excluded so the user can
    # extend the original training target.
    training_config = {
        "batch_size": batch_size,
        "context_size": context_size,
        "train_split": train_split,
        "learning_rate": learning_rate,
        "min_learning_rate": min_learning_rate,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "max_grad_norm": max_grad_norm,
        "seed": seed,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "eval_interval": eval_interval,
        "eval_batches": eval_batches,
    }

    # ---------------------------------------------------------
    # 3. Load tokenized corpus
    # ---------------------------------------------------------

    print("\n[Training] Loading tokenized corpus...")

    corpus_tensor = _load_or_encode_corpus(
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

    # Release the original reference after creating the splits.
    del corpus_tensor

    # ---------------------------------------------------------
    # 4. Initialize optimizer
    # ---------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # ---------------------------------------------------------
    # 5. Initialize training state
    # ---------------------------------------------------------

    current_step = 0

    best_val_loss = float("inf")

    previous_elapsed_seconds = 0.0

    last_step_loss: Optional[float] = None
    latest_eval_train_loss: Optional[float] = None
    latest_eval_val_loss: Optional[float] = None
    latest_perplexity: Optional[float] = None

    history: Dict[str, List[float]] = {
        "step_train_loss": [],
        "step_learning_rate": [],
        "step_elapsed_seconds": [],
        "eval_train_loss": [],
        "eval_val_loss": [],
        "eval_perplexity": [],
        "eval_steps": [],
    }

    resume_file = (
        Path(resume_checkpoint_path)
        if resume_checkpoint_path is not None
        else None
    )

    best_checkpoint = (
        Path(checkpoint_save_path)
        if checkpoint_save_path is not None
        else None
    )

    # ---------------------------------------------------------
    # 6. Restore previous training session
    # ---------------------------------------------------------

    if resume and resume_file is not None and resume_file.is_file():

        print(
            f"\n[Resume] Loading checkpoint: {resume_file}"
        )

        metadata = _restore_checkpoint(
            checkpoint_path=resume_file,
            model=model,
            optimizer=optimizer,
            device=target_device,
            training_config=training_config,
        )

        current_step = int(
            metadata.get("current_step", 0)
        )

        best_val_loss = float(
            metadata.get("best_val_loss", float("inf"))
        )

        previous_elapsed_seconds = float(
            metadata.get("total_training_seconds", 0.0)
        )

        saved_history = metadata.get("history")

        if isinstance(saved_history, dict):
            history.update(saved_history)

        # Keep older checkpoints compatible with the expanded history schema.
        for key in (
            "step_train_loss",
            "step_learning_rate",
            "step_elapsed_seconds",
            "eval_train_loss",
            "eval_val_loss",
            "eval_perplexity",
            "eval_steps",
        ):
            history.setdefault(key, [])

        # Older checkpoints may not contain learning-rate/time arrays.
        # Pad them so CSV rows remain aligned with their original steps.
        missing_lr_values = (
            len(history["step_train_loss"])
            - len(history["step_learning_rate"])
        )
        if missing_lr_values > 0:
            history["step_learning_rate"][:0] = [None] * missing_lr_values

        missing_time_values = (
            len(history["step_train_loss"])
            - len(history["step_elapsed_seconds"])
        )
        if missing_time_values > 0:
            history["step_elapsed_seconds"][:0] = [None] * missing_time_values

        if history["step_train_loss"]:
            last_step_loss = history["step_train_loss"][-1]

        if history["eval_train_loss"]:
            latest_eval_train_loss = history["eval_train_loss"][-1]

        if history["eval_val_loss"]:
            latest_eval_val_loss = history["eval_val_loss"][-1]

        if history["eval_perplexity"]:
            latest_perplexity = history["eval_perplexity"][-1]

        print(
            f"[Resume] Restored step       : {current_step:,}\n"
            f"[Resume] Best validation loss: {best_val_loss:.6f}\n"
            f"[Resume] Previous time       : "
            f"{format_duration(previous_elapsed_seconds)}"
        )

    elif resume:
        print(
            "\n[Resume] No resume checkpoint found. "
            "Starting a new training session."
        )

    else:
        print(
            "\n[Training] Resume disabled. "
            "Starting from the current model initialization."
        )

    # ---------------------------------------------------------
    # 7. Display training configuration
    # ---------------------------------------------------------

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\n" + "=" * 72)
    print(" GPT MODEL PRE-TRAINING ".center(72))
    print("=" * 72)

    print(f"{'Device':<27}: {target_device}")
    print(f"{'Model Parameters':<27}: {parameter_count:,}")
    print(f"{'Training Tokens':<27}: {train_ids.numel():,}")
    print(f"{'Validation Tokens':<27}: {val_ids.numel():,}")
    print(f"{'Training Duration':<27}: {duration_hours:.2f} hours")
    print(
        f"{'Previous Training Time':<27}: "
        f"{format_duration(previous_elapsed_seconds)}"
    )
    print(
        f"{'Remaining Training Time':<27}: "
        f"{format_duration(max(0, total_training_seconds_target - previous_elapsed_seconds))}"
    )
    print(f"{'Batch Size':<27}: {batch_size}")
    print(f"{'Context Size':<27}: {context_size}")
    print(f"{'Learning Rate':<27}: {learning_rate:.8e}")
    print(f"{'Resume Checkpoint':<27}: {resume_file}")
    print("=" * 72)

    # ---------------------------------------------------------
    # 8. Check whether the time target is already completed
    # ---------------------------------------------------------

    if current_step >= total_steps or previous_elapsed_seconds >= total_training_seconds_target:

        completion_reason = (
            "Configured step target was already reached"
            if current_step >= total_steps
            else "Maximum training-time limit was already reached"
        )

        print(f"\n[Training] {completion_reason}.")

        try:
            _export_training_reports(history, steps_per_epoch)
        except Exception as report_error:
            print(f"[Training History] Report export failed: {report_error}")

        return {
            "history": history,
            "best_val_loss": best_val_loss,
            "optimizer": optimizer,
            "current_step": current_step,
            "session_seconds": 0.0,
            "total_training_seconds": previous_elapsed_seconds,
            "completion_reason": completion_reason,
            "status": "completed",
        }

    # ---------------------------------------------------------
    # 9. Initialize progress tracker
    # ---------------------------------------------------------

    progress = Progress(
        total=total_steps,
        description="GPT Model Pre-Training",
        unit="steps",
        bar_width=35,
        refresh_interval=1.0,
    )

    progress.start()

    # Include previous sessions in the displayed elapsed time.
    # This makes the progress percentage cumulative.
    progress.start_timestamp -= previous_elapsed_seconds

    progress.update_pretraining(
        elapsed_seconds=current_step,
        total_seconds=total_steps,
        step=current_step,
        epoch=min((current_step // steps_per_epoch) + 1, epochs),
        total_epochs=epochs,
        step_loss=last_step_loss,
        eval_train_loss=latest_eval_train_loss,
        eval_val_loss=latest_eval_val_loss,
        perplexity=latest_perplexity,
        learning_rate=learning_rate,
        device=str(target_device),
        status="Resumed" if current_step else "Initializing",
    )

    # ---------------------------------------------------------
    # 10. Prepare graceful Ctrl+C handling
    # ---------------------------------------------------------

    stop_requested = False

    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_stop(signum, frame):
        """
        Request a graceful stop after the current optimizer step.

        This prevents Ctrl+C from interrupting a parameter update
        or checkpoint write.
        """

        nonlocal stop_requested

        if stop_requested:
            raise KeyboardInterrupt

        stop_requested = True

    signal_handler_installed = False

    try:
        signal.signal(
            signal.SIGINT,
            request_stop,
        )

        signal_handler_installed = True

    except ValueError:
        # Signal handlers can only be installed from the main thread.
        print(
            "[Training] Running outside the main thread. "
            "Using standard KeyboardInterrupt handling."
        )

    # ---------------------------------------------------------
    # 11. Start training session
    # ---------------------------------------------------------

    session_start_time = time.perf_counter()

    session_seconds = 0.0

    status = "paused"
    completion_reason = "Training paused by user"

    tokens_per_step = batch_size * context_size

    last_checkpoint_step = current_step

    try:

        while True:

            # Calculate cumulative training time.
            session_seconds = (
                time.perf_counter() - session_start_time
            )

            cumulative_seconds = (
                previous_elapsed_seconds + session_seconds
            )

            remaining_seconds = (
                total_training_seconds_target - cumulative_seconds
            )

            # The configured epoch/step target is the normal
            # completion condition. The duration is only a hard cap.
            if current_step >= total_steps:
                status = "completed"
                completion_reason = "Configured step target reached"
                break

            if remaining_seconds <= 0:
                status = "completed"
                completion_reason = "Maximum training-time limit reached"
                break

            # -------------------------------------------------
            # 11.1 Calculate current learning rate by optimizer step
            # -------------------------------------------------

            scheduled_lr = get_step_based_lr(
                current_step=current_step,
                total_steps=total_steps,
                max_lr=learning_rate,
                min_lr=min_learning_rate,
                warmup_ratio=warmup_ratio,
            )

            for param_group in optimizer.param_groups:
                param_group["lr"] = scheduled_lr

            # -------------------------------------------------
            # 11.2 Generate training batch
            # -------------------------------------------------

            model.train()

            x_batch, y_batch = get_random_batch(
                token_stream=train_ids,
                context_size=context_size,
                batch_size=batch_size,
                device=target_device,
            )

            # -------------------------------------------------
            # 11.3 Execute optimizer step
            # -------------------------------------------------

            last_step_loss = train_step(
                model=model,
                optimizer=optimizer,
                x_batch=x_batch,
                y_batch=y_batch,
                max_grad_norm=max_grad_norm,
            )

            # A step is considered completed only after optimizer.step().
            current_step += 1

            history["step_train_loss"].append(
                last_step_loss
            )
            history["step_learning_rate"].append(
                scheduled_lr
            )
            history["step_elapsed_seconds"].append(
                previous_elapsed_seconds
                + time.perf_counter()
                - session_start_time
            )

            # -------------------------------------------------
            # 11.4 Periodic evaluation
            # -------------------------------------------------

            should_evaluate = (
                current_step % eval_interval == 0
            )

            if should_evaluate:

                eval_metrics = estimate_loss(
                    model=model,
                    train_ids=train_ids,
                    val_ids=val_ids,
                    context_size=context_size,
                    batch_size=batch_size,
                    eval_batches=eval_batches,
                )

                latest_eval_train_loss = eval_metrics["train_loss"]
                latest_eval_val_loss = eval_metrics["val_loss"]
                latest_perplexity = eval_metrics["val_perplexity"]

                history["eval_steps"].append(
                    float(current_step)
                )

                history["eval_train_loss"].append(
                    latest_eval_train_loss
                )

                history["eval_val_loss"].append(
                    latest_eval_val_loss
                )

                history["eval_perplexity"].append(
                    latest_perplexity
                )

                print(
                    f"\n[Evaluation] Step: {current_step:,}\n"
                    f"  Train Loss : {latest_eval_train_loss:.6f}\n"
                    f"  Val Loss   : {latest_eval_val_loss:.6f}\n"
                    f"  Val PPL    : {latest_perplexity:.4f}"
                )

                # Save the best validation checkpoint.
                if latest_eval_val_loss < best_val_loss:

                    best_val_loss = latest_eval_val_loss

                    if best_checkpoint is not None:

                        cumulative_seconds = (
                            previous_elapsed_seconds
                            + time.perf_counter()
                            - session_start_time
                        )

                        _save_checkpoint_state(
                            model=model,
                            save_path=best_checkpoint,
                            optimizer=optimizer,
                            current_step=current_step,
                            best_val_loss=best_val_loss,
                            history=history,
                            total_training_seconds=cumulative_seconds,
                            duration_hours=duration_hours,
                            training_config=training_config,
                        )

                        print(
                            f"[Checkpoint] New best model saved: "
                            f"{best_checkpoint}"
                        )

            # -------------------------------------------------
            # 11.5 Update progress display
            # -------------------------------------------------

            should_update_progress = (
                current_step % progress_interval == 0
                or should_evaluate
                or stop_requested
            )

            if should_update_progress:

                session_seconds = (
                    time.perf_counter() - session_start_time
                )

                cumulative_seconds = (
                    previous_elapsed_seconds + session_seconds
                )

                cumulative_seconds = min(
                    cumulative_seconds,
                    total_training_seconds_target,
                )

                tokens_per_second = (
                    tokens_per_step
                    * current_step
                    / max(cumulative_seconds, 1e-6)
                )

                epoch = (
                    (current_step - 1) // steps_per_epoch
                ) + 1

                progress.update_pretraining(
                    elapsed_seconds=current_step,
                    total_seconds=total_steps,
                    step=current_step,
                    epoch=min(epoch, epochs),
                    total_epochs=epochs,
                    step_loss=last_step_loss,
                    eval_train_loss=latest_eval_train_loss,
                    eval_val_loss=latest_eval_val_loss,
                    perplexity=latest_perplexity,
                    learning_rate=scheduled_lr,
                    tokens_per_second=tokens_per_second,
                    device=str(target_device),
                    status="Training",
                )

            # -------------------------------------------------
            # 11.6 Periodic resume checkpoint
            # -------------------------------------------------

            should_checkpoint = (
                current_step % checkpoint_interval == 0
                or should_evaluate
                or stop_requested
            )

            if should_checkpoint and resume_file is not None:

                cumulative_seconds = (
                    previous_elapsed_seconds
                    + time.perf_counter()
                    - session_start_time
                )

                _save_checkpoint_state(
                    model=model,
                    save_path=resume_file,
                    optimizer=optimizer,
                    current_step=current_step,
                    best_val_loss=best_val_loss,
                    history=history,
                    total_training_seconds=cumulative_seconds,
                    duration_hours=duration_hours,
                    training_config=training_config,
                )

                last_checkpoint_step = current_step

            # -------------------------------------------------
            # 11.7 Stop safely when Ctrl+C was requested
            # -------------------------------------------------

            if stop_requested:

                status = "paused"

                print(
                    "\n\n[Training] Stop requested. "
                    "Current optimizer step completed."
                )

                break

            # -------------------------------------------------
            # 11.8 Stop when requested duration is reached
            # -------------------------------------------------

            session_seconds = (
                time.perf_counter() - session_start_time
            )

            cumulative_seconds = (
                previous_elapsed_seconds + session_seconds
            )

            if current_step >= total_steps:
                status = "completed"
                completion_reason = "Configured step target reached"
                break

            if cumulative_seconds >= total_training_seconds_target:
                status = "completed"
                completion_reason = "Maximum training-time limit reached"
                break

    except KeyboardInterrupt:

        # Fallback for environments where a custom signal handler
        # could not be installed, or a second interrupt was received.
        status = "paused"

        print(
            "\n[Training] Keyboard interrupt received. "
            "Saving the latest consistent training state."
        )

    except Exception:

        # Preserve the last completed optimizer step before
        # propagating an unexpected training error.
        session_seconds = (
            time.perf_counter() - session_start_time
        )

        cumulative_seconds = (
            previous_elapsed_seconds + session_seconds
        )

        if resume_file is not None:

            _save_checkpoint_state(
                model=model,
                save_path=resume_file,
                optimizer=optimizer,
                current_step=current_step,
                best_val_loss=best_val_loss,
                history=history,
                total_training_seconds=cumulative_seconds,
                duration_hours=duration_hours,
                training_config=training_config,
            )

        try:
            _export_training_reports(history, steps_per_epoch)
        except Exception as report_error:
            print(f"[Training History] Report export failed: {report_error}")

        progress.close()

        raise

    finally:

        if signal_handler_installed:
            signal.signal(
                signal.SIGINT,
                previous_sigint_handler,
            )

    # ---------------------------------------------------------
    # 12. Save final resume state
    # ---------------------------------------------------------

    session_seconds = (
        time.perf_counter() - session_start_time
    )

    total_training_seconds = (
        previous_elapsed_seconds + session_seconds
    )

    if resume_file is not None:

        _save_checkpoint_state(
            model=model,
            save_path=resume_file,
            optimizer=optimizer,
            current_step=current_step,
            best_val_loss=best_val_loss,
            history=history,
            total_training_seconds=total_training_seconds,
            duration_hours=duration_hours,
            training_config=training_config,
        )

        print(
            f"\n[Checkpoint] Latest training state saved: "
            f"{resume_file}"
        )

    # Export complete history on pause and normal completion.
    try:
        _export_training_reports(history, steps_per_epoch)
        print(f"[Training History] CSV saved: {TRAINING_HISTORY_CSV}")
        print(f"[Training History] Loss graph: {TRAINING_LOSS_PLOT}")
        print(f"[Training History] Perplexity graph: {TRAINING_PERPLEXITY_PLOT}")
    except Exception as report_error:
        print(f"[Training History] Report export failed: {report_error}")

    # ---------------------------------------------------------
    # 13. Final progress update
    # ---------------------------------------------------------

    # Refresh the dashboard with the last completed step and metrics.
    final_display_steps = min(current_step, total_steps)

    tokens_per_second = (
        tokens_per_step
        * current_step
        / max(total_training_seconds, 1e-6)
    )

    final_epoch = (
        (current_step - 1) // steps_per_epoch + 1
        if current_step > 0
        else 1
    )

    progress.update_pretraining(
        elapsed_seconds=final_display_steps,
        total_seconds=total_steps,
        step=current_step,
        epoch=min(final_epoch, epochs),
        total_epochs=epochs,
        step_loss=last_step_loss,
        eval_train_loss=latest_eval_train_loss,
        eval_val_loss=latest_eval_val_loss,
        perplexity=latest_perplexity,
        learning_rate=optimizer.param_groups[0]["lr"],
        tokens_per_second=tokens_per_second,
        device=str(target_device),
        status=(
            completion_reason
            if status == "completed"
            else "Paused - Checkpoint Saved"
        ),
    )

    if status == "completed":
        progress.finish(status=completion_reason)
    else:
        progress.close()

    # ---------------------------------------------------------
    # 14. Display training summary
    # ---------------------------------------------------------

    print("\n" + "=" * 72)
    print(" PRE-TRAINING SESSION SUMMARY ".center(72))
    print("=" * 72)

    print(f"{'Status':<28}: {status.upper()}")
    print(f"{'Completion Reason':<28}: {completion_reason}")
    print(f"{'Completed Steps':<28}: {current_step:,}")
    print(f"{'Best Validation Loss':<28}: {best_val_loss:.6f}")
    print(
        f"{'Latest Batch Loss':<28}: "
        f"{last_step_loss if last_step_loss is not None else 'N/A'}"
    )
    print(
        f"{'Latest Train Loss':<28}: "
        f"{latest_eval_train_loss if latest_eval_train_loss is not None else 'N/A'}"
    )
    print(
        f"{'Latest Validation Loss':<28}: "
        f"{latest_eval_val_loss if latest_eval_val_loss is not None else 'N/A'}"
    )
    print(
        f"{'Latest Validation PPL':<28}: "
        f"{latest_perplexity if latest_perplexity is not None else 'N/A'}"
    )
    print(
        f"{'Session Time':<28}: "
        f"{format_duration(session_seconds)}"
    )
    print(
        f"{'Cumulative Training Time':<28}: "
        f"{format_duration(total_training_seconds)}"
    )
    print(
        f"{'Requested Training Time':<28}: "
        f"{format_duration(total_training_seconds_target)}"
    )

    print("=" * 72)

    if status == "paused":
        print(
            "\n[Resume] Run the same training command again "
            "to continue from the saved checkpoint."
        )

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "optimizer": optimizer,
        "current_step": current_step,
        "session_seconds": session_seconds,
        "total_training_seconds": total_training_seconds,
        "completion_reason": completion_reason,
        "status": status,
    }