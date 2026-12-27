import os
import random

from pathlib import Path
from typing import Optional

import torch

from gpt_llm.config import (
    BEST_CHECKPOINT_FILE,
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    FINAL_CHECKPOINT_FILE,
    MERGES_PATH,
    VOCAB_PATH,
)

from gpt_llm.gpt_model.model.gpt_model import GPTModel

from gpt_llm.gpt_model.pre_training.trainer import (
    RESUME_CHECKPOINT_FILE,
    format_duration,
    train_model,
)

from gpt_llm.parameters import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    D_MODEL,
    DROPOUT,
    EPOCHS,
    EVAL_BATCHES,
    EVAL_INTERVAL,
    EXPANSION_FACTOR,
    INIT_STD,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MIN_LEARNING_RATE,
    NUM_HEADS,
    NUM_LAYERS,
    PROGRESS_INTERVAL,
    RANDOM_SEED,
    STEPS_PER_EPOCH,
    TIE_WEIGHTS,
    TRAIN_SPLIT,
    VOCAB_SIZE,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)


# =============================================================
# 1. RUN GPT PRE-TRAINING
# =============================================================

def run_pretraining(
    corpus_file: str | Path = CORPUS_PATH,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    token_cache_file: str | Path = CORPUS_TOKENS_CACHED_PATH,

    best_checkpoint_out: str | Path = BEST_CHECKPOINT_FILE,
    final_checkpoint_out: str | Path = FINAL_CHECKPOINT_FILE,
    resume_checkpoint_out: str | Path = RESUME_CHECKPOINT_FILE,

    resume: bool = True,

    # Default training duration: one hour.
    duration_hours: float = 1.0,

    epochs: int = EPOCHS,
    steps_per_epoch: int = STEPS_PER_EPOCH,

    batch_size: int = BATCH_SIZE,
    context_size: int = CONTEXT_SIZE,

    learning_rate: float = LEARNING_RATE,
    min_learning_rate: float = MIN_LEARNING_RATE,
    warmup_ratio: float = WARMUP_RATIO,
    weight_decay: float = WEIGHT_DECAY,
    max_grad_norm: float = MAX_GRAD_NORM,

    eval_interval: int = EVAL_INTERVAL,
    eval_batches: int = EVAL_BATCHES,
    progress_interval: int = PROGRESS_INTERVAL,

    checkpoint_interval: int = PROGRESS_INTERVAL,

    chunk_mb: float = 25.0,

    seed: int = RANDOM_SEED,

    device: Optional[str] = None,
) -> Path:
    """
    Initialize GPTModel and execute pre-training.

    Training normally completes after epochs * steps_per_epoch optimizer
    steps. duration_hours is a hard maximum-time safety limit.
    The trainer automatically resumes from the latest checkpoint.

    Args:
        corpus_file: Source corpus file.
        vocab_file: Tokenizer vocabulary file.
        merges_file: Tokenizer merge rules.
        token_cache_file: Encoded corpus cache.
        best_checkpoint_out: Best validation checkpoint destination.
        final_checkpoint_out: Final model checkpoint destination.
        resume_checkpoint_out: Latest resumable training checkpoint.
        resume: Whether to restore a previous training session.
        duration_hours: Maximum cumulative active training time in hours.
        epochs: Number of training epochs.
        steps_per_epoch: Optimizer steps in each epoch.
        batch_size: Number of sequences per batch.
        context_size: Maximum sequence length.
        learning_rate: Peak learning rate.
        min_learning_rate: Minimum learning rate.
        warmup_ratio: Fraction of duration used for warmup.
        weight_decay: AdamW weight decay.
        max_grad_norm: Maximum gradient norm.
        eval_interval: Steps between evaluations.
        eval_batches: Batches used for loss estimation.
        progress_interval: Progress display update frequency.
        checkpoint_interval: Resume checkpoint save frequency.
        chunk_mb: Corpus encoding chunk size.
        seed: Random seed.
        device: Explicit device or automatic selection.

    Returns:
        Path to the final checkpoint when completed, or the resume
        checkpoint when training is paused.
    """

    if duration_hours <= 0:
        raise ValueError(
            "duration_hours must be greater than zero."
        )

    # ---------------------------------------------------------
    # 1. Set initial random seeds
    # ---------------------------------------------------------

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # ---------------------------------------------------------
    # 2. Initialize GPT architecture
    # ---------------------------------------------------------

    model = GPTModel(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        context_size=context_size,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        expansion_factor=EXPANSION_FACTOR,
        dropout=DROPOUT,
        tie_weights=TIE_WEIGHTS,
        init_std=INIT_STD,
    )

    # ---------------------------------------------------------
    # 3. Display model configuration
    # ---------------------------------------------------------

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\n" + "=" * 65)
    print(" GPT MODEL TRAINING CONFIGURATION ".center(65))
    print("=" * 65)

    print(f"{'Vocabulary Size':<25}: {VOCAB_SIZE:,}")
    print(f"{'Model Dimension':<25}: {D_MODEL}")
    print(f"{'Context Size':<25}: {context_size}")
    print(f"{'Attention Heads':<25}: {NUM_HEADS}")
    print(f"{'Transformer Layers':<25}: {NUM_LAYERS}")
    print(f"{'Expansion Factor':<25}: {EXPANSION_FACTOR}")
    print(f"{'Model Parameters':<25}: {parameter_count:,}")
    print(f"{'Batch Size':<25}: {batch_size}")
    print(f"{'Maximum Training Time':<25}: {duration_hours:.2f} hours")
    print(f"{'Training Step Target':<25}: {epochs * steps_per_epoch:,}")
    print(f"{'Learning Rate':<25}: {learning_rate:.8e}")
    print(f"{'Resume Enabled':<25}: {resume}")
    print(f"{'Requested Device':<25}: {device or 'Automatic'}")

    print("=" * 65)

    # ---------------------------------------------------------
    # 4. Execute training
    # ---------------------------------------------------------

    training_result = train_model(
        model=model,

        corpus_file=corpus_file,
        vocab_file=vocab_file,
        merges_file=merges_file,
        token_cache_file=token_cache_file,

        checkpoint_save_path=best_checkpoint_out,
        resume_checkpoint_path=resume_checkpoint_out,

        resume=resume,

        duration_hours=duration_hours,

        epochs=epochs,
        steps_per_epoch=steps_per_epoch,

        batch_size=batch_size,
        context_size=context_size,

        train_split=TRAIN_SPLIT,

        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,

        eval_interval=eval_interval,
        eval_batches=eval_batches,
        progress_interval=progress_interval,

        checkpoint_interval=checkpoint_interval,

        chunk_mb=chunk_mb,

        seed=seed,

        device=device,
    )

    # ---------------------------------------------------------
    # 5. Read training result
    # ---------------------------------------------------------

    current_step = int(
        training_result["current_step"]
    )

    total_training_seconds = float(
        training_result["total_training_seconds"]
    )

    session_seconds = float(
        training_result["session_seconds"]
    )

    training_status = training_result["status"]

    optimizer = training_result["optimizer"]

    history = training_result["history"]

    best_val_loss = float(
        training_result["best_val_loss"]
    )

    print("\n" + "=" * 65)
    print(" TRAINING RESULT ".center(65))
    print("=" * 65)

    print(f"{'Status':<25}: {training_status}")
    print(f"{'Completed Steps':<25}: {current_step:,}")
    print(
        f"{'Session Time':<25}: "
        f"{format_duration(session_seconds)}"
    )
    print(
        f"{'Total Training Time':<25}: "
        f"{format_duration(total_training_seconds)}"
    )
    print(f"{'Best Validation Loss':<25}: {best_val_loss:.6f}")

    # ---------------------------------------------------------
    # 6. Save final model when training is completed
    # ---------------------------------------------------------

    if training_status == "completed":

        final_path = Path(final_checkpoint_out)

        final_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = final_path.with_name(
            final_path.name + ".tmp"
        )

        metadata = {
            "current_step": current_step,
            "best_val_loss": best_val_loss,
            "history": history,
            "total_training_seconds": total_training_seconds,
            "duration_hours": duration_hours,
            "training_status": "completed",
        }

        try:

            model.save(
                file_path=temporary_path,
                optimizer_state=optimizer.state_dict(),
                metadata=metadata,
            )

            # Replace destination only after saving succeeds.
            os.replace(
                temporary_path,
                final_path,
            )

        finally:

            if temporary_path.exists():
                temporary_path.unlink()

        print(
            f"\n[Training] Final model saved: {final_path}"
        )

        print(
            f"[Training] Best checkpoint: {best_checkpoint_out}"
        )

        print(
            f"[Training] Total training time: "
            f"{format_duration(total_training_seconds)}"
        )

        return final_path

    # ---------------------------------------------------------
    # 7. Return resume checkpoint when paused
    # ---------------------------------------------------------

    resume_path = Path(resume_checkpoint_out)

    print(
        f"\n[Training] Training paused safely."
        f"\n[Training] Resume checkpoint: {resume_path}"
    )

    return resume_path


# =============================================================
# 2. SCRIPT ENTRY POINT
# =============================================================

if __name__ == "__main__":
    run_pretraining()


# =============================================================
# 3. USAGE
# =============================================================

# Run training for the default one hour:
# python -m gpt_llm.gpt_model.pre_training.train_model

# Run training for 30 minutes:
# python -c "from gpt_llm.gpt_model.pre_training.train_model import run_pretraining; run_pretraining(duration_hours=0.5)"

# Run training for two hours:
# python -c "from gpt_llm.gpt_model.pre_training.train_model import run_pretraining; run_pretraining(duration_hours=2.0)"

# Start a fresh training session:
# python -c "from gpt_llm.gpt_model.pre_training.train_model import run_pretraining; run_pretraining(resume=False)"

# Resume training automatically:
# python -m gpt_llm.gpt_model.pre_training.train_model

# Run explicitly on CPU:
# python -c "from gpt_llm.gpt_model.pre_training.train_model import run_pretraining; run_pretraining(device='cpu')"

# Run explicitly on CUDA:
# python -c "from gpt_llm.gpt_model.pre_training.train_model import run_pretraining; run_pretraining(device='cuda')"/