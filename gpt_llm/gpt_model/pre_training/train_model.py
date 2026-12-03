from pathlib import Path
from typing import Any, Dict, Optional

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


def run_pretraining(
    corpus_file: str | Path = CORPUS_PATH,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    token_cache_file: str | Path = CORPUS_TOKENS_CACHED_PATH,
    best_checkpoint_out: str | Path = BEST_CHECKPOINT_FILE,
    final_checkpoint_out: str | Path = FINAL_CHECKPOINT_FILE,
    resume_checkpoint_out: str | Path = RESUME_CHECKPOINT_FILE,
    resume: bool = True,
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
    chunk_mb: float = 25.0,
    seed: int = RANDOM_SEED,
    device: Optional[str] = None,
) -> Path:
    """
    Instantiates `GPTModel` from `parameters.py`, runs pre-training with
    automatic pause/resume support and cumulative time tracking, and saves
    best, resume, and final model checkpoints.
    """
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # 1. Instantiate GPTModel with v2 architectural hyperparameters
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

    # 2. Execute pre-training loop with pause/resume & cumulative time tracking
    training_result: Dict[str, Any] = train_model(
        model=model,
        corpus_file=corpus_file,
        vocab_file=vocab_file,
        merges_file=merges_file,
        token_cache_file=token_cache_file,
        checkpoint_save_path=best_checkpoint_out,
        resume_checkpoint_path=resume_checkpoint_out,
        resume=resume,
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
        chunk_mb=chunk_mb,
        seed=seed,
        device=target_device,
    )

    total_steps: int = epochs * steps_per_epoch
    current_step: int = int(training_result["current_step"])
    total_seconds: float = float(training_result["total_training_seconds"])
    session_seconds: float = float(training_result["session_seconds"])

    print(f"Session Time          : {format_duration(session_seconds)}")
    print(f"Total Training Time   : {format_duration(total_seconds)}")

    # 3. Save final checkpoint only when all scheduled steps are completed
    if current_step >= total_steps:
        optimizer = training_result["optimizer"]
        saved_final: Path = model.save(
            file_path=final_checkpoint_out,
            optimizer_state=optimizer.state_dict(),
            metadata={
                "current_step": current_step,
                "training_history": training_result["history"],
                "best_val_loss": training_result["best_val_loss"],
                "total_training_seconds": total_seconds,
            },
        )
        print(f"Best Checkpoint Saved : {best_checkpoint_out}")
        print(f"Final Checkpoint Saved: {saved_final}")
        return saved_final

    return Path(resume_checkpoint_out)


if __name__ == "__main__":
    run_pretraining()

# Run from project root:
# python -m gpt_llm.gpt_model.pre_training.train_model