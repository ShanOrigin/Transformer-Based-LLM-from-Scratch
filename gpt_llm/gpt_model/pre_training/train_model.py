from pathlib import Path
from typing import Any, Dict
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
from gpt_llm.gpt_model.pre_training.trainer import train_model
from gpt_llm.parameters import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    D_MODEL,
    EPOCHS,
    EVAL_BATCHES,
    EVAL_INTERVAL,
    EXPANSION_FACTOR,
    INIT_STD,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    NUM_HEADS,
    NUM_LAYERS,
    PROGRESS_INTERVAL,
    RANDOM_SEED,
    STEPS_PER_EPOCH,
    TRAIN_SPLIT,
    VOCAB_SIZE,
    WEIGHT_DECAY,
)


def main() -> None:
    """
    Initializes `GPTModel` from `parameters.py`, runs full pre-training using the
    cached tokenized corpus and paths defined in `config.py`, and saves the
    final trained checkpoint to disk.
    """
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Instantiate GPTModel with all architectural hyperparameters from parameters.py
    model = GPTModel(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        context_size=CONTEXT_SIZE,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        expansion_factor=EXPANSION_FACTOR,
        init_std=INIT_STD,
    )

    # 2. Run pre-training using paths from config.py and hyperparameters from parameters.py
    training_result: Dict[str, Any] = train_model(
        model=model,
        corpus_file=CORPUS_PATH,
        vocab_file=VOCAB_PATH,
        merges_file=MERGES_PATH,
        token_cache_file=CORPUS_TOKENS_CACHED_PATH,
        checkpoint_save_path=BEST_CHECKPOINT_FILE,
        epochs=EPOCHS,
        steps_per_epoch=STEPS_PER_EPOCH,
        batch_size=BATCH_SIZE,
        context_size=CONTEXT_SIZE,
        train_split=TRAIN_SPLIT,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        eval_interval=EVAL_INTERVAL,
        eval_batches=EVAL_BATCHES,
        progress_interval=PROGRESS_INTERVAL,
        seed=RANDOM_SEED,
        device=device,
    )

    # 3. Save final end-of-training checkpoint alongside optimizer & loss history
    optimizer = training_result["optimizer"]
    saved_final: Path = model.save(
        file_path=FINAL_CHECKPOINT_FILE,
        optimizer_state=optimizer.state_dict(),
        metadata={
            "training_history": training_result["history"],
            "best_val_loss": training_result["best_val_loss"],
        },
    )

    print(f"Best Checkpoint Saved : {BEST_CHECKPOINT_FILE}")
    print(f"Final Checkpoint Saved: {saved_final}")


if __name__ == "__main__":
    main()


# python -m gpt_llm.gpt_model.pre_training.train_model

