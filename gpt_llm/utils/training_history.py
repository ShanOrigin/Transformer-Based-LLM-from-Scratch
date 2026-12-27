"""Persistent CSV export and plotting for GPT pre-training history."""

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional


CSV_FIELDS = (
    "step",
    "epoch",
    "batch_loss",
    "train_loss",
    "validation_loss",
    "perplexity",
    "learning_rate",
    "elapsed_seconds",
)


def save_training_history(
    history: Dict[str, List[float]],
    output_path: str | Path,
    steps_per_epoch: int,
) -> Path:
    """Write one row per completed optimizer step using atomic replacement."""

    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be greater than zero.")

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    batch_losses = history.get("step_train_loss", [])
    learning_rates = history.get("step_learning_rate", [])
    elapsed_values = history.get("step_elapsed_seconds", [])

    eval_steps = history.get("eval_steps", [])
    eval_train = history.get("eval_train_loss", [])
    eval_validation = history.get("eval_val_loss", [])
    eval_perplexity = history.get("eval_perplexity", [])

    evaluation_by_step = {}
    for index, step in enumerate(eval_steps):
        evaluation_by_step[int(step)] = {
            "train_loss": eval_train[index] if index < len(eval_train) else "",
            "validation_loss": (
                eval_validation[index]
                if index < len(eval_validation)
                else ""
            ),
            "perplexity": (
                eval_perplexity[index]
                if index < len(eval_perplexity)
                else ""
            ),
        }

    temporary_file = output_file.with_name(output_file.name + ".tmp")

    try:
        with temporary_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()

            for index, batch_loss in enumerate(batch_losses):
                step = index + 1
                evaluation = evaluation_by_step.get(step, {})

                writer.writerow({
                    "step": step,
                    "epoch": min(
                        ((step - 1) // steps_per_epoch) + 1,
                        max(1, (len(batch_losses) + steps_per_epoch - 1)
                            // steps_per_epoch),
                    ),
                    "batch_loss": batch_loss,
                    "train_loss": evaluation.get("train_loss", ""),
                    "validation_loss": evaluation.get("validation_loss", ""),
                    "perplexity": evaluation.get("perplexity", ""),
                    "learning_rate": (
                        learning_rates[index]
                        if index < len(learning_rates)
                        else ""
                    ),
                    "elapsed_seconds": (
                        elapsed_values[index]
                        if index < len(elapsed_values)
                        else ""
                    ),
                })

        os.replace(temporary_file, output_file)

    finally:
        if temporary_file.exists():
            temporary_file.unlink()

    return output_file


def plot_training_history(
    csv_path: str | Path,
    loss_plot_path: str | Path,
    perplexity_plot_path: str | Path,
) -> tuple[Optional[Path], Optional[Path]]:
    """Generate loss and perplexity PNG plots from the saved CSV history."""

    csv_file = Path(csv_path)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Training history CSV not found: {csv_file}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "[Training History] Matplotlib is not installed. "
            "Install it with: pip install matplotlib"
        )
        return None, None

    steps = []
    train_losses = []
    validation_losses = []
    perplexities = []

    with csv_file.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if not row.get("train_loss") or not row.get("validation_loss"):
                continue

            steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))
            validation_losses.append(float(row["validation_loss"]))

            value = row.get("perplexity", "")
            perplexities.append(float(value) if value else float("nan"))

    if not steps:
        print(
            "[Training History] No evaluation points are available yet. "
            "The CSV has been saved; plots will be generated after evaluation."
        )
        return None, None

    loss_file = Path(loss_plot_path)
    perplexity_file = Path(perplexity_plot_path)
    loss_file.parent.mkdir(parents=True, exist_ok=True)
    perplexity_file.parent.mkdir(parents=True, exist_ok=True)

    # Training and validation loss.
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.plot(steps, train_losses, label="Training Loss", linewidth=2)
    axis.plot(steps, validation_losses, label="Validation Loss", linewidth=2)
    axis.set_title("GPT Pre-Training: Training and Validation Loss")
    axis.set_xlabel("Optimizer Step")
    axis.set_ylabel("Cross-Entropy Loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(loss_file, dpi=160)
    plt.close(figure)

    # Validation perplexity.
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.plot(steps, perplexities, label="Validation Perplexity", linewidth=2)
    axis.set_title("GPT Pre-Training: Validation Perplexity")
    axis.set_xlabel("Optimizer Step")
    axis.set_ylabel("Perplexity")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(perplexity_file, dpi=160)
    plt.close(figure)

    return loss_file, perplexity_file
