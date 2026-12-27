
import argparse
import torch
from gpt_llm.config import (
    BEST_CHECKPOINT_FILE,
    CORPUS_PATH,
    CORPUS_TOKENS_CACHED_PATH,
    FINAL_CHECKPOINT_FILE,
    MERGES_PATH,
    VOCAB_PATH,
)

from gpt_llm.gpt_model.pre_training.train_model import run_pretraining

from gpt_llm.gpt_model.pre_training.trainer import (
    RESUME_CHECKPOINT_FILE,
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
    STEPS_PER_EPOCH,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)

from gpt_llm.config import (
    TRAINING_HISTORY_CSV,
    TRAINING_LOSS_PLOT,
    TRAINING_PERPLEXITY_PLOT,
)

from gpt_llm.utils.training_history import (
    plot_training_history,
)


# ============================================================
# 1. PRE-TRAINING COMMAND HANDLER
# ============================================================

def handle_pretrain(args: argparse.Namespace) -> None:
    """
    Handle GPT model pre-training command.

    Delegates model initialization and training to run_pretraining().

    Supports:
        - Epoch/step-based normal completion.
        - Maximum training-time safety limit.
        - Automatic checkpoint resume.
        - Fresh training sessions.
        - CPU, CUDA, and MPS device selection.
        - Configurable training parameters.
        - Periodic checkpoint saving.
        - Graceful Ctrl+C interruption.
    """

    device = "cpu"
    # Select training device.
    if args.device == "auto":

        if torch.cuda.is_available():
            device = "cuda"

        elif torch.backends.mps.is_available():
            device = "mps"

        else:
            device = "cpu"
    else :
      device = args.device 

    run_pretraining(
        # Dataset and tokenizer paths.
        corpus_file=args.corpus,
        vocab_file=args.vocab,
        merges_file=args.merges,
        token_cache_file=args.cache,

        # Checkpoint paths.
        best_checkpoint_out=args.best_out,
        final_checkpoint_out=args.final_out,
        resume_checkpoint_out=args.resume_path,

        # Resume configuration.
        resume=not args.fresh,

        # Training duration.
        duration_hours=args.hours,

        # Training configuration.
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        context_size=args.context_size,

        # Optimizer and learning-rate configuration.
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,

        # Evaluation and progress configuration.
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        progress_interval=args.progress_interval,
        checkpoint_interval=args.checkpoint_interval,

        # Runtime configuration.
        device=device,
    )


# ============================================================
# 2. TRAINING HISTORY PLOT COMMAND
# ============================================================

def handle_plot_training(args: argparse.Namespace) -> None:
    """Generate training loss and perplexity graphs from saved history."""

    loss_plot, perplexity_plot = plot_training_history(
        csv_path=args.history,
        loss_plot_path=args.loss_out,
        perplexity_plot_path=args.perplexity_out,
    )

    if loss_plot is not None:
        print(f"[Training History] Loss graph: {loss_plot}")

    if perplexity_plot is not None:
        print(
            f"[Training History] Perplexity graph: "
            f"{perplexity_plot}"
        )

# ============================================================
# 3. REGISTER PRE-TRAINING COMMAND
# ============================================================

def register_pretraining_commands(
    subparsers: argparse._SubParsersAction,
) -> None:
    """
    Register the GPT model pre-training command.

    Command:
        python manage.py pre-train
    """

    pt_parser = subparsers.add_parser(
        "pre-train",
        help=(
            "Train the GPT model for a configured number of epochs "
            "with a maximum-time safety limit and automatic resume."
        ),
        description=(
            "Run GPT model pre-training with epoch-based completion, "
            "a maximum-time safety limit, periodic checkpoints, and resume."
        ),
    )

    # --------------------------------------------------------
    # Dataset and tokenizer paths
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--corpus",
        type=str,
        default=str(CORPUS_PATH),
        help="Path to the pre-training text corpus.",
    )

    pt_parser.add_argument(
        "--vocab",
        type=str,
        default=str(VOCAB_PATH),
        help="Path to the tokenizer vocabulary JSON file.",
    )

    pt_parser.add_argument(
        "--merges",
        type=str,
        default=str(MERGES_PATH),
        help="Path to the tokenizer merges JSON file.",
    )

    pt_parser.add_argument(
        "--cache",
        type=str,
        default=str(CORPUS_TOKENS_CACHED_PATH),
        help="Path to the cached tokenized corpus.",
    )

    # --------------------------------------------------------
    # Checkpoint paths
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--best-out",
        type=str,
        default=str(BEST_CHECKPOINT_FILE),
        help="Path for saving the best validation checkpoint.",
    )

    pt_parser.add_argument(
        "--final-out",
        type=str,
        default=str(FINAL_CHECKPOINT_FILE),
        help="Path for saving the final trained model.",
    )

    pt_parser.add_argument(
        "--resume-path",
        type=str,
        default=str(RESUME_CHECKPOINT_FILE),
        help="Path for saving and restoring the latest resume checkpoint.",
    )

    # --------------------------------------------------------
    # Resume configuration
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Start a fresh training session and ignore "
            "the existing resume checkpoint."
        ),
    )

    # --------------------------------------------------------
    # Training duration
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--hours",
        type=float,
        default=1.0,
        help=(
            "Maximum cumulative active training time in hours. "
            "Training normally stops earlier after --epochs * --steps-per-epoch "
            "optimizer steps. Default: 1.0 hour."
        ),
    )

    # --------------------------------------------------------
    # Training configuration
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Number of training epochs before normal completion.",
    )

    pt_parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=STEPS_PER_EPOCH,
        help="Number of optimizer steps in each epoch.",
    )

    pt_parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of training sequences in each batch.",
    )

    pt_parser.add_argument(
        "--context-size",
        type=int,
        default=CONTEXT_SIZE,
        help="Maximum sequence context length.",
    )

    # --------------------------------------------------------
    # Optimizer and learning-rate configuration
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE,
        help="Maximum learning rate.",
    )

    pt_parser.add_argument(
        "--min-lr",
        type=float,
        default=MIN_LEARNING_RATE,
        help="Minimum learning rate after cosine decay.",
    )

    pt_parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=WARMUP_RATIO,
        help="Fraction of total training duration used for warmup.",
    )

    pt_parser.add_argument(
        "--weight-decay",
        type=float,
        default=WEIGHT_DECAY,
        help="AdamW weight decay.",
    )

    pt_parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=MAX_GRAD_NORM,
        help="Maximum gradient norm for gradient clipping.",
    )

    # --------------------------------------------------------
    # Evaluation and progress configuration
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--eval-interval",
        type=int,
        default=EVAL_INTERVAL,
        help="Run loss evaluation after this many optimizer steps.",
    )

    pt_parser.add_argument(
        "--eval-batches",
        type=int,
        default=EVAL_BATCHES,
        help="Number of batches used for each loss evaluation.",
    )

    pt_parser.add_argument(
        "--progress-interval",
        type=int,
        default=PROGRESS_INTERVAL,
        help="Update the progress display after this many steps.",
    )

    pt_parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=PROGRESS_INTERVAL,
        help="Save the resume checkpoint after this many steps.",
    )

    # --------------------------------------------------------
    # Device configuration
    # --------------------------------------------------------

    pt_parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help=(
            "Training device. 'auto' selects the best available "
            "device. Default: auto."
        ),
    )

    # --------------------------------------------------------
    # Register command handler
    # --------------------------------------------------------

    pt_parser.set_defaults(
        func=handle_pretrain,
    )

    # --------------------------------------------------------
    # Training history plotting command
    # --------------------------------------------------------

    plot_parser = subparsers.add_parser(
        "plot-training",
        help="Generate training loss and perplexity graphs.",
        description=(
            "Generate training graphs from the previously "
            "saved pre-training history CSV."
        ),
    )

    plot_parser.add_argument(
        "--history",
        type=str,
        default=str(TRAINING_HISTORY_CSV),
        help="Path to the training history CSV file.",
    )

    plot_parser.add_argument(
        "--loss-out",
        type=str,
        default=str(TRAINING_LOSS_PLOT),
        help="Output path for the training and validation loss graph.",
    )

    plot_parser.add_argument(
        "--perplexity-out",
        type=str,
        default=str(TRAINING_PERPLEXITY_PLOT),
        help="Output path for the validation perplexity graph.",
    )

    plot_parser.set_defaults(
        func=handle_plot_training,
    )

