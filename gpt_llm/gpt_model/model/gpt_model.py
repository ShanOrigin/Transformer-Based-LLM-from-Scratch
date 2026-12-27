
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt_llm.embeddings.embedding_table import EmbeddingTable
from gpt_llm.embeddings.positional_embedding import PositionalEmbedding

from gpt_llm.gpt_model.model.checkpoints import (
    load_model_checkpoint,
    save_model_checkpoint,
)

from gpt_llm.gpt_model.model.generation import generate_sequence

from gpt_llm.parameters import (
    VOCAB_SIZE,
    D_MODEL,
    CONTEXT_SIZE,
    NUM_HEADS,
    NUM_LAYERS,
    EXPANSION_FACTOR,
    DROPOUT,
    INIT_STD,
    TIE_WEIGHTS,
    SFT_IGNORE_INDEX,
)

from gpt_llm.transformer.transformer_block import TransformerBlock


class GPTModel(nn.Module):
    """
    Complete Decoder-Only Generative Pre-trained Transformer (GPT).

    Architecture:

        Token IDs
            |
        Token Embeddings
            |
        Positional Embeddings
            |
        Embedding Dropout
            |
        Transformer Blocks
            |
        Final LayerNorm
            |
        Language Model Head
            |
        Vocabulary Logits

    Supports:
        - Configurable GPT architecture.
        - Causal multi-head self-attention.
        - Position-wise feed-forward networks.
        - Pre-Norm Transformer blocks.
        - Weight tying.
        - Pre-training and supervised fine-tuning loss.
        - Autoregressive text generation.
        - Model checkpoint saving and loading.
        - Training-state metadata for paused-training recovery.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        d_model: Model embedding dimension.
        context_size: Maximum context window.
        num_heads: Number of attention heads.
        num_layers: Number of Transformer blocks.
        expansion_factor: Feed-forward hidden dimension multiplier.
        dropout: Dropout probability.
        tie_weights: Whether token embeddings and LM head share weights.
        init_std: Weight initialization standard deviation.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = D_MODEL,
        context_size: int = CONTEXT_SIZE,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        expansion_factor: int = EXPANSION_FACTOR,
        dropout: float = DROPOUT,
        tie_weights: bool = TIE_WEIGHTS,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initializes the complete GPT architecture.

        All arguments default to centralized parameters from parameters.py.

        Args:
            vocab_size: Number of vocabulary tokens.
            d_model: Embedding dimension.
            context_size: Maximum supported sequence length.
            num_heads: Number of attention heads.
            num_layers: Number of Transformer blocks.
            expansion_factor: Feed-forward expansion multiplier.
            dropout: Dropout probability.
            tie_weights: Whether to share token embedding and LM head weights.
            init_std: Weight initialization standard deviation.

        Raises:
            ValueError: If model configuration is invalid.
        """
        super().__init__()

        # ---------------------------------------------------------
        # 1. Validate model configuration
        # ---------------------------------------------------------

        if vocab_size <= 0:
            raise ValueError(
                f"vocab_size must be positive, got {vocab_size}."
            )

        if d_model <= 0:
            raise ValueError(
                f"d_model must be positive, got {d_model}."
            )

        if context_size <= 0:
            raise ValueError(
                f"context_size must be positive, got {context_size}."
            )

        if num_heads <= 0:
            raise ValueError(
                f"num_heads must be positive, got {num_heads}."
            )

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        if num_layers <= 0:
            raise ValueError(
                f"num_layers must be positive, got {num_layers}."
            )

        if expansion_factor <= 0:
            raise ValueError(
                f"expansion_factor must be positive, got {expansion_factor}."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in [0.0, 1.0), got {dropout}."
            )

        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )

        # ---------------------------------------------------------
        # 2. Store model configuration
        # ---------------------------------------------------------

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_size = context_size

        self.num_heads = num_heads
        self.num_layers = num_layers

        self.expansion_factor = expansion_factor
        self.dropout = dropout

        self.tie_weights = tie_weights
        self.init_std = init_std

        # ---------------------------------------------------------
        # 3. Token and positional embeddings
        # ---------------------------------------------------------

        self.token_embedding = EmbeddingTable(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            init_std=self.init_std,
        )

        self.positional_embedding = PositionalEmbedding(
            context_size=self.context_size,
            d_model=self.d_model,
            init_std=self.init_std,
        )

        self.emb_dropout = nn.Dropout(
            p=self.dropout
        )

        # ---------------------------------------------------------
        # 4. Transformer decoder blocks
        # ---------------------------------------------------------

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    context_size=self.context_size,
                    expansion_factor=self.expansion_factor,
                    dropout=self.dropout,
                    init_std=self.init_std,
                )
                for _ in range(self.num_layers)
            ]
        )

        # ---------------------------------------------------------
        # 5. Final normalization and language model head
        # ---------------------------------------------------------

        self.final_norm = nn.LayerNorm(
            self.d_model
        )

        self.lm_head = nn.Linear(
            self.d_model,
            self.vocab_size,
            bias=False,
        )

        # Optionally share embedding and output projection weights.
        if self.tie_weights:
            self.lm_head.weight = self.token_embedding.table.weight

        else:
            nn.init.normal_(
                self.lm_head.weight,
                mean=0.0,
                std=self.init_std,
            )

    # =============================================================
    # FORWARD PASS
    # =============================================================

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = SFT_IGNORE_INDEX,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Executes a forward pass through the GPT architecture.

        Args:
            token_ids: Input token IDs of shape (batch_size, seq_len).
            targets: Optional target token IDs with the same shape.
            ignore_index: Target value excluded from cross-entropy loss.

        Returns:
            Tuple containing:
                logits: Vocabulary predictions.
                loss: Cross-entropy loss, or None if targets are absent.
        """

        # Validate input token IDs.
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError(
                "token_ids must be a torch.Tensor."
            )

        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D token IDs, got shape {tuple(token_ids.shape)}."
            )

        batch_size, seq_len = token_ids.shape

        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if seq_len > self.context_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds "
                f"context size ({self.context_size})."
            )

        if token_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(
                f"token_ids must contain integer IDs, got {token_ids.dtype}."
            )

        # ---------------------------------------------------------
        # 1. Token and positional embeddings
        # ---------------------------------------------------------

        x = self.token_embedding(token_ids)

        x = self.positional_embedding(x)

        x = self.emb_dropout(x)

        # ---------------------------------------------------------
        # 2. Transformer decoder stack
        # ---------------------------------------------------------

        for block in self.blocks:
            x = block(x)

        # ---------------------------------------------------------
        # 3. Final normalization and vocabulary projection
        # ---------------------------------------------------------

        x = self.final_norm(x)

        logits = self.lm_head(x)

        # ---------------------------------------------------------
        # 4. Optional training loss
        # ---------------------------------------------------------

        loss: Optional[torch.Tensor] = None

        if targets is not None:

            if not isinstance(targets, torch.Tensor):
                raise TypeError(
                    "targets must be a torch.Tensor."
                )

            if targets.shape != token_ids.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match "
                    f"token_ids shape {tuple(token_ids.shape)}."
                )

            if targets.device != logits.device:
                raise ValueError(
                    "targets and model output must be on the same device."
                )

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1).to(torch.long),
                ignore_index=ignore_index,
            )

        return logits, loss

    # =============================================================
    # TEXT GENERATION
    # =============================================================

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.15,
        penalty_window: int = 64,
        stop_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressively generates tokens from the supplied prompt.

        Uses temperature, top-k, top-p, and repetition penalty sampling.
        """

        return generate_sequence(
            model=self,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            context_size=self.context_size,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            penalty_window=penalty_window,
            stop_token_id=stop_token_id,
        )

    # =============================================================
    # MODEL CONFIGURATION
    # =============================================================

    def get_config(self) -> Dict[str, Any]:
        """
        Returns all architecture parameters required to reconstruct
        this model.
        """

        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "context_size": self.context_size,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "expansion_factor": self.expansion_factor,
            "dropout": self.dropout,
            "tie_weights": self.tie_weights,
            "init_std": self.init_std,
        }

    # =============================================================
    # CHECKPOINT SAVING
    # =============================================================

    def save(
        self,
        file_path: str | Path,
        optimizer_state: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        training_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Saves model weights and optional training information.

        Args:
            file_path: Destination checkpoint path.
            optimizer_state: Optimizer state_dict for training recovery.
            metadata: Additional user-defined checkpoint information.
            training_state: Training progress information, such as:
                epoch, global_step, scheduler_state, best_loss.

        Returns:
            Path to the saved checkpoint.

        Notes:
            Call this method at a completed optimizer-step boundary
            when pausing training.
        """

        # Preserve supplied metadata.
        checkpoint_metadata = dict(metadata or {})

        # Store resumable training progress separately.
        if training_state is not None:
            checkpoint_metadata["training_state"] = training_state

        return save_model_checkpoint(
            file_path=file_path,
            config=self.get_config(),
            state_dict=self.state_dict(),
            optimizer_state=optimizer_state,
            metadata=checkpoint_metadata,
        )

    # =============================================================
    # CHECKPOINT LOADING
    # =============================================================

    @classmethod
    def load(
        cls,
        file_path: str | Path,
        device: torch.device | str = "cpu",
    ) -> Tuple["GPTModel", Dict[str, Any]]:
        """
        Loads a model checkpoint and reconstructs its architecture.

        Returns:
            Tuple containing:
                model: Reconstructed GPTModel.
                artifact: Complete checkpoint information, including
                          available optimizer and training metadata.
        """

        target_device = torch.device(device)

        artifact = load_model_checkpoint(
            file_path=file_path,
            device=target_device,
        )

        # Reconstruct model using saved architecture configuration.
        model = cls(
            **artifact["config"]
        )

        # Restore learned model parameters.
        model.load_state_dict(
            artifact["state_dict"]
        )

        model.to(target_device)

        return model, artifact

    # =============================================================
    # PARAMETER INFORMATION
    # =============================================================

    @property
    def num_parameters(self) -> int:
        """
        Returns the total number of unique trainable parameters.

        PyTorch deduplicates shared parameters, including tied weights,
        when iterating through model.parameters().
        """

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def extra_repr(self) -> str:
        """Returns the model architecture configuration."""

        return (
            f"vocab_size={self.vocab_size}, "
            f"d_model={self.d_model}, "
            f"context_size={self.context_size}, "
            f"num_heads={self.num_heads}, "
            f"num_layers={self.num_layers}, "
            f"expansion_factor={self.expansion_factor}, "
            f"dropout={self.dropout}, "
            f"tie_weights={self.tie_weights}"
        )


# =============================================================
# SCRIPT ENTRY POINT
# =============================================================

if __name__ == "__main__":

    print("\nInitializing GPT Model...")
    print("=" * 65)

    model = GPTModel()

    print(model)

    print("\nModel Configuration")
    print("=" * 65)

    for name, value in model.get_config().items():
        print(f"{name:<25}: {value}")

    print(f"\nTotal Parameters       : {model.num_parameters:,}")

    # ---------------------------------------------------------
    # Forward pass verification
    # ---------------------------------------------------------

    batch_size = 2
    seq_len = 16

    sample_token_ids = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(batch_size, seq_len),
        dtype=torch.long,
    )

    sample_targets = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(batch_size, seq_len),
        dtype=torch.long,
    )

    model.eval()

    with torch.no_grad():
        logits, loss = model(
            token_ids=sample_token_ids,
            targets=sample_targets,
        )

    print("\nForward Pass Verification")
    print("=" * 65)

    print(f"Input Shape  : {tuple(sample_token_ids.shape)}")
    print(f"Logits Shape : {tuple(logits.shape)}")
    print(f"Loss         : {loss.item():.6f}")

    assert logits.shape == (
        batch_size,
        seq_len,
        VOCAB_SIZE,
    )

    assert loss is not None

    print("\n[PASS] GPT forward pass completed successfully.")
