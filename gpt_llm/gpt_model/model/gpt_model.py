from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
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
    CONTEXT_SIZE,
    D_MODEL,
    EXPANSION_FACTOR,
    INIT_STD,
    NUM_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
)
from gpt_llm.transformer.transformer_block import TransformerBlock


class GPTModel(nn.Module):
    """
    Complete Decoder-Only Generative Pre-trained Transformer (GPT) Architecture.

    Assembles all neural network layers in sequence:
        1. `EmbeddingTable`: Converts integer token IDs into dense vectors.
        2. `PositionalEmbedding`: Adds learned absolute positional embeddings.
        3. `blocks`: Stack of `num_layers` identical `TransformerBlock` decoders.
        4. `final_norm`: Final `nn.LayerNorm` stabilizing pre-head activations.
        5. `lm_head`: Linear projection mapping `d_model` -> `vocab_size` logits.

    Delegates autoregressive generation to `generation.generate_sequence` and
    checkpoint serialization to `checkpoints.save_model_checkpoint` /
    `checkpoints.load_model_checkpoint`.

    Attributes:
        vocab_size (int): Tokenizer vocabulary size.
        d_model (int): Embedding dimensionality per token.
        context_size (int): Maximum sequence length (block_size).
        num_heads (int): Number of parallel attention heads per Transformer block.
        num_layers (int): Number of stacked Transformer blocks.
        expansion_factor (int): Feed-forward hidden dimension expansion factor.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = D_MODEL,
        context_size: int = CONTEXT_SIZE,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        expansion_factor: int = EXPANSION_FACTOR,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initializes the GPTModel layers and default weights.

        Args:
            vocab_size (int): Size of token vocabulary. Defaults to `VOCAB_SIZE`.
            d_model (int): Embedding vector width per token. Defaults to `D_MODEL`.
            context_size (int): Maximum context window length. Defaults to `CONTEXT_SIZE`.
            num_heads (int): Parallel attention heads per block. Defaults to `NUM_HEADS`.
            num_layers (int): Stacked Transformer blocks. Defaults to `NUM_LAYERS`.
            expansion_factor (int): MLP expansion multiplier. Defaults to `EXPANSION_FACTOR`.
            init_std (float): Gaussian initialization std dev. Defaults to `INIT_STD`.

        Raises:
            ValueError: If any architectural dimension is <= 0.
        """
        super().__init__()

        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}.")
        if context_size <= 0:
            raise ValueError(f"context_size must be positive, got {context_size}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}.")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        if expansion_factor <= 0:
            raise ValueError(f"expansion_factor must be positive, got {expansion_factor}.")
        if init_std <= 0:
            raise ValueError(f"init_std must be positive, got {init_std}.")

        self.vocab_size: int = vocab_size
        self.d_model: int = d_model
        self.context_size: int = context_size
        self.num_heads: int = num_heads
        self.num_layers: int = num_layers
        self.expansion_factor: int = expansion_factor

        # Step 1: Token & Positional Embedding Layers
        self.token_embedding: EmbeddingTable = EmbeddingTable(
            vocab_size=vocab_size,
            d_model=d_model,
            init_std=init_std,
        )
        self.positional_embedding: PositionalEmbedding = PositionalEmbedding(
            context_size=context_size,
            d_model=d_model,
            init_std=init_std,
        )

        # Step 2: Stack of `num_layers` Transformer Decoder Blocks
        block_list: List[TransformerBlock] = []
        for _ in range(num_layers):
            block_list.append(
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    context_size=context_size,
                    expansion_factor=expansion_factor,
                    init_std=init_std,
                )
            )
        self.blocks: nn.ModuleList = nn.ModuleList(block_list)

        # Step 3: Final LayerNorm & Language Model Projection Head
        self.final_norm: nn.LayerNorm = nn.LayerNorm(d_model)
        self.lm_head: nn.Linear = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=init_std)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Executes a forward pass through the GPT stack.

        - When `targets` is `None` (inference): returns `(logits, None)`.
        - When `targets` is provided (training/eval): computes Causal Language
          Modeling Cross-Entropy loss and returns `(logits, loss)`.

        Args:
            token_ids (torch.Tensor): 2D integer tensor of shape `(batch_size, seq_len)`.
            targets (Optional[torch.Tensor]): Optional 2D shifted target IDs of shape
                                              `(batch_size, seq_len)`.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]:
                - logits: Vocabulary prediction scores of shape `(batch_size, seq_len, vocab_size)`.
                - loss: Scalar Cross-Entropy loss if `targets` is provided, else `None`.
        """
        # 1. Embed token IDs and inject positional vectors -> (B, T, d_model)
        x: torch.Tensor = self.token_embedding(token_ids)
        x = self.positional_embedding(x)

        # 2. Pass sequentially through all stacked Transformer blocks
        for block in self.blocks:
            x = block(x)

        # 3. Final normalization and projection to vocabulary logits -> (B, T, vocab_size)
        x = self.final_norm(x)
        logits: torch.Tensor = self.lm_head(x)

        # 4. Compute Cross-Entropy loss when target next-token IDs are supplied
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match "
                    f"token_ids shape {tuple(token_ids.shape)}."
                )
            batch_size, seq_len, vocab_size = logits.shape
            loss = F.cross_entropy(
                logits.view(batch_size * seq_len, vocab_size),
                targets.reshape(batch_size * seq_len).to(torch.long),
            )

        return logits, loss

    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressively generates `max_new_tokens` tokens following `prompt_ids`.

        Args:
            prompt_ids (torch.Tensor): 2D integer tensor of shape `(batch_size, seq_len)`.
            max_new_tokens (int): Number of new tokens to generate.
            temperature (float): Sampling temperature (> 0). Defaults to 1.0.
            top_k (Optional[int]): Optional top-k candidate cutoff.

        Returns:
            torch.Tensor: Extended token sequence of shape `(batch_size, seq_len + max_new_tokens)`.
        """
        return generate_sequence(
            model=self,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            context_size=self.context_size,
            temperature=temperature,
            top_k=top_k,
        )

    def get_config(self) -> Dict[str, Any]:
        """Returns model hyperparameters required to reconstruct this architecture."""
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "context_size": self.context_size,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "expansion_factor": self.expansion_factor,
        }

    def save(
        self,
        file_path: str | Path,
        optimizer_state: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Saves model configuration, learned weights, and optional optimizer/training
        metadata to disk via `checkpoints.save_model_checkpoint`.

        Args:
            file_path (str | Path): Destination `.pt` checkpoint path.
            optimizer_state (Optional[Dict[str, Any]]): Optional optimizer state dict.
            metadata (Optional[Dict[str, Any]]): Optional training history or metrics.

        Returns:
            Path: Resolved path where the checkpoint was saved.
        """
        return save_model_checkpoint(
            file_path=file_path,
            config=self.get_config(),
            state_dict=self.state_dict(),
            optimizer_state=optimizer_state,
            metadata=metadata,
        )

    @classmethod
    def load(
        cls,
        file_path: str | Path,
        device: torch.device | str = "cpu",
    ) -> Tuple["GPTModel", Dict[str, Any]]:
        """
        Reconstructs a `GPTModel` and loads its learned weights from disk.

        Args:
            file_path (str | Path): Path to a saved `.pt` checkpoint file.
            device (torch.device | str): Target device ('cpu' or 'cuda').

        Returns:
            Tuple[GPTModel, Dict[str, Any]]:
                - model: Restored `GPTModel` moved to `device`.
                - artifact: Full checkpoint dictionary (for accessing `optimizer_state`
                            or `metadata` if needed).
        """
        target_device = torch.device(device)
        artifact: Dict[str, Any] = load_model_checkpoint(
            file_path=file_path,
            device=target_device,
        )

        model = cls(**artifact["config"])
        model.load_state_dict(artifact["state_dict"])
        model.to(target_device)

        return model, artifact

    @property
    def num_parameters(self) -> int:
        """Returns the total number of learnable parameters in the GPTModel."""
        return sum(p.numel() for p in self.parameters())

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, d_model={self.d_model}, "
            f"context_size={self.context_size}, num_heads={self.num_heads}, "
            f"num_layers={self.num_layers}"
        )

