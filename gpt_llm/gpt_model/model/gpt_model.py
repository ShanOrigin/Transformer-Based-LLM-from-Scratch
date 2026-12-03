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
    DROPOUT,
    EXPANSION_FACTOR,
    INIT_STD,
    NUM_HEADS,
    NUM_LAYERS,
    SFT_IGNORE_INDEX,
    TIE_WEIGHTS,
    VOCAB_SIZE,
)
from gpt_llm.transformer.transformer_block import TransformerBlock


class GPTModel(nn.Module):
    """
    Complete Decoder-Only Generative Pre-trained Transformer (GPT) Architecture.

    Assembles all neural network layers in sequence:
    1. `EmbeddingTable`: Converts integer token IDs into dense vectors.
    2. `PositionalEmbedding`: Adds learned absolute positional embeddings.
    3. `emb_dropout`: Regularizes combined token + positional embeddings.
    4. `blocks`: Stack of `num_layers` identical `TransformerBlock` decoders.
    5. `final_norm`: Final `nn.LayerNorm` stabilizing pre-head activations.
    6. `lm_head`: Linear projection mapping `d_model` -> `vocab_size` logits
       (optionally weight-tied with `token_embedding.table`).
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
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        if init_std <= 0:
            raise ValueError(f"init_std must be positive, got {init_std}.")

        self.vocab_size: int = vocab_size
        self.d_model: int = d_model
        self.context_size: int = context_size
        self.num_heads: int = num_heads
        self.num_layers: int = num_layers
        self.expansion_factor: int = expansion_factor
        self.dropout: float = dropout
        self.tie_weights: bool = tie_weights

        # Step 1: Token & Positional Embedding Layers + Embedding Dropout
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
        self.emb_dropout: nn.Dropout = nn.Dropout(p=dropout)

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

        if self.tie_weights:
            # Share embedding lookup weights and output projection weights (~2.1M params saved)
            self.lm_head.weight = self.token_embedding.table.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=init_std)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = SFT_IGNORE_INDEX,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Executes a forward pass through the GPT stack.
        Supports `ignore_index` (default `-100`) so both pre-training and masked
        SFT conversation loss work through the same forward pass.
        """
        x: torch.Tensor = self.token_embedding(token_ids)
        x = self.positional_embedding(x)
        x = self.emb_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        logits: torch.Tensor = self.lm_head(x)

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
                ignore_index=ignore_index,
            )

        return logits, loss

    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        stop_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively generates up to `max_new_tokens` tokens following `prompt_ids`."""
        return generate_sequence(
            model=self,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            context_size=self.context_size,
            temperature=temperature,
            top_k=top_k,
            stop_token_id=stop_token_id,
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
            "dropout": self.dropout,
            "tie_weights": self.tie_weights,
        }

    def save(
        self,
        file_path: str | Path,
        optimizer_state: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Saves model configuration, weights, and optional optimizer/training metadata."""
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
        """Reconstructs a `GPTModel` and loads its learned weights from disk."""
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
        """Returns the total number of unique learnable parameters in the GPTModel."""
        return sum(p.numel() for p in self.parameters())

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, d_model={self.d_model}, "
            f"context_size={self.context_size}, num_heads={self.num_heads}, "
            f"num_layers={self.num_layers}, expansion_factor={self.expansion_factor}, "
            f"dropout={self.dropout}, tie_weights={self.tie_weights}"
        )