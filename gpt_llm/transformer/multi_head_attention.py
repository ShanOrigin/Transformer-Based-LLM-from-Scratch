
import torch
import torch.nn as nn

from gpt_llm.parameters import (
    D_MODEL,
    CONTEXT_SIZE,
    INIT_STD,
)
from gpt_llm.transformer.self_attention_head import SelfAttentionHead


class MultiHeadAttention(nn.Module):
    """
    Causal Multi-Head Self-Attention Layer.

    Runs multiple independent self-attention heads in parallel.
    Each head operates on a smaller feature dimension.

    The outputs from all heads are concatenated and passed through
    an output projection to mix information across attention heads.

    Attributes:
        d_model (int): Total model embedding dimension.
        num_heads (int): Number of parallel attention heads.
        head_dim (int): Embedding dimension of each attention head.
        heads (nn.ModuleList): Collection of independent attention heads.
        out_proj (nn.Linear): Output projection layer.
    """

    def __init__(
        self,
        num_heads: int,
        d_model: int = D_MODEL,
        context_size: int = CONTEXT_SIZE,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initializes the multi-head attention layer.

        Args:
            num_heads: Number of parallel attention heads.
            d_model: Total model embedding dimension.
            context_size: Maximum supported sequence length.
            init_std: Standard deviation for weight initialization.

        Raises:
            ValueError: If dimensions are invalid or incompatible.
        """
        super().__init__()

        # Validate model dimensions.
        if d_model <= 0:
            raise ValueError(
                f"d_model must be positive, got {d_model}."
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

        if context_size <= 0:
            raise ValueError(
                f"context_size must be positive, got {context_size}."
            )

        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.context_size = context_size

        # Create independent causal self-attention heads.
        self.heads = nn.ModuleList(
            [
                SelfAttentionHead(
                    head_dim=self.head_dim,
                    d_model=self.d_model,
                    context_size=self.context_size,
                    init_std=init_std,
                )
                for _ in range(self.num_heads)
            ]
        )

        # Combine information from all attention heads.
        self.out_proj = nn.Linear(
            self.d_model,
            self.d_model,
            bias=False,
        )

        nn.init.normal_(
            self.out_proj.weight,
            mean=0.0,
            std=init_std,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies causal multi-head self-attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            Tensor of shape (batch_size, seq_len, d_model).
        """

        # Validate input tensor.
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D tensor, got {x.ndim}D."
            )

        if not x.is_floating_point():
            raise TypeError("Input tensor must have a floating-point dtype.")

        batch_size, seq_len, embedding_dim = x.shape

        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if embedding_dim != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"got {embedding_dim}."
            )

        if seq_len > self.context_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds "
                f"context size ({self.context_size})."
            )

        # Apply each attention head independently.
        head_outputs = [
            head(x)
            for head in self.heads
        ]

        # Concatenate head outputs along the embedding dimension.
        # Shape: (batch_size, seq_len, d_model)
        concatenated = torch.cat(head_outputs, dim=-1)

        # Mix information across all attention heads.
        # Shape: (batch_size, seq_len, d_model)
        return self.out_proj(concatenated)

    @property
    def num_parameters(self) -> int:
        """Returns the total number of trainable parameters."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        
    def extra_repr(self) -> str:
        """Returns additional module configuration information."""
        return (
            f"d_model={self.d_model}, "
            f"num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, "
            f"context_size={self.context_size}"
        )
