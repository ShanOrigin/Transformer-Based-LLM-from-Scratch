
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt_llm.parameters import (
    D_MODEL,
    CONTEXT_SIZE,
    INIT_STD,
)


class SelfAttentionHead(nn.Module):
    """
    Single Head of Causal Scaled Dot-Product Self-Attention.

    Projects input embeddings into Query (Q), Key (K), and Value (V)
    representations, calculates attention scores, and aggregates
    contextual information using causal self-attention.

    Future positions are masked automatically using PyTorch's
    optimized scaled_dot_product_attention implementation.

    Input:
        (batch_size, seq_len, d_model)

    Output:
        (batch_size, seq_len, head_dim)

    Attributes:
        d_model: Input embedding dimension.
        head_dim: Dimension of Query, Key, and Value vectors.
        context_size: Maximum supported sequence length.
        scale: Attention scaling factor.
    """

    def __init__(
        self,
        head_dim: int,
        d_model: int = D_MODEL,
        context_size: int = CONTEXT_SIZE,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initialize a single causal self-attention head.

        Args:
            head_dim: Dimension of the attention head.
            d_model: Input embedding dimension.
            context_size: Maximum supported sequence length.
            init_std: Standard deviation for weight initialization.

        Raises:
            ValueError: If any dimension or initialization value is invalid.
        """

        super().__init__()

        # ---------------------------------------------------------
        # 1. Validate configuration
        # ---------------------------------------------------------

        if d_model <= 0:
            raise ValueError(
                f"d_model must be positive, got {d_model}."
            )

        if head_dim <= 0:
            raise ValueError(
                f"head_dim must be positive, got {head_dim}."
            )

        if context_size <= 0:
            raise ValueError(
                f"context_size must be positive, got {context_size}."
            )

        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )

        # ---------------------------------------------------------
        # 2. Store configuration
        # ---------------------------------------------------------

        self.d_model = d_model
        self.head_dim = head_dim
        self.context_size = context_size

        # Scale stabilizes dot-product attention scores.
        self.scale = head_dim ** -0.5

        # ---------------------------------------------------------
        # 3. Query, Key and Value projections
        # ---------------------------------------------------------

        # Input:  (B, S, D_MODEL)
        # Output: (B, S, HEAD_DIM)

        self.query_proj = nn.Linear(
            in_features=d_model,
            out_features=head_dim,
            bias=False,
        )

        self.key_proj = nn.Linear(
            in_features=d_model,
            out_features=head_dim,
            bias=False,
        )

        self.value_proj = nn.Linear(
            in_features=d_model,
            out_features=head_dim,
            bias=False,
        )

        # ---------------------------------------------------------
        # 4. Initialize projection weights
        # ---------------------------------------------------------

        self._init_weights(std=init_std)

    # =============================================================
    # WEIGHT INITIALIZATION
    # =============================================================

    def _init_weights(self, std: float) -> None:
        """
        Initialize Query, Key and Value projection weights.

        Uses a normal distribution N(0, std^2).
        """

        nn.init.normal_(
            self.query_proj.weight,
            mean=0.0,
            std=std,
        )

        nn.init.normal_(
            self.key_proj.weight,
            mean=0.0,
            std=std,
        )

        nn.init.normal_(
            self.value_proj.weight,
            mean=0.0,
            std=std,
        )

    # =============================================================
    # FORWARD PASS
    # =============================================================

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute causal scaled dot-product self-attention.

        Args:
            x: Input tensor with shape
               (batch_size, seq_len, d_model).

        Returns:
            Contextualized tensor with shape
            (batch_size, seq_len, head_dim).

        Raises:
            TypeError: If input is not a floating-point tensor.
            ValueError: If input dimensions or sequence length are invalid.
        """

        # ---------------------------------------------------------
        # 1. Validate input tensor
        # ---------------------------------------------------------

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if not torch.is_floating_point(x):
            raise TypeError(
                f"Expected floating-point tensor, got {x.dtype}."
            )

        if x.ndim != 3:
            raise ValueError(
                "Expected input shape (batch_size, seq_len, d_model), "
                f"got {tuple(x.shape)}."
            )

        batch_size, seq_len, emb_dim = x.shape

        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if emb_dim != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"got {emb_dim}."
            )

        if seq_len > self.context_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds "
                f"context size ({self.context_size})."
            )

        # ---------------------------------------------------------
        # 2. Generate Query, Key and Value representations
        # ---------------------------------------------------------

        # Q: (B, S, HEAD_DIM)
        queries = self.query_proj(x)

        # K: (B, S, HEAD_DIM)
        keys = self.key_proj(x)

        # V: (B, S, HEAD_DIM)
        values = self.value_proj(x)

        # ---------------------------------------------------------
        # 3. Compute causal scaled dot-product attention
        # ---------------------------------------------------------

        # PyTorch internally performs:
        #
        # Attention(Q, K, V) =
        #     Softmax((Q @ K.T) / sqrt(HEAD_DIM) + Mask) @ V
        #
        # is_causal=True prevents each position from attending
        # to future positions.
        #
        # dropout_p=0.0 keeps dropout disabled in this attention head.
        #
        # Output: (B, S, HEAD_DIM)

        head_output = F.scaled_dot_product_attention(
            query=queries,
            key=keys,
            value=values,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )

        return head_output

    # =============================================================
    # MODEL INFORMATION
    # =============================================================

    @property
    def num_parameters(self) -> int:
        """
        Return the total number of learnable parameters.

        Includes Query, Key and Value projection weights.
        """

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def extra_repr(self) -> str:
        """Return configuration information for module representation."""

        return (
            f"d_model={self.d_model}, "
            f"head_dim={self.head_dim}, "
            f"context_size={self.context_size}, "
            f"scale={self.scale:.4f}"
        )
