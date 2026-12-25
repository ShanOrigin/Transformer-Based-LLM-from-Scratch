
import torch
import torch.nn as nn

from gpt_llm.parameters import (
    D_MODEL,
    NUM_HEADS,
    CONTEXT_SIZE,
    EXPANSION_FACTOR,
    DROPOUT,
    INIT_STD,
)

from gpt_llm.transformer.feed_forward import FeedForward
from gpt_llm.transformer.multi_head_attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    """
    Pre-Norm Decoder-Only Transformer Block.

    Combines Layer Normalization, Causal Multi-Head Self-Attention,
    Position-Wise Feed-Forward Network, Dropout, and Residual Connections.

    Architecture:

        x = x + Dropout(MultiHeadAttention(LayerNorm1(x)))
        x = x + Dropout(FeedForward(LayerNorm2(x)))

    Preserves the input tensor shape:

        (batch_size, seq_len, d_model)

    Attributes:
        d_model (int): Model embedding dimension.
        num_heads (int): Number of attention heads.
        context_size (int): Maximum supported sequence length.
        expansion_factor (int): Feed-forward hidden dimension multiplier.
        dropout_rate (float): Dropout probability.
        ln1 (nn.LayerNorm): Attention input normalization.
        attention (MultiHeadAttention): Causal multi-head attention.
        ln2 (nn.LayerNorm): Feed-forward input normalization.
        ffn (FeedForward): Position-wise feed-forward network.
        dropout (nn.Dropout): Residual branch dropout.
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        num_heads: int = NUM_HEADS,
        context_size: int = CONTEXT_SIZE,
        expansion_factor: int = EXPANSION_FACTOR,
        dropout: float = DROPOUT,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initializes the Transformer block.

        Args:
            d_model: Model embedding dimension.
            num_heads: Number of parallel attention heads.
            context_size: Maximum supported sequence length.
            expansion_factor: Feed-forward hidden dimension multiplier.
            dropout: Dropout probability.
            init_std: Weight initialization standard deviation.

        Raises:
            ValueError: If any configuration parameter is invalid.
        """
        super().__init__()

        # Validate model configuration.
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

        if expansion_factor <= 0:
            raise ValueError(
                f"expansion_factor must be positive, got {expansion_factor}."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in the range [0, 1), got {dropout}."
            )

        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.context_size = context_size
        self.expansion_factor = expansion_factor
        self.dropout_rate = dropout

        # Sub-layer 1: Pre-Norm Causal Multi-Head Self-Attention.
        self.ln1 = nn.LayerNorm(self.d_model)

        self.attention = MultiHeadAttention(
            num_heads=self.num_heads,
            d_model=self.d_model,
            context_size=self.context_size,
            init_std=init_std,
        )

        # Sub-layer 2: Pre-Norm Position-Wise Feed-Forward Network.
        self.ln2 = nn.LayerNorm(self.d_model)

        self.ffn = FeedForward(
            d_model=self.d_model,
            expansion_factor=self.expansion_factor,
            init_std=init_std,
        )

        # Dropout applied to both residual branches.
        self.dropout = nn.Dropout(p=self.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the Transformer block to input embeddings.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            Contextualized tensor with the same input shape.

        Raises:
            TypeError: If input is not a floating-point tensor.
            ValueError: If input dimensions are invalid.
        """

        # Validate input tensor.
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if not x.is_floating_point():
            raise TypeError(
                f"Expected floating-point tensor, got {x.dtype}."
            )

        if x.ndim != 3:
            raise ValueError(
                f"Expected a 3D tensor (batch_size, seq_len, d_model), "
                f"got shape {tuple(x.shape)}."
            )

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

        # Sub-layer 1:
        # Normalize -> Causal Multi-Head Attention -> Dropout -> Residual.
        attention_input = self.ln1(x)
        attention_output = self.attention(attention_input)
        x = x + self.dropout(attention_output)

        # Sub-layer 2:
        # Normalize -> Feed-Forward -> Dropout -> Residual.
        ffn_input = self.ln2(x)
        ffn_output = self.ffn(ffn_input)
        x = x + self.dropout(ffn_output)

        return x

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
            f"context_size={self.context_size}, "
            f"expansion_factor={self.expansion_factor}, "
            f"dropout={self.dropout_rate}"
        )


if __name__ == "__main__":

    # Initialize using centralized model parameters.
    block = TransformerBlock()

    print("\nTransformer Block")
    print("=" * 60)
    print(block)

    print(f"\nTotal Parameters: {block.num_parameters:,}")

    # Generate sample input embeddings.
    batch_size = 2
    seq_len = 16

    sample_embeddings = torch.randn(
        batch_size,
        seq_len,
        D_MODEL,
        dtype=torch.float32,
    )

    # Forward pass.
    block.eval()

    with torch.no_grad():
        output = block(sample_embeddings)

    print("\nForward Pass Verification")
    print("=" * 60)
    print(f"Input Shape  : {tuple(sample_embeddings.shape)}")
    print(f"Output Shape : {tuple(output.shape)}")
    print(f"Output Dtype : {output.dtype}")
    print(f"Output Device: {output.device}")

    assert output.shape == sample_embeddings.shape

    print("\nTransformer Block Verification: PASSED")
