
import torch
import torch.nn as nn

from gpt_llm.parameters import CONTEXT_SIZE, D_MODEL, INIT_STD


class PositionalEmbedding(nn.Module):
    """
    Learnable absolute positional embedding layer.

    Creates a positional lookup table and adds positional information
    to token embeddings.

    The table has the shape:

        (context_size, d_model)

    Configuration defaults are imported from parameters.py.
    """

    def __init__(
        self,
        context_size: int = CONTEXT_SIZE,
        d_model: int = D_MODEL,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initialize the positional embedding table.

        Args:
            context_size: Maximum supported sequence length.
            d_model: Embedding dimension.
            init_std: Standard deviation for weight initialization.

        Raises:
            ValueError: If any configuration value is invalid.
        """
        super().__init__()

        if context_size <= 0:
            raise ValueError(
                f"context_size must be positive, got {context_size}."
            )

        if d_model <= 0:
            raise ValueError(
                f"d_model must be positive, got {d_model}."
            )

        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )

        self.context_size = context_size
        self.d_model = d_model

        # Create learnable positional embedding lookup table.
        self.table = nn.Embedding(
            num_embeddings=self.context_size,
            embedding_dim=self.d_model,
        )

        self._init_weights(init_std)

    def _init_weights(self, std: float) -> None:
        """
        Initialize positional embedding weights using a normal distribution.

        Distribution:
            N(0, std^2)
        """
        nn.init.normal_(
            self.table.weight,
            mean=0.0,
            std=std,
        )

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Add positional information to token embeddings.

        Args:
            token_embeddings:
                Floating-point tensor of shape (batch_size, seq_len, d_model).

        Returns:
            Position-aware embeddings with the same shape as the input.

        Raises:
            TypeError: If the input is not a floating-point tensor.
            ValueError: If the input dimensions or sequence length are invalid.
        """

        if not torch.is_floating_point(token_embeddings):
            raise TypeError(
                "token_embeddings must be a floating-point tensor, "
                f"got {token_embeddings.dtype}."
            )

        if token_embeddings.ndim != 3:
            raise ValueError(
                "Expected input shape (batch_size, seq_len, d_model), "
                f"got {tuple(token_embeddings.shape)}."
            )

        _, seq_len, emb_dim = token_embeddings.shape

        if emb_dim != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"got {emb_dim}."
            )

        if seq_len > self.context_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"context_size {self.context_size}."
            )

        # Generate position indices on the same device as the input.
        positions = torch.arange(
            seq_len,
            dtype=torch.long,
            device=token_embeddings.device,
        )

        # Retrieve positional vectors: (seq_len, d_model).
        position_embeddings = self.table(positions)

        # Add positional information through broadcasting.
        return token_embeddings + position_embeddings

    @property
    def weight(self) -> nn.Parameter:
        """Return the underlying positional embedding matrix."""
        return self.table.weight

    @property
    def num_parameters(self) -> int:
        """Return the number of learnable positional embedding parameters."""
        return self.table.weight.numel()

    def extra_repr(self) -> str:
        """Return configuration information when printing the module."""
        return (
            f"context_size={self.context_size}, "
            f"d_model={self.d_model}"
        )
