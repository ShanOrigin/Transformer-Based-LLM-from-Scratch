
import torch
import torch.nn as nn

from gpt_llm.parameters import (
    D_MODEL,
    INIT_STD,
)


class FeedForward(nn.Module):
    """
    Position-Wise Feed-Forward Network (MLP) for Transformer Blocks.

    Applies two linear transformations with GELU activation:

        FFN(x) = Linear_2(GELU(Linear_1(x)))

    The hidden layer expands the embedding dimension by the
    specified expansion factor and projects it back to d_model.

    Attributes:
        d_model (int): Input and output embedding dimension.
        expansion_factor (int): Hidden dimension expansion multiplier.
        hidden_dim (int): Intermediate feature dimension.
        fc1 (nn.Linear): First linear transformation.
        activation (nn.GELU): Non-linear activation function.
        fc2 (nn.Linear): Second linear transformation.
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        expansion_factor: int = 4,
        init_std: float = INIT_STD,
    ) -> None:
        """
        Initializes the position-wise feed-forward network.

        Args:
            d_model: Input and output embedding dimension.
            expansion_factor: Multiplier for the hidden dimension.
            init_std: Standard deviation for weight initialization.

        Raises:
            ValueError: If any configuration parameter is invalid.
        """
        super().__init__()

        # Validate configuration.
        if d_model <= 0:
            raise ValueError(
                f"d_model must be positive, got {d_model}."
            )

        if expansion_factor <= 0:
            raise ValueError(
                f"expansion_factor must be positive, got {expansion_factor}."
            )

        if init_std <= 0:
            raise ValueError(
                f"init_std must be positive, got {init_std}."
            )

        self.d_model = d_model
        self.expansion_factor = expansion_factor
        self.hidden_dim = d_model * expansion_factor

        # Expand embedding dimension.
        self.fc1 = nn.Linear(
            self.d_model,
            self.hidden_dim,
        )

        # Apply non-linear activation.
        self.activation = nn.GELU()

        # Project hidden features back to model dimension.
        self.fc2 = nn.Linear(
            self.hidden_dim,
            self.d_model,
        )

        # Initialize linear layer weights and biases.
        self._init_weights(init_std)

    def _init_weights(self, std: float) -> None:
        """
        Initializes linear weights using a normal distribution
        and sets biases to zero.
        """

        for layer in (self.fc1, self.fc2):
            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=std,
            )

            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the position-wise feed-forward transformation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model).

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

        # Expand embedding features.
        hidden = self.fc1(x)

        # Apply GELU activation.
        activated = self.activation(hidden)

        # Project back to the original embedding dimension.
        return self.fc2(activated)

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
            f"expansion_factor={self.expansion_factor}, "
            f"hidden_dim={self.hidden_dim}"
        )
