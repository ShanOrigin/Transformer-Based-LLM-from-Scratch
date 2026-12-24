
import torch
import torch.nn as nn

from gpt_llm.parameters import VOCAB_SIZE, D_MODEL, INIT_STD


class EmbeddingTable(nn.Module):
    """
    Learnable token embedding table.

    Converts token IDs into dense vector representations.

    Input:
        (batch_size, sequence_length)

    Output:
        (batch_size, sequence_length, d_model)

    The embedding matrix can also be shared with the language-model
    output projection when TIE_WEIGHTS is enabled.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = D_MODEL,
        init_std: float = INIT_STD,
    ) -> None:
        super().__init__()

        # Validate configuration.
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if init_std <= 0:
            raise ValueError("init_std must be positive.")

        self.vocab_size = vocab_size
        self.d_model = d_model

        # Learnable token embedding matrix.
        # Shape: (vocab_size, d_model)
        self.table = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
        )

        self._init_weights(init_std)

    def _init_weights(self, std: float) -> None:
        """
        Initialize embeddings using a zero-mean normal distribution.
        """

        nn.init.normal_(
            self.table.weight,
            mean=0.0,
            std=std,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert token IDs into dense embedding vectors.

        Args:
            token_ids:
                Integer tensor of shape (batch_size, sequence_length).

        Returns:
            Tensor of shape (batch_size, sequence_length, d_model).
        """

        # Validate input dimensions.
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D token IDs, got shape {tuple(token_ids.shape)}."
            )

        # Validate integer data type.
        if token_ids.dtype not in (
            torch.int64,
            torch.int32,
            torch.int16,
            torch.uint8,
        ):
            raise TypeError(
                f"Expected integer token IDs, got {token_ids.dtype}."
            )

        # Embedding lookup requires torch.long indices.
        if token_ids.dtype != torch.long:
            token_ids = token_ids.to(torch.long)

        # Perform embedding lookup.
        return self.table(token_ids)

    @property
    def weight(self) -> nn.Parameter:
        """
        Exposes the underlying embedding weights.

        Useful for weight tying with the language-model output head.
        """

        return self.table.weight

    @property
    def num_parameters(self) -> int:
        """Returns the number of learnable embedding parameters."""

        return self.vocab_size * self.d_model

    def extra_repr(self) -> str:
        """Returns embedding configuration."""

        return (
            f"vocab_size={self.vocab_size}, "
            f"d_model={self.d_model}"
        )
