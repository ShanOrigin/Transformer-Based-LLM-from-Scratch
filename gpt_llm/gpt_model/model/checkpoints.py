from pathlib import Path
from typing import Any, Dict, Optional
import torch

CHECKPOINT_VERSION = 2


def save_model_checkpoint(
    file_path: str | Path,
    config: Dict[str, Any],
    state_dict: Dict[str, torch.Tensor],
    optimizer_state: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    checkpoint_version: int = CHECKPOINT_VERSION,
) -> Path:
    """
    Serializes the complete GPTModel state to disk in a single `.pt` artifact.

    Stores:
        - `config`: Architectural hyperparameters (`vocab_size`, `d_model`,
          `context_size`, `num_heads`, `num_layers`, `expansion_factor`) so
          the exact model graph can be reconstructed automatically on load.
        - `state_dict`: All learned tensor weights (`EmbeddingTable`,
          `PositionalEmbedding`, all `TransformerBlock` layers, `final_norm`,
          and `lm_head`).
        - `optimizer_state`: Optional AdamW state dict for resuming pre-training.
        - `metadata`: Optional training loss history, best validation loss, or notes.

    Args:
        file_path (str | Path): Destination file path (e.g., 'checkpoints/gpt_v1.pt').
        config (Dict[str, Any]): Model constructor hyperparameters.
        state_dict (Dict[str, torch.Tensor]): Model weights from `model.state_dict()`.
        optimizer_state (Optional[Dict[str, Any]]): Optional optimizer state dict.
        metadata (Optional[Dict[str, Any]]): Optional training history or metrics.

    Returns:
        Path: Resolved path where the checkpoint was saved.
    """
    checkpoint_path = Path(file_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    artifact: Dict[str, Any] = {
        "checkpoint_version": checkpoint_version,
        "config": config,
        "state_dict": state_dict,
        "optimizer_state": optimizer_state,
        "metadata": metadata if metadata is not None else {},
    }

    torch.save(artifact, checkpoint_path)
    return checkpoint_path


def load_model_checkpoint(
    file_path: str | Path,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """
    Loads a saved GPTModel checkpoint artifact from disk onto `device`.

    Args:
        file_path (str | Path): Path to the saved `.pt` checkpoint file.
        device (torch.device | str): Target device ('cpu' or 'cuda').

    Returns:
        Dict[str, Any]: Dictionary containing `'config'`, `'state_dict'`,
                        `'optimizer_state'`, and `'metadata'`.

    Raises:
        FileNotFoundError: If `file_path` does not exist on disk.
        KeyError: If the loaded file is missing required `'config'` or `'state_dict'` keys.
    """
    checkpoint_path = Path(file_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    target_device = torch.device(device)
    artifact: Dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=target_device,
        weights_only=False,
    )

    if "config" not in artifact or "state_dict" not in artifact:
        raise KeyError(
            f"Invalid checkpoint format in '{checkpoint_path}': "
            "missing required 'config' or 'state_dict' keys."
        )

    return artifact