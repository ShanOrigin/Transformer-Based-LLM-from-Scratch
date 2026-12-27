import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from gpt_llm.gpt_model.model.checkpoints import (
    CHECKPOINT_VERSION,
    load_model_checkpoint,
    migrate_legacy_checkpoint,
    save_model_checkpoint,
)
from gpt_llm.gpt_model.model.gpt_model import GPTModel
from gpt_llm.gpt_model.pre_training.trainer import (
    _restore_checkpoint,
    _save_checkpoint_state,
)


def _tiny_config() -> dict:
    return {
        "vocab_size": 64,
        "d_model": 32,
        "context_size": 16,
        "num_heads": 2,
        "num_layers": 2,
        "expansion_factor": 2,
        "dropout": 0.0,
        "tie_weights": True,
        "init_std": 0.02,
    }


class TestCheckpointSchemaAndCompatibility(unittest.TestCase):
    def test_save_and_load_model_checkpoint_and_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "model.pt"
            model = GPTModel(**_tiny_config())
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            # Perform one step so optimizer state is populated
            x = torch.randint(0, 64, (2, 8))
            logits, _ = model(x)
            loss = logits.sum()
            loss.backward()
            optimizer.step()

            save_model_checkpoint(
                file_path=ckpt_path,
                config=model.get_config(),
                state_dict=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                metadata={"note": "unit-test"},
            )

            loaded_model, artifact = GPTModel.load(ckpt_path, device="cpu")
            self.assertEqual(artifact["checkpoint_version"], CHECKPOINT_VERSION)
            self.assertEqual(artifact["config"], model.get_config())
            self.assertIn("optimizer_state", artifact)
            self.assertIsNotNone(artifact["optimizer_state"])
            self.assertEqual(artifact["metadata"]["note"], "unit-test")

            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded_model.state_dict()[key]))

    def test_pretraining_checkpoint_save_restore_and_model_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "pretrain.pt"
            model = GPTModel(**_tiny_config())
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            training_config = {"batch_size": 2, "context_size": 16}
            history = {"train_loss": [2.5, 2.1], "val_loss": [2.6, 2.2]}

            _save_checkpoint_state(
                model=model,
                save_path=ckpt_path,
                optimizer=optimizer,
                current_step=42,
                best_val_loss=2.2,
                history=history,
                total_training_seconds=12.5,
                duration_hours=1.0,
                training_config=training_config,
            )

            # 1. Load through centralized GPTModel.load()
            loaded_model, artifact = GPTModel.load(ckpt_path, device="cpu")
            self.assertEqual(artifact["checkpoint_version"], CHECKPOINT_VERSION)
            self.assertEqual(artifact["config"], model.get_config())
            self.assertEqual(artifact["metadata"]["current_step"], 42)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded_model.state_dict()[key]))

            # 2. Restore through trainer's _restore_checkpoint()
            fresh_model = GPTModel(**_tiny_config())
            fresh_optimizer = torch.optim.AdamW(fresh_model.parameters(), lr=1e-3)
            restored_meta = _restore_checkpoint(
                checkpoint_path=ckpt_path,
                model=fresh_model,
                optimizer=fresh_optimizer,
                device=torch.device("cpu"),
                training_config=training_config,
            )
            self.assertEqual(restored_meta["current_step"], 42)
            self.assertEqual(restored_meta["best_val_loss"], 2.2)

    def test_reject_unsupported_checkpoint_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "bad_version.pt"
            model = GPTModel(**_tiny_config())
            torch.save(
                {
                    "checkpoint_version": 999,
                    "config": model.get_config(),
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            with self.assertRaises(RuntimeError):
                load_model_checkpoint(ckpt_path)

    def test_reject_missing_or_invalid_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_cfg_path = Path(tmpdir) / "missing_cfg.pt"
            invalid_cfg_path = Path(tmpdir) / "invalid_cfg.pt"
            model = GPTModel(**_tiny_config())

            torch.save({"state_dict": model.state_dict()}, missing_cfg_path)
            with self.assertRaises(KeyError):
                load_model_checkpoint(missing_cfg_path)

            torch.save({"config": {}, "state_dict": model.state_dict()}, invalid_cfg_path)
            with self.assertRaises(ValueError):
                load_model_checkpoint(invalid_cfg_path)

    def test_legacy_checkpoint_migration_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_path = Path(tmpdir) / "legacy.pt"
            model = GPTModel(**_tiny_config())
            torch.save(
                {
                    "checkpoint_version": 2,
                    "state_dict": model.state_dict(),
                    "optimizer_state": None,
                    "metadata": {"current_step": 10},
                },
                legacy_path,
            )

            # Incompatible config must be rejected
            bad_cfg = _tiny_config()
            bad_cfg["d_model"] = 64
            with self.assertRaises(RuntimeError):
                migrate_legacy_checkpoint(legacy_path, bad_cfg)

            # Valid config migrates and creates .bak backup
            migrate_legacy_checkpoint(legacy_path, _tiny_config(), backup=True)
            self.assertTrue(legacy_path.with_name("legacy.pt.bak").exists())

            loaded_model, artifact = GPTModel.load(legacy_path, device="cpu")
            self.assertEqual(artifact["metadata"]["current_step"], 10)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded_model.state_dict()[key]))

    def test_failed_write_does_not_corrupt_existing_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "atomic.pt"
            model = GPTModel(**_tiny_config())
            save_model_checkpoint(
                file_path=ckpt_path,
                config=model.get_config(),
                state_dict=model.state_dict(),
                metadata={"step": 1},
            )

            with patch("torch.save", side_effect=RuntimeError("disk full")):
                with self.assertRaises(RuntimeError):
                    save_model_checkpoint(
                        file_path=ckpt_path,
                        config=model.get_config(),
                        state_dict=model.state_dict(),
                        metadata={"step": 2},
                    )

            self.assertFalse(ckpt_path.with_name("atomic.pt.tmp").exists())
            _, artifact = GPTModel.load(ckpt_path, device="cpu")
            self.assertEqual(artifact["metadata"]["step"], 1)


if __name__ == "__main__":
    unittest.main()
