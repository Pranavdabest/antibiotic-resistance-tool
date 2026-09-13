"""
Loads antibiotic_resistance_model.pt and exposes everything the rest of the
backend needs: the trained weights, the category maps, the exact numeric
feature-column order, and the training-set standardization stats.

This file NEVER retrains, fits, or fits-and-transforms anything. It only loads
what the notebook already computed and saved.
"""
from pathlib import Path
import numpy as np
import torch

from model_def import ResistancePredictor

CHECKPOINT_PATH = Path(__file__).parent / "antibiotic_resistance_model.pt"


class LoadedModel:
    def __init__(self, checkpoint_path: Path = CHECKPOINT_PATH):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        self.category_maps: dict = ckpt["category_maps"]
        self.numeric_culture_cols: list[str] = ckpt["numeric_culture_cols"]
        self.train_mean: np.ndarray = np.asarray(ckpt["train_mean"], dtype=np.float32)
        self.train_std: np.ndarray = np.asarray(ckpt["train_std"], dtype=np.float32)
        self.embedding_dims: dict = ckpt["embedding_dims"]

        self.model = ResistancePredictor(
            category_maps=self.category_maps,
            num_numeric=len(self.numeric_culture_cols),
        )
        missing, unexpected = self.model.load_state_dict(
            ckpt["model_state_dict"], strict=True
        )
        assert not missing and not unexpected, (
            f"Checkpoint/architecture mismatch. missing={missing} unexpected={unexpected}"
        )
        self.model.eval()  # inference only — dropout off, BatchNorm uses running stats

    def num_numeric_features(self) -> int:
        return len(self.numeric_culture_cols)


# Singleton — the checkpoint is loaded once per process and reused across requests.
loaded_model = LoadedModel()
