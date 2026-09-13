"""
Model architecture — copied EXACTLY from the training notebook (HackRice16.ipynb, cell 36).

Do not change layer sizes, activation order, or embedding dimensions here.
This must match the architecture that produced antibiotic_resistance_model.pt,
or torch will refuse to load the state dict (or silently produce wrong outputs).
"""
import torch
import torch.nn as nn

EMBEDDING_DIMS = {
    "organism": 32,
    "antibiotic": 16,
    "culture_description": 4,
    "ordering_mode": 4,
    "age": 4,
    "gender": 4,
}

CATEGORICAL_COLS = [
    "organism",
    "antibiotic",
    "culture_description",
    "ordering_mode",
    "age",
    "gender",
]


class ResistancePredictor(nn.Module):
    def __init__(self, category_maps: dict, num_numeric: int):
        super().__init__()

        # +1 on every embedding table: index 0 is reserved for "unknown / not
        # seen during training" (see feature_builder.encode_category).
        self.organism_embedding = nn.Embedding(
            len(category_maps["organism"]) + 1, EMBEDDING_DIMS["organism"]
        )
        self.antibiotic_embedding = nn.Embedding(
            len(category_maps["antibiotic"]) + 1, EMBEDDING_DIMS["antibiotic"]
        )
        self.culture_embedding = nn.Embedding(
            len(category_maps["culture_description"]) + 1,
            EMBEDDING_DIMS["culture_description"],
        )
        self.ordering_embedding = nn.Embedding(
            len(category_maps["ordering_mode"]) + 1, EMBEDDING_DIMS["ordering_mode"]
        )
        self.age_embedding = nn.Embedding(
            len(category_maps["age"]) + 1, EMBEDDING_DIMS["age"]
        )
        self.gender_embedding = nn.Embedding(
            len(category_maps["gender"]) + 1, EMBEDDING_DIMS["gender"]
        )

        embedding_total = sum(EMBEDDING_DIMS.values())  # 64

        self.network = nn.Sequential(
            nn.Linear(embedding_total + num_numeric, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, categorical: torch.Tensor, numerical: torch.Tensor) -> torch.Tensor:
        organism = self.organism_embedding(categorical[:, 0])
        antibiotic = self.antibiotic_embedding(categorical[:, 1])
        culture = self.culture_embedding(categorical[:, 2])
        ordering = self.ordering_embedding(categorical[:, 3])
        age = self.age_embedding(categorical[:, 4])
        gender = self.gender_embedding(categorical[:, 5])

        x = torch.cat(
            [organism, antibiotic, culture, ordering, age, gender, numerical], dim=1
        )
        return self.network(x).squeeze(1)  # returns a LOGIT, apply sigmoid outside
