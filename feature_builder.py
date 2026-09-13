"""
Reproduces, at inference time, exactly the preprocessing done in
HackRice16.ipynb cells 15-33:

  * categorical encoding: category_maps[col].get(value, 0)   (0 = unknown/unseen)
  * numeric feature columns: numeric_culture_cols, in that exact order
  * standardization: (x - train_mean) / train_std

No step here invents a feature the notebook didn't define, and no step here
silently fabricates a plausible-looking value for something the user didn't
provide — anything not supplied defaults to 0 raw count (i.e. "no recorded
exposure"), which is also what the notebook's own `.fillna(0)` calls do for
cultures with no matching history rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from checkpoint_utils import loaded_model
from model_def import CATEGORICAL_COLS
from pharmacology_reference import classify_drug

CATEGORY_MAPS = loaded_model.category_maps
NUMERIC_COLS = loaded_model.numeric_culture_cols
NUMERIC_COL_INDEX = {c: i for i, c in enumerate(NUMERIC_COLS)}
TRAIN_MEAN = loaded_model.train_mean
TRAIN_STD = loaded_model.train_std


def encode_category(col: str, value: str) -> int:
    """category_maps[col].get(str(value), 0) — 0 is the reserved 'unknown' id,
    exactly mirroring `.map(category_maps[col]).fillna(0)` in cell 31."""
    return CATEGORY_MAPS[col].get(str(value), 0)


@dataclass
class PriorOrganismEvent:
    genus: str          # one of pharmacology_reference.ORGANISM_GENUS_VOCAB
    days_ago: float


@dataclass
class PriorAntibioticEvent:
    drug_name: str
    days_ago: float


@dataclass
class PatientInput:
    organism: str
    culture_description: str
    ordering_mode: str
    age_bucket: str
    gender: str
    prior_organisms: list[PriorOrganismEvent] = field(default_factory=list)
    prior_antibiotics: list[PriorAntibioticEvent] = field(default_factory=list)


def build_numeric_vector(patient: PatientInput) -> tuple[np.ndarray, list[str]]:
    """Returns (standardized_151_vector, warnings)."""
    raw = np.zeros(len(NUMERIC_COLS), dtype=np.float32)
    warnings: list[str] = []

    def bump(col_name: str, amount: float = 1.0):
        idx = NUMERIC_COL_INDEX.get(col_name)
        if idx is None:
            # Column doesn't exist in this checkpoint's schema — skip rather
            # than fabricate a slot the model was never trained with.
            return
        raw[idx] += amount

    def set_min_days(col_name: str, days: float):
        idx = NUMERIC_COL_INDEX.get(col_name)
        if idx is None:
            return
        current = raw[idx]
        # 0.0 is the "no prior event" sentinel used by the notebook's fillna(0),
        # so treat it as "not yet set" only via a separate has-value flag.
        raw[idx] = days if current == 0.0 else min(current, days)

    # ---- Prior organism history -> prior_organism_count / days_since_prior_organism
    #      / prior_{genus}_count -------------------------------------------------
    if patient.prior_organisms:
        bump("prior_organism_count", len(patient.prior_organisms))
        min_days = min(e.days_ago for e in patient.prior_organisms)
        set_min_days("days_since_prior_organism", min_days)
        for e in patient.prior_organisms:
            col = f"prior_{e.genus}_count"
            if col in NUMERIC_COL_INDEX:
                bump(col, 1.0)
            else:
                warnings.append(
                    f"Prior organism genus '{e.genus}' is not in the model's "
                    f"trained vocabulary and was ignored for the per-genus count "
                    f"(it still counts toward the total prior-organism count)."
                )

    # ---- Prior antibiotic history -> class_* / subtype_* windows ---------------
    unclassified_drugs = set()
    classified_events = []  # (cls, subtype, days_ago)
    for e in patient.prior_antibiotics:
        cls, subtype = classify_drug(e.drug_name)
        if cls is None:
            unclassified_drugs.add(e.drug_name)
            continue
        classified_events.append((cls, subtype, e.days_ago))

    if unclassified_drugs:
        warnings.append(
            "These prior antibiotics aren't in the reference class/subtype "
            "lookup table and were excluded from the history features: "
            + ", ".join(sorted(unclassified_drugs))
        )

    if classified_events:
        bump("class_exposure_count", len(classified_events))
        bump("subtype_exposure_count", len(classified_events))
        set_min_days("class_days_since_last", min(d for _, _, d in classified_events))
        set_min_days("subtype_days_since_last", min(d for _, _, d in classified_events))

        for cls, subtype, days_ago in classified_events:
            for window in (30, 90, 365):
                if days_ago <= window:
                    bump(f"class_{window}d_{cls}_count", 1.0)
                    bump(f"subtype_{window}d_{subtype}_count", 1.0)

    standardized = (raw - TRAIN_MEAN) / TRAIN_STD
    return standardized.astype(np.float32), warnings


def build_categorical_row(patient: PatientInput, antibiotic_name: str) -> tuple[list[int], list[str]]:
    """Encodes the 6 categorical fields for one (patient, candidate antibiotic) pair."""
    warnings = []
    ids = []
    values = {
        "organism": patient.organism,
        "antibiotic": antibiotic_name,
        "culture_description": patient.culture_description,
        "ordering_mode": patient.ordering_mode,
        "age": patient.age_bucket,
        "gender": patient.gender,
    }
    for col in CATEGORICAL_COLS:
        val = values[col]
        cat_id = encode_category(col, val)
        if cat_id == 0:
            warnings.append(f"'{val}' is not a recognized {col.replace('_', ' ')} value; treated as Unknown.")
        ids.append(cat_id)
    return ids, warnings


def run_predictions(patient: PatientInput, candidate_antibiotics: list[str]):
    """Runs the SAME trained model once per candidate antibiotic, holding the
    patient/history numeric vector and all other categorical fields fixed,
    varying only the antibiotic field. Returns ranked results."""
    model = loaded_model.model

    numeric_vec, numeric_warnings = build_numeric_vector(patient)
    numeric_tensor_row = torch.tensor(numeric_vec, dtype=torch.float32).unsqueeze(0)

    results = []
    all_warnings = list(numeric_warnings)

    with torch.no_grad():
        for drug in candidate_antibiotics:
            cat_ids, cat_warnings = build_categorical_row(patient, drug)
            all_warnings.extend(cat_warnings)

            cat_tensor = torch.tensor([cat_ids], dtype=torch.long)
            logit = model(cat_tensor, numeric_tensor_row)
            prob = torch.sigmoid(logit).item()

            results.append({
                "antibiotic": drug,
                "probability_susceptible": prob,
            })

    results.sort(key=lambda r: r["probability_susceptible"], reverse=True)
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    # de-duplicate warnings while preserving order
    seen = set()
    deduped_warnings = []
    for w in all_warnings:
        if w not in seen:
            seen.add(w)
            deduped_warnings.append(w)

    return results, deduped_warnings
