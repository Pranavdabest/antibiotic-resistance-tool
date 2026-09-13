"""
Antibiotic Resistance Prediction Tool — backend.

Loads the pre-trained model (antibiotic_resistance_model.pt) and serves:
  GET  /api/options            -> dropdown/reference data for the frontend
  POST /api/predict            -> ranks candidate antibiotics for one patient/culture
  GET  /api/model-performance  -> static held-out evaluation metrics from training

This process NEVER trains or fine-tunes the model. It only loads the
checkpoint and runs forward passes (inference).
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from checkpoint_utils import loaded_model
from feature_builder import (
    PatientInput,
    PriorAntibioticEvent,
    PriorOrganismEvent,
    run_predictions,
)
from pharmacology_reference import (
    DRUG_CLASS_SUBTYPE,
    ORGANISM_GENUS_VOCAB,
)

app = FastAPI(title="Antibiotic Resistance Prediction Tool (Hackathon Prototype)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class PriorOrganismIn(BaseModel):
    genus: str
    days_ago: float = Field(ge=0)


class PriorAntibioticIn(BaseModel):
    drug_name: str
    days_ago: float = Field(ge=0)


class PredictRequest(BaseModel):
    organism: str
    culture_description: str
    ordering_mode: str
    age_bucket: str
    gender: str
    prior_organisms: list[PriorOrganismIn] = []
    prior_antibiotics: list[PriorAntibioticIn] = []
    candidate_antibiotics: list[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/options")
def get_options():
    cm = loaded_model.category_maps

    def known_values(col: str) -> list[str]:
        # category_maps values start at 1 (0 is reserved "unknown"); sort by id
        # so ordering is stable, and drop the id itself since the frontend just
        # needs the label to send back.
        return [k for k, _ in sorted(cm[col].items(), key=lambda kv: kv[1])]

    return {
        "organisms": known_values("organism"),
        "antibiotics": known_values("antibiotic"),
        "culture_descriptions": known_values("culture_description"),
        "ordering_modes": known_values("ordering_mode"),
        "age_buckets": known_values("age"),
        "genders": known_values("gender"),
        "organism_genus_history_options": ORGANISM_GENUS_VOCAB,
        "antibiotic_history_options": sorted(DRUG_CLASS_SUBTYPE.keys()),
        "num_numeric_features": loaded_model.num_numeric_features(),
    }


@app.get("/api/model-performance")
def get_model_performance():
    # Static numbers reported from the notebook's held-out validation/test
    # evaluation (cells 41-47). Not recomputed here — this endpoint just
    # surfaces them for the "About" section of the UI.
    return {
        "validation": {"auroc": 0.8768, "auprc": 0.9694, "accuracy": 0.8739},
        "test": {
            "auroc": 0.8810,
            "auprc": 0.9714,
            "accuracy": 0.8765,
            "brier_score": 0.0896,
        },
        "ranking_at_k_test": {
            "precision_at_1": 0.9923,
            "precision_at_3": 0.9772,
            "precision_at_5": 0.9517,
        },
        "note": (
            "These are held-out test/validation metrics from the original "
            "training run, reproduced here for reference. They describe "
            "microbiological-susceptibility prediction performance on "
            "historical data, not clinical outcomes."
        ),
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    if not req.candidate_antibiotics:
        raise HTTPException(400, "Select at least one candidate antibiotic.")

    patient = PatientInput(
        organism=req.organism,
        culture_description=req.culture_description,
        ordering_mode=req.ordering_mode,
        age_bucket=req.age_bucket,
        gender=req.gender,
        prior_organisms=[
            PriorOrganismEvent(genus=e.genus, days_ago=e.days_ago)
            for e in req.prior_organisms
        ],
        prior_antibiotics=[
            PriorAntibioticEvent(drug_name=e.drug_name, days_ago=e.days_ago)
            for e in req.prior_antibiotics
        ],
    )

    results, warnings = run_predictions(patient, req.candidate_antibiotics)

    return {
        "results": results,
        "warnings": warnings,
        "disclaimer": (
            "Research/prototype output only. This model estimates the "
            "probability of microbiological susceptibility based on "
            "historical laboratory data. It does NOT predict clinical cure "
            "or guaranteed treatment success, and must not be used as a "
            "substitute for clinician judgment or actual laboratory "
            "susceptibility testing."
        ),
    }


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
