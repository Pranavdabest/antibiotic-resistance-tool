# Antibiotic Resistance Prediction Tool

A hackathon prototype dashboard built around your existing trained PyTorch model.
**No retraining occurs anywhere in this codebase** — the backend only loads
`antibiotic_resistance_model.pt` and runs forward passes.

---

## 1. What's inside `antibiotic_resistance_model.pt`

Inspecting the checkpoint (`torch.load`, `weights_only=False`) shows a dict with:

| Key | Contents |
|---|---|
| `model_state_dict` | Trained weights for 6 embedding tables + the 215→256→128→1 MLP (98,889 params confirmed) |
| `category_maps` | `{organism, antibiotic, culture_description, ordering_mode, age, gender}` → integer id, built **only from the training split** (id `0` reserved for "unknown/unseen") |
| `numeric_culture_cols` | The exact ordered list of 151 numeric feature names |
| `train_mean`, `train_std` | Per-feature standardization stats computed on the training split only |
| `embedding_dims` | `{organism:32, antibiotic:16, culture_description:4, ordering_mode:4, age:4, gender:4}` |

This is everything needed to run inference correctly — **except** raw per-patient
history rows, which by design live in the original hospital dataset, not the checkpoint.

## 2. What inputs are needed to reproduce the 151 numeric features

Reading the notebook's feature-engineering cells (15–33), the 151 columns break into four groups:

1. **Prior infecting organism history** (18 cols): total prior-culture count, days since
   the most recent one, and per-genus counts for 16 fixed genus/organism-group buckets
   (`Acinetobacter`, `CONS`, `Candida`, `Citrobacter`, `Enterobacter`, `Enterococcus`,
   `Escherichia`, `Klebsiella`, `Morganella`, `Proteus`, `Providencia`, `Pseudomonas`,
   `Serratia`, `Staphylococcus`, `Stenotrophomonas`, `Streptococcus`).
2. **Antibiotic-class exposure** (56 cols): total count, days since last, and
   30/90/365-day counts across 18 antibiotic classes.
3. **Antibiotic-subtype exposure** (75 cols): same structure across 25 more granular subtypes.
4. **Demographics** (age, gender) — these are categorical, not part of the 151.

**To reproduce these for a new patient, the website needs a history of dated events**:
prior positive cultures (organism genus + days ago) and prior antibiotic
administrations (drug name + days ago). Everything not supplied defaults to 0
("no recorded exposure"), matching the notebook's own `.fillna(0)` behavior for
cultures with no matching history rows — nothing is fabricated.

## 3. Parts of the notebook required for inference

- Cells 15–27: definitions of the prior-organism / class-exposure / subtype-exposure
  feature groups and their exact column-naming scheme.
- Cell 29/31: categorical encoding logic (`category_maps[col].get(value, 0)`).
- Cell 32/33: numeric column ordering and standardization formula.
- Cell 36: the `ResistancePredictor` architecture (reproduced verbatim in `backend/model_def.py`).

## 4. Preprocessing information missing from the `.pt` file

- **Drug → antibiotic-class/subtype mapping.** The training CSVs
  (`microbiology_culture_prior_medication_class.csv` / `..._subtype.csv`) already had
  class/subtype labels attached; the rule that assigned those labels to a raw drug name
  was never saved in the checkpoint, and the source CSVs weren't provided.
  → **Handled with `backend/pharmacology_reference.py`**, a transparent, standard-pharmacology
  lookup table using the model's own class/subtype vocabulary. This is clearly flagged in
  the UI (About tab) as an approximation, not a verified reproduction of the original labels.
- **Gender code meaning.** Training data encodes gender as `"0"`/`"1"`/`"Null"` with no
  saved mapping to sex/gender labels. → The UI shows these raw codes as-is rather than guessing.
- **Full organism taxonomy for prior-organism history.** The notebook's `prior_organism`
  values only ever take one of the 16 genus-level buckets above (confirmed from the
  checkpoint's own `numeric_culture_cols`), so this isn't actually missing — the UI restricts
  the history picker to exactly those 16 values.

## 5. Architecture

```
project/
├── backend/                      Python, FastAPI
│   ├── antibiotic_resistance_model.pt   (your trained model — untouched)
│   ├── model_def.py               ResistancePredictor, copied verbatim from the notebook
│   ├── checkpoint_utils.py        Loads the .pt once at startup (no training)
│   ├── pharmacology_reference.py  Drug → class/subtype lookup table + vocab lists
│   ├── feature_builder.py         Reproduces the exact 151-feature construction + standardization
│   ├── app.py                     REST API + serves the static frontend
│   └── requirements.txt
└── frontend/                      Vanilla HTML/CSS/JS (no build step)
    ├── index.html
    ├── style.css
    └── app.js
```

The same loaded model is called once per selected candidate antibiotic — only the
`antibiotic` categorical input changes between calls; organism, demographics, and the
151-dim numeric vector stay fixed for a given patient/culture. Results are sorted by
`sigmoid(logit)` descending.

## Running it

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Then open **http://localhost:8000** — FastAPI serves both the API and the static frontend
from the same origin, so there's no separate frontend server or CORS setup needed.

## Privacy & safety notes

- No raw training data, patient IDs, `anon_id`, or encounter IDs are loaded or exposed
  anywhere in this codebase — only the checkpoint's aggregate `category_maps` and
  standardization statistics are used.
- All patient/history data a user enters lives only in the browser tab for that session;
  nothing is persisted server-side.
- Every page includes a disclaimer that this is a research prototype, not a substitute
  for clinician judgment or laboratory susceptibility testing, and the About tab documents
  every approximation made (see §4 above) so it's never presented as more authoritative
  than it is.
