"""
IMPORTANT — READ BEFORE EDITING:

The trained model's 151 numeric features include patient antibiotic-exposure
history, bucketed by "antibiotic_class" and "antibiotic_subtype" (see
numeric_culture_cols: class_30d_*, class_90d_*, class_365d_*,
subtype_30d_*, subtype_90d_*, subtype_365d_*).

Those class/subtype LABELS were present in the original training CSVs
(microbiology_culture_prior_medication_class.csv /
..._prior_medication_subtype.csv), but the exact rule the dataset used to
assign a given drug name to a class/subtype was NOT saved in the .pt file,
and those source CSVs were not provided to us.

For a new patient typed into the website, we only have a drug NAME (e.g.
"Vancomycin"), not a pre-assigned class/subtype. So this file provides a
standard-pharmacology lookup table mapping common antibiotic names to the
SAME class/subtype vocabulary strings the model was trained on.

This is a reasonable, transparent approximation for a hackathon prototype —
NOT a verified reproduction of the original dataset's labeling logic. It is
displayed to the user (see /api/options) so they can see exactly how their
history entries were classified before running the model.
"""

# Canonical vocabularies (must match numeric_culture_cols exactly)
CLASS_VOCAB = [
    "Aminoglycoside",
    "Ansamycin",
    "Antitubercular",
    "Beta Lactam",
    "Combination Antibiotic",
    "Fluoroquinolone",
    "Folate Synthesis Inhibitor",
    "Fosfomycin",
    "Glycopeptide",
    "Macrolide Lincosamide",
    "Monobactam",
    "Nitrofuran",
    "Nitroimidazole",
    "Oxazolidinone",
    "Polymyxin, Lipopeptide",
    "Sulfonamide",
    "Tetracycline",
    "Urinary Antiseptic",
]

SUBTYPE_VOCAB = [
    "Aminoglycoside",
    "Ansamycin",
    "Antitubercular",
    "Beta Lactam Combo",
    "Carbapenem",
    "Cephalosporin Gen1",
    "Cephalosporin Gen2",
    "Cephalosporin Gen3",
    "Cephalosporin Gen4",
    "Fluoroquinolone",
    "Folate Synthesis Inhibitor",
    "Fosfomycin",
    "Glycopeptide",
    "Lincosamide",
    "Macrolide",
    "Monobactam",
    "Nitrofuran",
    "Nitroimidazole",
    "Oxazolidinone",
    "Penicillin",
    "Polymyxin",
    "Sulfonamide",
    "Sulfonamide Combo",
    "Tetracycline",
    "Urinary Antiseptic",
]

ORGANISM_GENUS_VOCAB = [
    "Acinetobacter",
    "CONS",
    "Candida",
    "Citrobacter",
    "Enterobacter",
    "Enterococcus",
    "Escherichia",
    "Klebsiella",
    "Morganella",
    "Proteus",
    "Providencia",
    "Pseudomonas",
    "Serratia",
    "Staphylococcus",
    "Stenotrophomonas",
    "Streptococcus",
]

# name -> (class, subtype). Keys are matched case-insensitively.
# Covers common drugs, including every antibiotic in the model's own
# candidate-antibiotic list (category_maps["antibiotic"]).
DRUG_CLASS_SUBTYPE = {
    # Aminoglycosides
    "gentamicin": ("Aminoglycoside", "Aminoglycoside"),
    "tobramycin": ("Aminoglycoside", "Aminoglycoside"),
    "amikacin": ("Aminoglycoside", "Aminoglycoside"),
    "streptomycin": ("Aminoglycoside", "Aminoglycoside"),
    # Ansamycins
    "rifampin": ("Ansamycin", "Ansamycin"),
    "rifampicin": ("Ansamycin", "Ansamycin"),
    # Antitubercular
    "isoniazid": ("Antitubercular", "Antitubercular"),
    "ethambutol": ("Antitubercular", "Antitubercular"),
    "pyrazinamide": ("Antitubercular", "Antitubercular"),
    # Penicillins (Beta Lactam / Penicillin)
    "penicillin": ("Beta Lactam", "Penicillin"),
    "ampicillin": ("Beta Lactam", "Penicillin"),
    "amoxicillin": ("Beta Lactam", "Penicillin"),
    "oxacillin": ("Beta Lactam", "Penicillin"),
    "piperacillin": ("Beta Lactam", "Penicillin"),
    "ticarcillin": ("Beta Lactam", "Penicillin"),
    # Beta lactam combinations
    "ampicillin/sulbactam": ("Combination Antibiotic", "Beta Lactam Combo"),
    "amoxicillin/clavulanic acid": ("Combination Antibiotic", "Beta Lactam Combo"),
    "piperacillin/tazobactam": ("Combination Antibiotic", "Beta Lactam Combo"),
    "ticarcillin/clavulanic acid": ("Combination Antibiotic", "Beta Lactam Combo"),
    "ceftazidime/avibactam": ("Combination Antibiotic", "Beta Lactam Combo"),
    "ceftolozane/tazobactam": ("Combination Antibiotic", "Beta Lactam Combo"),
    "meropenem/vaborbactam": ("Combination Antibiotic", "Beta Lactam Combo"),
    "imipenem/ebactam": ("Combination Antibiotic", "Beta Lactam Combo"),
    "imipenem/cilastatin": ("Combination Antibiotic", "Beta Lactam Combo"),
    # Cephalosporins
    "cefazolin": ("Beta Lactam", "Cephalosporin Gen1"),
    "cephalexin/cephalothin": ("Beta Lactam", "Cephalosporin Gen1"),
    "cephalexin": ("Beta Lactam", "Cephalosporin Gen1"),
    "cefuroxime": ("Beta Lactam", "Cephalosporin Gen2"),
    "cefoxitin": ("Beta Lactam", "Cephalosporin Gen2"),
    "cefotetan": ("Beta Lactam", "Cephalosporin Gen2"),
    "ceftriaxone": ("Beta Lactam", "Cephalosporin Gen3"),
    "cefotaxime": ("Beta Lactam", "Cephalosporin Gen3"),
    "ceftazidime": ("Beta Lactam", "Cephalosporin Gen3"),
    "cefpodoxime": ("Beta Lactam", "Cephalosporin Gen3"),
    "cefepime": ("Beta Lactam", "Cephalosporin Gen4"),
    "ceftaroline": ("Beta Lactam", "Cephalosporin Gen4"),
    "cefiderocol": ("Beta Lactam", "Cephalosporin Gen4"),
    # Carbapenems
    "ertapenem": ("Beta Lactam", "Carbapenem"),
    "meropenem": ("Beta Lactam", "Carbapenem"),
    "imipenem": ("Beta Lactam", "Carbapenem"),
    "doripenem": ("Beta Lactam", "Carbapenem"),
    # Monobactam
    "aztreonam": ("Monobactam", "Monobactam"),
    # Fluoroquinolones
    "ciprofloxacin": ("Fluoroquinolone", "Fluoroquinolone"),
    "levofloxacin": ("Fluoroquinolone", "Fluoroquinolone"),
    "moxifloxacin": ("Fluoroquinolone", "Fluoroquinolone"),
    # Folate synthesis inhibitors
    "trimethoprim/sulfamethoxazole": ("Folate Synthesis Inhibitor", "Sulfonamide Combo"),
    # Fosfomycin
    "fosfomycin": ("Fosfomycin", "Fosfomycin"),
    # Glycopeptides
    "vancomycin": ("Glycopeptide", "Glycopeptide"),
    "teicoplanin": ("Glycopeptide", "Glycopeptide"),
    # Macrolides / Lincosamides
    "erythromycin": ("Macrolide Lincosamide", "Macrolide"),
    "clarithromycin": ("Macrolide Lincosamide", "Macrolide"),
    "azithromycin": ("Macrolide Lincosamide", "Macrolide"),
    "clindamycin": ("Macrolide Lincosamide", "Lincosamide"),
    # Nitrofuran
    "nitrofurantoin": ("Nitrofuran", "Nitrofuran"),
    # Nitroimidazole
    "metronidazole": ("Nitroimidazole", "Nitroimidazole"),
    # Oxazolidinone
    "linezolid": ("Oxazolidinone", "Oxazolidinone"),
    # Polymyxin / Lipopeptide
    "colistin": ("Polymyxin, Lipopeptide", "Polymyxin"),
    "polymyxin b": ("Polymyxin, Lipopeptide", "Polymyxin"),
    "daptomycin": ("Polymyxin, Lipopeptide", "Polymyxin"),
    # Sulfonamide
    "sulfamethoxazole": ("Sulfonamide", "Sulfonamide"),
    # Tetracyclines
    "tetracycline": ("Tetracycline", "Tetracycline"),
    "doxycycline": ("Tetracycline", "Tetracycline"),
    "minocycline": ("Tetracycline", "Tetracycline"),
    "tigecycline": ("Tetracycline", "Tetracycline"),
    # Misc / other
    "chloramphenicol": ("Combination Antibiotic", "Sulfonamide Combo"),  # no dedicated bucket; best-effort
    "quinupristin/dalfopristin": ("Combination Antibiotic", "Beta Lactam Combo"),  # streptogramin, no dedicated bucket
}


def classify_drug(name: str):
    """Return (class, subtype) for a drug name, or (None, None) if unrecognized."""
    return DRUG_CLASS_SUBTYPE.get(name.strip().lower(), (None, None))
