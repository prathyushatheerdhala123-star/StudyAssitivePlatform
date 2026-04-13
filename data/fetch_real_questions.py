# data/fetch_real_questions.py
from datasets import load_dataset
import pandas as pd
import random
import os

# ─── Output path ─────────────────────────────────────────────────────────────
OUTPUT_PATH = r"D:\Prathyusha\IARE\2nd Year\IV Sem\Project Review\study_rl_project\data\questions.csv"

# ─── Keywords used to split SciQ into Physics vs Chemistry ───────────────────
PHYSICS_KEYWORDS = [
    "force", "velocity", "acceleration", "mass", "energy", "momentum",
    "gravity", "newton", "friction", "electric", "magnetic", "circuit",
    "current", "voltage", "resistance", "wave", "frequency", "wavelength",
    "light", "optics", "lens", "mirror", "nuclear", "pressure",
    "motion", "displacement", "speed", "power", "work", "inertia",
    "refraction", "reflection", "capacitor", "charge", "field", "flux",
    "thermodynamics", "heat", "temperature", "radiation", "photon"
]

CHEMISTRY_KEYWORDS = [
    "element", "compound", "molecule", "reaction", "acid", "base", "ph",
    "bond", "ionic", "covalent", "oxidation", "reduction", "periodic",
    "valence", "mole", "molarity", "solution", "solvent", "solute",
    "precipitate", "catalyst", "organic", "alkane", "alkene", "polymer",
    "hydrocarbon", "combustion", "electrochemistry", "electrolysis", "salt",
    "alkali", "concentration", "formula", "isotope", "radioactive",
    "half-life", "enthalpy", "entropy", "equilibrium", "buffer",
    "titration", "reagent", "stoichiometry", "chemical", "atom", "electron"
]


# ─── Helper: classify a SciQ question as Physics / Chemistry / Other ─────────
def classify_subject(text):
    text_lower = text.lower()
    physics_score = sum(1 for kw in PHYSICS_KEYWORDS if kw in text_lower)
    chemistry_score = sum(1 for kw in CHEMISTRY_KEYWORDS if kw in text_lower)
    if physics_score == 0 and chemistry_score == 0:
        return "Other"
    return "Physics" if physics_score >= chemistry_score else "Chemistry"


# ─── Helper: assign difficulty from question character length ─────────────────
def assign_difficulty(text):
    q_len = len(text)
    if q_len < 60:
        return "Easy"
    elif q_len < 120:
        return "Medium"
    else:
        return "Hard"


# ─── Helper: build MCQ options for Maths numeric answers ─────────────────────
def make_maths_options(correct_val):
    try:
        val = int(correct_val)
        opts = [str(val),
                str(val + random.randint(1, 5)),
                str(val - random.randint(1, 5)),
                str(val + 10)]
        random.shuffle(opts)
        return opts
    except Exception:
        return [correct_val, "None", "0", "Undefined"]


# ════════════════════════════════════════════════════════════════════════════
#  SUBJECT 1 — MATHS
#  Dataset: midwestern-simulation/that-one-google-math-dataset
# ════════════════════════════════════════════════════════════════════════════
def fetch_maths_questions(sample_size=600):
    print("📡 [Maths] Connecting to Hugging Face…")
    ds = load_dataset(
        "midwestern-simulation/that-one-google-math-dataset",
        split="train",
        streaming=True,
    )
    iterator = iter(ds)
    rows = []
    for _ in range(sample_size):
        try:
            row = next(iterator)
            q_text = row["q"]
            correct = row["a"]
            options = make_maths_options(correct)
            rows.append({
                "question_text": q_text,
                "correct_option": correct,
                "difficulty": assign_difficulty(q_text),
                "skill_name": "Algebraic Equations",
                "subject": "Maths",
                "options": str(options),
            })
        except StopIteration:
            break
    df = pd.DataFrame(rows)
    print(f"   ✅ Maths — {len(df)} questions fetched.")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  SUBJECTS 2 & 3 — PHYSICS & CHEMISTRY
#  Dataset: allenai/sciq  (13,679 science MCQ questions)
#  Fields:  question | correct_answer | distractor1 | distractor2 | distractor3
#
#  We stream the dataset, classify each question using keyword scoring,
#  and collect up to `target_per_subject` questions per subject.
# ════════════════════════════════════════════════════════════════════════════
def fetch_physics_and_chemistry_questions(target_per_subject=300):
    print("📡 [Physics & Chemistry] Connecting to Hugging Face (allenai/sciq)…")
    ds = load_dataset("allenai/sciq", split="train", streaming=True)

    physics_rows = []
    chemistry_rows = []

    for row in ds:
        if (len(physics_rows) >= target_per_subject and
                len(chemistry_rows) >= target_per_subject):
            break

        q_text = row["question"]
        correct = row["correct_answer"]
        d1 = row["distractor1"]
        d2 = row["distractor2"]
        d3 = row["distractor3"]

        if not q_text or not correct:
            continue

        subject = classify_subject(q_text)

        if subject == "Physics" and len(physics_rows) >= target_per_subject:
            continue
        if subject == "Chemistry" and len(chemistry_rows) >= target_per_subject:
            continue
        if subject == "Other":
            continue

        options = [correct, d1, d2, d3]
        random.shuffle(options)

        entry = {
            "question_text": q_text,
            "correct_option": correct,
            "difficulty": assign_difficulty(q_text),
            "skill_name": subject + " Concepts",
            "subject": subject,
            "options": str(options),
        }

        if subject == "Physics":
            physics_rows.append(entry)
        else:
            chemistry_rows.append(entry)

    physics_df = pd.DataFrame(physics_rows)
    chemistry_df = pd.DataFrame(chemistry_rows)

    print(f"   ✅ Physics  — {len(physics_df)} questions fetched.")
    print(f"   ✅ Chemistry — {len(chemistry_df)} questions fetched.")
    return physics_df, chemistry_df


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════
def fetch_and_format():
    maths_df = fetch_maths_questions(sample_size=600)
    physics_df, chemistry_df = fetch_physics_and_chemistry_questions(target_per_subject=300)

    combined = pd.concat([maths_df, physics_df, chemistry_df], ignore_index=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"\n🎉 questions.csv saved with {len(combined)} total questions")
    print(f"   Maths: {len(maths_df)} | Physics: {len(physics_df)} | Chemistry: {len(chemistry_df)}")
    print(f"   Location: {OUTPUT_PATH}")


if __name__ == "__main__":
    fetch_and_format()
