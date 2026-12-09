"""Am I going to fail? A survey that runs the six trained student-risk models.

Run:  streamlit run app_survey.py

The app reads the six model bundles exported by AI_updated_5.ipynb from a folder named models/
next to this file (or next to the file in the working folder):

    student_risk_without_grades_decision_tree.joblib
    student_risk_without_grades_random_forest.joblib
    student_risk_without_grades_logistic_regression.joblib
    student_risk_with_grades_decision_tree.joblib
    student_risk_with_grades_random_forest.joblib
    student_risk_with_grades_logistic_regression.joblib

Tab 1 ("Without grades") uses the models trained without G1/G2. Tab 2 ("With grades") uses the models
trained with G1/G2, so it also asks for those two period grades.

Each tab shows its three models side by side. Every model card carries its success rates (accuracy,
precision, recall and F1 from the notebook's grouped 5-fold cross-validation, read from the model file),
and the model with the highest mean F1 in that tab is highlighted as the best one.

Every answer is a dropdown with plain-text choices. Each choice carries the code the model was trained
on, and the app turns the codes into the model's integer feature row using the encoding rules stored in
the bundle. Models are never retrained here.

Target: at_risk = 1 if the final grade G3 is below 10 (on a 0-20 scale).
"""
from __future__ import annotations

import html
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

SCENARIOS = {"without_grades": "Without previous grades", "with_grades": "With previous grades"}
TAB_LABELS = {"without_grades": "Without grades", "with_grades": "With grades"}
ALGORITHMS = {"decision_tree": "Decision Tree", "random_forest": "Random Forest",
              "logistic_regression": "Logistic Regression"}
COMPARE = "Compare all three"
GITHUB_URL = "https://github.com/LunarWorkshopRep/Am-i-going-to-fail"
REQUIRED_BUNDLE_KEYS = ("model", "feature_names", "encoding", "threshold", "algorithm",
                        "model_name", "scenario_label", "use_period_grades")
APP_DIR = Path(__file__).resolve().parent
MODEL_DIRS = [APP_DIR / "models", APP_DIR, Path.cwd() / "models"]

# ---------------------------------------------------------------------------
# Success rates. The model files store the mean cross-validation scores. The notebook also printed the
# spread (the "±" part) but does not save it in the file, so it is copied here from that printed table.
# A "±" is only shown when the file's mean matches the printed mean, so retrained models never show a
# spread that belongs to an older run.
# ---------------------------------------------------------------------------
BEST_BY = "f1"   # the metric that decides "best model" in each tab: "f1", "accuracy", "precision" or "recall"
RATES = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
CV_REFERENCE = {   # (scenario, algorithm) -> metric -> (mean, ±)   Grouped 5-fold cross-validation
    ("without_grades", "decision_tree"): dict(accuracy=(0.779, 0.026), precision=(0.496, 0.065), recall=(0.499, 0.068), f1=(0.497, 0.065)),
    ("without_grades", "random_forest"): dict(accuracy=(0.783, 0.033), precision=(0.505, 0.083), recall=(0.456, 0.078), f1=(0.479, 0.080)),
    ("without_grades", "logistic_regression"): dict(accuracy=(0.702, 0.043), precision=(0.379, 0.068), recall=(0.532, 0.049), f1=(0.442, 0.061)),
    ("with_grades", "decision_tree"): dict(accuracy=(0.905, 0.016), precision=(0.728, 0.042), recall=(0.917, 0.027), f1=(0.810, 0.024)),
    ("with_grades", "random_forest"): dict(accuracy=(0.906, 0.010), precision=(0.731, 0.030), recall=(0.908, 0.036), f1=(0.809, 0.020)),
    ("with_grades", "logistic_regression"): dict(accuracy=(0.893, 0.020), precision=(0.707, 0.044), recall=(0.886, 0.039), f1=(0.785, 0.030)),
}

# ===========================================================================
# 1. Questions. Each answer is (text shown in the dropdown, code the model uses).
#    Options are listed from the lowest code to the highest.
# ===========================================================================
YES_NO = [("No", "no"), ("Yes", "yes")]
EDUCATION = [("No schooling", 0), ("Primary school (up to 4th grade)", 1),
             ("5th to 9th grade", 2), ("Secondary school", 3), ("Higher education", 4)]
JOBS = [("Teacher", "teacher"), ("Health care", "health"),
        ("Civil services (admin, police)", "services"), ("At home", "at_home"), ("Other", "other")]


def scale5(*labels):
    return list(zip(labels, range(1, 6)))


# Absences are a count in the training data. The survey asks for a band and uses the
# middle whole number of that band as the model input.
ABSENCE_BANDS = [("None", 0), ("1 to 2", 2), ("3 to 4", 4), ("5 to 6", 6),
                 ("7 to 10", 9), ("11 to 20", 16), ("More than 20", 25)]

FIELDS = {
    "sex": dict(label="Sex", short="Sex", hint="Background the model was trained with.",
                options=[("Female", "F"), ("Male", "M")]),
    "address": dict(label="Home area", short="Home area", hint="Where your family home is.",
                    options=[("Urban (town or city)", "U"), ("Rural (countryside)", "R")]),
    "romantic": dict(label="In a relationship", short="Relationship",
                     hint="Currently in a romantic relationship?", options=YES_NO),
    "failures": dict(label="Past failed courses", short="Past failures",
                     hint="Courses failed or retaken before this term.",
                     options=[("None", 0), ("1 course", 1), ("2 courses", 2), ("3 or more", 3)]),
    "studytime": dict(label="Weekly study time", short="Study time",
                      hint="Hours of study outside class, per week.",
                      options=[("Less than 2 hours", 1), ("2 to 5 hours", 2),
                               ("5 to 10 hours", 3), ("More than 10 hours", 4)]),
    "absences": dict(label="Absences", short="Absences", hint="Classes missed this term.",
                     options=ABSENCE_BANDS),
    "activities": dict(label="Extracurricular activities", short="Activities",
                       hint="Clubs, sports or societies.", options=YES_NO),
    "internet": dict(label="Internet access", short="Internet", hint="Reliable access where you study.",
                     options=YES_NO),
    "reason": dict(label="Why you chose this institution", short="Reason chosen",
                   hint="The main reason.",
                   options=[("Course preference", "course"), ("Close to home", "home"),
                            ("Reputation", "reputation"), ("Other", "other")]),
    "Medu": dict(label="Mother's education", short="Mother's education",
                 hint="Highest level she completed.", options=EDUCATION),
    "Fedu": dict(label="Father's education", short="Father's education",
                 hint="Highest level he completed.", options=EDUCATION),
    "Mjob": dict(label="Mother's job", short="Mother's job", hint="Closest match.", options=JOBS),
    "Fjob": dict(label="Father's job", short="Father's job", hint="Closest match.", options=JOBS),
    "freetime": dict(label="Free time after class", short="Free time", hint="How much you have.",
                     options=scale5("Very little", "Little", "Some", "A lot", "Very much")),
    "goout": dict(label="Going out with friends", short="Going out", hint="How often you go out.",
                  options=scale5("Almost never", "Rarely", "Sometimes", "Often", "Very often")),
    "Dalc": dict(label="Alcohol on school days", short="Weekday alcohol",
                 hint="Typical use, Monday to Friday.",
                 options=scale5("Very low", "Low", "Moderate", "High", "Very high")),
    "Walc": dict(label="Alcohol at weekends", short="Weekend alcohol", hint="Typical use at weekends.",
                 options=scale5("Very low", "Low", "Moderate", "High", "Very high")),
    "health": dict(label="Current health", short="Health", hint="How you feel right now.",
                   options=scale5("Very bad", "Bad", "Okay", "Good", "Very good")),
    "famrel": dict(label="Family relations", short="Family relations",
                   hint="How good are things at home?",
                   options=scale5("Very bad", "Bad", "Okay", "Good", "Excellent")),
}

# Period grades, asked only in the "with previous grades" tab.
# The survey takes each period grade as a score out of 100. The models were trained on grades out of 20,
# so the app converts it with   grade = score / GRADE_SCALE   (for example 77 -> 15.4). Nothing is rounded.
GRADE_SCALE = 5
GRADES = {
    "G1": dict(label="First period grade (G1)", short="G1", hint="Your score for the first period, 0 to 100."),
    "G2": dict(label="Second period grade (G2)", short="G2", hint="Your score for the second period, 0 to 100."),
}

# (title, subtitle, fields, columns per row)
SECTIONS = [
    ("About you", "A few basics.", ["sex", "address", "romantic"], 3),
    ("Your studies", "Habits and history.",
     ["failures", "studytime", "absences", "activities", "internet", "reason"], 3),
    ("Family background", "Education and work at home.", ["Medu", "Fedu", "Mjob", "Fjob"], 4),
    ("Lifestyle and home life", "How you spend your time.",
     ["freetime", "goout", "Dalc", "Walc", "health", "famrel"], 3),
]

def lower_first(text: str) -> str:
    """'More than 10 hours' -> 'more than 10 hours' (leaves '2 to 5 hours' alone)."""
    return text[:1].lower() + text[1:] if text[:1].isupper() else text


# Answers a student can realistically change. dir = which way helps (+1 = a higher answer, -1 = a lower one).
# phrase() turns the target answer into one short checklist line.
ACTIONS = {
    "studytime": dict(dir=+1, phrase=lambda new: f"Study {lower_first(new)} a week"),
    "absences": dict(dir=-1, phrase=lambda new: "Miss no classes" if new == "None" else f"Miss only {new} classes"),
    "goout": dict(dir=-1, phrase=lambda new: f"Go out less ({lower_first(new)})"),
    "Dalc": dict(dir=-1, phrase=lambda new: f"Drink less on school days ({lower_first(new)})"),
    "Walc": dict(dir=-1, phrase=lambda new: f"Drink less at weekends ({lower_first(new)})"),
    "health": dict(dir=+1, phrase=lambda new: f"Look after your health (aim for {lower_first(new)})"),
}
ADVISOR_TEXT = "Talk to your advisor about the failed courses"
MIN_TIP_POINTS = 1.0  # smallest estimated change (in points) worth putting on the checklist


def option_text(field: str, code) -> str:
    return next((t for t, c in FIELDS[field]["options"] if c == code), str(code))


# ===========================================================================
# 2. Model bundles: finding, loading, checking, encoding
# ===========================================================================
def model_path(scen: str, algo: str):
    name = f"student_risk_{scen}_{algo}.joblib"
    for folder in MODEL_DIRS:
        if (folder / name).is_file():
            return folder / name
    return None


@st.cache_resource(show_spinner=False)
def load_bundle(path: str, mtime: float) -> dict:
    """Load a saved bundle. mtime is only part of the cache key, so a replaced file reloads."""
    bundle = joblib.load(path)
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"the model file is missing: {', '.join(missing)}")
    return bundle


def needed_fields(bundle: dict) -> list:
    """Survey questions the model uses (columns the notebook excluded are left out)."""
    enc = bundle["encoding"]
    skip = set(enc.get("excluded", []))
    cols = list(enc["binary_map"]) + list(enc["yes_no"]) + list(enc["numeric"]) + list(enc["nominal"])
    return [c for c in cols if c not in skip]


def nominal_levels(bundle: dict, col: str) -> list:
    prefix = col + "_"
    return [f[len(prefix):] for f in bundle["feature_names"] if f.startswith(prefix)]


def check_bundle(bundle: dict, scen: str, algo: str) -> list:
    """Problems that make this file unusable for this tab and algorithm. Empty means fine."""
    problems = []
    if bundle["algorithm"] != algo:
        problems.append(f"the file holds {bundle['algorithm']}, not {algo}.")
    if bool(bundle["use_period_grades"]) != (scen == "with_grades"):
        problems.append("the file was trained for the other scenario (with or without G1/G2).")
    if bundle["use_period_grades"] and not {"G1", "G2"} <= set(bundle["feature_names"]):
        problems.append("it should include G1 and G2 but does not.")
    enc = bundle["encoding"]
    for field in needed_fields(bundle):
        if field not in FIELDS:
            problems.append(f"the model needs '{field}', but the survey has no question for it.")
            continue
        codes = [c for _, c in FIELDS[field]["options"]]
        if field in enc["binary_map"]:
            bad = [c for c in codes if c not in enc["binary_map"][field]]
        elif field in enc["yes_no"]:
            bad = [c for c in codes if c not in ("yes", "no")]
        elif field in enc["nominal"]:
            bad = [c for c in codes if c not in nominal_levels(bundle, field)]
        else:
            bad = [c for c in codes if int(c) != c]
        if bad:
            problems.append(f"answers {bad} for '{field}' are not values the model was trained on.")
    return problems


def to_row(record: dict, bundle: dict) -> dict:
    """One student's chosen codes -> integer features, following the stored encoding rules."""
    enc = bundle["encoding"]
    skip = set(enc.get("excluded", []))
    row = {}
    for col, mapping in enc["binary_map"].items():       # two-level text -> 0/1
        if col not in skip:
            row[col] = int(mapping[record[col]])
    for col in enc["yes_no"]:                            # yes/no -> 1/0
        if col not in skip:
            row[col] = 1 if record[col] == "yes" else 0
    for col in enc["numeric"]:                           # ordered scales stay whole numbers
        if col not in skip:
            row[col] = int(record[col])
    for col in enc["nominal"]:                           # categories -> one 0/1 column per level
        if col not in skip:
            for level in nominal_levels(bundle, col):
                row[f"{col}_{level}"] = int(record[col] == level)
    if bundle["use_period_grades"]:                      # period grades keep their decimals (score / 5)
        for g in GRADES:
            row[g] = float(record[g])
    return row


def to_frame(records: list, bundle: dict) -> pd.DataFrame:
    names = list(bundle["feature_names"])
    X = pd.DataFrame([to_row(r, bundle) for r in records])
    missing = [f for f in names if f not in X.columns]
    extra = [c for c in X.columns if c not in names]
    if missing or extra:
        raise ValueError(f"encoded columns do not match the model. missing={missing} extra={extra}")
    X = X[names].copy()                                  # the model's exact column order
    for c in names:                                      # whole numbers everywhere, except the grades (e.g. 15.4)
        X[c] = X[c].astype("float64" if c in GRADES else "int64")
    return X


def risk_of(model, X: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("the model has no 'at risk' class (1)")
    return model.predict_proba(X)[:, classes.index(1)]


def predict_many(records: list, bundle: dict) -> np.ndarray:
    return risk_of(bundle["model"], to_frame(records, bundle))


# ===========================================================================
# 3. Explaining one prediction
#    Decision Tree / Random Forest: path contributions and feature importances in percentage points.
#    Logistic Regression: coefficient x standardised value, in log-odds. Never tree rules for it.
# ===========================================================================
def _tree_path_contributions(tree, X: pd.DataFrame, pos: int):
    """Walk one tree. Each split moves the risk estimate; credit that move to the split feature."""
    t = tree.tree_
    value = t.value[:, 0, :]
    p = (value / value.sum(axis=1, keepdims=True))[:, pos]
    arg = X if hasattr(tree, "feature_names_in_") else X.to_numpy(dtype=np.float32)
    nodes = sorted(tree.decision_path(arg).indices)       # root ... leaf
    contrib = np.zeros(X.shape[1])
    for parent, child in zip(nodes[:-1], nodes[1:]):
        contrib[t.feature[parent]] += p[child] - p[parent]
    return p[0], contrib


def tree_contributions(model, X: pd.DataFrame):
    """(starting risk, per-feature change) for a tree or forest. start + sum(changes) equals the risk."""
    pos = list(model.classes_).index(1)
    trees = list(getattr(model, "estimators_", [])) or ([model] if hasattr(model, "tree_") else [])
    if not trees:
        return None
    base, contrib = 0.0, np.zeros(X.shape[1])
    for tree in trees:
        b, c = _tree_path_contributions(tree, X, pos)
        base += b / len(trees)
        contrib += c / len(trees)
    return base, contrib


def linear_contributions(model, X: pd.DataFrame):
    """(log-odds of risk, per-feature log-odds contribution) for the scaled Logistic Regression pipeline."""
    scaler, lr = model.named_steps["scaler"], model.named_steps["lr"]
    contrib = lr.coef_[0] * scaler.transform(X)[0]
    return float(model.decision_function(X)[0]), contrib, float(lr.intercept_[0])


def field_of_feature(bundle: dict) -> dict:
    """Map each model column back to the question it came from (Mjob_teacher -> Mjob)."""
    fields = needed_fields(bundle) + list(GRADES)
    out = {}
    for f in bundle["feature_names"]:
        out[f] = f if f in fields else next((c for c in fields if f.startswith(c + "_")), f)
    return out


def verdict(p: float, thr: float) -> dict:
    hi = thr + (1 - thr) / 2
    if p < 0.6 * thr:
        return dict(word="Looking safe", c1="#5ea2ff", c2="#8b6cff")
    if p < thr:
        return dict(word="Some risk", c1="#ffc46b", c2="#ff8a3d")
    if p < hi:
        return dict(word="At risk", c1="#ff8a3d", c2="#ff5a3d")
    return dict(word="High risk", c1="#ff6a4d", c2="#e8284a")



def success_rates(bundle: dict, scen: str, algo: str):
    """{metric: (mean, spread or None)} from the model file, or None if the file stores no scores."""
    cv = bundle.get("metrics", {}).get("cv_mean")
    if not cv:
        return None
    ref = CV_REFERENCE.get((scen, algo), {})
    out = {}
    for key, _ in RATES:
        if key not in cv:
            continue
        mean = float(cv[key])
        spread = ref[key][1] if key in ref and abs(ref[key][0] - mean) < 0.0006 else None
        out[key] = (mean, spread)
    return out or None


def best_algo(bundles: dict):
    """The algorithm with the highest mean cross-validated BEST_BY score. None unless at least two compete."""
    scores = {a: b.get("metrics", {}).get("cv_mean", {}).get(BEST_BY) for a, b in bundles.items()}
    scores = {a: float(v) for a, v in scores.items() if v is not None}
    return max(scores, key=scores.get) if len(scores) >= 2 else None


def score(record: dict, bundle: dict) -> dict:
    """One model's answer for one student (no explanation)."""
    thr = float(bundle["threshold"])
    p = float(predict_many([record], bundle)[0])
    return dict(p=p, thr=thr, at_risk=p >= thr, verdict=verdict(p, thr))


def analyse(record: dict, bundle: dict) -> dict:
    """Score, drivers and checklist actions for one student, all from one model."""
    model = bundle["model"]
    X = to_frame([record], bundle)
    p = float(risk_of(model, X)[0])
    thr = float(bundle["threshold"])
    fields = needed_fields(bundle)
    source = field_of_feature(bundle)

    # --- what is driving this answer set
    drivers, unit = None, "pts"
    if bundle["algorithm"] == "logistic_regression":
        logit, contrib, intercept = linear_contributions(model, X)
        if abs(intercept + contrib.sum() - logit) < 1e-6:   # only show it if it adds up exactly
            unit = "log-odds"
            by_field = {}
            for feat, c in zip(bundle["feature_names"], contrib):
                by_field[source[feat]] = by_field.get(source[feat], 0.0) + float(c)
            drivers = sorted(((f, v) for f, v in by_field.items() if abs(v) >= 0.05),
                             key=lambda kv: -abs(kv[1]))[:7]
    else:
        parts = tree_contributions(model, X)
        if parts is not None:
            base, contrib = parts
            if abs(base + contrib.sum() - p) < 1e-6:        # only show it if it adds up exactly
                by_field = {}
                for feat, c in zip(bundle["feature_names"], contrib):
                    by_field[source[feat]] = by_field.get(source[feat], 0.0) + float(c) * 100
                drivers = sorted(((f, v) for f, v in by_field.items() if abs(v) >= 0.5),
                                 key=lambda kv: -abs(kv[1]))[:7]

    # --- checklist: for each changeable answer, the smallest change in the helpful direction that moves
    #     the model's estimate by at least MIN_TIP_POINTS (all candidates are scored in one batch)
    candidates = []
    for field, act in ACTIONS.items():
        if field not in fields:
            continue
        codes = [c for _, c in FIELDS[field]["options"]]
        j = min(range(len(codes)), key=lambda k: abs(codes[k] - record[field])) + act["dir"]
        while 0 <= j < len(codes):
            candidates.append((field, codes[j]))
            j += act["dir"]
    actions, done = [], set()
    if candidates:
        probs = predict_many([{**record, f: new} for f, new in candidates], bundle)
        for (field, new), q in zip(candidates, probs):
            saving = (p - float(q)) * 100
            if field not in done and saving >= MIN_TIP_POINTS:
                done.add(field)
                actions.append(dict(key=f"{field}_{new}", field=field, new=new, pts=saving,
                                    text=ACTIONS[field]["phrase"](option_text(field, new))))
    actions.sort(key=lambda a: -a["pts"])
    if drivers and "failures" in fields and record.get("failures", 0) > 0 and dict(drivers).get("failures", 0.0) > 0:
        actions.append(dict(key="advisor", field=None, new=None, pts=None, text=ADVISOR_TEXT))

    return dict(p=p, thr=thr, at_risk=p >= thr, verdict=verdict(p, thr), unit=unit,
                drivers=drivers, actions=actions, record=record, bundle=bundle)


esc = html.escape

PAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:wght@400;500;600&display=swap');
:root{--bg:#05060a;--card-top:#15171f;--card-bot:#0a0b10;--field:#0c0d13;--line:rgba(255,255,255,.07);
--text:#f1f2f6;--muted:#8a8fa0;--orange:#ff8a3d;--amber:#ffc46b;--violet:#8b6cff;--blue:#5ea2ff}
.stApp{background:var(--bg);color:var(--text);font-family:'DM Sans',system-ui,sans-serif}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],footer{display:none!important}
.block-container{max-width:1080px!important;padding:56px 24px 64px!important;position:relative;z-index:1}
/* light beam and ambient glows */
.stApp::before{content:"";position:fixed;top:0;left:50%;width:3px;height:340px;transform:translateX(-50%);z-index:0;pointer-events:none;
background:linear-gradient(#fff,rgba(150,190,255,0));filter:blur(1px);
box-shadow:0 0 40px 18px rgba(110,150,255,.45),0 0 140px 70px rgba(110,90,255,.25)}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
background:radial-gradient(circle at 0% 62%,rgba(255,120,40,.18),transparent 26%),radial-gradient(circle at 100% 14%,rgba(120,90,255,.17),transparent 28%)}
/* hero */
h1.hero{font-family:'Bricolage Grotesque',sans-serif!important;font-weight:800!important;letter-spacing:-.03em;
font-size:clamp(40px,7vw,76px)!important;line-height:1!important;text-align:center;padding:0!important;margin:0;
background:linear-gradient(180deg,#fff 30%,#9aa3c4);-webkit-background-clip:text;background-clip:text;color:transparent!important}
p.hero-sub{text-align:center;color:var(--muted)!important;margin:14px auto 28px;max-width:520px;font-size:16px;line-height:1.5}
/* progress strip */
.prog{background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:18px;padding:14px 18px;margin:0 0 8px}
.prog-top{display:flex;justify-content:space-between;font-size:14px;color:var(--muted);margin-bottom:10px}
.prog-top b{color:var(--text);font-weight:600}
.prog-bar{height:8px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.prog-bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--amber),var(--orange));transition:width .4s}
/* section headings */
.sec{margin:34px 0 14px}
.sec h2{font-family:'Bricolage Grotesque',sans-serif!important;font-size:22px!important;font-weight:700!important;letter-spacing:-.01em;margin:0!important;padding:0!important;color:var(--text)}
.sec p{color:var(--muted)!important;font-size:14px;margin:4px 0 0}
/* one card per question */
[class*="st-key-card_"]{background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:24px;
padding:20px 20px 22px!important;gap:0!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 20px 50px rgba(0,0,0,.45)}
.lbl{display:block;font-weight:600;font-size:15px;margin-bottom:4px;color:var(--text)}
.hint{color:var(--muted);font-size:13px;margin-bottom:14px;min-height:34px;line-height:1.35}
/* dropdowns */
[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:var(--field)!important;border:1px solid var(--line)!important;border-radius:14px!important;min-height:48px;transition:border-color .15s,box-shadow .15s}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div:focus-within{border-color:var(--orange)!important;box-shadow:0 0 0 3px rgba(255,138,61,.2)!important}
[data-testid="stSelectbox"] div[data-baseweb="select"] *{font-family:'DM Sans',sans-serif!important;font-size:15.5px;font-weight:500;color:var(--text)}
[data-testid="stSelectbox"] div[data-baseweb="select"] input::placeholder{color:var(--muted)!important;opacity:1}
[data-testid="stSelectbox"] div[data-baseweb="select"] svg{fill:var(--muted)}
[data-baseweb="popover"] ul[role="listbox"]{background:#12131a!important;border:1px solid var(--line);border-radius:14px}
[data-baseweb="popover"] li[role="option"]{background:transparent!important;color:var(--text)!important;font-family:'DM Sans',sans-serif}
[data-baseweb="popover"] li[role="option"]:hover,[data-baseweb="popover"] li[aria-selected="true"]{background:rgba(255,138,61,.14)!important}
/* buttons and notes */
.stButton>button{background:var(--field);color:var(--muted);border:1px dashed var(--line);border-radius:14px;padding:10px 22px;font:600 15px 'DM Sans',sans-serif}
.stButton>button:hover{color:var(--text);border-color:var(--orange)}
.note{background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:18px;padding:16px 18px;margin:12px 0;font-size:15px;line-height:1.5;color:var(--text)}
.note.warn{border-color:rgba(255,196,107,.45)}.note.err{border-color:rgba(255,106,77,.55)}
.note b{display:block;margin-bottom:4px}.note span{color:var(--muted);display:block}
p.foot{text-align:center;color:#5d6274!important;font-size:12.5px;margin-top:26px}
</style>
"""

FONT_LINK = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
             '<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800'
             '&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">')




RESULT_CSS = """
:root{--bg:#05060a;--card-top:#15171f;--card-bot:#0a0b10;--line:rgba(255,255,255,.07);--text:#f1f2f6;--muted:#8a8fa0;
--orange:#ff8a3d;--amber:#ffc46b;--violet:#8b6cff;--blue:#5ea2ff}
*{box-sizing:border-box;margin:0}
html,body{background:transparent;color:var(--text);font-family:'DM Sans',system-ui,sans-serif}
main{display:block;padding-bottom:4px}
.card{background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:24px;padding:20px 20px 22px;position:relative;overflow:hidden;
box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 20px 50px rgba(0,0,0,.45)}
.summary{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:6px 18px;margin:0 6px 12px}
.consensus{font-size:16px;color:var(--muted)}.consensus b{color:var(--text)}
.consensus .bad{color:var(--orange);font-weight:700}.consensus .ok{color:var(--blue);font-weight:700}
.legend{font-size:12.5px;color:#7b8196}.legend .star{color:var(--amber)}
/* model cards */
.models{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr))}
.models.n2{grid-template-columns:repeat(2,minmax(0,1fr))}
.models.n1{grid-template-columns:minmax(0,460px);justify-content:center}
.mcard{position:relative;overflow:hidden;background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:24px;padding:18px 18px 20px;
box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 20px 50px rgba(0,0,0,.45)}
.mcard.best{border-color:rgba(255,196,107,.7);box-shadow:0 0 0 1px rgba(255,196,107,.28),0 0 40px rgba(255,196,107,.18),0 20px 50px rgba(0,0,0,.45)}
.mcard.best::before{content:"";position:absolute;inset:0 0 auto 0;height:4px;background:linear-gradient(90deg,var(--amber),var(--orange))}
.mtop{display:flex;align-items:center;justify-content:space-between;gap:8px;min-height:30px}
.mtop h3{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:19px;letter-spacing:-.01em}
.badge{font-size:12px;font-weight:700;color:#1a0e04;background:linear-gradient(135deg,var(--amber),var(--orange));padding:4px 10px;border-radius:99px;white-space:nowrap}
.mgauge{position:relative;width:150px;height:150px;margin:14px auto 6px}.mgauge svg{width:100%;height:100%;transform:rotate(-90deg)}
.mgauge .track{stroke:rgba(255,255,255,.07)}
.mgauge .bar{animation:fill .9s cubic-bezier(.2,.8,.2,1)}
@keyframes fill{from{stroke-dashoffset:314.16}}
.mgauge .num{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.pct{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:42px;letter-spacing:-.04em;line-height:1}
.pct small{font-size:20px;color:var(--muted);font-weight:700;margin-left:2px}
.pct-lbl{color:var(--muted);font-size:12px;margin-top:3px}
.verdict{text-align:center;font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:20px;margin-top:8px}
.verdict.wait{font-family:'DM Sans',sans-serif;font-weight:500;font-size:14px;color:var(--muted)}
.decision{text-align:center;color:var(--muted);font-size:13px;margin-top:4px}.decision b{color:var(--text)}
.rates{margin-top:16px;border-top:1px solid var(--line);padding-top:12px}
.rates h4{font-size:11.5px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;margin-bottom:6px}
.rates .none{color:var(--muted);font-size:13px}
.rate{display:grid;grid-template-columns:70px 1fr auto;gap:10px;align-items:center;padding:5px 0;font-size:13.5px}
.rate span{color:var(--muted)}
.rate .bar{height:6px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.rate .bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--violet),var(--blue))}
.rate b{font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}.rate b small{color:var(--muted);font-weight:500;font-size:11.5px;margin-left:4px}
.rate.key span{color:var(--amber);font-weight:600}
.rate.key .bar i{background:linear-gradient(90deg,var(--amber),var(--orange))}
/* drivers */
.why{margin-top:14px}
.why h2{font-family:'Bricolage Grotesque',sans-serif;font-size:20px;font-weight:700;letter-spacing:-.01em}
.why p.s{color:var(--muted);font-size:14px;margin:4px 0 18px}
.row{display:grid;grid-template-columns:180px 1fr 64px;align-items:center;gap:12px;padding:11px 0;border-top:1px solid var(--line)}
.row:first-of-type{border-top:0}
.row .n{font-weight:500;font-size:15px}.row .n small{display:block;color:var(--muted);font-size:12.5px;font-weight:400;margin-top:2px}
.meter{height:8px;border-radius:99px;background:rgba(255,255,255,.06);position:relative;overflow:hidden}
.meter i{position:absolute;top:0;bottom:0;border-radius:99px}
.meter .mid{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:rgba(255,255,255,.25)}
.row .d{text-align:right;font-weight:600;font-size:14px;font-variant-numeric:tabular-nums}
.up{color:var(--orange)}.down{color:var(--blue)}
.foot{text-align:center;color:#6b7186;font-size:12.5px;line-height:1.6;margin:22px auto 4px;max-width:820px}
@media(max-width:860px){.models,.models.n2,.models.n1{grid-template-columns:minmax(0,1fr)}}
@media(max-width:520px){.row{grid-template-columns:110px 1fr 56px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

CIRC = 314.16   # circumference of the gauge ring (r = 50)

DOC_FOOT = ("Success rates come from grouped 5-fold cross-validation on past secondary-school students "
            "(UCI Student Performance data), with the same folds for every model. "
            "Accuracy: share of students classified correctly. Precision: share of \u201cat risk\u201d calls that were right. "
            "Recall: share of at-risk students caught. F1 balances precision and recall. "
            "\u201cFailing\u201d means a final grade below 10 out of 20. "
            "A statistical estimate, not a verdict. Talk to a lecturer or advisor if you are worried.")


def ring_svg(idx: int, p, v) -> str:
    track = '<circle class="track" cx="60" cy="60" r="50" fill="none" stroke-width="10"/>'
    if p is None:
        return f'<svg viewBox="0 0 120 120">{track}</svg>'
    return (f'<svg viewBox="0 0 120 120"><defs><linearGradient id="g{idx}" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0" stop-color="{v["c1"]}"/><stop offset="1" stop-color="{v["c2"]}"/></linearGradient></defs>'
            f'{track}<circle class="bar" cx="60" cy="60" r="50" fill="none" stroke="url(#g{idx})" stroke-width="10" '
            f'stroke-linecap="round" stroke-dasharray="{CIRC}" stroke-dashoffset="{CIRC * (1 - p):.1f}"/></svg>')


def rates_html(rates) -> str:
    if not rates:
        return '<div class="rates"><h4>Success rate</h4><p class="none">Not stored in this model file.</p></div>'
    rows = ""
    for key, label in RATES:
        if key not in rates:
            continue
        mean, spread = rates[key]
        extra = f"<small>\u00b1 {spread * 100:.1f}</small>" if spread is not None else ""
        rows += (f'<div class="rate{" key" if key == BEST_BY else ""}"><span>{esc(label)}</span>'
                 f'<div class="bar"><i style="width:{mean * 100:.1f}%"></i></div>'
                 f'<b>{mean * 100:.1f}%{extra}</b></div>')
    return f'<div class="rates"><h4>Success rate</h4>{rows}</div>'


def model_card_html(idx: int, name: str, rates, is_best: bool, sc) -> str:
    badge = '<span class="badge">\u2605 Best model</span>' if is_best else ""
    if sc is None:                                      # no answers yet: show the success rates only
        ring, num = ring_svg(idx, None, None), '<div class="pct">\u2013</div>'
        below = '<div class="verdict wait">Waiting for your answers</div>'
    else:
        v = sc["verdict"]
        ring = ring_svg(idx, sc["p"], v)
        num = (f'<div class="pct">{round(sc["p"] * 100)}<small>%</small></div>'
               f'<div class="pct-lbl">chance of failing</div>')
        below = (f'<div class="verdict">{esc(v["word"])}</div>'
                 f'<div class="decision">Model decision: <b>{"At Risk" if sc["at_risk"] else "Not At Risk"}</b></div>')
    return (f'<div class="mcard{" best" if is_best else ""}"><div class="mtop"><h3>{esc(name)}</h3>{badge}</div>'
            f'<div class="mgauge">{ring}<div class="num">{num}</div></div>{below}{rates_html(rates)}</div>')


def drivers_html(res: dict, is_best: bool) -> str:
    bundle = res["bundle"]
    is_pts = res["unit"] == "pts"
    rows = ""
    if res["drivers"]:
        scale = max(15.0 if is_pts else 0.5, max(abs(d) for _, d in res["drivers"]))
        for field, d in res["drivers"]:
            w = min(50.0, abs(d) / scale * 50)
            left = 50 if d >= 0 else 50 - w
            col = ("linear-gradient(90deg,#ffc46b,#ff8a3d)" if d > 0
                   else "linear-gradient(90deg,#8b6cff,#5ea2ff)")
            sign = "+" if d > 0 else "\u2212"
            value = f"{sign}{round(abs(d))} pts" if is_pts else f"{sign}{abs(d):.2f}"
            label = FIELDS[field]["short"] if field in FIELDS else GRADES[field]["short"]
            shown = option_text(field, res["record"][field]) if field in FIELDS else f'{round(res["record"][field] * GRADE_SCALE)} / 100'
            rows += (f'<div class="row"><span class="n">{esc(label)}<small>{esc(shown)}</small></span>'
                     f'<div class="meter"><span class="mid"></span>'
                     f'<i style="left:{left:.1f}%;width:{w:.1f}%;background:{col}"></i></div>'
                     f'<span class="d {"up" if d > 0 else "down"}">{value}</span></div>')
    else:
        rows = '<p class="s">A per-answer breakdown is not available for this model.</p>'
    scale_note = ("Orange pushes your risk up. Blue pulls it down. Points are percentage points." if is_pts else
                  "Orange pushes your risk up. Blue pulls it down. Values are log-odds, the scale a logistic model adds up.")
    who = f'{esc(bundle["model_name"])}{", the best model in this tab" if is_best else ""}'
    return (f'<section class="card why"><h2>What\u2019s driving this</h2>'
            f'<p class="s">Explained with the {who}. {scale_note}</p>{rows}</section>')


def predictions_document(scen: str, shown: list, bundles: dict, best, scores=None, explained=None) -> tuple:
    """The predictions panel: one card per model with its success rates (the best one highlighted),
    then what drives the explained model's answer. Returns (html document, estimated height)."""
    cards = "".join(
        model_card_html(i, ALGORITHMS[a], success_rates(bundles[a], scen, a), a == best, (scores or {}).get(a))
        for i, a in enumerate(shown))

    consensus = ""
    if scores and len(shown) > 1:
        k = sum(scores[a]["at_risk"] for a in shown)
        if k == 0:
            consensus = '<span class="consensus"><span class="ok">None</span> of the models flag you as at risk</span>'
        elif k == len(shown):
            consensus = f'<span class="consensus"><span class="bad">All {k}</span> models say At Risk</span>'
        else:
            consensus = f'<span class="consensus"><b>{k} of {len(shown)}</b> models say <span class="bad">At Risk</span></span>'
    legend = ""
    if best:
        legend = (f'<span class="legend"><span class="star">\u2605</span> Best model in this tab: {esc(ALGORITHMS[best])}'
                  f' (highest mean cross-validated {esc(dict(RATES)[BEST_BY])})</span>')
    summary = f'<div class="summary">{consensus}{legend}</div>' if (consensus or legend) else ""
    why = drivers_html(explained, explained["bundle"]["algorithm"] == best) if explained else ""

    doc = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">{FONT_LINK}'
        f'<style>{RESULT_CSS}</style></head><body><main>'
        f'{summary}<section class="models n{len(shown)}">{cards}</section>{why}'
        f'<p class="foot">{esc(DOC_FOOT)}</p></main>'
        f'<script>var m=document.querySelector("main");'
        f'function fit(){{try{{if(m.offsetHeight>50)window.frameElement.style.height=(m.offsetHeight+24)+"px"}}catch(e){{}}}}'
        f'window.addEventListener("load",fit);try{{new ResizeObserver(fit).observe(m)}}catch(e){{}}</script>'
        f'</body></html>'
    )
    n_rows = len(explained["drivers"] or []) if explained else 0
    height = 40 + 500 + ((190 + 56 * n_rows) if explained else 0) + 200
    return doc, height


# Tabs look like the reference image: a dark pill-shaped bar holding pill buttons. Each button has its own
# colour (mint for tab 1, violet for tab 2) so it stands out on the black page. Neither red nor white.
UI_CSS = """
<style>
/* ---- pill navigation: the tabs and the algorithm picker share one look, taken from the reference image.
   A dark capsule holds the choices. The chosen one is an orange pill with dark text, the others are muted text. */
[data-baseweb="tab-list"],[data-testid="stRadio"] [role="radiogroup"]{display:flex!important;flex-wrap:nowrap!important;align-items:center;gap:4px!important;
width:max-content;max-width:100%;margin:6px auto 22px!important;padding:6px!important;background:#0c0d12!important;border:1px solid rgba(255,255,255,.08);
border-radius:99px;overflow-x:auto;box-shadow:inset 0 1px 0 rgba(255,255,255,.04),0 12px 34px rgba(0,0,0,.5)}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none!important}
[data-baseweb="tab"],[data-testid="stRadio"] label[data-baseweb="radio"]{height:auto!important;min-height:0!important;margin:0!important;padding:11px 26px!important;
border-radius:99px!important;background:transparent!important;border:0!important;color:#9ea2bb!important;font-family:'DM Sans',sans-serif!important;
font-weight:600!important;font-size:15px!important;white-space:nowrap;cursor:pointer;transition:color .15s,background .15s,box-shadow .15s}
[data-baseweb="tab"] *,[data-testid="stRadio"] label[data-baseweb="radio"] *{color:inherit!important;font:inherit!important;margin:0!important}
[data-baseweb="tab"]:hover,[data-testid="stRadio"] label[data-baseweb="radio"]:hover{color:#e4e6f0!important}
[data-baseweb="tab"]:focus-visible{outline:2px solid #ffbf63!important;outline-offset:2px}
[data-baseweb="tab"][aria-selected="true"]{background:linear-gradient(165deg,#ffbf63,#ff8d3c)!important;color:#351000!important;box-shadow:0 6px 22px rgba(255,141,60,.3)}
[data-baseweb="tab-panel"]{padding-top:0!important}
/* radio only: hide the native input (the label still toggles it), hide the round dot, mark the chosen option
   (the :has rules are kept apart from the tab rules on purpose) */
[data-testid="stRadio"] label[data-baseweb="radio"] input{position:absolute!important;opacity:0!important;width:0!important;height:0!important;margin:0!important}
[data-testid="stRadio"] label[data-baseweb="radio"]>div:not(:has([data-testid="stMarkdownContainer"])){display:none!important}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked){background:linear-gradient(165deg,#ffbf63,#ff8d3c)!important;color:#351000!important;box-shadow:0 6px 22px rgba(255,141,60,.3)}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked):hover{color:#351000!important}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:focus-visible){outline:2px solid #ffbf63!important;outline-offset:2px}
/* ---- title link and grade conversion note */
.hero-link{display:block;margin-top:10px}
.hero-link a{color:#ffc46b!important;font-weight:600;font-size:14px;text-decoration:none;border-bottom:1px solid rgba(255,196,107,.4)}
.hero-link a:hover{color:#ffd9a0!important;border-bottom-color:#ffd9a0}
.conv{color:var(--muted);font-size:13px;margin-top:10px}.conv b{color:var(--text)}
/* ---- How to improve: checklist card */
[class*="st-key-improve_"]{background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:24px;
padding:22px 24px 16px!important;margin-top:14px;gap:.3rem!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 20px 50px rgba(0,0,0,.45)}
.imp-head h2{font-family:'Bricolage Grotesque',sans-serif!important;font-size:20px!important;font-weight:700!important;letter-spacing:-.01em;margin:0!important;padding:0!important;color:var(--text)}
.imp-head p{color:var(--muted)!important;font-size:14px;margin:4px 0 14px}
.proj{background:#0c0d13;border:1px solid var(--line);border-radius:16px;padding:14px 16px;margin:0 0 8px;color:var(--text);font-size:15px;line-height:1.5}
.proj-top{display:flex;justify-content:space-between;font-size:14px;color:var(--muted);margin-bottom:8px}.proj-top b{color:var(--text);font-weight:600}
.proj-bar{height:8px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.proj-bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#5eead4,#38bdf8);transition:width .4s}
.proj-est{margin-top:12px;font-size:15px;color:var(--muted)}
.proj-est b{color:var(--text);font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:22px;letter-spacing:-.02em}
.proj-est b.after{color:#5eead4}
.delta{font-weight:700;font-size:14px;margin-left:10px}.delta.good{color:#5ea2ff}.delta.bad{color:#ff8a3d}.delta.same{color:var(--muted)}
.proj-note{color:#6b7186;font-size:12.5px;margin-top:8px}
.pts-tag{text-align:right;font-weight:600;font-size:14px;color:#5ea2ff;padding-top:9px;font-variant-numeric:tabular-nums}
.pts-tag.soft{color:var(--muted);font-weight:500}
[data-testid="stCheckbox"] label p{font-size:15.5px!important;color:var(--text)!important}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"]>span:first-child{border:2px solid rgba(255,255,255,.35)!important;background:transparent!important;border-radius:7px!important}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked)>span:first-child{background:#2dd4bf!important;border-color:#2dd4bf!important}
</style>
"""


# ===========================================================================
# 5. Page
# ===========================================================================
def note(kind: str, title: str, body: str) -> None:
    st.markdown(f'<div class="note {kind}"><b>{esc(title)}</b><span>{esc(body)}</span></div>',
                unsafe_allow_html=True)


def show_document(doc: str, height: int) -> None:
    """Show an HTML document in a frame (st.iframe on current Streamlit, components.html on older ones)."""
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(doc, height=height, scrolling=True)


def widget_keys(scen: str) -> list:
    return [f"{scen}_ans_{f}" for f in FIELDS] + [f"{scen}_grade_{g}" for g in GRADES]


def reset_answers(scen: str) -> None:
    for key in widget_keys(scen):
        st.session_state[key] = None
    for key in list(st.session_state.keys()):            # untick the checklist too
        if str(key).startswith(f"chk_{scen}_"):
            st.session_state[key] = False

def question_card(scen: str, field: str) -> None:
    spec = FIELDS[field]
    with st.container(key=f"card_{scen}_{field}"):
        st.markdown(f'<span class="lbl">{esc(spec["label"])}</span><div class="hint">{esc(spec["hint"])}</div>',
                    unsafe_allow_html=True)
        st.selectbox(spec["label"], [t for t, _ in spec["options"]], index=None,
                     placeholder="Choose…", key=f"{scen}_ans_{field}", label_visibility="collapsed")


def grade_card(scen: str, field: str) -> None:
    spec = GRADES[field]
    with st.container(key=f"card_{scen}_{field}"):
        st.markdown(f'<span class="lbl">{esc(spec["label"])}</span><div class="hint">{esc(spec["hint"])}</div>',
                    unsafe_allow_html=True)
        st.number_input(spec["label"], min_value=0, max_value=100, step=1, value=None,
                        placeholder="0 to 100", key=f"{scen}_grade_{field}", label_visibility="collapsed")
        score_in = st.session_state.get(f"{scen}_grade_{field}")
        if score_in is not None:                         # show the conversion the model will use
            st.markdown(f'<div class="conv">Used by the model as <b>{score_in / GRADE_SCALE:g}</b> out of 20 '
                        f'({score_in} \u00f7 {GRADE_SCALE})</div>', unsafe_allow_html=True)


def load_models(scen: str, wanted: list) -> tuple:
    """Load the requested bundles for one tab. Returns (bundles, problems)."""
    bundles, problems = {}, []
    for algo in wanted:
        path = model_path(scen, algo)
        if path is None:
            problems.append(f"{ALGORITHMS[algo]}: student_risk_{scen}_{algo}.joblib was not found.")
            continue
        try:
            bundle = load_bundle(str(path), path.stat().st_mtime)
        except Exception as exc:  # unreadable or incomplete file: say so instead of crashing
            problems.append(f"{ALGORITHMS[algo]}: could not load {path.name} ({exc}).")
            continue
        bad = check_bundle(bundle, scen, algo)
        if bad:
            problems.append(f"{ALGORITHMS[algo]}: {' '.join(bad)}")
        else:
            bundles[algo] = bundle
    return bundles, problems



def improve_checklist(scen: str, res: dict, record: dict, is_best: bool) -> None:
    """'How to improve' as a short, working checklist. Ticking an item applies that change to the student's
    answers and asks the same model again, so the estimate below the list moves with the ticks."""
    bundle = res["bundle"]
    items = res["actions"]
    who = f'{esc(bundle["model_name"])}{" (best model)" if is_best else ""}'
    with st.container(key=f"improve_{scen}"):
        st.markdown(f'<div class="imp-head"><h2>How to improve</h2>'
                    f'<p>Tick what you plan to do. The estimate updates, using the {who}.</p></div>',
                    unsafe_allow_html=True)
        if not items:
            st.markdown('<div class="proj"><b>Nothing you can change is clearly hurting you.</b> '
                        'Keep your routine going and check back if your habits change.</div>',
                        unsafe_allow_html=True)
            return

        keys = [f"chk_{scen}_{it['key']}" for it in items]
        ticked = [it for it, k in zip(items, keys) if st.session_state.get(k)]
        changes = {it["field"]: it["new"] for it in ticked if it["field"]}
        before = res["p"]
        after = float(predict_many([{**record, **changes}], bundle)[0]) if changes else before

        if changes:
            d = round((after - before) * 100)
            kind = "good" if d < 0 else "bad" if d > 0 else "same"
            sign = "\u2212" if d < 0 else "+" if d > 0 else ""
            estimate = (f'<div class="proj-est">Estimate <b>{round(before * 100)}%</b> \u2192 '
                        f'<b class="after">{round(after * 100)}%</b>'
                        f'<span class="delta {kind}">{sign}{abs(d)} pts</span></div>'
                        f'<div class="proj-note">What-if from past patterns, not a promise.</div>')
        else:
            estimate = '<div class="proj-est">Tick an action to see how the estimate would move.</div>'
        st.markdown(f'<div class="proj"><div class="proj-top"><span><b>{len(ticked)}</b> of {len(items)} done</span></div>'
                    f'<div class="proj-bar"><i style="width:{len(ticked) / len(items) * 100:.0f}%"></i></div>{estimate}</div>',
                    unsafe_allow_html=True)

        for it, key in zip(items, keys):
            text = f"~~{it['text']}~~" if st.session_state.get(key) else it["text"]
            left, right = st.columns([5, 1])
            with left:
                st.checkbox(text, key=key)
            with right:
                tag = (f'<div class="pts-tag">\u2212{round(it["pts"])} pts</div>' if it["pts"] is not None
                       else '<div class="pts-tag soft">support</div>')
                st.markdown(tag, unsafe_allow_html=True)


def scenario_panel(scen: str) -> None:
    use_grades = scen == "with_grades"
    st.markdown(
        f'<div class="sec"><h2>{esc(SCENARIOS[scen])}</h2><p>'
        + ("Uses models trained with the two period grades, G1 and G2." if use_grades
           else "Uses models trained without G1 and G2, so only your habits and background are needed.")
        + "</p></div>", unsafe_allow_html=True)

    choice = st.radio("Algorithm", [COMPARE, *ALGORITHMS.values()], horizontal=True, key=f"{scen}_algo",
                      label_visibility="collapsed")

    # all three models are loaded in every case: their success rates decide which one is the best
    bundles, problems = load_models(scen, list(ALGORITHMS))
    if problems:
        note("warn" if bundles else "err", "Some models cannot be used", " | ".join(problems))
    if not bundles:
        return
    best = best_algo(bundles)
    chosen = None if choice == COMPARE else next(a for a, n in ALGORITHMS.items() if n == choice)
    shown = [chosen] if chosen in bundles else list(bundles)
    explained_algo = shown[0] if len(shown) == 1 else (best if best in shown else shown[0])

    any_bundle = next(iter(bundles.values()))
    fields = needed_fields(any_bundle)
    grades = list(GRADES) if use_grades else []
    st.markdown(f'<h1 class="hero" style="font-size:clamp(28px,4.5vw,44px)!important;margin-top:24px">'
                f'Answer {len(fields) + len(grades)} quick questions</h1>'
                f'<p class="hero-sub">Each answer goes through the model{"s" if len(shown) > 1 else ""} below. '
                f'{"Comparing all three uses identical answers for each model." if len(shown) > 1 else ""}</p>',
                unsafe_allow_html=True)

    # --- questions: one card per feature, grouped by section
    for title, sub, keys, ncols in SECTIONS:
        keys = [k for k in keys if k in fields]
        if not keys:
            continue
        st.markdown(f'<div class="sec"><h2>{esc(title)}</h2><p>{esc(sub)}</p></div>', unsafe_allow_html=True)
        for start in range(0, len(keys), ncols):
            cols = st.columns(ncols)
            for col, key in zip(cols, keys[start:start + ncols]):
                with col:
                    question_card(scen, key)

    if grades:
        st.markdown('<div class="sec"><h2>Previous grades</h2><p>Scores out of 100 for each period. The app divides them by 5 to get the 0 to 20 grades the models use.</p></div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for col, g in zip(cols, grades):
            with col:
                grade_card(scen, g)

    # --- turn the chosen text into model codes
    answers = {f: st.session_state.get(f"{scen}_ans_{f}") for f in fields}
    grade_vals = {g: st.session_state.get(f"{scen}_grade_{g}") for g in grades}
    total = len(answers) + len(grade_vals)
    done = sum(v is not None for v in [*answers.values(), *grade_vals.values()])
    left = total - done
    st.markdown('<div class="sec"><h2>Your estimate</h2></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="prog"><div class="prog-top"><b>{done} of {total} answered</b>'
                f'<span>{"All set" if not left else f"{left} to go"}</span></div>'
                f'<div class="prog-bar"><i style="width:{done / total * 100:.0f}%"></i></div></div>',
                unsafe_allow_html=True)

    if left:
        note("", "Answer every question to see your estimate",
             "Nothing is assumed for you: a skipped question would silently change the result. "
             "The success rates below are already available.")
        doc, height = predictions_document(scen, shown, bundles, best)
        show_document(doc, height)
    else:
        record = {f: next(c for t, c in FIELDS[f]["options"] if t == answers[f]) for f in fields}
        record.update({g: v / GRADE_SCALE for g, v in grade_vals.items()})   # score out of 100 -> grade out of 20
        try:
            scores = {a: score(record, bundles[a]) for a in shown}
            res = analyse(record, bundles[explained_algo])
        except Exception as exc:  # report unexpected model or input trouble, do not crash
            note("err", "The prediction failed", str(exc))
        else:
            doc, height = predictions_document(scen, shown, bundles, best, scores, res)
            show_document(doc, height)
            improve_checklist(scen, res, record, explained_algo == best)

    if done:
        st.button("Start over", on_click=reset_answers, args=(scen,), key=f"{scen}_reset")
    st.markdown('<p class="foot">Absences are asked in bands; the model uses the middle whole number of the band you pick.</p>',
                unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Am I going to fail?", page_icon="\U0001F4C9", layout="wide")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    st.markdown(UI_CSS, unsafe_allow_html=True)
    st.markdown('<h1 class="hero">Am I going to fail?</h1>'
                '<p class="hero-sub">Pick a tab, answer the quick questions and compare three trained models, '
                'plus what to change first.'
                f'<span class="hero-link"><a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">'
                'github.com/LunarWorkshopRep/Am-i-going-to-fail</a></span></p>', unsafe_allow_html=True)

    tab_a, tab_b = st.tabs([TAB_LABELS["without_grades"], TAB_LABELS["with_grades"]])
    with tab_a:
        scenario_panel("without_grades")
    with tab_b:
        scenario_panel("with_grades")


if __name__ == "__main__":
    main()
