"""Am I going to fail? A survey that runs the trained student-risk model.

Run:  streamlit run app_survey.py

It loads the model bundle exported by AI_updated_5.ipynb (best_student_risk_model.joblib,
or a browser-renamed copy such as "best_student_risk_model(1).joblib") from the folder
next to this file. The model is never retrained here.

Every question is a dropdown with plain-text answers. Each answer carries the code the
model was trained on, and the app turns the chosen codes into the integer feature row
(binary 0/1, whole numbers, one-hot columns) using the encoding rules stored in the bundle.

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
import streamlit.components.v1 as components

MODEL_GLOB = "best_student_risk_model*.joblib"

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

# (title, subtitle, fields, columns per row)
SECTIONS = [
    ("About you", "A few basics.", ["sex", "address", "romantic"], 3),
    ("Your studies", "Habits and history.",
     ["failures", "studytime", "absences", "activities", "internet", "reason"], 3),
    ("Family background", "Education and work at home.", ["Medu", "Fedu", "Mjob", "Fjob"], 4),
    ("Lifestyle and home life", "How you spend your time.",
     ["freetime", "goout", "Dalc", "Walc", "health", "famrel"], 3),
]

# Answers a student can realistically change, and which direction helps (+1 = higher answer).
ACTIONS = {
    "studytime": dict(dir=+1, title="Add focused study blocks",
                      body="Two 45-minute blocks with your phone in another room beat one long, distracted session."),
    "absences": dict(dir=-1, title="Show up more often",
                     body="Missed classes add up. Check your timetable weekly and tell your lecturer early if something is in the way."),
    "goout": dict(dir=-1, title="Balance your social time",
                  body="Keep going out, but block study hours first, especially in the days before a test."),
    "Dalc": dict(dir=-1, title="Keep school days clear",
                 body="Alcohol on school days costs focus and sleep. Save it for the weekend, in moderation."),
    "Walc": dict(dir=-1, title="Go easier at weekends",
                 body="Heavy weekends spill into Monday. Try holding back in the run-up to deadlines."),
    "health": dict(dir=+1, title="Look after your health",
                   body="Sleep, food and movement come first. Campus health and counselling services are there if you need them."),
}
MIN_TIP_POINTS = 1.0  # smallest estimated change worth showing as a tip


def option_text(field: str, code) -> str:
    return next((t for t, c in FIELDS[field]["options"] if c == code), str(code))


# ===========================================================================
# 2. Model bundle: loading, checking, encoding
# ===========================================================================
REQUIRED_BUNDLE_KEYS = ("model", "feature_names", "encoding", "threshold")


def find_model_file():
    """Newest best_student_risk_model*.joblib next to this file (or in the working folder)."""
    hits = []
    for folder in {Path(__file__).resolve().parent, Path.cwd()}:
        hits += list(folder.glob(MODEL_GLOB))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


@st.cache_resource(show_spinner=False)
def load_bundle(path: str, mtime: float) -> dict:
    """Load the saved bundle. mtime is only part of the cache key, so a new file reloads."""
    bundle = joblib.load(path)
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"the model file is missing: {', '.join(missing)}")
    return bundle


def needed_fields(bundle: dict) -> list:
    """Raw inputs the model uses (columns the notebook excluded are left out)."""
    enc = bundle["encoding"]
    skip = set(enc.get("excluded", []))
    cols = list(enc["binary_map"]) + list(enc["yes_no"]) + list(enc["numeric"]) + list(enc["nominal"])
    return [c for c in cols if c not in skip]


def nominal_levels(bundle: dict, col: str) -> list:
    prefix = col + "_"
    return [f[len(prefix):] for f in bundle["feature_names"] if f.startswith(prefix)]


def check_form_matches_model(bundle: dict) -> list:
    """Return problems that make the survey unusable with this model. Empty means fine."""
    problems = []
    enc = bundle["encoding"]
    if bundle.get("use_period_grades"):
        problems.append("This model was trained with the period grades G1 and G2, which a survey "
                        "cannot collect. Re-export the model with USE_PERIOD_GRADES = False.")
    for field in needed_fields(bundle):
        if field not in FIELDS:
            problems.append(f"The model needs '{field}', but the survey has no question for it.")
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
            problems.append(f"Answers {bad} for '{field}' are not values the model was trained on.")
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
    return row


def to_frame(records: list, bundle: dict) -> pd.DataFrame:
    names = list(bundle["feature_names"])
    X = pd.DataFrame([to_row(r, bundle) for r in records])
    missing = [f for f in names if f not in X.columns]
    extra = [c for c in X.columns if c not in names]
    if missing or extra:
        raise ValueError(f"encoded columns do not match the model. missing={missing} extra={extra}")
    return X[names].astype("int64")                      # the model's exact column order


def risk_of(model, X: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("the model has no 'at risk' class (1)")
    return model.predict_proba(X)[:, classes.index(1)]


def predict_many(records: list, bundle: dict) -> np.ndarray:
    return risk_of(bundle["model"], to_frame(records, bundle))


# ===========================================================================
# 3. Explaining one prediction (works for a Decision Tree or a Random Forest)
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
    """Return (starting risk, per-feature change). start + sum(changes) equals the model's risk.
    Returns None for a model type this cannot explain."""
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


def field_of_feature(bundle: dict) -> dict:
    """Map each model column back to the question it came from (Mjob_teacher -> Mjob)."""
    fields = needed_fields(bundle)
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


def analyse(record: dict, bundle: dict) -> dict:
    model = bundle["model"]
    thr = float(bundle["threshold"])
    X = to_frame([record], bundle)
    p = float(risk_of(model, X)[0])
    fields = needed_fields(bundle)

    # --- what is driving this answer set (points = percentage points of risk)
    drivers = None
    parts = tree_contributions(model, X)
    if parts is not None:
        base, contrib = parts
        if abs(base + contrib.sum() - p) < 1e-6:          # only show it if it adds up exactly
            source = field_of_feature(bundle)
            by_field = {}
            for feat, c in zip(bundle["feature_names"], contrib):
                by_field[source[feat]] = by_field.get(source[feat], 0.0) + float(c) * 100
            drivers = sorted(((f, v) for f, v in by_field.items() if abs(v) >= 0.5),
                             key=lambda kv: -abs(kv[1]))[:7]

    # --- one-step changes the student could make, scored with the model in one batch
    tips, variants = [], []
    for field, act in ACTIONS.items():
        if field not in fields:
            continue
        codes = [c for _, c in FIELDS[field]["options"]]
        here = min(range(len(codes)), key=lambda k: abs(codes[k] - record[field]))  # nearest answer
        j = here + act["dir"]
        if 0 <= j < len(codes):
            variants.append((field, codes[j]))
    if variants:
        probs = predict_many([{**record, f: c} for f, c in variants], bundle)
        for (field, new_code), q in zip(variants, probs):
            saving = (p - float(q)) * 100
            if saving >= MIN_TIP_POINTS:
                act = ACTIONS[field]
                tips.append(dict(title=act["title"], body=act["body"], pts=saving,
                                 note=f"Moving from \u201c{option_text(field, codes[here])}\u201d to "
                                      f"\u201c{option_text(field, new_code)}\u201d could lower the estimate by about "
                                      f"{round(saving)} pts"))
    if drivers and "failures" in fields and record.get("failures", 0) > 0:
        d = dict(drivers).get("failures", 0.0)
        if d >= MIN_TIP_POINTS:
            tips.append(dict(title="Talk to your advisor early",
                             body="Past failed courses are a strong signal. Ask about a catch-up plan, tutoring or resit support before the next assessment.",
                             pts=d, note=f"Adds about {round(d)} pts to your estimate"))
    tips.sort(key=lambda t: -t["pts"])

    return dict(p=p, thr=thr, at_risk=p >= thr, verdict=verdict(p, thr),
                drivers=drivers, tips=tips, record=record)


# ===========================================================================
# 4. Look and feel (the app.py style): page CSS and the result document
# ===========================================================================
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

RESULT_CSS = """
:root{--bg:#05060a;--card-top:#15171f;--card-bot:#0a0b10;--line:rgba(255,255,255,.07);--text:#f1f2f6;--muted:#8a8fa0;
--orange:#ff8a3d;--amber:#ffc46b;--violet:#8b6cff;--blue:#5ea2ff;--risk:#5ea2ff}
*{box-sizing:border-box;margin:0}
html,body{background:transparent;color:var(--text);font-family:'DM Sans',system-ui,sans-serif}
main{display:block;padding-bottom:4px}
.card{background:linear-gradient(165deg,var(--card-top),var(--card-bot));border:1px solid var(--line);border-radius:24px;padding:20px 20px 22px;position:relative;overflow:hidden;
box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 20px 50px rgba(0,0,0,.45)}
.result{display:grid;grid-template-columns:340px 1fr;gap:14px}
.gauge-card{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:28px 20px}
.gauge-card::before{content:"";position:absolute;inset:auto -20% -50% -20%;height:80%;background:radial-gradient(ellipse at center,var(--risk),transparent 65%);opacity:.22}
.gauge{position:relative;width:220px;height:220px}.gauge svg{width:100%;height:100%;transform:rotate(-90deg)}
.gauge .track{stroke:rgba(255,255,255,.07)}
.gauge .bar{animation:fill .9s cubic-bezier(.2,.8,.2,1)}
@keyframes fill{from{stroke-dashoffset:326.7}}
.gauge .num{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.pct{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:60px;letter-spacing:-.04em;line-height:1}
.pct small{font-size:28px;color:var(--muted);font-weight:700;margin-left:2px}
.pct-lbl{color:var(--muted);font-size:14px;margin-top:4px}
.verdict{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:22px;margin-top:18px;position:relative}
.decision{color:var(--muted);font-size:13.5px;margin-top:6px;position:relative}.decision b{color:var(--text)}
.why h2,.improve h2{font-family:'Bricolage Grotesque',sans-serif;font-size:20px;font-weight:700;letter-spacing:-.01em}
.why p.s,.improve p.s{color:var(--muted);font-size:14px;margin:4px 0 18px}
.row{display:grid;grid-template-columns:180px 1fr 64px;align-items:center;gap:12px;padding:11px 0;border-top:1px solid var(--line)}
.row:first-of-type{border-top:0}
.row .n{font-weight:500;font-size:15px}.row .n small{display:block;color:var(--muted);font-size:12.5px;font-weight:400;margin-top:2px}
.meter{height:8px;border-radius:99px;background:rgba(255,255,255,.06);position:relative;overflow:hidden}
.meter i{position:absolute;top:0;bottom:0;border-radius:99px}
.meter .mid{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:rgba(255,255,255,.25)}
.row .d{text-align:right;font-weight:600;font-size:14px;font-variant-numeric:tabular-nums}
.up{color:var(--orange)}.down{color:var(--blue)}.flat{color:var(--muted)}
.improve{margin-top:14px}
.tips{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.tip{background:#0c0d13;border:1px solid var(--line);border-radius:18px;padding:16px}
.tip b{display:block;font-size:15px;margin-bottom:6px}.tip span{color:var(--muted);font-size:14px;line-height:1.45;display:block}
.tip em{display:block;margin-top:10px;font-style:normal;font-size:13px;font-weight:600;color:var(--blue);line-height:1.4}
.tip.good{border-color:rgba(94,162,255,.3)}
.foot{text-align:center;color:#6b7186;font-size:12.5px;line-height:1.6;margin:22px auto 4px;max-width:760px}
@media(max-width:860px){.result{grid-template-columns:1fr}}
@media(max-width:520px){.row{grid-template-columns:110px 1fr 56px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

FONT_LINK = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
             '<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800'
             '&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">')


def footer_text(bundle: dict) -> str:
    name = esc(str(bundle.get("model_name", "model")))
    hold = bundle.get("metrics", {}).get("holdout", {})
    bits = [f"Model: {name}, trained on secondary-school students from the UCI Student Performance data. "
            "\u201cFailing\u201d means a final grade below 10 out of 20."]
    if hold.get("Recall") is not None and hold.get("Precision") is not None:
        bits.append(f"On held-back test students it caught about {float(hold['Recall']) * 100:.0f}% of those who were at risk, "
                    f"and {float(hold['Precision']) * 100:.0f}% of its \u201cat risk\u201d calls were right.")
    bits.append("A statistical estimate, not a verdict. Talk to a lecturer or advisor if you are worried.")
    return " ".join(bits)


def result_document(res: dict, bundle: dict) -> tuple:
    """Return (html document, estimated height) for the result panel."""
    p, thr, v = res["p"], res["thr"], res["verdict"]
    pct = int(round(p * 100))
    offset = 326.7 * (1 - p)
    decision = "At Risk" if res["at_risk"] else "Not At Risk"

    rows = ""
    if res["drivers"]:
        scale = max(15.0, max(abs(d) for _, d in res["drivers"]))
        for field, d in res["drivers"]:
            w = min(50.0, abs(d) / scale * 50)
            left = 50 if d >= 0 else 50 - w
            col = ("linear-gradient(90deg,#ffc46b,#ff8a3d)" if d > 0
                   else "linear-gradient(90deg,#8b6cff,#5ea2ff)")
            cls = "up" if d > 0 else "down"
            sign = "+" if d > 0 else "\u2212"
            rows += (f'<div class="row"><span class="n">{esc(FIELDS[field]["short"])}'
                     f'<small>{esc(option_text(field, res["record"][field]))}</small></span>'
                     f'<div class="meter"><span class="mid"></span>'
                     f'<i style="left:{left:.1f}%;width:{w:.1f}%;background:{col}"></i></div>'
                     f'<span class="d {cls}">{sign}{round(abs(d))} pts</span></div>')
    else:
        rows = '<p class="s">A per-answer breakdown is not available for this model type.</p>'

    if res["tips"]:
        tips = "".join(f'<div class="tip"><b>{esc(t["title"])}</b><span>{esc(t["body"])}</span>'
                       f'<em>{esc(t["note"])}</em></div>' for t in res["tips"])
    else:
        tips = ('<div class="tip good"><b>Nothing you can change is clearly hurting you</b>'
                '<span>Keep your study routine going and check back if your habits change.</span></div>')

    doc = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">{FONT_LINK}'
        f'<style>{RESULT_CSS}:root{{--risk:{v["c2"]}}}</style></head><body><main>'
        f'<section class="result"><div class="card gauge-card"><div class="gauge">'
        f'<svg viewBox="0 0 120 120"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{v["c1"]}"/><stop offset="1" stop-color="{v["c2"]}"/></linearGradient></defs>'
        f'<circle class="track" cx="60" cy="60" r="52" fill="none" stroke-width="9"/>'
        f'<circle class="bar" cx="60" cy="60" r="52" fill="none" stroke="url(#g)" stroke-width="9" '
        f'stroke-linecap="round" stroke-dasharray="326.7" stroke-dashoffset="{offset:.1f}"/></svg>'
        f'<div class="num"><div class="pct">{pct}<small>%</small></div><div class="pct-lbl">chance of failing</div></div></div>'
        f'<div class="verdict">{esc(v["word"])}</div>'
        f'<div class="decision">Model decision: <b>{decision}</b> (cut-off {thr * 100:.0f}%)</div></div>'
        f'<div class="card why"><h2>What\u2019s driving this</h2>'
        f'<p class="s">Orange pushes your risk up. Blue pulls it down. Points are percentage points.</p>{rows}</div></section>'
        f'<section class="card improve"><h2>How to improve</h2>'
        f'<p class="s">Ordered by how much each change could lower the estimate. These are patterns in past students, not guarantees.</p>'
        f'<div class="tips">{tips}</div></section>'
        f'<p class="foot">{footer_text(bundle)}</p></main>'
        f'<script>var m=document.querySelector("main");'
        f'function fit(){{try{{window.frameElement.style.height=(m.offsetHeight+24)+"px"}}catch(e){{}}}}'
        f'window.addEventListener("load",fit);try{{new ResizeObserver(fit).observe(m)}}catch(e){{}}</script>'
        f'</body></html>'
    )
    n_rows = len(res["drivers"] or [])
    top = max(440, 120 + 56 * n_rows)
    height = top + 150 + math.ceil(max(len(res["tips"]), 1) / 3) * 150 + 130
    return doc, height


# ===========================================================================
# 5. Page
# ===========================================================================
def note(kind: str, title: str, body: str) -> None:
    st.markdown(f'<div class="note {kind}"><b>{esc(title)}</b><span>{esc(body)}</span></div>',
                unsafe_allow_html=True)


def reset_answers() -> None:
    for field in FIELDS:
        st.session_state[f"ans_{field}"] = None


def question_card(field: str) -> None:
    spec = FIELDS[field]
    with st.container(key=f"card_{field}"):
        st.markdown(f'<span class="lbl">{esc(spec["label"])}</span><div class="hint">{esc(spec["hint"])}</div>',
                    unsafe_allow_html=True)
        st.selectbox(spec["label"], [t for t, _ in spec["options"]], index=None,
                     placeholder="Choose\u2026", key=f"ans_{field}", label_visibility="collapsed")


def main() -> None:
    st.set_page_config(page_title="Am I going to fail?", page_icon="\U0001F4C9", layout="wide")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)

    path = find_model_file()
    if path is None:
        st.markdown('<h1 class="hero">Am I going to fail?</h1>', unsafe_allow_html=True)
        note("err", "Model file not found",
             f"Put best_student_risk_model.joblib (exported by the notebook) in {Path(__file__).resolve().parent} "
             "and reload this page.")
        return
    try:
        bundle = load_bundle(str(path), path.stat().st_mtime)
        problems = check_form_matches_model(bundle)
    except Exception as exc:  # unreadable or incomplete file: say so instead of crashing
        st.markdown('<h1 class="hero">Am I going to fail?</h1>', unsafe_allow_html=True)
        note("err", f"Could not load {path.name}", str(exc))
        return

    fields = needed_fields(bundle)
    st.markdown(f'<h1 class="hero">Am I going to fail?</h1><p class="hero-sub">Answer {len(fields)} quick questions '
                'and get an honest estimate from a trained model, plus what to change first.</p>',
                unsafe_allow_html=True)
    if problems:
        note("err", "The survey and the model do not match", " ".join(problems))
        return
    import sklearn
    if bundle.get("sklearn_version") and bundle["sklearn_version"] != sklearn.__version__:
        note("warn", "scikit-learn version differs",
             f"The model was saved with {bundle['sklearn_version']}; this app runs {sklearn.__version__}. "
             "Install the same version if results look wrong.")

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
                    question_card(key)

    # --- turn the chosen text into model codes
    answers = {f: st.session_state.get(f"ans_{f}") for f in fields}
    done = sum(a is not None for a in answers.values())
    left = len(fields) - done
    st.markdown('<div class="sec"><h2>Your estimate</h2></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="prog"><div class="prog-top"><b>{done} of {len(fields)} answered</b>'
                f'<span>{"All set" if not left else f"{left} to go"}</span></div>'
                f'<div class="prog-bar"><i style="width:{done / len(fields) * 100:.0f}%"></i></div></div>',
                unsafe_allow_html=True)

    if left:
        note("", "Answer every question to see your estimate",
             "Nothing is assumed for you: a skipped question would silently change the result.")
    else:
        record = {f: next(c for t, c in FIELDS[f]["options"] if t == answers[f]) for f in fields}
        try:
            res = analyse(record, bundle)
        except Exception as exc:  # report unexpected model or input trouble, do not crash
            note("err", "The prediction failed", str(exc))
        else:
            doc, height = result_document(res, bundle)
            components.html(doc, height=height, scrolling=True)

    if done:
        st.button("Start over", on_click=reset_answers, key="reset")
    st.markdown('<p class="foot">Absences are asked in bands; the model uses the middle whole number of the band you pick.</p>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
