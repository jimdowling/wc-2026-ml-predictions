"""
WC2026 Match Result — Training Pipeline
════════════════════════════════════════
Feature view
  • wc2026_qualified_teams_matches  (all columns, label = result_for_qualified_team)
  • joined with wc2026_qualified_teams_match_ratings  (Elo + FIFA pre-match columns only)
  • join key: (qualified_team, match_id)

Model features (pre-match only — no score leakage)
  • Elo and FIFA rank/points for both sides  (12 numerics)
  • neutral  (bool → int)
  • is_home  (derived: whether the qualified team played at home)
  • elo_diff, fifa_points_diff, fifa_rank_diff  (derived differentials)

Split  (per-team time-series)
  • Test  → the 2 most recent matches of EVERY qualified team
            (match_number_recent_to_old ∈ {1, 2})  → 48 teams × 2 = 96 rows
  • Train → each team's older matches (match_number_recent_to_old ≥ 3)  → 624 rows

Model:  XGBoost multi-class classifier  (L=0, D=1, W=2)

Artefacts saved to Hopsworks model registry:
  • xgb_model.pkl
  • feature_importance.png
  • class_distribution.png
  • confusion_matrix.png      (seaborn)
  • roc_curve.png             (seaborn, one-vs-rest)
  • metrics dict  (accuracy, weighted/macro F1, macro/weighted ROC-AUC)
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend before any other plt import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

import hopsworks

warnings.filterwarnings("ignore", category=UserWarning)

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_DIR   = "/hopsfs/Users/meb10000/wc2026_match_result_model"
LABEL_COL   = "result_for_qualified_team"
LABEL_MAP   = {"L": 0, "D": 1, "W": 2}          # encode outcomes for XGBoost
LABEL_NAMES = ["L", "D", "W"]                    # ordered by encoded value
TEST_RECENT_N = 2                                # most-recent matches per team → test

# Columns present only in the ratings FG (not duplicated in matches FG)
RATING_COLS = [
    "home_elo_pre_match",              "away_elo_pre_match",
    "home_fifa_rank_pre_match",        "home_fifa_points_pre_match",
    "home_fifa_release_date",          "home_fifa_status",
    "away_fifa_rank_pre_match",        "away_fifa_points_pre_match",
    "away_fifa_release_date",          "away_fifa_status",
    "qualified_team_elo_pre_match",    "opponent_elo_pre_match",
    "qualified_team_fifa_rank_pre_match",  "qualified_team_fifa_points_pre_match",
    "opponent_fifa_rank_pre_match",    "opponent_fifa_points_pre_match",
    "elo_method",  "fifa_ranking_source_url",  "fifa_source_cutoff_date",  "rating_notes",
]

# Pre-match numeric features safe for the model (no outcome leakage)
NUMERIC_FEATURES = [
    "home_elo_pre_match",              "away_elo_pre_match",
    "home_fifa_rank_pre_match",        "home_fifa_points_pre_match",
    "away_fifa_rank_pre_match",        "away_fifa_points_pre_match",
    "qualified_team_elo_pre_match",    "opponent_elo_pre_match",
    "qualified_team_fifa_rank_pre_match",  "qualified_team_fifa_points_pre_match",
    "opponent_fifa_rank_pre_match",    "opponent_fifa_points_pre_match",
]

# Final model feature list (numeric + engineered)
MODEL_FEATURES = NUMERIC_FEATURES + [
    "neutral",
    "is_home",
    "elo_diff",
    "fifa_points_diff",
    "fifa_rank_diff",
]

CLASS_COLORS = {"W": "#2ecc71", "D": "#3498db", "L": "#e74c3c"}

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer pre-match differential features (no outcome info used)."""
    df = df.copy()
    df["is_home"] = (df["home_team"] == df["qualified_team"]).astype(int)
    df["elo_diff"]         = df["qualified_team_elo_pre_match"]         - df["opponent_elo_pre_match"]
    df["fifa_points_diff"] = df["qualified_team_fifa_points_pre_match"] - df["opponent_fifa_points_pre_match"]
    df["fifa_rank_diff"]   = df["opponent_fifa_rank_pre_match"]         - df["qualified_team_fifa_rank_pre_match"]
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix used for training / inference (no leakage cols)."""
    df = add_derived_features(df)
    if df["neutral"].dtype == object:
        df["neutral"] = (df["neutral"].astype(str).str.lower() == "true").astype(int)
    else:
        df["neutral"] = df["neutral"].astype(int)
    return df[MODEL_FEATURES].copy()


def savefig(name: str) -> str:
    path = os.path.join(MODEL_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓  {name}")
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Connect
# ═══════════════════════════════════════════════════════════════════════════════

project = hopsworks.login()
fs = project.get_feature_store()
mr = project.get_model_registry()

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Feature View
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 2: Feature view ──────────────────────────────────────────────────")
matches_fg = fs.get_feature_group("wc2026_qualified_teams_matches",       version=1)
ratings_fg = fs.get_feature_group("wc2026_qualified_teams_match_ratings", version=1)

query = matches_fg.select_all().join(
    ratings_fg.select(RATING_COLS),
    on=["qualified_team", "match_id"],
)

fv = fs.get_or_create_feature_view(
    name="wc2026_match_result_fv",
    version=1,
    description=(
        "Match context (all columns) + pre-match Elo/FIFA ratings per WC2026 qualified "
        "team.  Label: result_for_qualified_team (W / D / L)."
    ),
    query=query,
    labels=[LABEL_COL],
)
print(f"Feature view ready:  {fv.name}  v{fv.version}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Read all training data
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 3: Read training data ────────────────────────────────────────────")
X_all, y_all = fv.training_data(
    description="WC2026 match result — full dataset, per-team time-series split in code",
    event_time=True,       # include 'date' in X for diagnostics
)
td_version = fv.get_last_accessed_training_dataset()
print(f"  {len(X_all)} rows  ×  {X_all.shape[1]} feature columns")
print(f"  Training dataset version: {td_version}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Per-team time-series split: 2 most recent matches of every team → test
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 4: Per-team time-series split ────────────────────────────────────")
X_all["date"] = pd.to_datetime(X_all["date"], errors="coerce")

# match_number_recent_to_old == 1 is the most recent match for that team.
recent = X_all["match_number_recent_to_old"]
is_test = recent <= TEST_RECENT_N

X_train_raw, X_test_raw = X_all[~is_test].copy(), X_all[is_test].copy()
y_train_raw, y_test_raw = y_all[~is_test], y_all[is_test]

n_teams = X_all["qualified_team"].nunique()
print(f"  Qualified teams           : {n_teams}")
print(f"  Test  (most recent {TEST_RECENT_N}/team): {len(X_test_raw):>4d} rows "
      f"({X_test_raw['date'].min().date()} → {X_test_raw['date'].max().date()})")
print(f"  Train (older matches)     : {len(X_train_raw):>4d} rows "
      f"({X_train_raw['date'].min().date()} → {X_train_raw['date'].max().date()})")

# Sanity check: every team should contribute exactly TEST_RECENT_N test rows
per_team = X_test_raw["qualified_team"].value_counts()
if not (per_team == TEST_RECENT_N).all():
    print(f"  ⚠ note: some teams have ≠ {TEST_RECENT_N} recent matches:\n"
          f"    {per_team[per_team != TEST_RECENT_N].to_dict()}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Build feature matrices (drop leakage / identifier columns)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Excluded from the model:
#   home_score, away_score, qualified_team_score, opponent_score  → direct leakage
#   match_id, result_index, match_number_recent_to_old            → identifiers
#   home_team, away_team, qualified_team, opponent                → strings (strength
#                                                                    captured by ratings)
#   tournament, city, country, urls, notes, *_status, *_date      → metadata / free text

X_train = build_feature_matrix(X_train_raw)
X_test  = build_feature_matrix(X_test_raw)

y_train = y_train_raw.squeeze().map(LABEL_MAP)
y_test  = y_test_raw.squeeze().map(LABEL_MAP)

print(f"\n  Train label distribution: "
      f"{y_train.map({v: k for k, v in LABEL_MAP.items()}).value_counts().to_dict()}")
print(f"  Test  label distribution: "
      f"{y_test.map({v: k for k, v in LABEL_MAP.items()}).value_counts().to_dict()}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Train XGBoost
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 6: Train XGBoost ─────────────────────────────────────────────────")
clf = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    eval_metric="mlogloss",
    random_state=42,
)
clf.fit(X_train, y_train, eval_set=[(X_train, y_train)], verbose=False)
print("  Model trained ✓")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Evaluate on the 96-match test set
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 7: Evaluation ────────────────────────────────────────────────────")
y_pred  = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)          # shape (96, 3)

acc = accuracy_score(y_test, y_pred)
report_dict = classification_report(
    y_test, y_pred, labels=[0, 1, 2], target_names=LABEL_NAMES,
    zero_division=0, output_dict=True,
)
print(classification_report(
    y_test, y_pred, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0,
))

# Multi-class ROC-AUC (one-vs-rest)
try:
    macro_auc    = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    weighted_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
except ValueError as e:
    print(f"  ⚠ ROC-AUC could not be computed: {e}")
    macro_auc = weighted_auc = float("nan")

print(f"  Test accuracy   : {acc:.1%}  (on {len(y_test)} samples)")
print(f"  Macro ROC-AUC   : {macro_auc:.3f}")
print(f"  Weighted ROC-AUC: {weighted_auc:.3f}")

metrics = {
    "test_accuracy":    round(float(acc), 4),
    "test_samples":     int(len(y_test)),
    "train_samples":    int(len(y_train)),
    "weighted_f1":      round(float(report_dict["weighted avg"]["f1-score"]), 4),
    "macro_f1":         round(float(report_dict["macro avg"]["f1-score"]), 4),
    "macro_roc_auc":    round(float(macro_auc), 4),
    "weighted_roc_auc": round(float(weighted_auc), 4),
}

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8 — Plots (seaborn)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 8: Saving plots ──────────────────────────────────────────────────")

# 8a — Feature importance
importances = pd.Series(clf.feature_importances_, index=MODEL_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(x=importances.values, y=importances.index, color="steelblue", ax=ax)
ax.set_title("XGBoost Feature Importance", fontsize=13)
ax.set_xlabel("Importance (gain)")
savefig("feature_importance.png")

# 8b — Training label distribution
label_counts = (
    y_train.map({v: k for k, v in LABEL_MAP.items()}).value_counts().reindex(["W", "D", "L"])
)
fig, ax = plt.subplots(figsize=(5, 4))
sns.barplot(x=label_counts.index, y=label_counts.values,
            palette=[CLASS_COLORS[l] for l in label_counts.index], ax=ax)
ax.set_title("Training Set — Label Distribution", fontsize=13)
ax.set_ylabel("Matches")
for i, v in enumerate(label_counts.values):
    ax.text(i, v + 2, str(int(v)), ha="center", fontsize=10)
savefig("class_distribution.png")

# 8c — Confusion matrix (seaborn heatmap, counts + row-normalised annotation)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
annot = np.array([[f"{c}\n({p:.0%})" for c, p in zip(crow, prow)]
                  for crow, prow in zip(cm, cm_norm)])
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=True, square=True,
            linewidths=0.5, linecolor="white",
            xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix  (test n = {len(y_test)})", fontsize=13)
savefig("confusion_matrix.png")

# 8d — ROC curve (one-vs-rest, per class) with seaborn styling
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
palette = sns.color_palette("Set2", 3)
fig, ax = plt.subplots(figsize=(7, 6))
for i, cls in enumerate(LABEL_NAMES):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    cls_auc = auc(fpr, tpr)
    sns.lineplot(x=fpr, y=tpr, ax=ax, color=palette[i], linewidth=2,
                 label=f"{cls}  (AUC = {cls_auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
ax.set_xlim(-0.01, 1.0)
ax.set_ylim(0.0, 1.02)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title(f"ROC Curve — One-vs-Rest  (macro AUC = {macro_auc:.3f})", fontsize=13)
ax.legend(loc="lower right", title="Outcome")
savefig("roc_curve.png")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9 — Save model artefacts locally
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 9: Save model artefacts ──────────────────────────────────────────")
joblib.dump(clf, os.path.join(MODEL_DIR, "xgb_model.pkl"))
print("  ✓  xgb_model.pkl")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10 — Register in Hopsworks Model Registry
# ═══════════════════════════════════════════════════════════════════════════════

print("\n── Step 10: Hopsworks model registry ────────────────────────────────────")
hw_model = mr.python.create_model(
    name="wc2026_match_result_xgb",
    metrics=metrics,
    description=(
        "XGBoost 3-class classifier (L / D / W) predicting the result of a match for "
        "each WC2026 qualified team.  Test set = the 2 most recent matches of every "
        "qualified team (96 matches).  Features: pre-match Elo, FIFA rank/points "
        "differentials, home advantage, neutral venue."
    ),
    input_example=X_train.head(1),
    feature_view=fv,
    training_dataset_version=td_version,
)
hw_model.save(MODEL_DIR)   # uploads MODEL_DIR (pkl + all PNGs) to the registry

print(f"\n  Model registered  ✓  (version {hw_model.version})")
print(f"  Metrics : {metrics}")
print("\nTraining pipeline complete.")
