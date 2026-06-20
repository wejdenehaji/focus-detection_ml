# Project Journal — screentime-focus-detector

---

## Day 01 — June 20, 2026

> First session. Getting the pipeline off the ground.

---

## Project Goal

Predict whether a person's attention span is healthy or being damaged by phone usage.
Output is a binary label — attention OK (1) or attention at risk (0) — and eventually a set of personalized recommendations when risk is detected.

---

## What I Did Today

**Dataset and loading**
- Downloaded the Digital Burnout & Productivity Analytics dataset from Kaggle
- Loaded with pandas and ran initial inspection: shape, columns, dtypes, null counts

**Target engineering**
- The dataset has no direct attention label — closest column is `productivity_score`
- Created a new binary target: `attention_ok = 1` if `productivity_score >= 60`, else `0`
- Checked class balance: ~70% label 1, ~30% label 0 — acceptable, no resampling needed

**Preprocessing**
- Dropped useless columns: `user_id`, `burnout_risk`, `mental_state`, `productivity_score`, `productivity_category`, `emotional_exhaustion`, `sleep_quality`
- Filled nulls: `social_media_hours` and `sleep_hours` and `motivation_level` with median, `deep_work_hours` with 0
- Encoded categoricals with `pd.get_dummies()` on `occupation`, `work_mode`, `device_usage_type`

**Feature engineering**
- `digital_overload_score = social_media_hours + doomscrolling_duration + daily_screen_time`
- `focus_ratio = focus_sessions / (focus_sessions + distraction_frequency + 1)`
- Dropped source columns after combining to avoid double counting

**Prepared X and y**
- `X` = all features after cleaning and engineering
- `y` = `attention_ok` binary label

---

## Not Done Yet — Next Session

- EDA plots — forgot to visualize relationships between columns before modeling
- Correlation heatmap to see which features relate most to `attention_ok`
- Train / test split — 80% train, 20% test with `stratify=y`
- Recommendation engine — when attention is at risk, output personalized tips based on which signals triggered the label

---

## What Did Not Work

**Pandas basics I did not know going in**
- Did not know `df.columns`, `df.head()`, `df.info()`, `df.describe()` existed — had to learn basic inspection commands from scratch
- Did not know you could drop multiple columns in one call by passing a list
- Did not know you could fill all nulls column by column — thought it required something more complex
- Did not know `pd.get_dummies()` existed — started with manual label encoding by hand, mapping every category value to a number one by one

**Mistakes made during the session**
- Forgot to assign `df = df.drop()` — the drop never happened because the result was not saved back
- Ran encoding before filling nulls — `get_dummies` ran on columns that still had missing values, fixed by swapping the order

---

## What I Learned Today

- `df = df.drop()` — always assign back or nothing happens
- Order matters: fill nulls, then encode, then engineer, then split — changing the order causes leakage or errors
- `drop_first=True` in `get_dummies` removes one dummy column per category to avoid multicollinearity
- Adding `+1` to a denominator prevents division by zero in engineered ratios
- `class_weight="balanced"` tells the model to pay more attention to the minority class
- Never touch `X_test` until the model is fully trained — peeking is data leakage

---

## Pipeline Progress

| Step | Status |
|---|---|
| Data loading | Done |
| Preprocessing | Done |
| Feature engineering | Done |
| EDA plots | Pending |
| Train / test split | Pending |
| Modeling | Pending |
| Evaluation | Pending |
| Recommendation engine | Pending |

---