# Seeding App — v2 (no-LLM-profile architecture)

A style-personalization pipeline: learns a user's delivery-style preferences
across 9 axes (reading level, concreteness, narrativity, hedging, tone,
warmth, self-disclosure, casualness, humor) from a short pairwise-comparison
session, then rewrites posts to match — same substance, adapted delivery.

This is the **v2 architecture**: no LLM anywhere in the user-modeling path.
Topic interest is asked for directly; style preference is learned entirely
via a Bradley-Terry preference model (`backend/bt_profile.py`) fit with
full-covariance Bayesian logistic regression. Rewrites are verified by a
fine-tuned DistilBERT classifier + BERTScore, with retry-on-reject, rather
than an LLM grading its own output.

Note: `bt_profile.py` also contains a genuine D-optimal (max-information)
pair-selection function (`select_next_pair`) -- but it is NOT wired into the
live seeding flow (validated only in standalone research scripts, not part
of this repo). The pairs actually shown during seeding come from
`get_pair_posts()` (see "Seeding pair selection" below), a simpler
precomputed-and-scored approach, not the D-optimal method.

## Running it

```
pip install -r requirements.txt
```

Create a `.env` file with:
```
OPENAI_API_KEY_UMICH_DYIMOD=<your key>
```

Then:
```
python3 -m uvicorn backend.app_v2:app --host 0.0.0.0 --port 8001
```

Open `http://localhost:8001/` for the English seeding flow, or
`http://localhost:8001/index_zh.html` for the Chinese (Simplified) version.

Note: `backend/app_v2.py` imports several shared helper functions directly
from `backend/app.py` (`get_data`, `post_to_api_dict`, `get_shelf_posts`,
`get_pair_posts`) and from `backend/session.py`
(`decide_next_action`, `check_stop_condition`, `compute_engagement_centroid`).
Those two files also contain a separate, LLM-based profile architecture
(the "v1" app) — included in this repo only because v2 imports from them,
not as a documented/supported architecture in its own right.

## Chinese (Simplified) version

`frontend/index_zh.html` + `frontend/eval_v2_zh.html` are a fully separate
frontend for the same v2 backend. Post selection, rewrite generation, and
the classifier/BERTScore verification gate all still run in English
server-side — the classifier (`distilbert-base-uncased`) and BERTScore's
backbone (`roberta-large`) are English-only models that would produce
meaningless scores on Chinese text. Only display strings and free-form
post/rewrite text get translated, via `POST /api/translate`
(`backend/app_v2.py`), which calls the LLM per batch of texts. Axis and
topic names use hardcoded lookup tables instead of a translation call,
since that fixed vocabulary never changes. Dev mode is fully disabled in
the Chinese version (no toggle, no `?dev=1` bypass).

## Seeding pair selection

Each seeding round shows a contrastive pair -- two posts chosen to differ
sharply on one specific axis, so your pick teaches the Bradley-Terry model
about that axis specifically. Two things decide what you see:

**Which axis to probe** (`backend/session.py::decide_next_action()`) --
two phases, split at `EXPLORE_ROUNDS` (5):
- Rounds 1-5 (explore): probe whichever axis has the LOWEST confidence, so
  every axis gets at least a baseline signal early.
- Rounds 6-11 (exploit): probe whichever still-unconfident axis is CLOSEST
  to `CONFIDENCE_THRESHOLD` (0.65) instead -- reinforcing what's already
  close to done actually gets some axes over the line, whereas spreading
  probes evenly the whole session tends to leave everything stuck around
  0.3-0.5 confidence and nothing ever finishes.
- Both phases apply a small rotation penalty so one (topic, axis) combo
  doesn't keep winning every round.

**Which two posts to show for that axis** (`backend/app.py::get_pair_posts()`)
-- pulls from precomputed pair tables (`data/contrastive_pairs.parquet` for
same-topic, `data/cross_topic_pairs.parquet` for cross-topic), built by
`prepare_data.py::build_pairs()`:
- Candidate pairs are filtered to `|gap on the target axis| >= 0.45`, then
  ranked by `score = target_gap - (sum of the 2 largest collateral gaps
  among the other 8 axes)` -- i.e. prefer a pair that differs a lot on the
  probed axis while staying as close as possible on everything else, not
  just whichever pair has the single biggest raw gap.
- The round's phase also decides which table is tried first: explore
  rounds (1-5) prefer cross-topic pairs, exploit rounds (6-11) prefer
  same-topic pairs (`action["pair_source"]`) -- falls back to the other
  table, then to two fully random unseen posts, if the preferred one has
  nothing fresh left for that axis.
- Among the top 5 (`PAIR_POOL_SIZE`) fresh (never-shown-this-session)
  candidates by score, one is picked at random.

`scripts/build_pairs_legacy_v1.py` is a preserved, standalone copy of the
ORIGINAL, simpler pair-generation method (top/bottom-third same-topic,
single-most-extreme-post cross-topic, no collateral-shift penalty, no
same-topic/cross-topic phase split) -- runnable independently for
comparison or rollback, not used by the live app.

## Automatic result collection

Every session that completes all `EVAL_TRIAL_COUNT` (10) trials gets
logged automatically to `data/eval_results_log.jsonl` (append-only JSONL,
one line per session) — see `_log_completed_eval` in `backend/app_v2.py`.
This means results from anyone using a shared link are collected without
asking them to export or share anything manually.
`GET /api/eval/all-results` reads the log back (newest first);
`frontend/results_dashboard.html` renders it as an aggregate summary plus
per-session breakdowns across the three trial kinds (standard,
bidirectional check, rescue check).

## Retraining the classifier

`backend/classifier/train.py` fine-tunes `backend/classifier/model.py`
(`AxisRegressor`, a DistilBERT backbone + linear regression head) on the
1,997 posts in `data/annotated_posts.parquet` whose axis scores came from
real labeling (`source == "labeled"` in `axes_json`) rather than the SAE/
Ridge estimates that fill in the rest of the corpus. Output goes to
`data/classifier/`.

## What's in `data/`

- `annotated_posts.parquet` — full corpus (9,500 posts) with 9-axis scores
- `contrastive_pairs.parquet` / `cross_topic_pairs.parquet` — precomputed
  pairs used for the style-preference elicitation rounds; built by
  `prepare_data.py::build_pairs()` (see "Seeding pair selection" above) --
  rerun it after changing the scoring/threshold constants there
- `corpus_embeddings.npy` — BGE-M3 embeddings
- `classifier/` — the trained `AxisRegressor` weights (via Git LFS) + tokenizer
- `eval_results_log.jsonl` — auto-collected results from every completed
  eval session (see "Automatic result collection" above); a handful of
  real/test entries are included as an example of the format

## Known limitations (measured, not guessed)

- The Bradley-Terry model's confidence score is a real measure of how much
  posterior uncertainty has shrunk — it does not reliably predict whether
  the learned preference is actually correct under noisy conditions.
- A synthetic-persona validity test (known ground-truth preferences run
  through the live pipeline) found mean profile-recovery error ≈0.21 on a
  0–1 scale — real signal, not precise.
- The original classifier training labels themselves have measured noise
  (an independent LLM re-scoring pass found ~0.84 correlation with the
  originals; `humor` and `tone` were the least consistent axes).
