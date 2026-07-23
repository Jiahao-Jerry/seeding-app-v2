"""
Preserved copy of the ORIGINAL contrastive-pair generation logic, before it
was replaced in prepare_data.py::build_pairs() by a collateral-penalized
scoring scheme (target-axis gap minus the two largest other-axis gaps,
applied to both same-topic and cross-topic pairs, full cross-product
candidate generation instead of top/bottom-third or single-extreme).

This file is a standalone reference/rollback copy -- not imported by
anything live. Run directly (`python3 scripts/build_pairs_legacy_v1.py`) to
regenerate data/contrastive_pairs.parquet and data/cross_topic_pairs.parquet
using the OLD method, if ever needed for comparison or rollback.

Original scoring, for reference:
  - Same-topic: within one topic, sort posts by the target axis; top third
    ("high") x bottom third ("low"), every combination, score = raw gap,
    kept if gap >= 0.3. No consideration of other axes at all.
  - Cross-topic: for every pair of topics, only the SINGLE most extreme post
    per topic (highest in one, lowest in the other) -- not a range, not a
    cross-product. score = raw gap, kept if gap >= 0.35.
  - Selection at request time (backend/app.py::get_pair_posts): pool the
    top 20 fresh candidates by score, pick one at random.
"""
import pandas as pd
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
SAE2 = DATA / "sae2"

AXIS_NAMES = [
    "reading_level", "concreteness", "narrativity", "hedging",
    "tone", "warmth", "self_disclosure", "casualness", "humor",
]


def build_pairs_legacy(dataset: pd.DataFrame):
    print("Building contrastive pairs (LEGACY v1 method)...")
    labels = pd.read_parquet(SAE2 / "axis_labels.parquet")
    labels["post_id"] = labels["post_id"].astype(str)
    valid_ids = set(dataset["post_id"].astype(str))
    labels = labels[labels["post_id"].isin(valid_ids)].copy()

    same_topic_pairs = []
    cross_topic_pairs = []

    for ax in AXIS_NAMES:
        if ax not in labels.columns:
            continue
        ax_data = labels[["post_id", "topic_name", ax]].dropna(subset=[ax])
        topics = ax_data["topic_name"].unique()

        for topic in topics:
            group = ax_data[ax_data["topic_name"] == topic].sort_values(ax)
            if len(group) < 2:
                continue
            high = group.tail(max(1, len(group) // 3))
            low = group.head(max(1, len(group) // 3))
            for _, h_row in high.iterrows():
                for _, l_row in low.iterrows():
                    gap = float(h_row[ax]) - float(l_row[ax])
                    if gap >= 0.3:
                        same_topic_pairs.append({
                            "target_axis": ax, "score": round(gap, 3),
                            "high_post_id": str(h_row["post_id"]),
                            "low_post_id": str(l_row["post_id"]),
                        })

        for t1, t2 in combinations(topics, 2):
            g1 = ax_data[ax_data["topic_name"] == t1].sort_values(ax)
            g2 = ax_data[ax_data["topic_name"] == t2].sort_values(ax)
            if len(g1) < 2 or len(g2) < 2:
                continue
            for (h, l) in [(g1.iloc[-1], g2.iloc[0]), (g2.iloc[-1], g1.iloc[0])]:
                gap = float(h[ax]) - float(l[ax])
                if gap >= 0.35:
                    cross_topic_pairs.append({
                        "target_axis": ax, "score": round(gap, 3),
                        "high_post_id": str(h["post_id"]),
                        "low_post_id": str(l["post_id"]),
                    })

    pairs_df = pd.DataFrame(same_topic_pairs).drop_duplicates(
        subset=["target_axis", "high_post_id", "low_post_id"]
    ).sort_values("score", ascending=False)
    cross_df = pd.DataFrame(cross_topic_pairs).drop_duplicates(
        subset=["target_axis", "high_post_id", "low_post_id"]
    ).sort_values("score", ascending=False)

    pairs_df.to_parquet(DATA / "contrastive_pairs.parquet", index=False)
    cross_df.to_parquet(DATA / "cross_topic_pairs.parquet", index=False)
    print(f"  {len(pairs_df)} same-topic pairs, {len(cross_df)} cross-topic pairs")
    for ax in AXIS_NAMES:
        n_s = len(pairs_df[pairs_df["target_axis"] == ax]) if len(pairs_df) else 0
        n_c = len(cross_df[cross_df["target_axis"] == ax]) if len(cross_df) else 0
        print(f"    {ax:<20} same={n_s:5d}  cross={n_c:3d}")


if __name__ == "__main__":
    dataset = pd.read_parquet(DATA / "annotated_posts.parquet")
    build_pairs_legacy(dataset)
