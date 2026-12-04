"""Train, evaluate, and inspect CivicPulse AI classifier performance."""

from __future__ import annotations

import os
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from civicpulse.ml_pipeline import train_and_evaluate


def main() -> None:
    clf, rep = train_and_evaluate()
    val = rep["validation_split_metrics"]
    ev = rep["heldout_evaluation_metrics"]

    print("=== VALIDATION SPLIT (80/20 Stratified) ===")
    print(
        f"Samples: {val['sample_count']} | Accuracy: {val['accuracy']:.4f} | "
        f"Macro P/R/F1: {val['macro_precision']:.4f} / {val['macro_recall']:.4f} / {val['macro_f1']:.4f}"
    )

    if ev:
        print("\n=== HELD-OUT EVALUATION SET (evaluation_data.csv) ===")
        print(
            f"Samples: {ev['sample_count']} | Accuracy: {ev['accuracy']:.4f} | "
            f"Macro P/R/F1: {ev['macro_precision']:.4f} / {ev['macro_recall']:.4f} / {ev['macro_f1']:.4f}"
        )
        print("\nPer-Category Held-Out Metrics:")
        for row in ev["per_category"]:
            print(
                f"  {row['category']:34s} | P={row['precision']:.3f} R={row['recall']:.3f} "
                f"F1={row['f1_score']:.3f} (n={row['support']})"
            )

        # Show any misclassified held-out examples
        eval_df = pd.read_csv("evaluation_data.csv")
        preds = clf.predict_raw_labels(eval_df["problem"].astype(str).tolist())
        misses = [
            (t, y, p)
            for t, y, p in zip(eval_df["problem"], eval_df["category"], preds)
            if y != p
        ]
        print(f"\nHeld-out Misclassifications ({len(misses)}/{len(eval_df)}):")
        for t, y, p in misses[:20]:
            print(f"  [True: {y} | Pred: {p}] {t}")

        # Also check how many held-out in-domain items are accepted vs flagged
        full_results = [clf.predict(t) for t in eval_df["problem"].astype(str)]
        fallback_count = sum(1 for r in full_results if r.is_fallback)
        review_count = sum(1 for r in full_results if r.needs_review)
        print(
            f"\nIn-domain confidence gating: fallback={fallback_count}/{len(full_results)}, "
            f"needs_review={review_count}/{len(full_results)}"
        )

    ood = rep["ood_probe_evaluation"]
    print(f"\n=== OOD PROBES ({ood['handled_safely']}/{ood['total_probes']} handled safely) ===")
    for d in ood["details"]:
        print(
            f"  {d['input'][:45]:45s} -> {d['predicted_category']:22s} "
            f"(raw={d['raw_top_category']}, prob={d['confidence']}%, sim={d['max_train_similarity']:.3f}, safe={d['handled_safely']})"
        )

    if os.path.exists("civicpulse.db"):
        conn = sqlite3.connect("civicpulse.db")
        df_db = pd.read_sql_query("SELECT id, problem FROM reports", conn)
        conn.close()
        print("\n=== EXISTING DB RECORDS ===")
        for _, row in df_db.iterrows():
            res = clf.predict(str(row["problem"]))
            print(
                f"  ID {int(row['id']):2d}: {str(row['problem'])[:48]:48s} => "
                f"{res.predicted_category:28s} ({res.confidence:5.1f}%, sim={res.max_train_similarity:.2f}, rev={res.needs_review})"
            )


if __name__ == "__main__":
    main()
