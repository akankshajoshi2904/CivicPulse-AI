"""Machine learning classification, OOD fallback gating, and Explainable AI module."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

from civicpulse.preprocessing import DomainSpellNormalizer, is_meaningful_complaint
from civicpulse.taxonomy import FALLBACK_CATEGORY, TRAINED_CATEGORIES, get_category_metadata

DEFAULT_MODEL_PATH = os.path.join("models", "civicpulse_model.joblib")
DEFAULT_REPORT_PATH = os.path.join("models", "evaluation_report.json")


@dataclass
class PredictionResult:
    predicted_category: str
    raw_top_category: str
    confidence: float
    confidence_level: str
    needs_review: bool
    is_fallback: bool
    top_candidates: List[Tuple[str, float]]
    top_features: List[Tuple[str, float]]
    max_train_similarity: float
    neighbor_category: str
    explanation: str


class CivicComplaintClassifier:
    """Hybrid TF-IDF (word + char_wb) + Logistic Regression classifier with
    cosine-similarity out-of-distribution (OOD) gating and feature-level XAI.
    """

    def __init__(
        self,
        c_value: float = 8.0,
        ood_sim_threshold: float = 0.16,
        fallback_prob_threshold: float = 0.20,
        uncertain_prob_threshold: float = 0.42,
        uncertain_margin_threshold: float = 0.08,
    ) -> None:
        self.c_value = c_value
        self.ood_sim_threshold = ood_sim_threshold
        self.fallback_prob_threshold = fallback_prob_threshold
        self.uncertain_prob_threshold = uncertain_prob_threshold
        self.uncertain_margin_threshold = uncertain_margin_threshold

        self.normalizer = DomainSpellNormalizer()
        self.feature_pipeline = Pipeline(
            [
                (
                    "union",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    lowercase=True,
                                    ngram_range=(1, 2),
                                    sublinear_tf=True,
                                    min_df=2,
                                    max_features=15000,
                                    stop_words="english",
                                    strip_accents="unicode",
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    lowercase=True,
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    sublinear_tf=True,
                                    min_df=3,
                                    max_features=22000,
                                ),
                            ),
                        ],
                        transformer_weights={"word": 1.15, "char": 0.85},
                    ),
                ),
                ("l2", Normalizer(norm="l2")),
            ]
        )
        self.classifier = LogisticRegression(
            C=self.c_value,
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        )
        self.train_matrix: Optional[csr_matrix] = None
        self.train_word_matrix: Optional[csr_matrix] = None
        self.train_labels: List[str] = []
        self.is_fitted: bool = False

    def fit(self, texts: List[str], labels: List[str]) -> "CivicComplaintClassifier":
        self.normalizer = DomainSpellNormalizer.from_corpus(texts, min_freq=1)
        normalized_texts = [self.normalizer.normalize(t) for t in texts]

        X = self.feature_pipeline.fit_transform(normalized_texts)
        word_vec: TfidfVectorizer = self.feature_pipeline.named_steps["union"].transformer_list[0][1]
        self.train_word_matrix = word_vec.transform(normalized_texts)
        self.classifier.fit(X, labels)
        self.train_matrix = X
        self.train_labels = list(labels)
        self.is_fitted = True
        return self

    def _transform(self, raw_text: str) -> Tuple[str, csr_matrix]:
        norm_text = self.normalizer.normalize(raw_text)
        X = self.feature_pipeline.transform([norm_text])
        return norm_text, X

    def _extract_top_word_features(
        self, norm_text: str, target_class: str, top_n: int = 5
    ) -> List[Tuple[str, float]]:
        """Extract actual Logistic Regression word/bigram feature contributions."""
        if not self.is_fitted:
            return []
        classes = list(self.classifier.classes_)
        if target_class not in classes:
            return []
        class_idx = classes.index(target_class)

        union: FeatureUnion = self.feature_pipeline.named_steps["union"]
        word_vec: TfidfVectorizer = union.transformer_list[0][1]
        word_weight = union.transformer_weights.get("word", 1.0)

        x_word = word_vec.transform([norm_text])
        n_word = len(word_vec.get_feature_names_out())
        word_coefs = self.classifier.coef_[class_idx, :n_word]
        feature_names = word_vec.get_feature_names_out()

        nonzero_cols = x_word.nonzero()[1]
        contributions: List[Tuple[str, float]] = []
        for col in nonzero_cols:
            score = float(x_word[0, col] * word_weight * word_coefs[col])
            if score > 0:
                contributions.append((str(feature_names[col]), round(score, 4)))

        contributions.sort(key=lambda item: item[1], reverse=True)
        return contributions[:top_n]

    def predict_raw_labels(self, texts: List[str]) -> List[str]:
        """Direct supervised prediction without OOD fallback (for closed-set metrics)."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before prediction.")
        norm_texts = [self.normalizer.normalize(t) for t in texts]
        X = self.feature_pipeline.transform(norm_texts)
        return list(self.classifier.predict(X))

    def predict(self, raw_text: str) -> PredictionResult:
        """Predict complaint category with confidence gating, similarity backup, and XAI."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before prediction.")

        valid, invalid_reason = is_meaningful_complaint(raw_text)
        if not valid:
            return PredictionResult(
                predicted_category=FALLBACK_CATEGORY,
                raw_top_category=FALLBACK_CATEGORY,
                confidence=0.0,
                confidence_level="Low",
                needs_review=True,
                is_fallback=True,
                top_candidates=[],
                top_features=[],
                max_train_similarity=0.0,
                neighbor_category=FALLBACK_CATEGORY,
                explanation=f"{invalid_reason} Assigned to '{FALLBACK_CATEGORY}' for manual review.",
            )

        norm_text, X = self._transform(raw_text)
        probs = self.classifier.predict_proba(X)[0]
        classes = list(self.classifier.classes_)

        ranked_indices = np.argsort(probs)[::-1]
        top_candidates = [
            (str(classes[idx]), round(float(probs[idx] * 100.0), 1))
            for idx in ranked_indices[:3]
        ]
        raw_top_category = str(classes[ranked_indices[0]])
        top_prob = float(probs[ranked_indices[0]])
        second_prob = float(probs[ranked_indices[1]]) if len(ranked_indices) > 1 else 0.0
        margin = top_prob - second_prob

        # Complementary cosine-similarity check against training corpus
        max_sim = 0.0
        max_word_sim = 0.0
        neighbor_category = raw_top_category
        if self.train_matrix is not None and len(self.train_labels) > 0:
            sims = cosine_similarity(X, self.train_matrix)[0]
            top_k_idx = np.argsort(sims)[::-1][:5]
            max_sim = float(sims[top_k_idx[0]])
            # Weighted nearest-neighbor vote
            vote_scores: Dict[str, float] = {}
            for idx in top_k_idx:
                lbl = self.train_labels[int(idx)]
                vote_scores[lbl] = vote_scores.get(lbl, 0.0) + float(sims[int(idx)])
            if vote_scores:
                neighbor_category = max(vote_scores.items(), key=lambda item: item[1])[0]
        if self.train_word_matrix is not None:
            word_vec: TfidfVectorizer = self.feature_pipeline.named_steps["union"].transformer_list[0][1]
            x_w = word_vec.transform([norm_text])
            max_word_sim = float(cosine_similarity(x_w, self.train_word_matrix)[0].max())

        top_features = self._extract_top_word_features(norm_text, raw_top_category, top_n=5)

        # Out-of-distribution / unfamiliar fallback gating:
        # Reject genuinely unrelated/non-civic text without over-rejecting valid
        # civic complaints that simply have modest multi-class probability.
        has_strong_lexical_overlap = (max_sim >= self.ood_sim_threshold) and (max_word_sim >= 0.14)
        is_too_uncertain_for_class = (
            top_prob < self.fallback_prob_threshold
            or (max_word_sim < 0.10 and top_prob < 0.65)
            or (max_sim < 0.14)
            or (len(top_features) <= 1 and top_prob < 0.45)
        )
        # Protect against single generic verb/adjective matches on non-civic text
        if not has_strong_lexical_overlap and len(top_features) <= 2 and top_prob < 0.55:
            is_too_uncertain_for_class = True

        if is_too_uncertain_for_class:
            confidence_pct = round(top_prob * 100.0, 1)
            explanation = (
                f"Low similarity to known civic complaint patterns (nearest match {max_sim:.2f}, "
                f"top model score {confidence_pct:.1f}% for {raw_top_category}). "
                f"Flagged as '{FALLBACK_CATEGORY}' so a user or reviewer can confirm the right category."
            )
            return PredictionResult(
                predicted_category=FALLBACK_CATEGORY,
                raw_top_category=raw_top_category,
                confidence=confidence_pct,
                confidence_level="Low",
                needs_review=True,
                is_fallback=True,
                top_candidates=top_candidates,
                top_features=top_features,
                max_train_similarity=round(max_sim, 3),
                neighbor_category=neighbor_category,
                explanation=explanation,
            )

        confidence_pct = round(top_prob * 100.0, 1)
        needs_review = (
            top_prob < self.uncertain_prob_threshold
            or (margin < self.uncertain_margin_threshold and top_prob < 0.55)
        )

        if top_prob >= 0.65 and not needs_review:
            confidence_level = "High"
        elif top_prob >= self.uncertain_prob_threshold and not needs_review:
            confidence_level = "Moderate"
        else:
            confidence_level = "Low"

        kw_text = (
            ", ".join(f"'{term}'" for term, _ in top_features[:4])
            if top_features
            else "character and phrase patterns"
        )
        meta = get_category_metadata(raw_top_category)
        if needs_review:
            runner_up = top_candidates[1][0] if len(top_candidates) > 1 else "another category"
            explanation = (
                f"Model tentatively suggests '{raw_top_category}' ({confidence_pct:.1f}% confidence) "
                f"based on {kw_text}, but confidence is modest and '{runner_up}' is also plausible. "
                "Please review or adjust the category if needed."
            )
        else:
            agreement_note = (
                f"Nearest historical complaint pattern also aligns with {neighbor_category}."
                if neighbor_category == raw_top_category
                else f"Nearest text pattern leans toward {neighbor_category}, while overall wording aligns with {raw_top_category}."
            )
            explanation = (
                f"Classified as '{raw_top_category}' ({confidence_pct:.1f}% confidence) due to key terms "
                f"({kw_text}). {meta.summary} {agreement_note}"
            )

        return PredictionResult(
            predicted_category=raw_top_category,
            raw_top_category=raw_top_category,
            confidence=confidence_pct,
            confidence_level=confidence_level,
            needs_review=needs_review,
            is_fallback=False,
            top_candidates=top_candidates,
            top_features=top_features,
            max_train_similarity=round(max_sim, 3),
            neighbor_category=neighbor_category,
            explanation=explanation,
        )

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str = DEFAULT_MODEL_PATH) -> "CivicComplaintClassifier":
        return joblib.load(path)


def _compute_metrics_bundle(
    y_true: List[str], y_pred: List[str], labels: List[str]
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_category = []
    for lbl in labels:
        row = report_dict.get(lbl, {})
        per_category.append(
            {
                "category": lbl,
                "precision": round(float(row.get("precision", 0.0)), 4),
                "recall": round(float(row.get("recall", 0.0)), 4),
                "f1_score": round(float(row.get("f1-score", 0.0)), 4),
                "support": int(row.get("support", 0)),
            }
        )

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "sample_count": len(y_true),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "labels": labels,
        "per_category": per_category,
        "confusion_matrix": cm,
    }


def evaluate_ood_probes(classifier: CivicComplaintClassifier) -> Dict[str, Any]:
    """Verify that non-civic or gibberish inputs do not get forced into confident civic classes."""
    probes = [
        "My laptop screen keeps flickering after the Windows update.",
        "The pizza delivery arrived cold and twenty minutes late.",
        "How do I reset my online banking password?",
        "asdfghjkl qwerty 12345 !!!",
        "Check the cricket match score for tomorrow evening.",
        "My smartphone battery drains very fast while gaming.",
        "Need a recipe for chocolate chip cookies without butter.",
        "Stock market opened higher today across technology shares.",
    ]
    results = []
    handled_safely = 0
    for text in probes:
        res = classifier.predict(text)
        safe = res.is_fallback or res.needs_review
        if safe:
            handled_safely += 1
        results.append(
            {
                "input": text,
                "predicted_category": res.predicted_category,
                "raw_top_category": res.raw_top_category,
                "confidence": res.confidence,
                "max_train_similarity": res.max_train_similarity,
                "needs_review": res.needs_review,
                "is_fallback": res.is_fallback,
                "handled_safely": safe,
            }
        )
    return {
        "total_probes": len(probes),
        "handled_safely": handled_safely,
        "safe_rate": round(handled_safely / len(probes), 4),
        "details": results,
    }


def train_and_evaluate(
    training_csv: str = "training_data.csv",
    evaluation_csv: str = "evaluation_data.csv",
    model_path: str = DEFAULT_MODEL_PATH,
    report_path: str = DEFAULT_REPORT_PATH,
    c_value: float = 8.0,
) -> Tuple[CivicComplaintClassifier, Dict[str, Any]]:
    """Reproducible 80/20 stratified validation + full fit + held-out evaluation."""
    if not os.path.exists(training_csv):
        raise FileNotFoundError(f"Training dataset not found: {training_csv}")

    train_df = pd.read_csv(training_csv).dropna(subset=["problem", "category"])
    train_texts = train_df["problem"].astype(str).tolist()
    train_labels = train_df["category"].astype(str).tolist()

    # 1. Reproducible stratified 80/20 validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        train_texts,
        train_labels,
        test_size=0.20,
        random_state=42,
        stratify=train_labels,
    )
    val_model = CivicComplaintClassifier(c_value=c_value).fit(X_tr, y_tr)
    val_preds = val_model.predict_raw_labels(X_val)
    labels_sorted = sorted(list(set(train_labels)))
    validation_metrics = _compute_metrics_bundle(y_val, val_preds, labels_sorted)

    # 2. Fit full classifier on 100% of training_data.csv
    full_model = CivicComplaintClassifier(c_value=c_value).fit(train_texts, train_labels)

    # 3. Evaluate on independent held-out evaluation_data.csv
    heldout_metrics: Optional[Dict[str, Any]] = None
    if os.path.exists(evaluation_csv):
        eval_df = pd.read_csv(evaluation_csv).dropna(subset=["problem", "category"])
        eval_texts = eval_df["problem"].astype(str).tolist()
        eval_labels = eval_df["category"].astype(str).tolist()
        eval_preds = full_model.predict_raw_labels(eval_texts)
        heldout_metrics = _compute_metrics_bundle(eval_labels, eval_preds, labels_sorted)

    ood_summary = evaluate_ood_probes(full_model)

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_architecture": "FeatureUnion(Word TF-IDF 1-2gram + Char-wb TF-IDF 3-5gram) + L2 Norm + Balanced LogisticRegression + Cosine OOD Gate",
        "c_value": c_value,
        "training_samples": len(train_texts),
        "trained_categories_count": len(labels_sorted),
        "trained_categories": labels_sorted,
        "fallback_category": FALLBACK_CATEGORY,
        "validation_split_metrics": validation_metrics,
        "heldout_evaluation_metrics": heldout_metrics,
        "ood_probe_evaluation": ood_summary,
    }

    full_model.save(model_path)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return full_model, report


def load_or_train_model(
    model_path: str = DEFAULT_MODEL_PATH,
    report_path: str = DEFAULT_REPORT_PATH,
    training_csv: str = "training_data.csv",
    evaluation_csv: str = "evaluation_data.csv",
) -> Tuple[CivicComplaintClassifier, Dict[str, Any]]:
    """Load saved classifier & report if present and compatible, else train fresh."""
    if os.path.exists(model_path) and os.path.exists(report_path):
        try:
            clf = CivicComplaintClassifier.load(model_path)
            with open(report_path, "r", encoding="utf-8") as fh:
                rep = json.load(fh)
            if getattr(clf, "is_fitted", False) and set(clf.classifier.classes_) >= set(TRAINED_CATEGORIES):
                return clf, rep
        except Exception:
            pass
    return train_and_evaluate(
        training_csv=training_csv,
        evaluation_csv=evaluation_csv,
        model_path=model_path,
        report_path=report_path,
    )
