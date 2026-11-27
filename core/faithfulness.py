"""Faithfulness scoring for generated RAG answers."""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Optional

from core.language import detect_query_language

logger = logging.getLogger(__name__)

try:
    from prometheus_client import Histogram
except ImportError:  # pragma: no cover - optional runtime dependency.
    Histogram = None


if Histogram:
    FAITHFULNESS_SCORE = Histogram(
        "faithfulness_score",
        "Factual consistency score for generated RAG answers.",
        buckets=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    )
    FAITHFULNESS_LATENCY = Histogram(
        "faithfulness_latency_seconds",
        "Latency for faithfulness scoring.",
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    )
else:
    FAITHFULNESS_SCORE = None
    FAITHFULNESS_LATENCY = None


def _token_overlap_score(answer: str, context: str) -> float:
    if not answer or not context:
        return 0.5
    ans_tokens = set(re.sub(r"[^\w\s]", "", answer.lower()).split())
    ctx_tokens = set(re.sub(r"[^\w\s]", "", context.lower()).split())
    if not ans_tokens or not ctx_tokens:
        return 0.5
    jaccard = len(ans_tokens & ctx_tokens) / max(len(ans_tokens | ctx_tokens), 1)
    return round(min(0.95, max(0.05, jaccard * 2.5)), 4)


class FaithfulnessScorer:
    """
    Scores how well an answer is supported by retrieved context.

    Default mode uses Vectara HHEM-2.1-Open. If the model cannot be loaded and
    HHEM_REQUIRED is not true, the scorer falls back to the legacy lexical proxy
    so local development remains usable offline.
    """

    DEFAULT_MODEL = "vectara/hallucination_evaluation_model"

    def __init__(
        self,
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        enabled: Optional[bool] = None,
    ):
        self.model_name = model_name or os.getenv("HHEM_MODEL", self.DEFAULT_MODEL)
        self.threshold = (
            float(os.getenv("HHEM_THRESHOLD", "0.5"))
            if threshold is None
            else threshold
        )
        self.enabled = (
            os.getenv("ENABLE_HHEM_FAITHFULNESS", "true").lower() in {"1", "true", "yes", "on"}
            if enabled is None
            else enabled
        )
        self.required = os.getenv("HHEM_REQUIRED", "false").lower() in {"1", "true", "yes", "on"}
        self._model = None
        self.last_method = "unscored"

    def _load(self):
        if self._model is not None:
            return self._model
        from transformers import AutoModelForSequenceClassification

        logger.info("Loading faithfulness model: %s", self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        return self._model

    def score(self, context: str, answer: str) -> float:
        t0 = time.time()
        try:
            if detect_query_language(answer) == "ar":
                score = _token_overlap_score(answer, context)
                self.last_method = "lexical_ar"
            elif self.enabled:
                model = self._load()
                raw_score = model.predict([(context, answer)])
                score = float(raw_score[0])
                self.last_method = "hhem"
            else:
                score = _token_overlap_score(answer, context)
                self.last_method = "lexical"
        except Exception as exc:
            if self.required:
                raise
            logger.warning("HHEM scoring failed (%s); using lexical faithfulness proxy.", exc)
            score = _token_overlap_score(answer, context)
            self.last_method = "lexical"

        score = round(min(1.0, max(0.0, score)), 4)
        if FAITHFULNESS_SCORE:
            FAITHFULNESS_SCORE.observe(score)
        if FAITHFULNESS_LATENCY:
            FAITHFULNESS_LATENCY.observe(time.time() - t0)
        return score


_DEFAULT_SCORER: Optional[FaithfulnessScorer] = None


def get_faithfulness_scorer() -> FaithfulnessScorer:
    global _DEFAULT_SCORER
    if _DEFAULT_SCORER is None:
        _DEFAULT_SCORER = FaithfulnessScorer()
    return _DEFAULT_SCORER
