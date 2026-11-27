"""
Knowledge Graph Engine (Experimental)
=====================================

Builds a lightweight co-occurrence graph from entities extracted from chunk text.
Entity extraction is NER-first (multilingual model) and only falls back to
heuristics if explicitly enabled.
"""

import os
import re
import pickle
import logging
from typing import List, Dict, Set, Optional

import networkx as nx

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    def __init__(
        self,
        entity_backend: Optional[str] = None,  # "auto" | "hf_multilingual" | "spacy" | "heuristic"
        hf_model: Optional[str] = None,
        allow_heuristic_fallback: Optional[bool] = None,
        min_entity_length: int = 3,
    ):
        self.graph = nx.Graph()
        self.entity_backend = (entity_backend or os.getenv("KG_ENTITY_BACKEND", "hf_multilingual")).lower()
        self.hf_model = hf_model or os.getenv("KG_HF_NER_MODEL", "Davlan/xlm-roberta-base-ner-hrl")
        if allow_heuristic_fallback is None:
            allow_heuristic_fallback = os.getenv("KG_ALLOW_HEURISTIC_FALLBACK", "false").lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.min_entity_length = max(2, int(min_entity_length))
        self._hf_ner = None
        self._spacy_nlp = None

        self._english_stopwords = {
            "the",
            "and",
            "for",
            "with",
            "from",
            "this",
            "that",
            "these",
            "those",
            "your",
            "you",
            "are",
            "was",
            "were",
            "have",
            "has",
            "had",
            "into",
            "over",
            "under",
            "about",
            "each",
            "more",
            "less",
            "very",
            "just",
            "than",
        }

        # Minimal Arabic stopword list (unicode escapes keep this file ASCII-safe).
        self._arabic_stopwords = {
            "\u0641\u064a",  # fi
            "\u0645\u0646",  # min
            "\u0627\u0644\u0649",  # ila
            "\u0625\u0644\u0649",  # ila variant
            "\u0639\u0644\u0649",  # ala
            "\u0639\u0646",  # an
            "\u0645\u0639",  # maa
            "\u0647\u0630\u0627",  # hatha
            "\u0647\u0630\u0647",  # hadhihi
            "\u0645\u0627",  # ma
            "\u0644\u0627",  # la
            "\u0623\u0648",  # aw
        }

    def _load_hf_ner(self):
        if self._hf_ner is not None:
            return self._hf_ner
        from transformers import pipeline

        logger.info("Loading KG multilingual NER model: %s", self.hf_model)
        self._hf_ner = pipeline(
            "token-classification",
            model=self.hf_model,
            aggregation_strategy="simple",
        )
        return self._hf_ner

    def _load_spacy_ner(self):
        if self._spacy_nlp is not None:
            return self._spacy_nlp
        import spacy

        model_name = os.getenv("KG_SPACY_MODEL", "xx_ent_wiki_sm")
        logger.info("Loading KG spaCy model: %s", model_name)
        self._spacy_nlp = spacy.load(model_name)
        return self._spacy_nlp

    @staticmethod
    def _clean_entity_text(text: str) -> str:
        if not text:
            return ""
        # Remove common tokenization artifacts from sentencepiece/BPE.
        cleaned = text.replace("##", "").replace("▁", " ").replace("Ġ", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:()[]{}\"'")
        return cleaned

    def _extract_entities_hf(self, text: str) -> List[str]:
        nlp = self._load_hf_ner()
        # Avoid huge inference payloads in fallback KG path.
        entities = nlp(text[:4000])
        out: Set[str] = set()
        for ent in entities:
            score = float(ent.get("score", 0.0))
            if score < float(os.getenv("KG_NER_MIN_SCORE", "0.55")):
                continue
            raw = self._clean_entity_text(ent.get("word", ""))
            if len(raw) < self.min_entity_length:
                continue
            out.add(raw)
        return list(out)

    def _extract_entities_spacy(self, text: str) -> List[str]:
        nlp = self._load_spacy_ner()
        doc = nlp(text[:4000])
        out: Set[str] = set()
        for ent in doc.ents:
            raw = self._clean_entity_text(ent.text)
            if len(raw) < self.min_entity_length:
                continue
            out.add(raw)
        return list(out)

    def _extract_entities_heuristic(self, text: str) -> List[str]:
        out: Set[str] = set()

        for word in re.findall(r"\b[A-Z][a-z]{2,}\b", text):
            if word.lower() not in self._english_stopwords:
                out.add(word)

        normalized = text
        normalized = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", normalized)
        normalized = re.sub(r"[\u0625\u0623\u0622\u0671\u0627]", "\u0627", normalized)
        normalized = re.sub(r"[\u0649]", "\u064A", normalized)
        normalized = re.sub(r"[\u0629]", "\u0647", normalized)
        for token in re.findall(r"[\u0600-\u06FF]{3,}", normalized):
            if token in self._arabic_stopwords or token.isdigit():
                continue
            out.add(token)
        return list(out)

    def _extract_entities(self, text: str) -> List[str]:
        """
        NER-first extraction.
        - auto: multilingual HF NER, then spaCy
        - hf_multilingual: HF model only
        - spacy: spaCy model only
        - heuristic: heuristic extraction only
        """
        if not text:
            return []

        def _safe(callable_fn, label: str) -> List[str]:
            try:
                return callable_fn(text)
            except Exception as exc:
                logger.warning("KG %s entity extraction failed: %s", label, exc)
                return []

        entities: List[str] = []
        if self.entity_backend == "auto":
            entities = _safe(self._extract_entities_hf, "hf_multilingual")
            if not entities:
                entities = _safe(self._extract_entities_spacy, "spacy")
        elif self.entity_backend == "hf_multilingual":
            entities = _safe(self._extract_entities_hf, "hf_multilingual")
        elif self.entity_backend == "spacy":
            entities = _safe(self._extract_entities_spacy, "spacy")
        elif self.entity_backend == "heuristic":
            entities = self._extract_entities_heuristic(text)
        else:
            logger.warning("Unknown KG_ENTITY_BACKEND=%s; using auto.", self.entity_backend)
            entities = _safe(self._extract_entities_hf, "hf_multilingual")

        if entities:
            return entities
        if self.allow_heuristic_fallback:
            return self._extract_entities_heuristic(text)
        return []

    def build(self, chunks: List[Dict]) -> None:
        """Build co-occurrence graph from extracted entities."""
        self.graph.clear()

        for chunk in chunks:
            text = chunk.get("text", "")
            entities = self._extract_entities(text)

            for i, ent_i in enumerate(entities):
                if not self.graph.has_node(ent_i):
                    self.graph.add_node(ent_i, type="Entity")
                for j in range(i + 1, len(entities)):
                    ent_j = entities[j]
                    if self.graph.has_edge(ent_i, ent_j):
                        self.graph[ent_i][ent_j]["weight"] += 1
                    else:
                        self.graph.add_edge(ent_i, ent_j, weight=1)

        logger.info(
            "Knowledge Graph built with %d nodes and %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )

    def get_related_context(self, query: str, top_n: int = 4) -> str:
        """
        Return graph-neighbor hints for query entities.
        """
        query_entities = self._extract_entities(query)
        related: Set[str] = set()

        for ent in query_entities:
            if ent in self.graph:
                neighbors = sorted(
                    self.graph[ent].items(),
                    key=lambda x: x[1]["weight"],
                    reverse=True,
                )
                related.update([node for node, _w in neighbors[:top_n]])

        for ent in query_entities:
            related.discard(ent)

        if related:
            return f"[Experimental KG hints] {', '.join(list(related)[:8])}"
        return ""

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self.graph, f)

    def load(self, filepath: str) -> None:
        if os.path.exists(filepath):
            with open(filepath, "rb") as f:
                self.graph = pickle.load(f)
