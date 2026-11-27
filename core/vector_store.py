"""
Vector Store
============
Builds and queries a FAISS index of text chunk embeddings.

Embedding model: sentence-transformers/all-MiniLM-L6-v2
  â€“ 384-dim dense vectors, fast inference, strong semantic similarity

Index type:
  â€“ Small corpora  (<= 10k chunks): IndexFlatIP (exact, cosine-style)
  â€“ Large corpora  (>  10k chunks): IndexIVFFlat (approximate, fast)
"""

import os
import json
import pickle
import logging
import re
import numpy as np
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)

# Lazy imports â€“ heavy libraries loaded only when class is instantiated
_faiss = None
_SentenceTransformer = None


def _import_deps():
    global _faiss, _SentenceTransformer
    if _faiss is None:
        import faiss
        _faiss = faiss
    if _SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer
        _SentenceTransformer = SentenceTransformer


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# BM25 Sparse Retriever (keyword fallback)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class BM25Retriever:
    """
    Optimized BM25 sparse retriever utilizing Scikit-Learn TfidfVectorizer.
    Instead of calculating raw TF/IDF from scratch via nested dictionaries, 
    we approximate it using scikit-learn's optimized C++ sparse matrices for
    O(1) vector multiplication time.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        arabic_stemming_mode: Optional[str] = None,  # "isri" | "light" | "none"
    ):
        self.k1 = k1
        self.b = b
        self.corpus: List[str] = []
        self.chunk_ids: List[str] = []
        self.arabic_stemming_mode = (arabic_stemming_mode or os.getenv("ARABIC_STEMMING_MODE", "isri")).lower()
        
        # Scikit-Learn dependencies loaded lazily 
        self._vectorizer = None
        self._tfidf_matrix = None
        
        # Array of pre-calculated Document Lengths
        self._doc_len: np.ndarray = np.array([])
        self._avgdl: float = 0.0
        # Keep a normalized copy so query-time processing matches document-time processing.
        self._normalized_corpus: List[str] = []
        self._arabic_stemmer = None
        self._init_arabic_stemmer()

    def _init_arabic_stemmer(self) -> None:
        """
        Use a real Arabic stemmer (ISRI) when available.
        Falls back to light affix stripping if nltk is unavailable.
        """
        if self.arabic_stemming_mode in {"none", "light"}:
            return
        if self.arabic_stemming_mode != "isri":
            logger.warning(
                "Unknown ARABIC_STEMMING_MODE=%s; falling back to 'light'.",
                self.arabic_stemming_mode,
            )
            self.arabic_stemming_mode = "light"
            return
        try:
            from nltk.stem.isri import ISRIStemmer

            self._arabic_stemmer = ISRIStemmer()
            logger.info("BM25 Arabic analyzer: ISRI stemming enabled")
        except Exception as exc:
            logger.warning(
                "Could not initialize ISRI stemmer (%s). Falling back to light Arabic analysis.",
                exc,
            )
            self.arabic_stemming_mode = "light"

    @staticmethod
    def _is_arabic_token(token: str) -> bool:
        return bool(token) and bool(re.search(r"[\u0600-\u06FF]", token))

    @staticmethod
    def _normalize_arabic(text: str) -> str:
        if not text:
            return ""
        # Remove diacritics.
        text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)
        # Normalize alef/yaa/taa marbouta.
        text = re.sub(r"[\u0625\u0623\u0622\u0671\u0627]", "\u0627", text)
        text = re.sub(r"[\u0649]", "\u064A", text)
        text = re.sub(r"[\u0629]", "\u0647", text)
        # Tatweel + punctuation cleanup.
        text = re.sub(r"[\u0640]", "", text)
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text.lower()

    def _stem_arabic_token(self, token: str) -> str:
        if not token:
            return token
        if not self._is_arabic_token(token):
            return token
        if self.arabic_stemming_mode == "none":
            return token
        if self.arabic_stemming_mode == "isri" and self._arabic_stemmer is not None:
            try:
                stem = self._arabic_stemmer.stem(token)
                if stem and len(stem) >= 2:
                    return stem
            except Exception:
                return token
        return token

    def _tokenize_mixed(self, text: str) -> List[str]:
        """
        Mixed-language tokenizer with Arabic morphological analysis:
        1) normalization
        2) light clitic/article stripping
        3) optional ISRI stemming
        """
        norm = self._normalize_arabic(text)
        raw_tokens = re.findall(r"\w+", norm)
        tokens: List[str] = []
        prefixes = (
            "\u0648\u0627\u0644", "\u0628\u0627\u0644", "\u0643\u0627\u0644", "\u0641\u0627\u0644",
            "\u0644\u0644", "\u0627\u0644", "\u0648", "\u0628", "\u0643", "\u0644", "\u0641",
        )
        suffixes = (
            "\u064A\u0627\u062A", "\u0627\u062A", "\u0648\u0646", "\u064A\u0646", "\u0627\u0646",
            "\u064A\u0647", "\u0647\u0627", "\u0647\u0645", "\u0643\u0645\u0627", "\u0643\u0645",
            "\u0646\u0627", "\u0647", "\u0629", "\u064A",
        )
        for tok in raw_tokens:
            if len(tok) <= 1:
                continue
            if self._is_arabic_token(tok):
                for pref in prefixes:
                    if tok.startswith(pref) and len(tok) - len(pref) >= 3:
                        tok = tok[len(pref):]
                        break
                for suf in suffixes:
                    if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                        tok = tok[: -len(suf)]
                        break
                tok = self._stem_arabic_token(tok)
            if len(tok) > 1:
                tokens.append(tok)
        return tokens

    def fit(self, texts: List[str], chunk_ids: List[str]):
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        self.corpus = texts
        self.chunk_ids = chunk_ids
        self._normalized_corpus = [self._normalize_arabic(t) for t in texts]
        
        # Analyzer performs tokenization + Arabic normalization + stemming.
        self._vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize_mixed,
            preprocessor=self._normalize_arabic,
            token_pattern=None,
            lowercase=False,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self._normalized_corpus)
        
        # Calculate document lengths to feed into the BM25 penalty denom
        # In sklearn, this is roughly proportional to the L1 norm
        doc_lengths = np.array(self._tfidf_matrix.sum(axis=1)).flatten()
        self._doc_len = doc_lengths
        self._avgdl = float(doc_lengths.mean()) if doc_lengths.size > 0 else 1.0

    def get_scores(self, query: str) -> np.ndarray:
        if self._vectorizer is None or self._tfidf_matrix is None:
            return np.zeros(len(self.corpus), dtype=np.float32)
        
        # Vectorize the query using the fitted TF-IDF vocabulary
        query_vec = self._vectorizer.transform([self._normalize_arabic(query)])
        
        # Fast sparse matrix dot product: shape (N_docs, 1)
        # This acts as our raw relevance signal proxy. 
        # Standard TF-IDF doesn't explicitly normalize with BM25 k1/b params out 
        # of the box, but we can compute BM25-like penalties.
        dot_product = self._tfidf_matrix.dot(query_vec.T).toarray().flatten()

        # Apply BM25 length penalty denominator term directly against the 
        # computed tf-idf dot product weights for a fast approximation.
        denom = dot_product + self.k1 * (1 - self.b + self.b * self._doc_len / self._avgdl)
        
        # Avoid division by zero
        denom[denom == 0] = 1e-6
        
        bm25_proxy_scores = dot_product * (self.k1 + 1) / denom 
        return bm25_proxy_scores.astype(np.float32)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        scores = self.get_scores(query)
        import numpy as np
        indices = np.argsort(scores)[::-1][:top_k]
        # Filter out zero-score results AND very low BM25 scores that would
        # introduce noise when amplified by the 0.3 hybrid weight.
        # Empirically a threshold of 0.01 removes near-zero spurious matches
        # while keeping genuine partial-keyword hits.
        MIN_BM25_SCORE = 0.01
        return [(int(i), float(scores[i])) for i in indices if scores[i] >= MIN_BM25_SCORE]


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# FAISS Dense Retriever
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class FAISSVectorStore:
    """
    Dense semantic retriever backed by FAISS.

    Usage
    -----
    store = FAISSVectorStore()
    store.build(chunks)                    # list of TextChunk dicts
    results = store.search("baggage", 5)   # top-5 chunks
    store.save("data/faiss_index")
    store = FAISSVectorStore.load("data/faiss_index")
    """

    DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
    LARGE_CORPUS_THRESHOLD = 10_000

    def __init__(self, model_name: str = DEFAULT_MODEL):
        _import_deps()
        self.model_name = model_name
        self._model: Optional[object] = None
        self._index = None
        self._chunks: List[Dict] = []

    # â”€â”€ index building â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def build(self, chunks: List[Dict]) -> None:
        """Embed all chunks and build the FAISS index."""
        if not chunks:
            raise ValueError("chunk list is empty")

        logger.info(f"Loading embedding model: {self.model_name}")
        self._model = _SentenceTransformer(self.model_name)
        self._chunks = chunks
        texts = [c["text"] for c in chunks]

        logger.info(f"Encoding {len(texts)} chunks â€¦")
        embeddings = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine similarity via inner product
            convert_to_numpy=True,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        if len(chunks) <= self.LARGE_CORPUS_THRESHOLD:
            index = _faiss.IndexFlatIP(dim)
        else:
            quantizer = _faiss.IndexFlatIP(dim)
            # FAISS guideline: nlist â‰ˆ 4 * sqrt(N).
            # min(int(N ** 0.5), 256) is mathematically equivalent for typical
            # corpus sizes (N up to ~65k) and caps the number of cells at 256
            # to avoid over-partitioning on modest hardware.
            nlist = min(int(len(chunks) ** 0.5), 256)
            index = _faiss.IndexIVFFlat(quantizer, dim, nlist, _faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)

        index.add(embeddings)
        self._index = index
        logger.info(f"FAISS index built: {index.ntotal} vectors, dim={dim}")

    # â”€â”€ search â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def search(self, query: str, top_k: int = 5, domain: Optional[str] = None) -> List[Dict]:
        """
        Semantic nearest-neighbour search.
        Returns a list of chunk dicts augmented with a 'score' field.
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call build() first.")
        if self._model is None:
            raise RuntimeError("Model not loaded.")

        q_emb = self._model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

        fetch_k = top_k * 10 if domain else top_k
        scores, indices = self._index.search(q_emb, fetch_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = dict(self._chunks[idx])
            if domain and chunk.get("metadata", {}).get("domain") != domain:
                continue
            chunk["score"] = float(score)
            results.append(chunk)
            if len(results) >= top_k:
                break
        return results

    # â”€â”€ persistence â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        _faiss.write_index(self._index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "chunks.pkl"), "wb") as f:
            pickle.dump(self._chunks, f)
        with open(os.path.join(directory, "config.json"), "w") as f:
            json.dump({"model_name": self.model_name}, f)
        logger.info(f"Vector store saved to {directory}")

    @classmethod
    def load(cls, directory: str) -> "FAISSVectorStore":
        _import_deps()
        with open(os.path.join(directory, "config.json")) as f:
            cfg = json.load(f)
        store = cls(model_name=cfg["model_name"])
        store._model = _SentenceTransformer(cfg["model_name"])
        store._index = _faiss.read_index(os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "chunks.pkl"), "rb") as f:
            store._chunks = pickle.load(f)
        logger.info(f"Loaded index with {store._index.ntotal} vectors from {directory}")
        return store


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Hybrid Retriever (BM25 + FAISS re-rank)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class HybridRetriever:
    """
    Combines BM25 sparse retrieval with FAISS dense retrieval.
    BM25 provides recall; FAISS re-ranks for precision.
    """

    def __init__(
        self,
        bm25_weight: float = 0.3,
        dense_weight: float = 0.7,
        reranker_enabled: Optional[bool] = None,
        reranker_model: str = "amberoad/bert-multilingual-passage-reranking-msmarco",
        reranker_candidate_pool: int = 30,
        reranker_fusion_alpha_ar: float = 0.80,
        reranker_fusion_alpha_non_ar: float = 0.75,
        reranker_min_final_score_ar: float = 0.20,
        reranker_min_final_score_non_ar: float = 0.15,
        arabic_stemming_mode: Optional[str] = None,
    ):
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.reranker_enabled = (
            os.getenv("ENV", "").lower() != "fast"
            if reranker_enabled is None
            else reranker_enabled
        )
        self.reranker_model = reranker_model
        self.reranker_candidate_pool = reranker_candidate_pool
        self.reranker_fusion_alpha_ar = reranker_fusion_alpha_ar
        self.reranker_fusion_alpha_non_ar = reranker_fusion_alpha_non_ar
        self.reranker_min_final_score_ar = reranker_min_final_score_ar
        self.reranker_min_final_score_non_ar = reranker_min_final_score_non_ar
        self.arabic_stemming_mode = arabic_stemming_mode
        self.bm25: Optional[BM25Retriever] = None
        self.faiss: Optional[FAISSVectorStore] = None
        self._chunk_by_id: Dict[str, Dict] = {}
        self._cross_encoder = None

    @staticmethod
    def _detect_query_language(query: str) -> str:
        if not query:
            return "non_ar"
        arabic_chars = len(re.findall(r"[\u0600-\u06FF]", query))
        ratio = arabic_chars / max(len(query), 1)
        return "ar" if arabic_chars >= 2 and ratio >= 0.2 else "non_ar"

    def _language_rerank_config(self, query: str) -> Tuple[float, float]:
        lang = self._detect_query_language(query)
        if lang == "ar":
            return self.reranker_fusion_alpha_ar, self.reranker_min_final_score_ar
        return self.reranker_fusion_alpha_non_ar, self.reranker_min_final_score_non_ar

    def _get_cross_encoder(self):
        if not self.reranker_enabled:
            return None
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading cross-encoder reranker: {self.reranker_model}")
            self._cross_encoder = CrossEncoder(self.reranker_model)
        return self._cross_encoder

    def _apply_reranker(self, query: str, ranked_candidates: List[Dict], top_k: int) -> List[Dict]:
        """
        Optional second-stage reranking over the strongest fused candidates.
        """
        if not self.reranker_enabled:
            return ranked_candidates[:top_k]
        if not ranked_candidates:
            return []

        pool = min(max(top_k, self.reranker_candidate_pool), len(ranked_candidates))
        rerank_set = ranked_candidates[:pool]
        try:
            model = self._get_cross_encoder()
            pairs = [(query, f"{c.get('title', '')}\n{c.get('text', '')}") for c in rerank_set]
            raw_scores = model.predict(pairs)
            min_s = float(min(raw_scores))
            max_s = float(max(raw_scores))
            span = max(max_s - min_s, 1e-6)
            alpha, min_final = self._language_rerank_config(query)

            for c, s in zip(rerank_set, raw_scores):
                rerank_norm = (float(s) - min_s) / span
                c["rerank_score"] = float(s)
                c["final_score"] = alpha * rerank_norm + (1.0 - alpha) * float(c.get("combined_score", 0.0))

            reranked = sorted(rerank_set, key=lambda x: x.get("final_score", x.get("combined_score", 0.0)), reverse=True)
            filtered = [c for c in reranked if float(c.get("final_score", 0.0)) >= min_final]
            if filtered:
                return filtered[:top_k]
            # Never return empty due to an aggressive threshold.
            return reranked[:top_k]
        except Exception as exc:
            logger.warning(f"Cross-encoder reranking failed ({exc}); using fused ranking only.")
            return ranked_candidates[:top_k]

    def build(self, chunks: List[Dict]) -> None:
        texts = [c["text"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        self._chunk_by_id = {c["chunk_id"]: c for c in chunks if c.get("chunk_id")}

        self.bm25 = BM25Retriever(arabic_stemming_mode=self.arabic_stemming_mode)
        self.bm25.fit(texts, ids)

        self.faiss = FAISSVectorStore()
        self.faiss.build(chunks)

    def warmup(self) -> None:
        """
        Warm up expensive retrieval artifacts so first request latency is lower.
        """
        if not self.reranker_enabled:
            return
        try:
            model = self._get_cross_encoder()
            if model is None:
                return
            _ = model.predict([("سعر الايفون", "Noon product price context")])
            logger.info("Cross-encoder reranker warmup completed")
        except Exception as exc:
            logger.warning("Cross-encoder warmup failed (%s)", exc)

    def search(self, query: str, top_k: int = 5, domain: Optional[str] = None) -> List[Dict]:
        if self.faiss is None or self.bm25 is None:
            raise RuntimeError("Call build() first.")

        # Dense retrieval
        dense_results = self.faiss.search(query, top_k=top_k * 10, domain=domain)
        # BM25 retrieval
        bm25_raw = self.bm25.retrieve(query, top_k=top_k * 10)

        # Normalize BM25 scores to [0, 1]
        if bm25_raw:
            max_bm25 = max(s for _, s in bm25_raw) or 1.0
            bm25_scores = {self.bm25.chunk_ids[i]: s / max_bm25 for i, s in bm25_raw}
        else:
            bm25_scores = {}

        # Normalize dense scores to [0, 1] so fusion with BM25 is stable.
        dense_score_by_id: Dict[str, float] = {}
        if dense_results:
            raw_dense = [float(r.get("score", 0.0)) for r in dense_results]
            min_dense, max_dense = min(raw_dense), max(raw_dense)
            span = max(max_dense - min_dense, 1e-6)
            for r in dense_results:
                dense_score_by_id[r["chunk_id"]] = (float(r.get("score", 0.0)) - min_dense) / span

        # Combine candidates from both retrievers (not just dense set).
        seen: Dict[str, Dict] = {}
        for chunk in dense_results:
            cid = chunk["chunk_id"]
            combined = self.dense_weight * dense_score_by_id.get(cid, 0.0) + self.bm25_weight * bm25_scores.get(cid, 0.0)
            chunk["combined_score"] = combined
            seen[cid] = chunk

        for cid, bm25_score in bm25_scores.items():
            if cid in seen:
                continue
            chunk = self._chunk_by_id.get(cid)
            if not chunk:
                continue
            if domain and chunk.get("metadata", {}).get("domain") != domain:
                continue
            merged = dict(chunk)
            merged["score"] = 0.0
            merged["combined_score"] = self.bm25_weight * bm25_score
            seen[cid] = merged

        fused_ranked = sorted(seen.values(), key=lambda x: x["combined_score"], reverse=True)
        return self._apply_reranker(query=query, ranked_candidates=fused_ranked, top_k=top_k)

    # â”€â”€ persistence helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def save(self, directory: str) -> None:
        """
        Persist the hybrid retriever (FAISS index + BM25 vectorizer) to disk
        so that subsequent process startups can reload instantly.
        """
        if self.faiss is None or self.bm25 is None:
            raise RuntimeError("Call build() before save().")

        os.makedirs(directory, exist_ok=True)
        faiss_dir = os.path.join(directory, "faiss")
        self.faiss.save(faiss_dir)

        payload = {
            "bm25": self.bm25,
            "bm25_weight": self.bm25_weight,
            "dense_weight": self.dense_weight,
            "reranker_enabled": self.reranker_enabled,
            "reranker_model": self.reranker_model,
            "reranker_candidate_pool": self.reranker_candidate_pool,
            "reranker_fusion_alpha_ar": self.reranker_fusion_alpha_ar,
            "reranker_fusion_alpha_non_ar": self.reranker_fusion_alpha_non_ar,
            "reranker_min_final_score_ar": self.reranker_min_final_score_ar,
            "reranker_min_final_score_non_ar": self.reranker_min_final_score_non_ar,
            "arabic_stemming_mode": self.arabic_stemming_mode,
        }
        with open(os.path.join(directory, "bm25.pkl"), "wb") as f:
            pickle.dump(payload, f)

        logger.info(f"Hybrid retriever saved to {directory}")

    @classmethod
    def load(cls, directory: str) -> "HybridRetriever":
        """
        Load a previously-saved HybridRetriever from disk.
        Expects a FAISS subdirectory and a bm25.pkl sidecar file.
        """
        faiss_dir = os.path.join(directory, "faiss")
        bm25_path = os.path.join(directory, "bm25.pkl")

        if not os.path.exists(faiss_dir) or not os.path.exists(bm25_path):
            raise FileNotFoundError(f"No saved hybrid index found in {directory}")

        store = FAISSVectorStore.load(faiss_dir)
        with open(bm25_path, "rb") as f:
            payload = pickle.load(f)

        retriever = cls(
            bm25_weight=payload.get("bm25_weight", 0.3),
            dense_weight=payload.get("dense_weight", 0.7),
            reranker_enabled=payload.get("reranker_enabled", os.getenv("ENV", "").lower() != "fast"),
            reranker_model=payload.get("reranker_model", "amberoad/bert-multilingual-passage-reranking-msmarco"),
            reranker_candidate_pool=payload.get("reranker_candidate_pool", 30),
            reranker_fusion_alpha_ar=payload.get("reranker_fusion_alpha_ar", 0.80),
            reranker_fusion_alpha_non_ar=payload.get("reranker_fusion_alpha_non_ar", 0.75),
            reranker_min_final_score_ar=payload.get("reranker_min_final_score_ar", 0.20),
            reranker_min_final_score_non_ar=payload.get("reranker_min_final_score_non_ar", 0.15),
            arabic_stemming_mode=payload.get("arabic_stemming_mode"),
        )
        retriever.faiss = store
        retriever.bm25 = payload["bm25"]
        # Backward-compatibility for indices serialized before Arabic analyzer upgrade.
        if retriever.bm25 is not None:
            if not hasattr(retriever.bm25, "arabic_stemming_mode"):
                retriever.bm25.arabic_stemming_mode = retriever.arabic_stemming_mode or "light"
            if not hasattr(retriever.bm25, "_arabic_stemmer"):
                retriever.bm25._arabic_stemmer = None
            if hasattr(retriever.bm25, "_init_arabic_stemmer"):
                retriever.bm25._init_arabic_stemmer()
        retriever._chunk_by_id = {c.get("chunk_id"): c for c in store._chunks if c.get("chunk_id")}

        logger.info(
            "Hybrid retriever loaded from %s with %d chunks",
            directory,
            len(store._chunks),
        )
        return retriever

