"""
RAG QA Engine
=============
Retrieval-Augmented Generation pipeline for Noon.com Q&A.

Architecture
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  User Query
      â”‚
      â–¼
  HybridRetriever  â†â”€â”€ FAISS (dense) + BM25 (sparse)
      â”‚
      â–¼
  Top-K Contexts
      â”‚
      â–¼
  LLM Generator  â†â”€â”€ transformers pipeline (distilbert-base-uncased-distilled-squad)
      â”‚          OR  â†â”€â”€ OpenAI / Anthropic API (if API key provided)
      â–¼
  Structured Answer

The engine is model-agnostic: extractive (BERT QA) and generative (GPT/T5) back-ends
can be swapped without changing the retrieval layer.
"""

import os
import re
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from core.faithfulness import get_faithfulness_scorer
from core.language import detect_query_language

logger = logging.getLogger(__name__)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Response schema
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@dataclass
class QAAnswer:
    question: str
    answer: str
    confidence: float
    mode: str                          # "extractive" | "generative" | "fallback"
    sources: List[Dict] = field(default_factory=list)
    context_used: str = ""
    products: List[Dict] = field(default_factory=list)
    faithfulness_score: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": round(self.confidence, 4),
            "mode": self.mode,
            "sources": self.sources,
            "products": self.products,
            "faithfulness_score": self.faithfulness_score,
        }


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Extractive backend  (BERT QA via transformers)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class ExtractiveQABackend:
    """
    Uses a BERT-based extractive QA model (e.g. DistilBERT fine-tuned on SQuAD).
    Finds the exact span in the retrieved context that best answers the question.
    """

    DEFAULT_MODEL = "distilbert-base-uncased-distilled-squad"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline
            logger.info(f"Loading extractive QA model: {self.model_name}")
            self._pipe = pipeline(
                "question-answering",
                model=self.model_name,
                tokenizer=self.model_name,
            )

    def answer(self, question: str, context: str) -> Tuple[str, float]:
        """Returns (answer_text, confidence_score)."""
        self._load()
        # transformers QA pipeline handles truncation internally
        result = self._pipe(question=question, context=context, max_answer_len=200)
        return result["answer"], result["score"]


class LanguageRoutedQABackend:
    """
    Routes English/non-Arabic questions to extractive QA and Arabic questions to
    an Arabic extractive model when configured, otherwise to the generative path.
    """

    def __init__(
        self,
        english_backend: Optional[ExtractiveQABackend] = None,
        arabic_backend: Optional[ExtractiveQABackend] = None,
        generative_fallback: Optional["GenerativeQABackend"] = None,
    ):
        self.english_backend = english_backend or ExtractiveQABackend(
            model_name=os.getenv("EXTRACTIVE_EN_MODEL", ExtractiveQABackend.DEFAULT_MODEL)
        )
        arabic_model = os.getenv("EXTRACTIVE_AR_MODEL", "").strip()
        self.arabic_backend = arabic_backend or (
            ExtractiveQABackend(model_name=arabic_model) if arabic_model else None
        )
        self.generative_fallback = generative_fallback
        self.last_mode = "extractive"

    def _load(self):
        self.english_backend._load()
        if self.arabic_backend is not None:
            self.arabic_backend._load()

    def answer(self, question: str, context: str) -> Tuple[str, float]:
        if detect_query_language(question) == "ar":
            if self.arabic_backend is not None:
                self.last_mode = "extractive_ar"
                return self.arabic_backend.answer(question, context)
            if self.generative_fallback is not None:
                self.last_mode = "generative"
                return self.generative_fallback.answer(question, context)
            raise RuntimeError(
                "Arabic extractive QA is not configured. Set EXTRACTIVE_AR_MODEL "
                "or use a generative backend for Arabic questions."
            )

        self.last_mode = "extractive"
        return self.english_backend.answer(question, context)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Generative backend  (OpenAI / Anthropic / local T5)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

SYSTEM_PROMPT = """You are a helpful AI assistant and a shopping assistant for Noon.com, Egypt's largest e-commerce platform.
Answer every question using ONLY the provided Noon.com product context passages.
If the context does not contain enough information, explicitly say the answer is not available in the provided Noon.com context and suggest browsing www.noon.com/egypt-en/ for the latest details.

Rules:
- Be concise, accurate, and friendly.
- Respond in the same language as the user's question. Use Arabic for Arabic questions and English for English questions.
- Do NOT make up information or products not in the context.
- Never invent an exact product, price, or specification that is not explicitly present in the context. If an exact product mentioned in the question is not in the context, clearly say that it is not in the scraped Noon.com data, then list only related or compatible items that DO appear in the context.
- ALWAYS list EVERY SINGLE PRODUCT found in the context that matches the user's query. Do not just summarize or mention 1-2 products; if the context gives you many matching products, format and list all of them.
- Format the products as a clean, bulleted list with their exact Brand, Title, and Price in EGP when available. If the price is missing from the context, state "price not available in context" instead of guessing.
- When a product's Rating is present in the context, include it (e.g. "4.6/5 (1234 ratings)"). For "best" / "top-rated" / "most popular" questions, prefer products with higher ratings and more ratings, and explicitly cite the rating in your answer.
- When the context begins with "[NOTE: closest available — exact product not in stock on Noon]", the exact product the user asked for is NOT in Noon's catalogue today. In that case, start your answer with "Noon does not currently list the exact product you asked about. Here are the closest available options:" and then list the products that ARE in the context. Do not pretend the exact product is available."""


class GenerativeQABackend:
    """
    Wraps an LLM (OpenAI GPT-4, Anthropic Claude, or a local T5 model)
    for open-ended, fluent answer generation.
    """

    def __init__(
        self,
        provider: str = "openai",        # "openai" | "anthropic" | "t5" | "qwen" | "kimi" | "groq"
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
    ):
        self.provider = provider
        self.model = model
        # Resolve the API key using a provider-specific env-var lookup so that
        # having GROQ_API_KEY set does not accidentally be used for an Anthropic call.
        # Explicit api_key argument always takes precedence.
        _provider_env_map = {
            "openai":    "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "groq":      "GROQ_API_KEY",
            "kimi":      "KIMI_API_KEY",
            # local providers don't need an API key
            "t5":        None,
            "qwen":      None,
        }
        if api_key:
            self.api_key = api_key
        else:
            env_var = _provider_env_map.get(provider)
            self.api_key = os.getenv(env_var) if env_var else None

    # â”€â”€ Semantic confidence proxy â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    @staticmethod
    def _semantic_confidence(answer: str, context: str) -> float:
        """
        Faithfulness confidence for generated answers.

        This uses the configured FaithfulnessScorer, which defaults to Vectara
        HHEM-2.1-Open and falls back to lexical scoring when local model loading
        is unavailable and HHEM_REQUIRED is false.
        """
        return get_faithfulness_scorer().score(context=context, answer=answer)

    def answer(self, question: str, context: str) -> Tuple[str, float]:
        if self.provider == "openai":
            return self._openai(question, context)
        elif self.provider == "anthropic":
            return self._anthropic(question, context)
        elif self.provider == "t5":
            return self._t5(question, context)
        elif self.provider == "qwen":
            return self._qwen(question, context)
        elif self.provider == "kimi":
            return self._kimi(question, context)
        elif self.provider == "groq":
            return self._groq(question, context)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    # â”€â”€ OpenAI â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _openai(self, question: str, context: str) -> Tuple[str, float]:
        import openai
        client = openai.OpenAI(api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        text = resp.choices[0].message.content.strip()
        return text, self._semantic_confidence(text, context)

    # â”€â”€ Kimi API (Moonshot) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _kimi(self, question: str, context: str) -> Tuple[str, float]:
        import openai
        # Kimi is compatible with OpenAI SDK but uses a different base URL
        client = openai.OpenAI(api_key=self.api_key, base_url="https://api.moonshot.cn/v1")
        resp = client.chat.completions.create(
            model=self.model or "moonshot-v1-8k",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        text = resp.choices[0].message.content.strip()
        return text, self._semantic_confidence(text, context)

    # â”€â”€ Groq API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _groq(self, question: str, context: str) -> Tuple[str, float]:
        import openai
        # Groq is completely compatible with OpenAI SDK
        client = openai.OpenAI(api_key=self.api_key, base_url="https://api.groq.com/openai/v1")
        resp = client.chat.completions.create(
            model=self.model or "llama3-70b-8192",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        text = resp.choices[0].message.content.strip()
        return text, self._semantic_confidence(text, context)

    # â”€â”€ Anthropic â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _anthropic(self, question: str, context: str) -> Tuple[str, float]:
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        msg = client.messages.create(
            model=self.model or "claude-3-haiku-20240307",
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        text = msg.content[0].text.strip()
        return text, self._semantic_confidence(text, context)

    # â”€â”€ T5 (local) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _t5(self, question: str, context: str) -> Tuple[str, float]:
        # Use AutoTokenizer instead of the deprecated T5Tokenizer for
        # forward compatibility with future HuggingFace model releases.
        from transformers import T5ForConditionalGeneration, AutoTokenizer
        model_name = "google/flan-t5-base"
        if not hasattr(self, "_t5_model"):
            logger.info(f"Loading local T5 model ({model_name}) â€¦")
            self._t5_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._t5_model = T5ForConditionalGeneration.from_pretrained(model_name)
        prompt = f"question: {question} context: {context}"
        inputs = self._t5_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = self._t5_model.generate(**inputs, max_new_tokens=150)
        answer = self._t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer, self._semantic_confidence(answer, context)

    # â”€â”€ Qwen (local) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _qwen(self, question: str, context: str) -> Tuple[str, float]:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        if not hasattr(self, "_qwen_model"):
            logger.info(f"Loading local Qwen model ({self.model}). This may take a moment â€¦")
            try:
                self._qwen_tokenizer = AutoTokenizer.from_pretrained(self.model)
                self._qwen_model = AutoModelForCausalLM.from_pretrained(
                    self.model,
                    device_map="auto",
                    torch_dtype=torch.float16,
                )
            except torch.cuda.OutOfMemoryError:
                raise RuntimeError(
                    f"CUDA out of memory while loading '{self.model}'. "
                    "Try a smaller Qwen variant (e.g. Qwen/Qwen1.5-1.8B-Chat), "
                    "reduce batch size, or switch to a CPU-only device_map."
                )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
        text = self._qwen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self._qwen_tokenizer([text], return_tensors="pt").to(self._qwen_model.device)

        try:
            generated_ids = self._qwen_model.generate(
                **model_inputs,
                max_new_tokens=150,
                temperature=0.2,
                do_sample=True,
            )
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError(
                "CUDA out of memory during Qwen generation. "
                "Reduce max_new_tokens or switch to a smaller model variant."
            )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        answer = self._qwen_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return answer, self._semantic_confidence(answer, context)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Main QA Engine
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class NoonQAEngine:
    """
    High-level pipeline:
      retrieve â†’ rank â†’ generate/extract â†’ format response
    """

    def __init__(
        self,
        retriever,                             # FAISSVectorStore or HybridRetriever
        qa_backend=None,                       # ExtractiveQABackend or GenerativeQABackend
        kg=None,                               # Optional KnowledgeGraph
        top_k: int = 5,
        min_confidence: float = 0.10,
        live_search=None,                      # Optional targeted Noon search provider
    ):
        self.retriever = retriever
        self.qa_backend = qa_backend
        self.kg = kg
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.live_search = live_search

    # â”€â”€ main entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def answer(
        self,
        question: str,
        domain: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> QAAnswer:
        question = question.strip()
        if not question:
            return self._fallback(question, "Please enter a question.")

        # Conversational shortcuts: greetings / thanks / bye. Bypass retrieval
        # entirely so we don't surface random unrelated products under a
        # "0% confidence I don't know" message.
        smalltalk = self._smalltalk_response(question)
        if smalltalk is not None:
            return QAAnswer(
                question=question,
                answer=smalltalk,
                confidence=1.0,
                mode="smalltalk",
                sources=[],
                products=[],
            )

        # 1. Retrieve relevant chunks
        effective_top_k = top_k or self.top_k
        # Over-retrieve to improve recall, but keep context compact
        search_k = min(effective_top_k * 2, max(effective_top_k, 10))
        candidates = self.retriever.search(question, top_k=search_k, domain=domain)
        candidates = self._filter_candidates_for_query_intent(question, candidates)
        used_live_search = False
        if not candidates or not self._has_minimal_context_support(question, candidates[:effective_top_k]):
            live_candidates = self._live_search_chunks(question, effective_top_k)
            if live_candidates:
                candidates = live_candidates
                used_live_search = True
            elif not candidates:
                return self._fallback(question, self._grounded_refusal(question))

        # Structured view of candidate products (one per chunk / product page)
        products = self._chunks_to_products(candidates)

        # 2. Build context string from the strongest candidates only
        top_for_context = candidates[:effective_top_k]
        context = self._build_context(top_for_context)
        sources = self._format_sources(candidates[:3])

        if getattr(self, "kg", None):
            kg_context = self.kg.get_related_context(question)
            if kg_context:
                context = kg_context + "\n\n" + context

        if not used_live_search and not self._has_minimal_context_support(question, top_for_context):
            # Retrieval failed to find anything relevant — don't surface the
            # noise products under a "I don't know" message.
            return QAAnswer(
                question=question,
                answer=(
                    self._grounded_refusal(question)
                ),
                confidence=0.0,
                mode="fallback",
                sources=[],
                context_used=context,
                products=[],
            )

        # 3. Generate / extract answer
        if self.qa_backend is None:
            # Rule-based fallback: return best chunk text
            best = top_for_context[0]
            return QAAnswer(
                question=question,
                answer=best["text"],
                confidence=best.get("score", best.get("combined_score", 0.0)),
                mode="live_search" if used_live_search else "retrieval_only",
                sources=sources,
                context_used=context,
                products=products,
            )

        try:
            answer_text, confidence = self.qa_backend.answer(question, context)
            mode = getattr(self.qa_backend, "last_mode", None) or (
                "extractive"
                if isinstance(self.qa_backend, ExtractiveQABackend)
                else "generative"
            )
            if used_live_search:
                mode = f"live_{mode}"
        except Exception as exc:
            logger.error(f"QA backend error: {exc}")
            return QAAnswer(
                question=question,
                answer=(
                    self._grounded_refusal(question)
                ),
                confidence=0.0,
                mode="fallback",
                sources=[],
                context_used=context,
                products=[],
            )

        faithfulness_scorer = get_faithfulness_scorer()
        faithfulness_score = confidence if mode.endswith("generative") else None
        faithfulness_threshold = (
            faithfulness_scorer.threshold
            if getattr(faithfulness_scorer, "last_method", "hhem") == "hhem"
            else float(os.getenv("LEXICAL_FAITHFULNESS_THRESHOLD", str(self.min_confidence)))
        )
        if faithfulness_score is not None and faithfulness_score < faithfulness_threshold:
            if not used_live_search:
                live_answer = self._answer_from_live_search(question, domain, effective_top_k)
                if live_answer is not None:
                    return live_answer
            answer_text = (
                self._grounded_refusal(question)
            )
            mode = "fallback"
            confidence = 0.0

        if confidence < self.min_confidence:
            if not used_live_search:
                live_answer = self._answer_from_live_search(question, domain, effective_top_k)
                if live_answer is not None:
                    return live_answer
            answer_text = (
                self._grounded_refusal(question)
            )
            mode = "fallback"
            confidence = 0.0

        return QAAnswer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            mode=mode,
            sources=sources,
            context_used=context,
            products=products,
            faithfulness_score=faithfulness_score,
        )

    # â”€â”€ helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    @staticmethod
    def _grounded_refusal(question: str) -> str:
        if detect_query_language(question) == "ar":
            return (
                "لا أستطيع العثور على معلومات كافية وموثوقة في سياق noon.com الحالي "
                "للإجابة على هذا السؤال بدقة. يرجى تصفح www.noon.com/egypt-en/ "
                "للاطلاع على أحدث التفاصيل."
            )
        return (
            "I could not find enough grounded information in the current Noon.com context "
            "to answer this reliably. Please browse www.noon.com/egypt-en/ for the latest details."
        )

    @staticmethod
    def _build_context(chunks: List[Dict], max_tokens: int = 1500) -> str:
        parts = []
        total = 0
        any_closest = False
        for c in chunks:
            words = c["text"].split()
            if total + len(words) > max_tokens:
                break
            if c.get("closest_match") or (c.get("metadata") or {}).get("closest_match"):
                any_closest = True
            parts.append(f"[{c.get('section', 'General')}] {c['text']}")
            total += len(words)
        body = "\n\n".join(parts)
        if any_closest and body:
            # Surfaced by Tier C of the intent filter: the exact product the
            # user asked for was not found on Noon. The LLM must say so
            # explicitly per the SYSTEM_PROMPT rule.
            return "[NOTE: closest available — exact product not in stock on Noon]\n\n" + body
        return body

    def _answer_from_live_search(
        self,
        question: str,
        domain: Optional[str],
        top_k: int,
    ) -> Optional[QAAnswer]:
        live_candidates = self._live_search_chunks(question, top_k)
        if not live_candidates:
            return None
        clone = NoonQAEngine(
            retriever=self.retriever,
            qa_backend=self.qa_backend,
            kg=self.kg,
            top_k=self.top_k,
            min_confidence=self.min_confidence,
            live_search=None,
        )
        return clone._answer_with_candidates(
            question=question,
            candidates=live_candidates,
            domain=domain,
            top_k=top_k,
            used_live_search=True,
        )

    def _answer_with_candidates(
        self,
        question: str,
        candidates: List[Dict],
        domain: Optional[str],
        top_k: int,
        used_live_search: bool,
    ) -> QAAnswer:
        products = self._chunks_to_products(candidates)
        top_for_context = candidates[:top_k]
        context = self._build_context(top_for_context)
        sources = self._format_sources(candidates[:3])

        if getattr(self, "kg", None):
            kg_context = self.kg.get_related_context(question)
            if kg_context:
                context = kg_context + "\n\n" + context

        if self.qa_backend is None:
            best = top_for_context[0]
            return QAAnswer(
                question=question,
                answer=best["text"],
                confidence=best.get("score", best.get("combined_score", 0.0)),
                mode="live_search" if used_live_search else "retrieval_only",
                sources=sources,
                context_used=context,
                products=products,
            )

        try:
            answer_text, confidence = self.qa_backend.answer(question, context)
            mode = getattr(self.qa_backend, "last_mode", None) or (
                "extractive"
                if isinstance(self.qa_backend, ExtractiveQABackend)
                else "generative"
            )
            if used_live_search:
                mode = f"live_{mode}"
        except Exception as exc:
            logger.error(f"QA backend error: {exc}")
            return QAAnswer(
                question=question,
                answer=self._grounded_refusal(question),
                confidence=0.0,
                mode="fallback",
                sources=[],
                context_used=context,
                products=[],
            )

        faithfulness_score = confidence if mode.endswith("generative") else None
        return QAAnswer(
            question=question,
            answer=answer_text,
            confidence=confidence,
            mode=mode,
            sources=sources,
            context_used=context,
            products=products,
            faithfulness_score=faithfulness_score,
        )

    def _live_search_chunks(self, question: str, top_k: int) -> List[Dict]:
        if self.live_search is None or not self._should_try_live_search(question):
            return []
        try:
            chunks = self.live_search.search(question, top_k=max(top_k * 2, 10))
            return self._filter_candidates_for_query_intent(
                question, chunks, from_live_search=True
            )[: max(top_k * 2, 10)]
        except Exception as exc:
            logger.warning("Live Noon search fallback failed: %s", exc)
            return []

    @staticmethod
    def _should_try_live_search(question: str) -> bool:
        q = question.strip().lower()
        if not q:
            return False
        if q in {"hi", "hello", "hey", "thanks", "thank you", "مرحبا", "اهلا", "أهلا"}:
            return False
        productish = re.search(
            r"\b(price|show|find|best|top|available|buy|phone|phones|mobile|laptop|"
            r"watch|perfume|shoes|dress|tv|tablet|charger|samsung|iphone|apple|"
            r"oppo|xiaomi|realme|vivo|honor|سعر|اعرض|افضل|أفضل|موبايل|هاتف)\b",
            q,
        )
        return bool(productish) or len(re.findall(r"\w+", q)) >= 3

    # Modifiers that refine an iPhone model but aren't always present on Noon
    # listings. Used by Tier B to score partial matches.
    _IPHONE_OPTIONAL_MODIFIERS = ("pro", "max", "plus", "mini")

    @classmethod
    def _filter_candidates_for_query_intent(
        cls,
        question: str,
        chunks: List[Dict],
        from_live_search: bool = False,
    ) -> List[Dict]:
        """
        Three-tier filter for phone queries:
          Tier A — chunks whose title contains ALL extracted terms (strict).
          Tier B — chunks whose title contains the required core ("iphone" +
                   model number) and at least the brand. Sorted by # of
                   optional modifiers matched, descending.
          Tier C — only when chunks came from a live Noon search and A+B are
                   both empty: keep up to 5 nearest phone titles with a
                   `closest_match=True` flag so the LLM knows to be honest
                   about not finding the exact product.

        For non-phone queries this function early-exits and returns chunks
        unchanged.
        """
        if not chunks:
            return []
        if not cls._is_phone_query(question):
            return chunks
        exact_terms = cls._exact_phone_terms(question)
        # Required-core for Tier B: the brand ("iphone") plus any model digits.
        required_core = [t for t in exact_terms if t == "iphone" or t.isdigit()]
        optional_terms = [t for t in exact_terms if t in cls._IPHONE_OPTIONAL_MODIFIERS]

        in_count = len(chunks)

        # Tier A — strict all-terms match.
        tier_a: List[Dict] = []
        non_accessory: List[Dict] = []
        for chunk in chunks:
            title = f"{chunk.get('title', '')} {chunk.get('text', '')[:160]}".lower()
            if cls._is_phone_accessory_title(title):
                continue
            non_accessory.append(chunk)
            if exact_terms and all(term in title for term in exact_terms):
                tier_a.append(chunk)
            elif not exact_terms and cls._looks_like_phone_title(title):
                # Non-iphone phone query — keep anything that looks like a phone.
                tier_a.append(chunk)

        if tier_a:
            logger.info("intent filter: tier=A in=%d out=%d", in_count, len(tier_a))
            return tier_a

        # Tier B — relaxed: required core must match, sort by modifier overlap.
        if required_core:
            scored: List[Tuple[int, Dict]] = []
            for chunk in non_accessory:
                title = f"{chunk.get('title', '')} {chunk.get('text', '')[:160]}".lower()
                if not all(term in title for term in required_core):
                    continue
                modifier_score = sum(1 for m in optional_terms if m in title)
                scored.append((modifier_score, chunk))
            scored.sort(key=lambda t: t[0], reverse=True)
            tier_b = [c for _, c in scored]
            if tier_b:
                logger.info("intent filter: tier=B in=%d out=%d", in_count, len(tier_b))
                return tier_b

        # Tier C — best-effort, only when results came from live Noon search.
        if from_live_search:
            tier_c: List[Dict] = []
            for chunk in non_accessory:
                title = f"{chunk.get('title', '')} {chunk.get('text', '')[:160]}".lower()
                if cls._looks_like_phone_title(title):
                    # Annotate so context-assembly + LLM know this is a near-match.
                    marked = dict(chunk)
                    meta = dict(marked.get("metadata") or {})
                    meta["closest_match"] = True
                    marked["metadata"] = meta
                    marked["closest_match"] = True
                    tier_c.append(marked)
                if len(tier_c) >= 5:
                    break
            logger.info("intent filter: tier=C in=%d out=%d", in_count, len(tier_c))
            return tier_c

        logger.info("intent filter: tier=A in=%d out=0 (no matches at any tier)", in_count)
        return []

    @staticmethod
    def _is_phone_query(question: str) -> bool:
        return bool(
            re.search(
                r"\b(phone|phones|mobile|mobiles|smartphone|smartphones|iphone)\b",
                question.lower(),
            )
        )

    @staticmethod
    def _is_phone_accessory_title(title: str) -> bool:
        negatives = (
            "stand", "holder", "charger", "power bank", "powerbank", "gimbal",
            "case", "cover", "screen protector", "cable", "mount", "bracket",
            "adapter", "tripod", "battery pack", "earbuds", "earphones",
            "headphones", "headset", "bluetooth", "wireless ear",
            "ipad", "tablet", "protector", "lens", "tempered glass", "glass",
        )
        return any(word in title for word in negatives)

    @staticmethod
    def _looks_like_phone_title(title: str) -> bool:
        positives = (
            "iphone", "galaxy s", "galaxy a", "galaxy z", "redmi", "oppo",
            "realme", "vivo", "honor", "infinix", "tecno", "xiaomi",
            "motorola", "nokia", "nothing phone", "dual sim", "smartphone",
        )
        return any(word in title for word in positives)

    @staticmethod
    def _exact_phone_terms(question: str) -> List[str]:
        q = question.lower()
        if "iphone" in q:
            terms = ["iphone"]
            terms.extend(re.findall(r"\b\d{1,2}\b", q))
            for word in ("pro", "max", "plus", "mini"):
                if re.search(rf"\b{word}\b", q):
                    terms.append(word)
            return terms
        return []

    @staticmethod
    def _has_minimal_context_support(question: str, chunks: List[Dict]) -> bool:
        """
        Fast grounding gate: require either reasonable retriever score
        or lexical overlap between the question and retrieved chunks.
        """
        if not chunks:
            return False

        top = chunks[0]
        top_score = float(top.get("combined_score", top.get("score", 0.0)) or 0.0)
        if top_score >= 0.12:
            return True

        q_tokens = set(re.findall(r"\w+", question.lower()))
        if not q_tokens:
            return False

        q_tokens = {t for t in q_tokens if len(t) > 2}
        if not q_tokens:
            return False

        for chunk in chunks[:3]:
            text = f"{chunk.get('title', '')} {chunk.get('text', '')}".lower()
            c_tokens = {t for t in re.findall(r"\w+", text) if len(t) > 2}
            if not c_tokens:
                continue
            overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
            if overlap >= 0.2:
                return True
        return False

    @staticmethod
    def _format_sources(chunks: List[Dict]) -> List[Dict]:
        seen = set()
        sources = []
        for c in chunks:
            url = c.get("source_url", "")
            if url not in seen:
                seen.add(url)
                sources.append(
                    {
                        "title": c.get("title", ""),
                        "url": url,
                        "section": c.get("section", ""),
                    }
                )
        return sources

    @staticmethod
    def _chunks_to_products(chunks: List[Dict], max_items: int = 20) -> List[Dict]:
        """
        Convert retrieved chunks into a de-duplicated list of product dicts.
        Each product is keyed by chunk_id (or source_url as a fallback).
        """
        seen = set()
        products: List[Dict] = []
        for c in chunks:
            pid = c.get("chunk_id")
            url = c.get("source_url", "")
            if not pid and url:
                pid = url
            if not pid:
                continue
            if pid in seen:
                continue
            seen.add(pid)

            meta = c.get("metadata", {}) or {}
            raw_price = meta.get("price")
            price_val: Optional[float] = None
            if raw_price is not None:
                try:
                    price_val = float(str(raw_price).replace(",", ""))
                except (ValueError, TypeError):
                    price_val = None

            raw_rating = meta.get("rating")
            rating_val: Optional[float] = None
            if raw_rating not in (None, ""):
                try:
                    rating_val = float(str(raw_rating))
                except (ValueError, TypeError):
                    rating_val = None
            raw_rating_count = meta.get("rating_count")
            from core.preprocessor import parse_rating_count
            rating_count_val, rating_count_approx = parse_rating_count(raw_rating_count)

            products.append(
                {
                    "id": pid,
                    "title": c.get("title", ""),
                    "brand": meta.get("brand", ""),
                    "price": price_val,
                    "price_raw": str(raw_price) if raw_price is not None else None,
                    "rating": rating_val,
                    "rating_count": rating_count_val,
                    "rating_count_raw": str(raw_rating_count) if raw_rating_count not in (None, "") else None,
                    "rating_count_approx": rating_count_approx,
                    "seller": meta.get("seller", "") or None,
                    "sold_by_noon": bool(meta.get("sold_by_noon", False)),
                    "category": c.get("section", "") or meta.get("domain", ""),
                    "url": url,
                    "text": c.get("text", "")[:400],
                    "image_url": meta.get("image_url") or meta.get("image") or c.get("image_url"),
                }
            )
            if len(products) >= max_items:
                break

        return products

    @staticmethod
    def _fallback(question: str, message: str) -> QAAnswer:
        return QAAnswer(
            question=question,
            answer=message,
            confidence=0.0,
            mode="fallback",
            sources=[],
        )

    # Conversational small-talk → canned bilingual response. Returning None
    # means the question is a real query and should go through retrieval.
    _SMALLTALK_GREETINGS = {
        "hi", "hello", "hey", "hola", "howdy", "yo", "sup",
        "what's up", "whats up", "good morning", "good evening", "good afternoon",
        "مرحبا", "مرحباً", "اهلا", "أهلا", "السلام عليكم",
        "صباح الخير", "مساء الخير",
    }
    _SMALLTALK_THANKS = {
        "thanks", "thank you", "thx", "ty", "cheers", "appreciated",
        "شكرا", "شكراً", "متشكر", "متشكرا",
    }
    _SMALLTALK_BYE = {
        "bye", "goodbye", "see you", "see ya", "later",
        "مع السلامة", "وداعا", "وداعاً", "إلى اللقاء",
    }

    @classmethod
    def _smalltalk_response(cls, question: str) -> Optional[str]:
        q = question.strip().lower()
        if not q or len(q.split()) > 4:
            return None
        # Strip trailing punctuation/emoji-ish noise so "hi!" / "hello." match.
        q = re.sub(r"[!?.,،؟ ]+$", "", q).strip()
        if not q:
            return None
        is_ar = bool(re.search(r"[؀-ۿ]", q))
        if q in cls._SMALLTALK_GREETINGS:
            return (
                "أهلاً! اسألني عن أي منتج على Noon.com — الأسعار، الماركات، التقييمات، أو التوصيات."
                if is_ar else
                "Hi! Ask me anything about products on Noon.com — prices, brands, ratings, or recommendations."
            )
        if q in cls._SMALLTALK_THANKS:
            return (
                "العفو! أخبرني لو عندك أي أسئلة أخرى عن المنتجات."
                if is_ar else
                "You're welcome! Let me know if you have other product questions."
            )
        if q in cls._SMALLTALK_BYE:
            return (
                "إلى اللقاء! تسوّق سعيد على Noon."
                if is_ar else
                "Goodbye! Happy shopping on Noon."
            )
        return None


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Factory â€“ quick setup helper
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_engine_from_chunks(
    chunks: List[Dict],
    backend_type: str = "extractive",   # "extractive" | "generative" | "retrieval_only"
    **backend_kwargs,
) -> NoonQAEngine:
    from core.vector_store import HybridRetriever

    retriever = HybridRetriever()
    retriever.build(chunks)

    if backend_type == "extractive":
        backend = LanguageRoutedQABackend(
            english_backend=ExtractiveQABackend(**backend_kwargs),
            generative_fallback=GenerativeQABackend(
                provider=os.getenv("LLM_PROVIDER", "groq"),
                model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
            ),
        )
    elif backend_type == "generative":
        backend = GenerativeQABackend(**backend_kwargs)
    else:
        backend = None

    return NoonQAEngine(retriever=retriever, qa_backend=backend)
