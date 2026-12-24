from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from ..core.exceptions import ConfigError
from ..core.protocols import ModelBackend, Scorer
from ..core.registry import default_registry
from ..core.types import Episode, PredictionRecord, PromptConfig, Query, ReferenceLabel, ScoreRecord

_PUNCT_TABLE = str.maketrans("", "", string.punctuation + "。，、？！；：“”‘’（）【】《》")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def normalize_text(text: str) -> str:
    s = (text or "").strip().lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def extract_mcq_option(prediction: str, choices: dict[str, str] | None = None) -> str:
    """Extract a valid option letter or return an empty string."""
    text = (prediction or "").strip()
    if not text:
        return ""
    valid_letters = sorted(choices.keys()) if choices else ["A", "B", "C", "D", "E", "F"]
    letter_group = "|".join(re.escape(l.upper()) for l in valid_letters)

    # Prefer explicit answers over letters found in the explanation.
    m = re.fullmatch(rf"[\(\[\s]*({letter_group})[\)\]\.\s:]*", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    m = re.search(
        rf"(?:answer|option|choice|答案|选择)\s*(?:is|:|：)?\s*[\(\[]?({letter_group})[\)\]]?\b",
        text,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()

    m = re.match(rf"^[\(\[]?({letter_group})[\)\]\.\:\-\s]+", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    if choices:
        norm_pred = normalize_text(text)
        for letter, opt_text in choices.items():
            if norm_pred and norm_pred == normalize_text(opt_text):
                return letter.upper()

    # Use a standalone letter only as a last resort.
    m = re.search(rf"\b({letter_group})\b", text)
    if m:
        return m.group(1).upper()
    return ""


class ExactMatchScorer:
    """Compare answers after trimming outer whitespace."""

    name = "exact_match"

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        pred = prediction.prediction.strip()
        targets = [reference.answer.strip(), *(a.strip() for a in reference.acceptable_answers)]
        ok = pred in targets
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=1.0 if ok else 0.0,
            correct=ok,
            prediction=prediction.prediction,
            reference=reference.answer,
        )


class NormalizedExactMatchScorer:
    """Ignore case, punctuation, and English articles."""

    name = "normalized_exact_match"

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        pred = normalize_text(prediction.prediction)
        targets = [normalize_text(reference.answer), *(normalize_text(a) for a in reference.acceptable_answers)]
        ok = pred in targets
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=1.0 if ok else 0.0,
            correct=ok,
            prediction=prediction.prediction,
            reference=reference.answer,
            details={"normalized_prediction": pred},
        )


class MCQScorer:
    """Compare extracted option letters."""

    name = "mcq"

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        choices = episode.query.choices or reference.metadata.get("choices") or {}
        extracted_pred = extract_mcq_option(prediction.prediction, choices=choices)
        extracted_ref = extract_mcq_option(reference.answer, choices=choices) or reference.answer.strip().upper()
        ok = bool(extracted_pred) and extracted_pred == extracted_ref
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=1.0 if ok else 0.0,
            correct=ok,
            prediction=prediction.prediction,
            reference=reference.answer,
            details={"extracted_prediction": extracted_pred, "extracted_reference": extracted_ref},
        )


class VQAScorer:
    """Average agreement across ten leave-one-out panels, or match a list of aliases."""

    name = "vqa"

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        pred = normalize_text(prediction.prediction)
        answers = [normalize_text(a) for a in reference.acceptable_answers]
        details = {"normalized_prediction": pred}
        if len(answers) == 10:
            hits = answers.count(pred)
            # Each matching annotator leaves one fewer match in their panel.
            score = sum(min(3, hits - int(a == pred)) for a in answers) / 30
            details.update(protocol="leave_one_out", matches=hits)
        else:
            score = float(pred in {normalize_text(reference.answer), *answers})
            details.update(protocol="normalized_alias")
        ok = score == 1.0
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=score,
            correct=ok,
            prediction=prediction.prediction,
            reference=reference.answer,
            details=details,
        )


class ContainsScorer:
    """Check whether the normalized prediction contains the reference."""

    name = "contains"

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        pred = normalize_text(prediction.prediction)
        targets = [normalize_text(reference.answer), *(normalize_text(a) for a in reference.acceptable_answers)]
        ok = any(t and t in pred for t in targets)
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=1.0 if ok else 0.0,
            correct=ok,
            prediction=prediction.prediction,
            reference=reference.answer,
        )


class TokenF1Scorer:
    """Compute token F1 for English words and CJK characters."""

    name = "token_f1"

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        pred_tokens = _TOKEN_RE.findall(normalize_text(prediction.prediction))
        targets = [reference.answer, *reference.acceptable_answers]
        best_f1 = 0.0
        for t in targets:
            ref_tokens = _TOKEN_RE.findall(normalize_text(t))
            if not pred_tokens and not ref_tokens:
                best_f1 = max(best_f1, 1.0)
                continue
            if not pred_tokens or not ref_tokens:
                continue
            common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
            if common == 0:
                continue
            prec = common / len(pred_tokens)
            rec = common / len(ref_tokens)
            f1 = 2 * prec * rec / (prec + rec)
            best_f1 = max(best_f1, f1)
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=round(best_f1, 6),
            correct=best_f1 >= 1.0 - 1e-9,
            prediction=prediction.prediction,
            reference=reference.answer,
        )


class LLMJudgeScorer:
    """Keep predictions available when the judge is offline."""

    name = "llm_judge"

    def __init__(self, *, judge_backend: ModelBackend | None = None) -> None:
        self.judge_backend = judge_backend

    def is_available(self) -> bool:
        return self.judge_backend is not None

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord:
        if self.judge_backend is None:
            raise RuntimeError("LLM judge backend is not configured.")
        from ..core.types import ContentPart
        from ..prompts.renderer import PromptRenderer

        prompt_text = (
            f"Question: {episode.query.text}\n"
            f"Reference Answer: {reference.answer}\n"
            f"Model Prediction: {prediction.prediction}\n"
            "Respond with YES if the model prediction matches the reference answer, else NO."
        )
        judge_query = Query(id=f"judge:{episode.episode_id}", parts=(ContentPart.from_text(prompt_text),))
        rendered = PromptRenderer().render(judge_query, (), PromptConfig())
        judge_ep = Episode(
            episode_id=f"judge:{episode.episode_id}",
            query=judge_query,
            demos=(),
            bank_version="",
            selector_name="judge",
            requested_k=0,
            actual_k=0,
            shortfall=0,
            seed=None,
            prompt_config=PromptConfig(),
            request_fingerprint=rendered.request_fingerprint,
            episode_fingerprint=rendered.request_fingerprint,
        )
        verdict = self.judge_backend.generate(judge_ep, rendered).prediction.strip().upper()
        ok = verdict.startswith("YES") or verdict == "1"
        return ScoreRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            scorer_name=self.name,
            score=1.0 if ok else 0.0,
            correct=ok,
            prediction=prediction.prediction,
            reference=reference.answer,
            details={"judge_verdict": verdict},
        )


def build_scorer_from_config(cfg: str | dict[str, Any] | Scorer | None) -> Scorer:
    if cfg is None:
        return ExactMatchScorer()
    if isinstance(cfg, str):
        if default_registry.has("scorer", cfg):
            return default_registry.create("scorer", cfg)
        raise ConfigError(f"Unknown scorer: {cfg!r}")
    if isinstance(cfg, dict):
        c = dict(cfg)
        sname = str(c.pop("type", c.pop("name", "exact_match")))
        if default_registry.has("scorer", sname):
            return default_registry.create("scorer", sname, **c)
        raise ConfigError(f"Unknown scorer: {sname!r}")
    return cfg


default_registry.register("scorer", "exact_match", ExactMatchScorer)
default_registry.register("scorer", "em", ExactMatchScorer)
default_registry.register("scorer", "normalized_exact_match", NormalizedExactMatchScorer)
default_registry.register("scorer", "normalized_em", NormalizedExactMatchScorer)
default_registry.register("scorer", "mcq", MCQScorer)
default_registry.register("scorer", "vqa", VQAScorer)
default_registry.register("scorer", "contains", ContainsScorer)
default_registry.register("scorer", "token_f1", TokenF1Scorer)
default_registry.register("scorer", "f1", TokenF1Scorer)
default_registry.register("scorer", "llm_judge", LLMJudgeScorer)
