"""Text-extraction metrics of Part I (`config.TEXT`).

Six metrics compare an extracted JSON record against the expert annotation: BLEU, ROUGE-1, METEOR,
BERTScore, exact field match and Jaccard overlap. The committee score is the mean of the three listed in
`config.TEXT["committee"]`. A metric whose package is missing returns None and is listed in `skipped`.

    scores = metrics.score_all(expert_json, ai_json)      # {"scores": {...}, "skipped": [...]}
    metrics.committee(scores["scores"])                   # mean of BERTScore, ROUGE-1 and METEOR
"""
from __future__ import annotations

import importlib.util
import json
import re

from . import config

NAMES = tuple(config.TEXT["all_metrics"])
_REQUIRES = {"bleu": "nltk", "rouge_1": "rouge_score", "meteor": "nltk", "bertscore": "bert_score"}


def _has(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens (NLTK when installed, a simple word pattern otherwise)."""
    if _has("nltk"):
        import nltk
        for resource, path in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")):
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(resource, quiet=True)
        try:
            return nltk.word_tokenize(text.lower())
        except LookupError:
            pass
    return re.findall(r"\w+", text.lower())


def extract_json(content: str) -> str | None:
    """The JSON block of a model answer: a fenced block, a bare object, or the longest valid object found."""
    if not content or not content.strip():
        return None
    start = content.find("```json\n")
    if start != -1:
        end = content.find("\n```", start + 8)
        if end != -1:
            return content[start + 8:end].strip()
    text = content.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    decoder = json.JSONDecoder()
    best = None
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            candidate = text[start:start + end]
            if best is None or len(candidate) > len(best):
                best = candidate
    return best


def bleu(reference: str, candidate: str) -> float | None:
    if not _has("nltk"):
        return None
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    ref, cand = tokenize(reference), tokenize(candidate)
    if not ref or not cand:
        return 0.0
    return float(sentence_bleu([ref], cand, smoothing_function=SmoothingFunction().method1))


def rouge_1(reference: str, candidate: str) -> float | None:
    if not _has("rouge_score"):
        return None
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    return float(scorer.score(reference, candidate)["rouge1"].fmeasure)


def meteor(reference: str, candidate: str) -> float | None:
    if not _has("nltk"):
        return None
    import nltk
    from nltk.translate.meteor_score import meteor_score
    for resource, path in (("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)
    ref, cand = tokenize(reference), tokenize(candidate)
    if not ref or not cand:
        return 0.0
    return float(meteor_score([ref], cand))


def bertscore(reference: str, candidate: str, model: str | None = None) -> float | None:
    if not _has("bert_score"):
        return None
    from bert_score import score
    _, _, f1 = score([candidate], [reference], model_type=model or config.TEXT["bertscore_model"], verbose=False)
    return float(f1.item())


def exact_match(expert: str, candidate: str) -> float:
    """Share of the first expert record's fields that the extraction reproduces after lower-casing."""
    try:
        expert_doc = json.loads(extract_json(expert) or "")
        candidate_doc = json.loads(extract_json(candidate) or "")
    except (json.JSONDecodeError, TypeError):
        return 0.0
    expert_records = expert_doc.get("records") or []
    candidate_records = candidate_doc.get("records") or []
    if not expert_records or not candidate_records:
        return 0.0
    gold, pred = expert_records[0], candidate_records[0]
    if not gold:
        return 0.0
    hits = sum(1 for k, v in gold.items()
               if k in pred and str(pred[k]).strip().lower() == str(v).strip().lower())
    return hits / len(gold)


def jaccard(reference: str, candidate: str) -> float:
    ref, cand = set(tokenize(reference)), set(tokenize(candidate))
    if not ref or not cand:
        return 0.0
    return len(ref & cand) / len(ref | cand)


def score_all(expert: str, candidate: str) -> dict:
    """Every available metric of `config.TEXT["all_metrics"]` plus the committee score."""
    scores, skipped = {}, []
    for name in NAMES:
        if name == "exact_match":
            scores[name] = exact_match(expert, candidate)
            continue
        if name == "jaccard":
            scores[name] = jaccard(expert, candidate)
            continue
        value = {"bleu": bleu, "rouge_1": rouge_1, "meteor": meteor, "bertscore": bertscore}[name](expert, candidate)
        if value is None:
            skipped.append(f"{name} ({_REQUIRES[name]} is not installed)")
        else:
            scores[name] = value
    scores["committee"] = committee(scores)
    return {"scores": scores, "skipped": skipped}


def committee(scores: dict, names: list[str] | None = None) -> float:
    """Mean of the committee metrics that were computed."""
    names = config.TEXT["committee"] if names is None else names
    values = [scores[n] for n in names if scores.get(n) is not None]
    return float(sum(values) / len(values)) if values else 0.0
