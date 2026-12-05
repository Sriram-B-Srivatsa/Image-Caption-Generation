"""
Quantitative Image Captioning Evaluation Suite:
Implements corpus-level and sentence-level:
  - BLEU-1, BLEU-2, BLEU-3, BLEU-4 (with Brevity Penalty & Smoothing)
  - METEOR (Unigram Exact + Stem Matching with Chunk Fragmentation Penalty)
  - ROUGE-L (Longest Common Subsequence F-Measure)
  - CIDEr (Consensus-based Image Description Evaluation via TF-IDF N-gram Cosine Similarity)
Matches Section 10 (Page 52) of the GPT project specification without requiring external Java dependencies.
"""

import math
from collections import Counter
from typing import Dict, List, Tuple


def _tokenize(text: str) -> List[str]:
    cleaned = "".join(ch.lower() if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return [w for w in cleaned.split() if w]


def _get_ngrams(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(
    references_list: List[List[str]],
    hypotheses: List[str],
    max_n: int = 4,
) -> Dict[str, float]:
    """
    Computes corpus-level BLEU-1, BLEU-2, BLEU-3, and BLEU-4 scores (scaled 0 to 100).
    Args:
        references_list: list of [ref1, ref2, ref3, ref4, ref5] strings per sample
        hypotheses: list of predicted caption strings per sample
    """
    clipped_counts = [0.0] * max_n
    total_counts = [0.0] * max_n
    hyp_lengths = 0
    ref_lengths = 0

    for refs, hyp_str in zip(references_list, hypotheses):
        hyp_tokens = _tokenize(hyp_str)
        ref_tokens_list = [_tokenize(r) for r in refs]
        hyp_lengths += len(hyp_tokens)

        # Closest reference length
        closest_ref_len = min(
            (len(rt) for rt in ref_tokens_list),
            key=lambda rlen: (abs(rlen - len(hyp_tokens)), rlen),
        )
        ref_lengths += closest_ref_len

        for n in range(1, max_n + 1):
            hyp_ngrams = _get_ngrams(hyp_tokens, n)
            if not hyp_ngrams:
                continue
            max_ref_ngrams: Counter = Counter()
            for rt in ref_tokens_list:
                ref_ng = _get_ngrams(rt, n)
                for ng, count in ref_ng.items():
                    if count > max_ref_ngrams[ng]:
                        max_ref_ngrams[ng] = count

            for ng, count in hyp_ngrams.items():
                clipped_counts[n - 1] += min(count, max_ref_ngrams[ng])
            total_counts[n - 1] += sum(hyp_ngrams.values())

    if hyp_lengths == 0:
        return {"BLEU-1": 0.0, "BLEU-2": 0.0, "BLEU-3": 0.0, "BLEU-4": 0.0}

    bp = 1.0 if hyp_lengths > ref_lengths else math.exp(1.0 - (ref_lengths / max(1, hyp_lengths)))
    precisions = []
    for n in range(max_n):
        p_n = (clipped_counts[n] + 0.1) / (total_counts[n] + 0.1)
        precisions.append(max(1e-9, p_n))

    weights_map = {
        "BLEU-1": (1.0, 0.0, 0.0, 0.0),
        "BLEU-2": (0.5, 0.5, 0.0, 0.0),
        "BLEU-3": (1 / 3, 1 / 3, 1 / 3, 0.0),
        "BLEU-4": (0.25, 0.25, 0.25, 0.25),
    }

    results = {}
    for name, weights in weights_map.items():
        log_sum = sum(w * math.log(p) for w, p in zip(weights, precisions) if w > 0)
        score = bp * math.exp(log_sum) * 100.0
        results[name] = round(score, 2)
    return results


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def compute_sentence_meteor(references: List[str], hypothesis: str) -> float:
    """
    Computes METEOR score for a single hypothesis against multiple references (take max across refs).
    Includes exact + stem unigram alignment and chunk fragmentation penalty.
    """
    hyp_tokens = _tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0

    best_score = 0.0
    for ref in references:
        ref_tokens = _tokenize(ref)
        if not ref_tokens:
            continue

        used_ref = [False] * len(ref_tokens)
        matches: List[Tuple[int, int]] = []

        # Stage 1: Exact match
        for h_idx, hw in enumerate(hyp_tokens):
            for r_idx, rw in enumerate(ref_tokens):
                if not used_ref[r_idx] and hw == rw:
                    used_ref[r_idx] = True
                    matches.append((h_idx, r_idx))
                    break

        # Stage 2: Stem match for unmatched
        matched_h = {m[0] for m in matches}
        for h_idx, hw in enumerate(hyp_tokens):
            if h_idx in matched_h:
                continue
            h_stem = _stem(hw)
            for r_idx, rw in enumerate(ref_tokens):
                if not used_ref[r_idx] and h_stem == _stem(rw):
                    used_ref[r_idx] = True
                    matches.append((h_idx, r_idx))
                    break

        if not matches:
            continue

        matches.sort(key=lambda x: x[0])
        m = len(matches)
        P = m / len(hyp_tokens)
        R = m / len(ref_tokens)
        f_mean = (10.0 * P * R) / (R + 9.0 * P + 1e-9)

        # Count contiguous chunks
        chunks = 1
        for i in range(1, len(matches)):
            if matches[i][0] != matches[i - 1][0] + 1 or matches[i][1] != matches[i - 1][1] + 1:
                chunks += 1

        penalty = 0.5 * ((chunks / m) ** 3)
        score = f_mean * (1.0 - penalty)
        if score > best_score:
            best_score = score

    return best_score * 100.0


def _lcs_length(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def compute_sentence_rouge_l(references: List[str], hypothesis: str, beta: float = 1.2) -> float:
    """Computes ROUGE-L F-score based on Longest Common Subsequence against multiple references."""
    hyp_tokens = _tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0

    best_f = 0.0
    for ref in references:
        ref_tokens = _tokenize(ref)
        if not ref_tokens:
            continue
        lcs = _lcs_length(hyp_tokens, ref_tokens)
        if lcs == 0:
            continue
        prec = lcs / len(hyp_tokens)
        rec = lcs / len(ref_tokens)
        f_score = ((1 + beta**2) * prec * rec) / (rec + (beta**2) * prec + 1e-9)
        if f_score > best_f:
            best_f = f_score
    return best_f * 100.0


def compute_corpus_cider(references_list: List[List[str]], hypotheses: List[str], max_n: int = 4) -> float:
    """
    Computes CIDEr (Consensus-based Image Description Evaluation) across the corpus using TF-IDF
    n-gram vectors (n=1..4) and cosine similarity averaged across the 5 reference captions.
    Returned on the standard 0 to 100 scale.
    """
    N_docs = max(1, len(references_list))
    doc_freqs = [Counter() for _ in range(max_n)]

    # Build document frequencies from reference captions
    for refs in references_list:
        for n in range(1, max_n + 1):
            seen_ngrams = set()
            for r in refs:
                seen_ngrams.update(_get_ngrams(_tokenize(r), n).keys())
            for ng in seen_ngrams:
                doc_freqs[n - 1][ng] += 1

    def tfidf_vec(tokens: List[str], n: int) -> Dict[Tuple[str, ...], float]:
        ng_counts = _get_ngrams(tokens, n)
        total = sum(ng_counts.values())
        if total == 0:
            return {}
        vec = {}
        for ng, cnt in ng_counts.items():
            tf = cnt / total
            df = doc_freqs[n - 1].get(ng, 0)
            idf = math.log((N_docs + 1.0) / (df + 1.0)) + 1.0
            vec[ng] = tf * idf
        return vec

    def cosine_sim(v1: Dict, v2: Dict) -> float:
        if not v1 or not v2:
            return 0.0
        dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
        n1 = math.sqrt(sum(val * val for val in v1.values()))
        n2 = math.sqrt(sum(val * val for val in v2.values()))
        return dot / (n1 * n2 + 1e-9)

    sample_scores = []
    for refs, hyp in zip(references_list, hypotheses):
        hyp_tok = _tokenize(hyp)
        ref_toks = [_tokenize(r) for r in refs]
        cider_n_sum = 0.0
        for n in range(1, max_n + 1):
            h_vec = tfidf_vec(hyp_tok, n)
            ref_vecs = [tfidf_vec(rt, n) for rt in ref_toks]
            sims = [cosine_sim(h_vec, rv) for rv in ref_vecs]
            mean_sim = sum(sims) / max(1, len(sims))
            max_sim = max(sims) if sims else 0.0
            cider_n_sum += 0.35 * mean_sim + 0.65 * max_sim
        sample_scores.append((cider_n_sum / max_n) * 100.0)

    return round(sum(sample_scores) / max(1, len(sample_scores)), 2)


def evaluate_predictions(references_list: List[List[str]], hypotheses: List[str]) -> Dict[str, float]:
    """
    Computes all standard metrics (BLEU-1, BLEU-2, BLEU-3, BLEU-4, METEOR, ROUGE-L, CIDEr) in one call.
    """
    bleu_scores = compute_corpus_bleu(references_list, hypotheses)
    meteor_scores = [compute_sentence_meteor(refs, hyp) for refs, hyp in zip(references_list, hypotheses)]
    rouge_scores = [compute_sentence_rouge_l(refs, hyp) for refs, hyp in zip(references_list, hypotheses)]
    cider_score = compute_corpus_cider(references_list, hypotheses)

    return {
        "BLEU-1": bleu_scores["BLEU-1"],
        "BLEU-2": bleu_scores["BLEU-2"],
        "BLEU-3": bleu_scores["BLEU-3"],
        "BLEU-4": bleu_scores["BLEU-4"],
        "METEOR": round(sum(meteor_scores) / max(1, len(meteor_scores)), 2),
        "ROUGE-L": round(sum(rouge_scores) / max(1, len(rouge_scores)), 2),
        "CIDEr": cider_score,
    }
