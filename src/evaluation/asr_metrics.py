import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.tokenizer import GraphemeTokenizer


def _normalize_hf_text(text: str) -> str:
    # Match Hugging Face Evaluate's WER/CER whitespace handling, which delegates
    # to jiwer's RemoveMultipleSpaces + Strip transforms before token reduction.
    return " ".join(text.split())


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    table = [[0] * cols for _ in range(rows)]

    for row in range(rows):
        table[row][0] = row
    for col in range(cols):
        table[0][col] = col

    for row in range(1, rows):
        for col in range(1, cols):
            substitution_cost = 0 if reference[row - 1] == hypothesis[col - 1] else 1
            table[row][col] = min(
                table[row - 1][col] + 1,
                table[row][col - 1] + 1,
                table[row - 1][col - 1] + substitution_cost,
            )
    return table[-1][-1]


def _safe_error_rate(total_edits: int, total_units: int) -> float:
    if total_units == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_units


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    total_words = 0
    total_edits = 0

    for reference, hypothesis in zip(references, hypotheses, strict=True):
        normalized_reference = _normalize_hf_text(reference)
        normalized_hypothesis = _normalize_hf_text(hypothesis)
        ref_words = [] if normalized_reference == "" else normalized_reference.split(" ")
        hyp_words = [] if normalized_hypothesis == "" else normalized_hypothesis.split(" ")
        total_words += len(ref_words)
        total_edits += _edit_distance(ref_words, hyp_words)

    return _safe_error_rate(total_edits, total_words)


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    total_chars = 0
    total_edits = 0

    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref_chars = list(_normalize_hf_text(reference))
        hyp_chars = list(_normalize_hf_text(hypothesis))
        total_chars += len(ref_chars)
        total_edits += _edit_distance(ref_chars, hyp_chars)

    return _safe_error_rate(total_edits, total_chars)


def ctc_greedy_decode(tokenizer: GraphemeTokenizer, logits: torch.Tensor, logit_lens: torch.Tensor) -> list[str]:
    blank_id = tokenizer.token_to_id["<pad>"]
    predictions = logits.argmax(dim=-1)
    decoded: list[str] = []
    for row, length in zip(predictions, logit_lens, strict=True):
        collapsed: list[int] = []
        previous = None
        for token_id in row[: int(length.item())].detach().cpu().tolist():
            if token_id == blank_id:
                previous = None
                continue
            if token_id != previous:
                collapsed.append(token_id)
            previous = token_id
        decoded.append(tokenizer.decode(collapsed))
    return decoded


def ctc_beam_decode(
    tokenizer: GraphemeTokenizer,
    logits: torch.Tensor,
    logit_lens: torch.Tensor,
    beam_size: int = 4,
) -> list[str]:
    blank_id = tokenizer.token_to_id["<pad>"]
    decoded: list[str] = []
    log_probs = F.log_softmax(logits, dim=-1)
    for row, length in zip(log_probs, logit_lens, strict=True):
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -float("inf"))}
        for time_index in range(int(length.item())):
            next_beams: defaultdict[tuple[int, ...], tuple[float, float]] = defaultdict(lambda: (-float("inf"), -float("inf")))
            frame = row[time_index]
            topk = torch.topk(frame, k=min(beam_size + 2, frame.shape[-1]))
            token_ids = topk.indices.tolist()
            if blank_id not in token_ids:
                token_ids.append(blank_id)
            for prefix, (blank_score, non_blank_score) in beams.items():
                prefix_total = torch.logsumexp(torch.tensor([blank_score, non_blank_score]), dim=0).item()
                for token_id in token_ids:
                    score = frame[token_id].item()
                    next_blank, next_non_blank = next_beams[prefix]
                    if token_id == blank_id:
                        next_blank = torch.logsumexp(torch.tensor([next_blank, prefix_total + score]), dim=0).item()
                        next_beams[prefix] = (next_blank, next_non_blank)
                        continue
                    end_token = prefix[-1] if prefix else None
                    new_prefix = prefix + (token_id,)
                    if token_id == end_token:
                        stay_blank, stay_non_blank = next_beams[prefix]
                        stay_non_blank = torch.logsumexp(torch.tensor([stay_non_blank, non_blank_score + score]), dim=0).item()
                        next_beams[prefix] = (stay_blank, stay_non_blank)
                        advance_blank, advance_non_blank = next_beams[new_prefix]
                        advance_non_blank = torch.logsumexp(torch.tensor([advance_non_blank, blank_score + score]), dim=0).item()
                        next_beams[new_prefix] = (advance_blank, advance_non_blank)
                    else:
                        advance_blank, advance_non_blank = next_beams[new_prefix]
                        advance_non_blank = torch.logsumexp(torch.tensor([advance_non_blank, prefix_total + score]), dim=0).item()
                        next_beams[new_prefix] = (advance_blank, advance_non_blank)
            beams = dict(
                sorted(
                    next_beams.items(),
                    key=lambda item: torch.logsumexp(torch.tensor(item[1]), dim=0).item(),
                    reverse=True,
                )[:beam_size]
            )
        best_prefix = max(
            beams.items(),
            key=lambda item: torch.logsumexp(torch.tensor(item[1]), dim=0).item(),
        )[0]
        decoded.append(tokenizer.decode(list(best_prefix)))
    return decoded


def decode_references(tokenizer: GraphemeTokenizer, text_tokens: torch.Tensor, text_lens: torch.Tensor) -> list[str]:
    references: list[str] = []
    for tokens, length in zip(text_tokens, text_lens, strict=True):
        references.append(tokenizer.decode(tokens[: int(length.item())].detach().cpu().tolist()))
    return references


def save_decode_samples(
    artifact_root: Path,
    utterance_ids: list[str],
    references: list[str],
    greedy_hypotheses: list[str],
    beam_hypotheses: list[str],
    limit: int,
) -> int:
    artifact_root.mkdir(parents=True, exist_ok=True)
    decode_samples = [
        {
            "utterance_id": utterance_id,
            "reference": reference,
            "greedy_hypothesis": greedy_hypothesis,
            "beam_hypothesis": beam_hypothesis,
        }
        for utterance_id, reference, greedy_hypothesis, beam_hypothesis in zip(
            utterance_ids,
            references,
            greedy_hypotheses,
            beam_hypotheses,
            strict=True,
        )
    ][:limit]
    (artifact_root / "decode_samples.json").write_text(json.dumps(decode_samples, indent=2))
    return len(decode_samples)
