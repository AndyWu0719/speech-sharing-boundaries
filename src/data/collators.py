from dataclasses import dataclass

import torch

from src.data.batch_types import ASRBatch, TTSBatch
from src.data.tokenizer import GraphemeTokenizer


def _pad_1d_tensors(values: list[torch.Tensor], pad_value: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([value.shape[0] for value in values], dtype=torch.long)
    max_length = int(lengths.max().item())
    padded = torch.full((len(values), max_length), pad_value, dtype=values[0].dtype)
    for index, value in enumerate(values):
        padded[index, : value.shape[0]] = value
    return padded, lengths


def _pad_2d_tensors(values: list[torch.Tensor], pad_value: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([value.shape[0] for value in values], dtype=torch.long)
    max_length = int(lengths.max().item())
    feature_dim = values[0].shape[1]
    padded = torch.full((len(values), max_length, feature_dim), pad_value, dtype=values[0].dtype)
    for index, value in enumerate(values):
        padded[index, : value.shape[0]] = value
    return padded, lengths


@dataclass(frozen=True)
class ASRBatchMetadata:
    speaker_id: torch.Tensor
    utterance_id: list[str]


@dataclass(frozen=True)
class ASRCollatorOutput:
    batch: ASRBatch
    metadata: ASRBatchMetadata


def collate_asr_with_metadata(items: list[object], tokenizer: GraphemeTokenizer) -> ASRCollatorOutput:
    sorted_items = sorted(items, key=lambda item: item.audio.shape[0], reverse=True)
    audio, audio_lens = _pad_1d_tensors([item.audio.float() for item in sorted_items])
    token_tensors = [torch.tensor(tokenizer.encode(item.text), dtype=torch.long) for item in sorted_items]
    text_tokens, text_lens = _pad_1d_tensors(token_tensors, pad_value=float(tokenizer.token_to_id["<pad>"]))
    metadata = ASRBatchMetadata(
        speaker_id=torch.tensor([item.speaker_id for item in sorted_items], dtype=torch.long),
        utterance_id=[item.utterance_id for item in sorted_items],
    )
    batch = ASRBatch(
        audio=audio,
        audio_lens=audio_lens,
        text_tokens=text_tokens.long(),
        text_lens=text_lens,
        texts=[item.text for item in sorted_items],
    )
    return ASRCollatorOutput(batch=batch, metadata=metadata)


@dataclass
class ASRCollator:
    tokenizer: GraphemeTokenizer

    def __call__(self, items: list[object]) -> ASRBatch:
        return collate_asr_with_metadata(items, self.tokenizer).batch


@dataclass
class TTSCollator:
    tokenizer: GraphemeTokenizer

    def __call__(self, items: list[object]) -> TTSBatch:
        return collate_tts_with_metadata(items, self.tokenizer).batch


@dataclass(frozen=True)
class TTSBatchMetadata:
    speaker_id: torch.Tensor
    utterance_id: list[str]


@dataclass(frozen=True)
class TTSCollatorOutput:
    batch: TTSBatch
    metadata: TTSBatchMetadata


def collate_tts_with_metadata(items: list[object], tokenizer: GraphemeTokenizer) -> TTSCollatorOutput:
    token_tensors = [torch.tensor(tokenizer.encode(item.text), dtype=torch.long) for item in items]
    text_tokens, text_lens = _pad_1d_tensors(token_tensors, pad_value=float(tokenizer.token_to_id["<pad>"]))
    mel, mel_lens = _pad_2d_tensors([item.mel.float() for item in items])
    speaker_id = torch.tensor([item.speaker_id for item in items], dtype=torch.long)
    speaker_embedding_values = [getattr(item, "speaker_embedding", None) for item in items]
    speaker_embedding = None
    if any(value is not None for value in speaker_embedding_values):
        if any(value is None for value in speaker_embedding_values):
            raise ValueError("TTSCollator does not support mixing cached and uncached speaker embeddings within one batch")
        speaker_embedding = torch.stack([value.float() for value in speaker_embedding_values], dim=0)

    ref_audio_values = [item.ref_audio for item in items]
    ref_mel_values = [item.ref_mel for item in items]
    ref_audio = None
    ref_audio_lens = None
    ref_mel = None
    ref_mel_lens = None
    if any(value is not None for value in ref_audio_values):
        if any(value is not None for value in ref_mel_values):
            raise ValueError("TTSCollator does not support mixing ref_audio and ref_mel within one batch")
        ref_audio, ref_audio_lens = _pad_1d_tensors([value.float() for value in ref_audio_values if value is not None])
    if any(value is not None for value in ref_mel_values):
        if any(value is not None for value in ref_audio_values):
            raise ValueError("TTSCollator does not support mixing ref_audio and ref_mel within one batch")
        ref_mel, ref_mel_lens = _pad_2d_tensors([value.float() for value in ref_mel_values if value is not None])

    batch = TTSBatch(
        text_tokens=text_tokens.long(),
        text_lens=text_lens,
        mel=mel,
        mel_lens=mel_lens,
        speaker_id=speaker_id,
        speaker_embedding=speaker_embedding,
        texts=[item.text for item in items],
        ref_audio=ref_audio,
        ref_audio_lens=ref_audio_lens,
        ref_mel=ref_mel,
        ref_mel_lens=ref_mel_lens,
    )
    metadata = TTSBatchMetadata(
        speaker_id=speaker_id,
        utterance_id=[item.utterance_id for item in items],
    )
    return TTSCollatorOutput(batch=batch, metadata=metadata)
