from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torchaudio
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LibriSpeechItem:
    utterance_id: str
    speaker_id: int
    audio: torch.Tensor
    text: str


class LibriSpeechDataset(Dataset[LibriSpeechItem]):
    def __init__(
        self,
        root: str | Path,
        split: str | Iterable[str],
        sample_rate_hz: int = 16000,
        max_speakers: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.splits = self._normalize_splits(split)
        self.sample_rate_hz = sample_rate_hz
        self.max_speakers = max_speakers
        self.items = self._scan_items()
        if self.max_speakers is not None:
            if self.max_speakers <= 0:
                raise ValueError("LibriSpeechDataset max_speakers must be positive when provided")
            allowed_speakers = set(sorted({speaker_key for speaker_key, _, _, _ in self.items})[: self.max_speakers])
            self.items = [item for item in self.items if item[0] in allowed_speakers]
        speakers = sorted({speaker_key for speaker_key, _, _, _ in self.items})
        self.speaker_to_id = {speaker_key: index for index, speaker_key in enumerate(speakers)}

    def _normalize_splits(self, split: str | Iterable[str]) -> tuple[str, ...]:
        if isinstance(split, str):
            return (split,)
        splits = tuple(str(item) for item in split)
        if not splits:
            raise ValueError("LibriSpeechDataset requires at least one split")
        return splits

    def _scan_items(self) -> list[tuple[str, str, Path, str]]:
        items: list[tuple[str, str, Path, str]] = []
        for split_name in self.splits:
            split_root = self.root / split_name
            if not split_root.exists():
                raise FileNotFoundError(f"LibriSpeech split path does not exist: {split_root}")
            for transcript_path in sorted(split_root.rglob("*.trans.txt")):
                for line in transcript_path.read_text().splitlines():
                    utterance_id, text = line.split(" ", 1)
                    audio_path = transcript_path.parent / f"{utterance_id}.wav"
                    if not audio_path.exists():
                        audio_path = transcript_path.parent / f"{utterance_id}.flac"
                    if not audio_path.exists():
                        raise FileNotFoundError(f"Missing audio for utterance {utterance_id} next to {transcript_path}")
                    speaker_key = utterance_id.split("-", 1)[0]
                    items.append((speaker_key, utterance_id, audio_path, text))
        if not items:
            raise ValueError(f"No LibriSpeech transcript items found under {self.root} for splits {self.splits}")
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> LibriSpeechItem:
        speaker_key, utterance_id, audio_path, text = self.items[index]
        audio, sample_rate_hz = torchaudio.load(audio_path)
        audio = audio.mean(dim=0)
        if sample_rate_hz != self.sample_rate_hz:
            audio = torchaudio.functional.resample(audio, sample_rate_hz, self.sample_rate_hz)
        return LibriSpeechItem(
            utterance_id=utterance_id,
            speaker_id=self.speaker_to_id[speaker_key],
            audio=audio,
            text=text,
        )
