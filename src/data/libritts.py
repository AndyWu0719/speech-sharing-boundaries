from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torchaudio
from torch.utils.data import Dataset


def _load_hifigan_v3_ljspeech_mel_transform():
    try:
        from torchaudio.prototype import pipelines as prototype_pipelines
    except ImportError as error:  # pragma: no cover - depends on torchaudio install
        raise RuntimeError(
            "LibriTTS mel backend 'hifigan_v3_ljspeech' requires torchaudio prototype pipelines in conda env "
            "'unified-asr-tts'."
        ) from error

    return prototype_pipelines.HIFIGAN_VOCODER_V3_LJSPEECH.get_mel_transform()


@dataclass(frozen=True)
class LibriTTSItem:
    utterance_id: str
    text: str
    mel: torch.Tensor
    speaker_id: int
    speaker_key: str
    ref_audio: torch.Tensor | None
    ref_mel: torch.Tensor | None


class LibriTTSDataset(Dataset[LibriTTSItem]):
    def __init__(
        self,
        root: str | Path,
        split: str | Iterable[str],
        sample_rate_hz: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mels: int = 80,
        mel_backend: str = "default",
        reference_mode: str = "none",
        max_speakers: int | None = None,
        exclude_manifest: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.splits = self._normalize_splits(split)
        self.sample_rate_hz = sample_rate_hz
        self.mel_backend = mel_backend
        self.reference_mode = reference_mode
        self.max_speakers = max_speakers
        self.exclude_utterance_ids = self._load_excluded_utterance_ids(exclude_manifest)
        self._chapter_manifest_cache: dict[Path, dict[str, str]] = {}
        if mel_backend == "default":
            self.mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate_hz,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                n_mels=n_mels,
            )
        elif mel_backend == "hifigan_v3_ljspeech":
            expected = {
                "sample_rate_hz": 22_050,
                "n_fft": 1024,
                "hop_length": 256,
                "win_length": 1024,
                "n_mels": 80,
            }
            actual = {
                "sample_rate_hz": sample_rate_hz,
                "n_fft": n_fft,
                "hop_length": hop_length,
                "win_length": win_length,
                "n_mels": n_mels,
            }
            if actual != expected:
                raise ValueError(
                    "LibriTTSDataset mel backend 'hifigan_v3_ljspeech' requires "
                    f"{expected}, but received {actual}"
                )
            self.mel_transform = _load_hifigan_v3_ljspeech_mel_transform()
        else:
            raise ValueError(f"Unsupported LibriTTS mel backend: {mel_backend}")
        self.items = self._scan_items()
        if self.max_speakers is not None:
            if self.max_speakers <= 0:
                raise ValueError("LibriTTSDataset max_speakers must be positive when provided")
            allowed_speakers = set(sorted({speaker_key for speaker_key, _, _ in self.items})[: self.max_speakers])
            self.items = [item for item in self.items if item[0] in allowed_speakers]
        speakers = sorted({speaker_key for speaker_key, _, _ in self.items})
        self.speaker_to_id = {speaker_key: self._stable_speaker_id(speaker_key, fallback_index=index) for index, speaker_key in enumerate(speakers)}

    def _normalize_splits(self, split: str | Iterable[str]) -> tuple[str, ...]:
        if isinstance(split, str):
            return (split,)
        splits = tuple(str(item) for item in split)
        if not splits:
            raise ValueError("LibriTTSDataset requires at least one split")
        return splits

    def _load_excluded_utterance_ids(self, manifest_path: str | Path | None) -> set[str]:
        if manifest_path in (None, "", "null"):
            return set()
        path = Path(manifest_path)
        if not path.exists():
            raise FileNotFoundError(f"LibriTTS holdout manifest does not exist: {path}")
        excluded: set[str] = set()
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            if line_number == 1 and line.startswith("utterance_id\t"):
                continue
            utterance_id = line.split("\t", 1)[0].strip()
            if utterance_id:
                excluded.add(utterance_id)
        return excluded

    def _load_chapter_manifest(self, audio_path: Path) -> dict[str, str]:
        manifest_path = audio_path.parent / f"{audio_path.parent.parent.name}_{audio_path.parent.name}.trans.tsv"
        cached = self._chapter_manifest_cache.get(manifest_path)
        if cached is not None:
            return cached
        transcripts: dict[str, str] = {}
        if manifest_path.exists():
            for line in manifest_path.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 3:
                    transcripts[parts[0]] = parts[2]
                elif len(parts) >= 2:
                    transcripts[parts[0]] = parts[1]
        self._chapter_manifest_cache[manifest_path] = transcripts
        return transcripts

    def _scan_items(self) -> list[tuple[str, Path, str]]:
        items: list[tuple[str, Path, str]] = []
        for split_name in self.splits:
            split_root = self.root / split_name
            if not split_root.exists():
                raise FileNotFoundError(f"LibriTTS split path does not exist: {split_root}")
            for audio_path in sorted(list(split_root.rglob("*.wav")) + list(split_root.rglob("*.flac"))):
                utterance_id = audio_path.stem
                if utterance_id in self.exclude_utterance_ids:
                    continue
                transcript_path = audio_path.with_name(f"{utterance_id}.normalized.txt")
                if not transcript_path.exists():
                    transcript_path = audio_path.with_suffix(".txt")
                speaker_key = audio_path.parents[1].name
                if transcript_path.exists():
                    text = transcript_path.read_text().strip()
                else:
                    transcript_path = audio_path.with_name(f"{utterance_id}.original.txt")
                    if transcript_path.exists():
                        text = transcript_path.read_text().strip()
                    else:
                        manifest = self._load_chapter_manifest(audio_path)
                        text = manifest.get(utterance_id)
                        if text is None:
                            raise FileNotFoundError(f"Missing transcript for utterance {utterance_id}")
                items.append((speaker_key, audio_path, text))
        if not items:
            raise ValueError(f"No LibriTTS utterances found under {self.root} for splits {self.splits}")
        return items

    def _stable_speaker_id(self, speaker_key: str, fallback_index: int) -> int:
        if speaker_key.isdigit():
            return int(speaker_key)
        return fallback_index

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> LibriTTSItem:
        speaker_key, audio_path, text = self.items[index]
        utterance_id = audio_path.stem
        audio, sample_rate_hz = torchaudio.load(audio_path)
        audio = audio.mean(dim=0)
        if sample_rate_hz != self.sample_rate_hz:
            audio = torchaudio.functional.resample(audio, sample_rate_hz, self.sample_rate_hz)

        if self.mel_backend == "hifigan_v3_ljspeech":
            mel = self.mel_transform(audio.unsqueeze(0)).squeeze(0).transpose(0, 1)
        else:
            mel = torch.log(self.mel_transform(audio).clamp_min(1e-5)).transpose(0, 1)
        ref_audio: torch.Tensor | None = None
        ref_mel: torch.Tensor | None = None
        if self.reference_mode == "audio":
            ref_audio = audio
        elif self.reference_mode == "mel":
            ref_mel = mel
        elif self.reference_mode != "none":
            raise ValueError(f"Unsupported LibriTTS reference mode: {self.reference_mode}")

        return LibriTTSItem(
            utterance_id=utterance_id,
            text=text,
            mel=mel,
            speaker_id=self.speaker_to_id[speaker_key],
            speaker_key=speaker_key,
            ref_audio=ref_audio,
            ref_mel=ref_mel,
        )
