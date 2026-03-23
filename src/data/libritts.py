from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable
from functools import lru_cache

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


@lru_cache(maxsize=4)
def _load_speecht5_tts_feature_extractor(
    name_or_path: str,
    *,
    local_files_only: bool,
    cache_dir: str | None,
):
    try:
        from transformers import SpeechT5Processor
    except ImportError as error:  # pragma: no cover - depends on transformers install
        raise RuntimeError(
            "LibriTTS mel backend 'speecht5_tts' requires transformers in conda env 'unified-asr-tts'."
        ) from error

    try:
        return SpeechT5Processor.from_pretrained(
            name_or_path,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        ).feature_extractor
    except OSError as error:  # pragma: no cover - depends on local HF cache
        raise RuntimeError(
            "LibriTTS mel backend 'speecht5_tts' could not load the SpeechT5 processor from the local Hugging Face "
            "cache. Populate the cache in conda env 'unified-asr-tts' or override "
            "data.speecht5_local_files_only=false intentionally."
        ) from error


@dataclass(frozen=True)
class LibriTTSItem:
    utterance_id: str
    text: str
    mel: torch.Tensor
    speaker_id: int
    speaker_key: str
    speaker_embedding: torch.Tensor | None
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
        max_mel_frames: int | None = None,
        overlength_policy: str = "error",
        reference_mode: str = "none",
        reference_splits: str | Iterable[str] | None = None,
        max_speakers: int | None = None,
        exclude_manifest: str | Path | None = None,
        mel_cache_dir: str | Path | None = None,
        speaker_embedding_cache_dir: str | Path | None = None,
        index_cache_dir: str | Path | None = None,
        speaker_id_mode: str = "stable_corpus_id",
        speecht5_processor_name_or_path: str = "microsoft/speecht5_tts",
        speecht5_local_files_only: bool = False,
        speecht5_cache_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.splits = self._normalize_splits(split)
        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.mel_backend = mel_backend
        self.max_mel_frames = max_mel_frames
        self.overlength_policy = overlength_policy
        self.reference_mode = reference_mode
        self.reference_splits = self._normalize_splits(reference_splits) if reference_splits is not None else self.splits
        self.max_speakers = max_speakers
        self.speaker_id_mode = speaker_id_mode
        self.exclude_utterance_ids = self._load_excluded_utterance_ids(exclude_manifest)
        self.mel_cache_dir = None if mel_cache_dir in (None, "", "null") else Path(mel_cache_dir)
        self.speaker_embedding_cache_dir = (
            None if speaker_embedding_cache_dir in (None, "", "null") else Path(speaker_embedding_cache_dir)
        )
        self.index_cache_dir = None if index_cache_dir in (None, "", "null") else Path(index_cache_dir)
        self.speecht5_processor_name_or_path = str(speecht5_processor_name_or_path)
        self.speecht5_local_files_only = bool(speecht5_local_files_only)
        self.speecht5_cache_dir = None if speecht5_cache_dir in (None, "", "null") else str(Path(speecht5_cache_dir))
        self._chapter_manifest_cache: dict[Path, dict[str, str]] = {}
        self.filtered_overlength_count = 0
        self.filtered_missing_reference_count = 0
        if self.overlength_policy not in {"error", "filter"}:
            raise ValueError(f"Unsupported LibriTTS overlength_policy: {self.overlength_policy}")
        if self.speaker_id_mode not in {"stable_corpus_id", "dense_index"}:
            raise ValueError(f"Unsupported LibriTTS speaker_id_mode: {self.speaker_id_mode}")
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
        elif mel_backend == "speecht5_tts":
            expected = {
                "sample_rate_hz": 16_000,
                "n_mels": 80,
            }
            actual = {
                "sample_rate_hz": sample_rate_hz,
                "n_mels": n_mels,
            }
            if actual != expected:
                raise ValueError(
                    "LibriTTSDataset mel backend 'speecht5_tts' requires "
                    f"{expected}, but received {actual}"
                )
            self.mel_transform = _load_speecht5_tts_feature_extractor(
                self.speecht5_processor_name_or_path,
                local_files_only=self.speecht5_local_files_only,
                cache_dir=self.speecht5_cache_dir,
            )
        else:
            raise ValueError(f"Unsupported LibriTTS mel backend: {mel_backend}")
        self.items, self.reference_items = self._load_or_scan_cached_indexes()
        if self.max_speakers is not None:
            if self.max_speakers <= 0:
                raise ValueError("LibriTTSDataset max_speakers must be positive when provided")
            allowed_speakers = set(sorted({speaker_key for speaker_key, _, _ in self.items})[: self.max_speakers])
            self.items = [item for item in self.items if item[0] in allowed_speakers]
            self.reference_items = [item for item in self.reference_items if item[0] in allowed_speakers]
        speakers = sorted({speaker_key for speaker_key, _, _ in self.items})
        self.speaker_to_id = self._build_speaker_id_mapping(speakers)
        self.reference_pool_by_speaker: dict[str, list[Path]] = {}
        for speaker_key, audio_path, _ in self.reference_items:
            self.reference_pool_by_speaker.setdefault(speaker_key, []).append(audio_path)
        if self.reference_mode == "same_speaker_audio":
            self.items = self._filter_same_speaker_reference_items(self.items)
            if not self.items:
                raise ValueError(
                    "No LibriTTS utterances remain after same-speaker reference eligibility filtering for "
                    f"reference_splits={self.reference_splits}. Phase-A holdout exclusion may have removed the only "
                    "different-utterance references for low-count speakers."
                )
            speakers = sorted({speaker_key for speaker_key, _, _ in self.items})
            self.speaker_to_id = self._build_speaker_id_mapping(speakers)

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

    def _estimate_mel_frames(self, audio_path: Path) -> int:
        info = torchaudio.info(str(audio_path))
        resampled_samples = math.ceil(info.num_frames * self.sample_rate_hz / info.sample_rate)
        if self.mel_backend == "hifigan_v3_ljspeech":
            if resampled_samples <= self.win_length:
                return 1
            return 1 + (resampled_samples - self.win_length) // self.hop_length
        return 1 + resampled_samples // self.hop_length

    def _exact_mel_frames(self, audio_path: Path) -> int:
        audio, sample_rate_hz = torchaudio.load(audio_path)
        audio = audio.mean(dim=0)
        if sample_rate_hz != self.sample_rate_hz:
            audio = torchaudio.functional.resample(audio, sample_rate_hz, self.sample_rate_hz)
        if self.mel_backend == "hifigan_v3_ljspeech":
            mel = self.mel_transform(audio.unsqueeze(0)).squeeze(0).transpose(0, 1)
        elif self.mel_backend == "speecht5_tts":
            mel = self.mel_transform(
                audio_target=audio.cpu().numpy(),
                sampling_rate=self.sample_rate_hz,
                return_tensors="pt",
            )["input_values"].squeeze(0)
        else:
            mel = torch.log(self.mel_transform(audio).clamp_min(1e-5)).transpose(0, 1)
        return int(mel.shape[0])

    def _keep_audio_path(self, audio_path: Path) -> bool:
        if self.max_mel_frames is None:
            return True
        estimated_frames = self._estimate_mel_frames(audio_path)
        if estimated_frames < self.max_mel_frames - 16:
            return True
        exact_frames = self._exact_mel_frames(audio_path)
        if exact_frames <= self.max_mel_frames:
            return True
        if self.overlength_policy == "filter":
            self.filtered_overlength_count += 1
            return False
        raise ValueError(
            f"LibriTTS sample {audio_path} produces {exact_frames} mel frames, exceeding "
            f"max_mel_frames={self.max_mel_frames} for mel_backend={self.mel_backend}. "
            "Increase model.max_speech_positions or set data.overlength_policy=filter."
        )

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
                if not self._keep_audio_path(audio_path):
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

    def _scan_reference_items(
        self,
        items: list[tuple[str, Path, str]] | None = None,
    ) -> list[tuple[str, Path, str]]:
        if self.reference_splits == self.splits:
            if items is not None:
                return list(items)
            return list(self.items)
        reference_items: list[tuple[str, Path, str]] = []
        for split_name in self.reference_splits:
            split_root = self.root / split_name
            if not split_root.exists():
                raise FileNotFoundError(f"LibriTTS reference split path does not exist: {split_root}")
            for audio_path in sorted(list(split_root.rglob("*.wav")) + list(split_root.rglob("*.flac"))):
                utterance_id = audio_path.stem
                if utterance_id in self.exclude_utterance_ids:
                    continue
                speaker_key = audio_path.parents[1].name
                reference_items.append((speaker_key, audio_path, utterance_id))
        if not reference_items:
            raise ValueError(
                f"No LibriTTS reference utterances found under {self.root} for reference splits {self.reference_splits}"
            )
        return reference_items

    def _index_cache_metadata(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "dataset": "libritts",
            "root": str(self.root.resolve()),
            "splits": list(self.splits),
            "reference_splits": list(self.reference_splits),
            "sample_rate_hz": self.sample_rate_hz,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "win_length": self.win_length,
            "n_mels": self.n_mels,
            "mel_backend": self.mel_backend,
            "max_mel_frames": self.max_mel_frames,
            "overlength_policy": self.overlength_policy,
            "exclude_utterance_ids": sorted(self.exclude_utterance_ids),
        }

    def _index_cache_path(self) -> Path | None:
        if self.index_cache_dir is None:
            return None
        payload = json.dumps(self._index_cache_metadata(), sort_keys=True)
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
        return self.index_cache_dir / f"libritts_{digest}.pt"

    def _serialize_index_items(self, items: list[tuple[str, Path, str]]) -> list[dict[str, str]]:
        return [
            {
                "speaker_key": speaker_key,
                "audio_path": str(audio_path),
                "text": text,
            }
            for speaker_key, audio_path, text in items
        ]

    def _deserialize_index_items(self, items: list[dict[str, str]]) -> list[tuple[str, Path, str]]:
        return [
            (
                str(item["speaker_key"]),
                Path(item["audio_path"]),
                str(item["text"]),
            )
            for item in items
        ]

    def _load_or_scan_cached_indexes(self) -> tuple[list[tuple[str, Path, str]], list[tuple[str, Path, str]]]:
        cache_path = self._index_cache_path()
        if cache_path is not None and cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu")
            if payload.get("metadata") == self._index_cache_metadata():
                self.filtered_overlength_count = int(payload.get("filtered_overlength_count", 0))
                return (
                    self._deserialize_index_items(payload["items"]),
                    self._deserialize_index_items(payload["reference_items"]),
                )

        items = self._scan_items()
        reference_items = self._scan_reference_items(items)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "metadata": self._index_cache_metadata(),
                    "filtered_overlength_count": int(self.filtered_overlength_count),
                    "items": self._serialize_index_items(items),
                    "reference_items": self._serialize_index_items(reference_items),
                },
                cache_path,
            )
        return items, reference_items

    def _select_same_speaker_reference_path(self, *, speaker_key: str, utterance_id: str) -> Path:
        candidates = self.reference_pool_by_speaker.get(speaker_key, [])
        for candidate in candidates:
            if candidate.stem != utterance_id:
                return candidate
        raise ValueError(
            f"LibriTTS reference_mode='same_speaker_audio' requires a different utterance for speaker {speaker_key}, "
            f"but none was found across reference_splits={self.reference_splits}."
        )

    def _stable_speaker_id(self, speaker_key: str, fallback_index: int) -> int:
        if speaker_key.isdigit():
            return int(speaker_key)
        return fallback_index

    def _build_speaker_id_mapping(self, speakers: list[str]) -> dict[str, int]:
        if self.speaker_id_mode == "stable_corpus_id":
            return {
                speaker_key: self._stable_speaker_id(speaker_key, fallback_index=index)
                for index, speaker_key in enumerate(speakers)
            }
        if self.speaker_id_mode == "dense_index":
            return {speaker_key: index for index, speaker_key in enumerate(speakers)}
        raise ValueError(f"Unsupported LibriTTS speaker_id_mode: {self.speaker_id_mode}")

    def _has_same_speaker_reference(self, *, speaker_key: str, utterance_id: str) -> bool:
        candidates = self.reference_pool_by_speaker.get(speaker_key, [])
        return any(candidate.stem != utterance_id for candidate in candidates)

    def _filter_same_speaker_reference_items(self, items: list[tuple[str, Path, str]]) -> list[tuple[str, Path, str]]:
        filtered_items: list[tuple[str, Path, str]] = []
        for speaker_key, audio_path, text in items:
            if self._has_same_speaker_reference(speaker_key=speaker_key, utterance_id=audio_path.stem):
                filtered_items.append((speaker_key, audio_path, text))
            else:
                self.filtered_missing_reference_count += 1
        return filtered_items

    def __len__(self) -> int:
        return len(self.items)

    def _speaker_embedding_cache_path(self, audio_path: Path) -> Path:
        if self.speaker_embedding_cache_dir is None:
            raise ValueError("speaker_embedding_cache_dir is not configured")
        relative_path = audio_path.relative_to(self.root)
        return self.speaker_embedding_cache_dir / relative_path.with_suffix(".pt")

    def _mel_cache_path(self, audio_path: Path) -> Path:
        if self.mel_cache_dir is None:
            raise ValueError("mel_cache_dir is not configured")
        relative_path = audio_path.relative_to(self.root)
        return self.mel_cache_dir / relative_path.with_suffix(".pt")

    def _load_cached_mel(self, audio_path: Path) -> torch.Tensor | None:
        if self.mel_cache_dir is None:
            return None
        cache_path = self._mel_cache_path(audio_path)
        if not cache_path.exists():
            return None
        payload = torch.load(cache_path, map_location="cpu")
        if isinstance(payload, dict):
            payload = payload.get("mel", payload)
        if not isinstance(payload, torch.Tensor):
            raise TypeError(f"Mel cache entry must be a torch.Tensor, received {type(payload).__name__}")
        mel = payload.detach().cpu().float()
        if mel.ndim != 2:
            raise ValueError(f"Mel cache entry must have shape [frames, n_mels], received {tuple(mel.shape)}")
        return mel

    def _save_cached_mel(self, audio_path: Path, mel: torch.Tensor) -> None:
        if self.mel_cache_dir is None:
            return
        cache_path = self._mel_cache_path(audio_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"mel": mel.detach().cpu().float()}, cache_path)

    def _load_cached_speaker_embedding(self, audio_path: Path) -> torch.Tensor:
        cache_path = self._speaker_embedding_cache_path(audio_path)
        if not cache_path.exists():
            raise FileNotFoundError(
                "LibriTTS speaker embedding cache is missing the expected file for "
                f"{audio_path}: {cache_path}"
            )
        payload = torch.load(cache_path, map_location="cpu")
        if isinstance(payload, dict):
            payload = payload.get("speaker_embedding", payload.get("embedding", payload))
        if not isinstance(payload, torch.Tensor):
            raise TypeError(f"Speaker embedding cache entry must be a torch.Tensor, received {type(payload).__name__}")
        embedding = payload.detach().cpu().float()
        if embedding.ndim == 2:
            if embedding.shape[0] != 1:
                raise ValueError(
                    f"Speaker embedding cache entry must have shape [dim] or [1, dim], received {tuple(embedding.shape)}"
                )
            embedding = embedding.squeeze(0)
        if embedding.ndim != 1:
            raise ValueError(
                f"Speaker embedding cache entry must have shape [dim] or [1, dim], received {tuple(embedding.shape)}"
            )
        return embedding

    def _load_resampled_audio(self, audio_path: Path) -> torch.Tensor:
        audio, sample_rate_hz = torchaudio.load(audio_path)
        audio = audio.mean(dim=0)
        if sample_rate_hz != self.sample_rate_hz:
            audio = torchaudio.functional.resample(audio, sample_rate_hz, self.sample_rate_hz)
        return audio

    def _compute_mel(self, audio: torch.Tensor) -> torch.Tensor:
        if self.mel_backend == "hifigan_v3_ljspeech":
            return self.mel_transform(audio.unsqueeze(0)).squeeze(0).transpose(0, 1)
        if self.mel_backend == "speecht5_tts":
            return self.mel_transform(
                audio_target=audio.cpu().numpy(),
                sampling_rate=self.sample_rate_hz,
                return_tensors="pt",
            )["input_values"].squeeze(0)
        return torch.log(self.mel_transform(audio).clamp_min(1e-5)).transpose(0, 1)

    def __getitem__(self, index: int) -> LibriTTSItem:
        speaker_key, audio_path, text = self.items[index]
        utterance_id = audio_path.stem
        audio: torch.Tensor | None = None
        mel = self._load_cached_mel(audio_path)
        if mel is None:
            audio = self._load_resampled_audio(audio_path)
            mel = self._compute_mel(audio)
            self._save_cached_mel(audio_path, mel)
        reference_audio_path: Path | None = None
        ref_audio: torch.Tensor | None = None
        ref_mel: torch.Tensor | None = None
        if self.reference_mode == "audio":
            reference_audio_path = audio_path
            if self.speaker_embedding_cache_dir is None:
                ref_audio = audio if audio is not None else self._load_resampled_audio(audio_path)
        elif self.reference_mode == "same_speaker_audio":
            reference_path = self._select_same_speaker_reference_path(speaker_key=speaker_key, utterance_id=utterance_id)
            reference_audio_path = reference_path
            if self.speaker_embedding_cache_dir is None:
                ref_audio = self._load_resampled_audio(reference_path)
        elif self.reference_mode == "mel":
            ref_mel = mel
        elif self.reference_mode != "none":
            raise ValueError(f"Unsupported LibriTTS reference mode: {self.reference_mode}")

        speaker_embedding = None
        if self.speaker_embedding_cache_dir is not None:
            if reference_audio_path is None:
                raise ValueError(
                    "LibriTTS speaker_embedding_cache_dir requires an audio-based reference_mode "
                    f"(received {self.reference_mode!r})"
                )
            speaker_embedding = self._load_cached_speaker_embedding(reference_audio_path)

        return LibriTTSItem(
            utterance_id=utterance_id,
            text=text,
            mel=mel,
            speaker_id=self.speaker_to_id[speaker_key],
            speaker_key=speaker_key,
            speaker_embedding=speaker_embedding,
            ref_audio=ref_audio,
            ref_mel=ref_mel,
        )
