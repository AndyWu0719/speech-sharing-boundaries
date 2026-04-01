import json
from pathlib import Path

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.data.collators import ASRCollator, ASRCollatorOutput, collate_asr_with_metadata
from src.data.librispeech import LibriSpeechDataset
from src.data.tokenizer import GraphemeTokenizer
from src.evaluation.asr_metrics import (
    compute_cer,
    compute_wer,
    save_decode_samples,
)
from src.models.baselines.asr_speecht5_warmstart_a1 import ASRSpeechT5WarmstartA1Model
from src.models.baselines.asr_family_baselines import (
    FactorizedASRFamilyBaselineModel,
    FullSharedASRFamilyBaselineModel,
)
from src.models.registry import model_names_are_compatible, resolve_canonical_model_name
from src.utils.lr_schedule import compute_learning_rate
from src.utils.train_progress import TrainProgressReporter


def _persist_eval_summary(summary_path: object, summary: dict[str, float | str]) -> None:
    if summary_path in (None, "", "null"):
        return
    path = Path(str(summary_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def resolve_asr_checkpoint_path(cfg: DictConfig) -> Path | None:
    checkpoint_path = cfg.experiment.get("checkpoint_path")
    if checkpoint_path in (None, "", "null"):
        return None
    return Path(str(checkpoint_path))


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _move_asr_batch(batch, device: torch.device):
    return type(batch)(
        audio=batch.audio.to(device),
        audio_lens=batch.audio_lens.to(device),
        text_tokens=batch.text_tokens.to(device),
        text_lens=batch.text_lens.to(device),
        texts=batch.texts,
    )


def _limit_batches(dataloader: DataLoader, max_batches: int):
    for batch_index, batch in enumerate(dataloader, start=1):
        yield batch
        if max_batches > 0 and batch_index >= max_batches:
            return


def _resolve_artifact_root(cfg: DictConfig, checkpoint_path: Path) -> Path:
    configured = cfg.experiment.get("artifact_root")
    if configured not in (None, "", "null"):
        return Path(str(configured))
    return checkpoint_path.parent / f"{checkpoint_path.stem}_artifacts"


class ASRTask:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.tokenizer = GraphemeTokenizer()

    def _resolve_split(self, split: object) -> str | list[str]:
        if isinstance(split, ListConfig):
            return [str(item) for item in split]
        if isinstance(split, (list, tuple)):
            return [str(item) for item in split]
        return str(split)

    def build_dataset(
        self,
        split_override: str | None = None,
        dataset_root_override: str | None = None,
    ) -> LibriSpeechDataset:
        dataset_root = self.cfg.data.get("dataset_root") if dataset_root_override is None else dataset_root_override
        if not dataset_root:
            raise ValueError("ASR training requires data.dataset_root to be set")
        split = self.cfg.data.get("split") if split_override is None else split_override
        return LibriSpeechDataset(
            root=Path(dataset_root),
            split=self._resolve_split(split),
            sample_rate_hz=int(self.cfg.data.sample_rate_hz),
            index_cache_dir=self.cfg.data.get("index_cache_dir"),
        )

    def build_dataloader(self) -> DataLoader:
        return DataLoader(
            self.build_dataset(),
            batch_size=int(self.cfg.data.batch_size),
            shuffle=True,
            num_workers=int(self.cfg.data.num_workers),
            collate_fn=ASRCollator(self.tokenizer),
        )

    def build_eval_dataloader(self) -> DataLoader:
        eval_split = self.cfg.data.get("eval_split")
        eval_dataset_root = self.cfg.data.get("eval_dataset_root")
        return DataLoader(
            self.build_dataset(
                split_override=None if eval_split is None else self._resolve_split(eval_split),
                dataset_root_override=None if eval_dataset_root in (None, "", "null") else str(eval_dataset_root),
            ),
            batch_size=int(self.cfg.data.get("eval_batch_size", self.cfg.data.batch_size)),
            shuffle=False,
            num_workers=int(self.cfg.data.num_workers),
            collate_fn=lambda items: collate_asr_with_metadata(items, self.tokenizer),
        )

    def build_model(self) -> torch.nn.Module:
        model_name = resolve_canonical_model_name(str(self.cfg.model.name))
        if model_name == "asr_speecht5_warmstart_a1":
            cache_dir = self.cfg.model.get("cache_dir")
            return ASRSpeechT5WarmstartA1Model(
                pretrained_model_name_or_path=str(self.cfg.model.pretrained_model_name_or_path),
                processor_name_or_path=str(self.cfg.model.processor_name_or_path),
                sample_rate_hz=int(self.cfg.data.sample_rate_hz),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=tuple(str(item) for item in self.cfg.model.trainable_modules),
                future_unfreeze_modules=tuple(str(item) for item in self.cfg.model.future_unfreeze_modules),
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                max_generation_length=int(self.cfg.model.max_generation_length),
            )
        if model_name == "full_shared_asr_family_baseline":
            cache_dir = self.cfg.model.get("cache_dir")
            return FullSharedASRFamilyBaselineModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                official_base_repo_id=str(self.cfg.model.official_base_repo_id),
                official_base_checkpoint_file=str(self.cfg.model.official_base_checkpoint_file),
                official_base_converted_dir=str(self.cfg.model.official_base_converted_dir),
                sample_rate_hz=int(self.cfg.data.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=tuple(str(item) for item in self.cfg.model.trainable_modules),
                future_unfreeze_modules=tuple(str(item) for item in self.cfg.model.future_unfreeze_modules),
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
            )
        if model_name == "factorized_asr_family_baseline":
            cache_dir = self.cfg.model.get("cache_dir")
            return FactorizedASRFamilyBaselineModel(
                asr_pretrained_model_name_or_path=str(self.cfg.model.asr_pretrained_model_name_or_path),
                asr_processor_name_or_path=str(self.cfg.model.asr_processor_name_or_path),
                tts_pretrained_model_name_or_path=str(self.cfg.model.tts_pretrained_model_name_or_path),
                tts_processor_name_or_path=str(self.cfg.model.tts_processor_name_or_path),
                official_base_repo_id=str(self.cfg.model.official_base_repo_id),
                official_base_checkpoint_file=str(self.cfg.model.official_base_checkpoint_file),
                official_base_converted_dir=str(self.cfg.model.official_base_converted_dir),
                sample_rate_hz=int(self.cfg.data.sample_rate_hz),
                tts_num_speakers=int(self.cfg.model.tts_num_speakers),
                tts_speaker_embedding_dim=int(self.cfg.model.tts_speaker_embedding_dim),
                speaker_embedding_backend=str(self.cfg.model.speaker_embedding_backend),
                freeze_backbone=bool(self.cfg.model.freeze_backbone),
                trainable_modules=tuple(str(item) for item in self.cfg.model.trainable_modules),
                future_unfreeze_modules=tuple(str(item) for item in self.cfg.model.future_unfreeze_modules),
                local_files_only=bool(self.cfg.model.local_files_only),
                cache_dir=None if cache_dir in (None, "", "null") else str(cache_dir),
                asr_max_generation_length=int(self.cfg.model.asr_max_generation_length),
                tts_stop_threshold=float(self.cfg.model.tts_stop_threshold),
                tts_minlenratio=float(self.cfg.model.tts_minlenratio),
                tts_maxlenratio=float(self.cfg.model.tts_maxlenratio),
                tts_max_speech_positions=int(self.cfg.model.tts_max_speech_positions),
                decoder_shared_prefix_layers=int(self.cfg.model.decoder_shared_prefix_layers),
            )
        raise ValueError(
            "Unsupported ASR model: "
            f"{model_name}. Active ASR surface only supports "
            "{'asr_speecht5_warmstart_a1', 'full_shared_asr_family_baseline', 'factorized_asr_family_baseline'}."
        )

    def _learning_rate_for_step(self, step_in_run: int, total_steps: int, *, completed_steps_before_run: int = 0) -> float:
        base_learning_rate = float(self.cfg.trainer.get("learning_rate", 1.0e-3))
        return compute_learning_rate(
            schedule_name=str(self.cfg.trainer.get("lr_scheduler", "constant")),
            step_in_run=step_in_run,
            total_steps=total_steps,
            completed_steps_before_run=completed_steps_before_run,
            base_learning_rate=base_learning_rate,
            warmup_steps=int(self.cfg.trainer.get("warmup_steps", 0)),
            min_learning_rate=float(self.cfg.trainer.get("min_learning_rate", base_learning_rate)),
        )

    def _set_optimizer_learning_rate(self, optimizer: AdamW, learning_rate: float) -> None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

    def _checkpoint_payload(
        self,
        model: torch.nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> dict[str, object]:
        return {
            "task_name": str(self.cfg.task.name),
            "model_name": str(self.cfg.model.name),
            "completed_steps": completed_steps,
            "last_loss": last_loss,
            "config": OmegaConf.to_container(self.cfg, resolve=True),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }

    def _resolve_readout_steps(self) -> tuple[int, ...]:
        configured = self.cfg.experiment.get("readout_steps", [])
        if configured in (None, "", "null"):
            return ()
        return tuple(sorted({int(step) for step in configured if int(step) > 0}))

    def _readout_checkpoint_path(self, checkpoint_path: Path, completed_steps: int) -> Path:
        return checkpoint_path.with_name(f"{checkpoint_path.stem}_step{completed_steps}{checkpoint_path.suffix}")

    def _maybe_save_readout_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> Path | None:
        checkpoint_path = resolve_asr_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return None
        if completed_steps not in self._resolve_readout_steps():
            return None
        readout_path = self._readout_checkpoint_path(checkpoint_path, completed_steps)
        readout_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(model, optimizer, completed_steps, last_loss), readout_path)
        return readout_path

    def _maybe_save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: AdamW,
        completed_steps: int,
        last_loss: float,
    ) -> Path | None:
        checkpoint_path = resolve_asr_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return None
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint_payload(model, optimizer, completed_steps, last_loss), checkpoint_path)
        return checkpoint_path

    def _maybe_load_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: AdamW,
        device: torch.device,
    ) -> int:
        checkpoint_path = resolve_asr_checkpoint_path(self.cfg)
        if checkpoint_path is None:
            return 0
        if not bool(self.cfg.experiment.get("resume_from_checkpoint", False)):
            return 0
        if not checkpoint_path.exists():
            return 0
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if checkpoint.get("task_name") != str(self.cfg.task.name):
            raise ValueError(f"Checkpoint task mismatch: {checkpoint.get('task_name')} != {self.cfg.task.name}")
        if not model_names_are_compatible(str(self.cfg.model.name), str(checkpoint.get("model_name"))):
            raise ValueError(f"Checkpoint model mismatch: {checkpoint.get('model_name')} != {self.cfg.model.name}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return int(checkpoint.get("completed_steps", 0))

    def _iter_train_batches(self):
        while True:
            yield from self.build_dataloader()

    def run_train(self, max_steps: int) -> dict[str, float | str]:
        device = _resolve_device()
        model = self.build_model().to(device)
        optimizer = AdamW(
            model.parameters(),
            lr=float(self.cfg.trainer.get("learning_rate", 1.0e-3)),
            weight_decay=float(self.cfg.trainer.get("weight_decay", 0.0)),
        )
        resumed_steps = self._maybe_load_checkpoint(model, optimizer, device)
        self._set_optimizer_learning_rate(
            optimizer,
            self._learning_rate_for_step(0, max_steps, completed_steps_before_run=resumed_steps),
        )
        reporter = TrainProgressReporter(
            task_name=str(self.cfg.task.name),
            max_steps=max_steps,
            start_step=resumed_steps,
            log_every_n_steps=int(self.cfg.trainer.get("log_every_n_steps", 100)),
        )
        reporter.log_start(
            extra_metrics={
                "learning_rate": optimizer.param_groups[0]["lr"],
                "lr_scheduler": str(self.cfg.trainer.get("lr_scheduler", "constant")),
                "warmup_steps": int(self.cfg.trainer.get("warmup_steps", 0)),
            }
        )

        last_loss = 0.0
        train_loss_source = "native_model_loss"
        completed_steps = resumed_steps
        readout_paths: list[Path] = []
        for step_index, batch in zip(range(max_steps), self._iter_train_batches(), strict=False):
            step_in_run = step_index + 1
            current_learning_rate = self._learning_rate_for_step(
                step_in_run,
                max_steps,
                completed_steps_before_run=resumed_steps,
            )
            self._set_optimizer_learning_rate(optimizer, current_learning_rate)
            completed_steps = resumed_steps + step_index + 1
            batch = _move_asr_batch(batch, device)
            optimizer.zero_grad()
            if not getattr(model, "uses_native_train_loss", False):
                raise ValueError(
                    f"Active ASR training expects native SpeechT5 loss support, received {type(model).__name__}."
                )
            output = model(audio=batch.audio, audio_lens=batch.audio_lens, texts=batch.texts)
            loss = output["loss"]
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
            readout_path = self._maybe_save_readout_checkpoint(model, optimizer, completed_steps, last_loss)
            if readout_path is not None:
                readout_paths.append(readout_path)
            reporter.log_step(
                completed_steps,
                {
                    "loss": last_loss,
                    "learning_rate": current_learning_rate,
                    "audio_frames": int(batch.audio_lens.max().item()),
                },
            )

        checkpoint_path = self._maybe_save_checkpoint(model, optimizer, completed_steps, last_loss)
        return {
            "completed_steps": float(completed_steps),
            "last_loss": last_loss,
            "train_loss_source": train_loss_source,
            "checkpoint_saved": float(checkpoint_path is not None),
            "checkpoint_path": "" if checkpoint_path is None else str(checkpoint_path),
            "readout_checkpoint_count": float(len(readout_paths)),
            "readout_checkpoint_paths": json.dumps([str(path) for path in readout_paths]),
        }


def load_asr_checkpoint(
    cfg: DictConfig,
    device: torch.device | None = None,
) -> tuple[ASRTask, torch.nn.Module, dict[str, object]]:
    checkpoint_path = resolve_asr_checkpoint_path(cfg)
    if checkpoint_path is None:
        raise ValueError("ASR evaluation requires experiment.checkpoint_path")

    map_location = "cpu" if device is None else device
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if checkpoint.get("task_name") != str(cfg.task.name):
        raise ValueError(f"Checkpoint task mismatch: {checkpoint.get('task_name')} != {cfg.task.name}")
    if not model_names_are_compatible(str(cfg.model.name), str(checkpoint.get("model_name"))):
        raise ValueError(f"Checkpoint model mismatch: {checkpoint.get('model_name')} != {cfg.model.name}")

    task = ASRTask(cfg)
    model = task.build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model = model.to(device)
    return task, model, checkpoint


def run_asr_evaluation(cfg: DictConfig) -> dict[str, float | str]:
    checkpoint_path = resolve_asr_checkpoint_path(cfg)
    if checkpoint_path is None:
        raise ValueError("ASR evaluation requires experiment.checkpoint_path")
    if bool(cfg.experiment.get("dry_run", False)):
        return {"status": "dry_run", "checkpoint_path": str(checkpoint_path)}

    device = _resolve_device()
    task, model, checkpoint = load_asr_checkpoint(cfg, device=device)
    model.eval()
    if not getattr(model, "uses_generate_transcription", False):
        raise ValueError(
            f"Active ASR evaluation expects a native SpeechT5 seq2seq route, received {type(model).__name__}."
        )

    asr_loss_total = 0.0
    asr_batches = 0
    beam_size = int(cfg.experiment.get("asr_beam_size", 4))
    decode_limit = int(cfg.experiment.get("asr_decode_examples", 8))
    artifact_root = _resolve_artifact_root(cfg, checkpoint_path)
    eval_summary_path = cfg.experiment.get("eval_summary_path")
    eval_progress_every_n_batches = int(cfg.experiment.get("eval_progress_every_n_batches", 0))
    utterance_ids: list[str] = []
    references: list[str] = []
    greedy_hypotheses: list[str] = []
    beam_hypotheses: list[str] = []

    def _persist_running_summary(stage_event: str = "progress") -> None:
        _persist_eval_summary(
            eval_summary_path,
            {
                "status": "running",
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_step": float(checkpoint.get("completed_steps", 0)),
                "asr_backend": "speecht5_seq2seq",
                "asr_eval_batches": float(asr_batches),
                "asr_eval_stage": "collect_batches",
                "asr_eval_stage_event": stage_event,
            },
        )

    _persist_running_summary(stage_event="start")
    with torch.no_grad():
        for collated in _limit_batches(task.build_eval_dataloader(), max_batches=int(cfg.experiment.get("eval_batches", 1))):
            assert isinstance(collated, ASRCollatorOutput)
            batch = _move_asr_batch(collated.batch, device)
            output = model(audio=batch.audio, audio_lens=batch.audio_lens, texts=batch.texts)
            greedy_output = model.generate(audio=batch.audio, audio_lens=batch.audio_lens, num_beams=1)
            beam_output = model.generate(audio=batch.audio, audio_lens=batch.audio_lens, num_beams=beam_size)
            if batch.texts is None:
                raise ValueError("SpeechT5 ASR evaluation requires raw texts from ASRCollator")
            utterance_ids.extend(collated.metadata.utterance_id)
            references.extend(batch.texts)
            greedy_hypotheses.extend([str(item).strip() for item in greedy_output["hypotheses"]])
            beam_hypotheses.extend([str(item).strip() for item in beam_output["hypotheses"]])
            asr_loss_total += float(output["loss"].item())
            asr_batches += 1
            _persist_running_summary()
            if eval_progress_every_n_batches > 0 and asr_batches % eval_progress_every_n_batches == 0:
                print(
                    f"[asr_eval] completed_batches={asr_batches} artifact_root={artifact_root}",
                    flush=True,
                )

    greedy_non_empty_rate = (
        0.0 if not greedy_hypotheses else sum(1 for text in greedy_hypotheses if text != "") / len(greedy_hypotheses)
    )
    beam_non_empty_rate = (
        0.0 if not beam_hypotheses else sum(1 for text in beam_hypotheses if text != "") / len(beam_hypotheses)
    )
    greedy_wer = compute_wer(references, greedy_hypotheses)
    greedy_cer = compute_cer(references, greedy_hypotheses)
    beam_wer = compute_wer(references, beam_hypotheses)
    beam_cer = compute_cer(references, beam_hypotheses)
    decode_sample_count = save_decode_samples(
        artifact_root=artifact_root,
        utterance_ids=utterance_ids,
        references=references,
        greedy_hypotheses=greedy_hypotheses,
        beam_hypotheses=beam_hypotheses,
        limit=decode_limit,
    )
    summary = {
        "status": "completed",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": float(checkpoint.get("completed_steps", 0)),
        "asr_backend": "speecht5_seq2seq",
        "asr_eval_batches": float(asr_batches),
        "asr_seq2seq_loss": 0.0 if asr_batches == 0 else asr_loss_total / asr_batches,
        "asr_greedy_non_empty_rate": greedy_non_empty_rate,
        "asr_beam_non_empty_rate": beam_non_empty_rate,
        "asr_wer": greedy_wer,
        "asr_cer": greedy_cer,
        "asr_greedy_wer": greedy_wer,
        "asr_greedy_cer": greedy_cer,
        "asr_beam_wer": beam_wer,
        "asr_beam_cer": beam_cer,
        "asr_decode_sample_count": float(decode_sample_count),
        "asr_decode_sample_path": str(artifact_root / "decode_samples.json"),
    }
    _persist_eval_summary(eval_summary_path, summary)
    return summary
