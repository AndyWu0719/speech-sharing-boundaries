from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import torch
from torch import nn
import torchaudio

from src.data.collators import ASRCollator
from src.tasks.asr_task import ASRTask, _move_asr_batch, run_asr_evaluation


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(*overrides: str):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=list(overrides))


def _build_tiny_librispeech(root: Path) -> Path:
    sample_rate_hz = 16000
    utterances = [
        ("61-70968-0000", "MISTER QUILTER IS THE APOSTLE"),
        ("61-70968-0001", "WE ARE GLAD TO WELCOME"),
    ]
    speaker_root = root / "train-clean-100" / "61" / "70968"
    speaker_root.mkdir(parents=True, exist_ok=True)
    transcript_lines: list[str] = []
    for index, (utterance_id, text) in enumerate(utterances):
        waveform = torch.sin(torch.linspace(0, 200.0 + 40.0 * index, steps=int(sample_rate_hz * 0.2))).unsqueeze(0)
        torchaudio.save(str(speaker_root / f"{utterance_id}.wav"), waveform, sample_rate_hz)
        transcript_lines.append(f"{utterance_id} {text}")
    (speaker_root / "61-70968.trans.txt").write_text("\n".join(transcript_lines))

    eval_root = root / "dev-clean" / "61" / "70968"
    eval_root.mkdir(parents=True, exist_ok=True)
    (eval_root / "61-70968.trans.txt").write_text("\n".join(transcript_lines))
    for utterance_id, _ in utterances:
        waveform, sr = torchaudio.load(str(speaker_root / f"{utterance_id}.wav"))
        torchaudio.save(str(eval_root / f"{utterance_id}.wav"), waveform, sr)
    return root


class FakeSpeechT5Processor:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.word_to_id: dict[str, int] = {}
        self.id_to_word: dict[int, str] = {}

    def _word_id(self, word: str) -> int:
        if word not in self.word_to_id:
            token_id = len(self.word_to_id) + 3
            self.word_to_id[word] = token_id
            self.id_to_word[token_id] = word
        return self.word_to_id[word]

    def __call__(self, *, audio=None, text_target=None, sampling_rate=None, return_tensors="pt", padding=True):
        assert return_tensors == "pt"
        assert padding is True
        if audio is not None:
            assert sampling_rate == 16000
            lengths = [len(item) for item in audio]
            max_length = max(lengths)
            input_values = torch.zeros(len(audio), max_length, dtype=torch.float32)
            attention_mask = torch.zeros(len(audio), max_length, dtype=torch.long)
            for index, sample in enumerate(audio):
                sample_tensor = torch.as_tensor(sample, dtype=torch.float32)
                input_values[index, : sample_tensor.shape[0]] = sample_tensor
                attention_mask[index, : sample_tensor.shape[0]] = 1
            return {"input_values": input_values, "attention_mask": attention_mask}
        if text_target is not None:
            sequences = []
            for text in text_target:
                token_ids = [self.bos_token_id] + [self._word_id(word) for word in text.split()] + [self.eos_token_id]
                sequences.append(torch.tensor(token_ids, dtype=torch.long))
            max_length = max(sequence.shape[0] for sequence in sequences)
            input_ids = torch.full((len(sequences), max_length), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros(len(sequences), max_length, dtype=torch.long)
            for index, sequence in enumerate(sequences):
                input_ids[index, : sequence.shape[0]] = sequence
                attention_mask[index, : sequence.shape[0]] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}
        raise ValueError("FakeSpeechT5Processor requires audio or text_target")

    def batch_decode(self, sequences, skip_special_tokens=True):
        del skip_special_tokens
        results: list[str] = []
        for sequence in sequences:
            words = []
            for token_id in torch.as_tensor(sequence).tolist():
                if token_id in (self.pad_token_id, self.bos_token_id, self.eos_token_id, -100):
                    continue
                words.append(self.id_to_word[token_id])
            results.append(" ".join(words))
        return results


class FakeSpeechT5ForSpeechToText(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.speecht5 = nn.Module()
        self.speecht5.encoder = nn.Linear(4, 4)
        self.speecht5.decoder = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 32))
        self._last_labels: torch.Tensor | None = None

    def forward(
        self,
        *,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
    ):
        del attention_mask, decoder_attention_mask, return_dict
        if labels is None:
            raise ValueError("FakeSpeechT5ForSpeechToText requires labels")
        self._last_labels = labels.detach().clone()
        batch_size, sequence_length = labels.shape
        hidden = torch.ones(batch_size, sequence_length, 4, device=input_values.device)
        logits = self.speecht5.decoder(hidden)
        loss = logits.mean() + sum((parameter ** 2).mean() for parameter in self.speecht5.decoder.parameters())
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None, num_beams: int = 1, max_length: int = 128):
        del input_values, attention_mask, num_beams, max_length
        if self._last_labels is None:
            raise ValueError("FakeSpeechT5ForSpeechToText requires a prior forward call before generate")
        labels = self._last_labels.clone()
        labels = labels.masked_fill(labels.eq(-100), 0)
        return labels


def test_asr_batch_preserves_raw_texts_through_collate_and_move() -> None:
    tokenizer = ASRCollator(tokenizer=ASRTask(compose_config()).tokenizer)
    items = [
        SimpleNamespace(audio=torch.zeros(8), text="alpha text", speaker_id=1, utterance_id="utt_a"),
        SimpleNamespace(audio=torch.zeros(6), text="beta text", speaker_id=2, utterance_id="utt_b"),
    ]

    batch = tokenizer(items)
    moved = _move_asr_batch(batch, torch.device("cpu"))

    assert batch.texts == ["alpha text", "beta text"]
    assert moved.texts == ["alpha text", "beta text"]


def test_asr_speecht5_warmstart_a1_builds_with_processor_and_freeze_controls(monkeypatch) -> None:
    cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1",
    )

    from src.models.baselines import asr_speecht5_warmstart_a1 as warmstart_module

    processor_calls: list[tuple[str, bool, str | None]] = []
    model_calls: list[tuple[str, bool, str | None]] = []

    def fake_load_processor(name_or_path: str, *, local_files_only: bool, cache_dir: str | None):
        processor_calls.append((name_or_path, local_files_only, cache_dir))
        return FakeSpeechT5Processor()

    def fake_load_model(name_or_path: str, *, local_files_only: bool, cache_dir: str | None):
        model_calls.append((name_or_path, local_files_only, cache_dir))
        return FakeSpeechT5ForSpeechToText()

    monkeypatch.setattr(warmstart_module, "_load_a1_speecht5_processor", fake_load_processor)
    monkeypatch.setattr(warmstart_module, "_load_a1_speecht5_model", fake_load_model)

    model = ASRTask(cfg).build_model()
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    assert processor_calls == [("microsoft/speecht5_asr", True, None)]
    assert model_calls == [("microsoft/speecht5_asr", True, None)]
    assert getattr(model, "uses_native_train_loss", False) is True
    assert getattr(model, "uses_processor_texts", False) is True
    assert getattr(model, "uses_generate_transcription", False) is True
    assert getattr(model, "uses_warmstart_pretrained_backbone", False) is True
    assert any(name.startswith("model.speecht5.decoder") for name in trainable_names)
    assert not any(name.startswith("model.speecht5.encoder") for name in trainable_names)


def test_asr_speecht5_warmstart_a1_one_step_train_and_eval_smoke(monkeypatch, tmp_path: Path) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    checkpoint_path = tmp_path / "asr_a1_step1.pt"
    artifact_root = tmp_path / "asr_a1_artifacts"
    train_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        f"experiment.checkpoint_path={checkpoint_path}",
    )

    from src.models.baselines import asr_speecht5_warmstart_a1 as warmstart_module

    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_processor",
        lambda *args, **kwargs: FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_model",
        lambda *args, **kwargs: FakeSpeechT5ForSpeechToText(),
    )

    task = ASRTask(train_cfg)
    train_summary = task.run_train(max_steps=1)

    eval_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1_eval",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        f"experiment.checkpoint_path={checkpoint_path}",
        f"experiment.artifact_root={artifact_root}",
    )
    eval_summary = run_asr_evaluation(eval_cfg)

    assert train_summary["completed_steps"] == 1.0
    assert train_summary["checkpoint_saved"] == 1.0
    assert train_summary["train_loss_source"] == "native_model_loss"
    assert checkpoint_path.exists()
    assert eval_summary["status"] == "completed"
    assert eval_summary["checkpoint_step"] == 1.0
    assert eval_summary["checkpoint_path"] == str(checkpoint_path)
    assert eval_summary["asr_backend"] == "speecht5_seq2seq"
    assert eval_summary["asr_greedy_wer"] == 0.0
    assert eval_summary["asr_beam_wer"] == 0.0
    assert (artifact_root / "decode_samples.json").exists()


def test_asr_speecht5_warmstart_a1_writes_readout_checkpoint_at_matched_step(
    monkeypatch,
    tmp_path: Path,
) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    checkpoint_path = tmp_path / "asr_a1_step1.pt"
    readout_path = tmp_path / "asr_a1_step1_step1.pt"
    train_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        f"experiment.checkpoint_path={checkpoint_path}",
        "experiment.readout_steps=[1]",
    )

    from src.models.baselines import asr_speecht5_warmstart_a1 as warmstart_module

    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_processor",
        lambda *args, **kwargs: FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_model",
        lambda *args, **kwargs: FakeSpeechT5ForSpeechToText(),
    )

    train_summary = ASRTask(train_cfg).run_train(max_steps=1)

    assert checkpoint_path.exists()
    assert readout_path.exists()
    assert train_summary["readout_checkpoint_count"] == 1.0
    assert str(readout_path) in str(train_summary["readout_checkpoint_paths"])


def test_asr_speecht5_warmstart_a1_does_not_write_readout_checkpoint_without_checkpoint_path(
    monkeypatch,
    tmp_path: Path,
) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    train_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        "experiment.readout_steps=[1]",
    )

    from src.models.baselines import asr_speecht5_warmstart_a1 as warmstart_module

    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_processor",
        lambda *args, **kwargs: FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_model",
        lambda *args, **kwargs: FakeSpeechT5ForSpeechToText(),
    )

    train_summary = ASRTask(train_cfg).run_train(max_steps=1)

    assert train_summary["checkpoint_saved"] == 0.0
    assert train_summary["readout_checkpoint_count"] == 0.0


def test_asr_speecht5_warmstart_a1_does_not_write_unmatched_readout_checkpoint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    corpus_root = _build_tiny_librispeech(tmp_path / "librispeech")
    checkpoint_path = tmp_path / "asr_a1_step1.pt"
    readout_path = tmp_path / "asr_a1_step1_step2.pt"
    train_cfg = compose_config(
        "task=asr_only",
        "data=librispeech_phasea_clean100_devclean",
        "model=asr_speecht5_warmstart_a1",
        "trainer=phasea_asr_warmstart",
        "experiment=phasea_asr_warmstart_a1",
        f"data.dataset_root={corpus_root}",
        f"data.eval_dataset_root={corpus_root}",
        f"experiment.checkpoint_path={checkpoint_path}",
        "experiment.readout_steps=[2]",
    )

    from src.models.baselines import asr_speecht5_warmstart_a1 as warmstart_module

    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_processor",
        lambda *args, **kwargs: FakeSpeechT5Processor(),
    )
    monkeypatch.setattr(
        warmstart_module,
        "_load_a1_speecht5_model",
        lambda *args, **kwargs: FakeSpeechT5ForSpeechToText(),
    )

    train_summary = ASRTask(train_cfg).run_train(max_steps=1)

    assert checkpoint_path.exists()
    assert not readout_path.exists()
    assert train_summary["readout_checkpoint_count"] == 0.0
