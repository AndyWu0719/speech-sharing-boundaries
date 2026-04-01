from types import SimpleNamespace

import torch

from src.models.baselines.tts_speecht5_warmstart_a1 import TTSSpeechT5WarmstartA1Model


def test_tts_speecht5_warmstart_a1_accepts_cached_speaker_embeddings_for_forward_and_generate(
    monkeypatch,
) -> None:
    class FakeProcessor:
        def __call__(self, *, text, return_tensors, padding):
            assert return_tensors == "pt"
            assert padding is True
            batch_size = len(text)
            return {
                "input_ids": torch.ones(batch_size, 4, dtype=torch.long),
                "attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
            }

    class FakeSpeechT5Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(reduction_factor=2, speaker_embedding_dim=8)
            self.last_forward_speaker_embeddings = None
            self.last_generate_speaker_embeddings = None

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            speaker_embeddings: torch.Tensor,
            labels: torch.Tensor,
            return_dict: bool,
        ):
            del input_ids, attention_mask
            assert return_dict is True
            self.last_forward_speaker_embeddings = speaker_embeddings.detach().cpu()
            return SimpleNamespace(
                spectrogram=torch.zeros(labels.shape[0], labels.shape[1], labels.shape[2], device=labels.device),
                loss=torch.tensor(0.25, device=labels.device),
            )

        def generate(
            self,
            input_ids: torch.Tensor,
            *,
            attention_mask: torch.Tensor,
            speaker_embeddings: torch.Tensor,
            threshold: float,
            minlenratio: float,
            maxlenratio: float,
            return_output_lengths: bool,
        ):
            del input_ids, attention_mask, threshold, minlenratio, maxlenratio
            assert return_output_lengths is True
            self.last_generate_speaker_embeddings = speaker_embeddings.detach().cpu()
            return torch.zeros(speaker_embeddings.shape[0], 4, 80), [4 for _ in range(speaker_embeddings.shape[0])]

    fake_model = FakeSpeechT5Model()
    monkeypatch.setattr(
        "src.models.baselines.tts_speecht5_warmstart_a1._load_a1_tts_speecht5_processor",
        lambda *args, **kwargs: FakeProcessor(),
    )
    monkeypatch.setattr(
        "src.models.baselines.tts_speecht5_warmstart_a1._load_a1_tts_speecht5_model",
        lambda *args, **kwargs: fake_model,
    )

    model = TTSSpeechT5WarmstartA1Model(
        pretrained_model_name_or_path="microsoft/speecht5_tts",
        processor_name_or_path="microsoft/speecht5_tts",
        speaker_embedding_dim=8,
        num_speakers=4,
        freeze_backbone=False,
        trainable_modules=(),
        future_unfreeze_modules=(),
        local_files_only=True,
        cache_dir=None,
        stop_threshold=0.5,
        minlenratio=0.0,
        maxlenratio=20.0,
        max_speech_positions=2560,
    )
    with torch.no_grad():
        model.speaker_embedding_projection.weight.copy_(torch.eye(8))

    cached_speaker_embedding = torch.full((1, 8), 1.25)
    mel = torch.randn(1, 5, 80)

    forward_output = model(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        mel=mel,
        mel_lens=torch.tensor([5], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        speaker_embedding=cached_speaker_embedding,
        texts=["shared content"],
    )
    generate_output = model.generate(
        text_tokens=torch.tensor([[1, 2, 3]], dtype=torch.long),
        text_lens=torch.tensor([3], dtype=torch.long),
        speaker_id=torch.tensor([1], dtype=torch.long),
        speaker_embedding=cached_speaker_embedding,
        texts=["shared content"],
    )

    expected_embedding = torch.nn.functional.normalize(cached_speaker_embedding, dim=-1)
    assert forward_output["mel"].shape == mel.shape
    assert generate_output["mel"].shape == (1, 4, 80)
    assert fake_model.last_forward_speaker_embeddings is not None
    assert fake_model.last_generate_speaker_embeddings is not None
    assert torch.allclose(fake_model.last_forward_speaker_embeddings, expected_embedding)
    assert torch.allclose(fake_model.last_generate_speaker_embeddings, expected_embedding)
