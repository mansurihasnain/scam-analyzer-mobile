"""
Mel-spectrogram preprocessing for the deepfake detector.
Ported from mlvanguards/fraud-audio-detection/src/training.py AudioUtil.
"""

from __future__ import annotations

import random
from typing import Tuple

import torch
import torchaudio
import torchaudio.transforms as T


class AudioUtil:
    @staticmethod
    def open(audio_file: str) -> Tuple[torch.Tensor, int]:
        sig, sr = torchaudio.load(audio_file, backend="soundfile")
        return sig, sr

    @staticmethod
    def resample(aud: Tuple[torch.Tensor, int], newsr: int = 16000):
        sig, sr = aud
        if sr == newsr:
            return aud
        resig = T.Resample(sr, newsr)(sig[:1, :])
        return resig, newsr

    @staticmethod
    def rechannel(aud: Tuple[torch.Tensor, int], new_channel: int = 2):
        sig, sr = aud
        if sig.shape[0] == new_channel:
            return aud
        if new_channel == 1:
            return sig[:1, :], sr
        return sig.repeat(new_channel, 1), sr

    @staticmethod
    def pad_trunc(
        aud: Tuple[torch.Tensor, int], max_ms: int = 4000
    ) -> Tuple[torch.Tensor, int]:
        sig, sr = aud
        num_rows, sig_len = sig.shape
        max_len = sr // 1000 * max_ms
        if sig_len > max_len:
            sig = sig[:, :max_len]
        elif sig_len < max_len:
            pad_begin_len = random.randint(0, max_len - sig_len)
            pad_end_len = max_len - sig_len - pad_begin_len
            sig = torch.cat(
                [
                    torch.zeros((num_rows, pad_begin_len)),
                    sig,
                    torch.zeros((num_rows, pad_end_len)),
                ],
                dim=1,
            )
        return sig, sr

    @staticmethod
    def spectro_gram(
        aud: Tuple[torch.Tensor, int],
        n_mels: int = 64,
        n_fft: int = 780,
        hop_len: int = 195,
    ) -> torch.Tensor:
        sig, sr = aud
        spec = T.MelSpectrogram(
            sr, n_fft=n_fft, hop_length=hop_len, n_mels=n_mels
        )(sig)
        spec = T.AmplitudeToDB(top_db=80)(spec)
        return spec


def preprocess_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    segment_seconds: float = 4.0,
) -> torch.Tensor:
    """
    Convert a raw waveform to the model input tensor [1, 2, F, T].

    Returns a single 4-second segment (center-cropped or zero-padded) as a
    2-channel Mel spectrogram in dB, matching the training preprocessing.

    Accepts either a torch.Tensor or a numpy array, mono or multi-channel, so
    the pipeline can pass VAD segments straight through.
    """
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform, dtype=torch.float32)
    else:
        waveform = waveform.detach().float()
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)          # [1, samples]
    elif waveform.dim() > 2:
        waveform = waveform.reshape(waveform.shape[0], -1)
    # training.py peak-normalizes every generated clip to 0.9 before the Mel
    # transform. Inference must do the same: without it, a quiet fake (x0.2)
    # scores 0.002 ("human") while the identical clip at full level scores 0.98.
    peak = waveform.abs().amax()
    if peak > 1e-8:
        waveform = waveform / peak * 0.9
    sig, _ = AudioUtil.resample((waveform, sample_rate), 16000)
    sig, _ = AudioUtil.rechannel((sig, 16000), 2)
    # The detector expects a fixed 4 s window. Short caller turns (common in
    # real-time monitoring) are tiled to fill the window instead of zero-padded:
    # random zero padding destroys the spectral pattern and makes fakes look
    # human. Tiling keeps the timbre intact and is deterministic.
    target = int(16000 * segment_seconds)
    if 0 < sig.shape[1] < target:
        reps = (target + sig.shape[1] - 1) // sig.shape[1]
        sig = sig.repeat(1, reps)[:, :target]
    sig, _ = AudioUtil.pad_trunc((sig, 16000), int(segment_seconds * 1000))
    spec = AudioUtil.spectro_gram((sig, 16000))  # [2, n_mels, T]
    spec = spec.unsqueeze(0)  # [1, 2, n_mels, T]
    return spec


def preprocess_file(audio_file: str, segment_seconds: float = 4.0) -> torch.Tensor:
    sig, sr = AudioUtil.open(audio_file)
    return preprocess_waveform(sig, sr, segment_seconds)
