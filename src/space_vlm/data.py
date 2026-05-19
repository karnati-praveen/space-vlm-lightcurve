"""Light-curve fetch + dataset construction for SpaceVLM."""
from __future__ import annotations

import gc
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def fetch_lightcurves(
    target: str,
    radius: float,
    author: str,
    max_stars: int,
    seq_len: int,
    step: int,
) -> Tuple[List[np.ndarray], List[str]]:
    """Stream NASA light curves, normalize, chunk into fixed windows, and emit synthetic captions.

    Returns (chunks, captions). Chunks are 1-D normalized flux arrays of length seq_len.
    """
    import lightkurve as lk

    print(f"Searching for light curves near '{target}' (radius={radius}, limit={max_stars})...")
    search_results = lk.search_lightcurve(
        target=target, radius=radius, author=author, limit=max_stars
    )
    print(f"Found {len(search_results)} targets.\n")

    chunks: List[np.ndarray] = []
    captions: List[str] = []

    for i, res in enumerate(search_results):
        try:
            print(f"[{i + 1}/{len(search_results)}] {res.target_name}")
            lc = res.download()
            if lc is None:
                continue
            lc = lc.remove_nans().remove_outliers()
            flux = lc.flux.value
            if len(flux) < seq_len:
                continue
            f_min, f_max = float(np.min(flux)), float(np.max(flux))
            if f_min == f_max:
                continue
            flux_norm = 2.0 * ((flux - f_min) / (f_max - f_min)) - 1.0

            for j in range(0, len(flux_norm) - seq_len, step):
                chunk = flux_norm[j : j + seq_len]
                if len(chunk) < seq_len:
                    continue
                chunks.append(chunk)
                if np.min(chunk) < -0.5:
                    captions.append(
                        f"Anomaly detected in {res.target_name}: sharp transit suggesting an exoplanet."
                    )
                else:
                    captions.append(
                        f"Normal stellar variability observed in {res.target_name}."
                    )

            del lc, flux, flux_norm
            gc.collect()
        except Exception as e:
            print(f"   -> error: {e}")
            continue

    print(f"\nExtracted {len(chunks)} chunks.")
    return chunks, captions


class LightCurveTextDataset(Dataset):
    def __init__(self, waveforms: torch.Tensor, texts: List[str], tokenizer, max_text_len: int = 40):
        self.waveforms = waveforms
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_text_len,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.waveforms)

    def __getitem__(self, idx):
        return {
            "light_curve": self.waveforms[idx],
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }


def build_dataset(chunks: List[np.ndarray], captions: List[str], tokenizer) -> LightCurveTextDataset:
    if not chunks:
        raise RuntimeError("No light-curve chunks were extracted. Try increasing radius or max_stars.")
    X = torch.tensor(np.array(chunks), dtype=torch.float32).unsqueeze(1)  # [N, 1, T]
    return LightCurveTextDataset(X, captions, tokenizer)
