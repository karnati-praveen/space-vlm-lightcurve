# Architecture

SpaceVLM follows the LLaVA-style "encoder + projection + frozen-ish LLM" recipe,
adapted from 2-D images to 1-D stellar light curves.

```
   ┌────────────────────┐
   │  Light curve [1,T] │   T = 256 normalized flux samples
   └─────────┬──────────┘
             │
             ▼
   ┌────────────────────┐
   │  1-D CNN encoder   │   3 × (Conv1d → BN → GELU), stride 2
   │  → [128, T/8]      │   T/8 = 32
   │  → Flatten         │
   │  → Linear → 512    │
   └─────────┬──────────┘
             │  visual feature
             ▼
   ┌────────────────────┐
   │  Linear projection │   512 → 768 (GPT-2 embedding dim)
   └─────────┬──────────┘
             │  "visual token"
             ▼
   ┌────────────────────────────────────────────────┐
   │  [visual_token]  ⊕  text_token_embeddings...   │
   │  fed as inputs_embeds into GPT-2 (distilgpt2)  │
   └────────────────────────────────────────────────┘
             │
             ▼
        Language-modeling loss
        (labels = caption tokens, visual position masked with -100)
```

## Layers

### 1. Vision encoder — physical layer (`src/space_vlm/model.py`)
Three stride-2 1-D convolutions compress a 256-step flux series down to 32
temporal positions × 128 channels, then a dense head produces a single 512-D
embedding per sample. BatchNorm + GELU throughout.

### 2. Projection bridge — data-link layer
A single `nn.Linear(512, 768)` maps the visual embedding into GPT-2's token
embedding space, producing one "visual token" that prefixes the text sequence.

### 3. Language decoder — presentation layer
`distilgpt2` is used as a conditional decoder. Inputs are formed by
concatenating the visual token with text token embeddings; labels for the
visual position are masked (`-100`) so loss is only computed over the caption.

The decoder weights are trained jointly with the encoder — this is intentional
for the small distilgpt2 (~82M params); for larger LLMs you would freeze them
and train only the projection (LLaVA-style).

## Data pipeline (`src/space_vlm/data.py`)

1. `lightkurve.search_lightcurve(target, radius, author="SPOC", limit=N)`
   queries MAST.
2. For each result: download, `remove_nans`, `remove_outliers`, min-max
   normalize to [-1, 1].
3. Sliding window: chunk into length-256 windows with stride 128.
4. Synthetic caption per chunk: if `min(chunk) < -0.5` ⇒ "Anomaly... transit
   suggesting an exoplanet", else "Normal stellar variability".
5. Aggressive `del` + `gc.collect()` after each star — required to survive
   thousands of downloads without OOM.

## Training (`train.py`)

- Optimizer: `AdamW`, lr 5e-5 by default.
- Loss: GPT-2 next-token cross-entropy over the caption portion only.
- Checkpoints contain `model_state`, `optimizer_state`, epoch counter, full
  loss history, and the resolved `Config` — enough to fully reproduce or
  resume.

## Design choices & rationale

| Decision | Why |
|---|---|
| 1-D CNN (not Transformer) for the encoder | Cheap, sample-efficient, and matches transit-shape inductive bias. |
| Single visual token | Simplest cross-modal bridge; sufficient because per-chunk caption is short (~40 tokens). |
| Synthetic captions from a flux threshold | Removes the need for human labels at this stage; later you can swap in catalog labels (e.g. TOI / KOI dispositions). |
| `distilgpt2` | Small enough to train end-to-end on a single T4; swap for `gpt2-medium` or Llama-tiny when you have more VRAM. |
| Resume-from-checkpoint by default | Long runs on flaky Kaggle / Colab instances need this. |

## Extending

- **Real labels**: replace the threshold caption with disposition strings from
  the TESS Object of Interest (TOI) or Kepler Object of Interest (KOI) tables.
- **Bigger LLM**: freeze the LLM and add a small `nn.Sequential` projector
  (LLaVA-1.5 style) for better captions on a budget.
- **Multi-token visual prefix**: project to `k` tokens instead of 1 (e.g.
  `Linear(512, k*768)` then reshape) — gives the decoder finer-grained access
  to the signal.
