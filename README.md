# SAGE: Synergistic Adaptive Gating of Experts for Hateful Video Detection

> **ACL 2026**
>
> ⚠️ *This repository contains references to hateful content for research purposes, which has the potential to be offensive and may disturb readers.*

---

## Overview

With the rise of short-video platforms, hate speech has evolved from static text and memes into more covert and aggressive hateful video formats. Existing multimodal detection methods suffer from a critical **feature dilution problem**: dominant benign modalities overwhelm sparse, localized hateful cues during feature fusion.

**SAGE** (Synergistic Adaptive Gating of Experts) addresses this by shifting the paradigm from blind feature mixing to **decision-level arbitration**, mimicking how humans analyze potentially hateful content — examining each modality independently and then arbitrating based on evidentiary salience.

---

## The Feature Dilution Problem

Consider a video where hateful content is expressed *only* through text, while the video frames show ordinary activity and the audio is acoustically neutral. Standard multimodal fusion indiscriminately blends these signals, allowing the benign visual and audio cues to dilute the hateful textual evidence — causing misclassification.

SAGE resolves this by treating each modality as an independent expert witness, and convening an instance-level tribunal to dynamically arbitrate the final verdict.

---

## Framework

SAGE operates in three stages:

### 1. Profile Representation & Expert Initialization
Three decoupled experts independently extract modality-specific representations:
- **Linguistic Expert** — processes video title, description, and ASR transcripts via RoBERTa
- **Acoustic Expert** — captures paralinguistic cues (tone, pitch, volume) via MFCC features
- **Visual Expert** — models appearances, actions, and scenes via VideoMAE

All experts are projected into a shared semantic space via modality-specific linear layers.

### 2. Global Expert Deliberation
Experts refine their representations iteratively through:
- **Intra-Modal Self-Refinement** — Multi-Head Self-Attention filters noise within each modality
- **Global Semantic Horizon** — a panoramic view synthesizing all modality representations
- **Profile-Anchored Context Inquiry** — Multi-Head Cross-Attention lets each expert selectively query the global horizon, enriching its representation without losing its identity

### 3. Instance-Level Expert Tribunal & Decision
Rather than static concatenation, a tribunal network:
- Collects independent "votes" (logit predictions) from each expert
- Computes instance-specific arbitration weights via a gating network
- Applies **Top-K selection** to suppress noisy or uninformative modalities
- Aggregates weighted expert logits into the final prediction

This enables dynamic dominance — e.g., if the acoustic expert detects racial slurs with high confidence, the tribunal can assign it a weight near 1.0, overriding benign visual context.

---

## Results

### Binary Classification

| Type | Model | HateMM Acc | HateMM M-F1 | MHClip-YT Acc | MHClip-YT M-F1 | MHClip-BB Acc | MHClip-BB M-F1 |
|------|-------|-----------|------------|--------------|---------------|--------------|---------------|
| Unimodal | mBERT | 76.04% | 72.16% | 69.05% | 49.82% | 69.75% | 58.26% |
| Unimodal | ViViT | 75.58% | 72.16% | 68.13% | 56.39% | 69.14% | 44.44% |
| Multimodal | HateMM | 80.65% | 79.85% | 71.88% | 62.81% | 71.60% | 66.35% |
| Multimodal | MoRE | 81.10% | 80.04% | 74.00% | 66.62% | 75.00% | 69.94% |
| MLLM | GPT-4V | 73.27% | 73.23% | 75.18% | 73.00% | 69.14% | 68.66% |
| **Ours** | **SAGE** | **87.10%** | **86.28%** | **83.75%** | **79.62%** | **79.01%** | **74.84%** |

SAGE achieves accuracy gains of **6.64% to 21.23%** and macro-F1 gains of **6.98% to 28.01%** over state-of-the-art baselines.

### Efficiency

Despite a larger parameter count from specialized experts, SAGE incurs only **~0.57ms** per-sample inference overhead — competitive with multimodal baselines and dramatically faster than MLLM-based approaches (GPT-4V: 7654ms).

---

## Ablation Study

| Variant | HateMM Acc | HateMM M-F1 |
|---------|-----------|------------|
| w/o Linguistic Expert | 78.34% | 77.02% |
| w/o Acoustic Expert | 85.71% | 85.10% |
| w/o Visual Expert | 82.95% | 81.82% |
| w/o Semantic Alignment | 82.03% | 80.84% |
| w/o Global Expert Deliberation | 83.87% | 83.51% |
| w/o Tribunal Network | 84.33% | 83.34% |
| **SAGE (full)** | **87.10%** | **86.28%** |

Removing any component consistently degrades performance. The tribunal network and semantic alignment are especially critical.

---

## Datasets

| Dataset | Language | Hateful | Offensive | Normal | Total |
|---------|----------|---------|-----------|--------|-------|
| HateMM | English | 428 | — | 652 | 1,080 |
| MHClip-YouTube | English | 67 | 190 | 573 | 830 |
| MHClip-BiliBili | Chinese | 100 | 168 | 571 | 839 |

- **HateMM**: Videos from BitChute, labeled Hate or Non-Hate, with temporal hate snippet annotations
- **MultiHateClip (MHClip)**: Multilingual dataset with fine-grained Hateful/Offensive/Normal labels from YouTube and BiliBili

---

## Implementation Details

- **Text encoder**: RoBERTa (`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`), max length 128, feature dim 768
- **Audio features**: MFCC (128-dim), FFT window 400, hop length 160, 128 Mel filter banks
- **Video encoder**: VideoMAE (`MCG-NJU/videomae-base`), 16 uniformly sampled frames, feature dim 768
- **ASR**: OpenAI Whisper Turbo for transcript extraction
- **Optimizer**: AdamW, lr=1e-4, weight decay=5e-5, batch size=16
- **LR schedule**: Linear warmup + cosine decay
- **Hardware**: 4× NVIDIA RTX A6000 (48GB) on Ubuntu 24.04 LTS

Optimal hyperparameters: **L=2** deliberation layers, **K=2** top experts selected.

---

## Training Objective

The total loss combines three terms:

$$\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N}\left[\mathcal{L}^{(i)}_\text{arb} + \lambda_\text{exp}\mathcal{L}^{(i)}_\text{exp} + \lambda_\text{fair}\mathcal{L}^{(i)}_\text{fair}\right]$$

- **Arbitration loss** $\mathcal{L}_\text{arb}$: Cross-entropy on the final tribunal prediction
- **Expert supervision loss** $\mathcal{L}_\text{exp}$: Cross-entropy on each expert's independent prediction, preventing free-riding
- **Fairness regularization** $\mathcal{L}_\text{fair}$: Load-balancing penalty to prevent modal collapse

---

## Ethical Considerations

This research aims to mitigate the spread of hateful videos and reduce societal harm. We note:

- **Data privacy**: We use established public benchmarks (HateMM, MHClip) solely for academic research, in strict accordance with their data usage licenses.
- **Algorithmic fairness**: Multimodal models risk learning spurious correlations between toxicity and specific demographics (e.g., dialects, skin tones). We advocate using SAGE as a **triage tool to assist — not replace — human moderators**.
- **Researcher wellbeing**: Regular psychological counseling is provided for researchers involved in qualitative analysis of hateful content.

---

## Citation



---

## License

This project is for academic research purposes only. Please refer to the respective dataset licenses for HateMM and MultiHateClip before use.
