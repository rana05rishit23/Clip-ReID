# DG-ReID: Complete Implemented Architecture Reference

> This document describes **exactly what is implemented** in the codebase — every module, every tensor shape, every data flow, every loss term. Nothing is theoretical; everything below maps to actual code.

---

## 1. System-Level Architecture

```mermaid
graph TB
    subgraph INPUT
        IMG["Input Image<br/>[B, 3, 256, 128]"]
    end

    subgraph BACKBONE ["CLIPBackbone (backbone.py)"]
        CONV["conv1: Conv2d(3, 768, 16, 16)<br/>→ [B, 768, 16, 8]"]
        RESHAPE["reshape + permute<br/>→ [B, 128, 768]"]
        CLS_E["Prepend class_embedding<br/>→ [B, 129, 768]"]
        POS["+ positional_embedding<br/>→ [B, 129, 768]"]
        LN_PRE["ln_pre (LayerNorm)<br/>→ [B, 129, 768]"]
        TRANSFORMER["ViT Transformer<br/>12 ResBlocks<br/>(10 frozen + 2 trainable)<br/>→ [B, 129, 768]"]
        SPLIT["Split CLS vs Patches"]
        CLS_OUT["CLS Token<br/>[B, 768]"]
        PATCH_OUT["Patch Tokens<br/>[B, 128, 768]"]
        LN_POST["ln_post (LayerNorm)<br/>→ [B, 768]"]
    end

    subgraph HEADS ["Downstream Heads"]
        PROJ["proj: Linear(768→512)<br/>→ [B, 512]"]
        BN["BNNeck: BatchNorm1d(512)<br/>→ [B, 512]"]
        ID_CLS["classifier: Linear(512→N_cls)<br/>→ [B, N_cls]"]

        GAT["PartVisibilityGAT<br/>(part_gat.py)"]
        GRL["VisualDomainClassifier<br/>(grl.py)"]
        DP["MultiGranularDomainPrompts<br/>(domain_prompts.py)"]
        VIS["VisCoMA<br/>(viscoma.py)"]
    end

    IMG --> CONV --> RESHAPE --> CLS_E --> POS --> LN_PRE --> TRANSFORMER --> SPLIT
    SPLIT --> CLS_OUT
    SPLIT --> PATCH_OUT
    CLS_OUT --> LN_POST --> PROJ --> BN --> ID_CLS
    CLS_OUT --> GRL
    PATCH_OUT --> GAT
    GAT -->|vis_scores| VIS
    DP -->|domain_tokens| VIS
```

---

## 2. Module-by-Module Specification

### 2.1 CLIPBackbone — [backbone.py](file:///Users/kapishverma/.gemini/antigravity/scratch/dg-reid/models/backbone.py)

**Base Model:** OpenAI CLIP ViT-B/16 (loaded via `clip.load("ViT-B/16")`)

| Component | Status | Parameters |
|-----------|--------|------------|
| `visual.conv1` (patch embedding) | ❄️ Frozen | 590K |
| `visual.class_embedding` | ❄️ Frozen | 768 |
| `visual.positional_embedding` | ❄️ Frozen | 151K (197 × 768) |
| `visual.ln_pre` | ❄️ Frozen | 1.5K |
| `visual.transformer.resblocks[0:10]` | ❄️ Frozen | ~56M |
| `visual.transformer.resblocks[10:12]` | 🔥 Trainable | ~14M |
| `visual.ln_post` | ❄️ Frozen | 1.5K |
| `transformer` (text encoder) | ❄️ Frozen | ~37M |
| `token_embedding` | ❄️ Frozen | ~25M |
| `proj` (new, Linear 768→512) | 🔥 Trainable | 393K |

**`encode_image(images)` Data Flow:**

```
Input: images [B, 3, 256, 128]
  │
  ├─ conv1(images)                           → [B, 768, 16, 8]
  ├─ reshape + permute                       → [B, 128, 768]
  ├─ cat(class_embedding, patches)           → [B, 129, 768]
  ├─ + positional_embedding[:129, :]         → [B, 129, 768]
  ├─ ln_pre                                  → [B, 129, 768]
  ├─ permute (NLD → LND)                    → [129, B, 768]
  ├─ transformer (12 ResBlocks)              → [129, B, 768]
  ├─ permute (LND → NLD)                    → [B, 129, 768]
  ├─ cls_token = x[:, 0, :]                 → [B, 768]
  ├─ patch_tokens = x[:, 1:, :]             → [B, 128, 768]
  └─ cls_token = ln_post(cls_token)          → [B, 768]

Output: (cls_token [B, 768], patch_tokens [B, 128, 768])
```

> [!NOTE]
> With input 256×128 and patch_size=16, the spatial grid is **16 rows × 8 cols = 128 patches**, NOT 196 (which would be 14×14 for 224×224 input). The positional embedding is sliced to `[:129]` to accommodate this.

**`encode_text(text_tokens)` Data Flow:**
```
Input: text_tokens [B, 77]   (CLIP tokenizer output)
  └─ clip_model.encode_text  → [B, 512]     (frozen, no gradients)
```

---

### 2.2 MultiGranularDomainPrompts — [domain_prompts.py](file:///Users/kapishverma/.gemini/antigravity/scratch/dg-reid/models/domain_prompts.py)

**Purpose:** $K=4$ learnable tokens in the 512-d text embedding space, each capturing a different axis of domain shift.

| Parameter | Shape | Init | Trainable |
|-----------|-------|------|-----------|
| `domain_tokens` | `[4, 512]` | `randn()` | 🔥 Yes |

**Total Parameters:** 2,048

**Methods:**

| Method | Input | Output | Description |
|--------|-------|--------|-------------|
| `forward()` | — | `[4, 512]` | Returns all K domain tokens |
| `get_orthogonality_loss()` | — | scalar | $\|\|G^TG - I\|\|_F$ where $G$ is row-normalized |
| `compose_prompts(base, domain)` | base `[B,L,D]`, domain `[K,D]` | `[B, K+L, D]` | Prepends domain tokens to base prompt |

**Orthogonality Loss Math:**
$$\mathcal{L}_{ortho} = \left\| \hat{D}^T \hat{D} - I_K \right\|_F \quad \text{where} \quad \hat{D}_k = \frac{D_k}{\|D_k\|_2}$$

---

### 2.3 VisualDomainClassifier + GRL — [grl.py](file:///Users/kapishverma/.gemini/antigravity/scratch/dg-reid/models/grl.py)

**Purpose:** Forces the ViT to produce domain-invariant CLS features by reversing gradients from a domain classifier.

```mermaid
graph LR
    CLS["CLS Token<br/>[B, 768]"] --> GRL["GradientReversalFunction<br/>Forward: identity<br/>Backward: × (−α)"]
    GRL --> L1["Linear(768→384)"]
    L1 --> BN["BatchNorm1d(384)"]
    BN --> RELU["ReLU"]
    RELU --> L2["Linear(384→N_domains)"]
    L2 --> OUT["domain_logits<br/>[B, N_domains]"]
```

| Layer | Parameters | Trainable |
|-------|-----------|-----------|
| `Linear(768, 384)` | 295K | 🔥 Yes |
| `BatchNorm1d(384)` | 768 | 🔥 Yes |
| `Linear(384, N_domains)` | 770 (for 2 domains) | 🔥 Yes |
| **Total** | **~297K** | |

**GRL Gradient Behavior:**
- **Forward pass:** $f(x) = x$ (identity — passes CLS token through unchanged)
- **Backward pass:** $\frac{\partial \mathcal{L}}{\partial x} = -\alpha \cdot \frac{\partial \mathcal{L}}{\partial f}$ (negates & scales gradients)

**α Warmup Schedule (Stage 3):**
$$\alpha(e) = \min\left(1.0,\; \frac{e - e_{stage3\_start}}{e_{warmup}}\right) \times \alpha_{max}$$

where $e_{stage3\_start} = 30$, $e_{warmup} = 10$, $\alpha_{max} = 1.0$

---

### 2.4 PartVisibilityGAT (with Reconstruction) — [part_gat.py](file:///Users/kapishverma/.gemini/antigravity/scratch/dg-reid/models/part_gat.py)

**Purpose:** Segments the person into 3 body parts from ViT patches, applies graph attention to model inter-part relationships, predicts per-part visibility for occlusion handling, and reconstructs heavily occluded parts.

**Step 1 — Fixed Spatial Partition:**

For 256×128 input with 16×16 patches → 16 rows × 8 cols = 128 patches (row-major order):

```
┌─────────────────────┐
│  Rows 0-4:  HEAD    │  patches[:, 0:70, :]   → mean → [B, 768]
│  (5 rows × 8 cols   │
│   = 40 patches)     │  ← NOTE: code uses 0:70 which is 
├─────────────────────┤     rows 0-8 (9 rows). See note below.
│  Rows 5-9:  TORSO   │  patches[:, 70:140, :] → mean → [B, 768]
│  (5 rows × 8 cols   │
│   = 40 patches)     │
├─────────────────────┤
│  Rows 10-15: LEGS   │  patches[:, 140:, :]   → mean → [B, 768]
│  (6 rows × 8 cols   │
│   = 48 patches)     │
└─────────────────────┘

Stacked → parts: [B, 3, 768]
```

> [!IMPORTANT]
> The partition indices `0:70`, `70:140`, `140:` in the code were written assuming 196 patches (14×14 from 224×224 input). With our actual 256×128 input producing 128 patches, the Colab notebook version uses a dynamic `N // 3` partition which correctly adapts to any patch count.

**Step 2 — Graph Attention:**

```
parts [B, 3, 768]
  ├─ Q = q_proj(parts)    [B, 3, 768]
  ├─ K = k_proj(parts)    [B, 3, 768]
  ├─ V = v_proj(parts)    [B, 3, 768]
  │
  ├─ attn = softmax(Q·Kᵀ / √768)    [B, 3, 3]
  └─ refined = attn · V               [B, 3, 768]
```

The 3×3 attention matrix captures inter-part relationships:
- If head is occluded, torso/legs attend more to each other
- Each part's refined representation incorporates context from other parts

**Step 3 — Visibility Prediction:**

```
refined [B, 3, 768]
  ├─ Linear(768, 384)     [B, 3, 384]
  ├─ ReLU                 [B, 3, 384]
  ├─ Linear(384, 1)       [B, 3, 1]
  └─ Sigmoid              [B, 3, 1]    ← vis_scores ∈ [0, 1]
```

**Step 4 — Occlusion Reconstruction:**
If a part is heavily occluded ($V_i < 0.4$), we try to reconstruct it using the refined graph message. Otherwise, we trust the original feature.
```
refined [B, 3, 768]
  ├─ recon_gate: Linear(768, 1) → Sigmoid → gate [B, 3, 1]
```
$$\text{occ\_mask}_i = \mathbb{1}[V_i < 0.4]$$
$$\text{recon\_weight}_i = \text{gate}_i \times \text{occ\_mask}_i$$
$$\text{reconstructed}_i = \text{recon\_weight}_i \cdot \text{refined}_i + (1 - \text{recon\_weight}_i) \cdot \text{parts}_i$$


**Step 5 — Visibility Reweighting:**
$$\text{reweighted}_{i} = \text{reconstructed}_{i} \times V_i \quad \forall i \in \{\text{head, torso, legs}\}$$

| Layer | Parameters |
|-------|-----------|
| `q_proj: Linear(768, 768)` | 590K |
| `k_proj: Linear(768, 768)` | 590K |
| `v_proj: Linear(768, 768)` | 590K |
| `vis: Linear(768, 384)` | 295K |
| `vis: Linear(384, 1)` | 385 |
| `recon_gate: Linear(768, 1)` | 769 |
| **Total** | **~2.07M** |

---

### 2.5 VisCoMA — [viscoma.py](file:///Users/kapishverma/.gemini/antigravity/scratch/dg-reid/models/viscoma.py)

**Purpose:** Modulates the text embedding based on which body parts are visible. When a part is occluded ($V_i \approx 0$), that part's text token is suppressed.

```mermaid
graph LR
    VIS["vis_scores<br/>[B, 3, 1]"] --> GATE["Element-wise ×"]
    PT["part_tokens<br/>(learnable)<br/>[3, 512]"] --> EXPAND["unsqueeze(0)<br/>[1, 3, 512]"]
    EXPAND --> GATE
    GATE --> SUM["sum(dim=1)<br/>[B, 512]"]
    BASE["base_text_features<br/>[B, 512]"] --> ADD["+"]
    SUM --> ADD
    ADD --> OUT["conditioned_text<br/>[B, 512]"]
```

**Math:**
$$T_{vis}(\mathbf{v}) = T_{base} + \sum_{i=1}^{3} V_i \cdot \mathbf{p}_i$$

| Parameter | Shape | Description |
|-----------|-------|-------------|
| `part_tokens` | `[3, 512]` | Head/Torso/Legs text tokens |
| **Total** | **1,536** | |

---

### 2.6 DGReIDModel Assembly — [dg_reid_model.py](file:///Users/kapishverma/.gemini/antigravity/scratch/dg-reid/models/dg_reid_model.py)

**BNNeck:**
```
cls_proj [B, 512] → BatchNorm1d(512) → bn_features [B, 512]
```
- Weight init: Normal(1.0, 0.02), bias frozen at 0
- Decouples feature norm from direction for ID classification

**Complete `forward()` Data Flow:**

```
Input: images [B, 3, 256, 128]
       text_tokens [B, 77] (optional)
       grl_alpha: float

  ┌─────────────────────────────────────────────────────────────┐
  │ 1. IMAGE ENCODING                                          │
  │    cls_token, patch_tokens = backbone.encode_image(images)  │
  │    cls_token:    [B, 768]                                   │
  │    patch_tokens: [B, 128, 768]                              │
  └──────────────────┬──────────────────────────────────────────┘
                     │
  ┌──────────────────▼──────────────────────────────────────────┐
  │ 2. PART-LEVEL GRAPH ATTENTION                               │
  │    part_features, vis_scores = part_gat(patch_tokens)       │
  │    part_features: [B, 3, 768]   (reweighted by visibility)  │
  │    vis_scores:    [B, 3, 1]     (per-part visibility 0→1)   │
  └──────────────────┬──────────────────────────────────────────┘
                     │
  ┌──────────────────▼──────────────────────────────────────────┐
  │ 3. DOMAIN ADVERSARIAL CLASSIFICATION                        │
  │    domain_logits = domain_classifier(cls_token, alpha)      │
  │    domain_logits: [B, N_domains]                            │
  │    (gradient reversal applied inside)                       │
  └──────────────────┬──────────────────────────────────────────┘
                     │
  ┌──────────────────▼──────────────────────────────────────────┐
  │ 4. IDENTITY HEAD                                            │
  │    cls_proj    = proj(cls_token)       → [B, 512]           │
  │    bn_features = bn_neck(cls_proj)     → [B, 512]           │
  │    id_logits   = classifier(bn_feat)   → [B, N_classes]     │
  └──────────────────┬──────────────────────────────────────────┘
                     │
  ┌──────────────────▼──────────────────────────────────────────┐
  │ 5. VisCoMA TEXT CONDITIONING (if text_tokens provided)      │
  │    base_text     = backbone.encode_text(text_tokens) [B,512]│
  │    viscoma_text  = viscoma(vis_scores, base_text)    [B,512]│
  └─────────────────────────────────────────────────────────────┘

Output Dict:
  'cls_features'        → [B, 512]
  'patch_tokens'        → [B, 128, 768]
  'part_features'       → [B, 3, 768]
  'vis_scores'          → [B, 3, 1]
  'domain_logits'       → [B, N_domains]
  'id_logits'           → [B, N_classes]
  'domain_tokens'       → [K, 512]
  'ortho_loss'          → scalar
  'viscoma_text_features' → [B, 512] (when text provided)
  'text_features'       → [B, 512] (when text provided)
```

**Inference-only `extract_features_and_parts()`:**
```
images [B, 3, 256, 128]
  → encode_image → cls [B,768], patches [B,128,768]
  → proj(cls)    → [B, 512]
  → bn_neck      → bn_feat [B, 512]
  → part_gat(patches) → part_feat [B,3,768], vis [B,3,1]

Returns: (bn_feat, part_feat, vis_scores)
```

---

## 3. Parameter Budget

| Module | Parameters | Trainable | % of Total |
|--------|-----------|-----------|------------|
| CLIP ViT (frozen blocks 0-9) | ~56.7M | 0 | — |
| CLIP ViT (trainable blocks 10-11) | ~14.2M | 14.2M | 78.2% |
| CLIP Text Encoder (frozen) | ~37.8M | 0 | — |
| `proj` (768→512) | 393K | 393K | 2.2% |
| `bn_neck` | 1K | 512 | <0.1% |
| `classifier` (512→N_cls) | 384K* | 384K | 2.1% |
| `domain_prompts` (4×512) | 2K | 2K | <0.1% |
| `domain_classifier` | 297K | 297K | 1.6% |
| `part_gat` | 2.07M | 2.07M | 11.4% |
| `viscoma` (3×512) | 1.5K | 1.5K | <0.1% |
| **Total** | **~151M** | **~18.2M** | **12.0%** |

*\*For 751 classes (Market-1501). Changes with multi-dataset training.*

---

## 4. Loss Functions

### 4.1 Loss Components

```mermaid
graph TD
    subgraph "Identity Losses"
        L_ID["L_id: CrossEntropyLabelSmooth<br/>id_logits vs pids<br/>ε = 0.1"]
        L_TRI["L_tri: TripletLoss<br/>Hard mining on cls_features<br/>margin = 0.3"]
    end

    subgraph "Domain Losses"
        L_ADV["L_adv: CrossEntropy<br/>domain_logits vs domain_labels<br/>(Stage 3 only)"]
        L_ORTHO["L_ortho: Frobenius norm<br/>||G^TG - I||_F"]
    end

    subgraph "Alignment Losses"
        L_APN["L_apn: DistanceWeightedAPN<br/>Running image stats EMA<br/>margin=0.3, τ=0.1"]
    end
```

### 4.2 Identity Loss — Label-Smoothed Cross Entropy

$$\mathcal{L}_{id} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{c=1}^{C} \tilde{y}_{ic} \log p_{ic}$$

where $\tilde{y}_{ic} = (1-\varepsilon) \cdot \mathbb{1}[c = y_i] + \frac{\varepsilon}{C}$, $\varepsilon = 0.1$

### 4.3 Hard-Mining Triplet Loss

$$\mathcal{L}_{tri} = \frac{1}{B} \sum_{i=1}^{B} \max(0,\; d_{ap}^{(i)} - d_{an}^{(i)} + m)$$

where:
- $d_{ap}^{(i)} = \max_{j: y_j = y_i} \|f_i - f_j\|_2$ (hardest positive)
- $d_{an}^{(i)} = \min_{j: y_j \neq y_i} \|f_i - f_j\|_2$ (hardest negative)
- $m = 0.3$

### 4.4 Distance-Weighted APN Loss

**Running Statistics (EMA Buffers):**
- `running_mu[d]` ← $(1-\gamma)\mu_{old} + \gamma \cdot \mathbb{E}[\text{patches}_d]$ per domain $d$
- `running_std[d]` ← $(1-\gamma)\sigma_{old} + \gamma \cdot \text{Std}[\text{patches}_d]$ per domain $d$
- $\gamma = 0.1$ (momentum)

**Style Distance:**
$$d_{style}(x, d) = \|\mu_x - \hat{\mu}_d\|_2 + \|\sigma_x - \hat{\sigma}_d\|_2$$

**Weighted Loss:**
$$\mathcal{L}_{apn} = \frac{1}{B}\sum_{i=1}^{B} e^{-d_{style}(x_i, d_i)/\tau} \cdot \max(0,\; s_{neg}^{(i)} - s_{pos}^{(i)} + m)$$

where $s = \cos(f_{img}, f_{text})$, $\tau = 0.1$, $m = 0.3$

### 4.5 Total Loss (Colab implementation)

$$\boxed{\mathcal{L}_{total} = \lambda_{id}\mathcal{L}_{id} + \lambda_{tri}\mathcal{L}_{tri} + \lambda_{adv}\mathcal{L}_{adv} + \lambda_{ort}\mathcal{L}_{ortho}}$$

| Weight | Symbol | Default | Active |
|--------|--------|---------|--------|
| `lambda_id` | $\lambda_{id}$ | 1.0 | All stages |
| `lambda_tri` | $\lambda_{tri}$ | 1.0 | All stages |
| `lambda_adv` | $\lambda_{adv}$ | 0.1 | Stage 3 only |
| `lambda_ortho` | $\lambda_{ort}$ | 0.05 | All stages |

---

## 5. Three-Stage Training Protocol

```mermaid
gantt
    title Training Schedule (60 Epochs)
    dateFormat X
    axisFormat %s

    section Stage 1
    Prompt Learning Only           :s1, 0, 10

    section Stage 2
    Partial ViT Finetuning         :s2, 10, 30

    section Stage 3
    Full Pipeline + GRL            :s3, 30, 60
```

### Stage 1: Prompt Learning (Epochs 1–10)

| What | Status |
|------|--------|
| CLIP image encoder (all blocks) | ❄️ Frozen |
| CLIP text encoder | ❄️ Frozen |
| `proj`, `bn_neck`, `classifier` | 🔥 Training |
| `domain_prompts` | 🔥 Training |
| `viscoma.part_tokens` | 🔥 Training |
| `part_gat` | 🔥 Training |
| `domain_classifier` | ❄️ Not used (α=0) |
| **Active Losses** | $\mathcal{L}_{id} + \mathcal{L}_{tri} + \mathcal{L}_{ortho}$ |

### Stage 2: Partial Finetuning (Epochs 11–30)

| What | Status |
|------|--------|
| CLIP ViT blocks 0-9 | ❄️ Frozen |
| CLIP ViT blocks 10-11 | 🔥 Unfrozen |
| All heads | 🔥 Training |
| `domain_classifier` | ❄️ Not used (α=0) |
| **Active Losses** | $\mathcal{L}_{id} + \mathcal{L}_{tri} + \mathcal{L}_{ortho}$ |

### Stage 3: Full Pipeline (Epochs 31–60)

| What | Status |
|------|--------|
| Everything from Stage 2 | 🔥 Training |
| `domain_classifier` | 🔥 Active with GRL |
| GRL α | Warmup: 0→1 over epochs 31-40 |
| **Active Losses** | $\mathcal{L}_{id} + \mathcal{L}_{tri} + \mathcal{L}_{adv} + \mathcal{L}_{ortho}$ |

---

## 6. Data Pipeline

### 6.1 Training Transforms

```
Image (PIL, any size)
  → Resize(256, 128, BICUBIC)
  → RandomHorizontalFlip(p=0.5)
  → Pad(10)
  → RandomCrop(256, 128)
  → ToTensor          → [3, 256, 128] float32 ∈ [0, 1]
  → Normalize(CLIP μ/σ)  → centered for CLIP
  → RandomErasing(p=0.5, scale=0.02~0.4)  ← synthetic occlusion
```

### 6.2 PK Sampling

- **P** = 16 identities per batch
- **K** = 4 images per identity
- **Batch size** = P × K = 64
- Multi-domain: identities from all source datasets are mixed

### 6.3 Datasets

| Dataset | Split | Images | IDs | Cameras | Domain ID |
|---------|-------|--------|-----|---------|-----------|
| Market-1501 | train | 12,936 | 751 | 6 | 0 |
| Market-1501 | query | 3,368 | 750 | 6 | 0 |
| Market-1501 | gallery | 19,732 | 750 | 6 | 0 |
| MSMT17 | train | 32,621 | 1,041 | 15 | 1 |
| MSMT17 | query | 11,659 | 3,060 | 15 | 1 |
| MSMT17 | gallery | 82,161 | 3,060 | 15 | 1 |
| Occ-Duke | query | 2,210 | 519 | 8 | 2 |
| Occ-Duke | gallery | 17,661 | 1,110 | 8 | 2 |

---

## 7. Inference & Evaluation Pipeline

### 7.1 Feature Extraction (per image)

```
Image [3, 256, 128]
  │
  ├─ encode_image → cls [768], patches [128, 768]
  ├─ proj(cls)    → global_feat [512]
  ├─ bn_neck      → bn_feat [512]
  ├─ part_gat(patches) → part_feat [3, 768], vis [3, 1]
  │
  ├─ local_feat = proj(part_feat.sum(dim=0))  → [512]
  │
  ├─ g = normalize(bn_feat)     → [512]
  ├─ l = normalize(local_feat)  → [512]
  └─ final = normalize(g + l)   → [512]    ← USED FOR MATCHING
```

### 7.2 Matching

$$d(q, g) = 1 - \cos(f_q, f_g) = 1 - f_q^T f_g$$

(Since features are L2-normalized, this equals cosine distance.)

### 7.3 Metrics

- **mAP**: Mean Average Precision across all queries
- **CMC Rank-K**: Probability of correct match in top-K gallery results
- **Same-camera exclusion**: Query-gallery pairs with same (pid, camid) are excluded

---

## 8. Test-Time Domain Token Adaptation (TT-DTA)

**Optimized at test time:** Only `domain_tokens` [4, 512] = **2,048 parameters**

**Objective:**

$$\min_{\{D_k\}} \underbrace{\mathcal{L}_{ent}}_{\text{entropy}} + \lambda_1 \underbrace{\mathcal{L}_{div}}_{\text{diversity}} + \lambda_2 \underbrace{\mathcal{L}_{ortho}}_{\text{orthogonality}}$$

- $\mathcal{L}_{ent}$: Entropy of soft domain assignments (encourage sharp assignments)
- $\mathcal{L}_{div}$: Variance from uniform (prevent collapse to single token)
- $\mathcal{L}_{ortho}$: Frobenius norm (preserve orthogonality)

**Protocol:** 50 SGD steps, lr=1e-3, batch=256 sampled from gallery. ~5 seconds on any GPU.
