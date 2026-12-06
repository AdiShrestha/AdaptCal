# AdaptCal protocol: data, corruption, models, training and calibration

Version 0.7 (6 December 2026). Methods document for the code in this repository. Every rule below is fixed before any
model is evaluated on held-out test images. A rule may change only through a dated entry in the change log at the end,
made before that point.

---

## 1. Tasks

Seven MedMNIST+ multiclass tasks, each using its **official label set** (class indices 0..K−1 as published):

| Task id | MedMNIST+ dataset | Modality | Channels | K |
|---|---|---|---|---|
| `path` | PathMNIST | colorectal histology (H&E) | RGB | 9 |
| `derma` | DermaMNIST, leakage-corrected partitions (10,015 published images in lesion-disjoint partitions, with labels checked against the publisher metadata) | dermatoscopy | RGB | 7 |
| `blood` | BloodMNIST | peripheral blood smear | RGB | 8 |
| `retina` | RetinaMNIST | colour fundus (diabetic-retinopathy grade 0–4, treated as nominal) | RGB | 5 |
| `oct` | OCTMNIST | retinal OCT | grey | 4 |
| `tissue` | TissueMNIST | kidney-cortex microscopy | grey | 8 |
| `organa` | OrganAMNIST | abdominal CT, axial | grey | 11 |

The manifest records the release counts, label names, licences and checksums (§7.3). The original releases use the
`medmnist` package `INFO` metadata. Corrected DermaMNIST uses Zenodo version 1.1 (record 12739457), with the class
indices verified against its publisher metadata (§2). The NPZ images are licensed CC BY-NC 4.0 and the CSV CC BY 4.0. Labels are stored
as int64 class indices.

## 2. Partitions and subset selection

Notation: for task *d*, official split *s* ∈ {train, val, test}, *i* = 0-based index into the official arrays of that
split, *y_i* its label.

**Hash order.** `h(tag, d, i) = sha256("adaptcal|{tag}|{d}|{i}")` as a lowercase hex string, where *d* is the MedMNIST
flag name (for example `bloodmnist`). Sorting by *h* gives a fixed pseudo-random order that does not depend on any
library's random generator.

**Stratified quota** `quota(N, n_0..n_{K−1})` for a target total *N* over classes with eligible counts *n_k*
(*n* = Σ *n_k*):
1. If *N* ≥ *n*, take everything.
2. Otherwise *q_k* = ⌊*N n_k / n*⌋, raised to 1 for every class with *n_k* ≥ 1 and capped at *n_k*.
3. If Σ *q_k* < *N*, add one at a time to the class with the largest fractional remainder *N n_k / n − ⌊N n_k / n⌋*
   among classes with *q_k* < *n_k* (ties: lower class index).
4. If Σ *q_k* > *N*, remove one at a time from the class with the smallest fractional remainder among classes with
   *q_k* > 1 (ties: higher class index).

Within each class, take the first *q_k* images in hash order.

| Allocation | Source | Tag | Size | Notes |
|---|---|---|---|---|
| training | official train | `fit` | min(1,999, \|train\|) | every class present |
| model selection | official val | `sel` | min(1,000, \|val\|) | every class present |
| exploratory preview, half A (§17) | official test (eligible, §6) | `test` | N_A = min(300, ⌊\|eligible\| / 2⌋) | first q^A_k per class in hash order; every class present |
| **main evaluation, half B** | official test (eligible) | `test` | N_B = min(500, \|eligible\| − N_A) | q^B = quota(N_B, n_k − q^A_k) over the eligible images left after half A; the next q^B_k per class in hash order, disjoint from A; every class present |
| engineering rehearsal (BloodMNIST only) | official train minus the training allocation and minus duplicate-excluded images | `s0fit`, `s0sel`, `s0test` | 1,999 / 500 / 300 | drawn in that order, mutually disjoint |

If any class has fewer than two eligible test images, or any allocation would miss a class, the build stops with an
error instead of silently changing the protocol.

For DermaMNIST, "official" splits are the partitions of the leakage-corrected release (train 8,215 / val 573 /
test 1,227), and *d* = `dermamnist_corrected` in every hash key. The corruption definitions come from the
`dermamnist` MedMNIST-C registry. The publisher generated the corrected 224 px archive by resizing source JPEGs
with bicubic interpolation. Before resampling to 64 px, check the corrected NPZ and its `DermaMNIST-C.csv` against
their pinned byte sizes and digests. Verify archive members, shapes and dtypes, exactly 10,015 unique image IDs,
nonempty image and lesion IDs, lesion-disjoint splits and elementwise label agreement in publisher CSV order within
each split. The publisher mapping is akiec, bcc, bkl, df, mel, nv and vasc in class-index order. The checks establish
integrity and ordered label agreement within that release. Cross-release pixel identity was assessed separately and
yielded zero exact matches at 224 px. The CSV is used for verification only.
[Pinned creation notebook](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets/blob/ac655ac5a5b93264c57d69d6d520778d915bfc89/DermaMNIST/DermaMNIST_Analysis/CreateNPZfromCSV.ipynb).

**Image identifiers.** `image_uid = "{official_split}-{i:06d}"` (for example `train-000123`). All six versions of a
test image (§4) share their base image's identifier.

## 3. Rendering

Every image, clean or corrupted and from any split, goes through one resampler:

```python
PIL.Image.fromarray(img_uint8).resize((64, 64), resample=PIL.Image.Resampling.BOX)  # area averaging
```

Source images are the official 224×224 releases. Grey images are 2-D (`mode "L"`), RGB images are H×W×3. Corrupted
images must be uint8 within [0, 255] (asserted, as in the corruption library's own reference generator); any other
output aborts the build. The 224 px files are read by streaming, keeping only the selected indices, because whole
arrays do not fit in memory.

## 4. Corruption protocol (evaluation images only)

- **Library:** the MedMNIST-C corruption API, with its dataset-specific corruption list and severity parameters,
  applied at 224×224 before resampling to 64 px.
- **Versions per test image:** severity 0 (clean, corruption `none`) and severities 1–5.
- **Balanced rotation:** within each evaluation allocation, rank base images by `h("rot", d, i)` to get *j* = 0, 1, ….
  Severity *k* ∈ {1..5} of base image *j* uses corruption `C_d[(j + k − 1) mod |C_d|]`, where `C_d` is the task's
  ordered corruption list. Each (corruption, severity) cell then holds about *n*/|C_d| images, and each image sees five
  different corruptions whenever |C_d| ≥ 5.
- **Per-call seed:** `s = int.from_bytes(sha256(f"{d}|{i}|{corruption}|{k}").digest()[:4], "little")`, applied before
  **every** corruption call to every random source the API uses: `numpy.random.seed(s)`, `random.seed(s)`,
  `torch.manual_seed(s)`, and the corruption object's own generator, `corruptor.rng = numpy.random.default_rng(s)`.
- **Calling convention** (identical to the API's reference generator): each 224 px image is converted with PIL
  `convert('RGB')` (grey replicated to three channels), then corrupted with `corruptor.apply(img, k − 1)`. **The API
  indexes severities 0–4**, so protocol severity *k* = 1..5 maps to API index *k* − 1. Outputs of grey tasks (OCTMNIST,
  TissueMNIST, OrganAMNIST) are converted back with PIL `convert('L')`, an exact inverse for unmodified grey pixels,
  and then rendered (§3).
- Corrupted images are **never** used for training, tuning, early stopping, temperature fitting or model selection.
- **Fidelity check:** for RetinaMNIST and one other small task, compare API output statistics with the officially
  released corrupted test sets: the same corruption set and API version (the release publishes no parameter tables;
  the parameters used are recorded in the manifest), and a per-corruption mean absolute difference from clean within
  ±10 % of the reference.

Corruption lists per task are copied verbatim from the API into the manifest. The API (`medmnistc` 0.1.0) defines sets
for all seven tasks: 8 corruptions for TissueMNIST and 13 for OrganAMNIST, plus the published sets for the others.

**Conversion environment (part of the method).** The API is used exactly as published, never patched or reimplemented.
That fixes three properties of the environment, all recorded in the manifest:
- Its motion-blur corruption (used by PathMNIST, BloodMNIST, DermaMNIST, RetinaMNIST and OCTMNIST) calls ImageMagick
  through Wand. ImageMagick **7.1.2-36** is installed and held at that version. The blur angle is drawn from NumPy (and so
  covered by the per-call seed); the ImageMagick operation itself is a deterministic convolution, run with
  `MAGICK_THREAD_LIMIT=1`.
- The same corruption decodes images with `numpy.fromstring`, which newer NumPy releases reject, so the conversion
  environment pins NumPy **2.2.6** (the model code uses its own environment).
- Gaussian blur (TissueMNIST, OrganAMNIST) and gamma correction (OrganAMNIST) call torchvision's image functions, so
  torch and torchvision are pinned in the conversion environment and run with one thread.

**Impulse noise.** At a fixed severity, the API draws the salt-and-pepper mask from the corruption object's own
generator, which its reference generator sets once per dataset and shares across images. Here that generator is set
per call from the per-call seed, so every image receives its own reproducible mask. (The API's fixed internal seed
applies only to its augmentation mode, which is not used here.)

## 5. Artefact format

One Parquet file per task and allocation set:

| Column | Type | Content |
|---|---|---|
| `image_uid` | string | §2 |
| `split` | string | `train` / `val` / `test` (the role in this artefact) |
| `label` | int64 | official class index |
| `px_r{RR}_c{CC}_k{C}` | uint8 | 64×64×{1, 3} pixels; RR, CC = 00..63, C = channel; columns ordered row-major, then channel (lexicographic order of the zero-padded names gives the same order) |

No other column is stored. In particular, corruption type and severity are **not** in the image table, so no model can
condition on them. Row order: train rows, then val rows, then test rows; ascending `image_uid` within a split; test
rows ordered by `image_uid`, then severity 0..5.

**Strata side-car** `<artefact stem>_rowmeta.csv` (UTF-8, `\n` line endings, header row): `row` (**1-based** row number
in the Parquet file), `image_uid`, `split`, `official_split`, `official_index`, `label`, `corruption`, `severity`,
`allocation`.

**Writer settings:** `pyarrow.parquet.write_table(..., compression="zstd", compression_level=9, row_group_size=1024,
use_dictionary=False, write_statistics=False)`. Tables are built directly from Arrow arrays, with no pandas metadata. The
pyarrow version is pinned and its `created_by` string recorded, so two builds produce byte-identical files.

## 6. Duplicate audit

All official images of each task are rendered to 64 px and hashed (SHA-256 of the uint8 bytes). A base image is
**ineligible for every evaluation allocation** if its clean rendering is byte-identical to any other image of the same
task in any split. Counts of excluded images are reported in the manifest.

**Near-duplicate rates** are reported per artefact, as the share of evaluation rows (all six versions) whose quantised
pixel vector also occurs among the artefact's training + model-selection rows. For positive resolution *r*, quantise
each pixel *x* in column *j* as `round(x / (IQR_j * r))`, where `IQR_j` is the interquartile range over the training +
model-selection rows, with 1 substituted for a zero range. Hash the quantised rows with a fixed 64-bit column-mixing
hash. At *r* = 0, hash the exact pixel values without quantisation. Resolutions are 0, 1e-6 and 1e-3. The rate is also
reported for clean evaluation rows only.

## 7. Package outputs

### 7.1 Files
- `adaptcal_<flag>_64_s1.parquet` and `_s1_rowmeta.csv`: training, model selection, half A (× 6 versions).
- `adaptcal_<flag>_64_b.parquet` and `_b_rowmeta.csv`: training, model selection, half B (× 6 versions).
- `adaptcal_bloodmnist_64_s0.parquet` and `_s0_rowmeta.csv`: the rehearsal partition (§2).
- For DermaMNIST the flag in file names is `dermamnist_corrected`.

### 7.2 Rebuild guarantee
`python -m adaptcal_data build` followed by `python -m adaptcal_data verify` recomputes every SHA-256 from the release
inputs in the pinned environment. Verification includes the output files, both fidelity results and the complete
manifest. `build --out <first> --second-out <second>` builds one task at a time into two fresh trees, verifies the
payloads in both and compares their complete manifests. `verify --datasets <task> [...]` checks the selected task
entries and their files. Byte-identical reproduction requires the pinned conversion environment (`envs/convert.lock`)
and the same ImageMagick build.

### 7.3 `MANIFEST.json`
Inputs (URL, publisher MD5, SHA-256, bytes, including the corrected DermaMNIST NPZ, publisher CSV and aggregate verification evidence),
outputs (SHA-256, bytes, rows, columns, per-split per-class counts,
`created_by`), the environment (Python and every library version), the selection parameters, corruption lists and
parameters, the duplicate audit, fidelity-check results and the SHA-256 of the allocation table. The manifest is
byte-identical across builds; build timings go to a separate `BUILD_LOG.json`, which is not part of the record.

---

## 8. Model input pipeline (identical for every variant)

1. Rebuild uint8 images (N, 64, 64, C) from the `px_*` columns by parsing their names. Positions absent from the table
   (constant on training rows) are filled with 0, identically for training and inference rows.
2. float32 / 255, layout (N, C, 64, 64).
3. **Training augmentation only** (seeded): 4-pixel reflect padding and a random 64×64 crop. Random horizontal flip
   (p = 0.5) **only for RGB tasks** (pathology, dermatoscopy, blood, fundus). Grey tasks get crop only, which protects
   laterality: OrganAMNIST has left/right classes, and chest-like anatomy must not be mirrored.
4. Resize to 112×112 (bilinear, `antialias=False`, `align_corners=False`) for an 8×8 grid of 14-pixel patches.
5. Replicate grey to three channels. Normalise with ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225).

## 9. Backbone

DINOv2 ViT-S/14 (`facebook/dinov2-small`, `model.safetensors`, Apache-2.0, SHA-256 pinned in
`scripts/fetch_weights.py`): width 384, depth 12, 6 heads, MLP 1,536, learned layer-scale, LayerNorm ε = 1e-6, GELU, no
register tokens. A compact PyTorch module uses the same parameter names as the reference `Dinov2Model` (separate query,
key and value projections). Positional embeddings are interpolated once, at build time, from the pretrained grid to 8×8,
by bicubic interpolation with `align_corners=False` and no antialiasing (the original DINOv2 behaviour). A reference
check against `transformers` 4.57.6 must show max |Δ| < 1e-5 on the CLS output and the mean patch token for 16 random
112 px images. **Head input:** final-LayerNorm CLS token concatenated with the
mean of the 64 patch tokens (768 values) → linear layer → K logits.

## 10. Adaptation variants

| Variant | Trainable parameters | Temperature scaling | Learning rates (one is chosen per task on model-selection data) |
|---|---|---|---|
| `lora` | LoRA on the query and value projections of all 12 blocks (r = 8, α = 16, dropout 0; A Kaiming-uniform, B zeros; update (α/r)·BA) + head | yes | 1e-4, 3e-4, 1e-3 |
| `lora_no_ts` | as `lora` | no (T = 1) | 1e-4, 3e-4, 1e-3 |
| `head_only` (linear probe) | head only; frozen backbone run without gradients | yes | 1e-3, 3e-3, 1e-2 |
| `full_ft` | every backbone parameter + head; layer-wise LR decay 0.75 (block *b* = 0..11 gets lr·0.75^(12−b); patch and positional embeddings and CLS token get lr·0.75^13; final norm and head get lr) | yes | 1e-5, 3e-5, 1e-4 |
| `bitfit` | every bias and LayerNorm weight/bias of the backbone + head (layer-scale frozen) | yes | 1e-4, 3e-4, 1e-3 |

All variants run **the same training loop** (§11), including augmentation and early stopping. They differ only in which
parameters receive gradients and whether temperature scaling is applied.

## 11. Optimisation

During the pilot, models train on the clean fit table. Clean model-selection rows determine the learning rate from
the fixed grid. After the configuration is fixed, the final refit uses the combined clean fit and model-selection
table.

- Loss: cross-entropy on K logits, **no class weights, no label smoothing**.
- AdamW (β = 0.9, 0.999; ε = 1e-8). Weight decay 0.05 on weight matrices and convolution kernels (head weight, LoRA A,
  backbone matrices under `full_ft`); 0 on biases, LayerNorm parameters, layer-scale, CLS token, positional embeddings
  and LoRA B.
- Schedule, with 1-based optimiser step *t* = 1..1,500: multiplier *t*/75 for *t* ≤ 75, then
  0.5·(1 + cos(π·(*t* − 75)/1,425)), reaching 0 at *t* = 1,500. It is defined against 1,500 steps even when early
  stopping ends training sooner.
- Batch 32, drawn without replacement from a per-epoch seeded shuffle of the inner-training rows. The incomplete final
  batch of each epoch is dropped, so every optimiser step sees exactly 32 images (at most 48,000 image passes per run).
  Each epoch reshuffles, so no row is systematically excluded.
- The unused mask token of the pretrained checkpoint is loaded but never trained (no gradient, not in any optimiser
  group) in every variant, including full fine-tuning.
- **Inner hold-out:** about 15 % of the clean training table supplied to each invocation, stratified by class: a class with *n* ≥ 2 rows contributes
  min(*n* − 1, max(1, ⌊0.15 *n* + 0.5⌋)) rows, chosen by a seeded permutation; a class with a single row stays in
  training. The hold-out uses clean training images only.
- At steps 100, 200, …, 1,500 (never at step 0), compute hold-out NLL (T = 1). An evaluation improves only if its NLL
  is strictly lower than the best so far. Keep the parameters of the best evaluation; stop after 3 consecutive
  evaluations without improvement, or after the evaluation at step 1,500; restore the best parameters.

## 12. Temperature scaling

One scalar *T* minimises the mean NLL of softmax(z/T) on the same clean inner hold-out used for stopping in that
invocation. It is searched over u = log T ∈ [−3, 3] by golden-section
search in float64 (tolerance 1e-6 in u, at most 200 iterations; deterministic, no external optimiser). `lora_no_ts`
uses T = 1.

## 13. Predictions and the run interface

Each variant runs as `python source/arm_<variant>.py <request.json>`. The request names a training table (`sample_id`,
`target` = class index, features), an inference table (`sample_id`, features), the ordered feature names, the variant
configuration, the seed, the number of classes K, the threads/device setting and an output folder. The script writes
`predictions.parquet` with exactly `sample_id, p_0, …, p_{K−1}` in float64: computed as softmax(z/T) in float64 via
log-softmax, finite, in [0, 1], each row summing to 1 within 1e-9, rows aligned to class indices. It also writes
`diagnostics.json` (T, best step, steps run, hold-out NLL before and after scaling, row counts, thread count, wall time,
library versions). Any NaN, Inf, empty class, out-of-range probability or exception aborts the run **without** writing
partial predictions.

## 14. Classical reference

Tuned gradient boosting and multinomial logistic regression on (i) the raw pixels and (ii) pixels plus per-image
descriptors computed independently for each image (no statistics across images, no randomness):
- per channel: mean, std, skewness, kurtosis, 5/25/50/75/95th percentiles; 16-bin histogram on fixed [0, 256) edges;
- Sobel gradient-magnitude histogram (12 bins, fixed edges) on the channel-mean image;
- uniform LBP (8 neighbours, radius 1) histogram, 10 bins;
- GLCM on the channel-mean image quantised to 8 levels (⌊g/32⌋), distances {1, 2} × angles {0°, 45°, 90°, 135°},
  symmetric and normalised: contrast, homogeneity, energy (√ASM) and correlation (defined as 1 when either marginal
  standard deviation is 0);
- for RGB, mean chromaticity r/(r+g+b), g/(…), b/(…).

Descriptors that are constant on a task's training rows are removed, together with constant pixels.

## 15. Determinism and numerics

- Seeds: Python `random`, NumPy and torch seeded from the request seed; independent streams (hold-out split, batch
  order, augmentation, head and LoRA initialisation) derived with `numpy.random.SeedSequence(seed).spawn(...)`.
- `torch.use_deterministic_algorithms(True)`, a fixed intra-op thread count for the whole programme,
  `torch.set_num_interop_threads(1)`, CPU only.
- Running the same request twice must give bit-identical predictions. If CPU kernels make that impossible at the chosen
  thread count, max |Δp| < 1e-6 is required and documented.

## 16. What is never done
- Training, early stopping and temperature fitting use the clean rows available in each stage (§11–12). The pilot
  chooses the fixed-grid learning rate on clean model-selection rows. Evaluation rows are reserved for evaluation.
- Development outside the study uses official-train images or synthetic fixtures.
- No learning-rate search beyond the three fixed values per variant.
- No inspection of test-set predictions or labels before the analysis plan is final. The plan for the main evaluation
  (half B) was frozen before the exploratory preview on half A (§17); half B is used for nothing except the main
  evaluation.

## 17. Exploratory preview on half A

Before the main evaluation, one exploratory replication of the complete design runs on test half A: the same tasks,
variants, fixed learning-rate grids, seeds, training loop, early stopping and temperature scaling (§8–13), with the
learning rate chosen per task and variant on the clean model-selection rows from the three fixed values. It runs on a
single rented GPU in fp32 (TF32 disabled, deterministic algorithms enabled), so its predictions are not expected to be
bit-identical to CPU runs. The classical reference is tuned the same way on a CPU. Only the training, model-selection
and half-A files are ever copied to the GPU host. Half B and its files never leave the main evaluation machine.

The preview is reported as exploratory and kept separate from the main results. It cannot change the analysis plan:
after the plan was frozen, the code and plan may change only to fix a demonstrated bug, and every such change is dated
and disclosed here.

## Change log
- 0.1 (2026-11-30): initial protocol.
- 0.2 (2026-11-30, before any code or data existed): fixed the learning-rate multiplier formula, early-stopping
  evaluation steps and tie rule, incomplete-batch handling (dropped) and mask-token handling; defined the near-duplicate
  rate exactly (§6).
- 0.3 (2026-11-30, before any image was converted): confirmed the TissueMNIST and OrganAMNIST corruption sets in the
  API; recorded the conversion-environment requirements (ImageMagick 7.1.2-36, NumPy 2.2.6, torch/torchvision, single
  threads) and the API's fixed-seed impulse noise (§4); made byte-identical rebuilds conditional on the ImageMagick
  version (§7.2).
- 0.4 (2026-11-30, before any image was converted): **corrects 0.3**: the fixed impulse-noise seed applies only to the
  API's augmentation mode; at fixed severities the mask comes from the corruption object's generator, now seeded per
  call. Pinned the calling convention (RGB conversion, grey restored with `convert('L')`, API severity index *k* − 1)
  and the full list of seeded random sources (§4). Corruption outputs must be uint8 (asserted, not converted; §3).
- 0.5 (2026-11-30, before any model saw evaluation data): DermaMNIST uses the leakage-corrected partitions with
  image-by-image label verification (§1–2, §7.1); fixed the half-B quota base (§2), the inner hold-out rounding (§11) and
  the positional-embedding interpolation (§9); clarified the fidelity criterion (§4); the manifest is byte-stable, with
  timings in a separate build log (§7.3).
- 0.6 (2026-12-03, before any model saw evaluation data): enforce rotation within each allocation (§4) and verify
  the corrected DermaMNIST NPZ against its published metadata (§2). Correct the duplicate
  quantisation formula (§6), and clarify pilot and refit training scopes and the per-invocation hold-out (§11–12, §16).
- 0.7 (2026-12-06, before any model saw evaluation data): half A becomes an openly exploratory preview, run once on a
  rented GPU after the main analysis plan was frozen (§17); half B becomes the main evaluation and is used for nothing
  else (§2, §16).
