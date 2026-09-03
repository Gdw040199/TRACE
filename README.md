<div align="center">

# **Harnessing Coupled Stream Completion for Human-Object Interaction Modeling**

**Anonymous Authors**

**Under review at ICLR 2027**

</div>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-Under%20Review-A42C25?style=flat">
  <img src="https://img.shields.io/badge/Venue-ICLR%202027-blue?style=flat">
</p>

[![](./assets/teaser.png)](./assets/teaser.pdf)

Run the demo:

```bash
python -m app.unified_hoi --config configs/unified_hoi_app.json
```

## News

- [2026-09-03] Initial release of TRACE.
- [2026-09-03] Release the inference pipeline.
- [2026-09-03] Release the training and evaluation pipelines.
- [2026-09-03] Release the unified HOI demo.

## TODO

- [ ] Release the pretrained checkpoints.
- [x] Release the evaluation pipeline.
- [x] Release the training pipeline.
- [x] Include the official InterAct statistics and split files.

## General Description

We introduce TRACE (**Tri-stream Representation And Stream Completion for
Human-Object Interaction ModEling**), a continuous latent framework for
Text-to-HOI generation. TRACE keeps separate body, object, and hand states
while coupling their dynamics. The same model supports completion of any
missing stream, and its frozen flow features are connected to a language model
for HOI understanding.

## Preparation

<details>
  <summary>Please follow these steps to get started</summary>

1. Download SMPL+H.

   Download the Extended SMPL+H model used by AMASS from
   [SMPL+H](https://mano.is.tue.mpg.de/download.php), then place it under
   `./models/`:

   ```text
   models
   └── smplh
       └── SMPLH_NEUTRAL.pkl
   ```

2. Prepare Environment.

   ```bash
   conda create -n trace python=3.10
   conda activate trace
   pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
     --index-url https://download.pytorch.org/whl/cu118
   pip install -r requirements.txt
   ```

3. Prepare data.

   Download the processed NeuralDome, IMHD, CHAIRS, and OMOMO data released by
   LIGHT from this
   [link](https://drive.google.com/file/d/1-A2NuyyRydUkwAm-rDTHhBHnV8YnJ4uO/view?usp=sharing),
   and place them under `./InterAct/`. The statistics and split files are
   already included in `InterAct/stats/`.

   Expected file structure:

   ```text
   InterAct/dataset_name
   ├── objects
   │   └── object_name
   │       ├── object_name.obj
   │       └── object_name_can.npy
   └── sequences_canonical
       └── id
           └── data.npz
   ```

   Due to license constraints, the original BEHAVE and GRAB motion data cannot
   be redistributed. Download [BEHAVE](https://virtualhumans.mpi-inf.mpg.de/behave/)
   and [GRAB](https://grab.is.tue.mpg.de/) from their official websites, then
   follow the
   [InterAct processing instructions](https://github.com/wzyabcas/InterAct/blob/main/README.md#light_representation).
   HOI correction is recommended for BEHAVE; GRAB poses must first be converted
   from SMPL-X to SMPL-H. Finally, run the following command in the InterAct
   repository:

   ```bash
   python process/motion_representation_LIGHT.py
   ```

4. Download TRACE checkpoints.

   Pretrained TRACE checkpoints will be released separately.

5. Download pretrained models from Hugging Face.

   DistilBERT and LLaDA are upstream Hugging Face models, not TRACE
   checkpoints. Download them with the `hf` CLI:

   ```bash
   hf download distilbert/distilbert-base-uncased \
     --local-dir models/distilbert-base-uncased

   hf download GSAI-ML/LLaDA-8B-Instruct \
     --local-dir models/LLaDA-8B-Instruct
   ```

6. Download evaluator checkpoint.

   Download the official LIGHT evaluator checkpoint from this
   [link](https://drive.google.com/file/d/1vajAJV6ma9elAl2802coX62-k2wnTLjZ/view?usp=sharing),
   and place it at `./assets/evaluator.ckpt`.

</details>

## Inference

<details>
  <summary>Click to view inference commands</summary>

- Text-to-HOI generation:

  ```bash
  python -m evaluation.evaluate_any_stream_flow \
    --config configs/any_stream_flow.json \
    --checkpoint outputs/any_stream_flow/omomo/mask_routed_upcycle/best_joint.pt \
    --task text_to_hoi \
    --export-npz-dir outputs/generated/omomo \
    --export-only
  ```

- Stream completion:

  ```bash
  python -m evaluation.evaluate_any_stream_flow \
    --config configs/any_stream_flow.json \
    --checkpoint outputs/any_stream_flow/omomo/mask_routed_upcycle/best_joint.pt \
    --task single_missing \
    --export-any-stream-dir outputs/completion/omomo \
    --export-count 8 \
    --export-only
  ```

| TASK | Observed | Generated |
| --- | --- | --- |
| `text_to_hoi` | None | Body, Object, Hand |
| `body_hand_to_object` | Body, Hand | Object |
| `body_object_to_hand` | Body, Object | Hand |
| `hand_object_to_body` | Hand, Object | Body |

`DATASET` is selected from `[omomo, behave, interact]`.

</details>

## Evaluation

<details>
  <summary>Click to view evaluation commands</summary>

- Evaluate Text-to-HOI generation:

  ```bash
  python -m evaluation.evaluate_coupling_flow \
    --config configs/coupling_flow.json \
    --checkpoint outputs/coupling_flow/omomo/tsc_moce/best_fid.pt \
    --repeats 20
  ```

- Evaluate generation and stream completion:

  ```bash
  python -m evaluation.evaluate_any_stream_flow \
    --config configs/any_stream_flow.json \
    --checkpoint outputs/any_stream_flow/omomo/mask_routed_upcycle/best_joint.pt \
    --task all \
    --repeats 20
  ```

- Evaluate HOI understanding:

  ```bash
  python -m evaluation.evaluate_unified_hoi \
    --config configs/unified_hoi.json \
    --checkpoint outputs/unified_hoi/omomo/RUN_NAME/best_grounded_m2t.pt \
    --mode caption
  ```

`DATASET` is selected from `[omomo, behave, interact]`.

</details>

## Training

<details>
  <summary>Click to view training commands</summary>

- Train the split temporal VAE:

  ```bash
  python -m train.train_latent_vae --config configs/latent_vae.json
  ```

- Train the coupled latent flow:

  ```bash
  python -m train.train_coupling_flow --config configs/coupling_flow.json
  ```

- Train joint generation and stream completion:

  ```bash
  python -m train.train_any_stream_flow --config configs/any_stream_flow.json
  ```

- Train the HOI understanding branch:

  ```bash
  python -m train.train_unified_hoi --config configs/unified_hoi.json
  ```

`DATASET` is selected from `[omomo, behave, interact]`.

</details>
