<div align="center">

# Harnessing Coupled Stream Completion for Human–Object Interaction Modeling

[Dawei Guan](https://gdw040199.github.io/)<sup>1</sup> &emsp;
[Di Yang](https://walker1126.github.io/)<sup>1,2,3,†</sup> &emsp;
[Jiangtao Wang](https://scholar.google.com.hk/citations?user=9uIhuHkAAAAJ&hl=zh-CN)<sup>1,2,3,†</sup>

<sup>1</sup> School of Artificial Intelligence & Data Science, University of Science and Technology of China<br>
<sup>2</sup> Suzhou Institute for Advanced Research, University of Science and Technology of China<br>
<sup>3</sup> Suzhou Big Data & AI Research and Engineering Center<br>
<sup>†</sup> Corresponding authors

**ICLR 2027**

[![Paper](https://img.shields.io/badge/arXiv-2609.32551-B31B1B?logo=arxiv)](https://arxiv.org/abs/2609.32551)
[![Project page](https://img.shields.io/badge/Project-Page-27835C)](https://visdyn.github.io/TRACE/)
[![Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E?logo=huggingface)](https://huggingface.co/guand1/TRACE)

</div>

[![TRACE generates human–object interactions from text, completes missing motion streams, and describes interactions.](./assets/teaser.png)](./assets/teaser.pdf)

After [setup](#preparation), launch the **TRACE demo** with the InterAct checkpoints and open [localhost:7860](http://localhost:7860).

```bash
python -m app.unified_hoi --config configs/unified_hoi_app.json
```

## News

- **TRACE has been accepted at ICLR 2027.**
- [Pretrained checkpoints](https://huggingface.co/guand1/TRACE/tree/main/outputs) are available for InterAct, OMOMO, and BEHAVE.

## Preparation

<details>
<summary>Set up the environment, data, and checkpoints</summary>

Run all commands from the repository root. The demo uses InterAct. The inference and evaluation examples use OMOMO. Training supports InterAct, OMOMO, and BEHAVE.

1. **Prepare SMPL-H for mesh videos.** Download the extended AMASS model from [SMPL+H](https://mano.is.tue.mpg.de/download.php). Follow the [SMPL-X tools guide](https://github.com/vchoutas/smplx/blob/main/tools/README.md#merging-smpl-h-and-mano-parameters) to merge the hand parameters. Place the neutral model at `./models/smplh/SMPLH_NEUTRAL.pkl`.

2. **Create the environment.** These commands target Linux with an NVIDIA GPU and CUDA 11.8. Headless mesh rendering uses EGL.

   ```bash
   conda create -n trace python=3.10 pip -y
   conda activate trace
   conda install -c conda-forge git ffmpeg -y
   python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
   python -m pip install -r requirements.txt "huggingface_hub>=0.34,<1" "peft==0.14.0"
   ```

3. **Prepare the data.** Extract [LIGHT's processed data](https://drive.google.com/file/d/1-A2NuyyRydUkwAm-rDTHhBHnV8YnJ4uO/view?usp=sharing) into `./InterAct/`. It covers NeuralDome, IMHD, CHAIRS, and OMOMO. The [statistics and splits](./InterAct/stats/) are included here.

   For BEHAVE, obtain [the original data](https://virtualhumans.mpi-inf.mpg.de/behave/). Full InterAct training and the demo require all six sources, including BEHAVE and [GRAB](https://grab.is.tue.mpg.de/). Follow [InterAct's preprocessing instructions](https://github.com/wzyabcas/InterAct/blob/main/README.md#light_representation), including the recommended HOI correction for BEHAVE and SMPL-X to SMPL-H conversion for GRAB. Run the following in the **InterAct repository**, then copy the processed directories into TRACE's `InterAct/`.

   ```bash
   python process/motion_representation_LIGHT.py
   ```

   ```text
   InterAct/
   ├── stats/
   └── <source>/                       # behave, chairs, grab, imhd, neuraldome, omomo
       ├── objects/<object>/
       │   ├── <object>.obj
       │   ├── <object>_can.npy
       │   └── <object>_sdf.npz        # penetration metrics
       └── sequences_canonical/<id>/data.npz
   ```

4. **Download [TRACE checkpoints](https://huggingface.co/guand1/TRACE).** Skip this step when training from scratch. For inference, run the line for each dataset you need and keep the bundled configurations and normalization files alongside the weights.

   ```bash
   # InterAct demo
   hf download guand1/TRACE --include "outputs/*/interact/*" --local-dir .

   # OMOMO examples
   hf download guand1/TRACE --include "outputs/*/omomo/*" --local-dir .

   # BEHAVE
   hf download guand1/TRACE --include "outputs/*/behave/*" --local-dir .
   ```

5. **Download the text models.** DistilBERT encodes prompts. LLaDA is needed for captioning and chat.

   ```bash
   hf download distilbert/distilbert-base-uncased \
     config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
     --local-dir models/distilbert-base-uncased
   hf download GSAI-ML/LLaDA-8B-Instruct --local-dir models/LLaDA-8B-Instruct
   ```

6. **Prepare the evaluator.** Save the [LIGHT evaluator](https://drive.google.com/file/d/1vajAJV6ma9elAl2802coX62-k2wnTLjZ/view?usp=sharing) as `./assets/evaluator.ckpt` for command-line motion export, evaluation, and training with periodic validation.

</details>

## Inference

<details>
<summary>Generate motions, complete a stream, or caption an interaction</summary>

**Text-to-HOI.** Generate eight motions from OMOMO test captions and object geometry.

```bash
python -m evaluation.evaluate_any_stream_flow --config configs/any_stream_flow.json \
  --task text_to_hoi --export-npz-dir outputs/generated/omomo --export-count 8 --export-only
```

**Stream completion.** Export each reference motion and all three completions for the same eight samples.

```bash
python -m evaluation.evaluate_any_stream_flow --config configs/any_stream_flow.json \
  --task single_missing --export-any-stream-dir outputs/completion/omomo --export-count 8 --export-only
```

| Task | Observed motion | Generated motion |
| --- | --- | --- |
| `text_to_hoi` | None | Body, hands, object |
| `body_hand_to_object` | Body, hands | Object |
| `body_object_to_hand` | Body, object | Hands |
| `hand_object_to_body` | Hands, object | Body |

**HOI understanding.** Generate captions for eight test interactions.

```bash
python -m evaluation.sample_understanding_captions --config configs/unified_hoi.json \
  --sample-count 8 --output-json outputs/captions/omomo.json
```

**Optional duration estimator.** Estimate a frame count from a prompt, then enter it in the demo's **Frames** slider.

```bash
hf download guand1/TRACE --include "assets/duration_estimator/interact/*" --local-dir .
python -m inference.predict_duration --checkpoint assets/duration_estimator/interact/best.pt \
  --text "A person lifts a chair and carries it forward."
```

</details>

## Evaluation

<details>
<summary>Evaluate generation, stream completion, and captioning on OMOMO</summary>

```bash
# TRACE on Text-to-HOI
python -m evaluation.evaluate_coupling_flow --config configs/coupling_flow.json \
  --checkpoint outputs/coupling_flow/omomo/tsc_moce/best_fid.pt --repeats 20

# Joint model on Text-to-HOI
python -m evaluation.evaluate_any_stream_flow --config configs/any_stream_flow.json \
  --task text_to_hoi --repeats 20 --output-json outputs/omomo_generation.json

# Joint model on the three completion tasks
python -m evaluation.evaluate_any_stream_flow --config configs/any_stream_flow.json \
  --task single_missing --repeats 2 --output-json outputs/omomo_completion.json

# HOI captioning
python -m evaluation.evaluate_unified_hoi --config configs/unified_hoi.json \
  --checkpoint outputs/unified_hoi/omomo/llada_grounded/best_grounded_m2t.pt --mode caption
```

For a single completion task, replace `single_missing` with a task name from [Inference](#inference). Add `--render-count 4` to an Any-Stream evaluation to save four SMPL-H videos per task.

</details>

## Training

<details>
<summary>Train TRACE on InterAct, OMOMO, or BEHAVE</summary>

Set `DATASET` to `interact`, `omomo`, or `behave` and run the commands in the same shell. Each dataset has its own directory under `outputs/training/`. After training the VAE and coupled flow, you can train either or both of the remaining branches.

```bash
DATASET=interact  # interact | omomo | behave
RUN="outputs/training/$DATASET"
VAE="$RUN/latent_vae/best.pt"
FLOW="$RUN/coupling_flow"

# 1. Split temporal VAE
python -m train.train_latent_vae --config configs/latent_vae.json \
  --dataset "$DATASET" --output-dir "$RUN/latent_vae"

# 2. Coupled flow
python -m train.train_coupling_flow --config configs/coupling_flow.json \
  --dataset "$DATASET" --output-dir "$FLOW" --vae-checkpoint "$VAE"

# 3. Joint generation and stream completion
python -m train.train_any_stream_flow --config configs/any_stream_flow.json \
  --dataset "$DATASET" --output-dir "$RUN/any_stream_flow" \
  --vae-checkpoint "$VAE" --initialize-checkpoint "$FLOW/best_fid.pt" \
  --latent-statistics "$FLOW/latent_statistics.pt"

# 4. HOI captioning
python -m train.train_unified_hoi --config configs/unified_hoi.json \
  --dataset "$DATASET" --output-dir "$RUN/unified_hoi" \
  --vae-checkpoint "$VAE" --flow-checkpoint "$FLOW/best_fid.pt" \
  --flow-config "$FLOW/config.json" --latent-statistics "$FLOW/latent_statistics.pt"
```

To evaluate your own runs, use the `config.json` saved in each stage's output directory and point `--checkpoint` to the corresponding weights.

</details>
