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

Run from the repository root. Replace `interact` with `omomo` or `behave` in the scripts below. The demo uses InterAct.

1. **Environment** (Linux, NVIDIA GPU, CUDA 11.8). Build [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/v0.7.9/INSTALL.md) on a GPU node with the CUDA 11.8 toolkit (`nvcc`) and a compatible C++ compiler.

   ```bash
   conda create -n trace python=3.10 pip -y
   conda activate trace
   conda install -c conda-forge git ffmpeg -y
   python -m pip install setuptools wheel ninja "numpy>=1.24,<2"
   python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
   python -m pip install --no-build-isolation -r requirements.txt
   python -m pip check
   python -c "import torch; from pytorch3d import _C; from chamfer_distance import ChamferDistance; from bps_torch.bps import bps_torch"
   ```

2. **Data.** Extract [LIGHT's processed data](https://drive.google.com/file/d/1-A2NuyyRydUkwAm-rDTHhBHnV8YnJ4uO/view?usp=sharing) into `InterAct/` for NeuralDome, IMHD, CHAIRS, and OMOMO. [Statistics and splits](./InterAct/stats/) are included.

   For [BEHAVE](https://virtualhumans.mpi-inf.mpg.de/behave/) and [GRAB](https://grab.is.tue.mpg.de/), follow the [InterAct conversion guide](https://github.com/wzyabcas/InterAct/blob/main/README.md#light_representation). Run `python process/motion_representation_LIGHT.py` in the InterAct repository and copy the processed directories into `InterAct/`. The full InterAct setting requires all six sources.

   ```text
   InterAct/<source>/
   ├── objects/<object>/
   │   ├── <object>.obj
   │   ├── <object>_can.npy
   │   └── <object>_sdf.npz
   └── sequences_canonical/<id>/data.npz
   ```

3. **Models.** Download [TRACE checkpoints](https://huggingface.co/guand1/TRACE) and the text models.

   ```bash
   bash scripts/download.sh --dataset interact    # Skip for training from scratch
   bash scripts/download.sh --target distilbert
   bash scripts/download.sh --target llada        # Captioning and chat
   ```

4. **Evaluation and rendering.** Save the [LIGHT evaluator](https://drive.google.com/file/d/1vajAJV6ma9elAl2802coX62-k2wnTLjZ/view?usp=sharing) as `assets/evaluator.ckpt` for motion export, evaluation, and training. For mesh videos, [download SMPL-H](https://mano.is.tue.mpg.de/download.php), [merge the MANO parameters](https://github.com/vchoutas/smplx/blob/main/tools/README.md#merging-smpl-h-and-mano-parameters), and place `SMPLH_NEUTRAL.pkl` in `models/smplh/`. Headless rendering uses EGL.

</details>

## Inference

<details>
<summary>Generate, complete, or caption interactions</summary>

```bash
bash scripts/generate.sh --dataset interact
bash scripts/generate.sh --dataset interact --task completion
bash scripts/generate.sh --dataset interact --task caption
```

Each command processes eight test examples and saves results in `outputs/inference/<dataset>/`. Completion exports three versions of each reference motion, filling in the body, hands, or object in turn.

Optional text-to-duration prediction uses a single InterAct estimator.

```bash
bash scripts/download.sh --target duration
bash scripts/generate.sh --task duration -- --text "A person lifts a chair."
```

</details>

## Evaluation

<details>
<summary>Evaluate generation, stream completion, and captioning</summary>

```bash
bash scripts/eval.sh --dataset interact --task generation  # TRACE
bash scripts/eval.sh --dataset interact --task joint       # Joint model on Text-to-HOI
bash scripts/eval.sh --dataset interact --task completion  # All three completion tasks
bash scripts/eval.sh --dataset interact --task caption
```

For one completion task, use `body_hand_to_object`, `body_object_to_hand`, or `hand_object_to_body`. Append `-- --render-count 4` to a joint or completion command to save SMPL-H videos.

</details>

## Training

<details>
<summary>Train TRACE on InterAct, OMOMO, or BEHAVE</summary>

```bash
bash scripts/train.sh --dataset interact
```

The script trains `vae`, `flow`, `joint`, and `caption` in order. To run one stage, append `--stage flow` (or another stage name). Both `joint` and `caption` use the trained VAE and coupled flow.

Add `--trained` to `generate.sh` or `eval.sh` to use your checkpoints in `outputs/training/<dataset>/`. Use `--dry-run` to preview commands.

</details>

## Citation

If you use TRACE in your research, please cite our paper.

```bibtex
@inproceedings{guan2027harnessing,
  title = {Harnessing Coupled Stream Completion for Human-Object Interaction Modeling},
  author = {Guan, Dawei and Yang, Di and Wang, Jiangtao},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```
