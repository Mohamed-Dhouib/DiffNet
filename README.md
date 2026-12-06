# DiffNet

[![arXiv](https://img.shields.io/badge/arXiv-2606.22285-b31b1b.svg)](https://arxiv.org/abs/2606.22285)
[![ECCV 2026](https://img.shields.io/badge/ECCV-2026-0073CF.svg)](https://doi.org/10.1007/978-3-032-37196-6_7)

**Efficient Document Tampering Localization with Multi-Level Discrepancy Features and Unified DCT–Quantization Embedding**

This repository includes the official code for training, evaluation, and inference for the DiffNet model.

**To use DiffNet in your own setting or to fine-tune it, we recommend using the general-purpose checkpoint [`1536_mix.safetensors`](https://drive.google.com/file/d/1I2YsOh8gJNp10ZM0vZx0jrIoYJKQeOPg/view?usp=sharing)**, trained at a higher resolution (1536×1536) on a better mix of real and synthetic data (see [Pretrained weights](#pretrained-weights)). The other checkpoints are provided for reproducibility; to reproduce the paper results, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

The installation commands run from the repository root; all other commands run from the `training/` folder. Replace the example data paths with your own.

## Installation

```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -U openmim wheel
MMCV_WITH_OPS=1 pip install mmcv==2.1.0 --no-binary mmcv --no-build-isolation
pip install -r requirements.txt
```

## Pretrained weights

Download the weights from [Google Drive](https://drive.google.com/drive/folders/1KO2KZLiRXiwOKffABESwcx9PrTTMLFVA?usp=sharing).
Save the files in a `weights/` folder at the repository root.

**General use and fine-tuning:** [`1536_mix.safetensors`](https://drive.google.com/file/d/1I2YsOh8gJNp10ZM0vZx0jrIoYJKQeOPg/view?usp=sharing) (1536×1536 input). It was trained on a mix of real and
synthetic data and does not appear in the paper; it was prepared for general use and as a starting point for
fine-tuning.

**Reproducibility:** the two other checkpoints reproduce the paper, one per evaluation protocol (see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md)):

| File | Training | Input |
|---|---|---|
| [`diffnet_docprotocol.safetensors`](https://drive.google.com/file/d/1DOOQA008FJaFzDGmEAIcysshBXl3L3Xw/view?usp=sharing) | Doc Protocol: trained on the DocTamper training set | 512×512 |
| [`diffnet_tdoc.safetensors`](https://drive.google.com/file/d/1QTxjOGUeeG-0PQv6W6MmhhhdPIvy-fwP/view?usp=sharing) | Trained on the TDoc-2.8M dataset following the Syn2Real-TDoc protocol, starting from `diffnet_docprotocol.safetensors` | 768×768 |

To train without a DiffNet checkpoint, first download the ImageNet initialisation weights:

```bash
python models/diffnet/download_weights.py
```

The Syn2Real-TDoc protocol described in the paper uses a resolution of 1024×1024. However, we found that a resolution of 768×768 yields similar results while significantly reducing training time. We therefore use it as the default in this repository.

## Data format

Put images and masks in separate folders:

```text
/data/train/
  images/
    document.jpg
  masks/
    document.png
```

A mask has the same name and size as its image (a `.png` mask for a `.jpg` image is accepted).
Masks are binary: 0 = unchanged, 255 (or 1) = tampered.

## Training

To train on your own data:

```bash
DATASET_NAME_OR_PATH='["/data/train/images", "/data/train/masks"]' \
  python train.py --config configs/doc_protocol/diffnet.yaml --exp_version custom \
  --result_path ../result --train_batch_size 8
```

This command uses the ImageNet weights downloaded above. Set `PRETRAINED_PATH` to a DiffNet checkpoint to start
from those weights instead (to fine-tune, `PRETRAINED_PATH=../weights/1536_mix.safetensors`). Checkpoints are saved in `../result/diffnet/custom_seed2025/checkpoints/`.
To resume, add `--resume_from_checkpoint_path ../result/diffnet/custom_seed2025/checkpoints/last.ckpt`.

## Configuration

The YAML files in `training/configs/` set the data paths, input size, batch size, learning rate, augmentation,
and other training settings. Edit the YAML or pass `--<key> <value>` to `train.py`, such as
`--train_batch_size 8` or `--lr 0.00005`. Paths in the config are relative to the working directory.
The resolved config is saved as `config.yaml` beside the run's `checkpoints/` folder.

For direct training calls, `DATASET_NAME_OR_PATH`, `PRETRAINED_PATH`, and `SEED` override the corresponding
config values. `NUM_NODES` defaults to 1; training uses all visible GPUs.

Ready-made launchers for the paper setups are in `scripts/` (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

## Evaluation

For a folder of 512×512 test images and matching masks:

```bash
python eval_doc_protocol.py \
  --config-path configs/doc_protocol/diffnet.yaml \
  --weights-path ../weights/diffnet_docprotocol.safetensors \
  --gt-images-path /data/test/images --gt-masks-path /data/test/masks
```

For full images with the TDoc weights:

```bash
python eval_tdoc_protocol.py \
  --config-path configs/tdoc_protocol/diffnet.yaml \
  --weights-path ../weights/diffnet_tdoc.safetensors \
  --gt-images-path /data/test/images --gt-masks-path /data/test/masks
```

Add `--save-images --pred-save-dir ../predictions` to save predictions.
`--weights-path` accepts a training checkpoint or a released weights file.

## Inference

Run on one image or pass a folder to `--input`:

```bash
python infer.py --weights ../weights/diffnet_docprotocol.safetensors \
  --input /data/images/document.jpg --output-dir ../predictions
```

`--input-size` defaults to 512. Use `--input-size 1536` with `1536_mix.safetensors` and `--input-size 768` with
`diffnet_tdoc.safetensors`.
`--threshold` defaults to 0.5.
Each image produces `<name>_prob.png` and `<name>_mask.png`. The command also prints an image-level tampering
probability.

## Citation

```bibtex
@inproceedings{dhouib2026efficient,
  title={Efficient Document Tampering Localization with Multi-level Discrepancy Features and Unified DCT--Quantization Embedding},
  author={Dhouib, Mohamed and Zhu, Ye and Vanier, Sonia and Shabou, Aymen},
  booktitle={European Conference on Computer Vision},
  pages={110--127},
  year={2026},
  organization={Springer}
}
```
