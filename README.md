# vit

A Vision Transformer (ViT) written from scratch in PyTorch for image classification,
following [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929).

## Layout

| Path | Contents |
| --- | --- |
| `vit.py` | Model: patch and positional embeddings, self-attention, feed-forward, transformer block, classifier |
| `train.py` | Training and evaluation loop |
| `conf/main.yaml` | Data, training and logging settings |
| `conf/model/small.yaml` | `vit-small` model settings |

## Setup

```sh
pip install torch torchvision hydra-core scikit-learn pydantic tqdm millify
```

## Data

The default config expects the six-class scene dataset
([Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)):
buildings, forest, glacier, mountain, sea and street. Extract it so that the folders are:

```
data/archive/
├── seg_train/seg_train/<class>/*.jpg
└── seg_test/seg_test/<class>/*.jpg
```

`seg_test` is used for validation.

## Training

```sh
python train.py
```

Any setting can be overridden from the command line ([Hydra](https://hydra.cc) syntax):

```sh
python train.py training.batch_size=32 training.num_epochs=10 model.num_layers=4
```

The default device is `cuda`; use `training.device=cpu` to run without a GPU.
Each run writes its log to `logs/<timestamp>/training.log`.

## Default model (`vit-small`)

| Setting | Value |
| --- | --- |
| Image / patch size | 150 / 15 (100 patches) |
| Embedding dim | 1024 |
| Layers / heads | 6 / 8 |
| Feed-forward dim | 1536 |
| Dropout | 0.1 |

The feed-forward layers use ReLU and no bias terms, where the paper uses GELU with biases.

## Training recipe

AdamW with linear warmup and cosine decay, gradient accumulation (8 steps of batch size 16)
and gradient clipping. Accuracy and macro-averaged precision, recall and F1 are reported
on the validation set.
