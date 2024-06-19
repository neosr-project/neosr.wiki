### This page describes all losses and their options currently implemented in `neosr`.

---
### `wavelet_guided`

The `wavelet_guided` loss enables the use of [WGSR](https://github.com/mandalinadagi/WGSR). As explained in the [paper](https://arxiv.org/abs/2402.19215), the purpose of this is to stability gan training and reduce artifacts.
This option accepts the strings: "off", "on" and "disc". Where "off" means completely disabled, "on" means that Wavelet transformation will be applied to pixel/mssim loss and on discriminator, and "disc" means it runs only on the discriminator.

```
train:
  wavelet_guided: "disc"
```
> [!NOTE]
> This loss works better for finetuning than for training from scratch. It is recommended you train the model for at least ~40k before enabling it. The option "on" can be unstable in certain datasets, whereas "disc" should be stable on most datasets.

---
### `pixel_opt`

The `pixel_opt` option defines the pixel loss.

```
train:
  pixel_opt:
    type: L1Loss
    loss_weight: 1.0
    reduction: mean
```

The above option sets pixel loss with L1 criteria and weight of 1.0.
Possible values for `type` are: `L1Loss`, `MSELoss` (also known as L2), [`HuberLoss`](https://pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html#torch.nn.HuberLoss) and `chc` (Clipped Huber with Cosine Similarity Loss - can improve color consistency and decrease noise, reduction is done using Huber loss).

---
### `mssim_opt`

The `mssim_opt` option defines the Multi-scale [SSIM](https://en.wikipedia.org/wiki/Structural_similarity_index_measure) loss. The implementation on neosr has been adapted from ["A better pytorch-based implementation for the mean structural similarity. Differentiable simpler SSIM and MS-SSIM."](https://github.com/lartpang/mssim.pytorch), and modified to support [CosineSimilarity](https://en.wikipedia.org/wiki/Cosine_similarity) and clipping, which allows better color consistency and less noise.
The options bellow are the defaults when calling `mssim` function by itself:

```
  mssim_opt:
    type: mssim
    loss_weight: 1.0
    window_size: 11
    sigma: 1.5
    in_channels: 3
    cosim: true
    clip: true
    cosim_lambda: 2
    K1: 0.01
    K2: 0.03
    L: 1
```

> [!IMPORTANT]
> `mssim` loss should be avoided if training from scratch. It is recommended to start models using `L1Loss` or `chc` first, and then switch to `mssim` after a couple of iters (~10k) to avoid instability.

---
### `perceptual_opt`

This option sets the perceptual loss. It uses the VGG19 network to extract features from images.

```
train:
  perceptual_opt:
    type: PerceptualLoss
    layer_weights:
      'conv1_2': 0.1
      'conv2_2': 0.1
      'conv3_4': 1
      'conv4_4': 1
      'conv5_4': 1
    vgg_type: vgg19
    use_input_norm: true
    range_norm: false
    perceptual_weight: 1.0
    style_weight: 0
    criterion: l1
    patchloss: true
    ipk: true
    perceptual_patch_weight: 1.0
```

Possible values for `criterion` are: `l1`, `l2`, `fro`, `huber`, and `chc`.


The options `patchloss`, `ipk` and `perceptual_patch_weight` specifies to use [Patch Loss](https://github.com/Suanmd/Patch-Loss-for-Super-Resolution). By default, those options are disabled. The option `patchloss` enables Feature Patch Kernel, as described in the [paper](https://www.sciencedirect.com/science/article/pii/S0031320323002108). The option `ipk` enables Image Patch Kernel.

---
### `dists_opt`

This option enables [DISTS](https://github.com/dingkeyan93/DISTS) (vgg16) as a perceptual loss. Can be used in combination with `perceptual_opt`.

```
train:
  dists_opt:
    type: dists
    loss_weight: 0.5
```

---
### `gan_opt`

This option enables GAN training.

```
train:
  gan_opt:
    type: GANLoss
    gan_type: vanilla
    real_label_val: 1.0
    fake_label_val: 0.0
    loss_weight: 0.1
```

Possible values for `gan_type` are: `vanilla`, `lsgan` or `huber`.


---
### `ldl_opt`

This option sets the [LDL loss](https://github.com/csjliang/LDL). See the [research paper](https://arxiv.org/abs/2203.09195) for details.

```
train:
  ldl_opt:
    type: L1Loss
    loss_weight: 1.0
    reduction: mean
```

Possible values for `type` are: `L1Loss`, `MSELoss`, `HuberLoss`, and `chc`.

---
### `ff_opt`, `focalfrequencyloss`

This option sets the [Focal-Frequency Loss](https://github.com/EndlessSora/focal-frequency-loss). See the [research paper](https://arxiv.org/abs/2012.12821) for details.

```
train:
  ff_opt:
    type: focalfrequencyloss
    loss_weight: 1.0
```

> [!CAUTION]
> Focal Frequency loss can cause instabilities, in particular at the beginning of training without a pretrained. It is recommended you only enable it at higher iters, with lower learning rates.

---
### `gw_opt`, `gw_loss`

This option specifies to use Gradient-Weighted Loss from the [CDC](https://github.com/xiezw5/Component-Divide-and-Conquer-for-Real-World-Image-Super-Resolution/) research. In practice, this loss makes the network focus more on high-frequencies.

```
train:
  gw_opt:
    type: gw_loss
    loss_weight: 1.0
    criterion: ~
    corner: true
```

Possible values for `criterion` are: `l1`, `l2`, `huber`, and `chc`.

---
### `match_lq`

This option specifies to match color and luma from your LQ images, instead of the GT images. Can increase stability if your dataset has too much variations in color/luma.

```
train:
    match_lq: true
```

---
### `color_opt`, `colorloss`

This option sets the color loss. In this loss, images are transformed to YCbCr, and only CbCr channels (colors) are stacked in a tensor to calculate the distance between GT and LQ.

```
train:
  color_opt:
    type: colorloss
    loss_weight: 1.0
    criterion: l1
```

Possible values for `criterion` are: `l1`, `l2`, `huber`, and `chc`.

---
### `luma_opt`, `lumaloss`

This option sets the luma loss. Allows for matching the brightness of your generated images to GT or LQ (see `match_lq` option). In this loss, images have the gamma linearized, transformed from sRGB to Y from CIE XYZ (luma only), and then transformed to Y to L* (from CIE L*a*b*).

```
train:
  luma_opt:
    type: lumaloss
    loss_weight: 1.0
    criterion: l1
```

Possible values for `criterion` are: `l1`, `l2`, `huber`, and `chc`.
