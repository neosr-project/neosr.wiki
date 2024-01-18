This wiki entry details some known issues, FAQ and what features are planned to be worked on neosr.

# FAQ
> Does neosr support other GPUs?

No. Currently only NVIDIA gpus are supported. There's two reasons for it:
- ROCm support is very limited at the moment, only Linux works somewhat and on few gpus.
- I don't have one of the supported gpus to test if neosr is running correctly.

# Known Issues

- Learning rate changes after starting training are not working as it should. While using Adan optimizer, some schedulers such as `MultiStepLR` don't work as expected. For now, `ConsideAnnealing` use is recommended for Adan.

- On `KeyboardInterrupt`, only models are saved, but not `.state` files. Fixing this issue is not trivial and since it doesn't affect the basic function of the software it's low priority for now.

- While doing inference with HAT and CRAFT, some images shapes lead to error

# Roadmap

Bellow is a TODO list, in order of importance and the current status. Feel free to send PRs in case you feel like contributing!

- [*in progress*] Switch dataloader to [`FFCV`](https://ffcv.io/) and enable MixUp augmentation. See if [`transforms v2 augments`](https://pytorch.org/vision/master/auto_examples/transforms/plot_transforms_getting_started.html) can work nicely with FFCV. [CutBlur](https://github.com/clovaai/cutblur) will most likely need to be rewritten. In addition, add a check on `imfrombytes` to verify if images are 8-bit srgb. As part of that change, switch batch_size to be constant (divided by `scale`) and remove all LMDB code (since FFCV has its own format).

- [*todo*] Add Adan official implementation (non-fused) and remove `pytorch-optimizer` dependency, since other optimizers are not useful.

- [*todo*] Add Gradient Accumulation

- [*todo*] Add EfficientNet_V2 feature mapping on the perceptual loss. Torchvision doesn't have a features-only option, unlike timm, which makes it difficult to add it without including timm as a direct dependency.

- [*todo*] Remove YAML and switch all configs to TOML.

- [*todo*] Add VQGAN degradation learning from [VQD-SR](https://github.com/researchmm/VQD-SR).

Low priority:
- [*todo*] Save state files on KeyboardInterrupt

- [*todo*] Add possibility to call multiple `dataroot_*` datasets.

- [*todo*] The option `total_iter` is reading based on Epochs instead of Iters.
