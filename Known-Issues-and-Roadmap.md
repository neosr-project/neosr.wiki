This wiki entry details some known issues and what features are planned to be worked on neosr.

# Known Issues

- On `KeyboardInterrupt`, only models are saved, but not `.state` files. Fixing this issue is not trivial and since it doesn't affect the basic function of the software it's low priority for now.

- While doing inference with HAT, some images shapes lead to error

# Roadmap

Bellow is a TODO list, in order of importance and the current status. Feel free to send PRs in case you feel like contributing!

- [*in progress*] Add a convert script to save any neosr generator model to ONNX.
- [*todo*] Add option to save onnx along side pytorch models while training.
- [*todo*] remove exception on `set_default_device` for otf, and instead force the specific cpu operations using `torch.device('cpu')`
- [*todo*] Add Adan official implementation (non-fused) and remove `pytorch-optimizer` dependency, since other optimizers are not useful.
- [*todo*] Add Gradient Accumulation
- [*todo*] Switch dataloader to [`FFCV`](https://ffcv.io/) and enable MixUp augmentation. See if [`transforms v2 augments`](https://pytorch.org/vision/master/auto_examples/transforms/plot_transforms_getting_started.html) can work nicely with FFCV. [CutBlur](https://github.com/clovaai/cutblur) will most likely need to be rewritten. In addition, add a check on `imfrombytes` to verify if images are 8-bit srgb. As part of that change, switch batch_size to be constant (divided by `scale`) and remove all LMDB code (since FFCV has its own format).
- [*todo*] Add EfficientNet_V2 feature mapping on the perceptual loss. Torchvision doesn't have a features-only option, unlike timm, which makes it difficult to add it without including timm as a direct dependency.
- [*todo*] Remove YAML and switch all configs to TOML.
- [*todo*] Add VQGAN degradation learning from [VQD-SR](https://github.com/researchmm/VQD-SR).

Low priority:
- [*todo*] Save state files on KeyboardInterrupt
- [*todo*] Add possibility to call multiple `dataroot_*` datasets.
- [*todo*] The option `total_iter` is reading based on Epochs instead of Iters.
