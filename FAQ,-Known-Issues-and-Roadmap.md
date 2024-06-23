This wiki entry details some known issues, FAQ and what features are planned to be worked on neosr.

# FAQ
> Does neosr support other GPUs?

No. Currently only NVIDIA gpus are supported. There's two reasons for it:
- ROCm support is very limited at the moment, only Linux works somewhat and on few gpus.
- I don't have one of the supported gpus to test if neosr is running correctly.

# Known Issues

- Learning rate changes after starting training are not working as it should. While using Adan optimizer, some schedulers such as `MultiStepLR` don't work as expected. For now, `ConsideAnnealing` use is recommended for Adan.

# Roadmap

Bellow is a TODO list, in order of importance and the current status. Feel free to send PRs in case you feel like contributing!

- [*todo*] Remove YAML and switch all configs to TOML.

- [*todo*] Switch dataloader to NVIDIA DALI.

- [*todo*] Add VQGAN degradation learning from [VQD-SR](https://github.com/researchmm/VQD-SR).

Low priority:
- [*todo*] Add possibility to call multiple `dataroot_*` datasets.

- [*todo*] The option `total_iter` is reading based on Epochs instead of Iters.
