### This page describes all optimizers and their options currently implemented in `neosr`.

---
### `Adam`, `adam`

See [pytorch documentation](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html) for all options.

```
train:
  optim_g:
    type: adam
    lr: !!float 5e-4
    betas: [0.9, 0.99]
    weight_decay: 0
```

---
### `AdamW`, `adamw`

See [pytorch documentation](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html) for all options.

```
train:
  optim_g:
    type: adamw
    lr: !!float 5e-4
    betas: [0.9, 0.99]
    weight_decay: 0
```

---
### `NAdam`, `nadam`

See [pytorch documentation](https://pytorch.org/docs/stable/generated/torch.optim.NAdam.html) for all options.

```
train:
  optim_g:
    type: nadam
    lr: !!float 5e-4
    betas: [0.98, 0.99]
    weight_decay: 0.01
    decoupled_weight_decay: true
```

---
### `Adan`, `adan`

```
train:
  optim_g:
    type: adan
    lr: !!float 5e-4
    betas: [0.98, 0.92, 0.99]
    eps: !!float 1e-8
    weight_decay: 0.02
    max_grad_norm: 0.0
    no_prox: true
    forearch: true
```

---
### `AdamW_Win`, `adamw_win`

```
train:
  optim_g:
    type: adamw_win
    lr: !!float 5e-4
    betas: [0.98, 0.999]
    reckless_steps: [2.0, 8.0]
    eps: !!float 1e-8
    weight_decay: 0.02
    amsgrad: false
    max_grad_norm: 0.0
    acceleration_mode: "win2" # "win"
```
