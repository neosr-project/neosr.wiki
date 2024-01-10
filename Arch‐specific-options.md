
Bellow are all arch-specific options. The values listed here are the defaults. **You don't need to change any of those values and should use the default [template configuration files](https://github.com/muslll/neosr/tree/master/options)**, unless you have a specific user-case.

Note: if you want to train a monochrome model, you need to switch the input and output number of channels to `1`, as well as use the [`color: y`](https://github.com/muslll/neosr/wiki/Configuration-Walkthrough#color-y) option on your configuration file. Also note that some losses will not work on those conditions (such as `color_opt`) and some networks can expect more channels to work properly (such as DAT and OmniSR).


---
### `compact`

```
network_g:
    type: compact
    num_in_ch: 3
    num_out_ch: 3
    num_feat: 64
    num_conv: 16
    act_type: 'prelu'
```

---
### `craft`

```
network_g:
    type: craft
    flash_attn: true
    in_chans: 3
    img_size: 64
    window_size: 16
    embed_dim: 48
    depths: [2, 2, 2, 2]
    num_heads: [6, 6, 6, 6]
    split_size_0: 4
    split_size_1: 16
    mlp_ratio: 2
    qkv_bias: true
    qk_scale: ~
    img_range: 1
    resi_connection: '1conv'
```

---
### `cugan`

```
network_g:
    type: cugan
    in_channels: 3
    out_channels: 3
    pro_mode: true
```

---
### `dat_small`, `dat_medium`, `dat_2`

```
network_g:
    type: dat_small
    #type: dat_medium
    #type: dat_2
    img_size: 64
    in_chans: 3
    embed_dim: 180
    split_size: [2, 4]
    depth: [2, 2, 2, 2]
    num_heads: [2, 2, 2, 2]
    expansion_factor: 4
    qkv_bias: true
    qk_scale: ~
    drop_rate: 0
    attn_drop_rate: 0
    drop_path_rate: 0.1
    use_chk: false
    img_range: 1
    resi_connection: '1conv'
    upsampler: 'pixelshuffle'
```

---
### `dctlsa`

```
network_g:
    type: dctlsa
    in_nc: 3
    out_nc: 3
    nf: 55
    num_modules: 6
    num_head: 5
```

---
### `ditn`

```
network_g:
    type: ditn 
    patch_size: 8
    inp:channels: 3
    dim: 60
    ITL_blocks: 4
    SAL_blocks: 4
    UFONE_blocks: 1
    ffn_expansion_factor: 2
    bias: false
    LayerNorm_type: 'WithBias'
```

---
### `dwt`

```
network_g:
    type: dwt
    window_size: 8
    img_size: 64
    patch_size: 1
    in_chans: 3
    embed_dim: 180
    depths: [6, 6, 6, 6, 6, 6]
    num_heads: [6, 6, 6, 6, 6, 6]
    mlp_ratio: 2
    qkv_bias: true
    qk_scale: ~
    drop_rate: 0
    attn_drop_rate: 0
    drop_path_rate: 0.1
    ape: false
    patch_norm: true,
    use_checkpoint: false
    img_range: 1
    upsampler: 'pixelshuffle'
    resi_connection: '1conv'
```

---
### `edat`, `edat_light`

```
network_g:
    type: edat
    #type: edat_light
    window_size: 8
    img_size: 64
    patch_size: 1
    in_chans: 3
    embed_dim: 180
    depths: [6, 6, 6, 6, 6, 6]
    num_heads: [6, 6, 6, 6, 6, 6]
    squeeze_factor: 30
    mlp_ratio: 2
    qkv_bias: true
    qk_scale: None
    drop_rate: 0
    attn_drop_rate: 0
    drop_path_rate: 0.1
    ape: false
    patch_norm: true
    use_checkpoint: false
    img_range: 1
    upsampler: 'pixelshuffle'
    resi_connection: '1conv'
```

---
### `hat_s`, `hat_m`, `hat_l`

```
network_g:
    type: hat_m
    #type: hat_s
    #type: hat_l
    window_size: 16
    img_size: 64
    patch_size: 1
    in_chans: 3
    embed_dim: 96
    depths: [6, 6, 6, 6]
    num_heads: [6, 6, 6, 6]
    compress_ratio: 3
    squeeze_factor: 30
    conv_scale: 0.01
    overlap_ratio: 0.5
    mlp_ratio: 4
    qkv_bias: true
    qk_scale: ~
    drop_rate: 0
    attn_drop_rate: 0
    drop_path_rate: 0.1
    ape: false
    patch_norm: true
    img_range: 1
    upsampler: 'pixelshuffle'
    resi_connection: '1conv'
```

---
### `omnisr`

```
network_g:
    type: omnisr
    upsampling: 4 # value required, no defaults
    window_size: 8 # value required, no defaults
    num_in_ch: 3
    num_out_ch: 3
    num_feat: 64
    res_num: 5
    block_num: 1
    bias: true
    pe: true
    ffn_bias: true
```

---
### `esrgan`

```
network_g:
    type: esrgan
    num_in_ch: 3
    num_out_ch: 3
    num_feat: 64
    num_block: 23
    num_grow_ch: 32
```

---
### `span`

```
network_g:
    type: span
    num_in_ch: 3
    num_out_ch: 3
    feature_channels: 48
    bias: true
    img_range: 255
    rgb_mean: [0.4488, 0.4371, 0.4040] 
```

---
### `srformer_light`, `srformer_medium`

```
network_g:
    type: srformer_light
    #type: srformer_medium
    window_size: 16
    img_size: 64
    patch_size: 1
    in_chans: 3
    embed_dim: 60
    depths: [6, 6, 6, 6]
    num_heads: [6, 6, 6, 6]
    mlp_ratio: 2
    qkv_bias: true
    qk_scale: ~
    drop_rate: 0
    attn_drop_rate: 0
    drop_path_rate: 0.1
    ape: false
    patch_norm: true
    use_checkpoint: false
    img_range: 1
    upsampler: 'pixelshuffledirect'
    resi_connection: '1conv'
```

---
### `swinir_small`, `swinir_medium`

```
network_g:
    type: swinir_small
    #type: swinir_medium
    window_size: 8
    img_size: 32
    patch_size: 1
    in_chans: 3
    embed_dim: 60
    depths: [6, 6, 6, 6],
    num_heads=[6, 6, 6, 6],
    mlp_ratio: 2
    qkv_bias: true
    qk_scale: ~
    drop_rate: 0
    attn_drop_rate: 0
    drop_path_rate: 0.1
    ape: false
    patch_norm: true
    use_checkpoint: false
    img_range: 1
    upsampler: 'pixelshuffle'
    resi_connection: '1conv'
```