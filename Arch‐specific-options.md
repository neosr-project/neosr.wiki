Bellow are all arch-specific options. The values listed here are the defaults. You don't need to change any of those values and should use the default [template configuration files](https://github.com/muslll/neosr/tree/master/options), unless you have a specific user-case.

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
    qk_scale: None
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
### `dat`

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
    qk_scale: None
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

```

---
### ``

```
network_g:
    type: 

```

---
### ``

```
network_g:
    type: 

```

---
### ``

```
network_g:
    type: 

```

---
### ``

```
network_g:
    type: 

```