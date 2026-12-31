# S2 Cross-Sensor Upgrade: 3-Seed `MLP-np` & `noBlue` Ablation (Zero ERA5)

**Validation rung:** `L2 relative (satellite thermal proxy only; NO field ground truth)` | **ERA5 used:** `False` | **Wall:** `130.23s`
**Chosen `otvdi_pred`:** `pc_opt_noblue_h1_mlp_np_3seed__s2_harm_lodo_n8a` (rule: within `+0.005` RMSE of `0.1986`, max `RawST dense wd`)
**Exact dates/rows:** `96` dates (`46,524` rows) = `10` overlap (`4,843` rows; `4,839` QA-paired with Landsat) + `86` S2-only (`41,681` rows)

## Exact `Δt=0d` Transfer (`10` dates, `n=4,839`, ZERO 2020–2021 in train)

| Mode | Model | RMSE | CCC | ρ | wd | `dense wd` | `RawST wd` | `RawST dense wd` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `s2_raw_n8a` | `pc_opt_h1_poly2_a100` | 0.2789 | 0.4805 | 0.5419 | 0.5415 | 0.2759 | 0.7864 | 0.5289 |
| `s2_raw_n8a` | `pc_opt_h1_lgbm` | 0.2081 | 0.6486 | 0.6413 | 0.6652 | 0.4440 | 0.6917 | 0.3167 |
| `s2_raw_n8a` | `pc_opt_h1_mlp_np_s42` | 0.2920 | 0.4592 | 0.5748 | 0.6435 | 0.4156 | 0.7445 | 0.5495 |
| `s2_raw_n8a` | `pc_opt_h1_mlp_np_3seed` | 0.2891 | 0.4593 | 0.5677 | 0.6496 | 0.3872 | 0.7473 | 0.5879 |
| `s2_raw_n8a` | `pc_opt_noblue_h1_mlp_np_s42` | 0.2298 | 0.6207 | 0.6365 | 0.7056 | 0.5104 | 0.7480 | 0.5161 |
| `s2_raw_n8a` | `pc_opt_noblue_h1_mlp_np_3seed` | 0.2358 | 0.6014 | 0.6265 | 0.7063 | 0.5001 | 0.7513 | 0.5559 |
| `s2_raw_n8a` | `blend_mlp3_lgbm` | 0.2324 | 0.5828 | 0.6159 | 0.6645 | 0.4410 | 0.7611 | 0.4939 |
| `s2_raw_n8a` | `blend_noblue_mlp3_lgbm` | 0.2138 | 0.6420 | 0.6418 | 0.6924 | 0.4798 | 0.7336 | 0.4308 |
| `s2_harm_lodo_n8a` | `pc_opt_h1_poly2_a100` | 0.2123 | 0.6032 | 0.6436 | 0.6743 | 0.4764 | 0.6218 | 0.4451 |
| `s2_harm_lodo_n8a` | `pc_opt_h1_lgbm` | 0.2033 | 0.6590 | 0.6462 | 0.6671 | 0.4205 | 0.6440 | 0.2905 |
| `s2_harm_lodo_n8a` | `pc_opt_h1_mlp_np_s42` | 0.2048 | 0.6566 | 0.6418 | 0.6596 | 0.4430 | 0.6378 | 0.5293 |
| `s2_harm_lodo_n8a` | `pc_opt_h1_mlp_np_3seed` | 0.2058 | 0.6527 | 0.6413 | 0.6736 | 0.4596 | 0.6425 | 0.5610 |
| `s2_harm_lodo_n8a` | `pc_opt_noblue_h1_mlp_np_s42` | 0.1980 | 0.6828 | 0.6724 | 0.6980 | 0.5014 | 0.6543 | 0.4543 |
| `s2_harm_lodo_n8a` | `pc_opt_noblue_h1_mlp_np_3seed` | 0.1988 | 0.6789 | 0.6729 | 0.6939 | 0.4891 | 0.6643 | 0.4648 |
| `s2_harm_lodo_n8a` | `blend_mlp3_lgbm` | 0.1997 | 0.6666 | 0.6619 | 0.6826 | 0.4557 | 0.6530 | 0.4094 |
| `s2_harm_lodo_n8a` | `blend_noblue_mlp3_lgbm` | 0.1986 | 0.6745 | 0.6713 | 0.6911 | 0.4630 | 0.6469 | 0.4275 |

## 3-Seed Mean ± Std (`s2_harm_lodo_n8a`, `Δt=0d`)

| Family | RMSE | `RawST wd` | `RawST dense wd` |
|---|---:|---:|---:|
| MLP-13 (with blue) | 0.2067±0.0019 | 0.6346±0.0079 | 0.5309±0.0587 |
| MLP-12 (noBlue) | 0.1993±0.0013 | 0.6588±0.0075 | 0.4655±0.0162 |

## Inference Speed (ms / 10k rows, CPU)

- `pc_opt_h1_poly2_a100`: `0.816` ms
- `pc_opt_h1_lgbm`: `124.785` ms
- `pc_opt_h1_mlp_np_1seed`: `19.596` ms
- `pc_opt_h1_mlp_np_3seed`: `58.734` ms
- `pc_opt_noblue_h1_mlp_np_3seed`: `58.605` ms
