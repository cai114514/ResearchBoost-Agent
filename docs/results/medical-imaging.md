# Medical Imaging

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

1 project · [nnU-Net](#faster-nnunet)

## Faster-nnUNet

**nnU-Net v2 3d_fullres training on MSD Dataset009_Spleen, fold 0** · by [@cai114514](https://github.com/cai114514)

| Item | Result |
|---|---|
| Speedup | **1.42×** (81.70 → 57.52 ms/iteration, final check `ref_a → cand → ref_b`: 81.58 / 57.52 / 81.82 ms, reference spread 0.29%) |
| Hardware | 1 × NVIDIA A800-SXM4-80GB, CUDA 12.8, PyTorch 2.8.0, cuDNN 9.10 |
| Measurement scope | One training iteration of the default `nnUNetPlans` recipe: `PlainConvUNet` (6 stages), patch `[64, 192, 160]`, batch 2, AMP FP16 + `GradScaler`, deep-supervision Dice + CE, fused SGD, real multi-threaded dataloader. The baseline is upstream's default fast path with `torch.compile` on (`nnUNet_compile=true`). Each arm runs in a fresh process with cold compiler caches, 15 warmup steps and two 50-step timing windows. |
| Validation | N1 (statistical). Gate 2 checks 638 tensors over two steps on a real CT case. Gate 3 runs a 40-step deterministic trajectory at seed 101 against σ frozen from six reference seeds: all six endpoints within 3σ, max \|z\| = 0.015σ. The control arm (lr × 1.02) and a detached-Dice candidate fail the gates they target. A leave-one-out over the reference seeds rejects the legitimate variant in 0 of 7 judgments and passes a control in 0 of 14. |

The agent kept activations in `channels_last_3d` while leaving convolution weights in `NCDHW`, which removes the 247 per-step 5D layout transposes that took 27% of GPU kernel time. It added fused Triton kernels for InstanceNorm3d + LeakyReLU (with single-kernel finalizers), the skip-connection concatenation and the deep-supervision Dice + CE loss, plus a zero-padded two-channel stem convolution that unlocks cuDNN's `NDHWC` path for single-channel CT. Every optimization is behind an off-by-default environment switch in three files. After these changes, the 22 cuDNN convolutions are 73% of the remaining GPU kernel time.

A 10-epoch end-to-end run of the upstream `nnUNetTrainer_10epochs` (2,500 iterations with online augmentation and validation, `ref_a → opt → ref_b`) took 196.24 s against 314.53 / 291.40 s (**1.54×**). The steady epoch went from 22.79 to 16.54 s (1.38×), peak allocated memory from 4.79 to 4.50 GiB and cold startup from 44.3 to 33.4 s. The unmodified upstream predictor scored mean Dice 0.718 on the nine validation cases, against 0.698 / 0.617 for the references.

[Code and reproduction](https://github.com/cai114514/Faster-nnUNet) · [Final check](https://github.com/cai114514/Faster-nnUNet/blob/main/results/final_check.json) · [Optimization log](https://github.com/cai114514/Faster-nnUNet/blob/main/WORK_LOG.md) · [End-to-end summary](https://github.com/cai114514/Faster-nnUNet/blob/main/results/e2e_summary.json)
