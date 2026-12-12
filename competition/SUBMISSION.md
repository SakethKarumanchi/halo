# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `async-rl`
- Reference row (optimization tracks): `mistral-small-4-offline-grpo-ep8`
- Best-use tracks: `modal`
- Team lead: @SakethKarumanchi
- Branch of the public fork that holds the final code: `st-mistral`

## What changed and why

The base is Halo at `db5cca3f`, the manifest's `base_commit`, and the head is this branch, measured at `bc52f4d5`. In the base, offline GRPO scored every row of a Mistral Small 4 batch on its own, because its rules for packed rows turned away models whose queries are scaled by position. Mistral Small 4's scale reads `position_ids`, which a packed row restarts at every row, so each row keeps the scale it would get alone. I admitted these models and made offline GRPO score each batch as one varlen forward, then took out costs around the fp32 master weights the reference row keeps.

Methods 1 and 4 aren't bit equal to the base, and `HALO_OFFLINE_GRPO_PACKED=0` and `HALO_ADAMW_FP32_FUSED=0` bring back their base paths.

| # | Method | Commit | First push (UTC) |
|---|---|---|---|
| 1 | Offline GRPO scores each batch as one packed varlen forward | `033b2fb0` | Dec 10, 22:06:44 |
| 2 | Packed rows admit the query scaled models Mistral Small 4, Ministral 3 and Devstral Small 2 | `8bed4dd6` | Dec 11, 02:12:57 |
| 3 | Scoring resolves its backbone and output projection once per model | `22842ef1` | Dec 11, 02:59:17 |
| 4 | AdamWBF16 steps fp32 parameters in its fused Triton kernel | `671bdd7f` | Dec 11, 10:18:08 |
| 5 | The expert cast's gradient widens in one vectorized launch | `5ffe302f` | Dec 11, 11:07:19 |
| 6 | Liger's RMSNorm compiles once for every token count | `1ad54b72` | Dec 11, 12:09:45 |
| 7 | A packed GRPO micro batch carries its flash varlen set | `9830259b` | Dec 11, 21:52:16 |

## Result

The kit, Halo's reference benchmarks, ran the reference row once per side as a preview through the organizers' `competition/relaxed_repeats.py`, on 8x NVIDIA B300 on Modal with the Halo 1.3.0 Blackwell image, for 100 steps at seed 42, with the port range set to 32768 60999 on both sides. Its `result.json` and logs are in [`competition/artifacts/mistral-small-4-offline-grpo-ep8/`](artifacts/mistral-small-4-offline-grpo-ep8/). The head trains more than 7.4 times as many samples per second per GPU as the base.

| Point | Base samples/s/GPU | Head samples/s/GPU | Speedup | Base peak GiB | Head peak GiB |
|---|---|---|---|---|---|
| seq 6k, batch 8 | 1.6026 | 11.8998 | 7.425 | 240.82 | 233.19 |

A one repeat preview computes three of the reference row's four checks, and `finite_loss`, `batch_digests` and `step1_loss` all passed. The fourth, `loss_mean`, compares launches with one another, so it needs more than one repeat per side and the preview doesn't compute it. The kit marks every preview as not a judged result, and that notice is the single entry in the failed list of `result.json`, so the file's pass field reads false and the kit exited with code 1 without a result block. The commits after `bc52f4d5` change only `competition/`.

## How to reproduce

```bash
# run.command, in a checkout of base_commit and in this one, each run with its own --root <dir> added
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8

# the preview that produced the figures above, with relaxed_repeats.py saved outside the checkout
git show f46dfdbb0bd1217101ed308fd449485d0602d01e:competition/relaxed_repeats.py > <scratch>/relaxed_repeats.py
sysctl -w net.ipv4.ip_local_port_range="32768 60999"
python <scratch>/relaxed_repeats.py preview run mistral-small-4-offline-grpo-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 1 --root /tmp/ref --out /tmp/kit-out
```

Both run in the Halo 1.3.0 Blackwell image on 8 GPUs, with `REF_MISTRAL4_BF16` set to the bf16 conversion of the model's pinned revision.

## What it builds on

- [Kasempiternal](https://github.com/Kasempiternal/halo), `d343a0e31b` and `43523a6d94` of Dec 6: packed varlen offline GRPO with flash varlen offsets and cached lookups. I admitted the query scaled models such as Mistral Small 4 and made packing the default.
- [Droptops](https://github.com/Droptops/halo), `154cc5c8c3` and `eca44812c7` of Dec 6: packed varlen offline GRPO with precomputed varlen arguments. I added packing for a MoE under EP.
- [valtteri-hashlist](https://github.com/valtteri-hashlist/halo), `37ab07b204` of Dec 9: a packing gate with prebuilt `cu_seq_lens`. I added packing for a MoE under EP.
- [solumos](https://github.com/solumos/halo), `f637c0aa98` of Dec 2: fp32 AdamWBF16 updates in a fused Triton kernel. I added them to Halo's own kernel with the clip scale inside.
- [mevlanayalcin](https://github.com/mevlanayalcin/halo), `f71e44f460` of Dec 6: the clip scale inside AdamWBF16 on one GPU. I added it for fp32 parameters.
- [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause, read at `1a1d9cd` of Dec 10: fused AdamW in one fp32 pass. I added that pass to Halo's kernel.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), MIT, read at `864c79c` of Dec 10: RMSNorm kernels unspecialized on the token count. I added the same to Liger's RMSNorm.

No code was copied from any of them.

## Limits

The methods change nothing under context or pipeline parallelism, or on a model the packed row rules refuse. Methods 4 and 5 need fp32 master weights, and method 7 a flash attention backend. The reference row has one point, seq 6k at batch 8.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SakethKarumanchi, 2026-12-01
