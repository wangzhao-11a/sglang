# Acceptance Report — Ling-3.1-flash on Ascend A3

Community task: [Ascend/sglang#1455](https://github.com/Ascend/sglang/issues/1455)  
Model: `inclusionAI/Ling-3.1-flash` (`BailingMoeV3ForCausalLM` / `bailing_hybrid`, FP8 E4M3FN block-`[128,128]`, 535 GB)  
PR (draft): [sgl-project/sglang#55219](https://github.com/sgl-project/sglang/pull/55219)  
Reproduction script: [`repro_ling31_a3.sh`](./repro_ling31_a3.sh)

## 1. Environment

| Item | Value |
|---|---|
| Hardware | Single Ascend A3 node (`hidevlab1`), 16 dies (`Ascend910_9392`, 8 cards × 2, `64 GiB/die`) |
| Software | CANN `9.2.0`, image `sglang:cann9.2.0-a3-B060`, `torch 2.13.0` / `torch_npu 2.13.0`, `transformers 5.19.0`, `sglang 0.5.21` |
| Code | Branch `feat/ling31-a3-prep` based on `6c552cc0f1`, HEAD `4e3be502e9` (7 commits, 14 files, `+755/-20`; zero CANN / `sgl_kernel_npu` operator edits) |
| Model | `inclusionAI/Ling-3.1-flash` (72 layers = 63 KDA + 9 gated-MLA, `hidden_size=4096`, `num_experts=512`, `top_k=8`, `moe_intermediate_size=1280`, `routed_scaling_factor=2.5`, `max_position_embeddings=262144`, `rope_theta=6000000`, `rope_scaling=null`, FP8 E4M3 `[128,128]`) |
| Launch | `--tp-size 2 --pp-size 8 --mem-fraction-static 0.85 --attention-backend ascend --trust-remote-code --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph`, `ASCEND_USE_FIA=1`, `SGLANG_NPU_USE_MLAPO=0`, `SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=0`, `SGLANG_DISABLE_NPU_FUSED_SPLIT_QK_NORM=1`, `SGLANG_NPU_BLOCK_FP8_DEQUANT_BF16=1`, `SGLANG_DISABLE_TRITON_NORM_GATE=0` |

Parallelism note: `moe_intermediate_size=1280` is divisible by block size `128` only for `tp ∈ {1, 2, 5, 10}`, so a single 16-die A3 node uses `--tp-size 2 --pp-size 8`.

## 2. Results and Accuracy Comparison

| Check | Result |
|---|---|
| 1-NPU unit test (`test_arch22_block_fp8.py`, `npu:0`) | **`Ran 3 tests in 27.629s, OK`** (E4M3 LUT `256/256`, 2D/3D padded dequant `max_diff=0.0`, MoE 5× bit-exact vs FP32 ref `mean=3.5e-5, max=3.66e-4`) |
| Stage A: Dummy weights (16-layer BF16 override, `TP2×PP8`) | **PASS** (`55.07 s` ready, `dummy_inference.json` `passed`; caught & fixed missing `NPUUnquantMoEMethod` import in `moe_runner/ascend.py`, commit `4e3be502e9`) |
| Step 5.5: `triton_op_replace.py` (`dry_run=false`) | Scanned `550`, `550 skip`, `0 replace` |
| Stage B: Real 535 GB FP8 weights (`TP2×PP8`) | **PASS** (`550.57 s` ready; `load_weight=502.48 s`, `kv_cache_allocation=18.00 s`, `scheduler_e2e=519.94 s`, `max_total_num_tokens=3,750,272`, `context_len=262,144`) |
| Loaded HBM (16 dies, `65,536 MB` each) | min **`41,732 MB`** (PP0), avg **`54,974.4 MB`**, max **`60,153 MB`** (PP7) |
| `B=1` determinism gate (4 prompts × 2 runs, `max_new_tokens=64`, `T=0`) | **`4/4 BIT-EXACT`** (`max_lp_diff = 0.00000000` on `idx=7,8,9,12`) |
| Chat / completion smokes (3/3) | `capital` → `B.Paris` (`11.212 s`); `counting` → `6, 7` (`11.422 s`); `math` → `391` (`11.215 s`) |
| **GSM8K 5-shot, 200 questions** (`few_shot_gsm8k.py`, `parallel=16`, `max_new_tokens=512`, `T=0`) | raw **`0.845`** (`169/200`, threshold `0.80` **PASS**), first-`####` **`0.915`** (`183/200`), semantic **`0.925`** (`185/200`), `invalid=0.000`, `13.228 tok/s`, `2,288.270 s` |
| Capacity `bs=16` (`max_new_tokens=128`, `T=0`) | **`16/16` ok**, wall `124.58 s`, `2,048` output tokens, **`16.44 tok/s`**, **P50 `124.573 s`**, **P99 `124.575 s`** |
| Long context `32k` (`28,645` prompt tok) | **PASS** (`17.102 s`, answered `(b) fox`) |
| Long context `64k` (`57,273` prompt tok) | **PASS** (`20.565 s`, answered `The quick brown fox...`) |
| Long context `128k` (`111,843` prompt tok) | **HTTP 200** (`28.305 s`, zero OOM; `max_tokens=16` truncated the CoT sentence before emitting `fox`) |
| `sglang-npu-adapter` `check-step-complete.sh` | **Exit code `0`** (`ALL GATES PASSED`) |

### Reference Comparison

| Source | Hardware & Harness | GSM8K |
|---|---|---|
| PR `#62130` reference | 8× Ascend 950DT (A5), `TP2×PP4`, `ASCEND_USE_FIA=1` | `0.970` (`194/200`), `70.69 tok/s`, `484.45 s` |
| **This A3 run (`4e3be502e9`)** | **16× Ascend910_9392 (A3), `TP2×PP8`, `ASCEND_USE_FIA=1`, `few_shot_gsm8k.py` (`T=0`)** | **`0.845` raw (`169/200`) / `0.915` first-`####` (`183/200`) / `0.925` semantic (`185/200`)** |

Breakdown of the 31 raw mismatches (`169 + 14 + 2 + 15 = 200`):
- **14 false negatives** from `few_shot_gsm8k.py` missing `"\n\n"` as a stop token and extracting `numbers[-1]`: the model emitted exact `#### <gold>` (`idx=[9, 19, 40, 44, 60, 83, 87, 93, 139, 145, 151, 152, 192, 194]`) before continuing with follow-up prompts until hitting 512 tokens.
- **2 semantic matches** without `####` (`idx=111`, `gold=16`; `idx=199`, `gold=7500`).
- **15 real reasoning/rounding differences** (`idx=[8, 12, 13, 29, 46, 102, 103, 119, 125, 136, 157, 159, 163, 174, 186]`).

## 3. Adaptation Changes (`6c552cc0f1..4e3be502e9`, 7 commits, 14 files, `+755/-20`)

All changes live in Python (zero CANN / `sgl_kernel_npu` operator edits); A2/A3 (`arch22`) block-FP8 logic is isolated in `python/sglang/srt/hardware_backend/npu/quantization/arch22_block_fp8.py` with env vars registered in `srt/environ.py`:

1. `2677311546` — Port PR `#62130` & `#62101` (`resolve_bailing_mla_rope`, `NPUSwigluStepAndMul`, `AscendKDAAttnBackend` padding/cache handling, `--pp-size > 1` MLA projection skip).
2. `6c5bfd373b` — Guard `rope_scaling is not None` in `DsV3MLA`.
3. `dd046276e1` — A3 FP8 E4M3 256-entry LUT dequant (`uint8` `index_select`) + active-expert BF16 `npu_grouped_matmul` MoE.
4. `ee437eb5a3` — Apply `routed_scaling_factor=2.5` and FP32 accumulation in A3 block-FP8 MoE.
5. `09eb8dd967` — Refactor: isolate `arch22_block_fp8.py`, register `WEIGHT_LOADER_V2_SUPPORTED` & `srt/environ.py`, and replace nondeterministic FP32 `index_add_` MoE combine (localized via 16-rank tensor dump bisect to `model.layers.4.mlp.experts`) with collision-free `index_copy_` + `.view(T, K, H).sum(dim=1)` → **`4/4 BIT-EXACT`**.
6. `78ee833a88` — Add `python/sglang/test/ascend/test_arch22_block_fp8.py` and record A3 validation results in `test_npu_ling_3_1_flash.py`.
7. `4e3be502e9` — Fix missing `NPUUnquantMoEMethod` import in `python/sglang/srt/layers/moe/moe_runner/ascend.py:184` caught during Stage A unquantized dummy boot.

## 4. Reproduction

```bash
bash repro_ling31_a3.sh /data/models/inclusionAI/Ling-3.1-flash 30000
```

## 5. Known Limitations

- **FP8 dummy init on `arch22`:** Upstream `sglang/srt/model_loader/weight_utils.py:2035` casts FP8 dummy parameters via `.to(torch.float16)`, raising `aclnnInplaceCopy 561103` on Ascend910_9392 (log preserved at `evidence/logs/dummy_run_fp8_561103.log`). Stage A therefore used `--json-model-override-args '{"quantization_config": null, "num_hidden_layers": 16}'`.
- **Radix cache:** Disabled (`--disable-radix-cache`) because the NPU mamba-radix strategy resolves to `no_buffer` (requires `page_size=1`) while Ascend attention kernels default to `page_size=128`.
- **GSM8K stop-token caveat:** `few_shot_gsm8k.py` omits `"\n\n"` and uses `numbers[-1]`, causing 14 false negatives on exact `#### <gold>` answers.
- **Test filename alignment before PR merge:** Reconcile draft PR `#55219`'s placeholder `test_npu_ling31_flash.py` with `test_npu_ling_3_1_flash.py` before pushing.

## 6. Skill Usage (`sglang-npu-adapter`)

Executed the full `sglang-npu-adapter` workflow from [Ascend/sglang `model_adapter_skills`](https://github.com/Ascend/sglang/tree/model_adapter_skills/.agents/skills/sglang-npu-adapter) directly on `hidevlab1` (`16× Ascend910_9392`), passing `check-step-complete.sh` with **exit code `0`** across Steps `0`–`7`.

![sglang-npu-adapter workflow and session artifacts](./attachments/01_skill_workflow.png)

![generated Ling-3.1-flash adaptation report and capacity matrix](./attachments/02_skill_report.png)

![precision and determinism RCA artifact](./attachments/03_skill_findings.png)
