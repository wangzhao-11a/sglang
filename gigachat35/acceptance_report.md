# Acceptance report — GigaChat 3.5 on Ascend A3

Community task: [Ascend/sglang#1456](https://github.com/Ascend/sglang/issues/1456)
Model: `ai-sage/GigaChat3.5-432B-A28B-bf16` (ModelScope BF16, 65 files / 54 safetensors / `867,511,277,059` bytes; HuggingFace FP8 counterpart is `ai-sage/GigaChat3.5-432B-A28B-base`)
PR: [sgl-project/sglang#54061](https://github.com/sgl-project/sglang/pull/54061)
Reproduction script: [`repro_gigachat35_a3.sh`](./repro_gigachat35_a3.sh)

## 1. Environment

### Latest on-device refresh (2026-12-29, `hidevlab1`, `sglang-npu-adapter` full gate)

| Item | Value |
|---|---|
| Hardware | Single Ascend A3 node (`hidevlab1`), 16 dies (`Ascend910_9392`, 8 cards × 2, `64 GB/die`) |
| Software | CANN `9.2.0`, `torch 2.13.0` / `torch_npu 2.13.0`, `transformers 5.19.0`, `sglang 0.5.21`, `sgl-kernel-npu 2026.11.0.post4` |
| Model | `ai-sage/GigaChat3.5-432B-A28B-bf16` (ModelScope BF16, `max_position_embeddings=262144`, YaRN `factor=8.0`, `rope_theta=100000`, 40 layers = 30 GDN + 10 MLA, `bfloat16`) |
| Launch | `--tp-size 16 --mem-fraction-static 0.92 --attention-backend ascend --trust-remote-code --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph`, `SGLANG_NPU_USE_MLAPO=0`, default `page_size=128` |

### Prior run (2026-12-03, `sgl-kernel-npu 2026.11.0.post18`)

- Image `lmsysorg/sglang:main-cann9.2.0-a3`, BF16 dequantized checkpoint (~808 GB): weight load `456 s`, `243,840` KV tokens, GSM8K 5-shot / 200q = **`0.965`** (`193/200`, `88.2 token/s`, `314 s`).

## 2. Results and accuracy comparison (2026-12-29 refresh)

| Check | Result |
|---|---|
| 1-NPU unit test (`test_npu_gdn_state_handoff.py`, `npu:0`) | **`Ran 2 tests in 31.040s, OK`** |
| Stage A: Dummy weights (`TP16`) | OK (~`60 s` ready, 0 errors, `dummy_inference.json` `passed`) |
| Step 5.5: `triton_op_replace.py` (`dry_run=false`) | Scanned `550`, `550 skip`, `0 replace` |
| Stage B: Real BF16 weights (`TP16`) | OK (~`230 s` ready; `load_weight=200.15 s`, `scheduler_e2e=213.62 s`, `243,200` KV tokens, 0 errors, `real_inference.json` `passed`) |
| Loaded HBM (16 dies, `65,536 MB` each) | min **`64,467 MB`**, avg **`64,626.2 MB`**, max **`64,815 MB`** |
| Chat / completion smoke (3/3) | `capital` → ` Paris. Paris is a city...` (`7.587 s`); `counting` → ` 6, 7, 8, 9, 10, 11, 12, 13, 14,` (`8.157 s`); `math` → ` 391` (`6.889 s`) |
| **GSM8K 5-shot, 200 questions** (`--api completion`, `T=0`) | **`0.965`** (`193/200`), `invalid=0`, **`105.196 tok/s`**, **`259.032 s`** (threshold `0.90` **PASS**) |
| Capacity `bs=16` (`max_new_tokens=128`, `T=0`) | **`16/16` ok**, wall `57.22 s`, `2,048` output tokens, **`35.79 tok/s`**, **P50 `57.208 s`**, **P99 `57.210 s`** |
| Long context `32k` (`32,017` prompt tok) | **PASS** (`8.897 s`, answered `fox`) |
| Long context `64k` (`64,017` prompt tok) | **PASS** (`12.95 s`, answered `fox`) |
| Long context `128k` (`125,009` prompt tok) | **PASS** (`24.569 s`, answered `fox`) |
| `check-step-complete.sh` quality gate | **Exit code `0`** (`ALL GATES PASSED`) |

Reference / comparison:

| Source | Harness | GSM8K |
|---|---|---|
| HF model card `ai-sage/GigaChat3.5-432B-A28B-base` | CoT + `math_verify` | 86.58 |
| SGLang docs benchmark (8×H100 SXM, FP8, TP8/EP8) | 5-shot chat harness, 1314 questions | 95.9% |
| Prior NPU run (2026-12-03, A3, BF16, TP16) | 5-shot completion, 200 questions, T=0 | **96.5%** (88.2 tok/s, 314 s) |
| **Refreshed NPU run (2026-12-29, A3, BF16, TP16)** | 5-shot completion, 200 questions, T=0 | **96.5%** (**105.196 tok/s**, **259.032 s**) |

The NPU score matches the GPU 5-shot harness range (95.9% on H100 FP8 vs 96.5% on A3 BF16; 200-question sampling noise is about ±3.5 pp). The model-card 86.58 uses a different CoT + `math_verify` harness.

## 3. Adaptation code and tests (in PR #54061)

- Model: allow `MHA_NPU` prefill / `MLA_NPU` decode; opt out of the fused split-qk-norm (`_disable_npu_fused_split_qk_norm = True`, same as Kimi-K3) so the gated RMSNorm keeps its low-rank sigmoid gate; honor the opt-out in the YaRN branch of `forward_mha_prepare_npu`; reject `SGLANG_NPU_USE_MLAPO=1` at load time.
- Hybrid GDN: vendor layout bridges in `hardware_backend/npu/attention/gdn_kernel_bridge.py` (conv pool `[slots, window, channels]` ↔ vendor `[slots, channels, window]`; chunk state `[N,H,K,V]` ↔ pool/decode `[N,H,V,K]` with defensive `cache_indices.clamp_min(0)` pad-slot guard; gating `[T,H]` → `[B,T,H]`; speculative verify args rejected with `NotImplementedError`).
- Cleanup: dropped leftover no-op `value_dim` edit in `python/sglang/srt/configs/gigachat35.py` (zero diff vs PR base `a5a5e3a71d`).
- Tests:
  - `test/registered/npu/llm_models/test_npu_gigachat35.py` — GSM8K threshold `0.90`, `full-test-16-npu-a3`
  - `test/registered/npu/basic_function/backends/test_npu_gdn_state_handoff.py` — kernel-level conv/SSM state handoff, `full-test-1-npu-a3`, `[Test Category] Basic Function`

## 4. Reproduction

Script: [`repro_gigachat35_a3.sh`](./repro_gigachat35_a3.sh)

```bash
# Download BF16 weights from ModelScope (not the FP8 -base repo):
# modelscope download --model ai-sage/GigaChat3.5-432B-A28B-bf16 --local_dir /data/models/ai-sage/GigaChat3.5-432B-A28B-bf16
bash repro_gigachat35_a3.sh \
  /data/models/ai-sage/GigaChat3.5-432B-A28B-bf16 8000
```

## 5. Known limitations

- The NPU mamba radix cache resolves to `no_buffer` (needs `page_size=1`) while the Ascend attention kernels run at `page_size=128`; a `page_size=1` run produces NaN logits in decode, so this validation runs with `--disable-radix-cache`. Prefix caching needs follow-up; correctness does not depend on it.
- Upstream vendor bug `sgl-kernel-npu#1220` (mixed `has_initial_state` batch saves the wrong conv state) affects batched prefill; fix in `sgl-kernel-npu#1173`.
- Speculative decoding is not wired for hybrid GDN on NPU (bridge raises explicitly).

## 6. Skill usage (`sglang-npu-adapter` on-device A3 refresh)

Re-executed the full `sglang-npu-adapter` workflow from [Ascend/sglang `model_adapter_skills`](https://github.com/Ascend/sglang/tree/model_adapter_skills/.agents/skills/sglang-npu-adapter) directly on `hidevlab1` (`16× Ascend910_9392`), passing `check-step-complete.sh` with **exit code `0`** across all steps (`0` → `1` → `2` → `3` → `4` → `5` → `5.5` → `5.6` → `6` → `6.5` → `7`).

Workspace artifacts (`/data/gigachat35_sglang/ws`): `adapter_state.json`, `task_plan.md`, `findings.md`, `progress.md`, `input/{environment,device_info,input_params,precision_context}.json`, `output/{model_arch_probe,reference_audit,output_summary,triton_replace_result,gsm8k_accuracy_result,capacity_raw,test_result,root_cause}.json`, `output/{analysis_report,test_report,precision_rca_report,GigaChat3.5}.md`, `output/fix.patch`, and `logs/{step0_init,unit_gdn_state_handoff,step6_capacity,gsm8k_run_eval,step7_generate_report,check_step_complete}.log` + `{dummy,real}_inference.json`.

![sglang-npu-adapter workflow and session artifacts](./attachments/01_skill_workflow.png)

![generated GigaChat 3.5 adaptation report and capacity matrix](./attachments/02_skill_report.png)

![precision RCA artifact](./attachments/03_skill_findings.png)
