# Acceptance report — GigaChat 3.5 on Ascend A3

Community task: [Ascend/sglang#1456](https://github.com/Ascend/sglang/issues/1456)
Model: `ai-sage/GigaChat3.5-432B-A28B-base` (`GigaChat35ForCausalLM`)
PR: [sgl-project/sglang#54061](https://github.com/sgl-project/sglang/pull/54061)
Reproduction script: [`repro_gigachat35_a3.sh`](./repro_gigachat35_a3.sh)

## 1. Environment

| Item | Value |
|---|---|
| Hardware | Single Ascend A3 node, 16 dies (8 cards × 2, 64 GB/die) |
| Software | CANN 9.2.0, image `lmsysorg/sglang:main-cann9.2.0-a3`, `sgl-kernel-npu` 2026.11.0.post18 |
| Model | `ai-sage/GigaChat3.5-432B-A28B-base`, BF16 dequantized checkpoint (~808 GB) |
| Launch | `--tp-size 16 --mem-fraction-static 0.92 --attention-backend ascend --trust-remote-code --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph`, `SGLANG_NPU_USE_MLAPO=0`, default `page_size=128` |

## 2. Results and accuracy comparison

| Check | Result |
|---|---|
| Server start / BF16 weight load | OK — 456 s, 50.93 GB per rank, 243,840 KV tokens |
| Chat / completion smoke | Coherent: `The capital of France is` → ` Paris. Paris is a city...`; `1, 2, 3, 4, 5,` → ` 6, 7,` |
| **GSM8K 5-shot, 200 questions** (completion API, temperature 0) | **0.965** (193/200), 88.2 token/s, 314 s |
| Registered NPU test threshold | 0.90 |

Reference / comparison:

| Source | Harness | GSM8K |
|---|---|---|
| HF model card `ai-sage/GigaChat3.5-432B-A28B-base` | CoT + `math_verify` | 86.58 |
| SGLang docs benchmark (8×H100 SXM, FP8, TP8/EP8) | 5-shot chat harness, 1314 questions | 95.9% |
| **This NPU run (A3, BF16, TP16)** | 5-shot completion, 200 questions, T=0 | **96.5%** |

The NPU score matches the GPU 5-shot harness range (95.9% on H100 FP8 vs 96.5% on A3 BF16; 200-question
sampling noise is about ±3.5 pp). The model-card 86.58 uses a different CoT + `math_verify` harness.

## 3. Adaptation code and tests (in PR #54061)

- Model: allow `MHA_NPU` prefill / `MLA_NPU` decode; opt out of the fused split-qk-norm
  (`_disable_npu_fused_split_qk_norm = True`, same as Kimi-K3) so the gated RMSNorm keeps its
  low-rank sigmoid gate; honor the opt-out in the yarn branch of `forward_mha_prepare_npu`;
  reject `SGLANG_NPU_USE_MLAPO=1` at load time.
- Hybrid GDN: vendor layout bridges in `hardware_backend/npu/attention/gdn_kernel_bridge.py`
  (conv pool `[slots, window, channels]` ↔ vendor `[slots, channels, window]`; chunk state
  `[N,H,K,V]` ↔ pool/decode `[N,H,V,K]`; gating `[T,H]` → `[B,T,H]`; speculative verify args
  rejected with `NotImplementedError`).
- Tests:
  - `test/registered/npu/llm_models/test_npu_gigachat35.py` — GSM8K threshold 0.90, `full-test-16-npu-a3`
  - `test/registered/npu/basic_function/backends/test_npu_gdn_state_handoff.py` — kernel-level
    conv/SSM state handoff, `full-test-1-npu-a3`

## 4. Reproduction

Script: [`repro_gigachat35_a3.sh`](./repro_gigachat35_a3.sh)

```bash
bash repro_gigachat35_a3.sh \
  /root/.cache/modelscope/hub/models/ai-sage/GigaChat3.5-432B-A28B-base 30000
```

The script launches the server with the flags above, waits for `/v1/models`, runs the smoke
completion, then runs `sglang.test.run_eval --eval-name gsm8k --api completion --num-shots 5
--num-examples 200 --temperature 0 --max-tokens 512` (same harness as `GSM8KAscendMixin`).

## 5. Known limitations

- The NPU mamba radix cache resolves to `no_buffer` (needs `page_size=1`) while the Ascend attention
  kernels run at `page_size=128`; a `page_size=1` run produces NaN logits in decode, so this
  validation runs with `--disable-radix-cache`. Prefix caching needs follow-up; correctness does not depend on it.
- Upstream vendor bug `sgl-kernel-npu#1220` (mixed `has_initial_state` batch saves the wrong conv
  state) affects batched prefill; fix in `sgl-kernel-npu#1173`.
- Speculative decoding is not wired for hybrid GDN on NPU (bridge raises explicitly).

## 6. Skill usage

Used the `sglang-npu-adapter` skill from [Ascend/sglang `model_adapter_skills`](https://github.com/Ascend/sglang/tree/model_adapter_skills/.agents/skills/sglang-npu-adapter)
(commit `590d622e`) for the adaptation workflow: session init (`init-adapter-session.sh`), architecture
analysis (`probe_model_arch.py` / analysis report), strategy selection (`extend_existing`), two-stage
validation, GSM8K accuracy test, precision RCA (step 6.5: GSM8K 0.075 → 0.965 after the chunk-state
transposition fix), and the final report generated with `generate_report.py`.

Workspace artifacts: `adapter_state.json`, `task_plan.md`, `findings.md`, `progress.md`,
`output/analysis_report.md`, `output/test_result.json`, `output/test_report.md`,
`output/gsm8k_accuracy_result.json`, `output/root_cause.json`, `output/precision_rca_report.md`,
`output/GigaChat3.5.md`.

![sglang-npu-adapter workflow and session artifacts](./attachments/01_skill_workflow.png)

![generated GigaChat 3.5 adaptation report](./attachments/02_skill_report.png)

![precision RCA artifact](./attachments/03_skill_findings.png)
