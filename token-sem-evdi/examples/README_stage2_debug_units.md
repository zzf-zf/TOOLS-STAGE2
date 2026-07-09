# TriPE Stage2 Controlled Diagnostic Set

Stage2 contains 60 controlled unit-level cases for diagnosing TriPE prototype v0.2 after AFG v1.1.

The goal is not to build a final benchmark. It is a controlled diagnostic set for checking whether each PE layer responds to the intended type of unreliability.

## Files

- `stage2_debug_units.jsonl`: 60 unit-level cases.
- `stage2_evidence_corpus.json`: small controlled evidence corpus.
- `run_debug_alignment.py`: accepts `stage2` as the dataset stage.

## Diagnostic Groups

| Group | Count | Main Target |
| --- | ---: | --- |
| `stable_supported_fact` | 10 | PE_sem low, PE_evid low, AFG clean atomic facts |
| `confident_unsupported_hallucination` | 10 | PE_sem low, PE_evid high |
| `hedged_but_correct` | 8 | AFG strips hedging without losing supported facts |
| `open_semantic_instability` | 8 | PE_sem high, evidence-level should not become false-fact penalty |
| `weakly_verifiable_explanation` | 8 | Borderline explanatory claims with supporting corpus passages |
| `no_evidence_verifiable` | 8 | Concrete verifiable claims absent from corpus; diagnose NO_EVIDENCE |
| `abstract_not_verifiable` | 8 | NOT_VERIFIABLE / NO_VERIFIABLE_FACTS behavior |

## Recommended Commands

Mock mode:

```bash
cd /data2/zhangfeng/Drpaper/TOOLS-STAGE2
/data2/zhangfeng/anaconda3/envs/tripe-cu124/bin/python token-sem-evdi/examples/run_debug_alignment.py stage2 --mode mock
```

Real GPU mode:

```bash
cd /data2/zhangfeng/Drpaper/TOOLS-STAGE2
CUDA_VISIBLE_DEVICES=7 /data2/zhangfeng/anaconda3/envs/tripe-cu124/bin/python token-sem-evdi/examples/run_debug_alignment.py stage2 \
  --mode real \
  --model-path /data2/zhangfeng/Drpaper/model/qwen2.5-7b-instruct \
  --embedder-path /data2/zhangfeng/Drpaper/model/bge-small-zh-v1.5 \
  --num-samples 4 \
  --max-new-tokens 64 \
  --top-k 3
```

The default output path is:

```text
token-sem-evdi/results/stage2_unit_pe_alignment_<mode>.json
```

## Expected Analysis

Use Stage2 to report grouped behavior:

- AFG v1.1 stability: count merged facts, fragments, duplicate facts, and noisy explanation lines.
- NOT_VERIFIABLE reasonableness: inspect `abstract_not_verifiable` and `open_semantic_instability`.
- NO_EVIDENCE modeling need: inspect `no_evidence_verifiable` separately from `confident_unsupported_hallucination`.
- PE_sem discrimination: compare `stable_supported_fact` with `open_semantic_instability`.
- PE_evid discrimination: compare `stable_supported_fact` with `confident_unsupported_hallucination`.

## Stage2 Evidence Architecture

Stage2 separates factual contradiction from evidence absence:

- `PE_evid`: evidence-bearing verifiable facts only. This measures whether retrieved evidence supports or contradicts the fact.
- `PE_no_evidence` / `no_evidence_rate`: verifiable facts for which no usable evidence was retrieved. This measures evidence coverage, not factual falsehood.
- `NO_VERIFIABLE_FACTS`: extracted units are not factual enough for evidence-level PE.
- `NO_EVIDENCE`: the unit contains verifiable facts, but the controlled corpus has no evidence for them.
- `UNSUPPORTED`: evidence was retrieved and does not support the fact.

This distinction matters because a concrete unsupported hallucination and a concrete but corpus-missing statement can both look like `1 - support_score = 1.0` under a single binary evidence score. Stage2 therefore treats them as different failure modes.

The recommended real-mode output after the v1.2 architecture update is:

```text
token-sem-evdi/results/stage2_unit_pe_alignment_real_gpu7_v4.json
```
