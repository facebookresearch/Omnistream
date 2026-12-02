# RL after VSFT: GRPO and on-policy distillation (OPD)

Both recipes continue a backbone's VSFT adapter (paper rows "VSFT + GRPO" and "VSFT + OPD") and run in cycles. Each
cycle is one Slurm job chain and starts from the previous cycle's adapter.

## One cycle

1. **Prompts.** All backbones share the prompt files of the Qwen3-Omni runs. GRPO uses the speaking-only,
   video-disjoint partitions that the Qwen3-Omni GRPO prepare stage writes (`rl/prompts/build_manifests.py`, from
   `data.input_jsonl` to `<output_root>/prompts/train_cycle_<n>.jsonl`). OPD uses one prompt file per cycle,
   `<output_root of opd_qwen3_omni.yaml>/prompts/opd_cycle_<n>.jsonl`.
2. **Rollouts.** The student samples a group of candidates per prompt and records the unwarped old-policy token
   log-probs. All three samplers write the same record format (`rl/rollouts.py`):
   * Qwen3-Omni: `rl/qwen3_omni/rollouts.py` (HF generate).
   * Gemma-4: `rl/gemma4/rollouts.py` (HF, batch 1, prompts encoded by the evaluation harness).
   * Nemotron: `rl/nemotron/rollouts.py` (vLLM on the merged policy, the evaluation's requests).
3. **Rewards (GRPO) or teacher scores (OPD).**
   * **GRPO.** gpt-oss-20b scores every candidate with `rl/rewards/judge.py`: exact and option rules, a
     per-requirement rubric, reference-anchored answer quality and a length guard, plus the multi-turn context check
     in `rl/rewards/context.py`. Qwen3-Omni runs judge replicas inside its job. Gemma-4 and Nemotron call the
     gpt-oss-20b grader server (`eval/slurm/serve_grader.sbatch`) through `rl/rewards/score_xtok.py`.
   * **OPD.** The frozen Qwen3-Omni-30B-A3B-Thinking teacher scores the student's answer tokens.
     `rl/teacher/score.py` handles the Qwen3-Omni student, which shares the teacher's tokenizer.
     `rl/teacher/score_xtok.py` handles Gemma-4 and Nemotron: it re-tokenizes the answer and maps teacher log-probs
     back over common character chunks with `rl/teacher/xtok_align.py`.
4. **Update.** `rl/examples.py` joins the rollouts with their rewards or teacher scores. Both objectives are in
   `rl/losses.py`:
   * `grpo_objective`: clipped surrogate on group-normalized advantages.
   * `opd_objective`: clipped surrogate with the per-token advantage `clamp(log pi_teacher - log pi_old)`.

   Each adds a k3 KL penalty to a frozen reference: the SFT adapter, or the cycle-start policy for Qwen3-Omni OPD.
   The trainers are `rl/qwen3_omni/train_grpo.py`, `rl/qwen3_omni/train_opd.py`, `rl/gemma4/train.py` and
   `rl/nemotron/train.py`. GRPO for Gemma-4 and Nemotron runs the same two trainers with the group advantage
   swapped in (`rl/grpo_xtok.py`).

## Commands

```bash
python -m rl.run --config configs/rl/opd_gemma4.yaml --cycle 1 --dry_run   # print the launcher command and paths
python -m rl.run --config configs/rl/opd_gemma4.yaml --cycle 1             # submit cycle 1
python -m rl.run --config configs/rl/opd_gemma4.yaml --cycle 2             # cycle 2, from cycle 1's update/adapter
```

`rl/run.py` only fills in the arguments of the existing launchers:

| Config | Launcher | Jobs |
|---|---|---|
| `grpo_qwen3_omni` | `python -m rl.submit submit --mode full --cycles N` | prepare (once), then rollouts + judge and update per cycle; always chains cycles 1..N |
| `opd_qwen3_omni`, `opd_gemma4`, `opd_nemotron` | `rl/slurm/submit_opd.sh CONFIG PROMPTS CYCLE_DIR POLICY` | rollouts, teacher scores, update (3 chained jobs) |
| `grpo_gemma4`, `grpo_nemotron` | `sbatch rl/slurm/grpo_xtok_cycle_1node.sbatch` | rollouts, judge rewards, update (one 8-GPU job) |

Defaults:
* CYCLE_DIR is `<data.output_root, or ${OMNISTREAM_WORKSPACE}/rl/<name>>/cycle_<N>`.
* POLICY is `__INITIAL__` for cycle 1 (meaning the config's `model.sft_checkpoint`), else `<cycle N-1>/update/adapter`.
* PROMPTS is the shared prompt file of cycle N.

Override them with `--cycle_dir`, `--policy` and `--prompts`. Smoke tests:
* The Qwen3-Omni GRPO pipeline takes `--mode smoke`.
* The other launchers read limits from the environment (`OPD_LIMIT`, `OPD_MAX_STEPS`, `GRPO_LIMIT`,
  `GRPO_MAX_STEPS`, `GRPO_GPUS`). See the headers of the scripts in `rl/slurm/`.

## Configs and paper rows

| Config | Paper row |
|---|---|
| `configs/rl/grpo_qwen3_omni.yaml` | Qwen3-Omni, VSFT + GRPO (one cycle, 78 optimizer steps) |
| `configs/rl/opd_qwen3_omni.yaml` | Qwen3-Omni, VSFT + OPD (cycle 3) |
| `configs/rl/grpo_gemma4.yaml` | Gemma-4-E4B-it, VSFT + GRPO (cycle 2) |
| `configs/rl/opd_gemma4.yaml` | Gemma-4-E4B-it, VSFT + OPD (cycle 1) |
| `configs/rl/grpo_nemotron.yaml` | Nemotron-3-Nano-Omni, VSFT + GRPO (cycle 3) |
| `configs/rl/opd_nemotron.yaml` | Nemotron-3-Nano-Omni, VSFT + OPD (cycle 3) |

Each config's header records the recipe, its hyper-parameters and the reasons for them. `model.sft_checkpoint` is
the backbone's VSFT adapter; point it at your run:
* Qwen3-Omni: the adapter after `sft/adapters/strip_thinker_prefix.py`.
* Gemma-4: the ms-swift checkpoint, or a copy of its adapter files.
* Nemotron: the checkpoint written by `sft/backbones/nemotron/train.sbatch`. Also set `student.initial_merged_dir`
  to its merged copy, which `eval/models/serve_nemotron.sh` builds.

## Layout

```
rl/
  run.py                 single entry point (one cycle of any config)
  submit.py              Qwen3-Omni GRPO pipeline (prepare, submit, promotion check)
  runtime.py             config loading, prompts, media, adapters and fingerprints shared by every stage
  rollouts.py            rollout record format, prompt selection, resume
  examples.py            rollouts + rewards / teacher scores -> training examples
  losses.py              grpo_objective, opd_objective, token log-prob helpers
  students.py            Gemma-4 / Nemotron student helpers for the cross-tokenizer stages
  grpo_xtok.py           GRPO update for Gemma-4 / Nemotron (the OPD trainers with group advantages)
  prompts/               video-disjoint prompt partitions per cycle (build_manifests.py)
  rewards/               judge rewards (GRPO)
  teacher/               teacher token scores (OPD)
  qwen3_omni/ gemma4/ nemotron/   per-backbone rollouts and update (+ student encoding for Gemma-4 / Nemotron)
  slurm/                 stage scripts
```
