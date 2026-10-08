# Internal Belief Consistency Reward (research pipeline) (research pipeline)

Model: Qwen/Qwen3-8B (4-bit NF4, thinking disabled). GPU: RTX 4070 Laptop 8GB.

## Research question
Small LLMs encode tool-necessity in hidden states but do not act on it
(knowing-doing gap, arXiv:2605.14038 / 2605.09252). Can RL make the policy's
actions consistent with its own probed belief — so the probe can be discarded?

## Variables
- IV: reward scheme  {none (base), task-only GRPO, task+consistency GRPO}
- DV: probe AUROC; belief-action mismatch; necessity-action error;
      accuracy; tool-call rate; missed-call rate; overuse rate
- Controls: same model, prompts, decoding (greedy), fixed probe layer

## Pipeline
1. `python build_data.py`          -> out/items.jsonl (140), out/eval_items.jsonl (100)
2. `python gen_labels.py`          -> out/labels.jsonl  (necessity = no-tool success<0.5, k=4)
3. `python rollout_actions.py`     -> out/states.npz + out/actions.jsonl
4. `python probe.py`               -> out/phase1_result.json (AUROC, gap metrics)
5. `PYTHONUTF8=1 python grpo_train.py --lam 0.0 --tag task`   (ablation)
   `PYTHONUTF8=1 python grpo_train.py --lam 0.3 --tag cons`   (ours)
6. `python eval_final.py --tag base`                 (held-out eval, base)
   `python eval_final.py --adapter out/grpo_cons/adapter --tag cons`
   `python eval_final.py --adapter out/grpo_task/adapter --tag task`

## Post-training benchmark eval (real labels, larger n)
Fixes two limitations: small eval set (n=100 local) and no post-training
eval on the hard paper benchmarks. KDG labels are given (free); W2T reuses
the same sampled items + computed labels -> ONE greedy gen per item each.

  `python eval_benchmark.py --tag base`                          (KDG 600 items)
  `python eval_benchmark.py --adapter out/grpo_cons/adapter --tag cons --pair_vs base`
  `python eval_benchmark.py --adapter out/grpo_cons/adapter --tag cons_w2t --w2t --kdg_per_class 0 --kdg_domain none`

--pair_vs gives PAIRED bootstrap CI on shared items (tighter than unpaired —
directly tests whether the adapter's improvement is significant).

## Multi-seed runs (fix single-seed limitation)
Seed now fully controls run-to-run variance: random/np/torch seeds +
GRPOConfig(seed) for data order & generation.

  `python grpo_train.py --lam 0.3 --tag cons_s7  --seed 7`    (~40 min)
  `python grpo_train.py --lam 0.3 --tag cons_s42 --seed 42`   (~40 min)
  `python grpo_train.py --lam 0.3 --tag cons_s0  --seed 0`    (optional 4th)
  existing `grpo_cons` = seed 123  ->  gives 3-4 seeds total

then for each: `python eval_benchmark.py --adapter out/grpo_<tag>/adapter
--tag <tag> --pair_vs base`  (same KDG items -> paired stats across seeds).
Report per-seed mismatch + mean ± sd; improvement that holds across seeds
is publishable evidence, not a one-off.

## Notes
- web_search is a dummy tool (returns "No results"); necessity is about the
  decision, not tool output. calculator executes real Python arithmetic.
- Probe: sklearn LogisticRegression on last-prompt-token hidden states,
  per-layer 5-fold CV AUROC; best layer used for belief at train/eval.
- TRL GRPO on Windows needs PYTHONUTF8=1 (chat_template_utils bug).
