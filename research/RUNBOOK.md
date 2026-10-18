# Internal Belief Consistency Reward (research pipeline)

Model: Qwen/Qwen3-4B-Instruct-2507 (4-bit NF4, thinking disabled).
GPU: RTX 4070 Laptop 8GB.

## Research question
Small LLMs encode tool-necessity in hidden states but do not act on it
(knowing-doing gap, arXiv:2605.14038 / 2605.09252). Can training make the
policy's actions consistent with its own probed belief — so the probe can
be discarded at deployment?

## Variables
- IV: reward scheme {none (base), task-only, task+consistency};
  prompt-format mixture {local, mixed}; probe {local, probe_mix};
  λ {0.3, 0.5}; optimizer {GRPO sampled, GRPO curated, DPO, SFT-verb};
  pair labels {probe belief, ground truth}; decision locus {weights,
  in-context}.
- DV: probe AUROC; belief-action mismatch; necessity-action error;
  accuracy; tool-call rate; missed-call; overuse.
- Controls: same model, prompts, greedy eval decoding, probe layer 21,
  paired eval items.

## Pipeline (base study)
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
KDG labels are given (free); W2T reuses the same sampled items + computed
labels -> ONE greedy gen per item each.

  `python eval_benchmark.py --tag base`                          (KDG 600 items)
  `python eval_benchmark.py --adapter out/grpo_cons/adapter --tag cons --pair_vs base`
  `python eval_benchmark.py --adapter out/grpo_cons/adapter --tag cons_w2t --w2t --kdg_per_class 0 --kdg_domain none`

--pair_vs gives PAIRED bootstrap CI on shared items (tighter than unpaired —
directly tests whether the adapter's improvement is significant).

## Mixed-format / probe-calibration variants
- `python probe_mix_data.py` -> extra held-out states (KDG/W2T/local)
- `python probe_mix.py`      -> out/probe_mix.pkl (mixed-domain probe)
- consmix  : grpo_train.py --lam 0.3 + 80 benchmark-format held-out prompts
- consmix2 : same prompts, but reward probe = probe_mix
- `python probe_states_mix.py` / `out/probe_extra_*.jsonl` carry true labels

## Falsification variants (why transfer fails)
- consmix3: `python curate_disagree.py` -> disagreement-curated prompts
  (action vs probe_mix belief), then `PYTHONUTF8=1 python grpo_train.py
  --lam 0.3 --tag consmix3 --data out/train_consmix3.jsonl` (OOM @160/250)
- consmix4: `python balance_curate.py` -> 104+104 direction-balanced set,
  then grpo_train.py --tag consmix4 --data out/train_consmix4.jsonl
- consmix5: `python build_dpo_pairs.py` -> 192 probe-belief pairs
  (scaffolded when base never samples a direction), then
  `PYTHONUTF8=1 python dpo_train.py --pairs out/dpo_pairs_clean.jsonl
  --out out/dpo_consmix5`
- consmix6: `python build_dpo_true.py` -> same pairs relabeled by TRUE
  necessity (needs `python label_varied.py` first for local 'ours' items),
  then dpo_train.py --pairs out/dpo_pairs_true.jsonl --out out/dpo_truelabel
- consmix7: `python build_sft_data.py` -> BELIEF-prefixed completions, then
  `PYTHONUTF8=1 python sft_train.py --data out/sft_pairs.jsonl
  --out out/sft_consmix7`

Each evaluated via:
  `python eval_benchmark.py --adapter out/<run>/adapter --tag consmixN --pair_vs base`

## Oracle bound (probe-routed actions, no training)
  `python eval_oracle.py --tag oracle --pair_vs base`
-> out/bench_oracle.jsonl (KDG 23.5%, W2T 13.3%; paired Δ −24.4 pts)

## Activation steering (probe direction, causal)
  `PYTHONUTF8=1 python steer_eval.py --phase causal`            # alpha sweep
  `PYTHONUTF8=1 python steer_eval.py --phase full --alpha 1.0 --tag steer10`
-> out/bench_steer10.jsonl (KDG 38.3%, W2T 14.2%; Δ −11.9pp, significant)
Steering hook: adds sign(belief)·α·ŵ to model.model.layers[20] output
(== hidden_states[21]); α in units of mean layer-21 activation norm
(≈50). α≤0.6 has zero effect; α=1.0 flips actions causally.

## Notes
- web_search is a dummy tool (returns "No results"); necessity is about the
  decision, not tool output. calculator executes real Python arithmetic.
- Probe: sklearn LogisticRegression on last-prompt-token hidden states,
  per-layer 5-fold CV AUROC; best layer (21) used for belief at train/eval.
- TRL GRPO/SFT/DPO on Windows needs PYTHONUTF8=1 (chat_template_utils bug).
- Saved pair prompts contain '�' where rebuilt prompts contain '—';
  normalize non-ASCII before joining labels (build_dpo_true.py does this).
- Eval stdout is buffered; domain markers appear only on completion —
  check GPU activity / process liveness instead of the log tail.
