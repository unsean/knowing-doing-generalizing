#!/bin/bash
# wait for Fase 0 completion, then launch Fase 1 immediately
cd "/c/BINUS SOCS/Semester 4/researchorion/research"
while ! grep -q "^DONE" out/log_prompt_eval.txt 2>/dev/null; do
  sleep 60
done
echo "fase0 done at $(date)" >> out/chain_log.txt
python dir_compare.py > out/log_dir_compare.txt 2>&1
echo "fase1 done at $(date)" >> out/chain_log.txt
