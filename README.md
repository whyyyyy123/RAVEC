# RAVEC

**Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning**

RAVEC learns when to stop and which original assistant prefix and suffix budget to use next. The outcome selector scores each valid completion once. Supervision follows the answer selected from the updated pool, including accepted repairs and accepted errors. The controller combines estimated repair and damage probabilities with a finite-horizon value model to score each feasible action.

## Quick check

Run from the project root with Python 3.11 or newer.

```bash
python -m pip install -e .
bash scripts/verify.sh
```

The tests exercise prefix boundaries, feasibility masks, selection ties, cloned parents, conditional supervision, budget relabeling, fitted backups, calibration, checkpoint loading and paired inference statistics. They run without downloading checkpoints.

## Prepare models and inputs

Install the generation and selector dependencies with `python -m pip install -e '.[gpu]'`. Source `scripts/env.sh` from the root to configure the shell. Set the generator and frozen scalar selector in `configs/runtime.json`. The dense operation ledger supports Qwen2, Qwen3 and Llama decoder configurations. The default generator is Qwen3-8B. Set `thinking_terminator` to an empty string for ordinary instruction formats.

To train the shared selector, supply independent response files with one JSON object per line containing `question_id`, `prompt`, `text` and binary `correct`. Keep the three question sets disjoint.

```bash
source scripts/env.sh
python scripts/train_selector.py --train "$ORM_TRAIN" --validation "$ORM_VALIDATION" \
  --calibration "$ORM_CALIBRATION" --output runs/selector
```

The selector script trains rank-16 attention LoRA and an endpoint head on Qwen3-0.6B. It selects by validation BCE, calibrates the score and writes the merged model to `runs/selector/merged`. Set `selector_temperature` to the temperature in `runs/selector/training.json`.

Each task line contains a unique string `id`, `prompt`, `benchmark` and `domain` (`math`, `choice` or `code`). Use an optional `c0` field for the frozen model–task baseline cost. Otherwise the paired initial attempt and selector determine the baseline per instance. One cost unit equals 1,000 generator decode operations at context length 2,048. Choose a common initial cap that fits the hard operation and token budgets. Keep references in separate files.

## Collect and label

Set `DATA` to a directory containing train, calibration and validation JSONL files with distinct question IDs. For a short model check, use a small subset first. The following commands use exact string or rational-number grading with separate reference records containing `id` and `answer`.

```bash
for split in train calibration validation; do
  out="runs/$split"
  python -m ravec.cli collect --config configs/runtime.json \
    --tasks "$DATA/$split.jsonl" --output "$out"
  python scripts/grade_exact.py --references "$DATA/$split.refs.jsonl" \
    --candidates "$out/candidates.jsonl" --output "$out/labels.jsonl"
  python -m ravec.cli attach-labels --bank "$out/transitions_unlabeled.pt" \
    --labels "$out/labels.jsonl" --output "$out/bank.pt"
done
```

For symbolic math and code, replace the grading command with the official checker. Run generated programs in an isolated benchmark environment. Return one `id` and binary `correct` per candidate. The join uses the pre- and post-action selected IDs. Invalid pools receive zero correctness. Generation never reads the reference file.

## Fit the controller

```bash
python -m ravec.cli train --train runs/train/bank.pt \
  --calibration runs/calibration/bank.pt --validation runs/validation/bank.pt \
  --config configs/train.json --output runs/controller
```

The initial bank uses two independent parents per question and two suffixes for each feasible action. The loss weights each parent equally and counts reliability once. The default fit uses absolute supervision. Set `centered_weight` to 0.2 in a separate training configuration to add the action-contrast loss using the same bank. Each fitted stage retains shorter horizons, recomputes successor feasibility and costs under compatible budgets, and freezes its backup targets. Temperature fitting precedes the final linear Q refit.

For each of the three aggregation rounds, run `collect` on the training questions with `--controller runs/controller/controller.pt`, a fresh seed and a new output directory. Reached visits are sampled by domain and expanded once per action. Grade and attach labels as above. Append each round with `python scripts/merge_banks.py --inputs "$PREVIOUS_BANK" "$ROUND_BANK" --output "$NEXT_BANK"` and refit with the cumulative training bank. Keep one generator, selector and cost convention per bank. Collection and fitting hold the active bank in memory. For larger runs, collect question shards separately.

## Select a price and evaluate

Compute the validation price curve with the fitted controller. The target must lie inside the observed cost range.

```bash
for price in 0 0.005 0.01 0.02 0.05; do
  python -m ravec.cli evaluate --config configs/runtime.json --methods ravec \
    --tasks "$DATA/validation.jsonl" --controller runs/controller/controller.pt \
    --price "$price" --replicates 1 --output "runs/prices/$price"
done
python scripts/select_price.py --decisions runs/prices/*/decisions.jsonl \
  --target-c0 2.4 --output runs/policy.json
python -m ravec.cli evaluate --config configs/runtime.json --tasks "$DATA/test.jsonl" \
  --controller runs/controller/controller.pt --policy runs/policy.json \
  --methods single bon ravec --replicates 1 --output runs/test
```

The runtime retains token offsets near 25%, 50% and 75% plus the root. A padded controller pass is charged only when a feasible decision exists. STOP ends the run at nonpositive value. Prefix replay, suffix generation, endpoint features, selector scoring and executed controller passes contribute to the ledger. The backend replays retained prefixes and uses the KV cache within a continuation. The hard mask reserves the configured maximum selector context. Invalid attempts consume generation costs and preserve the incumbent.

`decisions.jsonl` records returned answers, costs and traces. Grade `candidates.jsonl` offline and run `python scripts/aggregate_runs.py --decisions runs/test/decisions.jsonl --labels runs/test/labels.jsonl --output runs/test/summary.json` for paired question-cluster intervals against best-of-N. Additional policy names are `root` and `greedy`.

Submit `scripts/collect.slurm`, `scripts/train.slurm` and `scripts/eval.slurm` with `sbatch` from the project root after activating the environment. Set `TASKS` for collection, `TRAIN_BANK`, `CALIBRATION_BANK` and `VALIDATION_BANK` for fitting, and `TASKS`, `CONTROLLER` and `PRICE` for evaluation. Use a distinct `RUN_OUTPUT` for each job.

## Inspect controller decisions and costs

```bash
source scripts/env.sh
python scripts/evaluate_controller.py --controller runs/controller/controller.pt \
  --bank runs/validation/bank.pt
python scripts/summarize_costs.py runs/test/decisions.jsonl
```

The controller report computes Brier scores and expected calibration error for reliability, repair and damage on their respective supported labels. Each parent contributes equal weight within its branch. The ranking diagnostic compares the highest predicted immediate gain with a uniform action on the same parent, averaging visits within each question first.

The cost report groups traces by benchmark and method. It separates generation and prefix replay, endpoint features, selector calls and controller passes. Each component is divided by the total baseline cost in its group. The maximum accounting error measures the difference between the reconstructed and recorded charges per episode.
