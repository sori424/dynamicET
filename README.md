# Retrieval-conditioned mechanism of entity rebinding in large language models

https://arxiv.org/pdf/2606.08644

This repository contains the code used for the experiments in the paper *A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models* EMNLP 2026 Main. We study how instruction-tuned Gemma and Llama models implement rebinding during dynamic state tracking.

We conduct our experiments in four steps:

- **Exp 1.** Interchange intervention in the residual stream at target tokens (Section 3)
- **Exp 2.** Path patching for circuit analysis (Section 4.1)
- **Exp 3.** Interchange intervention in attention patterns (Section 4.2)
- **Exp 4.** Binding ID intervention (Section 5)

## Installation

Use Python 3.11 in a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The core versions are PyTorch 2.7.1, TransformerLens 2.16.1, and Transformers
4.52.4. Install the appropriate PyTorch wheel for your GPU platform first if
needed. PyArrow is pinned to remain compatible with NumPy 1.26. Local BOXES
helpers live in `dynamicet_data`; `datasets` refers to the Hugging Face package.

## Experiment 2 — Corruption and pruning (Section 4.1)

### Path-patching discovery

The default `path_patching_shifted` rotates complete box–object pairs one sentence
to the left. The swap and query stay fixed. For example, A–apple, B–book, C–cup
becomes B–book, C–cup, A–apple. The correct answer is unchanged.

The optional `legacy_randomized` mode implements the earlier two-box loader's
sampling procedure. It samples two distinct replacement labels and two distinct
replacement objects, excluding the original labels and objects. It assigns them
in sentence order, writes the swap in that order, and preserves which assignment
is queried. It replaces a trailing answer stem with `Answer:` when present.
The correct answer changes. The object pool starts with the first and then
second objects across the requested examples, followed by the bundled object
vocabulary, with duplicates removed. The seed and example set both matter.

Both procedures appear in recovered code. The exact corruption used for the
original published Gemma score tensors remains unverified. These commands
run new experiments. They use separate output directories and differ in box
count and prompt formatting, so they do not isolate the effect of corruption.

```bash
MODEL_FOLDER=gemma9b RESULTS_DIR=results/gemma9b-shifted \
  bash exp2/run_path_patching.sh --counterfactual-mode path_patching_shifted

MODEL_FOLDER=gemma9b RESULTS_DIR=results/gemma9b-randomized \
  bash exp2/run_path_patching.sh --counterfactual-mode legacy_randomized \
  --num-boxes 2 --prompt-format raw --seed 20 --num-samples 100
```

For a controlled comparison, also pass `--num-boxes 2 --prompt-format raw`
to the shifted run. The two other local modes reverse the order of the two
swap assignments and the swap instruction. `same_objects` keeps the objects
and `new_swap_objects` substitutes two new objects while keeping box labels.
External JSONL data uses a separate loader. The legacy mode rejects `--datafile`.

### Reading results

Keep `path_patching_metadata.json` with the score tensors. New circuit JSON
reports copy the producer's `run_config` into `discovery_config` when available.
A missing configuration is reported as null. For external JSONL the file digest
identifies the input and the local corruption mode does not apply.
The historical top-level `counterfactual_mode` is an evaluation setting.
`evaluation_counterfactual_mode` is null for selection without model evaluation.
The legacy option applies to discovery only.

### Greedy pruning

Let C be the current score, T the score after removing one component, and t the
threshold. An accepted removal updates C before the next trial. The report's
`minimality_pruning.removal_rule` identifies the decision rule.

| Criterion | Metric | Remove when |
| --- | --- | --- |
| retention | Any | T ≥ C × t |
| minimality-py | mean_label_logit or mean_candidate_margin | C − T < t |
| minimality-py | Accuracy or probability | T > 0 and C / T − 1 < t |

The relative formula in Section 4.1 describes the last row for positive T.
The released Gemma evaluation used `minimality-py`, `mean_label_logit`, and
t = 0.01 logit units. The signed difference allows improvements and avoids
dividing by a possibly zero or negative logit. The separate retention rule
uses the threshold as a retained fraction for positive scores. For example,
use 0.99 for 99% retention.

Run the model-free checks with `python -m unittest discover -s tests -v`.
