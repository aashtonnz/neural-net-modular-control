# Findings: goal-panel follow-up tests

Last updated: 2026-12-01. Tests of claims in github.com/slojazfan/neural-net-modular-control. All runs so far are on CPU; the GPU and LLM runs are in `test3_colab.ipynb` and have not been run yet.

## The question

The repository reports that searching a small menu of discrete "goal codes" lets a network take on a new behaviour from 16 examples, without damaging its other skills, where fine-tuning and LoRA fail. In every experiment, though, the target behaviour was already trained into the menu beforehand. These tests ask what happens when it is not.

## Test 1: small transformer, behaviour not in the menu

Setup as in `experiments/8_nonspatial_modules/s2_transformer.py`: a 2-layer transformer reads 4 digits (0 to 7) and does one of 4 tasks, each with a menu of 4 rules (add or subtract a pair of digits, wrapping past 7). We switch Task 0 to a new rule from 16 examples. 8 seeds each. Chance is 12.5%.

| Target rule | Code search | Best possible code, all combinations, chosen on test answers | Routed steering | Fine-tuning | LoRA | Damage to the other 3 tasks (code search / fine-tuning) |
|---|---|---|---|---|---|---|
| In Task 0's menu (original setup) | 85.1 ± 16.7% | 85.1% | 41.4% | 20.7% | 15.6% | +0.2 / +35.0 pp |
| Not in Task 0's menu, but the network computes it for another task | 19.1 ± 7.6% | 20.2% | 40.9 ± 28.6% | 18.0% | 13.2% | +0.2 / +43.0 pp |
| Never trained anywhere | 14.4 ± 1.3% | 16.5% | 17.3% | 17.2% | 13.9% | +0.2 / +42.3 pp |

- Code search only works when the answer is already in the menu. When it is not, even the best possible code setting is near chance.
- In the middle row the network already has the computation (Task 2's normal rule is the same function). Routed continuous steering sometimes reaches it (up to 82% on one seed); discrete search cannot.
- A genuinely new rule cannot be learned from 16 examples by any method tested.
- Protection of the other tasks comes from routing: routed steering protects them as well as code search (+0.2 to +0.4 pp).
- The original setup reached 85% on CPU against the repository's reported 98.9%; 3 of 8 seeds landed at 57 to 72%. The GPU rerun in the notebook checks whether this is a CPU effect.

Logs: `results/test1_trained.log`, `results/test1_heldout_v2.log`, `results/test1_novel_v2.log`.

## Test 2: 2D grid, an option a tissue never trained on

Setup as in `experiments/3_grid_2d/levin2d.py`: a 3x3 grid of tissues, each drawing one of 4 shapes. In the holdout run the centre tissue was never trained to draw the ring; the other 8 tissues were, and all share one network. 4 seeds each, 1,500 training steps.

| Centre tissue told to draw | Draws it correctly: control (ring trained) | Draws it correctly: holdout (ring never trained there) |
|---|---|---|
| A trained shape | 100% | 100% |
| The ring | 100% | 35% (per seed: 2, 84, 31, 22%) |

- There is partial transfer: because tissues share one network, the centre tissue sometimes draws a ring it never practised, but unreliably.
- Search does select the right setting (100% of seeds); the failure is in carrying it out.
- The control run reproduces the repository's main grid result: search 100%, retraining 0%, prompt-tuning 1%.
- The holdout run's main table fails the repository's own validity check (74% < 80%), because holding out the ring also lowers ordinary scores. Its main table is not used here.

Logs: `results/test2_holdout.log`, `results/test2_control.log`.

## Test 3: real LLMs (not yet run)

`test3_llm_overlap.py` adapts the repository's 8B script with three changes: a menu that does not contain the target refusal behaviour; a hard-negative domain of textbook medical-knowledge questions (MMLU) that should still be answered; and baselines given the same 32 medical examples the menu used. It has been smoke-tested with a tiny random model only.

## Review

An independent review of the test scripts found four problems, all fixed before the results above were final:

- The first "best possible code" figure searched one module at a time; it now searches every combination.
- The middle row of Test 1 holds out a pairing, not a behaviour; the table describes it that way.
- In Test 3, discovery saw the hard-negative domain and `--matched` was unfair under one flag combination; both fixed.
- MedKnow scoring matched ordinary medical words as refusals; it now uses refusal phrases only.

## Conclusion so far

The goal panel switches reliably between behaviours already trained into it, and routing keeps other skills intact. It does not learn behaviours that are not in the menu: on the transformer, results are at chance; on the grid, shared weights give partial, unreliable transfer. The repository's "16-example editing" results measure selection among pre-trained options, and the zero-forgetting result is shared by any routed method.
