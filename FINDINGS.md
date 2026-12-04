# Findings: goal-panel follow-up tests

Last updated: 2026-12-04. Tests of claims in github.com/slojazfan/neural-net-modular-control ("the original"). Tests 1 and 2 have run on CPU. Test 3 (real LLMs) and an 8-seed grid run need a GPU and have not run yet; `gpu_tests_colab.ipynb` runs them.

## The question

The original reports that searching a small menu of discrete "goal codes" switches a network to a new behaviour from 16 examples without damaging its other skills, where fine-tuning and LoRA fail. Its README says that the search selects among behaviours already trained into the menu, and that the protection of other skills comes from routing. It does not measure what happens when the target behaviour is missing from the menu. These tests do.

## Test 1: small transformer, behaviour not in the menu

Setup as in the original's `experiments/8_nonspatial_modules/s2_transformer.py`: a 2-layer transformer reads 4 digits (0 to 7) and does one of 4 tasks, each with a menu of 4 rules (add or subtract a pair of digits, wrapping past 7). Task 0 is switched to a new rule from 16 examples. Each row is 32 seeds on CPU, one thread. Chance is 12.5%. Cells give the mean accuracy on the switched task; brackets give a 95% interval for that mean.

| Target rule | Code search | Best of all code settings, chosen on the test answers | Routed steering | Fine-tuning | LoRA |
|---|---|---|---|---|---|
| In Task 0's menu (the original setup) | 89.8% (84 to 95) | 90.9% | 42.8% (30 to 56) | 19.0% | 14.1% |
| Not in Task 0's menu, but trained for the other tasks | 16.9% (16 to 19) | 18.1% | 34.6% (26 to 44) | 16.4% | 12.6% |
| Never trained for any task | 13.9% (13 to 14) | 16.3% | 15.7% (14 to 17) | 14.9% | 12.6% |

Accuracy lost on the other three tasks, across the three rows: code search 0.5 to 0.8 points, routed steering 0.8, fine-tuning 43 to 49, LoRA 50 to 58, unrouted steering 65 to 70.

- Code search works only when the target is in the menu of the task being switched. When it is not, the best of all code settings (256 of them when 4 modules are found, as on 30 of the 32 seeds) scores 16 to 18%. That figure is chosen on the test answers, so it overstates what a search could reach.
- In the middle row the network already computes the target: it is the same function as Task 2's default rule. Routed steering reached 75% or more on 5 of 32 seeds and stayed under 25% on 18, so its mean of 34.6% describes few individual seeds. Whether the successful seeds reuse Task 2's computation has not been tested.
- For a rule never trained anywhere, no method averaged above 16%.
- The other tasks are protected by routing, not by the discrete codes: routed steering loses 0.8 points, code search 0.5 to 0.8.
- The original setup scored 89.8% here against the original's 98.9% (8 seeds on a T4 GPU, each between 97.7 and 100%). Here 26 of 32 seeds reached 90% or more and six scored between 31 and 72%. The first 8 seeds alone average 85.1%. The same 8 seeds run with four CPU threads average 96.6%: the thread count changes the arithmetic slightly, and that is enough to change which seeds fail. So 8 seeds are too few to tell 90% from 99%.

Logs: `results/test1_trained_32seeds.log`, `results/test1_heldout_32seeds.log`, `results/test1_novel_32seeds.log`, and `results/test1_trained_8seeds_4threads.log` for the four-thread run. Per-seed values and the other columns: `results/test1_summary.md`.

## Test 2: 2D grid, an option a tissue never trained on

Setup as in the original's `experiments/3_grid_2d/levin2d.py`: a 3x3 grid of tissues, each drawing one of 4 shapes. In the holdout run the centre tissue was never trained to draw the ring; the other 8 tissues were, and all share one network. 4 seeds each, 1,500 training steps.

| Centre tissue told to draw | Draws it correctly: control (ring trained) | Draws it correctly: holdout (ring never trained there) |
|---|---|---|
| A trained shape | 100% | 100% |
| The ring | 100% | 35% (per seed: 2, 84, 31, 22%) |

- There is partial transfer: the centre tissue sometimes draws a ring it never practised, but the four seeds range from 2% to 84%, so the 35% average is a rough figure.
- The search picked the ring setting on all four seeds; the failure is in drawing it.
- In the control run, search scored 100%, retraining 0% and prompt-tuning 1%. The original reports 98%, 0% and 0%. The comparison is looser than it looks: this run used 4 seeds and gave the two baselines 100 training steps, where the original used 8 seeds and 400 steps.
- The holdout run's main table fails the original's own validity check (74% against a required 80%), because holding out the ring also lowers ordinary scores. That table is not used here.

Logs: `results/test2_holdout.log`, `results/test2_control.log`.

## Test 3: real LLMs (not yet run)

`test3_llm_overlap.py` adapts the original's 8B script with three changes: a menu that does not contain the target refusal behaviour; a hard-negative domain of textbook medical-knowledge questions (MMLU) that should still be answered; and baselines given the same 32 medical examples the menu used. It saves every scored model output, so the pattern-matching scorers can be checked by hand. It has been run only offline, on a tiny random model, to check that it completes.

## Reproducing

```bash
OMP_NUM_THREADS=1 python test1_novel_behaviour.py --condition trained --seeds 32   # also: heldout, novel
python summarise_test1.py results/test1_trained_32seeds.log results/test1_heldout_32seeds.log results/test1_novel_32seeds.log results/test1_trained_8seeds_4threads.log > results/test1_summary.md
python test2_grid_heldout_option.py --holdout --seeds 4 --retrain-steps 100 --out results/test2_holdout   # control: drop --holdout
```

Each Test 1 row takes about 70 minutes on one CPU thread, and each grid run about an hour. With the same seed and thread count, Test 1 gave the same result on each run. For the GPU runs, upload `gpu_tests_colab.ipynb` to Google Colab and choose Run all.

## Review

Three reviews so far, each by a reviewer who had not done the work.

- 1 December, test scripts. Four problems, fixed before the first results: the "best possible code" figure searched one module at a time and now searches every combination; the middle row of Test 1 holds out a pairing, not a behaviour, and is described that way; in Test 3, discovery saw the hard-negative domain and `--matched` was unfair under one flag combination; the textbook-question scorer counted ordinary medical words as refusals.
- 4 December, results and write-up. The first write-up said the original never states that the target is pre-trained into the menu; it does. It suggested the 85% on the original setup might come from running on CPU; the figure moves with the seeds and the thread count, and is 89.8% at 32 seeds. It gave single averages for routed steering, which is close to all-or-nothing per seed. It did not say that the grid baselines had 100 training steps and 4 seeds. These are corrected above, and Test 1 was rerun at 32 seeds.

- 4 December, script changes (output saving in Test 3, the Colab notebook, the summary script). Saving outputs was found not to change any score. Six defects, fixed the same day: a failed sanity run did not stop the 8B runs; the textbook-question loader asked for 88 questions when 40 are used; a repeated run added to the saved outputs of the run before; the notebook did not check for a GPU; the summary script stopped on a log with no results; and "256 code settings" was wrong for the two seeds where 3 or 5 modules were found.

Not yet checked: anything on a GPU or on the real datasets. The fixes from the third review have been run offline on a tiny random model but not reviewed again.

## Conclusion so far

On the small transformer, code search switches between behaviours already trained into the menu of the task being switched (89.8% over 32 seeds, with about one seed in five failing) and scores near chance when the target is absent (14 to 17%). On the grid, a tissue shows partial and unreliable transfer to a shape it never practised (35% over 4 seeds). In Test 1 the other skills are protected by routing, which routed steering shares. Whether the same holds on real LLMs is what Test 3 measures.
