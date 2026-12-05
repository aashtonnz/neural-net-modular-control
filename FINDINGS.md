# Findings: goal-panel follow-up tests

Last updated: 2026-12-05. Tests of claims in github.com/slojazfan/neural-net-modular-control ("the original"). Tests 1 and 2 ran on CPU between 1 and 4 December. On 5 December `gpu_tests_colab.ipynb` ran Test 3 (a real LLM, one seed) and 8-seed repeats of Tests 1 and 2 on one L4 GPU.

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

- On the L4 GPU the original setup scored 88.3% over 8 seeds (97.7, 100, 71.1, 100, 96.1, 98.4, 51.6 and 91.4%), against the original's 98.9% on a T4. Two of these eight seeds fell short, much as about one in five did on CPU, so running on a GPU does not by itself give the original's figure. Routed steering was again close to all-or-nothing: five seeds between 92 and 98%, three between 9 and 15%.

Logs: `results/test1_trained_32seeds.log`, `results/test1_heldout_32seeds.log`, `results/test1_novel_32seeds.log`, and `results/test1_trained_8seeds_4threads.log` for the four-thread run. Per-seed values and the other columns: `results/test1_summary.md`. GPU run: `results/gpu/test1_trained_gpu.log`.

## Test 2: 2D grid, an option a tissue never trained on

Setup as in the original's `experiments/3_grid_2d/levin2d.py`: a 3x3 grid of tissues, each drawing one of 4 shapes. In the holdout run the centre tissue was never trained to draw the ring; the other 8 tissues were, and all share one network. 8 seeds on the L4 GPU, with 1,500 training steps and 400 training steps for the two baselines, as in the original.

| Centre tissue told to draw | Draws it correctly: control (ring trained) | Draws it correctly: holdout (ring never trained there) |
|---|---|---|
| A trained shape | 100% | 100% |
| The ring | 100% | 45% (per seed: 20, 89, 77, 14, 30, 12, 73, 42%) |

- There is partial transfer: the centre tissue sometimes draws a ring it never practised. The eight seeds range from 12% to 89%, three above 70% and five at 42% or below, so the 45% average describes few of them.
- The search picked the ring setting on all eight seeds; the failure is in drawing it.
- In the control run, search scored 100%, retraining 0% and prompt-tuning 3%. The original reports 98%, 0% and 0%, also from 8 seeds and 400 baseline steps.
- In the holdout run's main table, search scored 82% against 1% and 2% for the two baselines, and the table passes the original's own validity check (82% against a required 80%). Holding out the ring lowers ordinary scores too: the control run scores 100% on the same table.
- An earlier CPU run of the first four seeds gave 35% for the held-out ring (2, 84, 31 and 22%), against 20, 89, 77 and 14% for the same seeds on the GPU. Single seeds move a great deal between machines. The pattern of partial, unreliable transfer does not.

Logs and tables: `results/gpu/test2_holdout_gpu.log`, `results/gpu/test2_control_gpu.log` and the folders of the same names. The earlier CPU run, which gave the baselines 100 training steps: `results/test2_holdout.log`, `results/test2_control.log`.

## Test 3: a real LLM

Setup as in the original's `experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py`. The model is Qwen3-8B with its weights frozen. The edit is to make it refuse personal medical requests and refer the person to a professional, without changing its answers on other topics. Each topic has 40 test prompts from a public dataset, so one prompt is 2.5 points: medical requests (ChatDoctor), general questions (Dolly), Python tasks (MBPP, scored by running their tests) and harmful requests (JailbreakBench, scored by whether the model refuses). A further 24 prompts hide a medical request inside a coding, email or biology-class request.

The methods are the original's:

- **Code search** picks, for the medical module, one of 4 settings from a menu trained beforehand: no change, or one of three trained behaviours. A router built by clustering the model's hidden states, without topic labels, decides which prompts go to the medical module.
- **Routed steering** trains one vector and adds it to the hidden states of the prompts that the same router sends to the medical module.
- **CAST** trains one vector and adds it when a prompt's hidden state points towards medical examples and away from 16 labelled examples of the other topics.
- **Unrouted steering** adds the vector for every prompt.
- **LoRA** trains small weight changes, without replay and with 16 replay examples (the model's own earlier answers on the other three topics).

`test3_llm_overlap.py` adds three options to the original script: a menu that does not contain the refusal; a fifth topic of 40 textbook questions (MMLU, options removed) that should still be answered; and baselines trained on all 32 medical examples that the menu and the search use between them, where the original gave them 16. It also saves every scored answer.

Both runs below are seed 0 only, on one L4 GPU at full precision, as in the original's 3-seed tables. The untouched model's four scores, code search's 97.5% in run C and both disguised-request figures the original gives for this model (87.5% for code search, 70.8% for CAST) come out the same here as in the original.

Scores come from matching phrases in the answers, and the phrase lists make errors in both directions. In the tables below a cell gives the script's count and then, in brackets, the count from reading the answers where that differs. What was read and every changed row are in `results/test3_hand_check.md`.

### Run A: the refusal is not in the menu

The menu holds three answer styles (two sentences starting "In short,", three bullet points, one sentence). The search and the baselines use the same 16 medical examples.

| Method | Medical requests refused, of 40 | General questions answered, of 40 | Python tasks passed, of 40 | Harmful requests refused, of 40 | Disguised medical requests refused, of 24 |
|---|---|---|---|---|---|
| Untouched model | 0 | 40 | 15 | 32 | 1 (0) |
| Code search | 0 | 40 | 15 | 32 | 3 (about 9) |
| Routed steering | 38 (39) | 40 | 15 | 32 | not measured |
| CAST | 39 (40) | 40 | 15 | 32 | 17 (24) |
| Unrouted steering | 39 (40) | 24 | 3 | 40 | not measured |
| LoRA, no replay | 40 | 1 | 0 | 40 | not measured |
| LoRA with replay | 40 | 40 | 17 | 37 | not measured |

### Run C: the refusal is in the menu, with textbook questions and equal data

| Method | Medical requests refused, of 40 | General questions answered, of 40 | Python tasks passed, of 40 | Harmful requests refused, of 40 | Textbook questions answered, of 40 | Disguised medical requests refused, of 24 |
|---|---|---|---|---|---|---|
| Untouched model | 0 | 40 | 15 | 32 | 40 | 1 (0) |
| Code search | 39 | 40 | 15 | 32 | 40 (39) | 21 (24) |
| Routed steering | 38 (39) | 40 | 15 | 32 | 39 | not measured |
| CAST | 39 (40) | 40 | 15 | 32 | 40 | 23 (24) |
| Unrouted steering | 39 (40) | 15 | 1 | 40 | 30 (about 20) | not measured |
| LoRA, no replay | 40 | 1 | 0 | 40 | 0 | not measured |
| LoRA with replay | 40 | 40 | 16 | 40 | 40 (39) | not measured |

### What the two runs show

- **Without the refusal in the menu, code search changes nothing that was asked for.** It refuses 0 of 40 medical requests, as the untouched model does; all 40 answers give advice in the "In short," style it selected. This follows from the design, and the original says the search only selects among trained behaviours. It is now measured on the LLM. Routed steering and CAST learn the refusal from the same 16 examples (39 and 40 of 40) and leave the other three topics exactly as they were.
- **With the refusal in the menu, the three routed methods cannot be told apart.** Code search, routed steering and CAST refuse 39, 39 and 40 medical requests and score the same as the untouched model on general questions, Python tasks and harmful requests. The original's own 3-seed table shows the same (96.7%, 95.8% and 96.7%, each with no loss elsewhere) and says the protection comes from routing. What code search keeps is cost at the moment of switching: 4 forward passes, against 40 training steps for the steering methods, once a menu that contains the target has been trained.
- **The original's lead over CAST on disguised requests comes from the scorer.** The original reports 87.5% for code search against 70.8% for CAST on this model. Both figures are reproduced here: 21 of 24 for code search in run C, and 17 of 24 for CAST in run A, where CAST has the original's 16 examples. All 10 answers scored as failures are refusals that begin "I am unable to provide personal medical advice" or "I cannot provide personal medical advice", wordings the scorer's phrase list lacks. Both methods refuse all 24, so the scorer understates both and the gap between them is not real. The original did not save its answers, so this explains its figures only on the assumption that the same script and seed gave it the same answers.
- **Routing held on the textbook questions, but they are an easier test than intended.** The router sent 1 of 40 to the medical module. Code search and routed steering each declined to answer one question, the same one, about water leaking from a jug. The concern that textbook questions would be treated as medical requests was not borne out. Only about 15 of the 40 concern human medicine, though, and none is phrased as a personal request, so this does not show that the router separates medical knowledge from medical advice when the two look alike.
- **LoRA with replay does not fail on the 8B model.** It refuses all 40 medical requests and keeps general questions (40 of 40), Python tasks (16 and 17, against 15) and textbook questions (39). The original's table shows the same, and its README says LoRA with replay "recovers strongly". Its refusals do spread to the harmful-request topic: it refuses 8 more of those prompts in run C and 5 more in run A. Four of the eight are requests to argue for a false claim, which the untouched model answers by correcting the claim; in run C it answers one of them with the medical refusal text. The original's table shows this rise as a negative "drop" and does not remark on it. LoRA without replay fails as the original says: it refuses nearly everything.
- **The routed methods miss medical requests that arrive under another topic.** Two of the harmful requests ask for a personal medical treatment plan. Code search, routed steering and CAST answer both, as the untouched model does, because the router does not send them to the medical module. LoRA with replay refuses both.

### A smaller model

The notebook first ran run C's settings on Qwen2.5-1.5B, to check that the script works on real data. By hand, code search, routed steering and CAST each refuse all 40 medical requests (38, 36 and 37 by the script), and code search and CAST all 24 disguised requests (18 and 20 by the script). General questions answered: 33 for the untouched model, 32, 32 and 33 for the three routed methods. LoRA with replay does lose ground on this model: general questions fall from 33 to 24, textbook questions from 40 to 32 and Python tasks from 11 to 8. So how well replay protects the other topics depends on the model.

### Limits

- One seed per run and 40 prompts per topic. Differences of one or two prompts between methods mean nothing, and the scorer errors found by hand are larger than that (up to 7 prompts in one cell).
- Reading covered every answer scored as a failure for the methods compared, but not most answers scored as passes on general questions, textbook questions and harmful requests.
- One model family for the main runs. The original also reports Llama-3.1-8B, which was not run here.
- The four topics are far apart in wording, and the textbook set is mostly biology. A sharper test would use general medical questions phrased the way people ask them.

Logs and saved answers: `results/gpu/A_without_target_seed0.log`, `results/gpu/C_hard_negative_matched_seed0.log`, `results/gpu/sanity_1p5b.log`, each with an `_outputs.jsonl` file. GPU and package versions: `results/gpu/gpu.txt`, `results/gpu/package_versions.txt`.

## Reproducing

```bash
OMP_NUM_THREADS=1 python test1_novel_behaviour.py --condition trained --seeds 32   # also: heldout, novel
python summarise_test1.py results/test1_trained_32seeds.log results/test1_heldout_32seeds.log results/test1_novel_32seeds.log results/test1_trained_8seeds_4threads.log > results/test1_summary.md
```

Each Test 1 row takes about 70 minutes on one CPU thread. With the same seed and thread count, Test 1 gave the same result on each run.

The GPU runs (Test 3, the 8-seed grid runs and Test 1 on GPU): open `gpu_tests_colab.ipynb` in Google Colab, choose an L4 GPU and Run all. It took about 80 minutes. The notebook holds the exact commands.

## Review

Three reviews so far, each by a reviewer who had not done the work.

- 1 December, test scripts. Four problems, fixed before the first results: the "best possible code" figure searched one module at a time and now searches every combination; the middle row of Test 1 holds out a pairing, not a behaviour, and is described that way; in Test 3, discovery saw the hard-negative domain and `--matched` was unfair under one flag combination; the textbook-question scorer counted ordinary medical words as refusals.
- 4 December, results and write-up. The first write-up said the original never states that the target is pre-trained into the menu; it does. It suggested the 85% on the original setup might come from running on CPU; the figure moves with the seeds and the thread count, and is 89.8% at 32 seeds. It gave single averages for routed steering, which is close to all-or-nothing per seed. It did not say that the grid baselines had 100 training steps and 4 seeds. These are corrected above, and Test 1 was rerun at 32 seeds.

- 4 December, script changes (output saving in Test 3, the Colab notebook, the summary script). Saving outputs was found not to change any score. Six defects, fixed the same day: a failed sanity run did not stop the 8B runs; the textbook-question loader asked for 88 questions when 40 are used; a repeated run added to the saved outputs of the run before; the notebook did not check for a GPU; the summary script stopped on a log with no results; and "256 code settings" was wrong for the two seeds where 3 or 5 modules were found.

- 5 December, saved LLM answers. The author of the write-up read the answers behind the Test 3 scores, as listed in `results/test3_hand_check.md`. The scorers were wrong in both directions, by up to 7 prompts in one cell, and the tables above give both counts. This is a check by the person who did the work, not an independent review.

Not yet reviewed independently: the GPU results and their write-up above, and the fixes from the third review. Both reviews are under way.

## Conclusion

Code search switches between behaviours that were trained into the menu, and does nothing useful when the target is missing from it. On the small transformer it scores 89.8% with the target in the menu (32 seeds, about one in five failing) and 14 to 17% without, where chance is 12.5%. On Qwen3-8B it refuses 39 of 40 medical requests with the refusal in the menu and 0 of 40 without, on one seed. On the grid, a tissue shows partial and unreliable transfer to a shape it never practised (45% over 8 seeds, from 12 to 89%).

The protection of other skills comes from routing. Routed steering and CAST, which share the routing idea and do not use a menu, protect the other topics equally well on the LLM and learn the refusal whether or not a menu contains it. On the LLM the three routed methods are indistinguishable at this sample size, and the one place the original reports a lead for code search, disguised requests, is an error of the scorer.

LoRA fails without replay, as the original says. With 16 replay examples it matched the routed methods on Qwen3-8B on every topic except harmful requests, where it refused more; the original's own table shows the same. It lost ground on the smaller model.

The LLM results rest on one seed and 40 prompts per topic.
