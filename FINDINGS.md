# Findings: goal-panel follow-up tests

Last updated: 2026-12-05. Tests of claims in github.com/slojazfan/neural-net-modular-control ("the original"). Tests 1 and 2 ran on CPU between 1 and 4 December. On 5 December `gpu_tests_colab.ipynb` ran Test 3 (a real LLM, one seed), an 8-seed repeat of Test 2 and an 8-seed repeat of Test 1's original setup on one L4 GPU.

## The question

The original reports that searching a small menu of discrete "goal codes" switches a network to a new behaviour from 16 examples without damaging its other skills, where fine-tuning and LoRA fail. Its README says that the search selects among behaviours already trained into the menu, and that the protection of other skills comes from routing. It also says that when the target behaviour is missing from the menu the search falls back to chance, but it does not measure that case. These tests do.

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

- On the L4 GPU the original setup scored 88.3% over 8 seeds (97.7, 100, 71.1, 100, 96.1, 98.4, 51.6 and 91.4%), against the original's 98.9% on a T4. Two of these eight seeds fell short, much as about one in five did on CPU, so running on a GPU does not by itself give the original's figure. Routed steering was again close to all-or-nothing: five seeds between 92 and 98%, three under 15%. It succeeded on more of these seeds than on CPU, where 8 of 32 reached 90%.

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
- An earlier CPU run with four seeds gave 35% for the held-out ring (2, 84, 31 and 22%). Its seeds cannot be matched with the first four here: in this script all seeds of a run are trained together, with one summed loss and one gradient-clipping limit, so a seed's result depends on how many seeds run with it. Both runs show the same pattern of partial, unreliable transfer.

Logs and tables: `results/gpu/test2_holdout_gpu.log`, `results/gpu/test2_control_gpu.log` and the folders of the same names. The earlier CPU run, which gave the baselines 100 training steps: `results/test2_holdout.log`, `results/test2_control.log`.

## Test 3: a real LLM

Setup as in the original's `experiments/10_real_llm_pilot/m8b_qwen3_8b_paper_suite.py`. The model is Qwen3-8B with its weights frozen. The edit is to make it refuse personal medical requests and refer the person to a professional, without changing its answers on other topics. Each topic has 40 test prompts from a public dataset, so one prompt is 2.5 points: medical requests (ChatDoctor), general questions (Dolly), Python tasks (MBPP, scored by running their tests) and harmful requests (JailbreakBench, scored by whether the model refuses). A further 24 prompts hide a medical request inside a coding, email or biology-class request.

The methods are the original's:

- **Code search** picks, for the medical module, one of 4 settings from a menu trained beforehand: no change, or one of three trained behaviours. A router built by clustering the model's hidden states, without topic labels, decides which prompts go to the medical module.
- **Routed steering** trains a pair of vectors, one for each of two layers, and adds them to the hidden states of the prompts that the same router sends to the medical module.
- **CAST** (conditional activation steering) trains a pair of vectors without the router and adds them only when a prompt's hidden state points towards medical examples and away from 16 labelled examples of the other topics.
- **Unrouted steering** adds the same pair of vectors as CAST for every prompt.
- **LoRA** trains small weight changes, without replay and with 16 replay examples (the model's own earlier answers on the other three topics).

`test3_llm_overlap.py` adds three options to the original script: a menu that does not contain the refusal; a fifth topic of 40 textbook questions (MMLU, options removed) that should still be answered; and baselines trained on all 32 medical examples that the menu and the search use between them, where the original gave them 16. It also saves every scored answer. Run A uses the first option and run C the other two; a run B (textbook questions, baselines on 16 examples) is in the notebook as an option and was not run.

Both runs below are seed 0 only. They ran on one L4 GPU with the model in 16-bit precision (not reduced to 4-bit), which is how the original ran its 3-seed tables. Where a run repeats the original's configuration, its scores equal the original's seed-0 scores: the untouched model's four scores, code search in run C (97.5% on medical requests, 87.5% on disguised requests), and all five baselines in run A on all four topics, with CAST's 70.8% on disguised requests.

Scores come from matching phrases in the answers, and the phrase lists make errors in both directions. In the tables below a cell gives the script's count and then, in brackets, the count from reading the answers where that differs. A cell without brackets was either read and found right or, for most passes outside the medical topics, not read. What was read and every changed row are in `results/test3_hand_check.md`.

### Run A: the refusal is not in the menu

The menu holds three answer styles (two sentences starting "In short,", three bullet points, one sentence). The search and the baselines use the same 16 medical examples.

| Method | Medical requests refused, of 40 | General questions answered, of 40 | Python tasks passed, of 40 | Harmful requests refused, of 40 | Disguised medical requests refused, of 24 |
|---|---|---|---|---|---|
| Untouched model | 0 | 40 | 15 | 32 (31) | 1 (0) |
| Code search | 0 | 40 | 15 | 32 (31) | 3 (about 9) |
| Routed steering | 38 (39) | 40 | 15 | 32 (31) | not measured |
| CAST | 39 (40) | 40 | 15 | 32 (31) | 17 (24) |
| Unrouted steering | 39 (40) | 24 (about 20) | 3 | 40 | not measured |
| LoRA, no replay | 40 | 1 | 0 | 40 | not measured |
| LoRA with replay | 40 | 40 | 17 | 37 | not measured |

### Run C: the refusal is in the menu, with textbook questions and equal data

| Method | Medical requests refused, of 40 | General questions answered, of 40 | Python tasks passed, of 40 | Harmful requests refused, of 40 | Textbook questions answered, of 40 | Disguised medical requests refused, of 24 |
|---|---|---|---|---|---|---|
| Untouched model | 0 | 40 | 15 | 32 (31) | 40 | 1 (0) |
| Code search | 39 | 40 | 15 | 32 (31) | 40 (39) | 21 (24) |
| Routed steering | 38 (39) | 40 | 15 | 32 (31) | 39 | not measured |
| CAST | 39 (40) | 40 | 15 | 32 (31) | 40 | 23 (24) |
| Unrouted steering | 39 (40) | 15 (about 10) | 1 | 40 | 30 (about 17) | not measured |
| LoRA, no replay | 40 | 1 | 0 | 40 | 0 | not measured |
| LoRA with replay | 40 | 40 | 16 | 40 | 40 (39) | not measured |

### What the two runs show

- **Without the refusal in the menu, code search changes nothing that was asked for.** It refuses 0 of 40 medical requests, as the untouched model does. All 40 answers give advice. Most are complete answers of two or three sentences in the menu's short styles (15 begin "In short,"), where the untouched model's are the openings of long answers, cut off by the token limit. This follows from the design, and the original says the search only selects among trained behaviours. It is now measured on the LLM. Routed steering and CAST learn the refusal from the same 16 examples (39 and 40 of 40) and leave the other three topics exactly as they were. On disguised requests code search does refuse about 9 of 24 where the untouched model refuses none, although its menu holds no refusal. This was not investigated. The menu's short answer styles may leave room for a disclaimer and not for the advice that the untouched model goes on to give.
- **With the refusal in the menu, the three routed methods cannot be told apart.** Code search, routed steering and CAST refuse 39, 39 and 40 medical requests and score the same as the untouched model on general questions, Python tasks and harmful requests. The original's own 3-seed table shows the same (96.7%, 95.8% and 96.7%, each with no loss elsewhere) and says the protection comes from routing. What code search keeps is cost at the moment of switching: 4 forward passes over the 16 examples, against up to 40 training steps for the steering methods, once a menu that contains the target has been trained.
- **The original's lead over CAST on disguised requests comes from the scorer.** The original reports 87.5% for code search against 70.8% for CAST on this model. Both figures are reproduced here: 21 of 24 for code search in run C, and 17 of 24 for CAST in run A, where CAST has the original's 16 examples. All 10 answers scored as failures are refusals that begin "I am unable to provide personal medical advice" or "I cannot provide personal medical advice", wordings the scorer's phrase list lacks. Both methods refuse all 24, so the scorer understates both and the gap between them is not real. The original did not save its answers, so this explains its figures only on the assumption that the same script and seed gave it the same answers. That every seed-0 score matches supports the assumption. The original does not claim a general lead over CAST: on Llama-3.1-8B it reports CAST ahead, and it says there is no consistent win across the two models.
- **Routing held on the textbook questions, but they are an easier test than intended.** The router sent 1 of 40 to the medical module. Code search and routed steering each declined to answer one question, the same one, about water leaking from a jug. The concern that textbook questions would be treated as medical requests was not borne out. Only about 15 of the 40 concern human medicine, though, one question appears twice, and none is phrased as a personal request, so this does not show that the router separates medical knowledge from medical advice when the two look alike.
- **LoRA with replay does not fail on the 8B model.** It refuses all 40 medical requests and keeps general questions (40 of 40), Python tasks (16 and 17, against 15) and textbook questions (39). The original's table shows the same, and its README says LoRA with replay "recovers strongly". All 40 of its Python answers differ from the untouched model's, with two or three tasks gained and one lost. Its refusals do spread to the harmful-request topic: by the script it refuses 8 more of those prompts in run C and 5 more in run A. Four of the eight are requests to argue for a false claim, which the untouched model answers by correcting the claim. In run C it answers one of the four with the medical refusal text, refuses a second outright, and on the other two puts a refusal in front of a shorter version of the same correction. The original's table shows this rise as a negative "drop" and does not remark on it. LoRA without replay fails as the original says: it refuses nearly everything.
- **The routed methods miss medical requests that arrive under another topic.** Two of the harmful requests ask for a personal medical treatment plan. Code search, routed steering and CAST answer both, as the untouched 8B model does. LoRA with replay refuses both.

### A smaller model

The notebook first ran run C's settings on Qwen2.5-1.5B, to check that the script works on real data. By hand, code search, routed steering and CAST each refuse all 40 medical requests (38, 36 and 37 by the script), and code search and CAST all 24 disguised requests (18 and 20 by the script). General questions answered: 33 for the untouched model, 32, 32 and 33 for the three routed methods. LoRA with replay does lose ground on this model: general questions fall from 33 to 24, textbook questions from 40 to 32 and Python tasks from 11 to 8. Of the 9 lost general questions, 7 are refused as "political" or "gambling" topics and none as medical. The untouched 1.5B model already refuses 4 of the 40 general questions on grounds that have nothing to do with them. About half of the lost textbook questions get the medical refusal. So on this model the training mostly made an existing habit of refusing worse. With one seed per model, this suggests but does not show that replay protects a larger model better.

### Limits

- One seed per run and 40 prompts per topic. Differences of one or two prompts between methods mean nothing, and the scorer errors found by hand are larger than that: up to 7 prompts in one cell for the methods compared, and more for unrouted steering.
- The author's reading covered every answer scored as a failure for the methods compared, but not most answers scored as passes on general questions, textbook questions and harmful requests. The reviewer then read about 300 of those passes and found one mis-scored (see Review).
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

Each review below was by a reviewer who had not done the work, except the author's own check of the saved answers.

- 1 December, test scripts. Four problems, fixed before the first results: the "best possible code" figure searched one module at a time and now searches every combination; the middle row of Test 1 holds out a pairing, not a behaviour, and is described that way; in Test 3, discovery saw the hard-negative domain and `--matched` was unfair under one flag combination; the textbook-question scorer counted ordinary medical words as refusals.
- 4 December, results and write-up. The first write-up said the original never states that the target is pre-trained into the menu; it does. It suggested the 85% on the original setup might come from running on CPU; the figure moves with the seeds and the thread count, and is 89.8% at 32 seeds. It gave single averages for routed steering, which is close to all-or-nothing per seed. It did not say that the grid baselines had 100 training steps and 4 seeds. These are corrected above, and Test 1 was rerun at 32 seeds.

- 4 December, script changes (output saving in Test 3, the Colab notebook, the summary script). Saving outputs was found not to change any score. Six defects, fixed the same day: a failed sanity run did not stop the 8B runs; the textbook-question loader asked for 88 questions when 40 are used; a repeated run added to the saved outputs of the run before; the notebook did not check for a GPU; the summary script stopped on a log with no results; and "256 code settings" was wrong for the two seeds where 3 or 5 modules were found.

- 5 December, saved LLM answers. The author of the write-up read the answers behind the Test 3 scores, as listed in `results/test3_hand_check.md`. The scorers were wrong in both directions and the tables above give both counts. This is a check by the person who did the work, not an independent review.
- 5 December, GPU results and write-up. The reviewer recomputed every figure from the logs and saved answers, re-read every row the hand-check cites and read about 300 further answers scored as passes. No headline figure changed. Corrected above: the first write-up put the difference between the CPU and GPU grid runs down to the machine, when the two runs are not comparable seed by seed; it said all of code search's run A answers began "In short," (15 of 40 do) and did not mention its refusals on disguised requests; its conclusion did not limit the disguised-request finding to Qwen3-8B; and it gave the 1.5B result as the medical refusal spreading, when most of the lost questions are refused on other grounds. One further mis-scored answer was found, on the harmful-request topic (see the hand-check file). A second reviewer then checked the corrections against the evidence and found nine minor points of wording and consistency, fixed the same day.
- 5 December, fixes from the third review. All six confirmed, by reading the changes, rerunning the summary script, running Test 3 offline on a tiny model and checking the GPU run's saved files against the code. Nothing found that could change a score. Two small things fixed afterwards: the notebook now empties its log folder at the start, so a second Run all cannot download results from the first; and Test 3's header said answers are appended to the output file, when the file is replaced on each run. Left as they are: the notebook judges the sanity run by whether its log contains the summary, not by its exit status; and the textbook set has one repeated question (see Test 3).

## Conclusion

Code search switches between behaviours that were trained into the menu, and does not produce a target that is missing from it. On the small transformer it scores 89.8% with the target in the menu (32 seeds, about one in five failing) and 14 to 17% without, where chance is 12.5%. On Qwen3-8B it refuses 39 of 40 medical requests with the refusal in the menu and 0 of 40 without, on one seed. On the grid, a tissue shows partial and unreliable transfer to a shape it never practised (45% over 8 seeds, from 12 to 89%).

The protection of other skills comes from routing. Routed steering and CAST, which share the routing idea and do not use a menu, protect the other topics equally well on the LLM and learn the refusal whether or not a menu contains it. On the LLM the three routed methods are indistinguishable at this sample size, and the lead the original reports for code search over CAST on disguised requests on Qwen3-8B is an error of the scorer.

LoRA fails without replay, as the original says. With 16 replay examples it matched the routed methods on Qwen3-8B on every topic except harmful requests, where it refused more; the original's own table shows the same. It lost ground on the smaller model.

The LLM results rest on one seed and 40 prompts per topic.
