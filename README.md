# Goal-panel follow-up tests

Follow-up experiments on [neural-net-modular-control](https://github.com/slojazfan/neural-net-modular-control). That project switches a network between behaviours by searching a small menu of discrete codes. These tests ask what happens when the target behaviour is not in the menu, and when two topics are close.

Results and their limits are in [FINDINGS.md](FINDINGS.md).

| File | What it is |
|---|---|
| `test1_novel_behaviour.py` | Small transformer: the target rule is in the menu, held out of it, or never trained. Has run (32 seeds on CPU; 8 seeds of the original setup on GPU). |
| `test2_grid_heldout_option.py` | 2D grid: one tissue never trains on one shape. Has run (8 seeds on GPU). |
| `test3_llm_overlap.py` | Qwen3-8B: target absent from the menu, a neighbouring topic of textbook questions, and baselines given equal data. Has run (1 seed on GPU). |
| `gpu_tests_colab.ipynb` | Runs Test 3, and Tests 1 and 2 at 8 seeds, on a Colab GPU. |
| `summarise_test1.py` | Turns Test 1 logs into the per-seed summary in `results/`. |
| `results/` | Logs and summaries behind the figures in `FINDINGS.md`. `results/gpu/` holds the files from the GPU run, including every scored LLM answer; `results/test3_hand_check.md` records where reading those answers disagrees with the scorers. |
| `proposed-corrections/` | A patch of proposed corrections to the original repository, which this session could not push to. Apply it in a clone of the original with `git am original-repo-corrections.patch`. |

The three test scripts are modified copies of scripts in the original repository; each one's header names its source and what was changed. `TASKS.md` is the task board and `AGENTS.md` holds the instructions for AI agents.
