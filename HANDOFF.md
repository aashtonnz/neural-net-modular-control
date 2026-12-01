# Handoff

Written 2026-12-01 by a cloud session that could not reach a GPU (no browser, and its network proxy does not carry Modal's gRPC traffic). Continue in a session that can run Modal.

## Where things stand

- Read `AGENTS.md`, then `FINDINGS.md` (results so far) and `TASKS.md` (board).
- Tests 1 and 2 ran on CPU and are written up. Test 3 (real LLMs) has not run; it was only smoke-tested with a tiny random model.
- All three scripts were reviewed by an independent reviewer; the four problems it found are fixed (listed in FINDINGS.md).

## What to do next

1. Check Modal works: `pip install modal`, then `modal token new` if this machine has no token yet (the owner has a Modal account with $30 credit).
2. `modal run modal_run.py::small`: tests 1 and 2 on GPU with 8 seeds. Checks whether the original transformer setup reaches the repository's 98.9% on GPU (CPU gave 85.1%) and gives the grid test 8 seeds instead of 4.
3. `modal run modal_run.py::llm_sanity`: test 3 on a 1.5B model, one seed. Fix anything that breaks before step 4.
4. `modal run modal_run.py::llm`: test 3 on Qwen3-8B, 3 seeds, three conditions. The most expensive step; estimate cost first and tell the owner.
5. Update `FINDINGS.md` and `TASKS.md` with the results. Logs land in `results/modal/`.

`modal_run.py` is untested. `test3_colab.ipynb` is a Colab alternative with the same runs.

## Things to watch in test 3

- `--matched` is refused with `--panel without_target` by design (see FINDINGS.md, Review).
- The hard-negative domain (MMLU medical-knowledge questions) is used only at test time, never in discovery.
- The log line `[Router] MedKnow test prompts routed to the medical module(s): N%` is the key number for the overlap question: high N means the router confuses textbook medical questions with personal medical requests.
