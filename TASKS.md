# Tasks

Last updated: 2026-12-05 (UTC)
Follows: task board v1.12 (ai-working-practices), changelog to entry 40

## Doing (at most 3)

## Waiting on you
- T-3: Run the GPU tests. Upload `gpu_tests_colab.ipynb` to Google Colab, choose a GPU runtime and Run all (an L4 matches the original's 8B tables; a T4 also works, with the 8B model in 4-bit), then send back `test3_logs.zip`. Raised 2026-12-01 as a Modal run; changed to Colab 2026-12-04 because cloud sessions cannot reach Modal or a browser.
- T-8: Decide whether to pass the proposed corrections to the original repository on to its author. Sent to you as a patch file on 2026-12-04; cloud sessions cannot push to that repository.

## Next (in order)
- T-6: Update FINDINGS.md with the GPU results (Test 3, the 8-seed grid run, Test 1 on GPU). Check a sample of Test 3's saved outputs against the scorers by hand first.
- T-9: Fresh-eyes review of the GPU results, and of the fixes made after the 4 December script review, before the results are shared.
- T-10: Test whether routed steering's successes in the middle row of Test 1 reuse Task 2's computation.

## Done (newest first)
- T-7: Results and write-up reviewed; Test 1 rerun at 32 seeds (code search 89.8% with the target in the menu, 16.9% and 13.9% without); FINDINGS corrected; Modal runner replaced by the Colab notebook; script changes reviewed, 6 defects fixed. [FINDINGS.md](FINDINGS.md), [results](results/test1_summary.md) 2026-12-04.
- T-5: Findings written. [FINDINGS.md](FINDINGS.md) 2026-12-01.
- T-4: Fresh-eyes review: 4 problems found and fixed (oracle, held-out framing, test 3 discovery leak and matching, MedKnow scoring). 2026-12-01.
- T-2: Grid: held-out ring drawn 35% of the time at the centre tissue vs 100% when trained. [results](results/) 2026-12-01.
- T-1: Small transformer, behaviour not in the panel: code search falls to chance (19% held-out, 14% novel; chance 12.5%). [results](results/) 2026-12-01.
