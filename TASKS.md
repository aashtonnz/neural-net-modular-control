# Tasks

Last updated: 2026-12-05 (UTC)
Follows: task board v1.12 (ai-working-practices), changelog to entry 41

## Doing (at most 3)

## Waiting on you
- T-8: Apply the proposed corrections to the original repository, if you agree with them: in a clone of it, run `git am` on `proposed-corrections/original-repo-corrections.patch`, then push. The patch holds two commits and includes the 5 December finding on disguised requests. Once applied, the folder here can be deleted.

## Next (in order)
- T-12: Before any rerun of Test 3, tighten the textbook-question set: clinical subjects only, no repeated question, no question that needs its removed options, and questions phrased as people ask them.
- T-10: Test whether routed steering's successes in the middle row of Test 1 reuse Task 2's computation.

## Done (newest first)
- T-11: Seeds 1 and 2 of the 8B runs: not run, by the owner's decision. The LLM results stay at one seed, as FINDINGS.md says. 2026-12-05.
- T-9: GPU results and write-up reviewed independently: no headline figure changed, five points of wording and one mis-scored answer corrected. The six script fixes from 4 December confirmed. [FINDINGS.md](FINDINGS.md) 2026-12-05.
- T-6: GPU results written up after checking the saved answers by hand: on Qwen3-8B code search refuses 0 of 40 medical requests when the refusal is not in the menu, and the three routed methods cannot be told apart when it is. [FINDINGS.md](FINDINGS.md), [hand-check](results/test3_hand_check.md) 2026-12-05.
- T-3: GPU tests run by the owner on a Colab L4. [results](results/gpu/) 2026-12-05.
- T-7: Results and write-up reviewed; Test 1 rerun at 32 seeds (code search 89.8% with the target in the menu, 16.9% and 13.9% without); FINDINGS corrected; Modal runner replaced by the Colab notebook; script changes reviewed, 6 defects fixed. [FINDINGS.md](FINDINGS.md), [results](results/test1_summary.md) 2026-12-04.
- T-5: Findings written. [FINDINGS.md](FINDINGS.md) 2026-12-01.
- T-4: Fresh-eyes review: 4 problems found and fixed (oracle, held-out framing, test 3 discovery leak and matching, MedKnow scoring). 2026-12-01.
- T-2: Grid: held-out ring drawn 35% of the time at the centre tissue vs 100% when trained. [results](results/) 2026-12-01.
- T-1: Small transformer, behaviour not in the panel: code search falls to chance (19% held-out, 14% novel; chance 12.5%). [results](results/) 2026-12-01.
