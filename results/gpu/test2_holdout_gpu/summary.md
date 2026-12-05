# 2D test (boundary rule): 3x3 tissues of 5x5 cells, 4 options, 8 seeds (cuda)

| Method | Patterns correct | After damage | Settings correct | Cost |
|---|---|---|---|---|
| original task | 79% | 67% | - | - |
| ceiling (correct settings by hand) | 82% | 71% | - | - |
| discover + search | 82% | 71% | 100% | 10 probe + 456 search trial runs, 12s |
| independent search (ignores interactions) | 71% | 61% | 99% | 4 trial runs, 1s |
| retrain all weights | 1% | 0% | - | 400 gradient steps, 74s |
| prompt-tune goal inputs | 2% | 1% | - | 400 gradient steps, 46s |

Influence map discovered exactly for 100% of seeds.
Validity check (ceiling >= 80%, i.e. the parts are competent): OK (82%)
Pre-registered P1 (within 2 points of ceiling): PASS (82% vs 82%)
Pre-registered P2 (>= 30 points above best baseline): PASS (82% vs 2%)
Total time 414s

## Centre tissue forced to one option (holdout=option 3 never trained at tissue 4)

| Option at tissue 4 | Ceiling: tissue 4 correct | Ceiling: whole pattern | Search: tissue 4 correct | Search: whole pattern | Search picked that option |
|---|---|---|---|---|---|
| 3 (held out) | 45% [20, 89, 77, 14, 30, 12, 73, 42] | 21% | 45% | 21% | 100% |
| 2 | 100% [100, 100, 100, 100, 100, 100, 100, 100] | 100% | 100% | 100% | 100% |

