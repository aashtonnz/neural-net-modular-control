# 2D test (boundary rule): 3x3 tissues of 5x5 cells, 4 options, 8 seeds (cuda)

| Method | Patterns correct | After damage | Settings correct | Cost |
|---|---|---|---|---|
| original task | 100% | 86% | - | - |
| ceiling (correct settings by hand) | 100% | 80% | - | - |
| discover + search | 100% | 80% | 100% | 10 probe + 456 search trial runs, 11s |
| independent search (ignores interactions) | 100% | 80% | 100% | 4 trial runs, 1s |
| retrain all weights | 0% | 0% | - | 400 gradient steps, 70s |
| prompt-tune goal inputs | 3% | 1% | - | 400 gradient steps, 49s |

Influence map discovered exactly for 100% of seeds.
Validity check (ceiling >= 80%, i.e. the parts are competent): OK (100%)
Pre-registered P1 (within 2 points of ceiling): PASS (100% vs 100%)
Pre-registered P2 (>= 30 points above best baseline): PASS (100% vs 3%)
Total time 444s

## Centre tissue forced to one option (holdout=none (control))

| Option at tissue 4 | Ceiling: tissue 4 correct | Ceiling: whole pattern | Search: tissue 4 correct | Search: whole pattern | Search picked that option |
|---|---|---|---|---|---|
| 3 | 100% [100, 100, 100, 100, 100, 100, 100, 100] | 100% | 100% | 100% | 100% |
| 2 | 100% [100, 100, 100, 100, 100, 100, 100, 100] | 100% | 100% | 100% | 100% |

