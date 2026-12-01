# 2D test (boundary rule): 3x3 tissues of 5x5 cells, 4 options, 4 seeds (cpu)

| Method | Patterns correct | After damage | Settings correct | Cost |
|---|---|---|---|---|
| original task | 100% | 94% | - | - |
| ceiling (correct settings by hand) | 100% | 93% | - | - |
| discover + search | 100% | 93% | 100% | 10 probe + 456 search trial runs, 55s |
| independent search (ignores interactions) | 100% | 93% | 100% | 4 trial runs, 4s |
| retrain all weights | 0% | 0% | - | 100 gradient steps, 124s |
| prompt-tune goal inputs | 1% | 0% | - | 100 gradient steps, 106s |

Influence map discovered exactly for 100% of seeds.
Validity check (ceiling >= 80%, i.e. the parts are competent): OK (100%)
Pre-registered P1 (within 2 points of ceiling): PASS (100% vs 100%)
Pre-registered P2 (>= 30 points above best baseline): PASS (100% vs 1%)
Total time 2899s

## Centre tissue forced to one option (holdout=none (control))

| Option at tissue 4 | Ceiling: tissue 4 correct | Ceiling: whole pattern | Search: tissue 4 correct | Search: whole pattern | Search picked that option |
|---|---|---|---|---|---|
| 3 | 100% [100, 100, 100, 100] | 100% | 100% | 100% | 100% |
| 2 | 100% [100, 100, 100, 100] | 100% | 100% | 100% | 100% |

