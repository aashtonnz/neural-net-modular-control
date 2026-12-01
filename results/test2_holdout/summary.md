# 2D test (boundary rule): 3x3 tissues of 5x5 cells, 4 options, 4 seeds (cpu)

| Method | Patterns correct | After damage | Settings correct | Cost |
|---|---|---|---|---|
| original task | 83% | 68% | - | - |
| ceiling (correct settings by hand) | 74% | 61% | - | - |
| discover + search | 74% | 61% | 100% | 10 probe + 456 search trial runs, 84s |
| independent search (ignores interactions) | 69% | 57% | 99% | 4 trial runs, 7s |
| retrain all weights | 0% | 0% | - | 100 gradient steps, 205s |
| prompt-tune goal inputs | 9% | 5% | - | 100 gradient steps, 172s |

Influence map discovered exactly for 100% of seeds.
Validity check (ceiling >= 80%, i.e. the parts are competent): NOT MET - results not meaningful; train longer (74%)
Pre-registered P1 (within 2 points of ceiling): PASS (74% vs 74%)
Pre-registered P2 (>= 30 points above best baseline): PASS (74% vs 9%)
Total time 3594s

## Centre tissue forced to one option (holdout=option 3 never trained at tissue 4)

| Option at tissue 4 | Ceiling: tissue 4 correct | Ceiling: whole pattern | Search: tissue 4 correct | Search: whole pattern | Search picked that option |
|---|---|---|---|---|---|
| 3 (held out) | 35% [2, 84, 31, 22] | 29% | 35% | 29% | 100% |
| 2 | 100% [100, 100, 100, 100] | 100% | 100% | 100% | 100% |

