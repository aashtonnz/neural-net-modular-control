"""
Summarise Test 1 logs (test1_novel_behaviour.py, or the original s2_transformer.py) per seed.

    python summarise_test1.py results/test1_trained_32seeds.log [more logs ...] > results/test1_summary.md

For each log and each method it prints the number of seeds, the mean accuracy on the edited task with a 95%
bootstrap interval for the mean (10,000 resamples of the seeds), the standard deviation across seeds, the
median, the range, how many seeds reached 90%, and the mean drop on the three untouched tasks. The per-seed
values follow each table. "All code settings" means 4 rules to the power of the number of discovered modules:
256 when 4 modules are found, which is the usual case.
"""
import re, sys
import numpy as np

SEED_LINE = re.compile(r"seed (\d+): p1=.*?\| base=([\d.]+)% \| ours=([\d.]+)%/([+-][\d.]+)pp \| ft=([\d.]+)%/([+-][\d.]+)pp "
                       r"\| lora=([\d.]+)%/([+-][\d.]+)pp \| steer=([\d.]+)%/([+-][\d.]+)pp")
EXTRA_LINE = re.compile(r"seed (\d+): routed-steer=([\d.]+)%/([+-][\d.]+)pp \| oracle-code=([\d.]+)%")


def read(path):
    rows = {}
    for line in open(path):
        m = SEED_LINE.search(line)
        if m:
            s = int(m.group(1)); v = [float(x) for x in m.groups()[1:]]
            rows.setdefault(s, {}).update(base=v[0], code_search=(v[1], v[2]), fine_tuning=(v[3], v[4]),
                                          lora=(v[5], v[6]), unrouted_steering=(v[7], v[8]))
        m = EXTRA_LINE.search(line)
        if m:
            s = int(m.group(1))
            rows.setdefault(s, {}).update(routed_steering=(float(m.group(2)), float(m.group(3))),
                                          best_code=(float(m.group(4)), float("nan")))
    return [rows[s] for s in sorted(rows) if "code_search" in rows[s]]


def boot_interval(x, n=10000):
    rng = np.random.default_rng(0)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


NAMES = [("code_search", "Code search"), ("best_code", "Best of all code settings, chosen on test answers"),
         ("routed_steering", "Routed steering"), ("unrouted_steering", "Unrouted steering"),
         ("fine_tuning", "Fine-tuning"), ("lora", "LoRA (rank 2)")]

for path in sys.argv[1:]:
    rows = read(path)
    if not rows:
        print(f"## {path}\n\nNo per-seed lines found.\n")
        continue
    base = np.array([r["base"] for r in rows])
    print(f"## {path}\n")
    print(f"{len(rows)} seeds. Chance is 12.5%. Accuracy before the edit, all 4 tasks: mean {base.mean():.1f}%, "
          f"range {base.min():.1f} to {base.max():.1f}%.\n")
    print("| Method | Edited task: mean (95% bootstrap interval for the mean) | SD across seeds (n-1) | Median | Range | Seeds at 90% or more | Mean drop on the other 3 tasks |")
    print("|---|---|---|---|---|---|---|")
    per_seed = []
    for key, label in NAMES:
        if key not in rows[0]:
            continue
        acc = np.array([r[key][0] for r in rows]); drop = np.array([r[key][1] for r in rows])
        lo, hi = boot_interval(acc)
        drop_txt = "not measured" if np.isnan(drop).all() else f"{drop.mean():+.2f} pp"
        print(f"| {label} | {acc.mean():.1f}% ({lo:.1f} to {hi:.1f}) | {acc.std(ddof=1):.1f} | {np.median(acc):.1f}% | "
              f"{acc.min():.1f} to {acc.max():.1f}% | {(acc >= 90).sum()} of {len(acc)} | {drop_txt} |")
        per_seed.append(f"- {label}: {', '.join(f'{a:.1f}' for a in acc)}")
    print("\nPer seed, edited-task accuracy (%), seeds in order:\n")
    print("\n".join(per_seed))
    print(f"- Accuracy before the edit: {', '.join(f'{b:.1f}' for b in base)}\n")
