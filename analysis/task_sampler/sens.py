"""How wrong can the fixed order go when the next run's policy is not what the past tries say? Compare the fixed
order (no feedback) with the live counter, target 50% difficulty 2 in the trained mix, 60 steps x 8 groups."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_next as S
diff = S.diff
print(f"{'next run vs past tries':46s} {'counter':8s} {'deals/mixed':>11s} {'tok M':>6s} {'trained d2 share':>16s} {'5-step gap':>10s}")
for name, kw in [("as the past tries say", {}), ("difficulty-2 pass rates 30% lower", dict(d2_scale=0.7)), ("difficulty-2 pass rates 30% higher", dict(d2_scale=1.3)),
                 ("difficulty-1 pass rates 20% higher (more all-pass)", dict(d1_scale=1.2)), ("all pass rates 30% lower", dict(d1_scale=0.7, d2_scale=0.7))]:
    for label, fb in (("live", True), ("fixed", False)):
        r = S.mean_run(steps=60, B=8, explore=0.25, quota=(diff, {"d1": 0.5, "d2": 0.5}), feedback=fb, **kw)
        print(f"{name:46s} {label:8s} {r['deals']/r['trained']:11.2f} {r['tok']/1e6:6.1f} {100*(1-r['d1']):15.1f}% {100*r['gap5']:9.1f}p")
print()
print("the same stress on the plain likely-mixed-first order (no class target): deals per mixed group")
for name, kw in [("as the past tries say", {}), ("all pass rates 30% lower", dict(d1_scale=0.7, d2_scale=0.7)), ("difficulty-1 pass rates 20% higher", dict(d1_scale=1.2))]:
    a = S.mean_run(steps=60, B=8, rank="shuffle", **kw); e = S.mean_run(steps=60, B=8, explore=0.25, **kw)
    print(f"  {name:40s} shuffle {a['deals']/a['trained']:.2f} ({a['tok']/1e6:.1f} M tok)   likely-mixed first {e['deals']/e['trained']:.2f} ({e['tok']/1e6:.1f} M tok, {100*e['tok']/a['tok']:.0f}%)")
