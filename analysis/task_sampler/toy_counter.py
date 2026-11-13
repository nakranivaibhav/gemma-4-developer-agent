"""Toy: a class target on what is DEALT vs a counter on what is TRAINED. Small numbers, fixed seed. Scratchpad only."""
import random, collections

RATE = {"easy": 0.70, "hard": 0.32}       # share of groups that come back mixed (long1: difficulty 1 and 2)
TARGET = {"easy": 0.5, "hard": 0.5}


def run(rule, steps=4, B=8, seed=3):
    rng = random.Random(seed)
    dealt = collections.Counter(); got = collections.Counter(); rows = []; i = 0
    for step in range(1, steps + 1):
        d0, g0 = dealt.copy(), got.copy()
        while sum(got.values()) < step * B:
            if rule == "dealt":                       # alternate the classes: 50/50 of the deals
                c = max(TARGET, key=lambda c: TARGET[c] * (sum(dealt.values()) + 1) - dealt[c])
            else:                                     # the class whose TRAINED count is furthest below its target
                c = max(TARGET, key=lambda c: TARGET[c] * (sum(got.values()) + 1) - got[c])
            dealt[c] += 1
            if rng.random() < RATE[c]:
                got[c] += 1
        rows.append((step, dealt["easy"] - d0["easy"], dealt["hard"] - d0["hard"], got["easy"] - g0["easy"], got["hard"] - g0["hard"],
                     100 * got["hard"] / sum(got.values())))
    return rows, dealt, got


for rule, title in (("dealt", "BEFORE: the 50/50 target is put on the deals"), ("trained", "AFTER: a counter on the trained (mixed) groups")):
    rows, dealt, got = run(rule)
    print(title)
    print("  step | dealt easy  hard | trained easy  hard | hard share of all trained so far")
    for r in rows:
        print(f"  {r[0]:4d} | {r[1]:10d} {r[2]:5d} | {r[3]:12d} {r[4]:5d} | {r[5]:5.0f}%")
    n = sum(dealt.values())
    print(f"  total: {n} deals for {sum(got.values())} trained groups ({n / sum(got.values()):.2f} deals each); dealt {100*dealt['hard']/n:.0f}% hard, trained {100*got['hard']/sum(got.values()):.0f}% hard\n")
print("expected values: target on deals -> trained hard share = 0.5*0.32 / (0.5*0.32 + 0.5*0.70) = "
      f"{100*0.5*0.32/(0.5*0.32+0.5*0.70):.0f}%, deals per trained group {1/(0.5*0.32+0.5*0.70):.2f}; "
      f"counter on trained -> 50%, deals per trained group {0.5/0.70+0.5/0.32:.2f}, dealt hard share {100*(0.5/0.32)/(0.5/0.70+0.5/0.32):.0f}%")

# a small class with 8 groups a step: the counter carries the remainder over the steps
T = {"bug_fix": 0.681, "feature+enhancement": 0.218, "other": 0.101}
got = collections.Counter(); print("\nKaggle's category shares at 8 groups a step (every deal assumed mixed, to show the carry-over only):")
print("  step | bug_fix  feature+enh  other | running share of 'other'")
for step in range(1, 9):
    g0 = got.copy()
    for _ in range(8):
        c = max(T, key=lambda c: T[c] * (sum(got.values()) + 1) - got[c]); got[c] += 1
    print(f"  {step:4d} | {got['bug_fix']-g0['bug_fix']:7d} {got['feature+enhancement']-g0['feature+enhancement']:12d} {got['other']-g0['other']:6d} | {100*got['other']/sum(got.values()):5.1f}%")
print(f"  ideal per step: {8*0.681:.2f} / {8*0.218:.2f} / {8*0.101:.2f}; with random dealing a 10.1% class gets 0 groups in {100*(1-0.101)**8:.0f}% of the steps")
