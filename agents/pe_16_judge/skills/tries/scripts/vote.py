"""Record the judge's answer for one order. args: order = "12" or "21", answer = "1" or "2" (the patch as shown).
Saved as /tmp/swegemma_tries/vote_<order> holding the real attempt label."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import opts
from show import DIR, order_of


def main(argv):
    a = opts(argv)
    order = order_of(argv)
    answer = "".join(c for c in str(a.get("answer", "")) if c in "12")[:1]
    if not answer:
        print('answer must be "1" or "2". Call again with args {"order": "%s", "answer": "1"} or "2".' % order)
        return 2
    label = order[int(answer) - 1]
    os.makedirs(DIR, exist_ok=True)
    with open(os.path.join(DIR, f"vote_{order}"), "w") as h:
        h.write(label)
    print(f"Recorded: Patch {answer} in order {order}. Now reply with one line: ANSWER: {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
