---
name: tries
description: Save an attempt's patch and reset the workspace (save.py), then choose the best saved attempt and apply it (pick.py).
---

# tries

- `scripts/save.py` with `args={"label": "1"}`: saves the current change as attempt 1 and puts the workspace back to the original code.
- `scripts/pick.py` with `args={}`: checks every saved attempt (does it compile, which existing tests it breaks) and applies the best one to the workspace.
