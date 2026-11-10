"""Our changes to verl, one file per verl part (docs/async_rl.md section 6). Importing this package registers them all;
`apply_all()` applies them. registry.py holds the machinery; the other files hold patches only."""
from training.verl_ext.patches import actor, agent_loop, rollout, trainer  # noqa: F401  (registers the patches)
from training.verl_ext.patches.registry import REGISTRY, apply_all  # noqa: F401
