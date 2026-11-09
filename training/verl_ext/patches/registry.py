"""The patch registry: how a change to verl gets registered and applied (docs/async_rl.md section 6).

A patch is a function decorated with `@patch("<id>")`. `apply_all()` runs every registered patch once per process and
records the ids in `verl.verl_ext_patches`, which tests read inside a worker.

Most patches change a verl module that imports vLLM or CUDA code. Such a patch calls `when_imported(module, fn)`:
`fn(module)` runs right after that module's first import, so a process that never imports it (the driver, a CPU
test) never pays for it. Patch functions import verl internals inside the function, never at module level.

Limits (review 2026-11-09, none reachable on our path today): an importlib.reload() of a patched module, a second
loader run on a copied spec, or another meta path finder inserted ahead of ours later would each give an unpatched
module. `verl.verl_ext_patches` lists registered patches.

Marking: `mark(new, old, id)` gives each patched function `.verl_ext_patch = id` and `.__wrapped__ = old` (the
function it wraps or replaces). Two patches on one method stack, and `marks(obj)` reads every id down the chain; the
worker test reads them on the live objects.
"""
from __future__ import annotations

import importlib.abc
import sys
from collections.abc import Callable
from types import ModuleType

REGISTRY: dict[str, Callable[[], None]] = {}
_PENDING: dict[str, list[Callable[[ModuleType], None]]] = {}


def patch(pid: str):
    """Register the decorated function as patch `pid`."""
    def register(fn: Callable[[], None]) -> Callable[[], None]:
        assert pid not in REGISTRY, f"patch {pid} registered twice"
        REGISTRY[pid] = fn
        return fn
    return register


def mark(new: Callable, old: Callable, pid: str) -> Callable:
    """Record on `new` that patch `pid` made it from `old` (a new function object each time a patch applies)."""
    if new is old or hasattr(new, "verl_ext_patch"):
        raise RuntimeError(f"verl_ext: patch {pid} marks a function twice")
    new.verl_ext_patch, new.__wrapped__ = pid, old
    return new


def marks(obj) -> list[str]:
    """The patch ids on `obj` and on every function it wraps, outermost first."""
    out, seen = [], set()
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        if hasattr(obj, "verl_ext_patch"):
            out.append(obj.verl_ext_patch)
        obj = getattr(obj, "__wrapped__", None)
    return out


def apply_all() -> tuple[str, ...]:
    """Run every registered patch not yet applied in this process. Returns the applied ids, in order."""
    import verl
    done = list(getattr(verl, "verl_ext_patches", ()))
    for pid, fn in REGISTRY.items():
        if pid not in done:
            fn()
            done.append(pid)
    verl.verl_ext_patches = tuple(done)
    return verl.verl_ext_patches


def when_imported(name: str, fn: Callable[[ModuleType], None]) -> None:
    """Run `fn(module)` right after module `name` is first imported, or now if it already is."""
    if name in sys.modules:
        mod = sys.modules[name]
        if getattr(getattr(mod, "__spec__", None), "_initializing", False):
            # a circular import: the rest of the module's code would overwrite the patch
            raise RuntimeError(f"verl_ext: {name} is still being imported, it cannot be patched now")
        fn(mod)
        return
    _PENDING.setdefault(name, []).append(fn)
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)


class _Loader(importlib.abc.Loader):
    """The module's own loader, then the pending patches for it."""

    def __init__(self, inner, name: str):
        self.inner, self.name = inner, name

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        for fn in _PENDING.get(self.name, ()):
            fn(module)
        _PENDING.pop(self.name, None)     # only once every patch applied: a failed import is retried with all of them

    def __getattr__(self, attr):          # get_data, get_resource_reader, ... from the real loader
        return getattr(self.inner, attr)


class _AfterImport(importlib.abc.MetaPathFinder):
    """Finds a pending module with the normal finders, then wraps its loader in _Loader."""

    def find_spec(self, name, path, target=None):
        if name not in _PENDING:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader, name)
                return spec
        return None


_FINDER = _AfterImport()
