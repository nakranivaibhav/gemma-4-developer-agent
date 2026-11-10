"""main.watch_actors: a Ray actor of the run that dies stops the run (block F: verl waited an hour on agent-loop
workers Ray's memory monitor had killed).

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_watch_actors.py -q   # ~30 s
"""
from __future__ import annotations

import os
import signal
import threading
import time

import pytest


def test_a_dead_actor_stops_the_run(capsys):
    import ray

    from training.verl_ext.main import watch_actors

    ray.init(address="local", num_cpus=4, include_dashboard=True, log_to_driver=False)
    try:
        @ray.remote
        class Worker:
            def ping(self):
                return 1

            def pid(self):
                return os.getpid()

        @ray.remote
        def long():
            time.sleep(120)

        gone = Worker.remote()                           # ends normally: its last handle dropped (DEAD, OUT_OF_SCOPE)
        assert ray.get(gone.ping.remote()) == 1
        del gone
        killed = Worker.remote()                         # ended on purpose, as transfer_queue.close() does (RAY_KILL)
        assert ray.get(killed.ping.remote()) == 1
        ray.kill(killed)
        a, b = Worker.remote(), Worker.remote()
        assert ray.get([a.ping.remote(), b.ping.remote()]) == [1, 1]
        stop = threading.Event()
        threading.Thread(target=watch_actors, args=(stop, 1.0), daemon=True).start()
        time.sleep(4)                                    # alive actors and normal ends: the watch stays quiet
        os.kill(ray.get(a.pid.remote()), signal.SIGKILL) # a crash, as Ray's memory monitor or a segfault
        t0 = time.monotonic()
        with pytest.raises(KeyboardInterrupt):          # as run_ppo waits: a blocking ray.get
            ray.get(long.remote())
        assert time.monotonic() - t0 < 30
        stop.set()
        out = capsys.readouterr().out
        assert "Worker (pid" in out and "is DEAD" in out and "WORKER_DIED" in out and "RAY_KILL" not in out
    finally:
        ray.shutdown()


def test_a_stopped_watch_says_nothing():
    from training.verl_ext.main import watch_actors

    stop = threading.Event()
    stop.set()
    watch_actors(stop, 0.01)                             # returns at once, Ray never started
