"""env/pull_list.sh (the pulls on a new Docker host before a run, failed ones pulled again) with a stand-in `docker`
on PATH, and images.deck_images (the list it is given). No Docker here."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from training.verl_ext import images

SCRIPT = Path(__file__).resolve().parents[1] / "env" / "pull_list.sh"
# `docker images` prints $STUB/have; `docker pull -q X` fails while $STUB/fail/<key of X> holds a count above 0
DOCKER = r"""#!/usr/bin/env bash
key() { echo "$1" | sed 's#^docker\.io/##; s#:latest$##'; }
case $1 in
  images) [ -f "$STUB/no_list" ] && { echo "Cannot connect to the Docker daemon" >&2; exit 1; }
          while read -r k; do case $k in *:*) echo "$k";; *) echo "$k:latest";; esac; done < "$STUB/have" ;;
  pull)   k=$(key "$3"); f="$STUB/fail/$(echo "$k" | tr '/:' '__')"
          n=$(cat "$f" 2>/dev/null || echo 0)
          if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$f"
            echo "Error response from daemon: lookup auth.docker.io on 127.0.0.53:53: connection refused" >&2; exit 1; fi
          echo "$k" >> "$STUB/have"; echo "$3" ;;
  *) echo "stub docker: $*" >&2; exit 2 ;;
esac
"""


@pytest.fixture
def host(tmp_path):
    """A stand-in Docker host: run(list, par, rounds) -> (exit code, out dir); fails(image, n); have()."""
    stub = tmp_path / "stub"
    (stub / "fail").mkdir(parents=True)
    (stub / "have").write_text("")
    (tmp_path / "bin").mkdir()
    exe = tmp_path / "bin" / "docker"
    exe.write_text(DOCKER)
    exe.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "STUB": str(stub), "WAIT": "0"}

    class Host:
        out = tmp_path / "out"

        def fails(self, image: str, n: int) -> None:
            (stub / "fail" / image.replace("/", "_").replace(":", "_")).write_text(str(n))

        def have(self) -> list[str]:
            return (stub / "have").read_text().split()

        def run(self, wanted: list[str], par: int = 4, rounds: int = 5) -> int:
            (tmp_path / "list.txt").write_text("\n".join(wanted) + "\n")
            return subprocess.run(["bash", str(SCRIPT), str(tmp_path / "list.txt"), str(par), str(rounds), str(self.out)],
                                  env=env, capture_output=True, text=True, timeout=60).returncode

    h = Host()
    h.stub = stub
    return h


WANTED = ["swerebench/a", "docker.io/swerebenchv2/b:1-abc", "swerebench/c:latest", "docker.io/swerebenchv2/d:2-def",
          "swerebench/e", "swerebench/a"]                                      # `a` twice: wanted once


def test_failed_pulls_are_pulled_again(host):
    """fs6: 301 of 900 pulls failed on a name lookup and nothing pulled them again. Here two images fail once and one
    twice; an image the host already has is not pulled at all; every image is there at the end, exit 0."""
    (host.stub / "have").write_text("swerebench/e\n")
    host.fails("swerebench/a", 1)
    host.fails("swerebenchv2/b:1-abc", 1)
    host.fails("swerebenchv2/d:2-def", 2)
    assert host.run(WANTED) == 0
    assert sorted(host.have()) == ["swerebench/a", "swerebench/c", "swerebench/e", "swerebenchv2/b:1-abc",
                                   "swerebenchv2/d:2-def"]
    done = [line.split()[1] for line in (host.out / "done.log").read_text().splitlines()]
    assert sorted(done) == sorted(set(WANTED) - {"swerebench/e"})              # the list's own names, `e` never pulled
    fails = (host.out / "fail.log").read_text().splitlines()
    assert len(fails) == 4 and all("connection refused" in line for line in fails)
    assert sorted(line.split()[2] for line in fails if "swerebenchv2/d" in line) == ["1", "2"]     # its rounds
    state = (host.out / "state").read_text().splitlines()
    assert ["4 of 5 missing" in state[0], "3 of 5 missing" in state[1], "1 of 5 missing" in state[2]] == [True] * 3
    assert (host.out / "DONE").read_text().split("PULL_LIST done: ")[1].strip() == "5 of 5 on the host, 0 missing"


def test_an_image_that_never_comes_is_reported(host):
    """After the last round the script says what is missing and exits 1; the rest is on the host. The host starts
    with no image at all, as a new one does (an empty listing must not read as "nothing missing")."""
    host.fails("swerebench/c", 99)
    assert host.run(WANTED, rounds=3) == 1
    assert "swerebench/c" not in host.have() and len(host.have()) == 4
    assert len((host.out / "fail.log").read_text().splitlines()) == 3          # once a round
    assert (host.out / "DONE").read_text().strip().endswith("4 of 5 on the host, 1 missing")
    assert (host.out / "todo.txt").read_text().split() == ["swerebench/c:latest"]


def test_later_rounds_pull_fewer_at_once(host):
    """Half the pulls from round 2 on, never under 8, and never more than the start."""
    host.fails("swerebench/c", 99)
    host.run(WANTED, par=40, rounds=4)
    assert [line.split(", ")[1] for line in (host.out / "state").read_text().splitlines()[:4]] == [
        "40 pulls at once", "20 pulls at once", "10 pulls at once", "8 pulls at once"]
    host.run(WANTED, par=4, rounds=2)
    assert "4 pulls at once" in (host.out / "state").read_text().splitlines()[-2]


def test_a_host_that_cannot_list_its_images_fails(host):
    (host.stub / "no_list").write_text("")
    assert host.run(WANTED, rounds=2) == 1
    assert "cannot list the host's images" in (host.out / "state").read_text()
    assert (host.out / "DONE").read_text().strip().endswith("0 of 5 on the host, 5 missing")


def test_deck_images_are_the_deal_in_order(monkeypatch, tmp_path):
    """One image a task in the deck's deal order, as the rows name it; an image two tasks share is listed once."""
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"instance_id": t, "docker_image": i}) + "\n" for t, i in
                            [("t1", "swerebench/x"), ("t2", "docker.io/swerebenchv2/y:1-a"), ("t3", "swerebench/x"),
                             ("t4", "swerebench/z")]))
    seen = []
    monkeypatch.setattr("training.verl_ext.deck.deck_order", lambda files, order: seen.append((files, order)) or
                        ["t4", "t3", "t2", "t1"])
    assert images.deck_images(["a.txt", "b.txt"], "shuffle", rows) == ["swerebench/z", "swerebench/x",
                                                                       "docker.io/swerebenchv2/y:1-a"]
    assert seen == [(["a.txt", "b.txt"], "shuffle")]
