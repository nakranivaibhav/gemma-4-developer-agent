"""The RL run's harness limits agree with its start agent (2026-11-17, user: the RL prompt and harness settings are the
SFT ones). The harness prints the agent's tool-call limit in every task message, so the prompt must name the same
number; the run's cut in Kaggle-s is the agent's time limit.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/verl_ext/tests/test_harness_limits.py -q
"""
from __future__ import annotations

import re

import yaml

from training.verl_ext.tests.conftest import ROOT
from training.verl_ext.tests.test_compose import compose


def agent_limits(agent: str) -> tuple[dict, str]:
    folder = ROOT / agent
    return yaml.safe_load((folder / "eval_config.yaml").read_text())["evaluation"], (folder / "prompts/system.md").read_text()


def test_the_start_agent_is_the_sft_one():
    assert compose().ext.harness.base_agent == "agents/rl_start_e4b_sft50"


def test_the_prompt_names_the_call_limit():
    limits, prompt = agent_limits(compose().ext.harness.base_agent)
    assert re.findall(r"(\d+) tool calls in total", prompt) == [str(limits["max_tool_calls"])]
    assert limits["max_tool_calls"] == 50


def test_the_cut_is_the_time_limit():
    h = compose().ext.harness
    limits, _ = agent_limits(h.base_agent)
    assert h.kaggle_clock_cut_s == 60 * limits["max_time_minutes"] == 480
