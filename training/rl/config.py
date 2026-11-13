"""RL run configuration: one YAML file, nested sections, unknown keys are an error (a typo must not silently
fall back to a default). The resolved config is written into every step folder, so a step can be re-run or audited
exactly as it ran."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SAMPLING_KEYS = ("temperature", "top_k", "top_p")     # the request params the trainer must score with


@dataclass(frozen=True)
class Rollout:
    tasks: str                        # manifest selector, task id(s), or a file of ids (kits/swe-agent/run/manifest.py)
    tries: int = 8                    # tries per task = group size for the advantage
    concurrency: int = 32             # tries at once on the server (hist.sh TOTAL); must be a multiple of tries
    spec: str = ""                    # vLLM speculative decoding: "" = plain decoding; "ngram" = serve_fast.sh default
    docker_host: str | None = None    # sandbox Docker host (e.g. unix socket of an SSH tunnel); None = local Docker
    need_gpu_mb: int = 28500          # free GPU memory to wait for before starting the server
    nudge_penalty: float = 0.0        # training reward -= this per continuation nudge in the try (reward.py)
    nudge_mode: str = "try"           # "try": the penalty above, off the try's reward; "turn": only the answer text
                                      # that drew a nudge gets advantage -nudge_penalty, the reward is the outcome
    wall_guard_minutes: int | None = None   # hang guard per try (run_tasks WALL_GUARD_MINUTES; None = its 240); a try
                                            # past it is excluded (infra:hang_guard), so one stuck try cannot hold a step
    # thinking cap (training/rl/think_cap.py, 2026-11-06): per model call, thought length L (tokens between <|channel>
    # and <channel|>) costs 0 below ramp_start, linearly up to think_cap_penalty at think_cap_budget (= the agent's
    # thinking_budget, where vLLM forces <channel|>); per try min(think_cap_try_max, sum), off the training reward of
    # solved and failed tries alike (never the outcome). mask_forced_think_close: the forced <channel|> gets mask 0.
    # All five are left out of to_dict while all are at their defaults, so older runs' config.yaml still match.
    think_cap_penalty: float = 0.0
    think_cap_ramp_start: int = 3280
    think_cap_budget: int = 4096
    think_cap_try_max: float = 0.5
    mask_forced_think_close: bool = False

    @property
    def think_cap_on(self) -> bool:
        return self.think_cap_penalty > 0 or self.mask_forced_think_close


@dataclass(frozen=True)
class Algo:
    adv_estimator: str = "rloo"       # verl estimator name; see advantage.SUPPORTED
    norm_adv_by_std: bool = False     # GRPO only: divide by the group std (Dr. GRPO says no)
    min_group_size: int = 2           # groups with fewer valid tries get advantage 0 (no baseline)
    policy_loss: str = "vanilla"      # verl policy loss name (vanilla = PPO clip; = REINFORCE when ratio is 1)
    loss_agg_mode: str = "seq-mean-token-sum-norm"   # verl agg_loss mode; see losses.ALLOWED_AGG
    loss_scale_factor: float = 4096.0  # C: fixed divisor of the summed token loss
    count_zero_adv_tries: bool = True  # B (and token counts) include tries with advantage 0
    ppo_epochs: int = 1               # >1: reuse the batch; old log-probs come from the first pass
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    use_kl_loss: bool = False         # add kl_coef * KL(policy || reference) to the loss (GRPO-style, in the loss)
    kl_coef: float = 0.001            # GRPO used 0.04; it shares the policy loss's C*B scaling, so it means the same
    kl_type: str = "k3+"              # verl kl_penalty: "k3+" = k3 value (logged) with the k2 gradient (trained)
    kl_ref: str = "init"              # "init": init_adapter loaded as a frozen "ref" adapter; "base": adapter disabled


@dataclass(frozen=True)
class Optim:
    lr: float = 2.0e-6
    warmup_steps: int = 0
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1.0e-8
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class Model:
    model_dir: str = "data/external/models/gemma-4-e2b-it-qat-w4a16-ct"
    logit_softcap: float = 30.0       # Gemma 4 final_logit_softcapping
    max_train_tokens: int = 32768     # a try with a longer segment is not trained (still counted in B)
    log_mismatch: bool = True         # trainer vs vLLM log-prob gap on the sampled tokens: score_support full ->
                                      # full softmax at temperature 1 (vLLM raw_logprobs); topk_topp -> over the
                                      # sampling support at the rollout temperature (vLLM processed_logprobs)
    score_support: str = "full"       # "full": log-probs over the whole vocabulary (liger); "topk_topp": over vLLM's
                                      # sampling support (top_k then top_p from the agent's sampling.yaml, logprob.py);
                                      # the rollout server then reports processed_logprobs (rollout.hist_env)
    offload_ple: bool = False         # E4B: per-layer embeddings on CPU (see sft_train.py)
    attention: str = "sdpa"           # "flex_swa_f32full": FlexAttention sliding + fp32 global (gemma_lora.py); "flex_swa" not for training
    newline_runs: bool = False        # segments: splice newline runs of any length before <channel|> (segments.py)
    newline_version: str = "model"    # with newline_runs: "model" keeps the sampled run, "template" the shown run
    eos_swap: bool = False            # segments: a sampled <eos> shown as <|tool_response> joins (exact, <eos> untrained)
    args_splice: bool = False         # segments: the same tool call with re-ordered arguments joins (sampled order kept)
    channel_shift: bool = False       # segments (newline_version template): a <channel|> the model wrote with no newline
                                      # before it is read from before the template's inserted run (exact; segments.py)

    def __post_init__(self):
        if self.newline_version not in ("model", "template"):
            raise ValueError(f"model.newline_version: 'model' or 'template', not {self.newline_version!r}")
        if self.attention not in ("sdpa", "flex_swa", "flex_swa_f32full"):
            raise ValueError(f"model.attention: 'sdpa', 'flex_swa' or 'flex_swa_f32full', not {self.attention!r}")
        if self.newline_version == "template" and not self.newline_runs:
            raise ValueError("model.newline_version: template needs model.newline_runs: true")
        if self.channel_shift and self.newline_version != "template":
            raise ValueError("model.channel_shift needs model.newline_version: template")
        if self.score_support not in ("full", "topk_topp"):
            raise ValueError(f"model.score_support: 'full' or 'topk_topp', not {self.score_support!r}")


@dataclass(frozen=True)
class Eval:
    every: int = 5                    # holdout eval every N steps (0 = never)
    tasks: str = "holdout"            # Kaggle test tasks (local Docker)
    kaggle_jsonl: str | None = None   # Kaggle task rows for that lane (TASKS_JSONL), e.g. test_v2 repaired issue text;
                                      # None = run_tasks.py default data/tasks.jsonl
    tries: int = 3
    final: bool = False               # also test the final policy (the last step's adapter_out), in step_<steps>/
    outside_tasks: str | None = None  # ids file of outside (SWE-rebench) test tasks, run on outside_docker_host
    outside_jsonl: str | None = None  # their task rows (docker_image, issue text); TASKS_JSONL of that run
    outside_docker_host: str | None = None   # e.g. unix socket of the SSH tunnel to the sandbox VM
    outside_remote: str = "revideo"   # ssh host of that VM (outside.py checks its free RAM before each sandbox)


@dataclass(frozen=True)
class Scan:
    every: int = 0                    # every N steps (k > 0): tries on the scan tasks not yet in the pool (0 = never)
    tasks: str = ""                   # manifest selector or ids file; the pool grows by the ones solved in the clock
    tries: int = 2


@dataclass(frozen=True)
class Sampling:
    """Dynamic sampling (DAPO) for the rollout phase (training/rl/sampler.py). groups 0 = off (every pool task, once)."""
    groups: int = 0                   # mixed groups (1..tries-1 solved) to train on per step
    kaggle_frac: float = 0.5          # share of launched groups drawn from the Kaggle pool while it has unused tasks
    max_groups: int = 200             # launch cap per step; the step trains on what it has when this is reached
    outside_tasks: str | None = None  # ids file of outside (SWE-rebench) train candidates; None = Kaggle pool only
    outside_jsonl: str | None = None  # their task rows (docker_image); TASKS_JSONL of the outside lane
    outside_promoted: str | None = None   # ids file the local screen appends to (kits/swe-agent/outside/screen_loop.py);
                                          # read at each step start, new ids go first in the outside order
    outside_docker_host: str | None = None   # sandbox Docker host of the outside lane (None = local Docker)
    outside_remote: str = ""          # ssh host of that Docker host, for its free disk / RAM ("" = this machine)
    outside_concurrency: int = 48     # outside-lane tries at once (multiple of tries); Kaggle lane: the rest of rollout.concurrency
    prefetch: int = 24                # outside images kept pulled ahead of the launch point
    pull_par: int = 6                 # pulls at once
    disk_floor_gb: float = 50.0       # never pull below this much free disk on the outside Docker host (+15 GB per pull)
    ram_gate_gb: float = 8.0          # no new outside group while the host has less RAM available
    prior_mixed: tuple = (0.5, 0.35)  # starting guess of the mixed-group rate (Kaggle, outside); updated from each step
    thread_cap: bool = False          # outside sandboxes: OMP/OPENBLAS/MKL_NUM_THREADS=2, PYTEST_XDIST_AUTO_NUM_WORKERS=2
    cancel_unpickable: bool = True    # after the close: stop waiting for in-flight groups that can never be kept (at least
                                      # `groups` done mixed groups were launched before each); selection is unchanged
    retire_window: int = 0            # Kaggle pool: retire a task whose last N groups solved >= retire_frac of their valid
                                      # tries (0 = off; ScaleRL no-positive-resampling, per run; 3 with 0.9 = 22 of 24)
    retire_frac: float = 0.9
    retire_recheck_every: int = 10    # a retired task gets one group every N steps ...
    retire_keep_below: float = 0.875  # ... and returns to the pool when that group solves less than this (7 of 8)
    retire_lanes: tuple = ("kaggle",)  # lanes the retire rule reads and applies to ("outside" needs order: sorted)
    order: str = "shuffle"            # "shuffle": Kaggle pool reshuffled every step, outside one shuffled deck per run;
                                      # "sorted": both lanes launch from the top of one fixed list per lane (difficulty
                                      # label, then known pool before outside_extra, then a seeded hash), every step,
                                      # skipping retired tasks (run 7, 2026-11-04)
    difficulty: tuple = ()            # order sorted: CSVs with id + difficulty (1 trivial .. 5 very hard), merged by id
    outside_extra: str | None = None  # order sorted: ids file of further outside candidates, after the known ones
                                      # (outside_tasks + outside_promoted) of the same label
    sort_seed: int = 0                # order sorted: tie-break seed within (label, known/extra)


@dataclass(frozen=True)
class Trainer:
    """The update step's GPUs (training/rl/dist.py). num_processes 1 = one GPU, no torchrun (as before)."""
    num_processes: int = 1            # GPUs (one process each); loop.py launches torchrun when > 1
    strategy: str = "ddp"             # "ddp": whole model per GPU (E2B/E4B); "fsdp": FSDP2-sharded layers (12B/31B)


@dataclass(frozen=True)
class RLConfig:
    name: str
    init_adapter: str                 # adapter folder of the step-0 policy (peft format)
    base_agent: str                   # agent folder copied for each step; its adapters/main_lora is replaced
    rollout: Rollout
    algo: Algo = field(default_factory=Algo)
    optim: Optim = field(default_factory=Optim)
    model: Model = field(default_factory=Model)
    eval: Eval = field(default_factory=Eval)
    scan: Scan = field(default_factory=Scan)
    sampling: Sampling = field(default_factory=Sampling)
    trainer: Trainer = field(default_factory=Trainer)
    steps: int = 30
    out_root: str = "runs/rl"
    gpu_hold: bool = True             # touch /tmp/gpu_hold while running (the screen pipelines wait on it)
    wandb: dict | None = None         # {"entity": ..., "project": ...}; None = no W&B

    @property
    def run_dir(self) -> Path:
        return ROOT / self.out_root / self.name

    def _sampling(self, key: str):
        """One value of the agent's own sampling config (configs/sampling.yaml), so trainer and server never disagree."""
        d = yaml.safe_load(open(ROOT / self.base_agent / "configs" / "sampling.yaml"))
        if key not in d:
            raise ValueError(f"{self.base_agent}/configs/sampling.yaml has no {key!r}")
        return d[key]

    @property
    def temperature(self) -> float:
        """The rollout temperature, read from the agent's own sampling config so the two can never disagree."""
        return float(self._sampling("temperature"))

    @property
    def top_k(self) -> int:
        """The rollout top-k (sampling.yaml), what model.score_support topk_topp rebuilds in the trainer."""
        return int(self._sampling("top_k"))

    @property
    def top_p(self) -> float:
        """The rollout top-p (sampling.yaml), what model.score_support topk_topp rebuilds in the trainer."""
        return float(self._sampling("top_p"))

    @property
    def logprobs_mode(self) -> str:
        """vLLM --logprobs-mode the RL rollout server runs with: what old_logp in the batch means."""
        return "processed_logprobs" if self.model.score_support == "topk_topp" else "raw_logprobs"

    def sampling_params(self, agent_dir: Path | None = None) -> dict:
        """{"temperature", "top_k", "top_p"} as written in an agent's configs/sampling.yaml (None = not set, the
        server's default): the base agent's by default, or a step's own copy (agent_dir) to check against it."""
        d = yaml.safe_load(open((agent_dir or ROOT / self.base_agent) / "configs" / "sampling.yaml")) or {}
        return {key: d.get(key) for key in SAMPLING_KEYS}

    def thinking_budget(self) -> int | None:
        """The agent's thinking_config.thinking_budget (sampling.yaml): what vLLM gets as thinking_token_budget."""
        d = yaml.safe_load(open(ROOT / self.base_agent / "configs" / "sampling.yaml")) or {}
        return (d.get("thinking_config") or {}).get("thinking_budget")

    def to_dict(self) -> dict:
        import json
        d = json.loads(json.dumps(dataclasses.asdict(self)))   # plain lists/dicts: safe to dump and reload
        for sec, keys in OMIT_AT_DEFAULT.items():   # knobs added later: absent while off (loop.prepare's config guard)
            defaults = {f.name: f.default for f in dataclasses.fields(_SECTIONS[sec])}
            if all(d[sec][k] == defaults[k] for k in keys):
                for k in keys:
                    del d[sec][k]
        return d


# section -> knobs written into config.yaml only when one of them is off its default (added after runs 7 and 8, whose
# saved config.yaml must still equal to_dict on resume)
OMIT_AT_DEFAULT = {"rollout": ("think_cap_penalty", "think_cap_ramp_start", "think_cap_budget", "think_cap_try_max",
                               "mask_forced_think_close")}

_SECTIONS = {"rollout": Rollout, "algo": Algo, "optim": Optim, "model": Model, "eval": Eval, "scan": Scan,
             "sampling": Sampling, "trainer": Trainer}


def _build(cls, d: dict, where: str):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown key(s) in {where}: {sorted(unknown)}")
    kw = {}
    for k, v in d.items():
        if k in _SECTIONS and cls is RLConfig:
            v = _build(_SECTIONS[k], v or {}, f"{where}.{k}")
        elif isinstance(v, list):
            v = tuple(v)
        kw[k] = v
    return cls(**kw)


def from_dict(d: dict) -> RLConfig:
    cfg = _build(RLConfig, d, "config")
    validate(cfg)
    return cfg


def load(path: str | Path, overrides: list[str] = ()) -> RLConfig:
    d = yaml.safe_load(open(path))
    for kv in overrides:                         # dotted key=value, value parsed as YAML
        key, val = kv.split("=", 1)
        node = d
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return from_dict(d)


def validate(cfg: RLConfig) -> None:
    from . import advantage, losses
    r, a = cfg.rollout, cfg.algo
    if r.tries < 2:
        raise ValueError("rollout.tries must be >= 2: the advantage needs a group baseline")
    if r.concurrency % r.tries:
        raise ValueError(f"rollout.concurrency ({r.concurrency}) must be a multiple of tries ({r.tries})")
    if r.nudge_penalty < 0:
        raise ValueError(f"rollout.nudge_penalty ({r.nudge_penalty}) must be >= 0")
    if r.nudge_mode not in ("try", "turn"):
        raise ValueError(f"rollout.nudge_mode ({r.nudge_mode!r}) must be 'try' or 'turn'")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if not (num(r.think_cap_penalty) and num(r.think_cap_try_max) and isinstance(r.mask_forced_think_close, bool)
            and all(isinstance(v, int) and not isinstance(v, bool) for v in (r.think_cap_ramp_start, r.think_cap_budget))):
        raise ValueError("rollout: think_cap_penalty / think_cap_try_max numbers, think_cap_ramp_start / "
                         "think_cap_budget integers, mask_forced_think_close true or false")
    if r.think_cap_penalty > 0 and r.think_cap_try_max <= 0:
        raise ValueError("rollout.think_cap_try_max must be > 0 with think_cap_penalty > 0 (0 = no penalty at all)")
    if r.think_cap_penalty < 0 or r.think_cap_try_max < 0 or not 0 <= r.think_cap_ramp_start < r.think_cap_budget:
        raise ValueError("rollout: think_cap_penalty >= 0, think_cap_try_max >= 0, "
                         "0 <= think_cap_ramp_start < think_cap_budget")
    if r.think_cap_on and cfg.thinking_budget() != r.think_cap_budget:
        raise ValueError(f"rollout.think_cap_budget ({r.think_cap_budget}) must equal {cfg.base_agent}/configs/"
                         f"sampling.yaml thinking_config.thinking_budget ({cfg.thinking_budget()!r}): the forced "
                         f"close sits at that budget")
    if a.adv_estimator not in advantage.SUPPORTED:
        raise ValueError(f"algo.adv_estimator {a.adv_estimator!r} not in {sorted(advantage.SUPPORTED)}")
    if a.loss_agg_mode not in losses.ALLOWED_AGG:
        raise ValueError(f"algo.loss_agg_mode {a.loss_agg_mode!r} not in {sorted(losses.ALLOWED_AGG)}")
    if a.ppo_epochs < 1 or a.min_group_size < 2 or a.loss_scale_factor <= 0:
        raise ValueError("algo: ppo_epochs >= 1, min_group_size >= 2, loss_scale_factor > 0")
    if a.use_kl_loss and (a.kl_coef < 0 or a.kl_type not in losses.KL_TYPES or a.kl_ref not in ("init", "base")):
        raise ValueError(f"algo: kl_coef >= 0, kl_type in {sorted(losses.KL_TYPES)}, kl_ref in ['base', 'init']")
    if cfg.optim.lr <= 0 or cfg.steps < 1:
        raise ValueError("optim.lr > 0 and steps >= 1")
    if cfg.model.score_support == "topk_topp":      # read the server's settings now: a bad value fails at load
        raw_k, raw_p, temp = cfg._sampling("top_k"), cfg._sampling("top_p"), cfg.temperature
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 1:
            raise ValueError(f"score_support topk_topp: sampling.yaml top_k must be an integer >= 1, not {raw_k!r}")
        if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)) or not 0 < raw_p <= 1:
            raise ValueError(f"score_support topk_topp: sampling.yaml top_p must be in (0, 1], not {raw_p!r}")
        if not temp > 0:
            raise ValueError(f"score_support topk_topp: sampling.yaml temperature must be > 0, not {temp!r}")
    e = cfg.eval
    if e.kaggle_jsonl and not (ROOT / e.kaggle_jsonl).is_file():
        raise ValueError(f"eval.kaggle_jsonl {e.kaggle_jsonl} is not a file")
    if bool(e.outside_tasks) != bool(e.outside_jsonl) or (e.outside_tasks and not e.outside_docker_host):
        raise ValueError("eval.outside_tasks, outside_jsonl and outside_docker_host go together")
    if cfg.scan.every and (not cfg.scan.tasks or cfg.scan.tries < 1):
        raise ValueError("scan.every needs scan.tasks and scan.tries >= 1")
    t = cfg.trainer
    if t.num_processes < 1 or t.strategy not in ("ddp", "fsdp"):
        raise ValueError("trainer: num_processes >= 1, strategy 'ddp' or 'fsdp'")
    if t.num_processes > 1 and a.use_kl_loss:
        raise ValueError("trainer.num_processes > 1: algo.use_kl_loss is single-GPU only")
    if t.num_processes > 1 and cfg.model.offload_ple:
        # DDP: Accelerate moves the model back to the GPU and DDP refuses mixed-device modules; FSDP shards the table
        raise ValueError("trainer.num_processes > 1: model.offload_ple must be false")
    s = cfg.sampling
    if s.groups:
        if bool(s.outside_tasks) != bool(s.outside_jsonl):
            raise ValueError("sampling.outside_tasks and outside_jsonl go together")
        if s.outside_tasks and (s.outside_concurrency % r.tries or not 0 < s.outside_concurrency < r.concurrency):
            raise ValueError("sampling.outside_concurrency: a multiple of tries, below rollout.concurrency")
        if s.outside_tasks and s.prefetch < 1:
            raise ValueError("sampling.prefetch >= 1 with outside tasks (0 = the lane can never launch)")
        if s.outside_promoted and not s.outside_tasks:
            raise ValueError("sampling.outside_promoted needs sampling.outside_tasks")
        if s.retire_window < 0 or not 0 < s.retire_frac <= 1 or s.retire_recheck_every < 1 or \
                not 0 < s.retire_keep_below <= 1:
            raise ValueError("sampling: retire_window >= 0, 0 < retire_frac <= 1, retire_recheck_every >= 1, "
                             "0 < retire_keep_below <= 1")
        if s.order not in ("shuffle", "sorted"):
            raise ValueError(f"sampling.order: 'shuffle' or 'sorted', not {s.order!r}")
        if not set(s.retire_lanes) <= {"kaggle", "outside"}:
            raise ValueError(f"sampling.retire_lanes: a subset of kaggle, outside, not {s.retire_lanes!r}")
        if "outside" in s.retire_lanes and s.order != "sorted":
            # the shuffled deck marks a task used only when launched: a retired task left out of it would never be,
            # the deck would never start its next cycle and the lane would run dry
            raise ValueError("sampling.retire_lanes with outside needs sampling.order: sorted")
        if s.order == "sorted" and not s.difficulty:
            raise ValueError("sampling.order sorted needs sampling.difficulty (CSVs with id + difficulty)")
        if s.outside_extra and (s.order != "sorted" or not s.outside_tasks):
            raise ValueError("sampling.outside_extra needs order: sorted and outside_tasks")
        if not 0 <= s.kaggle_frac <= 1 or s.max_groups < s.groups or len(s.prior_mixed) != 2:
            raise ValueError("sampling: 0 <= kaggle_frac <= 1, max_groups >= groups, prior_mixed = (kaggle, outside)")
