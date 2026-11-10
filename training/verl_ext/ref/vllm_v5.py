"""`python -m <module> <args>` with patch V5 installed in this process first: run 9's server with the kept-set cut
(ops/kept_logprobs.py) and no other patch, for ref/serve_cost.py, which starts it through ref/vllm_v5. The one file
is loaded by its path: importing training.verl_ext would apply every patch. V5 acts in this process, vLLM's API
server, where requests' log-probs are turned into text and JSON; the engine core it spawns needs nothing."""
import importlib.util
import os
import runpy
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "ops/kept_logprobs.py"
spec = importlib.util.spec_from_file_location("kept_logprobs", path)
kept_logprobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kept_logprobs)

import vllm.v1.engine.logprobs

kept_logprobs.install(vllm.v1.engine.logprobs)
print(f"verl_ext V5: requests with vllm_xargs {kept_logprobs.FLAG} get top log-probs up to the first -inf", flush=True)
assert sys.argv[1] == "-m", sys.argv
sys.argv = sys.argv[2:]         # [module, args...]: runpy sets argv[0] to the module's file, as python -m does
sys.path[0] = os.getcwd()       # python -m puts the working directory first, where a script puts its own folder
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
