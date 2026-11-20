<!-- trial task table contract
WHAT: the tasks picked by pick_trial.py for calibrating the rubric prompts, with the stored tries each one brings.
Generated; rerun the script instead of editing. Train tasks only.
-->
# Rubric trial tasks (36 tasks, seed 0, 2 per cell)

Failed tries by where they stopped: empty 104, wrong_file 137, load_fail 153, broke_old 224, clean_zero 439, partial 76; solved tries 62.

| task | target tests | gold hunks | history | tries | solved | empty | wrong_file | load_fail | broke_old | clean_zero | partial |
|---|---|---|---|---|---|---|---|---|---|---|---|
| j-towns__craystack-16_pr | 1 (1) | 1 (1) | never | 32 | 0 | 6 | 2 | 4 | 6 | 14 | 0 |
| jsvine__pdfplumber-213_pr | 1 (1) | 1 (1) | never | 32 | 0 | 3 | 17 | 3 | 4 | 5 | 0 |
| sanic-org__sanic-2971_pr | 1 (1) | 1 (1) | sometimes | 32 | 1 | 2 | 3 | 4 | 3 | 19 | 0 |
| sanic-org__sanic-ext-97 | 1 (1) | 1 (1) | sometimes | 32 | 5 | 2 | 2 | 6 | 5 | 12 | 0 |
| conan-io__conan-19393_pr | 1 (1) | 4 (2-4) | never | 32 | 0 | 3 | 6 | 3 | 7 | 13 | 0 |
| enowars__enochecker-82_pr | 1 (1) | 2 (2-4) | never | 32 | 0 | 3 | 0 | 0 | 0 | 29 | 0 |
| marcosschroh__dataclasses-avroschema-724_pr | 1 (1) | 3 (2-4) | sometimes | 32 | 2 | 3 | 12 | 2 | 5 | 8 | 0 |
| tkrajina__gpxpy-282_pr | 1 (1) | 3 (2-4) | sometimes | 32 | 3 | 2 | 4 | 7 | 8 | 8 | 0 |
| cwacek__python-jsonschema-objects-179_pr | 1 (1) | 14 (5+) | never | 32 | 0 | 2 | 2 | 2 | 7 | 19 | 0 |
| hdmf-dev__hdmf-808 | 1 (1) | 6 (5+) | never | 32 | 0 | 4 | 3 | 2 | 10 | 13 | 0 |
| copier-org__copier-2646_pr | 1 (1) | 7 (5+) | sometimes | 32 | 3 | 2 | 2 | 6 | 12 | 7 | 0 |
| neogeny__tatsu-268 | 1 (1) | 15 (5+) | sometimes | 32 | 1 | 3 | 3 | 4 | 7 | 14 | 0 |
| optuna__optuna-3742_pr | 5 (2-5) | 1 (1) | never | 32 | 0 | 3 | 0 | 3 | 3 | 21 | 2 |
| quantum-tii__qibo-410 | 2 (2-5) | 1 (1) | never | 32 | 0 | 5 | 11 | 2 | 3 | 11 | 0 |
| ecmwf__earthkit-data-272 | 2 (2-5) | 1 (1) | sometimes | 40 | 2 | 11 | 7 | 1 | 8 | 11 | 0 |
| psf__pyperf-199_pr | 3 (2-5) | 1 (1) | sometimes | 32 | 24 | 4 | 0 | 0 | 0 | 0 | 4 |
| scikit-hep__hist-521 | 4 (2-5) | 3 (2-4) | never | 32 | 0 | 1 | 5 | 3 | 8 | 12 | 3 |
| vitalik__django-ninja-1427_pr | 3 (2-5) | 4 (2-4) | never | 40 | 0 | 2 | 4 | 0 | 6 | 10 | 18 |
| locustio__locust-2663_pr | 2 (2-5) | 3 (2-4) | sometimes | 32 | 1 | 2 | 1 | 4 | 7 | 9 | 8 |
| python-versioneer__python-versioneer-222_pr | 2 (2-5) | 2 (2-4) | sometimes | 32 | 2 | 2 | 2 | 1 | 2 | 21 | 2 |
| jackdewinter__pymarkdown-1136_pr | 2 (2-5) | 8 (5+) | never | 32 | 0 | 2 | 2 | 3 | 9 | 16 | 0 |
| marshmallow-code__marshmallow-2800_pr | 5 (2-5) | 5 (5+) | never | 32 | 0 | 4 | 8 | 5 | 8 | 7 | 0 |
| pymc-devs__pymc-7637 | 2 (2-5) | 17 (5+) | sometimes | 40 | 3 | 6 | 3 | 3 | 10 | 15 | 0 |
| python-jsonschema__check-jsonschema-466_pr | 4 (2-5) | 6 (5+) | sometimes | 32 | 4 | 3 | 8 | 3 | 5 | 9 | 0 |
| dask__dask-12119_pr | 9 (6+) | 1 (1) | never | 32 | 0 | 2 | 0 | 6 | 8 | 13 | 3 |
| yt-project__unyt-593_pr | 6 (6+) | 1 (1) | never | 32 | 0 | 4 | 14 | 2 | 8 | 4 | 0 |
| oasis-open__cti-stix-validator-30 | 19 (6+) | 1 (1) | sometimes | 32 | 1 | 3 | 4 | 5 | 1 | 17 | 1 |
| roboflow__supervision-1739_pr | 8 (6+) | 1 (1) | sometimes | 32 | 2 | 2 | 0 | 5 | 0 | 20 | 3 |
| jelmer__dulwich-1578 | 6 (6+) | 3 (2-4) | never | 40 | 0 | 2 | 0 | 3 | 5 | 28 | 2 |
| zauberzeug__nicegui-4678 | 10 (6+) | 4 (2-4) | never | 32 | 0 | 1 | 0 | 19 | 2 | 7 | 3 |
| aiidateam__aiida-quantumespresso-1136_pr | 6 (6+) | 3 (2-4) | sometimes | 40 | 1 | 1 | 1 | 12 | 17 | 4 | 4 |
| jason-neal__eniric-104_pr | 8 (6+) | 2 (2-4) | sometimes | 32 | 3 | 2 | 1 | 7 | 0 | 11 | 8 |
| kubeflow__pipelines-13112_pr | 7 (6+) | 6 (5+) | never | 32 | 0 | 4 | 2 | 5 | 7 | 7 | 7 |
| vprusso__toqito-1538_pr | 15 (6+) | 8 (5+) | never | 32 | 0 | 0 | 3 | 8 | 12 | 3 | 6 |
| narwhals-dev__narwhals-2103 | 9 (6+) | 10 (5+) | sometimes | 32 | 3 | 1 | 2 | 4 | 12 | 10 | 0 |
| nhairs__python-json-logger-26_pr | 9 (6+) | 7 (5+) | sometimes | 35 | 1 | 2 | 3 | 6 | 9 | 12 | 2 |
