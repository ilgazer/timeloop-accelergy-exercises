# IMPACT eyeriss experiments

`impact_experiments.ipynb` runs the eyeriss mapper experiments behind the
IMPACT paper figures `per_layer_combined_*` (per-layer EDP / latency / energy)
and `valid_yield_bar` (valid-mapping yield), then draws those figures from its
own results. The CiMLoop experiments are not included.

## Starting the container

The notebook needs `timeloop-ga-mapper`, which is only in the image built from
`accelergy-timeloop-infrastructure` with its `impact` submodules. See
`docker-compose.impact.yaml.template` in the repository root for how to build
and start it. In the notebook, leave `SMOKE_TEST = True` to check the setup in
a few minutes, or set it to `False` for the full reproduction.

## What is run

| Method | Mapper | Inputs |
|---|---|---|
| Timeloop | `timeloop-mapper` | `mapper/random_pruned.yaml`, `eyeriss_like_map_constraints.yaml` |
| Ruby | `timeloop-mapper` | `mapper/random_pruned.yaml`, `eyeriss_like_imperfect_map_constraints.yaml` (ruby mapspace) |
| Baseline GA | `timeloop-ga-mapper` | `mapper/naive_ga.yaml` |
| IMPACT | `timeloop-ga-mapper` | `mapper/impact.yaml` |

Every method also gets the problem, `arch/components/*.yaml`,
`arch/eyeriss_like.yaml` and `constraints/eyeriss_like_arch_constraints.yaml`,
in that order. The workloads are the 108 DeepBench layers in
`inputs/workloads/deepbench`.

Notes on the setup:

* **Runs**: 32 per (method, layer).
* **IMPACT config**: the paper's parameters (population 100, 400 initial
  candidates, 50 elite, proposal σ 0.15, β₀ 1, cooling 1.3,
  3 / 5000 exploration / max steps, 1000 generations). The paper runs predate
  the `mh_correction` option. `timeloop-ga-mapper` now defaults it to true, so
  the config sets `mh_correction: false`. The figure code accepts `""` or
  `"false"` there.
* **Time limit**: each run gets 15 minutes. Then it receives SIGINT, so
  `timeloop-mapper` reports its best mapping instead of being killed.
* **Output folders**: each run gets its own folder. GA runs are named after
  their config (`genetic_algorithm/<key>_<value>/.../run_NNN`).
* **Accelergy**: the image's plug-ins and default Accelergy config are used.

## Files

* `impact_runner.py`: builds the list of runs and executes them in parallel
  (`make_jobs`, `run_jobs`).
* `impact_analysis.py`: loads results (`load_results` for the best energy,
  cycles and EDP per run, `load_valid_yield` for the valid-mapping yield).
* `per_layer_plot.py`, `valid_yield_bar.py`, `paper_palette.py`: the paper
  figures.
* `results/results_<tag>/`: one folder per run. Each holds `command.txt`,
  `meta.json`, `mapper_config.yaml`, the mapper output (`mapper.out`, plus
  `log.txt` for baselines or `timeloop-ga.scores.txt` for the GAs), and
  `done.json` (status, return code, seconds).
* `figures/<tag>/`: the figures.
