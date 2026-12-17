"""
Run the eyeriss mapper experiments of the IMPACT paper inside the
accelergy-timeloop-infrastructure container.

  * Every (experiment, layer, run) is one Job, run by a local thread pool.
  * Each run has a time limit, after which the mapper gets SIGINT
    (timeloop-mapper then stops and reports its best mapping;
    timeloop-ga-mapper has no handler and stops at once).
  * The baselines' output is split: "Energy Cycles" pairs go to log.txt,
    every other line to mapper.out.

Each run gets its own output directory and is also started in it, so the
Accelergy log of parallel runs does not collide. A finished run is marked with
done.json and skipped when the experiments are started again, so an
interrupted campaign can be resumed by re-running the same call.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
WORKLOADS = INPUTS / "workloads"
DEFAULT_RESULTS_ROOT = HERE / "results"

ARCH_FILES = [
    INPUTS / "arch" / "components" / "smartbuffer_RF.yaml",
    INPUTS / "arch" / "components" / "smartbuffer_SRAM.yaml",
    INPUTS / "arch" / "eyeriss_like.yaml",
]
ARCH_CONSTRAINTS = INPUTS / "constraints" / "eyeriss_like_arch_constraints.yaml"
MAP_CONSTRAINTS = INPUTS / "constraints" / "eyeriss_like_map_constraints.yaml"
IMPERFECT_MAP_CONSTRAINTS = INPUTS / "constraints" / "eyeriss_like_imperfect_map_constraints.yaml"

# The four eyeriss experiments shown in the paper figures. The keys are the
# method names used by the plots.
EXPERIMENTS = {
    "Timeloop": dict(
        binary="timeloop-mapper",
        constraints=[ARCH_CONSTRAINTS, MAP_CONSTRAINTS],
        mapper_config=INPUTS / "mapper" / "random_pruned.yaml",
        factorisation="perfect",
    ),
    "Ruby": dict(
        binary="timeloop-mapper",
        constraints=[ARCH_CONSTRAINTS, IMPERFECT_MAP_CONSTRAINTS],
        mapper_config=INPUTS / "mapper" / "random_pruned.yaml",
        factorisation="imperfect",
    ),
    "Baseline GA": dict(
        binary="timeloop-ga-mapper",
        constraints=[ARCH_CONSTRAINTS],
        mapper_config=INPUTS / "mapper" / "naive_ga.yaml",
    ),
    # with the paper's IMPACT parameters
    "IMPACT": dict(
        binary="timeloop-ga-mapper",
        constraints=[ARCH_CONSTRAINTS],
        mapper_config=INPUTS / "mapper" / "impact.yaml",
    ),
}

# Mapping lines printed by timeloop-mapper
BASELINE_LOG_PATTERN = re.compile(r".* \| Cycles = (.*) \| Energy = (.*)")


def layers_of(network: str) -> list[str]:
    """Layer names (file stems) of a network in inputs/workloads, in a stable order."""
    return sorted(p.stem for p in (WORKLOADS / network).glob("*.yaml"))


def _yaml_value_str(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def ga_config_path(dse: dict) -> str:
    """Folder path for a GA run, made from its dse config:
    genetic_algorithm/<key>_<value>/..."""
    parts = [str(dse["algorithm"])]
    parts += [f"{k}_{_yaml_value_str(v)}" for k, v in dse.items() if k != "algorithm"]
    return "/".join(parts)


@dataclass
class Job:
    experiment: str
    network: str
    layer: str
    run: int
    binary: str
    inputs: list[Path]
    mapper_config: dict
    out_dir: Path
    meta: dict = field(default_factory=dict)

    @property
    def is_baseline(self) -> bool:
        return self.binary == "timeloop-mapper"

    @property
    def done_file(self) -> Path:
        return self.out_dir / "done.json"

    def is_done(self) -> bool:
        return self.done_file.exists()


def make_jobs(
    experiments: dict[str, list[str]],
    runs: int,
    results_root: Path | str = DEFAULT_RESULTS_ROOT,
    results_tag: str = "timed",
    layers: dict[str, list[str]] | None = None,
    dse_overrides: dict | None = None,
    mapper_overrides: dict | None = None,
) -> list[Job]:
    """
    Build the list of runs.

    experiments      : {experiment name (key of EXPERIMENTS): [network, ...]}
    runs             : repetitions per (experiment, layer)
    results_tag      : results go to <results_root>/results_<tag>/...; the
                       analysis keeps it in the "results" column (the paper
                       plots used "timed")
    layers           : optional {network: [layer, ...]} to run only some layers
    dse_overrides    : replaces keys in the dse: block of the GA configs
    mapper_overrides : replaces keys in the mapper: block of the baseline config
    """
    results_root = Path(results_root)
    jobs = []
    for name, networks in experiments.items():
        exp = EXPERIMENTS[name]
        config = yaml.safe_load(Path(exp["mapper_config"]).read_text())
        if "dse" in config and dse_overrides:
            config["dse"].update(dse_overrides)
        if "mapper" in config and mapper_overrides:
            config["mapper"].update(mapper_overrides)

        for network in networks:
            net_layers = layers.get(network) if layers and network in layers else layers_of(network)
            for layer in net_layers:
                problem = WORKLOADS / network / f"{layer}.yaml"
                if not problem.exists():
                    raise FileNotFoundError(problem)
                base = (results_root / f"results_{results_tag}")
                meta = dict(arch="eyeriss", network=network, layer=layer,
                            results=results_tag, method=name)
                if "dse" in config:
                    base = (base / "mapper_ga" / "arch_eyeriss" / f"network_{network}"
                            / f"layer_{layer}" / ga_config_path(config["dse"]))
                    meta["mapper"] = config["dse"]["algorithm"]
                    meta.update({k: _yaml_value_str(v) for k, v in config["dse"].items()
                                 if k != "algorithm"})
                else:
                    base = (base / "mapper_random_pruned" / "arch_eyeriss" / f"network_{network}"
                            / f"layer_{layer}" / f"factorisation_{exp['factorisation']}")
                    meta["mapper"] = config["mapper"]["algorithm"]
                    meta["factorisation"] = exp["factorisation"]
                for run in range(runs):
                    jobs.append(Job(
                        experiment=name, network=network, layer=layer, run=run,
                        binary=exp["binary"],
                        inputs=[problem, *ARCH_FILES, *exp["constraints"]],
                        mapper_config=deepcopy(config),
                        out_dir=base / f"run_{run:03d}",
                        meta=dict(meta, run=run),
                    ))
    return jobs


class _Runner:
    """Runs jobs and keeps track of the mapper processes, so that they can all
    be stopped when the notebook is interrupted."""

    def __init__(self, time_limit: float, second_sigint_after: float, kill_after: float):
        self.time_limit = time_limit
        self.second_sigint_after = second_sigint_after
        self.kill_after = kill_after
        self.lock = threading.Lock()
        self.procs: set[subprocess.Popen] = set()
        self.stopping = False

    def _signal(self, proc: subprocess.Popen, sig: int):
        try:
            if sig == signal.SIGKILL:
                os.killpg(proc.pid, sig)  # also Accelergy/CACTI children
            else:
                proc.send_signal(sig)
        except ProcessLookupError:
            pass

    def stop_all(self):
        with self.lock:
            self.stopping = True
            procs = list(self.procs)
        for p in procs:
            self._signal(p, signal.SIGKILL)

    def run(self, job: Job) -> dict:
        if job.is_done():
            return json.loads(job.done_file.read_text())
        if self.stopping:
            return {"status": "skipped"}

        # Anything left in the folder is from an interrupted run: start over.
        if job.out_dir.exists():
            shutil.rmtree(job.out_dir)
        job.out_dir.mkdir(parents=True)

        config_file = job.out_dir / "mapper_config.yaml"
        config_file.write_text(yaml.safe_dump(job.mapper_config, sort_keys=False))
        (job.out_dir / "meta.json").write_text(json.dumps(job.meta, indent=1))
        cmd = [job.binary, *map(str, job.inputs), str(config_file), "-o", "."]
        (job.out_dir / "command.txt").write_text(" ".join(cmd) + "\n")

        start = time.time()
        with open(job.out_dir / "mapper.out", "w") as other, \
                open(job.out_dir / "log.txt", "w") if job.is_baseline else open(os.devnull, "w") as log:
            if job.is_baseline:
                log.write("\n")
            proc = subprocess.Popen(
                cmd, cwd=job.out_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1, start_new_session=True,
            )
            with self.lock:
                self.procs.add(proc)
            timers = [
                threading.Timer(self.time_limit, self._signal, (proc, signal.SIGINT)),
                threading.Timer(self.time_limit + self.second_sigint_after, self._signal, (proc, signal.SIGINT)),
                threading.Timer(self.time_limit + self.kill_after, self._signal, (proc, signal.SIGKILL)),
            ]
            for t in timers:
                t.daemon = True
                t.start()
            try:
                for line in proc.stdout:
                    if job.is_baseline:
                        m = BASELINE_LOG_PATTERN.match(line)
                        if m:
                            log.write(f"{m.group(2)} {m.group(1)} ")
                            continue
                    other.write(line)
                returncode = proc.wait()
            finally:
                for t in timers:
                    t.cancel()
                with self.lock:
                    self.procs.discard(proc)

        elapsed = time.time() - start
        if self.stopping:
            # Killed because the notebook was interrupted: leave it unfinished.
            return {"status": "interrupted"}
        with open(job.out_dir / "mapper.out", errors="replace") as f:
            accelergy_failed = any("Failed to run Accelergy" in line for line in f)
        if accelergy_failed:
            status = "accelergy_failed"
        elif elapsed >= self.time_limit:
            status = "time_limit"
        else:
            status = "finished"
        result = {
            "status": status,
            "returncode": returncode,
            "seconds": round(elapsed, 1),
        }
        job.done_file.write_text(json.dumps(result))
        return result


ACCELERGY_CONFIG = Path.home() / ".config" / "accelergy" / "accelergy_config.yaml"


def ensure_accelergy_config():
    """Accelergy writes a default ~/.config/accelergy/accelergy_config.yaml the
    first time it runs, and the image does not provide one. When many runs
    start Accelergy at the same moment, they all append to that file and
    corrupt it (duplicate keys). Create it once, before the parallel runs."""
    if ACCELERGY_CONFIG.exists():
        text = ACCELERGY_CONFIG.read_text()
        if sum(line.startswith("version:") for line in text.splitlines()) <= 1:
            return
        print(f"{ACCELERGY_CONFIG} was written several times at once; recreating it.")
        ACCELERGY_CONFIG.unlink()
    subprocess.run(["accelergy"], cwd="/tmp", stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)
    if not ACCELERGY_CONFIG.exists():
        raise RuntimeError(f"Running `accelergy` did not create {ACCELERGY_CONFIG}")


def run_jobs(
    jobs: list[Job],
    max_parallel: int | None = None,
    time_limit: float = 15 * 60,
    second_sigint_after: float = 30,
    kill_after: float = 60,
    progress_every: float = 30,
) -> list[dict]:
    """
    Run jobs, at most max_parallel at a time (default: number of CPUs).
    Each mapper is single-threaded (num_threads: 1).

    time_limit          : seconds after which the mapper gets SIGINT (paper: 15 min)
    second_sigint_after : a second SIGINT after this many more seconds makes
                          timeloop-mapper abandon the evaluation it is in
    kill_after          : SIGKILL after this many seconds past the time limit
    """
    max_parallel = max_parallel or os.cpu_count()
    ensure_accelergy_config()
    runner = _Runner(time_limit, second_sigint_after, kill_after)
    todo = [j for j in jobs if not j.is_done()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run with {max_parallel} in parallel, "
          f"time limit {time_limit:.0f} s each.", flush=True)

    results = {}
    t0 = last = time.time()
    pool = ThreadPoolExecutor(max_workers=max_parallel)
    try:
        futures = {pool.submit(runner.run, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            results[id(futures[fut])] = fut.result()
            now = time.time()
            if now - last >= progress_every or i == len(todo):
                last = now
                print(f"  {i}/{len(todo)} runs done after {now - t0:.0f} s", flush=True)
    except KeyboardInterrupt:
        print("Interrupted: stopping all mappers. Finished runs are kept; "
              "run the cell again to continue.", flush=True)
        runner.stop_all()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)

    summary = [dict(j.meta, experiment=j.experiment, **(
        results.get(id(j)) or json.loads(j.done_file.read_text()))) for j in jobs]
    return summary
