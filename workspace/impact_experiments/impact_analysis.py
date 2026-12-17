"""
Collect the results written by impact_runner into DataFrames for the plots.

load_results     one row per run with Min Energy / Min Cycles / Min EDP over
                 every mapping the run evaluated (GA: timeloop-ga.scores.txt,
                 baselines: log.txt), plus the run's settings from meta.json.
load_valid_yield valid and total sampled mappings per run, read from the
                 run's mapper.out.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from impact_runner import DEFAULT_RESULTS_ROOT


def _run_dirs(results_root):
    return sorted(p.parent for p in Path(results_root).rglob("done.json"))


# ── Min metrics ───────────────────────────────────────────────────────────────

def _load_samples(run_dir: Path, meta: dict) -> np.ndarray | None:
    """All (energy, cycles) pairs of a run, or None if it has none."""
    f = run_dir / ("log.txt" if meta["mapper"] == "random_pruned" else "timeloop-ga.scores.txt")
    if not f.exists():
        return None
    gens = []
    for line in f.read_text().splitlines():
        numbers = [float(x) for x in line.split()]
        if not numbers:
            continue
        # A run stopped at the time limit can, in principle, end in half a
        # pair; drop the unpaired number.
        numbers = numbers[: len(numbers) // 2 * 2]
        gens.append(np.array(numbers).reshape((-1, 2)))
    if not gens:
        return None
    return np.concatenate(gens)


def _load_one(run_dir: Path) -> dict | None:
    meta = json.loads((run_dir / "meta.json").read_text())
    data = _load_samples(run_dir, meta)
    if data is None or len(data) == 0:
        # no valid mapping, so there is no minimum
        return None
    row = dict(meta)
    row.update(json.loads((run_dir / "done.json").read_text()))
    row["total_sampled"] = len(data)
    row["Min Energy"] = data[:, 0].min()
    row["Min Cycles"] = data[:, 1].min()
    row["Min EDP"] = (data[:, 0] * data[:, 1]).min()
    return row


def load_results(results_root=DEFAULT_RESULTS_ROOT, max_workers=None) -> pd.DataFrame:
    """One row per finished run that evaluated at least one mapping."""
    dirs = _run_dirs(results_root)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = [r for r in ex.map(_load_one, dirs, chunksize=16) if r is not None]
    return pd.DataFrame(rows)


# ── Valid-mapping yield ───────────────────────────────────────────────────────

success_re = re.compile(r"Success after try\s+(\d+)")
valid_pattern = re.compile(r"\[\s*\d+] STATEMENT: (\d+) valid mappings found")
total_pattern = re.compile(r"\[\s*\d+] STATEMENT: (\d+) mappings searched")
stats_pattern = re.compile(r"\[\d+] INVALID (\d+) (\d+) \d+")
tried_pattern = re.compile(r"tried (\d+)")
gen_pattern = re.compile(r"gen: \d+, total: (\d+)/(\d+)")


def read_impact(lines) -> dict:
    """IMPACT: every MH mutation that succeeds after N tries is one valid
    mapping out of N sampled."""
    data = {"valid": 0, "total": 0}
    for line in lines:
        m = success_re.search(line)
        if m:
            data["valid"] += 1
            data["total"] += int(m.group(1))
    return data


def read_timeloop(lines) -> dict:
    """Both random_pruned baselines: the mapper's valid / searched counts."""
    data = {"valid": -1, "total": -1}
    cum_valid = 0
    cum_total = 0
    for line in lines:
        line = line.strip()
        valid_match = valid_pattern.search(line)
        if valid_match:
            cum_valid += int(valid_match.group(1))
            continue
        total_match = total_pattern.search(line)
        if total_match:
            cum_total += int(total_match.group(1))
            continue
        stats_match = stats_pattern.search(line)
        if stats_match:
            data["total"] = int(stats_match.group(1))
            data["valid"] = int(stats_match.group(2))
    if cum_valid != 0 and cum_total != 0:
        data["total"] = cum_total
        data["valid"] = cum_valid
    return data


def read_naive(lines) -> dict:
    """Baseline GA: each "tried N" line is one valid random individual out of
    N sampled; each "gen: X, total: a/b" line is a valid out of b."""
    data = {"valid": 0, "total": 0}
    for line in lines:
        line = line.strip()
        tried_match = tried_pattern.search(line)
        if tried_match:
            data["total"] += int(tried_match.group(1))
            data["valid"] += 1
            continue
        gen_match = gen_pattern.search(line)
        if gen_match:
            data["valid"] += int(gen_match.group(1))
            data["total"] += int(gen_match.group(2))
            continue
    return data


READERS = {
    "IMPACT": read_impact,
    "Timeloop": read_timeloop,
    "Ruby": read_timeloop,
    "Baseline GA": read_naive,
}


def _yield_one(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text())
    with open(run_dir / "mapper.out", errors="replace") as f:
        data = READERS[meta["method"]](f)
    return dict(meta, **data, **json.loads((run_dir / "done.json").read_text()))


def load_valid_yield(results_root=DEFAULT_RESULTS_ROOT, max_workers=None) -> pd.DataFrame:
    """One row per finished run with its valid and total sampled mappings."""
    dirs = _run_dirs(results_root)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_yield_one, dirs, chunksize=16))
    return pd.DataFrame(rows)
