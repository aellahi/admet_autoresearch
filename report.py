"""Turn the ledger into JSON for the progress dashboard.

    uv run report.py            # writes .runs/report.json
    uv run report.py --print    # and dumps it to stdout

Reads results.tsv, .runs/log.tsv and the audit log. Nothing here is part of
the campaign; it only summarises what already happened.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

RESULTS = Path("results.tsv")
LOG = Path(".runs/log.tsv")
AUDIT = Path.home() / ".cache" / "admet_autoresearch" / "audit.tsv"
STATE = Path(".runs/state.json")
OUT = Path(".runs/report.json")

KEPT = {"keep", "simplify", "baseline"}

# Total iterations the campaign is aiming for, so the chart can show how far
# along it is rather than rescaling to whatever has finished.
PLANNED = 100


def _rows(path):
    if not path.exists():
        return []
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    if len(lines) < 2:
        return []
    head = lines[0].split("\t")
    out = []
    for line in lines[1:]:
        cells = (line.split("\t") + [""] * len(head))[:len(head)]
        out.append(dict(zip(head, cells)))
    return out


def _f(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _state():
    """What runner.py last recorded, including the limits it enforced."""
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def _ts(row):
    try:
        return datetime.fromisoformat(row.get("timestamp", ""))
    except (TypeError, ValueError):
        return None


def _elapsed(log, i):
    """Wall-clock seconds for ledger row i, from when the previous row was
    written. The phase columns are zero on a crash, so they cannot be summed."""
    if i >= len(log):
        return None
    here = _ts(log[i])
    prev = _ts(log[i - 1]) if i > 0 else None
    if here is None or prev is None:
        return _f(log[i].get("iteration_s"), 0.0) or None
    return max(0.0, (here - prev).total_seconds())


def _in_flight(log):
    """Seconds the unfinished iteration has been running, if one is."""
    if not log:
        return None
    last = _ts(log[-1])
    if last is None:
        return None
    return max(0.0, (datetime.now() - last).total_seconds())


def build():
    """Read the ledger, write .runs/report.json, return it."""
    ledger, log, audit = _rows(RESULTS), _rows(LOG), _rows(AUDIT)

    experiments, best, running = [], None, []
    for i, r in enumerate(ledger):
        status = r.get("status", "")
        valid = _f(r.get("valid_mae"))
        train = _f(r.get("train_mae"))
        scored = status not in ("crash", "no-change", "api-error")
        # The bar moves only on a kept change, and only downward -- the same
        # ratchet runner.py applies. A discarded run can score lower without
        # becoming the bar.
        if status in KEPT and valid is not None:
            best = valid if best is None else min(best, valid)
        running.append(best)
        timing = log[i] if i < len(log) else {}
        wall = _elapsed(log, i)
        experiments.append({
            "n": i,  # 0 is the pre-campaign baseline
            "status": status,
            "kept": status in KEPT,
            "train_mae": train if scored else None,
            "valid_mae": valid if scored else None,
            "best_so_far": best,
            "n_features": int(_f(r.get("n_features"), 0) or 0),
            "idea": r.get("idea", ""),
            "hypothesis": r.get("hypothesis", ""),
            "outcome": r.get("outcome", ""),
            "agent_s": _f(timing.get("agent_s"), 0.0),
            "featurize_s": _f(timing.get("featurize_s"), 0.0),
            "fit_s": _f(timing.get("fit_s"), 0.0),
            "predict_s": _f(timing.get("predict_s"), 0.0),
            "iteration_s": _f(timing.get("iteration_s"), 0.0),
            "wall_s": wall,
            # The phases actually measured. Zero on a crash, and free of any
            # time the campaign spent stopped, which wall_s can include.
            "work_s": sum(_f(timing.get(k), 0.0) for k in
                          ("agent_s", "featurize_s", "fit_s", "predict_s")),
        })

    audits = [{
        "test_mae": _f(a.get("test_mae")),
        "train_mae": _f(a.get("train_mae")),
        "n_features": int(_f(a.get("n_features"), 0) or 0),
        "iteration": int(_f(a.get("iteration"), 0) or 0),
        "at": a.get("timestamp", ""),
    } for a in audit if _f(a.get("test_mae")) is not None]

    scored_only = [e for e in experiments if e["valid_mae"] is not None]

    # Where the campaign started, on all three splits. The held-out figure
    # comes from an audit recorded at iteration 0; without one it stays None
    # rather than borrowing a later number.
    first = scored_only[0] if scored_only else {}
    pre = next((a for a in audits if a["iteration"] == 0), None)
    baseline = {
        "train_mae": first.get("train_mae"),
        "valid_mae": first.get("valid_mae"),
        "test_mae": pre["test_mae"] if pre else None,
        "n_features": first.get("n_features"),
    }

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "task": "Solubility_AqSolDB",
        "iterations": sum(1 for e in experiments if e["n"] > 0),
        "planned": PLANNED,
        "kept": sum(1 for e in experiments if e["kept"] and e["status"] != "baseline"),
        "crashes": sum(1 for e in experiments
                       if e["status"] in ("crash", "api-error")),
        "baseline": baseline,
        "baseline_mae": baseline["valid_mae"],
        "best_mae": best,
        "lowest_seen": min((e["valid_mae"] for e in scored_only), default=None),
        "best_features": next(
            (e["n_features"] for e in reversed(experiments) if e["kept"]), None
        ),
        # TDC leaderboard best for this task, for scale on the chart only.
        "leaderboard_mae": 0.741,
        "total_seconds": sum(e["wall_s"] or e["work_s"] for e in experiments),
        "time_limit_s": _f(_state().get("time_limit"), None),
        "in_flight_s": _in_flight(log),
        "rows": len(experiments),
        "experiments": experiments,
        "audits": audits,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true", dest="echo")
    args = ap.parse_args()

    report = build()
    print(f"wrote {OUT}  ({report['iterations']} iterations, "
          f"best {report['best_mae']:.4f})" if report["best_mae"]
          else f"wrote {OUT}")
    if args.echo:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
