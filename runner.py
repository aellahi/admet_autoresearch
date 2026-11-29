"""Drives the campaign. You run this; it runs the agent.

    uv run runner.py --iterations 20

Each iteration spawns a headless agent that edits train.py and exits. The
agent does not score, decide, commit or revert -- this process does, after
the agent is gone. It cannot see the result of its own change until the
next iteration reads results.tsv.

    --iterations N   how many experiments to run (default 10)
    --model NAME     sonnet (default) or haiku. Opus 5.5 refuses this prompt;
                     its safeguards flag drug-property work as bio-adjacent.
    --effort LEVEL   low | medium | high (default) | xhigh | max
    --no-agent       skip the spawn and score train.py as it stands, for
                     checking the harness without burning tokens
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

import report

# A change is kept when a paired t-test over the five splits says its
# scores are better than the incumbent's, not when it clears a constant.
# The five splits are the same for both models, and which molecules land in
# a split drives ~54x more variance than anything else, so pairing removes
# the dominant term. A fixed bar cannot: it was sized for the spread
# BETWEEN splits, which a paired comparison never has to span.
ALPHA = 0.05
# A simplification claims no real cost, not an improvement, so what matters
# is the SIZE of any loss rather than whether it is detectable. A perfectly
# consistent 0.002 loss is statistically certain and practically nothing;
# significance alone would reject it.
SIMPLIFY_TOLERANCE = 0.01
# A change that scores the same but uses this fraction of the features or
# fewer is kept as a simplification. Same accuracy from less model is a win,
# and it is not a claim of improvement, so it cannot bank noise.
SIMPLIFY_RATIO = 0.75
# How many simplifications may be accepted back to back. Each one is judged
# against the model before it, so a long chain can still travel a long way;
# a keep has to intervene before shrinking resumes.
MAX_SIMPLIFY_CHAIN = 3
# Whole-iteration budget: the agent's thinking and the scoring share it.
# Overrun is logged as a crash and the edit is reverted.
ITERATION_SECONDS = 5400
# Resident memory the scoring child may use before it is killed. This machine
# has 8 GB, and swapping costs far more time than the model can win back.
SCORE_MEMORY_GB = 6.0

RUNS_DIR = Path(".runs")
LOG = RUNS_DIR / "log.tsv"
STATE = RUNS_DIR / "state.json"
RESULTS = Path("results.tsv")
SETTINGS = "agent-settings.json"

LEDGER_ROWS = 40

PROMPT = """Read program.md, then make ONE change to train.py.

{limits}

{ledger}

You may edit train.py and nothing else. Do not run any command -- you have no
shell. Do not score your change; this process does that after you exit, and
the outcome reaches the next iteration as a row in the ledger above.

End your reply with exactly these two lines:
IDEA: <at most twelve words naming the change>
HYPOTHESIS: <one sentence: what you expect and what the scores would show if it holds>"""


def _limits(time_limit, memory_limit):
    """The enforced budget, stated by the process that enforces it, so the
    agent is never told a number program.md has drifted away from."""
    mem = f", or past {memory_limit:.0f} GB of memory" if memory_limit else ""
    return (
        f"Scoring is killed outright after {time_limit / 60:.0f} minutes{mem}. "
        "A killed run is logged as a crash and your change is reverted, "
        "whatever it would have scored."
    )


def _ledger():
    """The campaign so far, handed over rather than left to be found."""
    if not RESULTS.exists():
        return "No experiments yet. You are the first; establish something simple."
    rows = RESULTS.read_text().strip().splitlines()
    head, body = rows[0], rows[1:]
    if len(body) > LEDGER_ROWS:
        body = body[-LEDGER_ROWS:]
    return (
        "Every experiment so far, oldest first. Do not repeat a failure; "
        "build on what held.\n\n"
        + "\n".join([head, *body])
    )


def _git(*args):
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    ).stdout.strip()


def _claude_bin():
    """$CLAUDE_BIN, then PATH, then the Claude desktop app's bundled copy."""
    if os.environ.get("CLAUDE_BIN"):
        return os.environ["CLAUDE_BIN"]
    found = shutil.which("claude")
    if found:
        return found
    bundles = sorted(
        (Path.home() / "Library/Application Support/Claude/claude-code").glob(
            "*/*/claude.app/Contents/MacOS/claude"
        )
    )
    return str(bundles[-1]) if bundles else None


class Overran(BaseException):
    """The iteration used its whole budget.

    BaseException on purpose. As an Exception it was swallowed by any broad
    `except Exception` between the raise and this module -- including the
    one agents write around descriptor calls in train.py."""


class AgentFailed(Exception):
    """The agent call came back as an error. One iteration lost, not the run."""


class OverMemory(BaseException):
    """Scoring grew past the memory the machine can spare."""


class ScoreFailed(Exception):
    """score.py exited non-zero. The change is at fault, not the harness."""


# How many agent calls may fail back to back before the campaign gives up.
MAX_CONSECUTIVE_FAILURES = 8


def _group_rss_gb(pgid):
    """Resident memory of the scoring process and its workers, in GB."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 0.0
    total = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(pgid):
            total += int(parts[1])
    return total / 1024 ** 2


def _run_scoring(budget, memory_gb):
    """Score train.py in a child process, killed if it runs long or large.

    Returns the metrics dict. Raises Overran, OverMemory or ScoreFailed.
    """
    out = RUNS_DIR / "score.json"
    out.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "score.py", str(out)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        stdin=subprocess.DEVNULL,
        # Its own process group, so the kill reaches joblib's workers too.
        start_new_session=True,
    )
    started = time.time()
    try:
        while proc.poll() is None:
            elapsed = time.time() - started
            if elapsed > budget:
                _kill_group(proc)
                raise Overran(
                    f"scoring passed the {budget:.0f}s budget and was killed")
            used = _group_rss_gb(os.getpgid(proc.pid))
            if memory_gb and used > memory_gb:
                _kill_group(proc)
                raise OverMemory(
                    f"scoring reached {used:.1f} GB, past the "
                    f"{memory_gb:.1f} GB limit, and was killed")
            time.sleep(2)
    finally:
        if proc.poll() is None:
            _kill_group(proc)
    stderr = (proc.stderr.read() or "").strip() if proc.stderr else ""
    if proc.returncode != 0 or not out.exists():
        tail = stderr.splitlines()[-1] if stderr else f"exit {proc.returncode}"
        raise ScoreFailed(tail)
    return json.loads(out.read_text())


def _kill_group(proc):
    """SIGKILL the child and everything it started."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _spawn_agent(model, effort, iteration, budget, memory_limit):
    """Let an agent edit train.py. Returns idea, hypothesis, seconds."""
    binary = _claude_bin()
    if not binary:
        raise SystemExit(
            "No claude binary found. Install the CLI, or set CLAUDE_BIN to one."
        )
    t0 = time.time()
    try:
        result = subprocess.run(
            [binary, "-p", PROMPT.format(limits=_limits(budget, memory_limit), ledger=_ledger()), "--settings",
             SETTINGS, "--model", model, "--effort", effort],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
            timeout=budget,
        )
    except subprocess.TimeoutExpired:
        raise Overran(f"the agent ran past the {budget:.0f}s budget")
    agent_seconds = time.time() - t0
    out = (result.stdout or "") + (result.stderr or "")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"agent-{iteration:03d}.log").write_text(out)

    if "Please run /login" in out:
        raise SystemExit(
            f"{binary} is not logged in. Run it once interactively and sign in,\n"
            "or point CLAUDE_BIN at a CLI that is."
        )
    if "API Error" in out:
        # Recoverable. Drug-property work intermittently trips the bio
        # safeguards on every model we can use, so a flagged call costs one
        # iteration rather than the campaign.
        first = next(l for l in out.splitlines() if "API Error" in l)
        raise AgentFailed(first.strip()[:200])

    idea, hypothesis = "(no description given)", ""
    for line in reversed(out.splitlines()):
        s = line.strip()
        if s.startswith("HYPOTHESIS:") and not hypothesis:
            hypothesis = s.split("HYPOTHESIS:", 1)[1].strip()[:240]
        elif s.startswith("IDEA:"):
            idea = s.split("IDEA:", 1)[1].strip()[:90]
            break
    return idea, hypothesis, agent_seconds


DEFAULT_STATE = {
    "best_valid_mae": None,    # best ever kept: what a keep must beat
    "best_scores": None,       # its five per-split MAEs, for the paired test
    "best_commit": None,       # the commit that achieved it, so it is findable
    "current_valid_mae": None, # what the committed model scores right now
    "current_scores": None,    # its five per-split MAEs
    "current_features": None,
    "simplify_chain": 0,
    "keeps": 0,
}


def _load_state():
    """Campaign state survives between invocations, so a run resumes."""
    s = dict(DEFAULT_STATE)
    if STATE.exists():
        s.update(json.loads(STATE.read_text()))
    return s


def _save_state(s):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2))


def _paired(candidate, incumbent):
    """Paired t-test over the five splits. Returns (mean difference, p).

    A negative difference means the candidate scores lower, which is better.
    """
    if not incumbent or len(incumbent) != len(candidate) or len(candidate) < 2:
        return None, None
    diffs = [c - i for c, i in zip(candidate, incumbent)]
    if all(d == diffs[0] for d in diffs):
        # No spread, so t is undefined. Identical means no difference;
        # a perfectly constant offset is detectable with certainty.
        return float(diffs[0]), 1.0 if diffs[0] == 0 else 0.0
    t, p = stats.ttest_rel(candidate, incumbent)
    return float(np.mean(diffs)), float(p)


def _verdict(scores, features, s):
    """keep | simplify | discard. The only place this is decided.

    keep      significantly better than the best model, by a paired test
    simplify  not distinguishable from the committed model, and smaller
    discard   everything else
    """
    if s["best_scores"] is None:
        return "keep"

    # A keep is judged against the best model, so the bar ratchets.
    diff, p = _paired(scores, s["best_scores"])
    if p is not None and p < ALPHA and diff < 0:
        return "keep"

    # A simplification is judged against the model actually committed, on
    # how much it costs rather than on whether the cost is detectable.
    if s["simplify_chain"] >= MAX_SIMPLIFY_CHAIN or not s["current_features"]:
        return "discard"
    cdiff, _ = _paired(scores, s["current_scores"])
    if (cdiff is not None and cdiff <= SIMPLIFY_TOLERANCE
            and features <= SIMPLIFY_RATIO * s["current_features"]):
        return "simplify"
    return "discard"


def _outcome(status, scores, mae, features, s):
    """Why the verdict came out that way, in the ledger's own terms.

    Computed here rather than asked of the agent: the arithmetic is
    determinate, and an agent asked to explain its own rejection will
    sometimes invent a reason.
    """
    if status == "baseline":
        return "first measurement; the bar every later change must beat"
    if s["best_scores"] is None:
        return "nothing to compare against"

    best = s["best_valid_mae"]
    diff, p = _paired(scores, s["best_scores"])
    if status == "keep":
        return (f"paired t-test over the five splits against {best:.4f}: "
                f"mean difference {diff:+.4f}, p={p:.4f} — better on the same "
                f"molecules, not just on average")
    if status == "simplify":
        cdiff, cp = _paired(scores, s["current_scores"])
        return (f"costs {cdiff:+.4f} against the committed "
                f"{s['current_valid_mae']:.4f} (paired p={cp:.3f}), inside the "
                f"{SIMPLIFY_TOLERANCE} tolerance, at {features} features "
                f"against {s['current_features']}; kept as a simplification")
    if s["simplify_chain"] >= MAX_SIMPLIFY_CHAIN and features < (s["current_features"] or 0):
        return (f"smaller, but {MAX_SIMPLIFY_CHAIN} simplifications have run "
                f"back to back; the next keep has to come from a better score")
    if diff is not None and diff < 0:
        return (f"mean {mae:.4f} beats {best:.4f} by {-diff:.4f}, but the "
                f"paired t-test gives p={p:.3f}: the gain is not consistent "
                f"across the five splits")
    return (f"worse than {best:.4f} by {diff:+.4f} (paired p={p:.3f})"
            if diff is not None else f"worse than {best:.4f}")


def _append(path, header, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = "\t".join(header)
    if path.exists() and path.read_text().split("\n", 1)[0] != line:
        # Columns changed since this file was started. Keep it, start fresh.
        path.rename(path.with_suffix(path.suffix + ".bak"))
    if not path.exists():
        path.write_text(line + "\n")
    with path.open("a") as fh:
        fh.write("\t".join(str(c).replace("\t", " ") for c in row) + "\n")


def _record(m, status, idea, hypothesis, outcome, s, agent_s, pair=None,
            elapsed=None):
    commit = _git("rev-parse", "--short", "HEAD")
    train_mae = f"{m['train_mae']:.6f}" if m else "0.000000"
    valid_mae = f"{m['mae']:.6f}" if m else "0.000000"
    valid_std = f"{m['mae_std']:.6f}" if m else "0.000000"
    per_seed = " ".join(f"{v:.6f}" for v in m["scores"]) if m else ""
    feats = str(m["n_features"]) if m else "0"
    best = s["best_valid_mae"]

    # The paired test against the incumbent, recorded whatever the verdict.
    # The caller computes it before the state is updated: on a keep the
    # candidate becomes the incumbent, and a test against itself gives p=1.
    diff, p = pair if pair else (None, None)
    diff_s = f"{diff:+.6f}" if diff is not None else ""
    p_s = f"{p:.4f}" if p is not None else ""

    f = lambda k: f"{m[k]:.1f}" if m else "0.0"
    _append(
        RESULTS,
        ["commit", "train_mae", "valid_mae", "valid_std", "n_features",
         "status", "paired_diff", "p_value", "idea", "hypothesis", "outcome"],
        [commit, train_mae, valid_mae, valid_std, feats, status,
         diff_s, p_s, idea, hypothesis, outcome],
    )
    _append(
        LOG,
        ["timestamp", "commit", "train_mae", "valid_mae", "valid_std",
         "valid_maes", "n_features", "best_valid_mae", "best_commit",
         "paired_diff", "p_value", "keeps", "status", "agent_s",
         "featurize_s", "fit_s", "predict_s", "score_s", "iteration_s",
         "idea", "hypothesis", "outcome"],
        [datetime.now().isoformat(timespec="seconds"), commit, train_mae,
         valid_mae, valid_std, per_seed, feats,
         f"{best:.6f}" if best else "", s["best_commit"] or "",
         diff_s, p_s, s["keeps"], status,
         f"{agent_s:.1f}", f("featurize_seconds"), f("fit_seconds"),
         f("predict_seconds"), f("seconds"),
         f"{elapsed if elapsed is not None else agent_s + (m['seconds'] if m else 0):.1f}",
         idea, hypothesis, outcome],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--no-agent", action="store_true")
    ap.add_argument("--memory-limit", type=float, default=SCORE_MEMORY_GB,
                    help="GB of resident memory before scoring is killed; "
                         "0 disables the check")
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--effort", default="high",
                    choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--time-limit", type=int, default=ITERATION_SECONDS,
                    help="seconds per iteration, agent and scoring together")
    args = ap.parse_args()

    s = _load_state()
    # Recorded so the dashboard reports the limits that were actually
    # enforced, rather than keeping a second copy of the numbers.
    s["time_limit"] = args.time_limit
    s["memory_limit"] = args.memory_limit
    _save_state(s)
    if s["best_valid_mae"] is not None:
        print(f"resuming — best {s['best_valid_mae']:.6f} "
              f"({s['best_commit'] or 'commit unrecorded'}), "
              f"committed model {s['current_valid_mae']:.6f} at "
              f"{s['current_features']} features, {s['keeps']} kept")
    else:
        # Score train.py as it stands before any agent touches it, so the
        # bar is the baseline rather than whatever the first agent wrote.
        print("no state — scoring the baseline first", flush=True)
        m = _run_scoring(args.time_limit, args.memory_limit)
        s.update(best_valid_mae=m["mae"], best_scores=m["scores"],
                 best_commit=_git("rev-parse", "--short", "HEAD"),
                 current_valid_mae=m["mae"], current_scores=m["scores"],
                 current_features=m["n_features"])
        _record(m, "baseline", "baseline as committed", "",
                _outcome("baseline", m["scores"], m["mae"],
                         m["n_features"], s), s, 0.0)
        _save_state(s)
        print(f"  BASELINE valid_mae {m['mae']:.4f}  "
              f"train_mae {m['train_mae']:.4f}")
    kept_here, failures = 0, 0

    for i in range(1, args.iterations + 1):
        print(f"\n=== iteration {i} of {args.iterations} ===", flush=True)

        started = time.time()
        if args.no_agent:
            idea, hypothesis, agent_s = "(no-agent: scoring as it stands)", "", 0.0
        else:
            before = Path("train.py").read_text()
            try:
                idea, hypothesis, agent_s = _spawn_agent(
                    args.model, args.effort, i, args.time_limit,
                    args.memory_limit
                )
                failures = 0
            except Overran as exc:
                _git("checkout", "--", "train.py")
                _record(None, "crash", "(agent overran)", "", str(exc),
                        s, args.time_limit)
                print(f"  OVERRAN -- {exc}; reverted")
                continue
            except AgentFailed as exc:
                failures += 1
                _git("checkout", "--", "train.py")
                _record(None, "api-error", "(agent call failed)", "",
                        str(exc), s, 0.0)
                print(f"  API ERROR ({failures} in a row) -- {exc}")
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"\nStopping: {failures} agent calls failed back to "
                          f"back. The campaign is resumable -- rerun when the "
                          f"calls go through again.")
                    break
                continue
            if Path("train.py").read_text() == before:
                print(f"  no change to train.py -- {idea}")
                _record(None, "no-change", idea, hypothesis,
                        "the agent left train.py untouched", s, agent_s)
                continue
            print(f"  agent: {idea}  [{agent_s:.0f}s thinking]")
            if hypothesis:
                print(f"    expects: {hypothesis}")

        # Everything below here runs with the agent gone. Whatever is left
        # of the iteration's budget is the scoring's to use, enforced by
        # killing the child rather than by asking it to stop.
        remaining = max(1, int(args.time_limit - (time.time() - started)))
        try:
            m = _run_scoring(remaining, args.memory_limit)
        except (Overran, OverMemory) as exc:
            _git("checkout", "--", "train.py")
            _record(None, "crash", idea, hypothesis, str(exc), s, agent_s,
                    elapsed=time.time() - started)
            print(f"  KILLED -- {exc}; reverted")
            continue
        except ScoreFailed as exc:
            _git("checkout", "--", "train.py")
            _record(None, "crash", idea, hypothesis,
                    f"scoring failed: {str(exc)[:120]}", s, agent_s,
                    elapsed=time.time() - started)
            print(f"  CRASH -- {exc}; reverted")
            continue

        status = _verdict(m["scores"], m["n_features"], s)
        # Measured now, while best_scores still holds the incumbent's.
        pair = _paired(m["scores"], s["best_scores"])
        outcome = _outcome(status, m["scores"], m["mae"], m["n_features"], s)

        if status in ("keep", "simplify"):
            _git("add", "-A", "train.py")
            _git("commit", "-q", "-m", idea)
            commit = _git("rev-parse", "--short", "HEAD")
            # The bar ratchets down only. The committed model's own scores
            # move with every accepted change, and are what a later
            # simplification is tested against.
            if s["best_valid_mae"] is None or m["mae"] < s["best_valid_mae"]:
                s["best_valid_mae"], s["best_commit"] = m["mae"], commit
                s["best_scores"] = m["scores"]
            s["current_valid_mae"] = m["mae"]
            s["current_scores"] = m["scores"]
            s["current_features"] = m["n_features"]
            s["simplify_chain"] = s["simplify_chain"] + 1 if status == "simplify" else 0
            s["keeps"] += 1
            kept_here += 1
        else:
            _git("checkout", "--", "train.py")

        print(f"    {outcome}")
        _record(m, status, idea, hypothesis, outcome, s, agent_s, pair)
        _save_state(s)
        print(f"  {status.upper():8} valid_mae {m['mae']:.4f}  "
              f"train_mae {m['train_mae']:.4f}  "
              f"features {m['n_features']}  "
              f"best {s['best_valid_mae']:.4f}  "
              f"committed {s['current_valid_mae']:.4f}")
        print(f"    {agent_s + m['seconds']:.0f}s total — "
              f"{agent_s:.0f}s agent, {m['featurize_seconds']:.0f}s featurize, "
              f"{m['fit_seconds']:.0f}s fit, {m['predict_seconds']:.0f}s predict")
        # Keep the dashboard's data file current as the campaign runs, so a
        # refresh is only a republish.
        try:
            report.build()
        except Exception as exc:
            print(f"    (report.json not rebuilt: {exc})")

    if s["best_valid_mae"] is None:
        print("\nDone. Nothing scored.")
    else:
        print(f"\nDone. {kept_here} kept of {args.iterations} this run, "
              f"{s['keeps']} in the campaign.\n"
              f"Best valid_mae {s['best_valid_mae']:.6f} at "
              f"{s['best_commit']}; committed model scores "
              f"{s['current_valid_mae']:.6f}.")


if __name__ == "__main__":
    main()
