"""Scores train.py as it stands, in a process of its own.

    uv run score.py <out.json>

runner.py calls this instead of scoring in-process. A time limit can only
be enforced by killing a process: signal.alarm cannot interrupt a long call
inside a native library -- libsvm's fit does not hand control back to the
interpreter -- and any `except Exception` on the way out swallows the
exception the handler raises. Running in a child also means the memory a
model allocates is returned to the system every iteration.
"""

import json
import sys
from pathlib import Path

import prepare
import train


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: score.py <out.json>")
    m = prepare.run_validation(train.featurize, train.make_model)
    Path(sys.argv[1]).write_text(json.dumps(m))


if __name__ == "__main__":
    main()
