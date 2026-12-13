"""One explicit entry point for archived news evidence and offline experiments."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parent
STUDY = ANALYSIS / "news"
STAGES = {
    "audit": ("r19_score", "r19_signals", "r20_news_eval", "r20_checks"),
    "exposure": ("r21_exposure", "r22_high_news", "r22_diagnostics", "r22_verify"),
    "timing": ("r23_timing", "r24_stability"),
    "transfer": (
        "r25_events",
        "r25_prepare",
        "r25_transfer",
        "r26_liquidity",
        "r27_transfer_stats",
        "r28_transfer_news",
        "r29_transfer_view",
    ),
    "view": ("r29_transfer_view",),
}


def main():
    parser = argparse.ArgumentParser(
        description="Archived news study. Replay stages update results and append trials. No inference or downloads."
    )
    parser.add_argument(
        "action", choices=["verify", *STAGES], nargs="?", default="verify"
    )
    action = parser.parse_args().action
    if action == "verify":
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(ANALYSIS.parent / "tests")],
            check=True,
        )
        return
    # Keep original imports of frozen r09/r12-r18 files intact. Separate processes
    # give each stage fresh module-level snapshots of the preceding results.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ANALYSIS), env.get("PYTHONPATH")])
    )
    for name in STAGES[action]:
        print(name, flush=True)
        subprocess.run([sys.executable, str(STUDY / f"{name}.py")], env=env, check=True)


if __name__ == "__main__":
    main()
