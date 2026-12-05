"""Run the correctness harness (lesson 21.3).

    python labs/module-21/lesson-03/run_harness.py                 # your z-loss kernel (lab.py), 3 scales
    LAB_TARGET=solution python labs/module-21/lesson-03/run_harness.py
    python labs/module-21/lesson-03/run_harness.py --buggy         # the five planted bugs in buggy.py
    python labs/module-21/lesson-03/run_harness.py --course        # the unchanged course kernel

Every case compares against the float64 PyTorch reference (frontierlab.kernels.reference). Through
the interpreter on a CPU; set TRITON_INTERPRET=0 on an Ampere-or-newer GPU and pass --device cuda
to check the compiled kernel too.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import frontierlab.kernels  # noqa: F401  (before triton)

from frontierlab.kernels.harness import all_ok, ce_cases, check_ce, report  # noqa: E402
from frontierlab.labkit import load_target  # noqa: E402

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buggy", action="store_true", help="run the harness on the five planted bugs")
    ap.add_argument("--course", action="store_true", help="run it on the unchanged course kernel")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--scales", type=float, nargs="*", default=[0.0, 1e-4, 1e-2], help="z-loss scales")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.buggy:
        sys.path.insert(0, str(HERE))
        import buggy
        for name, fn in buggy.all_buggy(args.block).items():
            rows = check_ce(fn, ce_cases(block=args.block))
            print(f"\n=== {name}: {'all cases pass' if all_ok(rows) else 'FAILS'}")
            print(report(rows))
    elif args.course:
        from frontierlab.kernels.cross_entropy import harness_fn
        print(report(check_ce(harness_fn, ce_cases(block=args.block))))
    else:
        lab = load_target(str(HERE / "test_lab.py"))
        print(f"checking {os.environ.get('LAB_TARGET', 'lab')}.py: ce_zloss")
        for s in args.scales:
            rows = check_ce(lambda *a, **k: lab.ce_zloss(*a, **k, block=args.block),
                            ce_cases(block=args.block, lse_square_scale=s))
            print(f"\n=== lse_square_scale = {s:g}: {'PASS' if all_ok(rows) else 'FAIL'}")
            print(report(rows))
    print(f"\n{time.perf_counter() - t0:.1f} s (interpreter: correctness only, these times mean nothing)")


if __name__ == "__main__":
    main()
