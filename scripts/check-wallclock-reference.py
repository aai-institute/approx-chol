#!/usr/bin/env python3
"""Compare a `wallclock_banded` run against the reference for its runner's CPU (#60).

Hosted runners come on several CPU models, so a time is only comparable with one
taken on the same CPU model and vCPU count, on the same workload. A run with no
such reference gets no verdict; its measurement is proposed as the reference.

A regression writes a GitHub job-summary alert but never fails the build, because
a wall-clock signal on shared runners is advisory. A bench that emitted no number
is breakage rather than a slow result, so that does fail. --update refreshes the
CPU's reference instead of comparing.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from pathlib import Path

DEFAULT_REFERENCE = "benches/wallclock_reference.json"


def emit(markdown: str) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
    print(markdown)


def set_output(name: str, value: str) -> None:
    """Hand a value to later workflow steps and jobs; a no-op outside Actions."""
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def runner_cpu() -> str:
    """The key a reference is stored under: CPU model and vCPU count."""
    model = platform.processor() or "unknown CPU"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        found = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
        if found:
            model = found[1].strip()
    return f"{model} x{os.cpu_count()}"


def reference_branch(cpu: str, workload: str) -> str:
    """One branch per CPU and workload, so a stale one never blocks a retuned bench."""
    slug = re.sub(r"[^a-z0-9]+", "-", cpu.lower()).strip("-")
    digest = hashlib.sha256(workload.encode()).hexdigest()[:8]
    return f"perf/reference-new-{slug}-{digest}"


def parse_bench_output(text: str) -> tuple[int, str]:
    best = re.findall(r"WALLCLOCK_BEST_NS=(\d+)", text)
    workload = re.findall(r"WALLCLOCK_WORKLOAD=(\S+)", text)
    if not best or not workload:
        raise SystemExit(
            "::error::bench emitted no WALLCLOCK_BEST_NS/WALLCLOCK_WORKLOAD; "
            "the harness is broken, not slow"
        )
    return int(best[-1]), workload[-1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", default=DEFAULT_REFERENCE)
    p.add_argument(
        "--bench-output",
        required=True,
        help="file holding the wallclock_banded harness's stdout",
    )
    p.add_argument("--commit", default=os.environ.get("GITHUB_SHA", "(local run)"))
    p.add_argument(
        "--cpu",
        help="CPU the bench ran on, when that is not this machine",
    )
    p.add_argument(
        "--update",
        action="store_true",
        help="refresh the CPU's reference if the measured time clears the noise floor, then exit",
    )
    args = p.parse_args()

    ref_path = Path(args.reference)
    reference = json.loads(ref_path.read_text())
    references = reference["references"]
    measured, workload = parse_bench_output(Path(args.bench_output).read_text())
    measured_ms = measured / 1e6
    cpu = args.cpu or runner_cpu()
    entry = references.get(cpu)
    # A reference for another workload says nothing about this one.
    comparable = entry is not None and entry["workload"] == workload

    set_output("cpu", cpu)
    set_output("best_ns", str(measured))
    set_output("workload", workload)

    if args.update:
        min_delta_pct = reference["refresh_min_delta_pct"]
        if comparable:
            delta_pct = (measured - entry["best_ns"]) / entry["best_ns"] * 100.0
            if abs(delta_pct) <= min_delta_pct:
                emit(
                    f"Reference for `{cpu}` unchanged: {measured_ms:.1f} ms vs "
                    f"{entry['best_ns'] / 1e6:.1f} ms ({delta_pct:+.1f}%) is inside "
                    f"the ±{min_delta_pct:.0f}% refresh floor."
                )
                return 0
        references[cpu] = {
            "best_ns": measured,
            "workload": workload,
            "commit": args.commit,
        }
        reference["references"] = dict(sorted(references.items()))
        ref_path.write_text(json.dumps(reference, indent=2) + "\n")
        emit(
            f"Updated the reference for `{cpu}` to {measured_ms:.1f} ms on `{workload}`."
        )
        return 0

    set_output("has_reference", "true" if comparable else "false")

    if not comparable:
        branch = reference_branch(cpu, workload)
        set_output("reference_branch", branch)
        reason = (
            f"The reference for `{cpu}` measures another workload, `{entry['workload']}`."
            if entry
            else f"`{cpu}` has no reference yet."
        )
        emit(
            f"⚠️ **No verdict.** {reason} Measured {measured_ms:.1f} ms on "
            f"`{workload}`. On main, the record job proposes this measurement as "
            f"the reference, on branch `{branch}`."
        )
        return 0

    threshold_pct = reference["threshold_pct"]
    baseline_ms = entry["best_ns"] / 1e6
    delta_pct = (measured - entry["best_ns"]) / entry["best_ns"] * 100.0

    if delta_pct > threshold_pct:
        # An annotation, because a green check's job summary is a page nobody opens.
        print(
            f"::warning::wall-clock regression on {cpu}: {measured_ms:.1f} ms vs "
            f"{baseline_ms:.1f} ms reference (+{delta_pct:.1f}%, threshold "
            f"+{threshold_pct:.1f}%) on {args.commit}"
        )
        emit(
            f"## 🚨 Wall-clock perf regression (non-blocking)\n\n"
            f"Merge `{args.commit}` slowed `{workload}`.\n\n"
            f"| metric | value |\n|---|---|\n"
            f"| runner CPU | `{cpu}` |\n"
            f"| best (this merge) | {measured_ms:.1f} ms |\n"
            f"| reference (same CPU) | {baseline_ms:.1f} ms |\n"
            f"| change | +{delta_pct:.1f}% |\n"
            f"| threshold | +{threshold_pct:.1f}% |\n\n"
            f"If this cost is expected, refresh the reference via the "
            f"**Perf Reference** workflow."
        )
    else:
        emit(
            f"✅ Wall-clock within reference on `{cpu}`: {measured_ms:.1f} ms vs "
            f"{baseline_ms:.1f} ms ({delta_pct:+.1f}%, threshold +{threshold_pct:.1f}%)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
