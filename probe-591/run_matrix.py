"""#591 direction 4: main's scan (PROBE_SCAN=1) against the dense tally, one binary, interleaved, run k under seed k.
python3 run_matrix.py <out-dir> <runs> <config-set>"""
import json, os, subprocess, sys, time
out, runs, which = sys.argv[1], int(sys.argv[2]), sys.argv[3]
COPIES = [int(c) for c in os.environ.get("COPIES_SET", "2,8").split(",")]
BIN = os.environ.get("P591BIN", "/tmp/p591bin")
BENCH = "/Users/kristof/Projects/numfaber/scripts/bench.py"
small = [("form_probe", c, 4_000_000, k, 4) for c in ["difficult", "uniform", "slope", "akm", "akm_wide", "hubs"] for k in COPIES]
small += [("form_probe", "difficult", 4_000_000, 8, 1)] if 8 in COPIES else []
graphs = [("factor_probe", c, s, k, 4) for c, s in [("grid2d", 1000), ("grid3d", 80), ("ba", 300000)] for k in COPIES]
large = [("form_probe", "difficult", 40_000_000, k, 4) for k in COPIES]
configs = {"small": small, "graphs": graphs, "large": large}[which]
os.makedirs(out, exist_ok=True)
start, total, done = time.time(), len(configs) * runs * 2, 0
for k in range(runs):
    for (binary, case, size, copies, threads) in configs:
        for arm in ("scan", "dense"):
            env = dict(os.environ, COPIES=str(copies), SEED=str(k), ARM=arm, BUDGET="all")
            env.pop("PROBE_SCAN", None)
            if arm == "scan":
                env["PROBE_SCAN"] = "1"
            # BASE_BIN: the base arm from its own build, not PROBE_SCAN in the candidate's.
            base_bin = os.environ.get("BASE_BIN")
            if base_bin and arm == "scan":
                env.pop("PROBE_SCAN", None)
            where = base_bin if (base_bin and arm == "scan") else BIN
            cmd = ["python3", BENCH, "--log", f"{out}/runs.log", "--", f"{where}/{binary}", case, str(size), str(threads)]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            line = next(l for l in res.stdout.splitlines() if l.startswith("{"))
            r = json.loads(line)
            r["case"] = f"{case}/{size}/c{copies}"
            with open(f"{out}/{ 'base' if arm == 'scan' else 'cand' }.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            done += 1
            el = time.time() - start
            with open(f"{out}/progress.log", "a") as f:
                f.write(f"{which} run {k+1}/{runs} {r['case']} t{threads} {arm}: form/factor {r['phases'].get('form', r['phases'].get('factor'))['wall_s']:.3f}s pcg {r['pcg_iters']} load {r['load']} | {done}/{total}, {el:.0f}s, ~{el/done*(total-done):.0f}s left\n")
