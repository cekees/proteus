#!/usr/bin/env python
"""The engine's Phase 2 gate: the in-tree tests that build a level-set model (VOF, NCLS, RDLS, MCorr; CLSVOF's users), run with the engine on.

    python test/engine_levelset_gate.py [--engine on|check] [--jobs N] [--timeout S] [--out DIR] [FILE ...]

Each file runs as ``python -m pytest FILE`` in a process whose environment has ``PROTEUS_ENGINE=<engine>`` and ``PROTEUS_ENGINE_SITE=1`` with
``test/engine_site`` first on PYTHONPATH (its sitecustomize.py installs proteus.EngineSwitch at the first NumericalSolution.NS_base of every
process: pytest, its xdist workers, and the helpers the multi-rank tests launch under ``mpiexec`` on 2 and 4 ranks). A file that fails is run
again with the engine off, to tell a failure of the engine from one the file has anyway. What the engine answered is read back from
``$PROTEUS_ENGINE_TOTALS/<pid>.json`` (EngineSwitch.totals()): per model the calls, the calls the engine answered, and the calls it left to
proteus with the reason it refused (the driver's refusals by name).

Writes ``gate.json`` and ``gate.md`` (a table per file: result with the engine on, with it off when that was run, calls and answered
calls per model, the refusals) into ``--out`` and exits 1 if a file fails with the engine on and passes with it off.
With no FILE the default list is the files of ``LEVELSET_FILES`` (the in-tree tests that mention a level-set model or a TwoPhaseFlow deck).
Needs the engine module: ``sh experimental/adrh/build.sh gen`` (or CMake's adrh_gen), or engine_module.py's build on demand
(PROTEUS_ENGINE_BUILD=1).
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))

#: every in-tree test file (relative to test/) that builds a VOF, NCLS, RDLS or MCorr model or a TwoPhaseFlow deck (2026-12-22)
LEVELSET_FILES = """
CLSVOF/disc_ICs/test_CLSVOF_discICs.py CLSVOF/pure_level_set/test_clsvof.py CLSVOF/pure_level_set/test_clsvof_variants.py
CLSVOF/with_RANS2P/test_clsvof_with_rans2p.py CLSVOF/with_RANS3PF/test_clsvof_with_rans3pf.py
LS_with_edgeBased_EV/MCorr/test_mcorr.py LS_with_edgeBased_EV/NCLS/test_ncls.py LS_with_edgeBased_EV/NCLS/test_ncls_variants.py
LS_with_edgeBased_EV/VOF/test_vof.py
TwoPhaseFlow/test_TwoPhaseFlow.py TwoPhaseFlow/test_level_set_preconditioner.py TwoPhaseFlow/test_ncls_no_bc_dirichlet.py
TwoPhaseFlow/test_rans2p_preconditioner.py
levelset/rotation/test_mcorr_jacobian_quadrature.py levelset/vortex2D/test_mcorr_bisection.py levelset/vortex2D/test_mcorr_correction_types.py
levelset/vortex2D/test_mcorr_jacobian.py levelset/vortex2D/test_rdls_normal.py levelset/vortex2D/test_redist_psitc.py
porosity/test_porosity.py
test_archive_declared_fields.py test_archive_fields.py test_clsvof_boundary_kinds.py test_clsvof_spinup_parallel.py
test_coupled_quadrature_level_set.py test_cut_cell_flag_guards.py test_delayed_lag_state.py test_flcbdf_small_dt.py
test_hotstart_levelset.py test_hotstart_module_paths.py test_hotstart_rk.py test_hotstart_static_mesh.py test_jacobian_oracle.py
test_kernel_retry_state.py test_levelset_force_strong_flag.py test_mcorr_element_solves.py test_mcorr_partition_independence.py
test_ncls_edge_partition_independence.py test_newton_divergence_guard.py test_partition_mesh_check.py test_rank_interface_flux.py
test_rdls_subgrid_error_lag.py test_ssp_stage_state.py test_state_contract.py test_state_every.py test_state_mode_dofs.py test_state_oracle.py
test_step_resource_growth.py test_step_retry.py test_subdomain_mesh_size.py test_timed_checkpoint.py test_twophaseflow_outputstepping.py
test_twophaseflow_partition_independence.py test_vof_partition_independence.py test_vos_partition_independence.py
""".split()


def run_file(path, engine, timeout, workdir, with_engine=True):
    """One pytest run of ``path``: (status, seconds, totals, output tail). ``status``: passed | failed | timeout | no tests."""
    totals_dir = tempfile.mkdtemp(prefix="totals_", dir=workdir)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        ([os.path.join(HERE, "engine_site")] if with_engine else []) + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    if with_engine:
        env.update(PROTEUS_ENGINE=engine, PROTEUS_ENGINE_SITE="1", PROTEUS_ENGINE_TOTALS=totals_dir)
    else:
        for k in ("PROTEUS_ENGINE", "PROTEUS_ENGINE_SITE"):
            env.pop(k, None)
    env.setdefault("FI_PROVIDER", "tcp")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
    t0 = time.time()
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", path],
                             cwd=HERE, env=env, capture_output=True, text=True, timeout=timeout)
        text = out.stdout + out.stderr
        status = {0: "passed", 5: "no tests"}.get(out.returncode, "failed")
        # a file whose tests all skip is 'passed' with 0 passed: say so
        if status == "passed" and " passed" not in text and " skipped" in text:
            status = "skipped"
    except subprocess.TimeoutExpired as e:
        status, text = "timeout", ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
    totals = {}
    for name in os.listdir(totals_dir):
        with open(os.path.join(totals_dir, name)) as fh:
            for model, h in json.load(fh).items():
                t = totals.setdefault(model, {"calls": 0, "engine_calls": 0, "fallback": {}})
                t["calls"] += h["calls"]
                t["engine_calls"] += h["engine_calls"]
                for why, n in h.get("fallback", {}).items():
                    t["fallback"][why] = t["fallback"].get(why, 0) + n
    return status, round(time.time() - t0, 1), totals, text[-3000:]


def gate_one(path, engine, timeout, workdir):
    status, secs, totals, tail = run_file(path, engine, timeout, workdir)
    row = {"file": path, "engine": engine, "status": status, "seconds": secs, "totals": totals}
    if status in ("failed", "timeout"):
        row["tail"] = tail
        off, off_secs, _, off_tail = run_file(path, engine, timeout, workdir, with_engine=False)
        row["status_off"], row["seconds_off"] = off, off_secs
        if off != "passed":
            row["tail_off"] = off_tail
    return row


def table(rows):
    lines = ["| file | engine on | engine off (when it failed) | calls / answered per model | refused by name |", "|---|---|---|---|---|"]
    for r in rows:
        calls = "; ".join("%s %d / %d" % (m, t["calls"], t["engine_calls"]) for m, t in r["totals"].items() if t["calls"]) or "engine not reached"
        refused = {}
        for t in r["totals"].values():
            for why, n in t["fallback"].items():
                refused[why] = refused.get(why, 0) + n
        why = "<br>".join("%s (%d)" % (w[:160], n) for w, n in sorted(refused.items(), key=lambda kv: -kv[1])[:4])
        lines.append("| %s | %s (%.0f s) | %s | %s | %s |" % (
            r["file"], r["status"], r["seconds"],
            "%s (%.0f s)" % (r["status_off"], r["seconds_off"]) if "status_off" in r else "", calls, why))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="test files relative to test/ (default: LEVELSET_FILES)")
    ap.add_argument("--engine", default="on", help="PROTEUS_ENGINE for the runs: on (default), check, or vof=on,ncls=check")
    ap.add_argument("--jobs", type=int, default=1, help="files run at once (default 1: files that share a working directory clash)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per file (default 3600)")
    ap.add_argument("--out", default=".", help="where gate.json and gate.md go")
    args = ap.parse_args(argv)
    files = args.files or LEVELSET_FILES
    os.makedirs(args.out, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="engine_gate_")
    rows = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(gate_one, f, args.engine, args.timeout, workdir): f for f in files}
        for fut in concurrent.futures.as_completed(futures):
            row = fut.result()
            rows.append(row)
            print("%-70s %-8s %s" % (row["file"], row["status"], ("off: " + row["status_off"]) if "status_off" in row else ""), flush=True)
    rows.sort(key=lambda r: files.index(r["file"]))
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    with open(os.path.join(args.out, "gate.md"), "w") as fh:
        fh.write(table(rows))
    broke = [r["file"] for r in rows if r["status"] in ("failed", "timeout") and r.get("status_off") == "passed"]
    if broke:
        print("FAIL with the engine on, pass with it off:", ", ".join(broke))
    return 1 if broke else 0


if __name__ == "__main__":
    sys.exit(main())
