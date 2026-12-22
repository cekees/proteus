"""The gate runs of the ADR family on the engine (E2): every deck of the list below in check mode (engine_adr.py), serial and on N ranks,
and one table of the residual and Jacobian maxima (relative to the run's largest entry), the calls the engine answered, and what it left
to proteus and why.

  python adr_decks.py OUT_DIR [--ranks 1,4] [--only NAME,...] [--timeout SECONDS]

The list is the engine usage map's broad list of article decks for ADR, TADR and Richards (decision E2, until C52 names the figure decks)
plus the in-tree tests' decks; `context` sets the deck's own options (the Galerkin variant where a deck has one). Each deck runs in a copy
of its directory under OUT_DIR. On N > 1 ranks the deck's serial-only direct solver is replaced by PETSc's KSP with MUMPS (a wrapper n
module; the residual and Jacobian calls compared are the same). A run past its time limit keeps the numbers of the calls it made (the
report is written every 25 calls). Needs the proteus build on PYTHONPATH and adrh_adr (sh adr_build.sh); every run has a time limit.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# name, directory (from the source root), p module, n module, context, the family it exercises, what the list calls it
DECKS = [
    # Richards: in-tree tests' decks
    ('richards_test_1_stab0', 'test/richards/test_1', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py',
     'STABILIZATION_TYPE=0 FCT=False', 'richards', 'test'),
    ('richards_test_1_stab2', 'test/richards/test_1', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py',
     'STABILIZATION_TYPE=2 FCT=False', 'richards', 'test'),
    ('richards_test_2_hydrus_stab0', 'test/richards/test_2_HYDRUS', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py',
     'STABILIZATION_TYPE=0 FCT=False', 'richards', 'test'),
    ('richards_test_3_stab0', 'test/richards/test_3', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py',
     'STABILIZATION_TYPE=0 FCT=False', 'richards', 'test'),
    ('richards_test_3_fct', 'test/richards/test_3', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py',
     'STABILIZATION_TYPE=2 FCT=True', 'richards', 'test'),
    ('griffiths_lane_6', 'test/griffiths_lane_6', 're_gl_6_3d_p.py', 're_gl_6_3d_n.py', '', 'richards', 'test'),
    ('proteus_tests_richards_2d', 'proteus/tests/richards', 're_vgm_sand_10x10m_2d_p.py', 're_vgm_sand_10x10m_2d_c0p1_n.py', '',
     'richards', 'art:Richards'),
    ('proteus_tests_richards_3d', 'proteus/tests/richards', 're_vgm_sand_10x10x10_3d_p.py', 're_vgm_sand_10x10x10_3d_c0p1_n.py', '',
     'richards', 'art:Richards'),
    ('proteus_tests_richards_1d', 'proteus/tests/richards', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py', '',
     'richards', 'art:Richards'),
    # Richards: the article trees
    ('art_celia', 'test/richards/WRR_draft/test_1', 'celia_p.py', 'celia_n.py', '', 'richards', 'art:Richards'),
    ('art_fluid_flower', 'test/richards/WRR_draft/Fluid_Flower_Domain', 'CCS_p.py', 'CCS_n.py', '', 'richards', 'art:Richards'),
    ('art_seepage_2d', 'test/richards/WRR_draft/seepage/input/2d', 'bio2d_convergence_p.py', 'bio2d_convergence_n.py', '', 'richards',
     'art:Richards'),
    ('art_seepage_3d', 'test/richards/WRR_draft/seepage/input/3d', 'Bioswales3d_p.py', 'Bioswales3d_n.py', '', 'richards', 'art:Richards'),
    ('art_bioswale_2d', 'test/richards/WRR_draft/2d_bioswale', 'bio2d_convergence_p.py', 'bio2d_convergence_n.py', '', 'richards',
     'art:Richards'),
    ('art_bioswale_3d', 'test/richards/WRR_draft/3d_bioswale', 'Bioswales3d_p.py', 'Bioswales3d_n.py', '', 'richards', 'art:Richards'),
    ('art_raingarden', 'test/richards/WRR_draft/raingarden', 'Raingarden_p.py', 'Raingarden_n.py', '', 'richards', 'art:Richards'),
    ('art_theis', 'test/richards/WRR_draft/Theis_convergence', 'Theis_p.py', 'Theis_n.py', '', 'richards', 'art:Richards'),
    ('art_input_raingarden', 'test/richards/WRR_input_files/Raingarden', 'Raingarden_p.py', 'Raingarden_n.py', '', 'richards',
     'art:Richards'),
    ('art_input_bio2d', 'test/richards/WRR_input_files/bio2d', 'Raingarden_p.py', 'Raingarden_n.py', '', 'richards', 'art:Richards'),
    ('art_input_tracy', 'test/richards/WRR_input_files/Tracy_convergence', 're_vgm_sand_10x10m_2d_p.py', 're_vgm_sand_10x10m_2d_c0p1_n.py',
     '', 'richards', 'art:Richards'),
    ('art_input_test_1', 'test/richards/WRR_input_files/test_1', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py', '',
     'richards', 'art:Richards'),
    ('art_input_test_2', 'test/richards/WRR_input_files/test_2', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py', '',
     'richards', 'art:Richards'),
    ('art_input_test_3', 'test/richards/WRR_input_files/test_3', 're_vgm_sand_10m_1d_p.py', 're_vgm_sand_10m_1d_c0p1_n.py', '',
     'richards', 'art:Richards'),
    ('art_bio2d_fct', 'test/richards/bio2d_FCT', 'bio2d_convergence_p.py', 'bio2d_convergence_n.py', '', 'richards', 'art:Richards'),
    ('hornung_messing', 'test/richards/hornung_messing', 'hm_2d_p.py', 'hm_2d_n.py', '', 'richards', 'test'),
    # ADR: the Hybrid article's decks
    ('ladr_fitted_2d', 'test/ci', 'ladr_fitted_2d_p.py', 'ladr_fitted_2d_n.py', 'test=2.0', 'adr', 'art:Hybrid'),
    ('ladr_sgs_2d', 'test/ci', 'ladr_sgs_2d_p.py', 'ladr_sgs_2d_n.py', '', 'adr', 'art:Hybrid'),
    ('adr_bl_3d', 'test/ci', 'adr_bl_3d_p.py', 'adr_bl_3d_c0p1_n.py', '', 'adr', 'art:Hybrid'),
    ('adr_3d', 'test/ci', 'adr_3d_p.py', 'adr_3d_c0p1_n.py', '', 'adr', 'art:Hybrid'),
    ('ladr_ss_2d', 'test/ci', 'ladr_ss_2d_p.py', 'ladr_ss_2d_c0p1_n.py', '', 'adr', 'art:Hybrid'),
    ('ladr_ss_3d', 'test/ci', 'ladr_ss_3d_p.py', 'ladr_ss_3d_n.py', '', 'adr', 'art:Hybrid'),
    ('ladr_3p_2d', 'test/ci', 'ladr_3p_2d_p.py', 'ladr_3p_2d_c0pk_n.py', '', 'adr', 'art:Hybrid'),
    # TADR
    ('tadr_test', 'test/TADR', 'thelper_tadr_p.py', 'thelper_tadr_n.py', '', 'tadr', 'test'),
    ('tadr_smooth', 'test/TADR/Smooth_analytical_solution', 'thelper_tadr_p.py', 'thelper_tadr_n.py', '', 'tadr', 'test'),
]

WRAP = """from {n} import *
from proteus.LinearSolvers import KSP_petsc4py as _KSP
multilevelLinearSolver = _KSP
levelLinearSolver = _KSP
linearSmoother = None
linear_solver_options_prefix = 'engadr_'
"""
PARALLEL_PETSC = "-engadr_ksp_type preonly -engadr_pc_type lu -engadr_pc_factor_mat_solver_type mumps"


def run(deck, ranks, out, timeout, python, mpiexec):
    name, d, p, n, context, family, label = deck
    work = os.path.join(out, '%s_np%d' % (name, ranks))
    if os.path.isdir(work):
        shutil.rmtree(work)
    shutil.copytree(os.path.join(ROOT, d), work, ignore=shutil.ignore_patterns('*.h5', '*.xmf', '*.ipynb', '*.png', '*.pdf', '*.log',
                                                                               '__pycache__', 'comparison_files'))
    nmod = n
    petsc = []
    if ranks > 1:
        nmod = 'engadr_wrap_' + n
        with open(os.path.join(work, nmod), 'w') as f:
            f.write(WRAP.format(n=n[:-3]))
        petsc = ['-P', PARALLEL_PETSC]
    report = os.path.join(work, 'engine_report')
    env = dict(os.environ, ENGINE_ADR='%s=check' % family, ENGINE_ADR_REPORT=report, OMP_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join([work, ROOT, os.environ.get('PYTHONPATH', '')]))
    cmd = [python, os.path.join(HERE, 'engine_adr.py'), 'run', p, nmod] + (['-C', context] if context else []) + petsc
    if ranks > 1:
        cmd = [mpiexec, '-n', str(ranks)] + cmd
    status = 'ok'
    try:
        with open(os.path.join(work, 'run.log'), 'w') as log:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        if rc != 0:
            status = 'exit %d' % rc
    except subprocess.TimeoutExpired:
        status = 'time limit %ds' % timeout
    rows = []
    for path in sorted(glob.glob(report + '.*.json')):
        try:
            with open(path) as f:
                rows.append(json.load(f).get(family, {}))
        except ValueError:
            pass
    return summarize(name, family, label, ranks, status, rows, work)


def summarize(name, family, label, ranks, status, rows, work):
    s = dict(deck=name, family=family, label=label, ranks=ranks, status=status, R=0.0, J=0.0, engine_R=0, engine_J=0, calls_R=0,
             calls_J=0, fallback={}, others={})
    for r in rows:
        s['R'] = max(s['R'], r.get('worst', {}).get('globalResidual', 0.0))
        s['J'] = max(s['J'], r.get('worst_j', 0.0))
        s['Rcall'] = max(s.get('Rcall', 0.0), r.get('worst_call_r', 0.0))
        s['Jcall'] = max(s.get('Jcall', 0.0), r.get('worst_call_j', 0.0))
        for k in ('engine_calls', 'engine_jac_calls', 'calls', 'jac_calls'):
            s[{'engine_calls': 'engine_R', 'engine_jac_calls': 'engine_J', 'calls': 'calls_R', 'jac_calls': 'calls_J'}[k]] += r.get(k, 0)
        for key in ('fallback', 'others'):
            for why, c in r.get(key, {}).items():
                s[key][why] = s[key].get(why, 0) + c
    if not rows:
        s['status'] += ' (no report)'
        try:
            with open(os.path.join(work, 'run.log')) as f:
                tail = [l.strip() for l in f.readlines() if l.strip()][-1:]
            s['status'] += ': ' + (tail[0][:160] if tail else '')
        except OSError:
            pass
    return s


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--ranks', default='1,4')
    ap.add_argument('--only', default='')
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--mpiexec', default=os.path.join(os.path.dirname(sys.executable), 'mpiexec'))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    only = set(x for x in a.only.split(',') if x)
    table = os.path.join(a.out, 'table.jsonl')
    for deck in DECKS:
        if only and deck[0] not in only:
            continue
        for ranks in [int(x) for x in a.ranks.split(',')]:
            s = run(deck, ranks, a.out, a.timeout, a.python, a.mpiexec)
            with open(table, 'a') as f:
                f.write(json.dumps(s) + '\n')
            print('%-30s np%d %-22s R %.1e J %.1e (call %.1e %.1e) engine R %d/%d J %d/%d  %s %s' % (
                s['deck'], ranks, s['status'][:22], s['R'], s['J'], s.get('Rcall', 0.0), s.get('Jcall', 0.0), s['engine_R'], s['calls_R'], s['engine_J'], s['calls_J'],
                '; '.join('%s (%d)' % kv for kv in s['fallback'].items()), '; '.join('%s (%d)' % kv for kv in s['others'].items())),
                flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
