#!/usr/bin/env python
"""WRR_draft/2d_bioswale (the shipped deck: STAB 2, FCT, seepage face on, its own linear solve) run to T=TEND with OUT
outputs; prints RESULT {json} with the accepted steps, the failed attempts, the Newton iterations, the largest step and the
final pressure head. Run by test_richards_bioswale_dt.py. FD=1 instead checks the Jacobian Newton uses (the edge kernel's,
LSCHEME_L = 0) against a central difference of the residual at the state the run ends with."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "richards", "WRR_draft", "2d_bioswale")
sys.path.insert(0, DECK)
import numpy as np
from proteus import Comm, NumericalSolution, StepControl, default_s, defaults, runtime
import bio2d_convergence_p as p
import bio2d_convergence_n as n
comm = Comm.get()
p.name = "bio"
for key in ("nonlinearIterationsFloor", "nonlinearIterationsCeil", "maxLineSearches"):
    if key in os.environ:
        setattr(n, key, int(os.environ[key]))
tend, nout = float(os.environ.get("TEND", "1e-3")), int(os.environ.get("OUT", "5"))
system = defaults.System_base(); system.name = "bio"; system.sList = [default_s]
system.tnList = [0.0, 1.0e-8] + [tend * (i + 1) / nout for i in range(nout)]
count = dict(steps=0, failed=0, its=0, dt_max=0.0)
H = StepControl.HeuristicNL_dt_controller
_choose, _retry = H.choose_dt_model, H.retryStep_solverFailure


def choose(self):
    count["steps"] += 1
    count["its"] += self.model.solver.solverList[-1].its
    count["dt_max"] = max(count["dt_max"], float(self.model.levelModelList[-1].timeIntegration.dt))
    return _choose(self)


def retry(self):
    count["failed"] += 1
    count["its"] += self.model.solver.solverList[-1].its
    return _retry(self)


H.choose_dt_model, H.retryStep_solverFailure = choose, retry
ns = NumericalSolution.NS_base(system, [p], [n], system.sList, runtime.RunOptions())
ns.calculateSolution("bio")
model = ns.modelList[0]
lm = model.levelModelList[-1]
row = dict(count, ranks=comm.size(), t=float(ns.systemStepController.t_system_last),
           floor=n.nonlinearIterationsFloor, ceil=n.nonlinearIterationsCeil, maxLineSearches=n.maxLineSearches)
if os.environ.get("FD"):
    import scipy.sparse as sp
    solver = model.solver.solverList[-1]
    u = model.uList[-1].copy()
    r = np.zeros_like(u)
    lm.getResidual(u, r)
    lm.getJacobian(solver.J)
    rowptr, colind, vals = solver.J.getCSRrepresentation()
    J = sp.csr_matrix((vals.copy(), colind.copy(), rowptr.copy()), shape=(len(u), len(u)))
    du = np.random.default_rng(0).standard_normal(len(u)) * 1e-6 * max(1.0, np.abs(u).max())
    rp, rm = np.zeros_like(u), np.zeros_like(u)
    lm.getResidual(u + du, rp)
    lm.getResidual(u - du, rm)
    fd = (rp - rm) / 2.0
    row.update(fd_max=float(np.abs(fd).max()), fd_err=float(np.abs(fd - J @ du).max()),
               lscheme_L=float(lm.coefficients.LSCHEME_L), stabilization=int(lm.kernelStabilizationType()))
nO = lm.mesh.nNodes_owned
u = np.asarray(lm.u[0].dof)[:nO]
mpi = comm.comm.tompi4py()
from mpi4py import MPI
row.update(norm2=float(mpi.allreduce(float(np.sum(u ** 2)), MPI.SUM)), umax=float(mpi.allreduce(float(np.abs(u).max()), MPI.MAX)))
if comm.rank() == 0:
    print("RESULT " + json.dumps(row), flush=True)
