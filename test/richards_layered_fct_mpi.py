#!/usr/bin/env python
"""Infiltration through a horizontal interface between two soils, edge-based scheme with FCT (STABILIZATION_TYPE 2); run by
test_richards_fct_soil_bounds.py, serially and under mpiexec.

A 0.4 m x 1 m column, coarse sand above y = 0.5 and loam below, at psi = -2 m, ponded at the top with psi = 0.05. Moisture content
jumps across the interface and pressure head does not. Around every FCT step the driver measures, at the owned nodes with no
Dirichlet data,

    viol      how far the corrected pressure head leaves the range of the low-order pressure heads of the node and its neighbours,
    cons      |sum_i ML_i (m_lim,i - m_low,i)| / sum_i ML_i m_low,i: what the limited fluxes create or destroy (serial only),
    clip      the same sum for the mass of the pressure head that the inversion returns (serial only).

Environment: BOUNDS (1: FCT_PRESSURE_BOUNDS, 0: the neighbours' moisture content), SOILS (2, or 1: loam in both layers), NN (nodes
across the column), NSTEPS, DT, PART_TYPE (node | element). Rank 0 prints one line ``RESULT {json}``.
"""
import json
import os

from proteus import runtime
comm = runtime.start()

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from proteus import Domain, FemTools, MeshTools, NumericalFlux, NumericalSolution, Quadrature, default_s, defaults
from proteus.LinearAlgebraTools import SparseMatrix
from proteus.LinearSolvers import KSP_petsc4py
from proteus.NonlinearSolvers import Newton
from proteus.StepControl import FixedStep
from proteus.kernels import Richards

nn = int(os.environ.get("NN", "9"))
nSteps = int(os.environ.get("NSTEPS", "20"))
DT = float(os.environ.get("DT", "1.0e-3"))
soils = int(os.environ.get("SOILS", "2"))
part = {"element": MeshTools.MeshParallelPartitioningTypes.element,
        "node": MeshTools.MeshParallelPartitioningTypes.node}[os.environ.get("PART_TYPE", "node")]
LX, LY, YI = 0.4, 1.0, 0.5
PSI0, PONDING = -2.0, 0.05

# index 0 is unused; 1 = loam (below), 2 = coarse sand (above): the soils of the bioswale's base and swale
nVG = np.array([1.89, 1.89, 2.68])
alphaVG = np.array([7.5, 7.5, 14.5])
thetaR = np.array([0.065, 0.065, 0.045])
thetaSR = np.array([0.41, 0.41, 0.43]) - thetaR
Ks = np.array([1.06, 1.06, 7.128])
if soils == 1:
    for a in (nVG, alphaVG, thetaR, thetaSR, Ks):
        a[2] = a[1]

tags = {"bottom": 1, "side": 2, "top": 3, "interface": 0}
vertices = [[0., 0.], [LX, 0.], [LX, YI], [LX, LY], [0., LY], [0., YI]]
domain = Domain.PlanarStraightLineGraphDomain(
    vertices=vertices, vertexFlags=[1, 1, 2, 3, 3, 2],
    segments=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [5, 2]], segmentFlags=[1, 2, 2, 3, 2, 2, 0],
    regions=[[0.1, 0.1], [0.1, 0.9]], regionFlags=[1, 2], name="layers")
if comm.rank() == 0:
    domain.writePoly("layers")
comm.barrier()
domain = Domain.PlanarStraightLineGraphDomain("layers")
h = LX / (nn - 1)
domain.MeshOptions.triangleOptions = "pAq30Dena%.12f" % (0.5 * h * h,)
domain.MeshOptions.parallelPartitioningType = part
domain.MeshOptions.nLayersOfOverlapForParallel = 1

p = defaults.Physics_base(nd=2, name="layered")
p.domain = domain
p.LevelModelType = Richards.LevelModel
p.coefficients = Richards.Coefficients(2, np.stack([Ks, Ks], axis=1), nVG, alphaVG, thetaR, thetaSR, gravity=np.array([0., -1., 0.]),
                                       density=1.0, beta=0.0, diagonal_conductivity=True, STABILIZATION_TYPE=2, LUMPED_MASS_MATRIX=False,
                                       FCT=True, FCT_PRESSURE_BOUNDS=os.environ.get("BOUNDS", "1") == "1",
                                       # accept every correction (the default cap of 1 m on it rejects whole steps, which
                                       # would hide what the bounds do), and keep the weak Dirichlet block out of the fluxes
                                       FCT_DU_MAX=float(os.environ.get("DU_MAX", "1.0e30")), FCT_BND_DIFF=True)


def dirichlet(x, flag):
    if flag == tags["top"] or x[1] >= LY - 1.0e-10:
        return lambda x, t: PONDING
    if flag == tags["bottom"] or x[1] <= 1.0e-10:
        return lambda x, t: PSI0


class Initial(object):
    def uOfXT(self, x, t):
        return PONDING if x[1] >= LY - 1.0e-10 else PSI0


p.initialConditions = {0: Initial()}
p.dirichletConditions = {0: dirichlet}
p.fluxBoundaryConditions = {0: "noFlow"}
p.advectiveFluxBoundaryConditions = {0: lambda x, flag: None}
p.diffusiveFluxBoundaryConditions = {0: {}}

n = defaults.Numerics_base()
n.timeIntegration = Richards.ThetaScheme
n.timeOrder = 1
n.stepController = FixedStep
n.DT = DT
n.femSpaces = {0: FemTools.C0_AffineLinearOnSimplexWithNodalBasis}
n.elementQuadrature = Quadrature.SimplexGaussQuadrature(2, 4)
n.elementBoundaryQuadrature = Quadrature.SimplexGaussQuadrature(1, 4)
n.triangleOptions = domain.MeshOptions.triangleOptions
n.multilevelNonlinearSolver = n.levelNonlinearSolver = Newton
n.fullNewtonFlag = True
n.nl_atol_res = 1.0e-10
n.tolFac = 0.0
n.maxNonlinearIts = 50
n.maxLineSearches = 10
n.matrix = SparseMatrix
n.numericalFluxType = NumericalFlux.Advection_DiagonalUpwind_Diffusion_IIPG_exterior
n.multilevelLinearSolver = n.levelLinearSolver = KSP_petsc4py
n.linearSmoother = None
n.linearSolverConvergenceTest = "r-true"
n.l_atol_res = 1.0e-13
n.parallelPartitioningType = part
n.nLayersOfOverlapForParallel = 1
options = PETSc.Options()
options.setValue("ksp_type", "preonly")
options.setValue("pc_type", "lu")
options.setValue("pc_factor_mat_solver_type", "superlu_dist" if comm.size() > 1 else "superlu")

seen = dict(steps=0, rejected=0, viol=0.0, violInterface=0.0, cons=0.0, clip=0.0, corrected=0.0)
_step, _invert = Richards.LevelModel.FCTStep, Richards.LevelModel.invert


def invert(self, u, ulow):
    seen["mLim"] = np.array(u)
    return _invert(self, u=u, ulow=ulow)


def FCTStep(self):
    low = self.u[0].dof.copy()
    _step(self)
    psi = self.u[0].dof
    rowptr, col, _ = self.MC_global.getCSRrepresentation()
    N, nO = len(rowptr) - 1, self.mesh.nNodes_owned
    row = np.repeat(np.arange(N), np.diff(rowptr))
    lo, hi = np.full(N, np.inf), np.full(N, -np.inf)
    np.minimum.at(lo, row, low[col])
    np.maximum.at(hi, row, low[col])
    mat = self.freeDOFMaterialTypes
    atInterface = np.zeros(N, bool)
    np.logical_or.at(atInterface, row, mat[row] != mat[col])
    v = np.maximum(np.maximum(lo - psi[:N], psi[:N] - hi), 0.0)
    v[self.min_m_bc < 1.0e9] = 0.0
    m = mat[:N]
    theta = thetaR[m] + thetaSR[m] * (1.0 + (alphaVG[m] * np.maximum(-psi[:N], 0.0)) ** nVG[m]) ** (1.0 / nVG[m] - 1.0)
    total = float(np.sum(self.ML * self.mLow))
    seen["steps"] += 1
    seen["rejected"] += int(not self.fctCorrectionApplied)
    seen["viol"] = max(seen["viol"], float(v[:nO].max()))
    seen["violInterface"] = max(seen["violInterface"], float(v[:nO][atInterface[:nO]].max(initial=0.0)))
    seen["cons"] = max(seen["cons"], abs(float(np.sum(self.ML * (seen["mLim"] - self.mLow)))) / total)
    seen["clip"] = max(seen["clip"], abs(float(np.sum(self.ML * (theta - self.mLow)))) / total)
    seen["corrected"] = max(seen["corrected"], float(np.abs(psi - low)[:nO].max()))


Richards.LevelModel.FCTStep, Richards.LevelModel.invert = FCTStep, invert
so = defaults.System_base(name="layered", pnList=[(p, n)], sList=[default_s])
so.tnList = [DT * k for k in range(nSteps + 1)]
ns = NumericalSolution.NS_base(so, [p], [n], so.sList, runtime.RunOptions())
# The model gives a node on the interface the soil of its first element in the local numbering, so the choice depends on the partition
# (a difference between serial and 2 ranks of 2e-2 m here, with FCT off too). Choose by position: the comparison is of the limiter.
_lm = ns.modelList[0].levelModelList[-1]
_lm.freeDOFMaterialTypes[:] = np.where(_lm.mesh.nodeArray[:len(_lm.freeDOFMaterialTypes), 1] > YI + 1.0e-10, 2, 1)
ns.calculateSolution("layered")

lm = ns.modelList[0].levelModelList[-1]
nO = lm.mesh.nNodes_owned
u = np.asarray(lm.u[0].dof)[:nO]
mc = comm.comm.tompi4py()
out = dict(ranks=comm.size(), steps=seen["steps"], rejected=seen["rejected"], t=float(ns.systemStepController.t_system_last), nodes=mc.allreduce(int(nO), MPI.SUM),
           norm2=float(mc.allreduce(float(np.sum(u ** 2)), MPI.SUM)), umin=float(mc.allreduce(float(u.min()), MPI.MIN)),
           umax=float(mc.allreduce(float(u.max()), MPI.MAX)))
for key in ("viol", "violInterface", "corrected"):
    out[key] = float(mc.allreduce(seen[key], MPI.MAX))
if comm.size() == 1:
    out.update(cons=seen["cons"], clip=seen["clip"])
if comm.rank() == 0:
    print("RESULT " + json.dumps(out), flush=True)
