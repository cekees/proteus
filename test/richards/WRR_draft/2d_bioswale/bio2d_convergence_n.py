from proteus import *
from proteus.default_n import *
from bio2d_convergence_p import *
from proteus.default_so import *


#timeIntegration = BackwardEuler
timeIntegrator = ForwardIntegrator
#timeIntegration = FLCBDF
#stepController  = FLCBDF_controller
#systemStepControllerType = SplitOperator.Sequential_MinFLCBDFModelStep
rtol_u[0] = 1.0e-3
atol_u[0] = 1.0e-3
timeIntegration = BackwardEuler
stepController = HeuristicNL_dt_controller#FixedStep
#stepController = FixedStep
#nDTout = 1#int(T/DT)#int(T/DT) #100#int(T/DT)
#for controlling time stepping
if not galerkin:
    timeIntegration = Richards.ThetaScheme
timeOrder = 1
#stepController = Min_dt_controller
# Step-size window and Newton damping (engine-2 B4). The Jacobian is exact Newton for this residual (STABILIZATION_TYPE 2,
# LSCHEME_L 0: a central difference of the residual agrees with J du to 1e-6 relative); what kept dt at 1e-8 was one
# top-boundary node at the edge of the pond (x = 1.125, y = 5, VG n = 1.89 < 2, so k_r has an unbounded slope at psi = 0)
# where the first Newton update of each step jumps from the saturated to the dry side (|r| 20-70 -> 1e5) and the next
# 6-8 iterations creep back linearly (factor ~3.7 each): 10-13 iterations a step, above the old floor/ceil 6/12, so dt
# never grew and was cut. A backtracking line search removes the jump; the 10/16 window matches the iterations left.
# Measured, serial, T = 1e-5: 7009 steps, 50415 Newton its, 335 s -> 18 steps, 124 its, 1.1 s (pressure head l2 rel
# 1e-3); T = 0.3: did not finish (r32: 56694 steps reached t = 6.55e-5 in 1180 s) -> 227 steps, 0 failed, 1429 its, 12 s.
nonlinearIterationsFloor = 10
nonlinearIterationsCeil  = 16
dtNLgrowFactor = 2
dtNLreduceFactor = 0.5
dtNLfailureReduceFactor = 0.5
useInitialGuessPredictor= True
stepExact = True
nDTout = 200
DT = T/nDTout 
tnList = [0.0,1.0e-8]+[i*DT for i  in range(1,nDTout+1)]
atol_u[0] = 1.0e-3
rtol_u[0] = 1.0e-3

#DT = None#0.025#1.0e-1/timeScale
#nDTout = 100#int(T/DT)

femSpaces = {0:C0_AffineLinearOnSimplexWithNodalBasis}
#femSpaces = {0:C0_AffineQuadraticOnSimplexWithNodalBasis}

#elementQuadrature = SimplexGaussQuadrature(nd,4)

#elementBoundaryQuadrature = SimplexGaussQuadrature(nd-1,4)

elementQuadrature = SimplexLobattoQuadrature(nd,1)
#
elementBoundaryQuadrature = SimplexLobattoQuadrature(nd-1,1)

nnx=21
nny=21
nLevels = 1
triangleFlag = 0
triangleOptions="pAq30Dena%f" % (0.5*(L[0]/(nnx-1))**2,)

#he= 0.4

#triangleOptions="pa0.02"


subgridError = None
#subgridError = AdvectionDiffusionReaction_ASGS(coefficients,nd,stabFlag='2',lag=True)

massLumping = False

numericalFluxType = None
numericalFluxType = Advection_DiagonalUpwind_Diffusion_IIPG_exterior #need weak for parallel and global conservation

shockCapturing = None
#shockCapturing = ResGradQuadDelayLag_SC(coefficients,nd,shockCapturingFactor=0.75,lag=True,nStepsToDelay=5)

#multilevelNonlinearSolver  = NLStarILU
#multilevelNonlinearSolver  = NLGaussSeidel
#multilevelNonlinearSolver  = NLJacobi
#multilevelNonlinearSolver  = NLNI
#multilevelNonlinearSolver  = FAS
multilevelNonlinearSolver = Newton

#levelNonlinearSolver = NLStarILU
#levelNonlinearSolver = FAS
levelNonlinearSolver = Newton
#levelNonlinearSolver = ExplicitLumpedMassMatrixForRichards
#levelNonlinearSolver = ExplicitConsistentMassMatrixForRichards

#levelNonlinearSolver = NLGaussSeidel
#levelNonlinearSolver = NLJacobi

#nonlinearSmoother = NLStarILU
#nonlinearSmoother = NLGaussSeidel
nonlinearSmoother = NLJacobi

fullNewtonFlag = True

tolFac = 0.0

nl_atol_res = 1.0e-8

maxNonlinearIts = 30#1001
maxLineSearches = 5

matrix = SparseMatrix

#multilevelLinearSolver = LU
#multilevelLinearSolver = PETSc
#multilevelLinearSolver = NI
multilevelLinearSolver = KSP_petsc4py


#levelLinearSolver = LU
#levelLinearSolver = PETSc
#levelLinearSolver = MGM
levelLinearSolver = KSP_petsc4py

linearSmoother = Jacobi
linearSmoother = GaussSeidel
linearSmoother = StarILU
linearSmoother = None

linTolFac = 0.001

#conservativeFlux = {0:'pwl-bdm'}
parallelPartitioningType = MeshParallelPartitioningTypes.node
#default number of layers to use > 1 with element partition means
#C0P1 methods don't need to do communication in global element assembly
#nodal partitioning does not need communication for C0P1 (has overlap 1) regardless
nLayersOfOverlapForParallel = 1
