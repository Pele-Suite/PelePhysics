#include "ReactorCvode.H"

#include <algorithm>
#include <iostream>
#include <iomanip>

namespace pele::physics::reactions {

#ifndef AMREX_USE_GPU
namespace {
// Prints the 0/1 pattern of a (NUM_SPECIES+1)^2 CSR matrix whose row
// pointers and column indices count from a_base, and returns its number of
// nonzeros
int
printCSRPattern(const int* a_rowCount, const int* a_colIdx, const int a_base)
{
  int counter = 0;
  for (int i = 0; i < NUM_SPECIES + 1; i++) {
    std::vector<int> row(NUM_SPECIES + 1, 0);
    for (int k = a_rowCount[i] - a_base; k < a_rowCount[i + 1] - a_base; k++) {
      row[a_colIdx[k] - a_base] = 1;
      counter++;
    }
    for (const int v : row) {
      std::cout << v << " ";
    }
    std::cout << "\n";
  }
  return counter;
}

// CVODE's counters summed over the cells integrated one at a time (CPU):
// CVodeReInit resets them for each cell, so print_final_stats alone shows
// the last cell's
struct CellStats
{
  long ncells = 0;
  long nst = 0, netf = 0, nfe = 0, nni = 0, ncfn = 0;
  long nsetups = 0, nje = 0, nfeLS = 0;
  long nst_min = 0, nst_max = 0;

  void add(void* cvode_mem, const bool ls)
  {
    long c_nst = 0, c_netf = 0, c_nfe = 0, c_nni = 0, c_ncfn = 0;
    CVodeGetNumSteps(cvode_mem, &c_nst);
    CVodeGetNumErrTestFails(cvode_mem, &c_netf);
    CVodeGetNumRhsEvals(cvode_mem, &c_nfe);
    CVodeGetNumNonlinSolvIters(cvode_mem, &c_nni);
    CVodeGetNumNonlinSolvConvFails(cvode_mem, &c_ncfn);
    if (ls) {
      long c_nsetups = 0, c_nje = 0, c_nfeLS = 0;
      CVodeGetNumLinSolvSetups(cvode_mem, &c_nsetups);
      CVodeGetNumJacEvals(cvode_mem, &c_nje);
      CVodeGetNumLinRhsEvals(cvode_mem, &c_nfeLS);
      nsetups += c_nsetups;
      nje += c_nje;
      nfeLS += c_nfeLS;
    }
    nst_min = ncells == 0 ? c_nst : std::min(nst_min, c_nst);
    nst_max = std::max(nst_max, c_nst);
    ++ncells;
    nst += c_nst;
    netf += c_netf;
    nfe += c_nfe;
    nni += c_nni;
    ncfn += c_ncfn;
  }

  void print() const
  {
    if (ncells == 0) {
      return;
    }
    const auto mean = [this](const long v) {
      return static_cast<double>(v) / static_cast<double>(ncells);
    };
    amrex::Print()
      << "CVODE statistics over " << ncells << " cells (total, mean a cell):\n"
      << "  steps                " << nst << "  " << mean(nst) << " (min "
      << nst_min << ", max " << nst_max << ")\n"
      << "  error test failures  " << netf << "  " << mean(netf) << "\n"
      << "  RHS evaluations      " << nfe << "  " << mean(nfe) << "\n"
      << "  Newton iterations    " << nni << "  " << mean(nni) << "\n"
      << "  Newton conv. fails   " << ncfn << "  " << mean(ncfn) << "\n"
      << "  linear setups        " << nsetups << "  " << mean(nsetups) << "\n"
      << "  Jacobian evaluations " << nje << "  " << mean(nje) << "\n"
      << "  RHS evals for J (FD) " << nfeLS << "  " << mean(nfeLS) << "\n";
  }
};
} // namespace
#endif

int
ReactorCvode::init(int reactor_type, int /*ncells*/)
{
  BL_PROFILE("Pele::ReactorCvode::init()");

  amrex::Print() << "Initializing CVODE:\n";

  // Only parsing/checks are performed here, no actual initialization of
  // the SUNDIALs CVode object.
  m_reactor_type = reactor_type;
  ReactorTypes::check_reactor_type(m_reactor_type);
  amrex::ParmParse pp("ode");
  pp.query("verbose", verbose);
  pp.query("rtol", relTol);
  pp.query("atol", absTol);
  pp.query("atomic_reductions", atomic_reductions);
  pp.query("max_nls_iters", max_nls_iters);
  pp.query("max_fp_accel", max_fp_accel);
  pp.query("clean_init_massfrac", m_clean_init_massfrac);
  pp.query("print_profiling", m_print_profiling);

  // Query CVODE options
  amrex::ParmParse ppcv("cvode");
  ppcv.query("max_order", m_cvode_maxorder);
  if (m_cvode_maxorder < 1 || m_cvode_maxorder > 5) {
    amrex::Abort("cvode.max_order must be between 1 and 5 (BDF)");
  }
  ppcv.query("max_substeps", m_cvode_maxstep);
  ppcv.query("abort_on_failure", m_abort_on_failure);
  std::string linear_solve_type;
  ppcv.query("solve_type", linear_solve_type);
  std::string precondJFNK_type;
  ppcv.query("precond_type", precondJFNK_type);

  // Checks
  checkCvodeOptions(
    linear_solve_type, precondJFNK_type, m_solve_type, m_analytical_jacobian,
    m_precond_type);

  if (verbose > 0) {
    if (atomic_reductions != 0) {
      amrex::Print() << "  Using atomic reductions\n";
    } else {
      amrex::Print() << "  Using LDS reductions\n";
    }
  }

  return (0);
}

#ifdef AMREX_USE_GPU
int
ReactorCvode::initCvode(
  N_Vector& a_y,
  SUNMatrix& a_A,
  CVODEUserData* a_udata,
  SUNNonlinearSolver& a_NLS,
  SUNLinearSolver& a_LS,
  void* a_cvode_mem,
  amrex::gpuStream_t stream,
  const amrex::Real& a_time,
  const int ncells)
{
  int flag = CVodeSetUserData(a_cvode_mem, static_cast<void*>(a_udata));
  if (utils::check_flag(&flag, "CVodeSetUserData", 1) != 0) {
    return (1);
  }

  // Set the maximum order before CVodeInit: CVodeInit allocates the
  // qmax + 1 history vectors (zn), and a later CVodeSetMaxOrd lowers the
  // order without freeing the vectors above it
  flag = CVodeSetMaxOrd(a_cvode_mem, m_cvode_maxorder);
  if (utils::check_flag(&flag, "CVodeSetMaxOrd", 1) != 0) {
    return (1);
  }

  // Call CVodeInit to initialize the integrator memory and specify the user's
  // right hand side function, the initial time, and initial dependent variable
  // vector a_y.
  flag = CVodeInit(a_cvode_mem, cF_RHS, a_time, a_y);
  if (utils::check_flag(&flag, "CVodeInit", 1)) {
    return (1);
  }

  // Solver data
  if (a_udata->solve_type == cvode::fixedPoint) {
#ifdef PELE_CVODE_FORCE_YCORDER
    a_NLS = SUNNonlinSol_FixedPoint(
      a_y, max_fp_accel, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(
        static_cast<void*>(a_NLS), "SUNNonlinSol_FixedPoint", 0)) {
      return (1);
    }

    flag = CVodeSetNonlinearSolver(a_cvode_mem, a_NLS);
    if (utils::check_flag(&flag, "CVodeSetNonlinearSolver", 1)) {
      return (1);
    }
#else
    amrex::Abort("solve_type=fixed_point only available with YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::sparseDirect) {
#if defined(AMREX_USE_CUDA) && defined(PELE_CVODE_FORCE_YCORDER)
    a_LS = SUNLinSol_cuSolverSp_batchQR(
      a_y, a_A, a_udata->cusolverHandle,
      *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(
        static_cast<void*>(a_LS), "SUNLinSol_cuSolverSp_batchQR", 0)) {
      return (1);
    }
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, a_A);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1)) {
      return (1);
    }
#else
    amrex::Abort(
      "solve_type=sparse_direct only available with CUDA with YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::customDirect) {
#if defined(AMREX_USE_CUDA) && defined(PELE_CVODE_FORCE_YCORDER)
    a_LS = cvode::SUNLinSol_dense_custom(
      a_y, a_A, stream, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(
        static_cast<void*>(a_LS), "SUNLinSol_dense_custom", 0)) {
      return (1);
    }
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, a_A);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1)) {
      return (1);
    }
    flag = CVodeSetJacFn(a_cvode_mem, cvode::cJac);
    if (utils::check_flag(&flag, "CVodeSetJacFn", 1)) {
      return (1);
    }
#else
    amrex::Abort(
      "solve_type=custom_direct only available with CUDA with YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::magmaDirect) {
#if defined(PELE_USE_MAGMA) && defined(PELE_CVODE_FORCE_YCORDER)
    a_LS =
      SUNLinSol_MagmaDense(a_y, a_A, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_MagmaDense", 0)) {
      return (1);
    }
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, a_A);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1)) {
      return (1);
    }
#else
    amrex::Abort(
      "solve_type=magma_direct only available with "
      "PELE_USE_MAGMA=TRUE with YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::GMRES) {
    a_LS = SUNLinSol_SPGMR(
      a_y, SUN_PREC_NONE, 0, *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_SPGMR", 0)) {
      return (1);
    }
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, nullptr);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1)) {
      return (1);
    }
    flag = CVodeSetJacTimes(a_cvode_mem, nullptr, nullptr);
    if (utils::check_flag(&flag, "CVodeSetJacTimes", 1)) {
      return (1);
    }
  } else if (a_udata->solve_type == cvode::precGMRES) {
#ifdef PELE_CVODE_FORCE_YCORDER
    a_LS = SUNLinSol_SPGMR(
      a_y, SUN_PREC_LEFT, 0, *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_SPGMR", 0)) {
      return (1);
    }
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, nullptr);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1)) {
      return (1);
    }
    flag = CVodeSetJacTimes(a_cvode_mem, nullptr, nullptr);
    if (utils::check_flag(&flag, "CVodeSetJacTimes", 1)) {
      return (1);
    }
#else
    amrex::Abort("solve_type=precGMRES only available with YCOrder");
#endif
  }

  // Analytical Jac. data for direct solver
  // Sparse/custom/magma direct uses the same Jacobian functions
  if (a_udata->analytical_jacobian == 1) {
#ifdef PELE_CVODE_FORCE_YCORDER
    flag = CVodeSetJacFn(a_cvode_mem, cvode::cJac);
    if (utils::check_flag(&flag, "CVodeSetJacFn", 1)) {
      return (1);
    }
#else
    amrex::Abort("analytical_jacobian only available with YCOrder");
#endif
  }

  // Analytical Jac. data for iterative solver preconditioner
  if (a_udata->precond_type == cvode::sparseSimpleAJac) {
#ifdef PELE_CVODE_FORCE_YCORDER
    flag = CVodeSetPreconditioner(a_cvode_mem, cvode::Precond, cvode::PSolve);
    if (utils::check_flag(&flag, "CVodeSetPreconditioner", 1)) {
      return (1);
    }
#else
    amrex::Abort("precond_type=sparseSimpleAJack only available with YCOrder");
#endif
  }

  // CVODE runtime options
  flag = CVodeSetMaxNonlinIters(a_cvode_mem, max_nls_iters);
  if (utils::check_flag(&flag, "CVodeSetMaxNonlinIters", 1)) {
    return (1);
  }
  flag = CVodeSetMaxNumSteps(a_cvode_mem, m_cvode_maxstep);
  if (utils::check_flag(&flag, "CVodeSetMaxNumSteps", 1)) {
    return (1);
  }
  if (a_LS != nullptr) {
    flag = CVodeSetJacEvalFrequency(a_cvode_mem, 100); // Max Jac age
    if (utils::check_flag(&flag, "CVodeSetJacEvalFrequency", 1) != 0) {
      return (1);
    }
  }

  return (0);
}

#else

int
ReactorCvode::initCvode(
  N_Vector& a_y,
  SUNMatrix& a_A,
  CVODEUserData* a_udata,
  SUNNonlinearSolver& a_NLS,
  SUNLinearSolver& a_LS,
  void* a_cvode_mem,
  const amrex::Real& a_time,
  const int ncells)
{
  // Solution vector
  int neq_tot = (NUM_SPECIES + 1) * ncells;
  a_y = N_VNew_Serial(neq_tot, *amrex::sundials::The_Sundials_Context());
  if (utils::check_flag(static_cast<void*>(a_y), "N_VNew_Serial", 0) != 0) {
    return (1);
  }

  // Populate the userData
  allocUserData(a_udata, ncells);
  if (utils::check_flag(static_cast<void*>(a_udata), "allocUserData", 2) != 0) {
    return (1);
  }

  // Set the pointer to user-defined data
  int flag = CVodeSetUserData(a_cvode_mem, a_udata);
  if (utils::check_flag(&flag, "CVodeSetUserData", 1) != 0) {
    return (1);
  }

  // Before CVodeInit (see the GPU initCvode above)
  flag = CVodeSetMaxOrd(a_cvode_mem, m_cvode_maxorder);
  if (utils::check_flag(&flag, "CVodeSetMaxOrd", 1) != 0) {
    return (1);
  }

  // Call CVodeInit to initialize the integrator memory and specify the user's
  // right hand side function, the initial time, and initial dependent variable
  // vector a_y.
  flag = CVodeInit(a_cvode_mem, cF_RHS, a_time, a_y);
  if (utils::check_flag(&flag, "CVodeInit", 1) != 0) {
    return (1);
  }

  // Linear solver data
  if (a_udata->solve_type == cvode::fixedPoint) {
#ifdef PELE_CVODE_FORCE_YCORDER
    a_NLS = SUNNonlinSol_FixedPoint(
      a_y, max_fp_accel, *amrex::sundials::The_Sundials_Context());
    if (
      static_cast<bool>(utils::check_flag(
        static_cast<void*>(a_NLS), "SUNNonlinSol_FixedPoint", 0))) {
      return (1);
    }

    flag = CVodeSetNonlinearSolver(a_cvode_mem, a_NLS);
    if (
      static_cast<bool>(
        utils::check_flag(&flag, "CVodeSetNonlinearSolver", 1))) {
      return (1);
    }
#else
    amrex::Abort("solve_type=fixed_point only available with YCOrder");
#endif
  } else if (
    a_udata->solve_type == cvode::denseFDDirect ||
    a_udata->solve_type == cvode::denseDirect) {
#ifdef PELE_CVODE_FORCE_YCORDER
    // Create dense SUNMatrix for use in linear solves
    a_A = SUNDenseMatrix(
      neq_tot, neq_tot, *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag(static_cast<void*>(a_A), "SUNDenseMatrix", 0) != 0) {
      return (1);
    }

    // Create dense SUNLinearSolver object for use by CVode
    a_LS = SUNLinSol_Dense(a_y, a_A, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_Dense", 0) != 0) {
      return (1);
    }

    // Call CVodeSetLinearSolver to attach the matrix and linear solver to CVode
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, a_A);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1) != 0) {
      return (1);
    }
#else
    amrex::Abort(
      "solve_type=dense_direct||dense_fddirect only available with YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::sparseDirect) {
#if defined(PELE_USE_KLU) && defined(PELE_CVODE_FORCE_YCORDER)
    // Create sparse SUNMatrix for use in linear solves
    a_A = SUNSparseMatrix(
      neq_tot, neq_tot, (a_udata->NNZ) * a_udata->ncells, SUN_CSC_MAT,
      *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag(static_cast<void*>(a_A), "SUNSparseMatrix", 0))
      return (1);

    // Create KLU solver object for use by CVode
    a_LS = SUNLinSol_KLU(a_y, a_A, *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_KLU", 0))
      return (1);

    // Call CVodeSetLinearSolver to attach the matrix and linear solver to CVode
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, a_A);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1))
      return (1);
#else
    amrex::Abort(
      "solve_type=sparse_direct not valid without KLU library and YCOrder");
#endif

  } else if (a_udata->solve_type == cvode::customDirect) {
#ifdef PELE_CVODE_FORCE_YCORDER
    // Create sparse SUNMatrix for use in linear solves
    a_A = SUNSparseMatrix(
      neq_tot, neq_tot, (a_udata->NNZ) * a_udata->ncells, SUN_CSR_MAT,
      *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag(static_cast<void*>(a_A), "SUNSparseMatrix", 0) != 0) {
      return (1);
    }

    // Create dense SUNLinearSolver object for use by CVode
    a_LS = cvode::SUNLinSol_sparse_custom(
      a_y, a_A, m_reactor_type, a_udata->ncells, (NUM_SPECIES + 1),
      a_udata->NNZ, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(
        static_cast<void*>(a_LS), "SUNLinSol_sparse_custom", 0) != 0) {
      return (1);
    }

    // Call CVodeSetLinearSolver to attach the matrix and linear solver to CVode
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, a_A);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1) != 0) {
      return (1);
    }
#else
    amrex::Abort("solve_type=custom_direct only available with YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::GMRES) {
    // Create the GMRES linear solver object
    a_LS = SUNLinSol_SPGMR(
      a_y, SUN_PREC_NONE, 0, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_SPGMR", 0) != 0) {
      return (1);
    }

    // Set CVode linear solver to LS
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, nullptr);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1) != 0) {
      return (1);
    }
  } else if (a_udata->solve_type == cvode::precGMRES) {
#ifdef PELE_CVODE_FORCE_YCORDER
    // Create the GMRES linear solver object
    a_LS = SUNLinSol_SPGMR(
      a_y, SUN_PREC_LEFT, 0, *amrex::sundials::The_Sundials_Context());
    if (
      utils::check_flag(static_cast<void*>(a_LS), "SUNLinSol_SPGMR", 0) != 0) {
      return (1);
    }
    // Set CVode linear solver to LS
    flag = CVodeSetLinearSolver(a_cvode_mem, a_LS, nullptr);
    if (utils::check_flag(&flag, "CVodeSetLinearSolver", 1) != 0) {
      return (1);
    }
#else
    amrex::Abort("solve_type=precGMRES only available with YCOrder");
#endif
  } else {
    amrex::Abort("Wrong choice of linear solver");
  }

  // Analytical Jac. data for direct solver. The sparse solvers always use
  // their analytical Jacobian, so check them before analytical_jacobian.
  if (a_udata->solve_type == cvode::sparseDirect) {
#if defined(PELE_USE_KLU) && defined(PELE_CVODE_FORCE_YCORDER)
    // Set the user-supplied KLU Jacobian routine Jac
    flag = CVodeSetJacFn(a_cvode_mem, cvode::cJac_KLU);
    if (utils::check_flag(&flag, "CVodeSetJacFn", 1))
      return (1);
#else
    amrex::Abort(
      "solve_type=sparse_direct not valid without KLU library and YCOrder");
#endif
  } else if (a_udata->solve_type == cvode::customDirect) {
#ifdef PELE_CVODE_FORCE_YCORDER
    // Set the user-supplied Jacobian routine Jac
    flag = CVodeSetJacFn(a_cvode_mem, cvode::cJac_sps);
    if (utils::check_flag(&flag, "CVodeSetJacFn", 1) != 0) {
      return (1);
    }
#else
    amrex::Abort("solve_type=custom_direct only available with YCOrder");
#endif
  } else if (a_udata->analytical_jacobian == 1) {
#ifdef PELE_CVODE_FORCE_YCORDER
    if (a_udata->solve_type == cvode::denseDirect) {
      // Set the user-supplied Jacobian routine Jac
      flag = CVodeSetJacFn(a_cvode_mem, cvode::cJac);
      if (utils::check_flag(&flag, "CVodeSetJacFn", 1) != 0) {
        return (1);
      }
    }
#else
    amrex::Abort("analytical_jacobian only available with YCOrder");
#endif
  }

  // Analytical Jac. data for iterative solver preconditioner
  if (a_udata->precond_type == cvode::denseSimpleAJac) {
#ifdef PELE_CVODE_FORCE_YCORDER
    // Set the JAcobian-times-vector function
    flag = CVodeSetJacTimes(a_cvode_mem, nullptr, nullptr);
    if (utils::check_flag(&flag, "CVodeSetJacTimes", 1) != 0) {
      return (1);
    }
    // Set the preconditioner plain dense solve and setup functions
    flag = CVodeSetPreconditioner(a_cvode_mem, cvode::Precond, cvode::PSolve);
    if (utils::check_flag(&flag, "CVodeSetPreconditioner", 1) != 0) {
      return (1);
    }
#else
    amrex::Abort("precond_type=denseSimpleAJac only available with YCOrder");
#endif
  } else if (a_udata->precond_type == cvode::sparseSimpleAJac) {
#if defined(PELE_USE_KLU) && defined(PELE_CVODE_FORCE_YCORDER)
    // Set the JAcobian-times-vector function
    flag = CVodeSetJacTimes(a_cvode_mem, nullptr, nullptr);
    if (utils::check_flag(&flag, "CVodeSetJacTimes", 1))
      return (1);
    // Set the preconditioner KLU sparse solve and setup functions
    flag = CVodeSetPreconditioner(
      a_cvode_mem, cvode::Precond_sparse, cvode::PSolve_sparse);
    if (utils::check_flag(&flag, "CVodeSetPreconditioner", 1))
      return (1);
#else
    amrex::Abort(
      "precond_type=sparseSimpleAJac not valid without KLU library "
      "and YCOrder");
#endif
  } else if (a_udata->precond_type == cvode::customSimpleAJac) {
    // Set the JAcobian-times-vector function
    flag = CVodeSetJacTimes(a_cvode_mem, nullptr, nullptr);
    if (utils::check_flag(&flag, "CVodeSetJacTimes", 1) != 0) {
      return (1);
    }
    // Set the preconditioner to custom solve and setup functions
    flag = CVodeSetPreconditioner(
      a_cvode_mem, cvode::Precond_custom, cvode::PSolve_custom);
    if (utils::check_flag(&flag, "CVodeSetPreconditioner", 1) != 0) {
      return (1);
    }
  }

  // CVODE runtime options
  flag = CVodeSetMaxNonlinIters(a_cvode_mem, max_nls_iters); // Max newton iter.
  if (utils::check_flag(&flag, "CVodeSetMaxNonlinIters", 1) != 0) {
    return (1);
  }
  flag = CVodeSetMaxErrTestFails(a_cvode_mem, 100); // Max Err.test failure
  if (utils::check_flag(&flag, "CVodeSetMaxErrTestFails", 1) != 0) {
    return (1);
  }
  flag = CVodeSetMaxNumSteps(a_cvode_mem, m_cvode_maxstep); // Max substeps
  if (utils::check_flag(&flag, "CVodeSetMaxNumSteps", 1) != 0) {
    return (1);
  }
  if (a_LS != nullptr) {
    flag = CVodeSetJacEvalFrequency(a_cvode_mem, 100); // Max Jac age
    if (utils::check_flag(&flag, "CVodeSetJacEvalFrequency", 1) != 0) {
      return (1);
    }
  }
  return (0);
}

#endif // End check GPU for initCvode method

void
ReactorCvode::checkCvodeOptions(
  const std::string& a_solve_type_str,
  const std::string& a_precond_type_str,
  int& a_solve_type,
  int& a_ajac,
  int& a_precond_type) const
{
  if (verbose > 0) {
    amrex::Print() << "Number of species in mech is " << NUM_SPECIES << "\n";
#ifdef PELE_CVODE_FORCE_YCORDER
    amrex::Print() << "Using YCOrder\n";
#else
    amrex::Print() << "Using CYOrder\n";
#endif
  }

  //-------------------------------------------------------------
  // Shared CPU/GPU options
  //-------------------------------------------------------------
  if (a_solve_type_str == "fixed_point") {
    a_solve_type = cvode::fixedPoint;
    if (verbose > 0) {
      amrex::Print() << " Using a fixed-point nonlinear solver\n";
    }

  } else if (a_solve_type_str == "GMRES") {
    a_solve_type = cvode::GMRES;
    if (verbose > 0) {
      amrex::Print() << " Using a JFNK GMRES linear solve\n";
    }

  } else if (a_solve_type_str == "precGMRES") {
    a_solve_type = cvode::precGMRES;
    if (verbose > 0) {
      amrex::Print() << " Using a preconditioned JFNK GMRES linear solve";
    }
#ifdef AMREX_USE_GPU
    if (a_precond_type_str == "cuSparse_simplified_AJacobian") {
      a_precond_type = cvode::sparseSimpleAJac;
#ifdef AMREX_USE_CUDA
      if (verbose > 0) {
        amrex::Print() << " with a cuSparse simplified AJ-based preconditioner";
      }
#else
      amrex::Abort(
        "precond_type 'cuSparse_simplified_AJacobian' only available with "
        "CUDA");
#endif
    }
#else
    if (a_precond_type_str == "dense_simplified_AJacobian") {
      a_precond_type = cvode::denseSimpleAJac;
      if (verbose > 0) {
        amrex::Print() << " with a dense simplified AJ-based preconditioner";
      }
    } else if (a_precond_type_str == "sparse_simplified_AJacobian") {
      a_precond_type = cvode::sparseSimpleAJac;
#ifdef PELE_USE_KLU
      if (verbose > 0) {
        amrex::Print() << " with a sparse simplified AJ-based preconditioner";
      }
#else
      amrex::Abort(
        "precond_type sparse_simplified_AJacobian requires the KLU library");
#endif
    } else if (a_precond_type_str == "custom_simplified_AJacobian") {
      a_precond_type = cvode::customSimpleAJac;
      if (verbose > 0) {
        amrex::Print() << " with a custom simplified AJ-based preconditioner";
      }
    } else {
      amrex::Abort(
        "Wrong precond_type. Options are: 'dense_simplified_AJacobian', "
        "'sparse_simplified_AJacobian', 'custom_simplified_AJacobian'");
    }
#endif

  } else if (a_solve_type_str == "custom_direct") {
    a_solve_type = cvode::customDirect;
    a_ajac = 1;
#ifdef AMREX_USE_GPU
#if defined(AMREX_USE_CUDA) && defined(PELE_CVODE_FORCE_YCORDER)
    if (verbose > 0) {
      amrex::Print()
        << " Using a custom direct linear solve with analytical Jacobian\n";
    }
#else
    amrex::Abort(
      "solve_type=custom_direct only available with CUDA with YCOrder");
#endif
#else
    if (verbose > 0) {
      amrex::Print()
        << " Using a sparse custom direct linear solve with Analytical "
           "Jacobian\n";
    }
#endif

  } else if (a_solve_type_str == "sparse_direct") {
    a_solve_type = cvode::sparseDirect;
    a_ajac = 1;
#ifdef AMREX_USE_GPU
#ifdef AMREX_USE_CUDA
    if (verbose > 0) {
      amrex::Print()
        << " Using a cuSparse direct linear solve with analytical Jacobian\n";
    }
#else
    amrex::Abort("solve_type=sparse_direct only available with CUDA");
#endif
#else
#ifdef PELE_USE_KLU
    if (verbose > 0) {
      amrex::Print()
        << " Using a sparse direct linear solve with KLU Analytical Jacobian\n";
    }
#else
    amrex::Abort("solve_type=sparse_direct requires the KLU library");
#endif
#endif

    //-------------------------------------------------------------
    // GPU-Only options
    //-------------------------------------------------------------
#ifdef AMREX_USE_GPU
  } else if (a_solve_type_str == "magma_direct") {
    a_solve_type = cvode::magmaDirect;
    a_ajac = 1;
#ifdef PELE_USE_MAGMA
    if (verbose > 0) {
      amrex::Print() << " Using MAGMA direct linear solve\n";
    }
#else
    amrex::Abort(
      "solve_type=magma_direct only available with PELE_USE_MAGMA=TRUE");
#endif

    //-------------------------------------------------------------
    // CPU-Only options
    //-------------------------------------------------------------
#else
  } else if (a_solve_type_str == "dense_direct") {
    a_solve_type = cvode::denseFDDirect;
    if (verbose > 0) {
      amrex::Print()
        << " Using a dense direct linear solve with Finite Difference "
           "Jacobian\n";
    }

  } else if (a_solve_type_str == "denseAJ_direct") {
    a_solve_type = cvode::denseDirect;
    a_ajac = 1;
    if (verbose > 0) {
      amrex::Print()
        << " Using a dense direct linear solve with Analytical Jacobian\n";
    }

  } else if (a_solve_type_str == "diagnostic") {
    a_solve_type = cvode::hackDumpSparsePattern;
#endif

  } else {
#ifdef AMREX_USE_GPU
    amrex::Abort(
      "Wrong solve_type. Options are: 'sparse_direct', 'custom_direct', "
      "'GMRES', 'precGMRES', 'fixed_point'");
#else
    amrex::Abort(
      "Wrong solve_type. Options are: 'dense_direct', denseAJ_direct', "
      "'sparse_direct', 'custom_direct', 'GMRES', 'precGMRES', 'fixed_point'");
#endif
  }

  // Print additional information
  if (a_precond_type == cvode::sparseSimpleAJac) {
    int nJdata = 0;
    const int HP =
      static_cast<int>(m_reactor_type == ReactorTypes::h_reactor_type);
    // Simplified AJ precond data
#ifdef AMREX_USE_GPU
#if defined(AMREX_USE_CUDA)
    SPARSITY_INFO_SYST_SIMPLIFIED(&nJdata, &HP);
    if (verbose > 0) {
      amrex::Print()
        << "--> cuSparse AJ based matrix Preconditioner -- non zero entries: "
        << nJdata << ", which represents "
        << static_cast<amrex::Real>(nJdata) /
             static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
             100.0
        << " % fill-in pattern\n";
    }
#elif defined(AMREX_USE_HIP)
    amrex::Abort(
      "\n--> precond_type sparse simplified_AJacobian not available with "
      "HIP\n");
#elif defined(AMREX_USE_SYCL)
    amrex::Abort(
      "\n--> precond_type sparse simplified_AJacobian not available with "
      "SYCL\n");
#endif

#else
    SPARSITY_INFO_SYST_SIMPLIFIED(&nJdata, &HP);
    if (verbose > 0) {
      amrex::Print()
        << "--> KLU sparse AJ based matrix Preconditioner -- non zero entries: "
        << nJdata << ", which represents "
        << static_cast<amrex::Real>(nJdata) /
             static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
             100.0
        << " % fill-in pattern\n";
    }
#endif
#ifndef AMREX_USE_GPU
  } else if (a_precond_type == cvode::customSimpleAJac) {
    int nJdata = 0;
    const int HP =
      static_cast<int>(m_reactor_type == ReactorTypes::h_reactor_type);
    // Simplified AJ precond data
    SPARSITY_INFO_SYST_SIMPLIFIED(&nJdata, &HP);
    if (verbose > 0) {
      amrex::Print()
        << "--> custom sparse AJ based matrix Preconditioner -- non zero "
           "entries: "
        << nJdata << ", which represents "
        << static_cast<amrex::Real>(nJdata) /
             static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
             100.0
        << " % fill-in pattern\n";
    }
#endif
  }

  if (a_ajac == 1) {
    int nJdata = 0;
    const int HP =
      static_cast<int>(m_reactor_type == ReactorTypes::h_reactor_type);
    int ncells = 1; // Print the pattern of the diagonal block. ncells will
                    // actually vary on GPU.
#ifdef AMREX_USE_GPU
    if (a_solve_type == cvode::sparseDirect) {
#if defined(AMREX_USE_CUDA)
      SPARSITY_INFO_SYST(&nJdata, &HP, ncells);
      if (verbose > 0) {
        amrex::Print()
          << "--> cuSparse based matrix Solver -- non zero entries: " << nJdata
          << ", which represents "
          << static_cast<amrex::Real>(nJdata) /
               static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
               100.0
          << " % fill-in pattern\n";
      }
#elif defined(AMREX_USE_HIP)
      amrex::Abort(
        "\n--> Analytical Jacobian not available with HIP. Change "
        "solve_type.\n");
#elif defined(AMREX_USE_SYCL)
      amrex::Abort(
        "\n--> Analytical Jacobian not available with SYCL. Change "
        "solve_type.\n");
#endif
    }

#else
    if (a_solve_type == cvode::customDirect) {
      SPARSITY_INFO_SYST(&nJdata, &HP, ncells);
      if (verbose > 0) {
        amrex::Print()
          << "--> sparse AJ-based matrix custom Solver -- non zero entries: "
          << nJdata << ", which represents "
          << static_cast<amrex::Real>(nJdata) /
               static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
               100.0
          << " % fill-in pattern\n";
      }
    } else if (a_solve_type == cvode::sparseDirect) {
#ifdef PELE_USE_KLU
      SPARSITY_INFO(&nJdata, &HP, ncells);
      if (verbose > 0) {
        amrex::Print()
          << "--> KLU sparse AJ-based matrix Solver -- non zero entries: "
          << nJdata << ", which represents "
          << static_cast<amrex::Real>(nJdata) /
               static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
               100.0
          << " % fill-in pattern\n";
      }
#else
      amrex::Abort(
        "solver_type=sparse_direct uses a sparse KLU matrix and requires "
        "the KLU library");
#endif
    }
#endif
  }

#ifndef AMREX_USE_GPU
  if (a_solve_type == cvode::hackDumpSparsePattern) {
    // This is a diagnostic option -> dump sparsity pattern and abort.
    // Reactor type
    const int HP =
      static_cast<int>(m_reactor_type == ReactorTypes::h_reactor_type);

    // CHEMISTRY JAC
    int nJdata = 0;
    SPARSITY_INFO(&nJdata, &HP, 1);
    amrex::Print() << "--> Chem. Jac -- non zero entries: " << nJdata
                   << ", which represents "
                   << static_cast<amrex::Real>(nJdata) /
                        static_cast<amrex::Real>(
                          (NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
                        100.0
                   << " % fill-in pattern\n";
    SUNMatrix PS;
    PS = SUNSparseMatrix(
      (NUM_SPECIES + 1), (NUM_SPECIES + 1), nJdata, SUN_CSR_MAT,
      *amrex::sundials::The_Sundials_Context());
    auto* rowCount = static_cast<int*>(SUNSparseMatrix_IndexPointers(PS));
    auto* colIdx = static_cast<int*>(SUNSparseMatrix_IndexValues(PS));
    SPARSITY_PREPROC_CSR(colIdx, rowCount, &HP, 1, 0);
    amrex::Print()
      << "\n\n *** Treating CHEM Jac (CSR symbolic analysis)*** \n\n";
    int counter = printCSRPattern(rowCount, colIdx, 0);
    amrex::Print() << " There was " << counter
                   << " non zero elems (compared to the " << nJdata
                   << " we need) \n";

    // SYST JAC
    SPARSITY_INFO_SYST(&nJdata, &HP, 1);
    amrex::Print() << "--> Syst. Jac -- non zero entries: " << nJdata
                   << ", which represents "
                   << static_cast<amrex::Real>(nJdata) /
                        static_cast<amrex::Real>(
                          (NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
                        100.0
                   << " % fill-in pattern\n";
    PS = SUNSparseMatrix(
      (NUM_SPECIES + 1), (NUM_SPECIES + 1), nJdata, SUN_CSR_MAT,
      *amrex::sundials::The_Sundials_Context());
    rowCount = static_cast<int*>(SUNSparseMatrix_IndexPointers(PS));
    colIdx = static_cast<int*>(SUNSparseMatrix_IndexValues(PS));
    SPARSITY_PREPROC_SYST_CSR(colIdx, rowCount, &HP, 1, 1);
    amrex::Print()
      << "\n\n *** Treating SYST Jac (CSR symbolic analysis)*** \n\n";
    counter = printCSRPattern(rowCount, colIdx, 1);
    amrex::Print() << " There was " << counter
                   << " non zero elems (compared to the " << nJdata
                   << " we need) \n";

    // SYST JAC SIMPLIFIED
    SPARSITY_INFO_SYST_SIMPLIFIED(&nJdata, &HP);
    amrex::Print()
      << "--> Simplified Syst Jac (for Precond) -- non zero entries: " << nJdata
      << ", which represents "
      << static_cast<amrex::Real>(nJdata) /
           static_cast<amrex::Real>((NUM_SPECIES + 1) * (NUM_SPECIES + 1)) *
           100.0
      << " % fill-in pattern\n";
    PS = SUNSparseMatrix(
      (NUM_SPECIES + 1), (NUM_SPECIES + 1), nJdata, SUN_CSR_MAT,
      *amrex::sundials::The_Sundials_Context());
    rowCount = static_cast<int*>(SUNSparseMatrix_IndexPointers(PS));
    colIdx = static_cast<int*>(SUNSparseMatrix_IndexValues(PS));
    SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(colIdx, rowCount, &HP, 1);
    amrex::Print() << "\n\n *** Treating simplified SYST Jac (CSR symbolic "
                      "analysis)*** \n\n";
    counter = printCSRPattern(rowCount, colIdx, 1);
    amrex::Print() << " There was " << counter
                   << " non zero elems (compared to the " << nJdata
                   << " we need) \n";

    amrex::Abort("Chemistry sparsity pattern dumped -> exiting now !");
  }
#endif
}

void
ReactorCvode::allocUserData(
  CVODEUserData* udata,
  int a_ncells
#ifdef AMREX_USE_GPU
  ,
  SUNMatrix& a_A,
  amrex::gpuStream_t stream
#endif
) const
{
  // Pass options to udata
  udata->solve_type = m_solve_type;
  udata->analytical_jacobian = m_analytical_jacobian;
  udata->precond_type = m_precond_type;

  const int HP =
    static_cast<int>(m_reactor_type == ReactorTypes::h_reactor_type);
  int nspec_tot = (NUM_SPECIES)*a_ncells;
  udata->reactor_type = m_reactor_type;
  udata->ncells = a_ncells;
  udata->verbose = verbose;
#ifdef AMREX_USE_GPU
  udata->nbThreads = CVODE_NB_THREADS;
  udata->nbBlocks = amrex::max<int>(1, a_ncells / udata->nbThreads);
  udata->stream = stream;
#endif

  // Alloc internal udata solution/forcing containers
  udata->rYsrc_ext = static_cast<amrex::Real*>(
    amrex::The_Arena()->alloc(nspec_tot * sizeof(amrex::Real)));
  udata->rhoe_init = static_cast<amrex::Real*>(
    amrex::The_Arena()->alloc(a_ncells * sizeof(amrex::Real)));
  udata->rhoesrc_ext = static_cast<amrex::Real*>(
    amrex::The_Arena()->alloc(a_ncells * sizeof(amrex::Real)));
  udata->mask =
    static_cast<int*>(amrex::The_Arena()->alloc(a_ncells * sizeof(int)));

#ifndef AMREX_USE_GPU
  udata->FCunt =
    static_cast<int*>(amrex::The_Arena()->alloc(a_ncells * sizeof(int)));
  udata->FirstTimePrecond = true;
#endif

  // Alloc internal udata Analytical Jacobian containers
#ifdef AMREX_USE_GPU
  if (udata->solve_type == cvode::sparseDirect) {
#ifdef AMREX_USE_CUDA
    SPARSITY_INFO_SYST(&(udata->NNZ), &HP, 1);
    udata->csr_row_count_h = static_cast<int*>(
      amrex::The_Pinned_Arena()->alloc((NUM_SPECIES + 2) * sizeof(int)));
    udata->csr_col_index_h = static_cast<int*>(
      amrex::The_Pinned_Arena()->alloc(udata->NNZ * sizeof(int)));

    cusolverStatus_t cusolver_status =
      cusolverSpCreate(&(udata->cusolverHandle));
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);
    cusolver_status = cusolverSpSetStream(udata->cusolverHandle, stream);
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);

    cusparseStatus_t cusparse_status = cusparseCreate(&(udata->cuSPHandle));
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
    cusparse_status = cusparseSetStream(udata->cuSPHandle, stream);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);

    a_A = SUNMatrix_cuSparse_NewBlockCSR(
      a_ncells, (NUM_SPECIES + 1), (NUM_SPECIES + 1), udata->NNZ,
      udata->cuSPHandle, *amrex::sundials::The_Sundials_Context());
    if (utils::check_flag((void*)a_A, "SUNMatrix_cuSparse_NewBlockCSR", 0)) {
      amrex::Abort("Something went wrong while creating cuSparse_NewBlockCSR");
    }

    int retval = SUNMatrix_cuSparse_SetFixedPattern(a_A, 1);

    SPARSITY_PREPROC_SYST_CSR(
      udata->csr_col_index_h, udata->csr_row_count_h, &HP, 1, 0);
    int sunMatFlag = SUNMatrix_cuSparse_CopyToDevice(
      a_A, nullptr, udata->csr_row_count_h, udata->csr_col_index_h);
    if (sunMatFlag != SUN_SUCCESS) {
      amrex::Print()
        << " Something went wrong in SUNMatrix_cuSparse_CopyToDevice \n";
    }
#else
    amrex::Abort("solver_type=sparse_direct is only available with CUDA");
#endif
  } else if (udata->solve_type == cvode::customDirect) {
#if defined(AMREX_USE_CUDA) && defined(PELE_CVODE_FORCE_YCORDER)
    SPARSITY_INFO_SYST(&(udata->NNZ), &HP, 1);
    udata->csr_row_count_h =
      (int*)amrex::The_Arena()->alloc((NUM_SPECIES + 2) * sizeof(int));
    udata->csr_col_index_h =
      (int*)amrex::The_Arena()->alloc(udata->NNZ * sizeof(int));

    cusparseStatus_t cusparse_status = CUSPARSE_STATUS_SUCCESS;
    cusparse_status = cusparseCreate(&(udata->cuSPHandle));
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
    cusparse_status = cusparseSetStream(udata->cuSPHandle, stream);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);

    a_A = SUNMatrix_cuSparse_NewBlockCSR(
      a_ncells, (NUM_SPECIES + 1), (NUM_SPECIES + 1), udata->NNZ,
      udata->cuSPHandle, *amrex::sundials::The_Sundials_Context());
    // if (utils::check_flag((void *)a_A, "SUNMatrix_cuSparse_NewBlockCSR",
    // 0)) return(1);

    int retval = SUNMatrix_cuSparse_SetFixedPattern(a_A, 1);
    // if(utils::check_flag(&retval, "SUNMatrix_cuSparse_SetFixedPattern", 1))
    // return(1);

    SPARSITY_PREPROC_SYST_CSR(
      udata->csr_col_index_h, udata->csr_row_count_h, &HP, 1, 0);
#else
    amrex::Abort(
      "solve_type=custom_direct is only available with CUDA with YCOrder");
#endif
  } else if (udata->solve_type == cvode::magmaDirect) {
#ifdef PELE_USE_MAGMA
    a_A = SUNMatrix_MagmaDenseBlock(
      a_ncells, (NUM_SPECIES + 1), (NUM_SPECIES + 1), SUNMEMTYPE_DEVICE,
      *amrex::sundials::The_SUNMemory_Helper(), nullptr,
      *amrex::sundials::The_Sundials_Context());
#else
    amrex::Abort("solve_type=magma_direct requires PELE_USE_MAGMA=TRUE");
#endif
  }

#else
  if (udata->solve_type == cvode::sparseDirect) {
#ifdef PELE_USE_KLU
    // CSC matrices data -> one big matrix used for the direct solve
    udata->colPtrs = new int*[1];
    udata->rowVals = new int*[1];
    udata->Jdata = new amrex::Real*[1];

    // Number of non zero elements per cell in ODE system
    SPARSITY_INFO(&(udata->NNZ), &HP, 1);
    // Build Sparse Matrix for direct sparse KLU solver
    (udata->PS) = new SUNMatrix[1];
    (udata->PS)[0] = SUNSparseMatrix(
      (NUM_SPECIES + 1) * udata->ncells, (NUM_SPECIES + 1) * udata->ncells,
      udata->NNZ * udata->ncells, SUN_CSC_MAT,
      *amrex::sundials::The_Sundials_Context());
    udata->colPtrs[0] =
      static_cast<int*>(SUNSparseMatrix_IndexPointers((udata->PS)[0]));
    udata->rowVals[0] =
      static_cast<int*>(SUNSparseMatrix_IndexValues((udata->PS)[0]));
    udata->Jdata[0] = SUNSparseMatrix_Data((udata->PS)[0]);
    SPARSITY_PREPROC_CSC(
      udata->rowVals[0], udata->colPtrs[0], &HP, udata->ncells);
#endif
  } else if (udata->solve_type == cvode::customDirect) {
    // Number of non zero elements per cell in ODE system
    SPARSITY_INFO_SYST(&(udata->NNZ), &HP, 1);
    // Build the SUNmatrix as CSR sparse and fill ptrs to row/Vals
    udata->PSc = SUNSparseMatrix(
      (NUM_SPECIES + 1) * udata->ncells, (NUM_SPECIES + 1) * udata->ncells,
      udata->NNZ * udata->ncells, SUN_CSR_MAT,
      *amrex::sundials::The_Sundials_Context());
    udata->rowPtrs_c =
      static_cast<int*>(SUNSparseMatrix_IndexPointers(udata->PSc));
    udata->colVals_c =
      static_cast<int*>(SUNSparseMatrix_IndexValues(udata->PSc));
    SPARSITY_PREPROC_SYST_CSR(
      udata->colVals_c, udata->rowPtrs_c, &HP, udata->ncells, 0);
  }
#endif

  // Alloc internal udata Preconditioner containers
#ifdef AMREX_USE_GPU
  if (udata->precond_type == cvode::sparseSimpleAJac) {
#ifdef AMREX_USE_CUDA
    SPARSITY_INFO_SYST_SIMPLIFIED(&(udata->NNZ), &HP);
    udata->csr_row_count_h =
      (int*)amrex::The_Pinned_Arena()->alloc((NUM_SPECIES + 2) * sizeof(int));
    udata->csr_col_index_h =
      (int*)amrex::The_Pinned_Arena()->alloc(udata->NNZ * sizeof(int));

    udata->csr_row_count_d =
      (int*)amrex::The_Arena()->alloc((NUM_SPECIES + 2) * sizeof(int));
    udata->csr_col_index_d =
      (int*)amrex::The_Arena()->alloc(udata->NNZ * sizeof(int));
    udata->csr_jac_d = (amrex::Real*)amrex::The_Arena()->alloc(
      udata->NNZ * a_ncells * sizeof(amrex::Real));
    udata->csr_val_d = (amrex::Real*)amrex::The_Arena()->alloc(
      udata->NNZ * a_ncells * sizeof(amrex::Real));

    SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
      udata->csr_col_index_h, udata->csr_row_count_h, &HP, 1);

    amrex::Gpu::htod_memcpy(
      udata->csr_col_index_d, udata->csr_col_index_h, udata->NNZ * sizeof(int));
    amrex::Gpu::htod_memcpy(
      udata->csr_row_count_d, udata->csr_row_count_h,
      (NUM_SPECIES + 2) * sizeof(int));

    size_t workspaceInBytes = 0;
    size_t internalDataInBytes = 0;

    cusolverStatus_t cusolver_status =
      cusolverSpCreate(&(udata->cusolverHandle));
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);
    cusolver_status = cusolverSpSetStream(udata->cusolverHandle, stream);
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);

    cusparseStatus_t cusparse_status = cusparseCreateMatDescr(&(udata->descrA));
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
    cusparse_status =
      cusparseSetMatType(udata->descrA, CUSPARSE_MATRIX_TYPE_GENERAL);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
    cusparse_status =
      cusparseSetMatIndexBase(udata->descrA, CUSPARSE_INDEX_BASE_ONE);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
    cusolver_status = cusolverSpCreateCsrqrInfo(&(udata->info));
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);

    // symbolic analysis
    cusolver_status = cusolverSpXcsrqrAnalysisBatched(
      udata->cusolverHandle,
      NUM_SPECIES + 1, // size per subsystem
      NUM_SPECIES + 1, // size per subsystem
      udata->NNZ, udata->descrA, udata->csr_row_count_h, udata->csr_col_index_h,
      udata->info);
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);

    // allocate working space
    cusolver_status = csrqrBufferInfoBatched(
      udata->cusolverHandle,
      NUM_SPECIES + 1, // size per subsystem
      NUM_SPECIES + 1, // size per subsystem
      udata->NNZ, udata->descrA, udata->csr_val_d, udata->csr_row_count_h,
      udata->csr_col_index_h, a_ncells, udata->info, &internalDataInBytes,
      &workspaceInBytes);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      cusolver_status == CUSOLVER_STATUS_SUCCESS,
      "allocUserData: cuSolver csrqrBufferInfoBatched failed");
    // amrex::Print() << " BufferInfo workspaceInBytes " << workspaceInBytes
    // <<
    // "\n";

    cudaError_t cudaStat1 =
      cudaMalloc((void**)&(udata->buffer_qr), workspaceInBytes);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      cudaStat1 == cudaSuccess,
      "allocUserData: cudaMalloc of cuSolver QR workspace failed");
#else
    amrex::Abort("cuSparse_simplified_AJacobian is only available with CUDA");
#endif
  }

#else
  if (udata->precond_type == cvode::denseSimpleAJac) {
    // Matrix data : big bunch of dimensions, not sure why. Generally ncells ==
    // 1 so not too bad Simply create the space.
    (udata->P) = new amrex::Real***[udata->ncells];
    (udata->Jbd) = new amrex::Real***[udata->ncells];
    (udata->pivot) = new sunindextype**[udata->ncells];
    for (int i = 0; i < udata->ncells; ++i) {
      (udata->P)[i] = new amrex::Real**[udata->ncells];
      (udata->Jbd)[i] = new amrex::Real**[udata->ncells];
      (udata->pivot)[i] = new sunindextype*[udata->ncells];
    }
    for (int i = 0; i < udata->ncells; ++i) {
      (udata->P)[i][i] =
        SUNDlsMat_newDenseMat(NUM_SPECIES + 1, NUM_SPECIES + 1);
      (udata->Jbd)[i][i] =
        SUNDlsMat_newDenseMat(NUM_SPECIES + 1, NUM_SPECIES + 1);
      (udata->pivot)[i][i] = SUNDlsMat_newIndexArray(NUM_SPECIES + 1);
    }
  } else if (udata->precond_type == cvode::sparseSimpleAJac) {
#ifdef PELE_USE_KLU
    // CSC matrices data for each submatrix (cells)
    udata->colPtrs = new int*[udata->ncells];
    udata->rowVals = new int*[udata->ncells];
    udata->Jdata = new amrex::Real*[udata->ncells];

    // KLU internal storage
    udata->Common = new klu_common[udata->ncells];
    udata->Symbolic = new klu_symbolic*[udata->ncells];
    udata->Numeric = new klu_numeric*[udata->ncells];
    // Sparse Matrices for It Sparse KLU block-solve
    udata->PS = new SUNMatrix[udata->ncells];
    // Number of non zero elements
    SPARSITY_INFO_SYST_SIMPLIFIED(&(udata->NNZ), &HP);
    // Not used yet. TODO use to fetch sparse Mat
    udata->indx = new int[udata->NNZ];
    udata->JSPSmat = new amrex::Real*[udata->ncells];
    for (int i = 0; i < udata->ncells; ++i) {
      (udata->PS)[i] = SUNSparseMatrix(
        NUM_SPECIES + 1, NUM_SPECIES + 1, udata->NNZ, SUN_CSC_MAT,
        *amrex::sundials::The_Sundials_Context());
      udata->colPtrs[i] = (int*)SUNSparseMatrix_IndexPointers((udata->PS)[i]);
      udata->rowVals[i] = (int*)SUNSparseMatrix_IndexValues((udata->PS)[i]);
      udata->Jdata[i] = SUNSparseMatrix_Data((udata->PS)[i]);
      // indx not used YET
      SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(
        udata->rowVals[i], udata->colPtrs[i], udata->indx, &HP);
      udata->JSPSmat[i] =
        new amrex::Real[(NUM_SPECIES + 1) * (NUM_SPECIES + 1)];
      klu_defaults(&(udata->Common[i]));
      udata->Symbolic[i] = klu_analyze(
        NUM_SPECIES + 1, udata->colPtrs[i], udata->rowVals[i],
        &(udata->Common[i]));
    }
#endif
  } else if (udata->precond_type == cvode::customSimpleAJac) {
    // CSR matrices data for each submatrix (cells)
    udata->colVals = new int*[udata->ncells];
    udata->rowPtrs = new int*[udata->ncells];
    // Matrices for each sparse custom block-solve
    udata->PS = new SUNMatrix[udata->ncells];
    udata->JSPSmat = new amrex::Real*[udata->ncells];
    // Number of non zero elements
    SPARSITY_INFO_SYST_SIMPLIFIED(&(udata->NNZ), &HP);
    for (int i = 0; i < udata->ncells; ++i) {
      (udata->PS)[i] = SUNSparseMatrix(
        NUM_SPECIES + 1, NUM_SPECIES + 1, udata->NNZ, SUN_CSR_MAT,
        *amrex::sundials::The_Sundials_Context());
      udata->rowPtrs[i] =
        static_cast<int*>(SUNSparseMatrix_IndexPointers((udata->PS)[i]));
      udata->colVals[i] =
        static_cast<int*>(SUNSparseMatrix_IndexValues((udata->PS)[i]));
      udata->Jdata[i] = SUNSparseMatrix_Data((udata->PS)[i]);
      SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
        udata->colVals[i], udata->rowPtrs[i], &HP, 0);
      udata->JSPSmat[i] =
        new amrex::Real[(NUM_SPECIES + 1) * (NUM_SPECIES + 1)];
    }
  }
#endif
}

int
ReactorCvode::react(
  const amrex::Box& box,
  amrex::Array4<amrex::Real> const& rY_in,
  amrex::Array4<amrex::Real> const& rYsrc_in,
  amrex::Array4<amrex::Real> const& T_in,
  amrex::Array4<amrex::Real> const& rEner_in,
  amrex::Array4<amrex::Real> const& rEner_src_in,
  amrex::Array4<amrex::Real> const& FC_in,
  amrex::Array4<int> const& mask,
  amrex::Real& dt_react,
  amrex::Real& time
#ifdef AMREX_USE_GPU
  ,
  amrex::gpuStream_t stream
#endif
)
{
  BL_PROFILE("Pele::ReactorCvode::react()");

  // CPU and GPU version are very different such that most of the function
  // is split between a GPU region and a CPU region

  amrex::Real time_start = time;
  amrex::Real time_final = time + dt_react;
  amrex::Real CvodeActual_time_final = 0.0;

#ifdef SUNDIALS_BUILD_WITH_PROFILING
  SUNProfiler sun_profiler = nullptr;
  SUNContext_GetProfiler(
    *amrex::sundials::The_Sundials_Context(), &sun_profiler);
#endif

  // Set of SUNDIALs objects needed for Cvode
  SUNMatrix A = nullptr;             // Jacobian matrix
  auto* udata = new CVODEUserData{}; // Userdata container
  SUNNonlinearSolver NLS = nullptr;  // Non-linear solver
  SUNLinearSolver LS = nullptr;      // Linear solver

  // Call CVodeCreate to create the solver memory and specify the Backward
  // Differentiation Formula and the use of a Newton iteration
  void* cvode_mem =
    CVodeCreate(CV_BDF, *amrex::sundials::The_Sundials_Context());
  ; // Internal Cvode memory

  //----------------------------------------------------------
  // GPU Region
  //----------------------------------------------------------

#ifdef AMREX_USE_GPU
  const int ncells = box.numPts();
  const int neq_tot = (NUM_SPECIES + 1) * ncells;

  // Solution vector and execution policy
  auto y = utils::setNVectorGPU(neq_tot, atomic_reductions, stream);

  // Solution data array
  amrex::Real* yvec_d = N_VGetDeviceArrayPointer(y);

  // Populate the userData
  amrex::Gpu::streamSynchronize();
  allocUserData(udata, ncells, A, stream);

  // Fill data
  flatten(
    box, ncells, rY_in, rYsrc_in, T_in, rEner_in, rEner_src_in, yvec_d,
    udata->rYsrc_ext, udata->rhoe_init, udata->rhoesrc_ext);

#ifdef AMREX_USE_OMP
  amrex::Gpu::Device::streamSynchronize();
#endif

  initCvode(y, A, udata, NLS, LS, cvode_mem, stream, time_start, ncells);

  // Setup tolerances with typical values
  utils::set_sundials_solver_tols<Ordering>(
    *amrex::sundials::The_Sundials_Context(), cvode_mem, udata->ncells, relTol,
    absTol, m_typ_vals, "cvode", verbose);

  // Actual CVODE solve
  BL_PROFILE_VAR("Pele::ReactorCvode::react():CVode", AroundCVODE);
  // CVODE does not set the returned time on every error path
  CvodeActual_time_final = time_start;
  int flag =
    CVode(cvode_mem, time_final, y, &CvodeActual_time_final, CV_NORMAL);
  // The whole batch is integrated as one system: a failure flags every cell
  const bool batch_failed = cvode::is_failure(flag);
  if (batch_failed) {
    if (m_abort_on_failure) {
      utils::check_flag(&flag, "CVode", 1); // aborts
      return (1);
    }
    amrex::AllPrint() << "ReactorCvode: CVODE failed with flag " << flag
                      << " on rank " << amrex::ParallelDescriptor::MyProc()
                      << " for a batch of " << ncells
                      << " cells; continuing with the state reached at t = "
                      << CvodeActual_time_final
                      << " (cvode.abort_on_failure = 0)\n";
  }
  BL_PROFILE_VAR_STOP(AroundCVODE);

#ifdef MOD_REACTOR
  dt_react =
    time_start - CvodeActual_time_final; // Actual dt_react performed by Cvode
  time += dt_react;                      // Increment time in reactor mode
#endif

#ifdef AMREX_USE_OMP
  amrex::Gpu::Device::streamSynchronize();
#endif

  // Get workload estimate
  long int nfe;
  flag = CVodeGetNumRhsEvals(cvode_mem, &nfe);
  // A failed integration is marked with a negative function count,
  // -(nfe + 1), so that the caller can detect it
  if (batch_failed) {
    nfe = -nfe - 1;
  }

  amrex::Gpu::DeviceVector<long int> v_nfe(ncells, nfe);
  long int* d_nfe = v_nfe.data();
  // After a failure, only apply the energy source over the interval actually
  // integrated, consistent with the species (as on the CPU path)
  const amrex::Real dt_unflatten =
    batch_failed ? CvodeActual_time_final - time_start : dt_react;
  unflatten(
    box, ncells, rY_in, T_in, rEner_in, rEner_src_in, FC_in, yvec_d,
    udata->rhoe_init, d_nfe, dt_unflatten);

  if (udata->verbose > 1) {
    print_final_stats(cvode_mem, LS != nullptr);
  }

  // Wait for the kernels above before freeing what they read
  utils::syncReactStreams(stream);

#else
  //----------------------------------------------------------
  // CPU Region
  //----------------------------------------------------------

  N_Vector y = nullptr; // Solution vector

  // Perform integration one cell at a time
  const int icell = 0;
  const int ncells = 1;

  int omp_thread = 0;
#ifdef AMREX_USE_OMP
  omp_thread = omp_get_thread_num();
#endif

  initCvode(y, A, udata, NLS, LS, cvode_mem, time_start, ncells);

  // Update TypicalValues
  // NOLINTNEXTLINE(clang-analyzer-core.CallAndMessage)
  utils::set_sundials_solver_tols<Ordering>(
    *amrex::sundials::The_Sundials_Context(), cvode_mem, udata->ncells, relTol,
    absTol, m_typ_vals, "cvode", verbose);

  const auto captured_reactor_type = m_reactor_type;
  const auto captured_clean_init_massfrac = m_clean_init_massfrac;
  const auto* const self = this;
  CellStats stats;
  ParallelFor(
    box, [=, &CvodeActual_time_final,
          &stats] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      if (mask(i, j, k) != -1) {

        amrex::Real* yvec_d = N_VGetArrayPointer(y);
        utils::box_flatten<Ordering>(
          icell, i, j, k, ncells, captured_reactor_type,
          captured_clean_init_massfrac, rY_in, rYsrc_in, T_in, rEner_in,
          rEner_src_in, yvec_d, udata->rYsrc_ext, udata->rhoe_init,
          udata->rhoesrc_ext);

        // Initial temperature from the EOS, for diagnostics on failure
        const amrex::Real T_init = yvec_d[NUM_SPECIES];

        // ReInit CVODE is faster
        CVodeReInit(cvode_mem, time_start, y);

        // CVODE does not set the returned time on every error path
        CvodeActual_time_final = time_start;

        BL_PROFILE_VAR("Pele::ReactorCvode::react():CVode", AroundCVODE);
        const int flag =
          CVode(cvode_mem, time_final, y, &CvodeActual_time_final, CV_NORMAL);
        BL_PROFILE_VAR_STOP(AroundCVODE);

        const bool failed = cvode::is_failure(flag);
        if (failed) {
          self->report_cell_failure(
            cvode_mem, flag, amrex::IntVect(AMREX_D_DECL(i, j, k)), time_start,
            time_final, T_init, yvec_d, rY_in, rYsrc_in, T_in, rEner_in,
            rEner_src_in);
        }

        const amrex::Real actual_dt = CvodeActual_time_final - time_start;

        // Get estimate of how hard the integration process was
        long int nfe = 0;
        long int nfeLS = 0;
        CVodeGetNumRhsEvals(cvode_mem, &nfe);
        if (LS != nullptr) {
          CVodeGetNumLinRhsEvals(cvode_mem, &nfeLS);
        }
        const long int nfe_tot = nfe + nfeLS;
        if (udata->verbose > 1) {
          stats.add(cvode_mem, LS != nullptr);
        }

        utils::box_unflatten<Ordering>(
          icell, i, j, k, ncells, captured_reactor_type,
          captured_clean_init_massfrac, rY_in, T_in, rEner_in, rEner_src_in,
          FC_in, yvec_d, udata->rhoe_init, nfe_tot,
          // After a failure, only apply the energy source over the interval
          // actually integrated, consistent with the species
          failed ? actual_dt : dt_react);
        // A failed integration (cvode.abort_on_failure = 0) is marked with a
        // negative function count, -(nfe + 1), so that the caller can detect
        // it
        if (failed) {
          FC_in(i, j, k, 0) = -static_cast<amrex::Real>(nfe_tot) - 1.0;
        }

        // cppcheck-suppress knownConditionTrueFalse
        if ((udata->verbose > 3) && (omp_thread == 0)) {
          amrex::Print() << "END : time curr is " << CvodeActual_time_final
                         << " and actual dt_react is " << actual_dt << "\n";
        }
      } else {
        FC_in(i, j, k, 0) = 0.0;
      }
    });

  // cppcheck-suppress knownConditionTrueFalse
  if ((udata->verbose > 1) && (omp_thread == 0)) {
    stats.print();
  }

#ifdef MOD_REACTOR
  dt_react =
    time_start -
    time_final; // In this case, assumes all individual CVODE calls nailed it.
  time += dt_react; // Increment time in reactor mode
#endif

  long int nfe =
    20; // Dummy, the return value is no longer used for this function.

#endif // End GPU check

#ifdef SUNDIALS_BUILD_WITH_PROFILING
  if (m_print_profiling) {
    SUNProfiler_Print(sun_profiler, stdout);
  }
#endif

  // Clean up
  N_VDestroy(y);
  CVodeFree(&cvode_mem);
  if (LS != nullptr) {
    SUNLinSolFree(LS);
  }
  if (NLS != nullptr) {
    SUNNonlinSolFree(NLS);
  }
  if (A != nullptr) {
    SUNMatDestroy(A);
  }
  freeUserData(udata);

  return static_cast<int>(nfe);
}

int
ReactorCvode::react(
  sunrealtype* rY_in,
  sunrealtype* rYsrc_in,
  sunrealtype* rX_in,
  sunrealtype* rX_src_in,
  sunrealtype& dt_react,
  sunrealtype& time,
  int ncells
#ifdef AMREX_USE_GPU
  ,
  amrex::gpuStream_t stream
#endif
)
{
  BL_PROFILE("Pele::ReactorCvode::react()");

  std::cout << "Reacting (flattened)\n";

  // CPU and GPU version are very different such that most the file
  // is split between a GPU region and a CPU region

  amrex::Real time_start = time;
  amrex::Real time_final = time + dt_react;
  amrex::Real CvodeActual_time_final = 0.0;

  // Set of SUNDIALs objects needed for Cvode
  SUNMatrix A = nullptr;             // Jacobian matrix
  auto* udata = new CVODEUserData{}; // Userdata container
  SUNNonlinearSolver NLS = nullptr;  // Non-linear solver
  SUNLinearSolver LS = nullptr;      // Linear solver

  // Call CVodeCreate to create the solver memory and specify the Backward
  // Differentiation Formula and the use of a Newton iteration
  void* cvode_mem =
    CVodeCreate(CV_BDF, *amrex::sundials::The_Sundials_Context());
  ; // Internal Cvode memory

  //----------------------------------------------------------
  // GPU Region
  //----------------------------------------------------------

#ifdef AMREX_USE_GPU
  const int neq_tot = (NUM_SPECIES + 1) * ncells;

  // Solution vector and execution policy
  auto y = utils::setNVectorGPU(neq_tot, atomic_reductions, stream);

  // Solution data array
  amrex::Real* yvec_d = N_VGetDeviceArrayPointer(y);

  // Populate the userData
  amrex::Gpu::streamSynchronize();
  allocUserData(udata, ncells, A, stream);

  // Fill data: before initCvode, whose CVodeInit copies y as the initial state
  BL_PROFILE_VAR("Pele::ReactorCvode::react():ASyncCopy", AsyncCopy);
  amrex::Gpu::htod_memcpy_async(yvec_d, rY_in, sizeof(amrex::Real) * (neq_tot));
  amrex::Gpu::htod_memcpy_async(
    udata->rYsrc_ext, rYsrc_in, sizeof(amrex::Real) * NUM_SPECIES * ncells);
  amrex::Gpu::htod_memcpy_async(
    udata->rhoe_init, rX_in, sizeof(amrex::Real) * ncells);
  amrex::Gpu::htod_memcpy_async(
    udata->rhoesrc_ext, rX_src_in, sizeof(amrex::Real) * ncells);
  BL_PROFILE_VAR_STOP(AsyncCopy);

  // Fill user_data
  initCvode(y, A, udata, NLS, LS, cvode_mem, stream, time_start, ncells);

#ifdef AMREX_USE_OMP
  Gpu::Device::streamSynchronize();
#endif

  // Setup tolerances with typical values
  utils::set_sundials_solver_tols<Ordering>(
    *amrex::sundials::The_Sundials_Context(), cvode_mem, udata->ncells, relTol,
    absTol, m_typ_vals, "cvode", verbose);

  // Actual CVODE solve
  BL_PROFILE_VAR("Pele::ReactorCvode::react():CVode", AroundCVODE);
  int flag =
    CVode(cvode_mem, time_final, y, &CvodeActual_time_final, CV_NORMAL);
  if (cvode::is_failure(flag) && utils::check_flag(&flag, "CVode", 1))
    return (1);
  BL_PROFILE_VAR_STOP(AroundCVODE);

#ifdef MOD_REACTOR
  dt_react =
    time_start - CvodeActual_time_final; // Actual dt_react performed by Cvode
  time += dt_react;                      // Increment time in reactor mode
#endif

#ifdef AMREX_USE_OMP
  Gpu::Device::streamSynchronize();
#endif

  // Get the result back
  BL_PROFILE_VAR_START(AsyncCopy);
  amrex::Gpu::dtoh_memcpy_async(rY_in, yvec_d, sizeof(amrex::Real) * neq_tot);
  for (int i = 0; i < ncells; i++) {
    rX_in[i] = rX_in[i] + dt_react * rX_src_in[i];
  }
  BL_PROFILE_VAR_STOP(AsyncCopy);

  // Get the number of RHS evaluations
  long int nfe;
  flag = CVodeGetNumRhsEvals(cvode_mem, &nfe);
  if (udata->verbose > 1) {
    print_final_stats(cvode_mem, LS != nullptr);
  }

  // Wait for the kernels above before freeing what they read
  utils::syncReactStreams(stream);

  //----------------------------------------------------------
  // CPU Region
  //----------------------------------------------------------
#else

  N_Vector y = nullptr; // Solution vector

  int omp_thread = 0;
#ifdef AMREX_USE_OMP
  omp_thread = omp_get_thread_num();
#endif

  initCvode(y, A, udata, NLS, LS, cvode_mem, time_start, ncells);

  // Pointer of solution vector
  amrex::Real* yvec_d = N_VGetArrayPointer(y);
  std::memcpy(
    yvec_d, rY_in, sizeof(amrex::Real) * ((NUM_SPECIES + 1) * ncells));
  std::memcpy(
    udata->rYsrc_ext, rYsrc_in, sizeof(amrex::Real) * (NUM_SPECIES * ncells));
  std::memcpy(udata->rhoe_init, rX_in, sizeof(amrex::Real) * ncells);
  std::memcpy(udata->rhoesrc_ext, rX_src_in, sizeof(amrex::Real) * ncells);

  // Update TypicalValues
  utils::set_sundials_solver_tols<Ordering>(
    *amrex::sundials::The_Sundials_Context(), cvode_mem, udata->ncells, relTol,
    absTol, m_typ_vals, "cvode", verbose);

  // ReInit CVODE is faster
  CVodeReInit(cvode_mem, time_start, y);

  BL_PROFILE_VAR("Pele::react():CVode", AroundCVODE);
  int flag =
    CVode(cvode_mem, time_final, y, &CvodeActual_time_final, CV_NORMAL);
  // ONE STEP MODE FOR DEBUGGING
  // flag = CVode(cvode_mem, time_final, y, &CvodeActual_time_final,
  // CV_ONE_STEP);
  if (cvode::is_failure(flag) && utils::check_flag(&flag, "CVode", 1) != 0) {
    return (1);
  }
  BL_PROFILE_VAR_STOP(AroundCVODE);

#ifdef MOD_REACTOR
  dt_react =
    time_start - CvodeActual_time_final; // Actual dt_react performed by Cvode
  time += dt_react;                      // Increment time in reactor mode
#endif

  // Pack data to return in main routine external
  std::memcpy(
    rY_in, yvec_d, sizeof(amrex::Real) * ((NUM_SPECIES + 1) * ncells));
  for (int i = 0; i < ncells; i++) {
    rX_in[i] = rX_in[i] + dt_react * rX_src_in[i];
  }

  // cppcheck-suppress knownConditionTrueFalse
  if ((udata->verbose > 1) && (omp_thread == 0)) {
    amrex::Print() << "Additional verbose info --\n";
    print_final_stats(cvode_mem, LS != nullptr);
    amrex::Print() << "\n -------------------------------------\n";
  }

  // Get estimate of how hard the integration process was
  long int nfe = 0;
  long int nfeLS = 0;
  CVodeGetNumRhsEvals(cvode_mem, &nfe);
  if (LS != nullptr) {
    flag = CVodeGetNumLinRhsEvals(cvode_mem, &nfeLS);
  }
  nfe += nfeLS;
#endif

  // Clean up
  N_VDestroy(y);
  CVodeFree(&cvode_mem);
  if (LS != nullptr) {
    SUNLinSolFree(LS);
  }
  if (NLS != nullptr) {
    SUNNonlinSolFree(NLS);
  }
  if (A != nullptr) {
    SUNMatDestroy(A);
  }
  freeUserData(udata);

  return static_cast<int>(nfe);
}

int
ReactorCvode::cF_RHS(
  sunrealtype t, N_Vector y_in, N_Vector ydot_in, void* user_data)
{
  BL_PROFILE("Pele::ReactorCvode::cF_RHS()");
#ifdef AMREX_USE_GPU
  amrex::Real* yvec_d = N_VGetDeviceArrayPointer(y_in);
  amrex::Real* ydot_d = N_VGetDeviceArrayPointer(ydot_in);
#else
  amrex::Real* yvec_d = N_VGetArrayPointer(y_in);
  amrex::Real* ydot_d = N_VGetArrayPointer(ydot_in);
#endif

  auto* udata = static_cast<CVODEUserData*>(user_data);
  udata->dt_save = t;

  const auto ncells = udata->ncells;
  const auto dt_save = udata->dt_save;
  const auto reactor_type = udata->reactor_type;
  auto* rhoe_init = udata->rhoe_init;
  auto* rhoesrc_ext = udata->rhoesrc_ext;
  auto* rYsrc_ext = udata->rYsrc_ext;
  amrex::ParallelFor(ncells, [=] AMREX_GPU_DEVICE(int icell) noexcept {
    utils::fKernelSpec<Ordering>(
      icell, ncells, dt_save, reactor_type, yvec_d, ydot_d, rhoe_init,
      rhoesrc_ext, rYsrc_ext);
  });
  amrex::Gpu::Device::streamSynchronize();
  return 0;
}

void
ReactorCvode::freeUserData(CVODEUserData* data_wk)
{
  amrex::The_Arena()->free(data_wk->rYsrc_ext);
  amrex::The_Arena()->free(data_wk->rhoe_init);
  amrex::The_Arena()->free(data_wk->rhoesrc_ext);
  amrex::The_Arena()->free(data_wk->mask);

#ifdef AMREX_USE_GPU

  if (data_wk->solve_type == cvode::sparseDirect) {
#ifdef AMREX_USE_CUDA
    amrex::The_Pinned_Arena()->free(data_wk->csr_row_count_h);
    amrex::The_Pinned_Arena()->free(data_wk->csr_col_index_h);
    cusolverStatus_t cusolver_status =
      cusolverSpDestroy(data_wk->cusolverHandle);
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);
    cusparseStatus_t cusparse_status = cusparseDestroy(data_wk->cuSPHandle);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
#endif
  } else if (data_wk->solve_type == cvode::customDirect) {
#ifdef AMREX_USE_CUDA
    amrex::The_Pinned_Arena()->free(data_wk->csr_row_count_h);
    amrex::The_Pinned_Arena()->free(data_wk->csr_col_index_h);
    cusparseStatus_t cusparse_status = cusparseDestroy(data_wk->cuSPHandle);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
#endif
  }
  // Preconditioner analytical Jacobian data
  if (data_wk->precond_type == cvode::sparseSimpleAJac) {
#ifdef AMREX_USE_CUDA
    amrex::The_Pinned_Arena()->free(data_wk->csr_row_count_h);
    amrex::The_Pinned_Arena()->free(data_wk->csr_col_index_h);
    amrex::The_Arena()->free(data_wk->csr_row_count_d);
    amrex::The_Arena()->free(data_wk->csr_col_index_d);
    amrex::The_Arena()->free(data_wk->csr_val_d);
    amrex::The_Arena()->free(data_wk->csr_jac_d);
    cusolverStatus_t cusolver_status =
      cusolverSpDestroy(data_wk->cusolverHandle);
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);
    cusolver_status = cusolverSpDestroyCsrqrInfo(data_wk->info);
    AMREX_ASSERT(cusolver_status == CUSOLVER_STATUS_SUCCESS);
    cusparseStatus_t cusparse_status = cusparseDestroyMatDescr(data_wk->descrA);
    AMREX_ASSERT(cusparse_status == CUSPARSE_STATUS_SUCCESS);
    cudaFree(data_wk->buffer_qr);
#endif
  }
  delete data_wk;

#else
  amrex::The_Arena()->free(data_wk->FCunt);

  // Direct solver Jac. data
  if (data_wk->solve_type == cvode::sparseDirect) {
#ifdef PELE_USE_KLU
    delete[] data_wk->colPtrs;
    delete[] data_wk->rowVals;
    delete[] data_wk->Jdata;
    SUNMatDestroy((data_wk->PS)[0]);
    delete[] (data_wk->PS);
#endif
  } else if (data_wk->solve_type == cvode::customDirect) {
    SUNMatDestroy(data_wk->PSc);
  }

  // Preconditionner Jac. data
  if (data_wk->precond_type == cvode::denseSimpleAJac) {
    for (int i = 0; i < data_wk->ncells; ++i) {
      SUNDlsMat_destroyMat((data_wk->P)[i][i]);
      SUNDlsMat_destroyMat((data_wk->Jbd)[i][i]);
      SUNDlsMat_destroyArray((data_wk->pivot)[i][i]);
    }
    for (int i = 0; i < data_wk->ncells; ++i) {
      delete[] (data_wk->P)[i];
      delete[] (data_wk->Jbd)[i];
      delete[] (data_wk->pivot)[i];
    }
    delete[] (data_wk->P);
    delete[] (data_wk->Jbd);
    delete[] (data_wk->pivot);
  } else if (data_wk->precond_type == cvode::sparseSimpleAJac) {
#ifdef PELE_USE_KLU
    delete[] data_wk->colPtrs;
    delete[] data_wk->rowVals;
    delete[] data_wk->Jdata;
    for (int i = 0; i < data_wk->ncells; ++i) {
      klu_free_symbolic(&(data_wk->Symbolic[i]), &(data_wk->Common[i]));
      klu_free_numeric(&(data_wk->Numeric[i]), &(data_wk->Common[i]));
      delete[] data_wk->JSPSmat[i];
      SUNMatDestroy((data_wk->PS)[i]);
    }
    delete[] data_wk->JSPSmat;
    delete[] data_wk->Common;
    delete[] data_wk->Symbolic;
    delete[] data_wk->Numeric;
    delete[] data_wk->PS;
#endif
  } else if (data_wk->precond_type == cvode::customSimpleAJac) {
    for (int i = 0; i < data_wk->ncells; ++i) {
      delete[] data_wk->JSPSmat[i];
      SUNMatDestroy((data_wk->PS)[i]);
    }
    delete[] data_wk->colVals;
    delete[] data_wk->rowPtrs;
    delete[] data_wk->PS;
    delete[] data_wk->JSPSmat;
  }

  delete data_wk;
#endif
}

void
ReactorCvode::close()
{
}

void
ReactorCvode::report_cell_failure(
  void* cvode_mem,
  int flag,
  const amrex::IntVect& iv,
  amrex::Real time_start,
  amrex::Real time_final,
  amrex::Real T_init,
  const amrex::Real* y_fail,
  amrex::Array4<const amrex::Real> const& rY_in,
  amrex::Array4<const amrex::Real> const& rYsrc_in,
  amrex::Array4<const amrex::Real> const& T_in,
  amrex::Array4<const amrex::Real> const& rEner_in,
  amrex::Array4<const amrex::Real> const& rEner_src_in) const
{
  long int nst = 0, nfe = 0, nsetups = 0, netf = 0;
  int qlast = 0, qcur = 0;
  sunrealtype h0 = 0.0, hlast = 0.0, hcur = 0.0, tcur = 0.0;
  CVodeGetIntegratorStats(
    cvode_mem, &nst, &nfe, &nsetups, &netf, &qlast, &qcur, &h0, &hlast, &hcur,
    &tcur);
  char* flag_name = CVodeGetReturnFlagName(flag);

  {
    // Printed when it goes out of scope, so before any abort below
    amrex::AllPrint os;
    os.SetPrecision(10);
    os << "ReactorCvode: CVODE failed with flag " << flag << " (" << flag_name
       << ") on rank " << amrex::ParallelDescriptor::MyProc();
#ifdef AMREX_USE_OMP
    os << ", thread " << omp_get_thread_num();
#endif
    os << ", cell " << iv << "\n";
    os << "  integrated from t = " << time_start << " to t = " << tcur
       << " of t_final = " << time_final << " (dt = " << time_final - time_start
       << ")\n";
    os << "  nsteps = " << nst << ", nerrtestfails = " << netf
       << ", order = " << qcur << ", last h = " << hlast
       << ", current h = " << hcur << "\n";

    if (!m_abort_on_failure) {
      os << "  continuing with the state reached at t = " << tcur
         << " (cvode.abort_on_failure = 0)\n";
    } else {
      amrex::Vector<std::string> kname;
      pele::physics::eos::speciesNames<pele::physics::PhysicsType::eos_type>(
        kname, m_h_eosparm);

      amrex::Real rho = 0.0;
      auto eos = pele::physics::PhysicsType::eos();
      eos.RY2R(rY_in.cellData(iv[0], iv[1], AMREX_D_PICK(0, 0, iv[2])), rho);
      const amrex::Real rho_inv = 1.0 / rho;

      os << "  reactor_type = " << m_reactor_type
         << ", clean_init_massfrac = " << m_clean_init_massfrac << "\n";
      os << "  input:  rho = " << rho << ", T_in = " << T_in(iv)
         << ", T(rho,e/h,Y) = " << T_init << "\n";
      os << "          rhoE/rhoH = " << rEner_in(iv)
         << ", rhoE/rhoH src = " << rEner_src_in(iv) << "\n";
      os << "  failed state T = " << y_fail[NUM_SPECIES] << "\n";
      os << "  " << std::left << std::setw(16) << "species" << std::right
         << std::setw(18) << "rhoY_in" << std::setw(18) << "Y_in"
         << std::setw(18) << "rhoY_src" << std::setw(18) << "rhoY_failed"
         << "\n";
      for (int n = 0; n < NUM_SPECIES; ++n) {
        os << "  " << std::left << std::setw(16) << kname[n] << std::right
           << std::setw(18) << rY_in(iv, n) << std::setw(18)
           << rY_in(iv, n) * rho_inv << std::setw(18) << rYsrc_in(iv, n)
           << std::setw(18) << y_fail[n] << "\n";
      }
    }
  }
  free(flag_name); // NOLINT(cppcoreguidelines-no-malloc)

  if (m_abort_on_failure) {
    amrex::Abort(
      "ReactorCvode: CVODE integration failed (set cvode.abort_on_failure = 0 "
      "to continue with the partially integrated state)");
  }
}

void
ReactorCvode::print_final_stats(void* cvodemem, bool print_ls_stats) // NOLINT
{
  long int nst, nfe, nsetups, nni, ncfn, netf, nje;
  long int nli, npe, nps, ncfl, nfeLS;
  int flag;

  // CVODE stats
  flag = CVodeGetNumSteps(cvodemem, &nst);
  utils::check_flag(&flag, "CVodeGetNumSteps", 1);
  flag = CVodeGetNumErrTestFails(cvodemem, &netf);
  utils::check_flag(&flag, "CVodeGetNumErrTestFails", 1);
  flag = CVodeGetNumRhsEvals(cvodemem, &nfe);
  utils::check_flag(&flag, "CVodeGetNumRhsEvals", 1);
  // Nonlinear solver stats
  flag = CVodeGetNumNonlinSolvIters(cvodemem, &nni);
  utils::check_flag(&flag, "CVodeGetNumNonlinSolvIters", 1);
  flag = CVodeGetNumNonlinSolvConvFails(cvodemem, &ncfn);
  utils::check_flag(&flag, "CVodeGetNumNonlinSolvConvFails", 1);
  if (print_ls_stats) {
    // Linear solver stats
    flag = CVodeGetNumLinSolvSetups(cvodemem, &nsetups);
    utils::check_flag(&flag, "CVodeGetNumLinSolvSetups", 1);
    flag = CVodeGetNumJacEvals(cvodemem, &nje);
    utils::check_flag(&flag, "CVodeGetNumJacEvals", 1);
    flag = CVodeGetNumLinIters(cvodemem, &nli);
    utils::check_flag(&flag, "CVodeGetNumLinIters", 1);
    flag = CVodeGetNumLinConvFails(cvodemem, &ncfl);
    utils::check_flag(&flag, "CVodeGetNumLinConvFails", 1);
    flag = CVodeGetNumLinRhsEvals(cvodemem, &nfeLS);
    utils::check_flag(&flag, "CVodeGetNumLinRhsEvals", 1);
    // Preconditioner stats
    flag = CVodeGetNumPrecEvals(cvodemem, &npe);
    utils::check_flag(&flag, "CVodeGetNumPrecEvals", 1);
    flag = CVodeGetNumPrecSolves(cvodemem, &nps);
    utils::check_flag(&flag, "CVodeGetNumPrecSolves", 1);
  }

#ifdef AMREX_USE_OMP
  amrex::Print() << "\nFinal Statistics: "
                 << "(thread:" << omp_get_thread_num() << ", ";
  amrex::Print() << "cvode_mem:" << cvodemem << ")\n";
#else
  amrex::Print() << "\nFinal Statistics:\n";
#endif
  // CVODE stats
  amrex::Print() << "  nSteps       = " << nst << "\n";
  amrex::Print() << "  nErrtf       = " << netf << "\n";
  amrex::Print() << "  nRHSeval     = " << nfe << "\n";
  // NLS stats
  amrex::Print() << "  nnLinIt      = " << nni << "\n";
  amrex::Print() << "  nConvfail    = " << ncfn << "\n";
  // LS stats
  if (print_ls_stats) {
    amrex::Print() << "  nLinsetups   = " << nsetups << "\n";
    amrex::Print() << "  nJeval       = " << nje << "\n";
    amrex::Print() << "  nLinIt       = " << nli << "\n";
    amrex::Print() << "  nLinConvfail = " << ncfl << "\n";
    amrex::Print() << "  nLinRHSeval  = " << nfeLS << "\n";
    // Prec
    amrex::Print() << "  nPreceval    = " << npe << "\n";
    amrex::Print() << "  nPrecsolve   = " << nps << "\n";
  }
}

} // namespace pele::physics::reactions
