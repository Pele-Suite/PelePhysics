// The CSR Jacobians CEPTR generates (aJacobian_csr, aJacobian_precond_csr)
// against the dense ones, and the SPARSITY_* functions against their
// patterns, at random states with both consP.

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <utility>

// Only the mechanism: the CMake build compiles this file with the
// mechanism's source alone
#include "mechanism.H"

#include <AMReX.H>
#include <AMReX_Vector.H>

#include "TestCheck.H"

namespace {

constexpr int N = NUM_SPECIES + 1;

struct Pattern
{
  amrex::Vector<int> row_ptr = amrex::Vector<int>(N + 1);
  amrex::Vector<int> col_idx;
};

// Well formed: increasing row pointers, sorted columns in range, and the
// diagonal, the temperature row and the temperature column present
bool
well_formed(const Pattern& p)
{
  if (p.row_ptr[0] != 0 || std::cmp_not_equal(p.row_ptr[N], p.col_idx.size())) {
    return false;
  }
  for (int m = 0; m < N; ++m) {
    const int begin = p.row_ptr[m];
    const int end = p.row_ptr[m + 1];
    if (end <= begin) {
      return false;
    }
    bool diagonal = false;
    for (int i = begin; i < end; ++i) {
      const int k = p.col_idx[i];
      if (k < 0 || k >= N || (i > begin && k <= p.col_idx[i - 1])) {
        return false;
      }
      diagonal = diagonal || k == m;
    }
    if (!diagonal || p.col_idx[end - 1] != N - 1) {
      return false;
    }
  }
  return p.row_ptr[N] - p.row_ptr[N - 1] == N;
}

// The CSR values match the dense matrix's entries, and the dense matrix is
// zero outside the pattern. The two can differ by rounding: a compiler may
// fuse multiplies and adds (FMA) differently in the CSR form's unrolled
// sums than in the dense form's loops, so each entry is compared within a
// few roundings of its row's largest entry.
template <typename Dense, typename Csr>
bool
matches(
  const Pattern& p,
  const amrex::Real* sc,
  const amrex::Real T,
  const int consP,
  Dense dense,
  Csr csr)
{
  amrex::Vector<amrex::Real> J(N * N);
  amrex::Vector<amrex::Real> Jv(p.col_idx.size());
  dense(J.data(), sc, T, consP);
  csr(Jv.data(), sc, T, consP);
  constexpr amrex::Real tol = 64 * std::numeric_limits<amrex::Real>::epsilon();
  amrex::Vector<char> in_pattern(N * N, 0);
  for (int m = 0; m < N; ++m) {
    amrex::Real row_max = 0.0;
    for (int k = 0; k < N; ++k) {
      row_max = std::max(row_max, std::abs(J[k * N + m]));
    }
    for (int i = p.row_ptr[m]; i < p.row_ptr[m + 1]; ++i) {
      const int k = p.col_idx[i];
      in_pattern[k * N + m] = 1;
      if (!(std::abs(Jv[i] - J[k * N + m]) <= tol * row_max)) {
        return false;
      }
    }
  }
  for (int i = 0; i < N * N; ++i) {
    if (!in_pattern[i] && J[i] != 0.0) {
      return false;
    }
  }
  return true;
}

// SPARSITY_PREPROC_SYST_CSR, in base 1 on two cells, and
// SPARSITY_PREPROC_CSC give the pattern
bool
sparsity_matches(const Pattern& p, const int consP)
{
  const int nnz = static_cast<int>(p.col_idx.size());
  int count = 0;
  SPARSITY_INFO_SYST(&count, &consP, 2);
  if (count != 2 * nnz) {
    return false;
  }
  amrex::Vector<int> col_vals(2 * nnz);
  amrex::Vector<int> row_ptr(2 * N + 1);
  SPARSITY_PREPROC_SYST_CSR(col_vals.data(), row_ptr.data(), &consP, 2, 1);
  // row r is row r % N of cell r / N (the last pointer, cell 2's first)
  for (int r = 0; r <= 2 * N; ++r) {
    if (row_ptr[r] != 1 + (r / N) * nnz + p.row_ptr[r % N]) {
      return false;
    }
  }
  for (int c = 0; c < 2; ++c) {
    for (int i = 0; i < nnz; ++i) {
      if (col_vals[c * nnz + i] != 1 + c * N + p.col_idx[i]) {
        return false;
      }
    }
  }
  // the CSC pattern, back to CSR
  amrex::Vector<int> row_vals(nnz);
  amrex::Vector<int> col_ptr(N + 1);
  SPARSITY_PREPROC_CSC(row_vals.data(), col_ptr.data(), &consP, 1);
  amrex::Vector<int> next(p.row_ptr.begin(), p.row_ptr.end() - 1);
  for (int k = 0; k < N; ++k) {
    for (int i = col_ptr[k]; i < col_ptr[k + 1]; ++i) {
      const int m = row_vals[i];
      if (next[m] >= p.row_ptr[m + 1] || p.col_idx[next[m]] != k) {
        return false;
      }
      ++next[m];
    }
  }
  return true;
}

int
run()
{
  pele::testing::Checker check;

  Pattern full;
  full.col_idx.resize(NUM_JAC_ENTRIES);
  aJacobian_csr_pattern(full.row_ptr.data(), full.col_idx.data());
  Pattern precond;
  precond.col_idx.resize(NUM_PRECOND_JAC_ENTRIES);
  aJacobian_precond_csr_pattern(precond.row_ptr.data(), precond.col_idx.data());
  check(well_formed(full), "aJacobian_csr_pattern is well formed");
  check(well_formed(precond), "aJacobian_precond_csr_pattern is well formed");

  for (const int consP : {0, 1}) {
    const std::string tag = " (consP " + std::to_string(consP) + ")";
    check(
      sparsity_matches(full, consP),
      "SPARSITY_* give aJacobian_csr_pattern" + tag);
    int nnz = 0;
    SPARSITY_INFO_SYST_SIMPLIFIED(&nnz, &consP);
    check(
      nnz == NUM_PRECOND_JAC_ENTRIES,
      "SPARSITY_INFO_SYST_SIMPLIFIED gives NUM_PRECOND_JAC_ENTRIES" + tag);
  }

  // Random states, the same with every standard library (mt19937's output
  // is fixed, the distributions' are not): concentrations in (0, 1] mol/m^3
  // with some zero, and temperatures from 300 K to 2800 K
  std::mt19937 gen(42);
  auto uniform = [&gen] {
    return static_cast<double>(gen()) /
           static_cast<double>(std::mt19937::max());
  };
  bool full_ok = true;
  bool precond_ok = true;
  for (int state = 0; state < 20; ++state) {
    amrex::Real sc[NUM_SPECIES];
    for (auto& c : sc) {
      c = static_cast<amrex::Real>(uniform() < 0.1 ? 0.0 : uniform() + 1e-6);
    }
    const auto T = static_cast<amrex::Real>(300.0 + 2500.0 * uniform());
    for (const int consP : {0, 1}) {
      full_ok =
        full_ok && matches(full, sc, T, consP, aJacobian, aJacobian_csr);
      precond_ok = precond_ok && matches(
                                   precond, sc, T, consP, aJacobian_precond,
                                   aJacobian_precond_csr);
    }
  }
  check(full_ok, "aJacobian_csr matches aJacobian, zero outside the pattern");
  check(
    precond_ok, "aJacobian_precond_csr matches aJacobian_precond, zero outside "
                "the pattern");

  amrex::Print() << "nonzeros: aJacobian " << NUM_JAC_ENTRIES
                 << ", aJacobian_precond " << NUM_PRECOND_JAC_ENTRIES
                 << ", dense " << N * N << "\n";
  return check.summary("JacobianSparse");
}

} // namespace

int
main(int argc, char* argv[])
{
  amrex::Initialize(argc, argv);
  const int status = run();
  amrex::Finalize();
  return status;
}
