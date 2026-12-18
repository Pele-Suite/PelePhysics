#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  5,  16, 22, 28, 44, 59, 17, 0,  2,  4,  51, 1,  3,  6,  7,
  8,  9,  10, 11, 12, 13, 14, 15, 18, 19, 20, 21, 23, 24, 25,
  26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
  42, 43, 45, 46, 47, 48, 49, 50, 52, 53, 54, 55, 56, 57, 58};

// Returns 0-based map of reaction order
void
GET_RMAP(int* _rmap)
{
  for (int j = 0; j < NUM_REACTIONS; ++j) {
    _rmap[j] = rmap[j];
  }
}

// Returns a count of gas species in a gas reaction, and their indices
// and stoichiometric coefficients. (Eq 50)
void
CKINU(const int i, int& nspec, int ki[], int nu[])
{
  const int ns[NUM_GAS_REACTIONS] = {
    2, 4, 3, 3, 3, 2, 4, 4, 4, 4, 3, 4, 4, 4, 3, 3, 3, 3, 4, 4,
    4, 4, 3, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3,
    3, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 3, 4, 5, 3};
  const int kiv[NUM_GAS_REACTIONS * 5] = {
    2,  1,  0,  0,  0, 0,  1,  2,  4,  0, 0,  4,  3,  0,  0, 3,  2,  4,  0,  0,
    0,  2,  4,  0,  0, 5,  4,  0,  0,  0, 0,  5,  3,  4,  0, 5,  2,  6,  4,  0,
    5,  4,  3,  6,  0, 5,  4,  3,  6,  0, 0,  6,  4,  0,  0, 6,  2,  1,  4,  0,
    6,  4,  3,  1,  0, 6,  4,  3,  1,  0, 6,  5,  1,  0,  0, 6,  5,  1,  0,  0,
    0,  1,  6,  0,  0, 7,  2,  8,  0,  0, 7,  4,  8,  0,  0, 7,  4,  8,  0,  0,
    7,  6,  8,  4,  0, 7,  1,  8,  2,  0, 10, 0,  9,  0,  0, 9,  2,  10, 4,  0,
    9,  4,  10, 3,  0, 9,  6,  10, 5,  0, 12, 9,  10, 11, 0, 10, 6,  9,  1,  0,
    10, 1,  12, 0,  0, 10, 1,  13, 2,  0, 10, 1,  14, 4,  0, 10, 2,  14, 0,  0,
    10, 4,  13, 0,  0, 10, 6,  13, 4,  0, 12, 2,  13, 1,  0, 12, 0,  13, 4,  0,
    12, 6,  11, 1,  0, 12, 5,  11, 6,  0, 10, 12, 13, 0,  0, 12, 13, 1,  0,  0,
    11, 13, 4,  0,  0, 13, 1,  14, 6,  0, 13, 6,  14, 5,  0, 10, 13, 14, 9,  0,
    0,  15, 14, 0,  0, 14, 1,  15, 6,  0, 14, 2,  15, 4,  0, 14, 4,  3,  15, 0,
    14, 6,  5,  15, 0, 14, 10, 9,  15, 0, 14, 12, 11, 15, 0, 15, 7,  0,  0,  0,
    15, 1,  7,  6,  0, 15, 2,  7,  4,  0, 15, 4,  7,  3,  0, 10, 15, 9,  7,  0,
    15, 14, 7,  0,  0, 15, 2,  8,  0,  0, 15, 6,  8,  0,  4, 13, 14, 0,  0,  0};
  const int nuv[NUM_GAS_REACTIONS * 5] = {
    -2, 1,  0, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 2, 0, 0,
    -1, -1, 1, 0, 0, -1, 2,  0, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -2, 1,  1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -2, 2,  1, 0, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1, -1, 1,  1, 0, 0};
  if (i < 1) {
    // Return max num species per reaction
    nspec = 5;
  } else {
    if (i > NUM_GAS_REACTIONS) {
      nspec = -1;
    } else {
      nspec = ns[i - 1];
      for (int j = 0; j < nspec; ++j) {
        ki[j] = kiv[(i - 1) * 5 + j] + 1;
        nu[j] = nuv[(i - 1) * 5 + j];
      }
    }
  }
}

// Returns the progress rates of each reactions
// Given P, T, and mole fractions
void
CKKFKR(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real q_f[],
  amrex::Real q_r[])
{
  amrex::Real c[16]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 16; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 60; ++id) {
    q_f[id] *= 1.0e-6;
    q_r[id] *= 1.0e-6;
  }
}

// compute the progress rate for each reaction
// USES progressRate : todo switch to GPU
void
progressRateFR(
  amrex::Real* q_f, amrex::Real* q_r, amrex::Real* sc, amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;
  [[maybe_unused]] const amrex::Real logT = log(T);
  // compute the Gibbs free energy
  amrex::Real g_RT[16];
  gibbs(g_RT, T);

  amrex::Real sc_qss[1];
  comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);
}

// Returns the vector of strings of element names
void
CKSYME_STR(amrex::Vector<std::string>& ename)
{
  ename.resize(4);
  ename[0] = "H";
  ename[1] = "O";
  ename[2] = "N";
  ename[3] = "C";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(16);
  kname[0] = "H";
  kname[1] = "O2";
  kname[2] = "O";
  kname[3] = "H2O";
  kname[4] = "OH";
  kname[5] = "H2O2";
  kname[6] = "HO2";
  kname[7] = "CO";
  kname[8] = "CO2";
  kname[9] = "CH4";
  kname[10] = "CH3";
  kname[11] = "CH3O2H";
  kname[12] = "CH3O2";
  kname[13] = "CH3O";
  kname[14] = "CH2O";
  kname[15] = "HCO";
}

namespace {
// a compressed sparse row (CSR) pattern (base 0) of one cell's Jacobian
struct JacobianPattern
{
  amrex::Vector<int> row_ptr, col_idx;
};

// the pattern of aJacobian, or with precond aJacobian_precond
JacobianPattern
jacobian_pattern(const bool precond, const int /*consP*/)
{
  JacobianPattern p;
  if (precond) {
    p.row_ptr.resize(18);
    p.col_idx.resize(NUM_PRECOND_JAC_ENTRIES);
    aJacobian_precond_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  } else {
    p.row_ptr.resize(18);
    p.col_idx.resize(NUM_JAC_ENTRIES);
    aJacobian_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  }
  return p;
}

// the CSR pattern of NCELLS cells, block diagonal, from base
void
write_csr(
  const JacobianPattern& p,
  int* colVals,
  int* rowPtrs,
  const int NCELLS,
  const int base)
{
  const int nnz = static_cast<int>(p.col_idx.size());
  rowPtrs[0] = base;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int m = 0; m < 17; m++) {
      rowPtrs[nc * 17 + m + 1] = base + nc * nnz + p.row_ptr[m + 1];
    }
    for (int i = 0; i < nnz; i++) {
      colVals[nc * nnz + i] = base + nc * 17 + p.col_idx[i];
    }
  }
}

// the CSC pattern (base 0) of NCELLS cells, block diagonal, and the dense
// position (column-major) of each entry of one cell
void
write_csc(
  const JacobianPattern& p,
  int* rowVals,
  int* colPtrs,
  int* dense,
  const int NCELLS)
{
  const int nnz = static_cast<int>(p.col_idx.size());
  amrex::Vector<int> col_ptr(18, 0);
  for (int i = 0; i < nnz; i++) {
    col_ptr[p.col_idx[i] + 1]++;
  }
  for (int k = 0; k < 17; k++) {
    col_ptr[k + 1] += col_ptr[k];
  }
  // the rows of each column, in order
  amrex::Vector<int> row_idx(nnz);
  amrex::Vector<int> next(col_ptr);
  for (int m = 0; m < 17; m++) {
    for (int i = p.row_ptr[m]; i < p.row_ptr[m + 1]; i++) {
      row_idx[next[p.col_idx[i]]++] = m;
    }
  }
  colPtrs[0] = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int k = 0; k < 17; k++) {
      colPtrs[nc * 17 + k + 1] = nc * nnz + col_ptr[k + 1];
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        rowVals[nc * nnz + i] = nc * 17 + row_idx[i];
      }
    }
  }
  if (dense != nullptr) {
    for (int k = 0; k < 17; k++) {
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        dense[i] = 17 * k + row_idx[i];
      }
    }
  }
}
} // namespace

// the number of entries of the chemistry Jacobian (the same as the system
// Jacobian's: the patterns include the diagonal)
void
SPARSITY_INFO(int* nJdata, const int* consP, int NCELLS)
{
  *nJdata =
    NCELLS * static_cast<int>(jacobian_pattern(false, *consP).col_idx.size());
}

// the number of entries of the system Jacobian
void
SPARSITY_INFO_SYST(int* nJdata, const int* consP, int NCELLS)
{
  SPARSITY_INFO(nJdata, consP, NCELLS);
}

// the number of entries of the simplified (for preconditioning) system Jacobian
void
SPARSITY_INFO_SYST_SIMPLIFIED(int* nJdata, const int* consP)
{
  nJdata[0] = static_cast<int>(jacobian_pattern(true, *consP).col_idx.size());
}

// the sparsity pattern of the chemistry Jacobian in CSC format -- base 0
void
SPARSITY_PREPROC_CSC(int* rowVals, int* colPtrs, const int* consP, int NCELLS)
{
  write_csc(jacobian_pattern(false, *consP), rowVals, colPtrs, nullptr, NCELLS);
}

// the sparsity pattern of the chemistry Jacobian in CSR format, base 0 or 1
void
SPARSITY_PREPROC_CSR(
  int* colVals, int* rowPtrs, const int* consP, int NCELLS, int base)
{
  write_csr(jacobian_pattern(false, *consP), colVals, rowPtrs, NCELLS, base);
}

// the sparsity pattern of the system Jacobian in CSR format, base 0 or 1
void
SPARSITY_PREPROC_SYST_CSR(
  int* colVals, int* rowPtr, const int* consP, int NCELLS, int base)
{
  SPARSITY_PREPROC_CSR(colVals, rowPtr, consP, NCELLS, base);
}

// the sparsity pattern of the simplified (for precond) system Jacobian in CSC
// format -- base 0, with the dense position of each entry in indx
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(
  int* rowVals, int* colPtrs, int* indx, const int* consP)
{
  write_csc(jacobian_pattern(true, *consP), rowVals, colPtrs, indx, 1);
}

// the sparsity pattern of the simplified (for precond) system Jacobian in CSR
// format, base 0 or 1
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
  int* colVals, int* rowPtr, const int* consP, int base)
{
  write_csr(jacobian_pattern(true, *consP), colVals, rowPtr, 1, base);
}
