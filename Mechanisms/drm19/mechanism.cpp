#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  29, 30, 32, 34, 37, 38, 40, 74, 0,  7,  16, 17, 18, 19, 20, 22, 23,
  24, 25, 26, 79, 80, 1,  2,  3,  4,  5,  6,  8,  9,  10, 11, 12, 13,
  14, 15, 21, 27, 28, 31, 33, 35, 36, 39, 41, 42, 43, 44, 45, 46, 47,
  48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
  65, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 81, 82, 83};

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
    3, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3,
    4, 2, 2, 2, 2, 3, 4, 3, 3, 3, 4, 3, 4, 3, 4, 4, 3, 3, 4, 3, 4,
    3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4,
    5, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 2, 3, 4, 4, 4, 3, 3, 4, 4, 4};
  const int kiv[NUM_GAS_REACTIONS * 5] = {
    1,  2,  4,  0,  0, 0,  2,  1,  4,  0, 6,  2,  3,  4,  0, 7,  2,  1,  13, 0,
    8,  2,  1,  13, 0, 9,  2,  14, 1,  0, 10, 2,  9,  4,  0, 11, 2,  12, 0,  0,
    13, 2,  11, 4,  0, 13, 2,  12, 1,  0, 14, 2,  13, 4,  0, 16, 2,  9,  13, 0,
    17, 2,  14, 9,  0, 18, 2,  17, 4,  0, 11, 3,  12, 2,  0, 14, 3,  13, 6,  0,
    1,  3,  6,  0,  0, 1,  3,  6,  0,  0, 1,  3,  6,  0,  0, 1,  3,  6,  0,  0,
    1,  3,  6,  0,  0, 1,  3,  2,  4,  0, 1,  0,  0,  0,  0, 1,  0,  0,  0,  0,
    1,  0,  0,  0,  0, 1,  0,  0,  0,  0, 1,  4,  5,  0,  0, 1,  6,  0,  3,  0,
    1,  6,  4,  0,  0, 7,  1,  9,  0,  0, 9,  1,  10, 0,  0, 10, 1,  9,  0,  0,
    1,  13, 14, 0,  0, 1,  13, 11, 0,  0, 14, 1,  15, 0,  0, 14, 1,  0,  13, 0,
    15, 1,  9,  4,  0, 16, 1,  17, 0,  0, 17, 1,  18, 0,  0, 18, 1,  17, 0,  0,
    11, 0,  14, 0,  0, 0,  4,  1,  5,  0, 4,  5,  2,  0,  0, 6,  4,  5,  3,  0,
    7,  4,  14, 1,  0, 8,  4,  14, 1,  0, 9,  4,  7,  5,  0, 9,  4,  8,  5,  0,
    10, 4,  9,  5,  0, 11, 4,  12, 1,  0, 13, 4,  11, 5,  0, 14, 4,  5,  13, 0,
    18, 4,  17, 5,  0, 7,  6,  14, 4,  0, 9,  6,  10, 3,  0, 9,  6,  15, 4,  0,
    11, 6,  12, 4,  0, 7,  3,  13, 4,  0, 7,  0,  9,  1,  0, 7,  9,  16, 1,  0,
    7,  10, 9,  0,  0, 8,  19, 7,  19, 0, 20, 8,  20, 7,  0, 8,  3,  11, 1,  4,
    8,  3,  11, 5,  0, 8,  0,  9,  1,  0, 8,  5,  7,  5,  0, 8,  9,  16, 1,  0,
    8,  10, 9,  0,  0, 8,  11, 7,  11, 0, 8,  12, 7,  12, 0, 8,  12, 14, 11, 0,
    9,  3,  15, 2,  0, 9,  3,  14, 4,  0, 9,  18, 0,  0,  0, 9,  17, 1,  0,  0,
    9,  13, 10, 11, 0, 14, 9,  10, 13, 0, 18, 9,  17, 10, 0, 13, 11, 1,  0,  0,
    13, 11, 1,  0,  0, 13, 3,  11, 6,  0, 15, 3,  14, 6,  0, 17, 3,  16, 6,  0};
  const int nuv[NUM_GAS_REACTIONS * 5] = {
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -2, 1,  0, 0, 0, -2, 1,  0, 0, 0,
    -2, 1,  0, 0, 0, -2, 1,  0, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  0, 0, 0, -2, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0};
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
  amrex::Real c[21]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 21; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 84; ++id) {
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
  amrex::Real g_RT[21];
  gibbs(g_RT, T);

  amrex::Real sc_qss[1];
  comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);
}

// Returns the vector of strings of element names
void
CKSYME_STR(amrex::Vector<std::string>& ename)
{
  ename.resize(5);
  ename[0] = "O";
  ename[1] = "H";
  ename[2] = "C";
  ename[3] = "N";
  ename[4] = "Ar";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(21);
  kname[0] = "H2";
  kname[1] = "H";
  kname[2] = "O";
  kname[3] = "O2";
  kname[4] = "OH";
  kname[5] = "H2O";
  kname[6] = "HO2";
  kname[7] = "CH2";
  kname[8] = "CH2(S)";
  kname[9] = "CH3";
  kname[10] = "CH4";
  kname[11] = "CO";
  kname[12] = "CO2";
  kname[13] = "HCO";
  kname[14] = "CH2O";
  kname[15] = "CH3O";
  kname[16] = "C2H4";
  kname[17] = "C2H5";
  kname[18] = "C2H6";
  kname[19] = "N2";
  kname[20] = "AR";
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
    p.row_ptr.resize(23);
    p.col_idx.resize(NUM_PRECOND_JAC_ENTRIES);
    aJacobian_precond_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  } else {
    p.row_ptr.resize(23);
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
    for (int m = 0; m < 22; m++) {
      rowPtrs[nc * 22 + m + 1] = base + nc * nnz + p.row_ptr[m + 1];
    }
    for (int i = 0; i < nnz; i++) {
      colVals[nc * nnz + i] = base + nc * 22 + p.col_idx[i];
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
  amrex::Vector<int> col_ptr(23, 0);
  for (int i = 0; i < nnz; i++) {
    col_ptr[p.col_idx[i] + 1]++;
  }
  for (int k = 0; k < 22; k++) {
    col_ptr[k + 1] += col_ptr[k];
  }
  // the rows of each column, in order
  amrex::Vector<int> row_idx(nnz);
  amrex::Vector<int> next(col_ptr);
  for (int m = 0; m < 22; m++) {
    for (int i = p.row_ptr[m]; i < p.row_ptr[m + 1]; i++) {
      row_idx[next[p.col_idx[i]]++] = m;
    }
  }
  colPtrs[0] = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int k = 0; k < 22; k++) {
      colPtrs[nc * 22 + k + 1] = nc * nnz + col_ptr[k + 1];
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        rowVals[nc * nnz + i] = nc * 22 + row_idx[i];
      }
    }
  }
  if (dense != nullptr) {
    for (int k = 0; k < 22; k++) {
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        dense[i] = 22 * k + row_idx[i];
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
