#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  11, 13, 26, 4,  5,  6,  7,  8,  9,  10, 35, 36, 0,  1,  2,  3,  12, 14, 15,
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 37};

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
  const int ns[NUM_GAS_REACTIONS] = {4, 4, 4, 3, 2, 2, 2, 2, 3, 3, 2, 3, 4,
                                     2, 4, 3, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4,
                                     3, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4};
  const int kiv[NUM_GAS_REACTIONS * 4] = {
    1,  11, 5,  6,  0,  5,  1,  6,  0,  6,  1, 9,  6,  9,  5,  0,  1,  0,  0,
    0,  1,  0,  0,  0,  1,  0,  0,  0,  1,  0, 0,  0,  1,  6,  9,  0,  1,  5,
    6,  0,  5,  11, 0,  0,  1,  11, 8,  0,  0, 11, 1,  8,  6,  12, 0,  0,  1,
    8,  9,  5,  1,  8,  6,  0,  8,  5,  11, 6, 8,  6,  9,  11, 8,  6,  9,  11,
    8,  12, 11, 0,  8,  12, 11, 0,  1,  12, 0, 8,  1,  12, 9,  6,  12, 5,  8,
    6,  12, 6,  9,  8,  12, 6,  9,  8,  10, 5, 13, 0,  10, 6,  13, 1,  10, 6,
    13, 1,  10, 11, 13, 5,  10, 8,  13, 6,  1, 7,  10, 0,  7,  5,  10, 6,  7,
    5,  13, 1,  7,  6,  10, 9,  7,  10, 1,  0, 7,  10, 1,  0,  7,  11, 10, 8};
  const int nuv[NUM_GAS_REACTIONS * 4] = {
    -1, -1, 1,  1,  -1, -1, 1,  1,  -1, -1, 1,  1,  -2, 1,  1,  0,  -2, 1,  0,
    0,  -2, 1,  0,  0,  -2, 1,  0,  0,  -2, 1,  0,  0,  -1, -1, 1,  0,  -1, -1,
    1,  0,  -2, 1,  0,  0,  -1, -1, 1,  0,  -1, -1, 1,  1,  -2, 1,  0,  0,  -1,
    -1, 1,  1,  -1, -1, 2,  0,  -1, -1, 1,  1,  -1, -1, 1,  1,  -1, -1, 1,  1,
    -2, 1,  1,  0,  -2, 1,  1,  0,  -1, -1, 1,  1,  -1, -1, 1,  1,  -1, -1, 1,
    1,  -1, -1, 1,  1,  -1, -1, 1,  1,  -1, -1, 1,  0,  -1, -1, 1,  1,  -1, -1,
    1,  1,  -1, -1, 1,  1,  -1, -1, 1,  1,  -1, -1, 1,  1,  -1, -1, 1,  1,  -1,
    -1, 1,  1,  -1, -1, 1,  1,  -1, 1,  1,  0,  -1, 1,  1,  0,  -1, -1, 1,  1};
  if (i < 1) {
    // Return max num species per reaction
    nspec = 4;
  } else {
    if (i > NUM_GAS_REACTIONS) {
      nspec = -1;
    } else {
      nspec = ns[i - 1];
      for (int j = 0; j < nspec; ++j) {
        ki[j] = kiv[(i - 1) * 4 + j] + 1;
        nu[j] = nuv[(i - 1) * 4 + j];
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
  amrex::Real c[14]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 14; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 38; ++id) {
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
  amrex::Real g_RT[14];
  gibbs(g_RT, T);

  amrex::Real sc_qss[1];
  comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);
}

// Returns the vector of strings of element names
void
CKSYME_STR(amrex::Vector<std::string>& ename)
{
  ename.resize(6);
  ename[0] = "O";
  ename[1] = "H";
  ename[2] = "C";
  ename[3] = "N";
  ename[4] = "Ar";
  ename[5] = "He";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(14);
  kname[0] = "H2";
  kname[1] = "H";
  kname[2] = "AR";
  kname[3] = "N2";
  kname[4] = "HE";
  kname[5] = "O";
  kname[6] = "OH";
  kname[7] = "HCO";
  kname[8] = "HO2";
  kname[9] = "H2O";
  kname[10] = "CO";
  kname[11] = "O2";
  kname[12] = "H2O2";
  kname[13] = "CO2";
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
    p.row_ptr.resize(16);
    p.col_idx.resize(NUM_PRECOND_JAC_ENTRIES);
    aJacobian_precond_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  } else {
    p.row_ptr.resize(16);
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
    for (int m = 0; m < 15; m++) {
      rowPtrs[nc * 15 + m + 1] = base + nc * nnz + p.row_ptr[m + 1];
    }
    for (int i = 0; i < nnz; i++) {
      colVals[nc * nnz + i] = base + nc * 15 + p.col_idx[i];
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
  amrex::Vector<int> col_ptr(16, 0);
  for (int i = 0; i < nnz; i++) {
    col_ptr[p.col_idx[i] + 1]++;
  }
  for (int k = 0; k < 15; k++) {
    col_ptr[k + 1] += col_ptr[k];
  }
  // the rows of each column, in order
  amrex::Vector<int> row_idx(nnz);
  amrex::Vector<int> next(col_ptr);
  for (int m = 0; m < 15; m++) {
    for (int i = p.row_ptr[m]; i < p.row_ptr[m + 1]; i++) {
      row_idx[next[p.col_idx[i]]++] = m;
    }
  }
  colPtrs[0] = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int k = 0; k < 15; k++) {
      colPtrs[nc * 15 + k + 1] = nc * nnz + col_ptr[k + 1];
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        rowVals[nc * nnz + i] = nc * 15 + row_idx[i];
      }
    }
  }
  if (dense != nullptr) {
    for (int k = 0; k < 15; k++) {
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        dense[i] = 15 * k + row_idx[i];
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
