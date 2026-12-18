#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  6,   12,  45,  46,  60,  75,  92,  94,  103, 0,   3,   7,   66,  67,
  82,  83,  1,   2,   4,   5,   8,   9,   10,  11,  13,  14,  15,  16,
  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,
  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,
  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  61,
  62,  63,  64,  65,  68,  69,  70,  71,  72,  73,  74,  76,  77,  78,
  79,  80,  81,  84,  85,  86,  87,  88,  89,  90,  91,  93,  95,  96,
  97,  98,  99,  100, 101, 102, 104, 105, 106, 107, 108, 109, 110, 111,
  112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,
  126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
  140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
  154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166};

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
    3, 4, 4, 2, 4, 4, 2, 3, 3, 3, 4, 4, 3, 3, 3, 4, 4, 4, 3, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 3, 2, 3,
    3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4,
    4, 4, 4, 3, 4, 4, 3, 4, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 3, 4, 3, 4,
    4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4,
    5, 4, 4, 4, 4, 4, 4, 5, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3,
    3, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3};
  const int kiv[NUM_GAS_REACTIONS * 5] = {
    2,  1,  3,  0,  0, 4,  1,  2,  3,  0, 2,  3,  4,  1,  0, 1,  5,  0,  0,  0,
    4,  3,  2,  6,  0, 2,  6,  4,  3,  0, 3,  7,  0,  0,  0, 2,  3,  6,  0,  0,
    6,  1,  3,  0,  0, 3,  6,  1,  0,  0, 2,  5,  1,  3,  0, 1,  3,  2,  5,  0,
    2,  5,  8,  0,  0, 2,  8,  3,  0,  0, 8,  7,  5,  0,  0, 2,  8,  4,  5,  0,
    8,  3,  6,  5,  0, 6,  5,  8,  3,  0, 8,  7,  5,  0,  0, 8,  1,  5,  3,  0,
    5,  3,  8,  1,  0, 7,  3,  6,  8,  0, 2,  7,  6,  3,  0, 7,  3,  6,  8,  0,
    6,  8,  7,  3,  0, 7,  1,  8,  3,  0, 2,  7,  4,  8,  0, 4,  8,  2,  7,  0,
    9,  3,  10, 2,  0, 9,  4,  11, 2,  0, 11, 2,  9,  4,  0, 9,  5,  12, 2,  3,
    9,  1,  12, 2,  0, 11, 8,  13, 3,  0, 11, 5,  10, 3,  0, 11, 5,  13, 1,  0,
    13, 1,  11, 5,  0, 11, 14, 2,  0,  0, 11, 8,  15, 5,  0, 11, 1,  10, 2,  0,
    11, 3,  10, 4,  0, 11, 3,  9,  6,  0, 9,  6,  11, 3,  0, 11, 7,  15, 8,  0,
    9,  11, 16, 2,  0, 11, 2,  15, 0,  0, 11, 17, 0,  0,  0, 9,  15, 11, 0,  0,
    11, 9,  15, 0,  0, 15, 1,  11, 3,  0, 11, 3,  15, 1,  0, 15, 2,  11, 4,  0,
    11, 4,  15, 2,  0, 15, 3,  11, 6,  0, 11, 6,  15, 3,  0, 12, 8,  18, 3,  0,
    12, 5,  18, 1,  0, 18, 1,  12, 5,  0, 12, 3,  18, 2,  0, 18, 2,  12, 3,  0,
    12, 1,  18, 0,  0, 11, 19, 15, 12, 0, 2,  19, 12, 4,  0, 19, 5,  12, 8,  0,
    19, 1,  12, 3,  0, 19, 1,  18, 2,  0, 19, 12, 2,  0,  0, 12, 2,  19, 0,  0,
    19, 3,  12, 6,  0, 10, 2,  4,  19, 0, 10, 5,  19, 8,  0, 10, 3,  6,  19, 0,
    10, 8,  7,  19, 0, 10, 1,  19, 3,  0, 10, 11, 15, 19, 0, 13, 10, 2,  0,  0,
    13, 5,  10, 8,  0, 9,  18, 10, 12, 0, 11, 20, 13, 0,  0, 20, 8,  21, 5,  0,
    20, 13, 5,  0,  0, 10, 20, 21, 19, 0, 20, 11, 5,  0,  0, 11, 5,  20, 0,  0,
    21, 13, 3,  0,  0, 13, 3,  21, 0,  0, 22, 5,  23, 3,  0, 22, 1,  2,  23, 0,
    24, 5,  25, 1,  0, 24, 2,  22, 4,  0, 24, 5,  10, 19, 0, 24, 5,  22, 8,  0,
    24, 22, 2,  0,  0, 16, 1,  11, 19, 0, 16, 2,  14, 0,  0, 16, 3,  24, 6,  0,
    24, 6,  16, 3,  0, 16, 2,  24, 4,  0, 24, 4,  16, 2,  0, 16, 20, 24, 21, 0,
    16, 11, 24, 15, 0, 24, 15, 16, 11, 0, 16, 1,  25, 2,  0, 16, 22, 4,  0,  0,
    14, 11, 16, 15, 0, 14, 5,  16, 8,  0, 16, 8,  14, 5,  0, 14, 8,  17, 5,  0,
    14, 2,  17, 0,  0, 17, 2,  14, 4,  0, 14, 4,  17, 2,  0, 17, 3,  14, 6,  0,
    17, 9,  14, 11, 0, 17, 1,  14, 3,  0, 17, 11, 14, 15, 0, 23, 1,  12, 2,  0,
    23, 5,  18, 19, 0, 23, 3,  19, 0,  0, 2,  23, 9,  12, 0, 9,  12, 2,  23, 0,
    25, 5,  10, 12, 3, 26, 10, 27, 19, 0, 27, 19, 26, 10, 0, 26, 8,  28, 3,  0,
    26, 20, 28, 13, 0, 26, 8,  27, 5,  0, 26, 5,  25, 10, 0, 26, 5,  22, 10, 3,
    26, 2,  27, 0,  0, 26, 22, 11, 0,  0, 27, 24, 11, 0,  0, 24, 11, 27, 0,  0,
    27, 1,  14, 19, 0, 27, 2,  16, 11, 0, 16, 11, 27, 2,  0, 27, 2,  26, 4,  0,
    26, 4,  27, 2,  0, 27, 3,  26, 6,  0, 27, 1,  26, 3,  0, 27, 11, 26, 15, 0,
    29, 5,  27, 8,  0, 29, 27, 2,  0,  0, 27, 2,  29, 0,  0, 30, 16, 11, 0,  0,
    16, 11, 30, 0,  0, 8,  30, 31, 5,  0, 30, 5,  27, 8,  0, 30, 27, 2,  0,  0,
    27, 2,  30, 0,  0, 31, 3,  6,  30, 0, 31, 8,  7,  30, 0, 31, 2,  4,  30, 0,
    31, 3,  6,  29, 0, 31, 11, 15, 29, 0, 31, 11, 15, 30, 0, 31, 1,  29, 3,  0,
    31, 8,  7,  29, 0, 31, 1,  30, 3,  0, 31, 5,  8,  29, 0, 8,  29, 31, 5,  0,
    31, 2,  4,  29, 0, 4,  29, 31, 2,  0, 28, 24, 10, 0,  0, 32, 29, 5,  0,  0,
    29, 5,  32, 0,  0, 33, 30, 5,  0,  0, 30, 5,  33, 0,  0};
  const int nuv[NUM_GAS_REACTIONS * 5] = {
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  0, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  0, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 2, 0, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 2, 0, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 2, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -2, 1,  0, 0, 0, -1, -1, 2, 0, 0,
    -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0,
    -2, 2,  1, 0, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 0, 0, -1, 1,  1, 0, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 0, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0};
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
  amrex::Real c[34]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 34; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 167; ++id) {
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
  amrex::Real g_RT[34];
  gibbs(g_RT, T);

  amrex::Real sc_qss[1];
  comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);
}

// Returns the vector of strings of element names
void
CKSYME_STR(amrex::Vector<std::string>& ename)
{
  ename.resize(4);
  ename[0] = "N";
  ename[1] = "O";
  ename[2] = "H";
  ename[3] = "C";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(34);
  kname[0] = "N2";
  kname[1] = "O";
  kname[2] = "H";
  kname[3] = "OH";
  kname[4] = "H2";
  kname[5] = "O2";
  kname[6] = "H2O";
  kname[7] = "H2O2";
  kname[8] = "HO2";
  kname[9] = "CH2GSG";
  kname[10] = "CH2O";
  kname[11] = "CH3";
  kname[12] = "CO";
  kname[13] = "CH3O";
  kname[14] = "C2H5";
  kname[15] = "CH4";
  kname[16] = "C2H4";
  kname[17] = "C2H6";
  kname[18] = "CO2";
  kname[19] = "HCO";
  kname[20] = "CH3O2";
  kname[21] = "CH3O2H";
  kname[22] = "C2H2";
  kname[23] = "HCCO";
  kname[24] = "C2H3";
  kname[25] = "CH2CHO";
  kname[26] = "C3H5XA";
  kname[27] = "C3H6";
  kname[28] = "C3H5O";
  kname[29] = "IXC3H7";
  kname[30] = "NXC3H7";
  kname[31] = "C3H8";
  kname[32] = "IXC3H7O2";
  kname[33] = "NXC3H7O2";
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
    p.row_ptr.resize(36);
    p.col_idx.resize(NUM_PRECOND_JAC_ENTRIES);
    aJacobian_precond_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  } else {
    p.row_ptr.resize(36);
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
    for (int m = 0; m < 35; m++) {
      rowPtrs[nc * 35 + m + 1] = base + nc * nnz + p.row_ptr[m + 1];
    }
    for (int i = 0; i < nnz; i++) {
      colVals[nc * nnz + i] = base + nc * 35 + p.col_idx[i];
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
  amrex::Vector<int> col_ptr(36, 0);
  for (int i = 0; i < nnz; i++) {
    col_ptr[p.col_idx[i] + 1]++;
  }
  for (int k = 0; k < 35; k++) {
    col_ptr[k + 1] += col_ptr[k];
  }
  // the rows of each column, in order
  amrex::Vector<int> row_idx(nnz);
  amrex::Vector<int> next(col_ptr);
  for (int m = 0; m < 35; m++) {
    for (int i = p.row_ptr[m]; i < p.row_ptr[m + 1]; i++) {
      row_idx[next[p.col_idx[i]]++] = m;
    }
  }
  colPtrs[0] = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int k = 0; k < 35; k++) {
      colPtrs[nc * 35 + k + 1] = nc * nnz + col_ptr[k + 1];
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        rowVals[nc * nnz + i] = nc * 35 + row_idx[i];
      }
    }
  }
  if (dense != nullptr) {
    for (int k = 0; k < 35; k++) {
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        dense[i] = 35 * k + row_idx[i];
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
