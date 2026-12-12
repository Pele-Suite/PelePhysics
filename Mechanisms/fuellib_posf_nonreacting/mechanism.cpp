#include "mechanism.H"
#include <AMReX_Array.H>

// Returns 0-based map of reaction order
void
GET_RMAP(int* /*_rmap*/)
{
}

// Returns a count of gas species in a gas reaction, and their indices
// and stoichiometric coefficients. (Eq 50)
void
CKINU(const int i, int& nspec, int* /*ki*/, int* /*nu*/)
{
  if (i < 1) {
    // Return max num species per reaction
    nspec = 0;
  } else {
    nspec = -1;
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
  amrex::Real c[93]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 93; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);
}

// compute the progress rate for each reaction
// USES progressRate : todo switch to GPU
void
progressRateFR(
  amrex::Real* /*q_f*/,
  amrex::Real* /*q_r*/,
  amrex::Real* /*sc*/,
  amrex::Real /*T*/)
{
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
  kname.resize(93);
  kname[0] = "O2";
  kname[1] = "N2";
  kname[2] = "H2O";
  kname[3] = "CO2";
  kname[4] = "C6H5CH3";
  kname[5] = "C6H5C2H5";
  kname[6] = "C6H5C3H7";
  kname[7] = "C6H5C4H9";
  kname[8] = "C6H5C5H11";
  kname[9] = "C6H5C6H13";
  kname[10] = "C6H5C7H15";
  kname[11] = "C6H5C8H17";
  kname[12] = "C6H5C9H19";
  kname[13] = "C6H5C10H21";
  kname[14] = "NAPH";
  kname[15] = "METHYLNAPH-1";
  kname[16] = "ETHYLNAPH-1";
  kname[17] = "PROPYLNAPH-1";
  kname[18] = "BUTYLNAPH-1";
  kname[19] = "INDANE";
  kname[20] = "TETRA";
  kname[21] = "METHYLTETRA-2";
  kname[22] = "ETHYLTETRA-2";
  kname[23] = "PROPYLTETRA-2";
  kname[24] = "BUTYLTETRA-2";
  kname[25] = "PENTYLTETRA-2";
  kname[26] = "C7H16-2";
  kname[27] = "C8H18-2";
  kname[28] = "C9H20-2";
  kname[29] = "C10H22-2";
  kname[30] = "C11H24-2";
  kname[31] = "C12H26-2";
  kname[32] = "C13H28-2";
  kname[33] = "C14H30-2";
  kname[34] = "C15H32-2";
  kname[35] = "C16H34-2";
  kname[36] = "C17H36-2";
  kname[37] = "C18H38-2";
  kname[38] = "C19H40-2";
  kname[39] = "C20H42-2";
  kname[40] = "C21H44-2";
  kname[41] = "C22H46-2";
  kname[42] = "C23H48-2";
  kname[43] = "C24H50-2";
  kname[44] = "NC7H16";
  kname[45] = "NC8H18";
  kname[46] = "NC9H20";
  kname[47] = "NC10H22";
  kname[48] = "NC11H24";
  kname[49] = "NC12H26";
  kname[50] = "NC13H28";
  kname[51] = "NC14H30";
  kname[52] = "NC15H32";
  kname[53] = "NC16H34";
  kname[54] = "NC17H36";
  kname[55] = "NC18H38";
  kname[56] = "NC19H40";
  kname[57] = "NC20H42";
  kname[58] = "NC21H44";
  kname[59] = "NC22H46";
  kname[60] = "NC23H48";
  kname[61] = "C6H11CH3";
  kname[62] = "C6H11C2H5";
  kname[63] = "C6H11C3H7";
  kname[64] = "C6H11C4H9";
  kname[65] = "C6H11C5H11";
  kname[66] = "C6H11C6H13";
  kname[67] = "C6H11C7H15";
  kname[68] = "C6H11C8H17";
  kname[69] = "C6H11C9H19";
  kname[70] = "C6H11C10H21";
  kname[71] = "C6H11C11H23";
  kname[72] = "C6H11C12H25";
  kname[73] = "C6H11C13H27";
  kname[74] = "OHPEN";
  kname[75] = "HYDRIND";
  kname[76] = "DECALIN";
  kname[77] = "METHYLDECALIN-2";
  kname[78] = "ETHYLDECALIN-2";
  kname[79] = "PROPYLDECALIN-2";
  kname[80] = "BUTYLDECALIN-2";
  kname[81] = "PENTYLDECALIN-2";
  kname[82] = "HEXYLDECALIN-2";
  kname[83] = "HEPTYLDECALIN-2";
  kname[84] = "TRICYCLO-C10";
  kname[85] = "TRICYCLO-C11";
  kname[86] = "TRICYCLO-C12";
  kname[87] = "TRICYCLO-C13";
  kname[88] = "TRICYCLO-C14";
  kname[89] = "DECENE-1";
  kname[90] = "DODECENE-1";
  kname[91] = "TETRADECENE-1";
  kname[92] = "HEXADECENE-1";
}

// the chemistry Jacobian (with precond its approximation) at 1500 K and uniform
// concentrations, whose nonzeros are the sparsity pattern
namespace {
AMREX_NO_INLINE amrex::GpuArray<amrex::Real, 8836>
sparsity_jacobian(const int consP, const bool precond)
{
  amrex::GpuArray<amrex::Real, 8836> Jac = {0.0};
  amrex::GpuArray<amrex::Real, 93> conc = {0.0};
  for (int n = 0; n < 93; n++) {
    conc[n] = 1.0 / 93.000000;
  }
  if (precond) {
    aJacobian_precond(Jac.data(), conc.data(), 1500.0, consP);
  } else {
    aJacobian(Jac.data(), conc.data(), 1500.0, consP);
  }
  return Jac;
}
} // namespace

// compute the sparsity pattern of the chemistry Jacobian
void
SPARSITY_INFO(int* nJdata, const int* consP, int NCELLS)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  int nJdata_tmp = 0;
  for (int k = 0; k < 94; k++) {
    for (int l = 0; l < 94; l++) {
      if (Jac[94 * k + l] != 0.0) {
        nJdata_tmp = nJdata_tmp + 1;
      }
    }
  }

  *nJdata = NCELLS * nJdata_tmp;
}

// compute the sparsity pattern of the system Jacobian
void
SPARSITY_INFO_SYST(int* nJdata, const int* consP, int NCELLS)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  int nJdata_tmp = 0;
  for (int k = 0; k < 94; k++) {
    for (int l = 0; l < 94; l++) {
      if (k == l) {
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[94 * k + l] != 0.0) {
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
    }
  }

  *nJdata = NCELLS * nJdata_tmp;
}

// compute the sparsity pattern of the simplified (for preconditioning) system
// Jacobian
void
SPARSITY_INFO_SYST_SIMPLIFIED(int* nJdata, const int* consP)
{
  const auto Jac = sparsity_jacobian(*consP, true);

  int nJdata_tmp = 0;
  for (int k = 0; k < 94; k++) {
    for (int l = 0; l < 94; l++) {
      if (k == l) {
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[94 * k + l] != 0.0) {
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
    }
  }

  nJdata[0] = nJdata_tmp;
}

// compute the sparsity pattern of the chemistry Jacobian in CSC format -- base
// 0
void
SPARSITY_PREPROC_CSC(int* rowVals, int* colPtrs, const int* consP, int NCELLS)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  colPtrs[0] = 0;
  int nJdata_tmp = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    int offset_row = nc * 94;
    int offset_col = nc * 94;
    for (int k = 0; k < 94; k++) {
      for (int l = 0; l < 94; l++) {
        if (Jac[94 * k + l] != 0.0) {
          rowVals[nJdata_tmp] = l + offset_row;
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
      colPtrs[offset_col + (k + 1)] = nJdata_tmp;
    }
  }
}

// compute the sparsity pattern of the chemistry Jacobian in CSR format -- base
// 0
void
SPARSITY_PREPROC_CSR(
  int* colVals, int* rowPtrs, const int* consP, int NCELLS, int base)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  if (base == 1) {
    rowPtrs[0] = 1;
    int nJdata_tmp = 1;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 94;
      for (int l = 0; l < 94; l++) {
        for (int k = 0; k < 94; k++) {
          if (Jac[94 * k + l] != 0.0) {
            colVals[nJdata_tmp - 1] = k + 1 + offset;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
        rowPtrs[offset + (l + 1)] = nJdata_tmp;
      }
    }
  } else {
    rowPtrs[0] = 0;
    int nJdata_tmp = 0;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 94;
      for (int l = 0; l < 94; l++) {
        for (int k = 0; k < 94; k++) {
          if (Jac[94 * k + l] != 0.0) {
            colVals[nJdata_tmp] = k + offset;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
        rowPtrs[offset + (l + 1)] = nJdata_tmp;
      }
    }
  }
}

// compute the sparsity pattern of the system Jacobian
// CSR format BASE is user choice
void
SPARSITY_PREPROC_SYST_CSR(
  int* colVals, int* rowPtr, const int* consP, int NCELLS, int base)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  if (base == 1) {
    rowPtr[0] = 1;
    int nJdata_tmp = 1;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 94;
      for (int l = 0; l < 94; l++) {
        for (int k = 0; k < 94; k++) {
          if (k == l) {
            colVals[nJdata_tmp - 1] = l + 1 + offset;
            nJdata_tmp = nJdata_tmp + 1;
          } else {
            if (Jac[94 * k + l] != 0.0) {
              colVals[nJdata_tmp - 1] = k + 1 + offset;
              nJdata_tmp = nJdata_tmp + 1;
            }
          }
        }
        rowPtr[offset + (l + 1)] = nJdata_tmp;
      }
    }
  } else {
    rowPtr[0] = 0;
    int nJdata_tmp = 0;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 94;
      for (int l = 0; l < 94; l++) {
        for (int k = 0; k < 94; k++) {
          if (k == l) {
            colVals[nJdata_tmp] = l + offset;
            nJdata_tmp = nJdata_tmp + 1;
          } else {
            if (Jac[94 * k + l] != 0.0) {
              colVals[nJdata_tmp] = k + offset;
              nJdata_tmp = nJdata_tmp + 1;
            }
          }
        }
        rowPtr[offset + (l + 1)] = nJdata_tmp;
      }
    }
  }
}

// compute the sparsity pattern of the simplified (for precond) system Jacobian
// on CPU BASE 0
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(
  int* rowVals, int* colPtrs, int* indx, const int* consP)
{
  const auto Jac = sparsity_jacobian(*consP, true);

  colPtrs[0] = 0;
  int nJdata_tmp = 0;
  for (int k = 0; k < 94; k++) {
    for (int l = 0; l < 94; l++) {
      if (k == l) {
        rowVals[nJdata_tmp] = l;
        indx[nJdata_tmp] = 94 * k + l;
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[94 * k + l] != 0.0) {
          rowVals[nJdata_tmp] = l;
          indx[nJdata_tmp] = 94 * k + l;
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
    }
    colPtrs[k + 1] = nJdata_tmp;
  }
}

// compute the sparsity pattern of the simplified (for precond) system Jacobian
// CSR format BASE is under choice
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
  int* colVals, int* rowPtr, const int* consP, int base)
{
  const auto Jac = sparsity_jacobian(*consP, true);

  if (base == 1) {
    rowPtr[0] = 1;
    int nJdata_tmp = 1;
    for (int l = 0; l < 94; l++) {
      for (int k = 0; k < 94; k++) {
        if (k == l) {
          colVals[nJdata_tmp - 1] = l + 1;
          nJdata_tmp = nJdata_tmp + 1;
        } else {
          if (Jac[94 * k + l] != 0.0) {
            colVals[nJdata_tmp - 1] = k + 1;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
      }
      rowPtr[l + 1] = nJdata_tmp;
    }
  } else {
    rowPtr[0] = 0;
    int nJdata_tmp = 0;
    for (int l = 0; l < 94; l++) {
      for (int k = 0; k < 94; k++) {
        if (k == l) {
          colVals[nJdata_tmp] = l;
          nJdata_tmp = nJdata_tmp + 1;
        } else {
          if (Jac[94 * k + l] != 0.0) {
            colVals[nJdata_tmp] = k;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
      }
      rowPtr[l + 1] = nJdata_tmp;
    }
  }
}
