#ifndef MECHANISM_H
#define MECHANISM_H

#include <AMReX.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <cmath>
#include <string>

/* Elements
0  O
1  N
2  E
*/

// Species
#define O2_ID 0
#define N2_ID 1
#define E_ID 2
#define On_ID 3
#define O2n_ID 4

#define NUM_GAS_ELEMENTS 3  // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 5   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 0 // Reactions in the homogeneous phase

#define SITE_DENSITY 0.000000E+00 // mol/cm^2

#define NUM_SURFACE_ELEMENTS 0  // Additional elements in heterogeneous phase
#define NUM_SURFACE_SPECIES 0   // Species in the heterogeneous phase
#define NUM_SURFACE_REACTIONS 0 // Reactions in the heterogeneous phase

#define NUM_ELEMENTS (NUM_GAS_ELEMENTS + NUM_SURFACE_ELEMENTS)
#define NUM_SPECIES (NUM_GAS_SPECIES + NUM_SURFACE_SPECIES)
#define NUM_REACTIONS (NUM_GAS_REACTIONS + NUM_SURFACE_REACTIONS)

#define NUM_IONS 3

#define NUM_FIT 4

//  ALWAYS on CPU stuff -- can have different def depending on if we are CPU or
//  GPU based. Defined in mechanism.cpp MISC
void CKSYME_STR(amrex::Vector<std::string>& ename);
void CKSYMS_STR(amrex::Vector<std::string>& kname);
void GET_RMAP(int* _rmap);
void CKINU(const int i, int& nspec, int* ki, int* nu);
void CKKFKR(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real* x,
  amrex::Real* q_f,
  amrex::Real* q_r);
void progressRateFR(
  amrex::Real* q_f, amrex::Real* q_r, amrex::Real* sc, amrex::Real T);
//  SPARSE INFORMATION
void SPARSITY_INFO(int* nJdata, const int* consP, int NCELLS);
void SPARSITY_INFO_SYST(int* nJdata, const int* consP, int NCELLS);
void SPARSITY_INFO_SYST_SIMPLIFIED(int* nJdata, const int* consP);
void
SPARSITY_PREPROC_CSC(int* rowVals, int* colPtrs, const int* consP, int NCELLS);
void SPARSITY_PREPROC_CSR(
  int* colVals, int* rowPtrs, const int* consP, int NCELLS, int base);
void SPARSITY_PREPROC_SYST_CSR(
  int* colVals, int* rowPtrs, const int* consP, int NCELLS, int base);
void SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(
  int* rowVals, int* colPtrs, int* indx, const int* consP);
void SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
  int* colVals, int* rowPtr, const int* consP, int base);

// A few mechanism parameters
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKINDX(int& mm, int& kk, int& ii, int& nfit)
{
  mm = 3;
  kk = 5;
  ii = 0;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 15.999000; // O
  awt[1] = 14.007000; // N
  awt[2] = 0.000549;  // E
}

// get atomic weight for all elements
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKAWT(amrex::Real* awt)
{
  atomicWeight(awt);
}

// Returns the elemental composition
// of the speciesi (mdim is num of elements)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKNCF(int* ncf)
{
  int kd = 3;
  // Zero ncf
  for (int id = 0; id < kd * 5; ++id) {
    ncf[id] = 0;
  }

  // O2
  ncf[0 * kd + 0] = 2; // O

  // N2
  ncf[1 * kd + 1] = 2; // N

  // E
  ncf[2 * kd + 2] = 1; // E

  // On
  ncf[3 * kd + 2] = 1; // E
  ncf[3 * kd + 0] = 1; // O

  // O2n
  ncf[4 * kd + 2] = 1; // E
  ncf[4 * kd + 0] = 2; // O
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[5] = {
  3.1251953247077940e-02, // O2
  3.5696437495537948e-02, // N2
  1.8228884868472639e+03, // E
  6.2501763409483366e-02, // On
  3.1251417466724607e-02, // O2n
};
#endif
const amrex::Real h_global_imw[5] = {
  3.1251953247077940e-02, // O2
  3.5696437495537948e-02, // N2
  1.8228884868472639e+03, // E
  6.2501763409483366e-02, // On
  3.1251417466724607e-02, // O2n
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[5] = {
  3.1998000000000001e+01, // O2
  2.8013999999999999e+01, // N2
  5.4857990887282834e-04, // E
  1.5999548579908874e+01, // On
  3.1998548579908874e+01, // O2n
};
#endif
const amrex::Real h_global_mw[5] = {
  3.1998000000000001e+01, // O2
  2.8013999999999999e+01, // N2
  5.4857990887282834e-04, // E
  1.5999548579908874e+01, // On
  3.1998548579908874e+01, // O2n
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 3.1251953247077940e-02; // O2
  imw_new[1] = 3.5696437495537948e-02; // N2
  imw_new[2] = 1.8228884868472639e+03; // E
  imw_new[3] = 6.2501763409483366e-02; // On
  imw_new[4] = 3.1251417466724607e-02; // O2n
}

//  inverse molecular weight
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
imw(const int n)
{
#if AMREX_DEVICE_COMPILE
  return global_imw[n];
#else
  return h_global_imw[n];
#endif
}
//  molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_mw(amrex::Real* mw_new)
{
  mw_new[0] = 3.1998000000000001e+01; // O2
  mw_new[1] = 2.8013999999999999e+01; // N2
  mw_new[2] = 5.4857990887282834e-04; // E
  mw_new[3] = 1.5999548579908874e+01; // On
  mw_new[4] = 3.1998548579908874e+01; // O2n
}

//  molecular weight
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
mw(const int n)
{
#if AMREX_DEVICE_COMPILE
  return global_mw[n];
#else
  return h_global_mw[n];
#endif
}

//  Returns R, Rc, Patm
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKRP(amrex::Real& ru, amrex::Real& ruc, amrex::Real& pa)
{
  ru = 8.31446261815324e+07;
  ruc = 1.98720425864083161116;
  pa = 1.01325e+06;
}

// compute Cp/R - Shift at the given temperature
template <int Shift>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
cp_R_minus(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  // species 2: E
  species[2] = +(+2.500000000000000e+00 - Shift);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    species[0] =
      +(+3.212936400000000e+00 - Shift) +
      T * (1.127486350000000e-03 +
           T * (-5.756150470000000e-07 +
                T * (1.313877230000000e-09 + T * (-8.768553920000000e-13))));
    // species 1: N2
    species[1] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240000000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))));
    // species 3: On
    species[3] =
      +(+2.908059210000000e+00 - Shift) +
      T * (-1.698049070000000e-03 +
           T * (2.980699550000000e-06 +
                T * (-2.438351270000000e-09 + T * (7.612293110000000e-13))));
    // species 4: O2n
    species[4] =
      +(+3.664425220000000e+00 - Shift) +
      T * (-9.287411380000000e-04 +
           T * (6.454770820000000e-06 +
                T * (-7.747033800000001e-09 + T * (2.933326620000000e-12))));
  } else {
    // species 0: O2
    species[0] =
      +(+3.697578190000000e+00 - Shift) +
      T * (6.135196890000000e-04 +
           T * (-1.258841990000000e-07 +
                T * (1.775281480000000e-11 + T * (-1.136435310000000e-15))));
    // species 1: N2
    species[1] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487977000000000e-03 +
           T * (-5.684761000000000e-07 +
                T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))));
    // species 3: On
    species[3] =
      +(+2.544748690000000e+00 - Shift) +
      T * (-4.666955130000000e-05 +
           T * (1.849123570000000e-08 +
                T * (-3.181592230000000e-12 + T * (1.989629560000000e-16))));
    // species 4: O2n
    species[4] =
      +(+3.956662940000000e+00 - Shift) +
      T * (5.981418230000000e-04 +
           T * (-2.121339050000000e-07 +
                T * (3.632675810000000e-11 + T * (-2.249892280000000e-15))));
  }
}

// compute Cp/R at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
cp_R(amrex::Real* species, const amrex::Real T)
{
  cp_R_minus<0>(species, T);
}

// compute Cv/R at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
cv_R(amrex::Real* species, const amrex::Real T)
{
  cp_R_minus<1>(species, T);
}

// compute the g/(RT) - Shift at the given temperature
template <int Shift>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
gibbs_minus(amrex::Real* species, const amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;
  const amrex::Real logT = log(T);

  // species with no change across T
  // species 2: E
  species[2] = -7.453750000000000e+02 * invT +
               (+1.422081220000000e+01 - Shift) - 2.500000000000000e+00 * logT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    species[0] =
      -1.005249020000000e+03 * invT + (-2.821801190000000e+00 - Shift) -
      3.212936400000000e+00 * logT +
      T * (-5.637431750000000e-04 +
           T * (9.593584116666666e-08 +
                T * (-1.094897691666667e-10 + T * (4.384276960000000e-14))));
    // species 1: N2
    species[1] =
      -1.020900000000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041200000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427500000000e-13))));
    // species 3: On
    species[3] =
      +1.143577170000000e+04 * invT + (+1.046682399999996e-01 - Shift) -
      2.908059210000000e+00 * logT +
      T * (8.490245350000000e-04 +
           T * (-4.967832583333333e-07 +
                T * (2.031959391666667e-10 + T * (-3.806146555000000e-14))));
    // species 4: O2n
    species[4] =
      -6.870769830000000e+03 * invT + (-6.869815900000003e-01 - Shift) -
      3.664425220000000e+00 * logT +
      T * (4.643705690000000e-04 +
           T * (-1.075795136666667e-06 +
                T * (6.455861500000001e-10 + T * (-1.466663310000000e-13))));
  } else {
    // species 0: O2
    species[0] =
      -1.233930180000000e+03 * invT + (+5.084126000000002e-01 - Shift) -
      3.697578190000000e+00 * logT +
      T * (-3.067598445000000e-04 +
           T * (2.098069983333333e-08 +
                T * (-1.479401233333333e-12 + T * (5.682176550000000e-17))));
    // species 1: N2
    species[1] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439885000000000e-04 +
           T * (9.474601666666666e-08 +
                T * (-8.414199999999999e-12 + T * (3.376675500000000e-16))));
    // species 3: On
    species[3] =
      +1.150420890000000e+04 * invT + (-1.976561460000000e+00 - Shift) -
      2.544748690000000e+00 * logT +
      T * (2.333477565000000e-05 +
           T * (-3.081872616666667e-09 +
                T * (2.651326858333333e-13 + T * (-9.948147799999999e-18))));
    // species 4: O2n
    species[4] =
      -7.062872290000000e+03 * invT + (+1.677952770000000e+00 - Shift) -
      3.956662940000000e+00 * logT +
      T * (-2.990709115000000e-04 +
           T * (3.535565083333334e-08 +
                T * (-3.027229841666666e-12 + T * (1.124946140000000e-16))));
  }
}

// compute the g/(RT) at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
gibbs(amrex::Real* species, const amrex::Real T)
{
  gibbs_minus<0>(species, T);
}

// compute the a/(RT) at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
helmholtz(amrex::Real* species, const amrex::Real T)
{
  gibbs_minus<1>(species, T);
}

// compute the h/(RT) - Shift at the given temperature (Eq 20)
template <int Shift>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
speciesEnthalpy_minus(amrex::Real* species, const amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;

  // species with no change across T
  // species 2: E
  species[2] = +(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    species[0] =
      +(+3.212936400000000e+00 - Shift) - 1.005249020000000e+03 * invT +
      T * (5.637431750000000e-04 +
           T * (-1.918716823333333e-07 +
                T * (3.284693075000000e-10 + T * (-1.753710784000000e-13))));
    // species 1: N2
    species[1] =
      +(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
      T * (7.041200000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))));
    // species 3: On
    species[3] =
      +(+2.908059210000000e+00 - Shift) + 1.143577170000000e+04 * invT +
      T * (-8.490245350000000e-04 +
           T * (9.935665166666666e-07 +
                T * (-6.095878175000000e-10 + T * (1.522458622000000e-13))));
    // species 4: O2n
    species[4] =
      +(+3.664425220000000e+00 - Shift) - 6.870769830000000e+03 * invT +
      T * (-4.643705690000000e-04 +
           T * (2.151590273333333e-06 +
                T * (-1.936758450000000e-09 + T * (5.866653239999999e-13))));
  } else {
    // species 0: O2
    species[0] =
      +(+3.697578190000000e+00 - Shift) - 1.233930180000000e+03 * invT +
      T * (3.067598445000000e-04 +
           T * (-4.196139966666666e-08 +
                T * (4.438203700000000e-12 + T * (-2.272870620000000e-16))));
    // species 1: N2
    species[1] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439885000000000e-04 +
           T * (-1.894920333333333e-07 +
                T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))));
    // species 3: On
    species[3] =
      +(+2.544748690000000e+00 - Shift) + 1.150420890000000e+04 * invT +
      T * (-2.333477565000000e-05 +
           T * (6.163745233333334e-09 +
                T * (-7.953980575000000e-13 + T * (3.979259120000000e-17))));
    // species 4: O2n
    species[4] =
      +(+3.956662940000000e+00 - Shift) - 7.062872290000000e+03 * invT +
      T * (2.990709115000000e-04 +
           T * (-7.071130166666667e-08 +
                T * (9.081689525000000e-12 + T * (-4.499784560000000e-16))));
  }
}

// compute the h/(RT) at the given temperature (Eq 20)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
speciesEnthalpy(amrex::Real* species, const amrex::Real T)
{
  speciesEnthalpy_minus<0>(species, T);
}

// compute the e/(RT) at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
speciesInternalEnergy(amrex::Real* species, const amrex::Real T)
{
  speciesEnthalpy_minus<1>(species, T);
}

// compute the S/R at the given temperature (Eq 21)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
speciesEntropy(amrex::Real* species, const amrex::Real T)
{
  const amrex::Real logT = log(T);

  // species with no change across T
  // species 2: E
  species[2] = +2.500000000000000e+00 * logT - 1.172081220000000e+01;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    species[0] =
      +3.212936400000000e+00 * logT + 6.034737590000000e+00 +
      T * (1.127486350000000e-03 +
           T * (-2.878075235000000e-07 +
                T * (4.379590766666667e-10 + T * (-2.192138480000000e-13))));
    // species 1: N2
    species[1] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240000000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112137500000000e-13))));
    // species 3: On
    species[3] =
      +2.908059210000000e+00 * logT + 2.803390970000000e+00 +
      T * (-1.698049070000000e-03 +
           T * (1.490349775000000e-06 +
                T * (-8.127837566666667e-10 + T * (1.903073277500000e-13))));
    // species 4: O2n
    species[4] =
      +3.664425220000000e+00 * logT + 4.351406810000000e+00 +
      T * (-9.287411380000000e-04 +
           T * (3.227385410000000e-06 +
                T * (-2.582344600000000e-09 + T * (7.333316550000000e-13))));
  } else {
    // species 0: O2
    species[0] =
      +3.697578190000000e+00 * logT + 3.189165590000000e+00 +
      T * (6.135196890000000e-04 +
           T * (-6.294209950000000e-08 +
                T * (5.917604933333334e-12 + T * (-2.841088275000000e-16))));
    // species 1: N2
    species[1] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487977000000000e-03 +
           T * (-2.842380500000000e-07 +
                T * (3.365680000000000e-11 + T * (-1.688337750000000e-15))));
    // species 3: On
    species[3] =
      +2.544748690000000e+00 * logT + 4.521310150000000e+00 +
      T * (-4.666955130000000e-05 +
           T * (9.245617850000000e-09 +
                T * (-1.060530743333333e-12 + T * (4.974073900000000e-17))));
    // species 4: O2n
    species[4] =
      +3.956662940000000e+00 * logT + 2.278710170000000e+00 +
      T * (5.981418230000000e-04 +
           T * (-1.060669525000000e-07 +
                T * (1.210891936666667e-11 + T * (-5.624730700000000e-16))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  // species 2: E
  species[2] = 0.0;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    species[0] =
      +1.127486350000000e-03 +
      T * (-1.151230094000000e-06 +
           T * (3.941631690000000e-09 + T * (-3.507421568000000e-12)));
    // species 1: N2
    species[1] =
      +1.408240000000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779420000000000e-12)));
    // species 3: On
    species[3] =
      -1.698049070000000e-03 +
      T * (5.961399100000000e-06 +
           T * (-7.315053810000000e-09 + T * (3.044917244000000e-12)));
    // species 4: O2n
    species[4] =
      -9.287411380000000e-04 +
      T * (1.290954164000000e-05 +
           T * (-2.324110140000000e-08 + T * (1.173330648000000e-11)));
  } else {
    // species 0: O2
    species[0] =
      +6.135196890000000e-04 +
      T * (-2.517683980000000e-07 +
           T * (5.325844440000000e-11 + T * (-4.545741240000000e-15)));
    // species 1: N2
    species[1] =
      +1.487977000000000e-03 +
      T * (-1.136952200000000e-06 +
           T * (3.029112000000000e-10 + T * (-2.701340400000000e-14)));
    // species 3: On
    species[3] =
      -4.666955130000000e-05 +
      T * (3.698247140000000e-08 +
           T * (-9.544776690000000e-12 + T * (7.958518240000000e-16)));
    // species 4: O2n
    species[4] =
      +5.981418230000000e-04 +
      T * (-4.242678100000000e-07 +
           T * (1.089802743000000e-10 + T * (-8.999569120000000e-15)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[5]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 5; ++id) {
    result += x[id] * cpor[id];
  }

  cpbl = result * 8.31446261815324e+07;
}

// the mean specific heat at CP, minus Shift times R/W (Eq. 34)
template <int Shift>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBS_minus(const amrex::Real T, const amrex::Real y[], amrex::Real& cpbs)
{
  amrex::Real result = 0.0;

  // species with no change across T
  // species 2: E
  result += y[2] * (+(+2.500000000000000e+00 - Shift)) * 1822.8884868472639482;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    result +=
      y[0] *
      (+(+3.212936400000000e+00 - Shift) +
       T * (1.127486350000000e-03 +
            T * (-5.756150470000000e-07 +
                 T * (1.313877230000000e-09 + T * (-8.768553920000000e-13))))) *
      0.0312519532470779;
    // species 1: N2
    result +=
      y[1] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
    // species 3: On
    result +=
      y[3] *
      (+(+2.908059210000000e+00 - Shift) +
       T * (-1.698049070000000e-03 +
            T * (2.980699550000000e-06 +
                 T * (-2.438351270000000e-09 + T * (7.612293110000000e-13))))) *
      0.0625017634094834;
    // species 4: O2n
    result +=
      y[4] *
      (+(+3.664425220000000e+00 - Shift) +
       T * (-9.287411380000000e-04 +
            T * (6.454770820000000e-06 +
                 T * (-7.747033800000001e-09 + T * (2.933326620000000e-12))))) *
      0.0312514174667246;
  } else {
    // species 0: O2
    result +=
      y[0] *
      (+(+3.697578190000000e+00 - Shift) +
       T * (6.135196890000000e-04 +
            T * (-1.258841990000000e-07 +
                 T * (1.775281480000000e-11 + T * (-1.136435310000000e-15))))) *
      0.0312519532470779;
    // species 1: N2
    result +=
      y[1] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 3: On
    result +=
      y[3] *
      (+(+2.544748690000000e+00 - Shift) +
       T * (-4.666955130000000e-05 +
            T * (1.849123570000000e-08 +
                 T * (-3.181592230000000e-12 + T * (1.989629560000000e-16))))) *
      0.0625017634094834;
    // species 4: O2n
    result +=
      y[4] *
      (+(+3.956662940000000e+00 - Shift) +
       T * (5.981418230000000e-04 +
            T * (-2.121339050000000e-07 +
                 T * (3.632675810000000e-11 + T * (-2.249892280000000e-15))))) *
      0.0312514174667246;
  }

  cpbs = result * 8.31446261815324e+07;
}

// Returns the mean specific heat at CP (Eq. 34)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBS(const amrex::Real T, const amrex::Real y[], amrex::Real& cpbs)
{
  CKCPBS_minus<0>(T, y, cpbs);
}

// Returns the mean specific heat at CV (Eq. 35)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cvbl)
{
  amrex::Real result = 0;
  amrex::Real cvor[5]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 5; ++id) {
    result += x[id] * cvor[id];
  }

  cvbl = result * 8.31446261815324e+07;
}

// Returns the mean specific heat at CV (Eq. 36)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVBS(const amrex::Real T, const amrex::Real y[], amrex::Real& cvbs)
{
  CKCPBS_minus<1>(T, y, cvbs);
}

// Returns the mean enthalpy of the mixture in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHBML(const amrex::Real T, const amrex::Real x[], amrex::Real& hbml)
{
  amrex::Real result = 0;
  amrex::Real hml[5];                        //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 5; ++id) {
    result += x[id] * hml[id];
  }

  hbml = result * RT;
}

// mean enthalpy of mixture in mass units, minus Shift times RT/W
template <int Shift>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHBMS_minus(const amrex::Real T, const amrex::Real y[], amrex::Real& hbms)
{
  amrex::Real result = 0.0;
  const amrex::Real invT = 1.0 / T;

  // species with no change across T
  // species 2: E
  result += y[2] *
            (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
            1822.8884868472639482;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    result +=
      y[0] *
      (+(+3.212936400000000e+00 - Shift) - 1.005249020000000e+03 * invT +
       T * (5.637431750000000e-04 +
            T * (-1.918716823333333e-07 +
                 T * (3.284693075000000e-10 + T * (-1.753710784000000e-13))))) *
      0.0312519532470779;
    // species 1: N2
    result +=
      y[1] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
    // species 3: On
    result +=
      y[3] *
      (+(+2.908059210000000e+00 - Shift) + 1.143577170000000e+04 * invT +
       T * (-8.490245350000000e-04 +
            T * (9.935665166666666e-07 +
                 T * (-6.095878175000000e-10 + T * (1.522458622000000e-13))))) *
      0.0625017634094834;
    // species 4: O2n
    result +=
      y[4] *
      (+(+3.664425220000000e+00 - Shift) - 6.870769830000000e+03 * invT +
       T * (-4.643705690000000e-04 +
            T * (2.151590273333333e-06 +
                 T * (-1.936758450000000e-09 + T * (5.866653239999999e-13))))) *
      0.0312514174667246;
  } else {
    // species 0: O2
    result +=
      y[0] *
      (+(+3.697578190000000e+00 - Shift) - 1.233930180000000e+03 * invT +
       T * (3.067598445000000e-04 +
            T * (-4.196139966666666e-08 +
                 T * (4.438203700000000e-12 + T * (-2.272870620000000e-16))))) *
      0.0312519532470779;
    // species 1: N2
    result +=
      y[1] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    // species 3: On
    result +=
      y[3] *
      (+(+2.544748690000000e+00 - Shift) + 1.150420890000000e+04 * invT +
       T * (-2.333477565000000e-05 +
            T * (6.163745233333334e-09 +
                 T * (-7.953980575000000e-13 + T * (3.979259120000000e-17))))) *
      0.0625017634094834;
    // species 4: O2n
    result +=
      y[4] *
      (+(+3.956662940000000e+00 - Shift) - 7.062872290000000e+03 * invT +
       T * (2.990709115000000e-04 +
            T * (-7.071130166666667e-08 +
                 T * (9.081689525000000e-12 + T * (-4.499784560000000e-16))))) *
      0.0312514174667246;
  }

  hbms = result * (8.31446261815324e+07 * T);
}

// Returns mean enthalpy of mixture in mass units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHBMS(const amrex::Real T, const amrex::Real y[], amrex::Real& hbms)
{
  CKHBMS_minus<0>(T, y, hbms);
}

// get mean internal energy in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUBML(const amrex::Real T, const amrex::Real x[], amrex::Real& ubml)
{
  amrex::Real result = 0;
  amrex::Real uml[5];                        //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 5; ++id) {
    result += x[id] * uml[id];
  }

  ubml = result * RT;
}

// get mean internal energy in mass units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUBMS(const amrex::Real T, const amrex::Real y[], amrex::Real& ubms)
{
  CKHBMS_minus<1>(T, y, ubms);
}

// mean h and cp, minus Shift times RT/W and R/W, in one pass
template <int Shift>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHBMS_CPBS_minus(
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real& mean,
  amrex::Real& cap)
{
  amrex::Real result_mean = 0.0;
  amrex::Real result_cap = 0.0;
  const amrex::Real invT = 1.0 / T;

  // species with no change across T
  // species 2: E
  result_mean +=
    y[2] * (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
    1822.8884868472639482;
  result_cap +=
    y[2] * (+(+2.500000000000000e+00 - Shift)) * 1822.8884868472639482;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: O2
    result_mean +=
      y[0] *
      (+(+3.212936400000000e+00 - Shift) - 1.005249020000000e+03 * invT +
       T * (5.637431750000000e-04 +
            T * (-1.918716823333333e-07 +
                 T * (3.284693075000000e-10 + T * (-1.753710784000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[0] *
      (+(+3.212936400000000e+00 - Shift) +
       T * (1.127486350000000e-03 +
            T * (-5.756150470000000e-07 +
                 T * (1.313877230000000e-09 + T * (-8.768553920000000e-13))))) *
      0.0312519532470779;
    // species 1: N2
    result_mean +=
      y[1] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[1] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
    // species 3: On
    result_mean +=
      y[3] *
      (+(+2.908059210000000e+00 - Shift) + 1.143577170000000e+04 * invT +
       T * (-8.490245350000000e-04 +
            T * (9.935665166666666e-07 +
                 T * (-6.095878175000000e-10 + T * (1.522458622000000e-13))))) *
      0.0625017634094834;
    result_cap +=
      y[3] *
      (+(+2.908059210000000e+00 - Shift) +
       T * (-1.698049070000000e-03 +
            T * (2.980699550000000e-06 +
                 T * (-2.438351270000000e-09 + T * (7.612293110000000e-13))))) *
      0.0625017634094834;
    // species 4: O2n
    result_mean +=
      y[4] *
      (+(+3.664425220000000e+00 - Shift) - 6.870769830000000e+03 * invT +
       T * (-4.643705690000000e-04 +
            T * (2.151590273333333e-06 +
                 T * (-1.936758450000000e-09 + T * (5.866653239999999e-13))))) *
      0.0312514174667246;
    result_cap +=
      y[4] *
      (+(+3.664425220000000e+00 - Shift) +
       T * (-9.287411380000000e-04 +
            T * (6.454770820000000e-06 +
                 T * (-7.747033800000001e-09 + T * (2.933326620000000e-12))))) *
      0.0312514174667246;
  } else {
    // species 0: O2
    result_mean +=
      y[0] *
      (+(+3.697578190000000e+00 - Shift) - 1.233930180000000e+03 * invT +
       T * (3.067598445000000e-04 +
            T * (-4.196139966666666e-08 +
                 T * (4.438203700000000e-12 + T * (-2.272870620000000e-16))))) *
      0.0312519532470779;
    result_cap +=
      y[0] *
      (+(+3.697578190000000e+00 - Shift) +
       T * (6.135196890000000e-04 +
            T * (-1.258841990000000e-07 +
                 T * (1.775281480000000e-11 + T * (-1.136435310000000e-15))))) *
      0.0312519532470779;
    // species 1: N2
    result_mean +=
      y[1] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[1] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 3: On
    result_mean +=
      y[3] *
      (+(+2.544748690000000e+00 - Shift) + 1.150420890000000e+04 * invT +
       T * (-2.333477565000000e-05 +
            T * (6.163745233333334e-09 +
                 T * (-7.953980575000000e-13 + T * (3.979259120000000e-17))))) *
      0.0625017634094834;
    result_cap +=
      y[3] *
      (+(+2.544748690000000e+00 - Shift) +
       T * (-4.666955130000000e-05 +
            T * (1.849123570000000e-08 +
                 T * (-3.181592230000000e-12 + T * (1.989629560000000e-16))))) *
      0.0625017634094834;
    // species 4: O2n
    result_mean +=
      y[4] *
      (+(+3.956662940000000e+00 - Shift) - 7.062872290000000e+03 * invT +
       T * (2.990709115000000e-04 +
            T * (-7.071130166666667e-08 +
                 T * (9.081689525000000e-12 + T * (-4.499784560000000e-16))))) *
      0.0312514174667246;
    result_cap +=
      y[4] *
      (+(+3.956662940000000e+00 - Shift) +
       T * (5.981418230000000e-04 +
            T * (-2.121339050000000e-07 +
                 T * (3.632675810000000e-11 + T * (-2.249892280000000e-15))))) *
      0.0312514174667246;
  }

  mean = result_mean * (8.31446261815324e+07 * T);
  cap = result_cap * 8.31446261815324e+07;
}

// hbms and cpbs in mass units, in one pass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHBMS_CPBS(
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real& hbms,
  amrex::Real& cpbs)
{
  CKHBMS_CPBS_minus<0>(T, y, hbms, cpbs);
}

// ubms and cvbs in mass units, in one pass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUBMS_CVBS(
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real& ubms,
  amrex::Real& cvbs)
{
  CKHBMS_CPBS_minus<1>(T, y, ubms, cvbs);
}

// get mixture entropy in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSBML(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real& sbml)
{
  amrex::Real result = 0;
  // Log of normalized pressure in cgs units dynes/cm^2 by Patm
  amrex::Real logPratio = log(P / 1013250.0);
  amrex::Real sor[5]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 5; ++id) {
    result += x[id] * (sor[id] - log((x[id] + 1e-100)) - logPratio);
  }

  sbml = result * 8.31446261815324e+07;
}

// get mixture entropy in mass units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSBMS(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real& sbms)
{
  amrex::Real result = 0;
  // Log of normalized pressure in cgs units dynes/cm^2 by Patm
  amrex::Real logPratio = log(P / 1013250.0);
  amrex::Real sor[5];  //  temporary storage
  amrex::Real x[5];    //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 5; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (3.1998000000000001e+01 * YOW);
  x[1] = y[1] / (2.8013999999999999e+01 * YOW);
  x[2] = y[2] / (5.4857990887282834e-04 * YOW);
  x[3] = y[3] / (1.5999548579908874e+01 * YOW);
  x[4] = y[4] / (3.1998548579908874e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 5; i++) {
    result += x[i] * (sor[i] - log((x[i] + 1e-100)) - logPratio);
  }
  // Scale by R/W
  sbms = result * 8.31446261815324e+07 * YOW;
}
//  get temperature given internal energy in mass units and mass fracs
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_T_GIVEN_EY(
  const amrex::Real e, const amrex::Real y[], amrex::Real& t, int& ierr)
{
#ifdef CONVERGENCE
  const int maxiter = 5000;
  const amrex::Real tol = 1.e-12;
#else
  const int maxiter = 200;
  const amrex::Real tol = 1.e-6;
#endif
  const amrex::Real tmin = 300.0;  // max lower bound for thermo def
  const amrex::Real tmax = 5000.0; // min upper bound for thermo def
  amrex::Real e1, eb, cv, dt;
  amrex::Real t1 = t;
  // the bounds are evaluated once the solution may lie outside
  bool checked = false;
  // written so that a NaN guess takes this branch
  // NOLINTNEXTLINE(readability-simplify-boolean-expr)
  if (!(t1 >= tmin && t1 <= tmax)) {
    amrex::Real emin, emax;
    CKUBMS(tmin, y, emin);
    CKUBMS(tmax, y, emax);
    if (e < emin) {
      // Linear Extrapolation below tmin
      CKCVBS(tmin, y, cv);
      t = tmin - (emin - e) / cv;
      ierr = 1;
      return;
    }
    if (e > emax) {
      // Linear Extrapolation above tmax
      CKCVBS(tmax, y, cv);
      t = tmax - (emax - e) / cv;
      ierr = 1;
      return;
    }
    t1 = tmin + (tmax - tmin) / (emax - emin) * (e - emin);
    checked = true;
  }
  for (int i = 0; i < maxiter; ++i) {
    CKUBMS_CVBS(t1, y, e1, cv);
    dt = (e - e1) / cv;
    if (dt > 100.) {
      dt = 100.;
    } else if (dt < -100.) {
      dt = -100.;
    } else if (amrex::Math::abs(dt) < tol) {
      break;
    }
    t1 += dt;
    if (!checked && (t1 < tmin || t1 > tmax)) {
      // an iterate leaves the range first on the side of the solution, if that
      // is outside
      checked = true;
      const amrex::Real tb = (t1 < tmin) ? tmin : tmax;
      CKUBMS(tb, y, eb);
      if ((t1 < tmin) ? (e < eb) : (e > eb)) {
        // Linear Extrapolation beyond the bound
        CKCVBS(tb, y, cv);
        t = tb - (eb - e) / cv;
        ierr = 1;
        return;
      }
    }
  }
  t = t1;
  ierr = 0;
}

//  get temperature given enthalpy in mass units and mass fracs
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_T_GIVEN_HY(
  const amrex::Real h, const amrex::Real y[], amrex::Real& t, int& ierr)
{
#ifdef CONVERGENCE
  const int maxiter = 5000;
  const amrex::Real tol = 1.e-12;
#else
  const int maxiter = 200;
  const amrex::Real tol = 1.e-6;
#endif
  const amrex::Real tmin = 300.0;  // max lower bound for thermo def
  const amrex::Real tmax = 5000.0; // min upper bound for thermo def
  amrex::Real h1, hb, cp, dt;
  amrex::Real t1 = t;
  // the bounds are evaluated once the solution may lie outside
  bool checked = false;
  // written so that a NaN guess takes this branch
  // NOLINTNEXTLINE(readability-simplify-boolean-expr)
  if (!(t1 >= tmin && t1 <= tmax)) {
    amrex::Real hmin, hmax;
    CKHBMS(tmin, y, hmin);
    CKHBMS(tmax, y, hmax);
    if (h < hmin) {
      // Linear Extrapolation below tmin
      CKCPBS(tmin, y, cp);
      t = tmin - (hmin - h) / cp;
      ierr = 1;
      return;
    }
    if (h > hmax) {
      // Linear Extrapolation above tmax
      CKCPBS(tmax, y, cp);
      t = tmax - (hmax - h) / cp;
      ierr = 1;
      return;
    }
    t1 = tmin + (tmax - tmin) / (hmax - hmin) * (h - hmin);
    checked = true;
  }
  for (int i = 0; i < maxiter; ++i) {
    CKHBMS_CPBS(t1, y, h1, cp);
    dt = (h - h1) / cp;
    if (dt > 100.) {
      dt = 100.;
    } else if (dt < -100.) {
      dt = -100.;
    } else if (amrex::Math::abs(dt) < tol) {
      break;
    }
    t1 += dt;
    if (!checked && (t1 < tmin || t1 > tmax)) {
      // an iterate leaves the range first on the side of the solution, if that
      // is outside
      checked = true;
      const amrex::Real tb = (t1 < tmin) ? tmin : tmax;
      CKHBMS(tb, y, hb);
      if ((t1 < tmin) ? (h < hb) : (h > hb)) {
        // Linear Extrapolation beyond the bound
        CKCPBS(tb, y, cp);
        t = tb - (hb - h) / cp;
        ierr = 1;
        return;
      }
    }
  }
  t = t1;
  ierr = 0;
}

// Compute P = rhoRT/W(x)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKPX(
  const amrex::Real rho,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real& P)
{
  amrex::Real XW = 0;                      //  To hold mean molecular wt
  XW += x[0] * 3.1998000000000001e+01;     // O2
  XW += x[1] * 2.8013999999999999e+01;     // N2
  XW += x[2] * 5.4857990887282834e-04;     // E
  XW += x[3] * 1.5999548579908874e+01;     // On
  XW += x[4] * 3.1998548579908874e+01;     // O2n
  P = rho * 8.31446261815324e+07 * T / XW; // P = rho*R*T/W
}

// Compute P = rhoRT/W(y)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKPY(
  const amrex::Real rho,
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real& P)
{
  amrex::Real YOW = 0; //  for computing mean MW

  for (int i = 0; i < 5; i++) {
    YOW += y[i] * imw(i);
  }
  P = rho * 8.31446261815324e+07 * T * YOW; // P = rho*R*T/W
}

// Compute P = rhoRT/W(c)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKPC(
  const amrex::Real rho,
  const amrex::Real T,
  const amrex::Real c[],
  amrex::Real& P)
{
  // See Eq 5 in CK Manual
  amrex::Real W = 0;
  amrex::Real sumC = 0;
  W += c[0] * 3.1998000000000001e+01; // O2
  W += c[1] * 2.8013999999999999e+01; // N2
  W += c[2] * 5.4857990887282834e-04; // E
  W += c[3] * 1.5999548579908874e+01; // On
  W += c[4] * 3.1998548579908874e+01; // O2n

  for (int id = 0; id < 5; ++id) {
    sumC += c[id];
  }
  P = rho * 8.31446261815324e+07 * T * sumC / W; // P = rho*R*T/W
}

// Compute rho = PW(x)/RT
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKRHOX(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real& rho)
{
  amrex::Real XW = 0;                        //  To hold mean molecular wt
  XW += x[0] * 3.1998000000000001e+01;       // O2
  XW += x[1] * 2.8013999999999999e+01;       // N2
  XW += x[2] * 5.4857990887282834e-04;       // E
  XW += x[3] * 1.5999548579908874e+01;       // On
  XW += x[4] * 3.1998548579908874e+01;       // O2n
  rho = P * XW / (8.31446261815324e+07 * T); // rho = P*W/(R*T)
}

// Compute rho = P*W(y)/RT
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKRHOY(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real& rho)
{
  amrex::Real YOW = 0;

  for (int i = 0; i < 5; i++) {
    YOW += y[i] * imw(i);
  }

  rho = P / (8.31446261815324e+07 * T * YOW); // rho = P*W/(R*T)
}

// Compute rho = P*W(c)/(R*T)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKRHOC(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real c[],
  amrex::Real& rho)
{
  // See Eq 5 in CK Manual
  amrex::Real W = 0;
  amrex::Real sumC = 0;
  W += c[0] * 3.1998000000000001e+01; // O2
  W += c[1] * 2.8013999999999999e+01; // N2
  W += c[2] * 5.4857990887282834e-04; // E
  W += c[3] * 1.5999548579908874e+01; // On
  W += c[4] * 3.1998548579908874e+01; // O2n

  for (int id = 0; id < 5; ++id) {
    sumC += c[id];
  }
  rho = P * W / (sumC * T * 8.31446261815324e+07); // rho = PW/(R*T)
}

// get molecular weight for all species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWT(amrex::Real wt[])
{
  get_mw(wt);
}

// given y[species]: mass fractions
// s mean molecular weight (gm/mole)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKMMWY(const amrex::Real y[], amrex::Real& wtm)
{
  amrex::Real YOW = 0;

  for (int i = 0; i < 5; i++) {
    YOW += y[i] * imw(i);
  }

  wtm = 1.0 / YOW;
}

// given x[species]: mole fractions
// returns mean molecular weight (gm/mole)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKMMWX(const amrex::Real x[], amrex::Real& wtm)
{
  amrex::Real XW = 0;                  //  see Eq 4 in CK Manual
  XW += x[0] * 3.1998000000000001e+01; // O2
  XW += x[1] * 2.8013999999999999e+01; // N2
  XW += x[2] * 5.4857990887282834e-04; // E
  XW += x[3] * 1.5999548579908874e+01; // On
  XW += x[4] * 3.1998548579908874e+01; // O2n
  wtm = XW;
}

// given c[species]: molar concentration
// returns mean molecular weight (gm/mole)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKMMWC(const amrex::Real c[], amrex::Real& wtm)
{
  // See Eq 5 in CK Manual
  amrex::Real W = 0;
  amrex::Real sumC = 0;
  W += c[0] * 3.1998000000000001e+01; // O2
  W += c[1] * 2.8013999999999999e+01; // N2
  W += c[2] * 5.4857990887282834e-04; // E
  W += c[3] * 1.5999548579908874e+01; // On
  W += c[4] * 3.1998548579908874e+01; // O2n

  for (int id = 0; id < 5; ++id) {
    sumC += c[id];
  }
  //  CK provides no guard against division by zero
  wtm = W / sumC;
}

// get Cp/R as a function of T
// for all species (Eq 19)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPOR(const amrex::Real T, amrex::Real cpor[])
{
  cp_R(cpor, T);
}

// get H/RT as a function of T
// for all species (Eq 20)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHORT(const amrex::Real T, amrex::Real hort[])
{
  speciesEnthalpy(hort, T);
}

// get S/R as a function of T
// for all species (Eq 21)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSOR(const amrex::Real T, amrex::Real sor[])
{
  speciesEntropy(sor, T);
}

// convert y[species] (mass fracs) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKYTX(const amrex::Real y[], amrex::Real x[])
{
  amrex::Real YOW = 0;

  for (int i = 0; i < 5; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 5; i++) {
    x[i] = y[i] * imw(i) * YOWINV;
  }
}

// convert y[species] (mass fracs) to c[species] (molar conc)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKYTCP(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real c[])
{
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 5; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 5; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 5; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }
}

// convert y[species] (mass fracs) to c[species] (molar conc)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKYTCR(
  const amrex::Real rho,
  amrex::Real /*T*/,
  const amrex::Real y[],
  amrex::Real c[])
{

  for (int i = 0; i < 5; i++) {
    c[i] = rho * y[i] * imw(i);
  }
}

// convert x[species] (mole fracs) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTY(const amrex::Real x[], amrex::Real y[])
{
  amrex::Real XW = 0; // See Eq 4, 9 in CK Manual
  // Compute mean molecular wt first
  XW += x[0] * 3.1998000000000001e+01; // O2
  XW += x[1] * 2.8013999999999999e+01; // N2
  XW += x[2] * 5.4857990887282834e-04; // E
  XW += x[3] * 1.5999548579908874e+01; // On
  XW += x[4] * 3.1998548579908874e+01; // O2n
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 3.1998000000000001e+01 * XWinv;
  y[1] = x[1] * 2.8013999999999999e+01 * XWinv;
  y[2] = x[2] * 5.4857990887282834e-04 * XWinv;
  y[3] = x[3] * 1.5999548579908874e+01 * XWinv;
  y[4] = x[4] * 3.1998548579908874e+01 * XWinv;
}

// convert x[species] (mole fracs) to c[species] (molar conc)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTCP(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real c[])
{
  amrex::Real PORT = P / (8.31446261815324e+07 * T); // P/RT

  // Compute conversion, see Eq 10
  for (int id = 0; id < 5; ++id) {
    c[id] = x[id] * PORT;
  }
}

// convert x[species] (mole fracs) to c[species] (molar conc)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTCR(
  const amrex::Real rho,
  const amrex::Real /*T*/,
  const amrex::Real x[],
  amrex::Real c[])
{
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 3.1998000000000001e+01; // O2
  XW += x[1] * 2.8013999999999999e+01; // N2
  XW += x[2] * 5.4857990887282834e-04; // E
  XW += x[3] * 1.5999548579908874e+01; // On
  XW += x[4] * 3.1998548579908874e+01; // O2n
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 5; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 5; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 5; ++id) {
    x[id] = c[id] * sumCinv;
  }
}

// convert c[species] (molar conc) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTY(const amrex::Real c[], amrex::Real y[])
{
  amrex::Real CW = 0; // See Eq 12 in CK Manual
  // compute denominator in eq 12 first
  CW += c[0] * 3.1998000000000001e+01; // O2
  CW += c[1] * 2.8013999999999999e+01; // N2
  CW += c[2] * 5.4857990887282834e-04; // E
  CW += c[3] * 1.5999548579908874e+01; // On
  CW += c[4] * 3.1998548579908874e+01; // O2n
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 3.1998000000000001e+01 * CWinv;
  y[1] = c[1] * 2.8013999999999999e+01 * CWinv;
  y[2] = c[2] * 5.4857990887282834e-04 * CWinv;
  y[3] = c[3] * 1.5999548579908874e+01 * CWinv;
  y[4] = c[4] * 3.1998548579908874e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    cvml[id] *= 8.31446261815324e+07;
  }
}

// get specific heat at constant pressure as a
// function of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPML(const amrex::Real T, amrex::Real cpml[])
{
  cp_R(cpml, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    cpml[id] *= 8.31446261815324e+07;
  }
}

// get internal energy as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUML(const amrex::Real T, amrex::Real uml[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    uml[id] *= RT;
  }
}

// get enthalpy as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHML(const amrex::Real T, amrex::Real hml[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    sml[id] *= 8.31446261815324e+07;
  }
}

// Returns the specific heats at constant volume
// in mass units (Eq. 29)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVMS(const amrex::Real T, amrex::Real cvms[])
{
  cv_R(cvms, T);
  // multiply by R/molecularweight
  cvms[0] *= 2.598431970171023e+06; // O2
  cvms[1] *= 2.967966951578939e+06; // N2
  cvms[2] *= 1.515633818095350e+11; // E
  cvms[3] *= 5.196685754368074e+06; // On
  cvms[4] *= 2.598387422913829e+06; // O2n
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 2.598431970171023e+06; // O2
  cpms[1] *= 2.967966951578939e+06; // N2
  cpms[2] *= 1.515633818095350e+11; // E
  cpms[3] *= 5.196685754368074e+06; // On
  cpms[4] *= 2.598387422913829e+06; // O2n
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 5; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 5; i++) {
    hms[i] *= RT * imw(i);
  }
}

// Returns the entropies in mass units (Eq 28.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSMS(const amrex::Real T, amrex::Real sms[])
{
  speciesEntropy(sms, T);
  // multiply by R/molecularweight
  sms[0] *= 2.598431970171023e+06; // O2
  sms[1] *= 2.967966951578939e+06; // N2
  sms[2] *= 1.515633818095350e+11; // E
  sms[3] *= 5.196685754368074e+06; // On
  sms[4] *= 2.598387422913829e+06; // O2n
}

// GPU version of productionRate: no more use of thermo namespace vectors
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
comp_qfqr(
  amrex::Real* /*qf*/,
  amrex::Real* /*qr*/,
  const amrex::Real* /*sc*/,
  const amrex::Real* /*sc_qss*/,
  const amrex::Real /*T*/,
  const amrex::Real /*invT*/,
  const amrex::Real /*logT*/)
{
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
productionRate(
  amrex::Real* wdot, const amrex::Real* /*sc*/, const amrex::Real /*T*/)
{

  for (int i = 0; i < 5; ++i) {
    wdot[i] = 0.0;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 5; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    C[id] *= 1.0e-6;
    wdot[id] *= 1.0e-6;
  }
}

// Returns the molar production rate of species
// Given P, T, and mass fractions
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWYP(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real wdot[])
{
  amrex::Real c[5]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 5; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 5; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

// Returns the molar production rate of species
// Given P, T, and mole fractions
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWXP(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real wdot[])
{
  amrex::Real c[5]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 5; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

// Returns the molar production rate of species
// Given rho, T, and mass fractions
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWYR(
  const amrex::Real rho,
  const amrex::Real T,
  const amrex::Real y[],
  amrex::Real wdot[])
{
  amrex::Real c[5]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 5; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

// Returns the molar production rate of species
// Given rho, T, and mole fractions
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWXR(
  const amrex::Real rho,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real wdot[])
{
  amrex::Real c[5];   // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 3.1998000000000001e+01; // O2
  XW += x[1] * 2.8013999999999999e+01; // N2
  XW += x[2] * 5.4857990887282834e-04; // E
  XW += x[3] * 1.5999548579908874e+01; // On
  XW += x[4] * 3.1998548579908874e+01; // O2n
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 5; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 5; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // O2
  kcharge[1] = 0;  // N2
  kcharge[2] = -1; // E
  kcharge[3] = -1; // On
  kcharge[4] = -1; // O2n
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[5];
  CKCHRG(kchrg);

  for (int id = 0; id < 5; ++id) {
    zk[id] = 6.02214076e+23 * 1.60217663e-19 * kchrg[id] * imw(id);
  }
}

// compute an approx to the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond(
  amrex::Real* J,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*HP*/)
{

#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  for (int i = 0; i < 36; i++) {
    J[i] = 0.0;
  }
#else
  amrex::Abort();
#endif
}

// aJacobian_precond, only the entries in aJacobian_precond_csr_pattern, in
// compressed sparse row (CSR) order
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond_csr(
  amrex::Real* Jv,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*HP*/)
{
  for (int i = 0; i < 16; i++) {
    Jv[i] = 0.0;
  }
}

// the compressed sparse row (CSR) pattern of aJacobian_precond_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_precond_csr, and col_idx holds the column of each. Rows dwdot[k]/dt
// then dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_PRECOND_JAC_ENTRIES = 16;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[7] = {0, 2, 4, 6, 8, 10, 16};
  constexpr int ci[16] = {0, 5, 1, 5, 2, 5, 3, 5, 4, 5, 0, 1, 2, 3, 4, 5};
  for (int i = 0; i < 7; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 16; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[5];

  for (int k = 0; k < 5; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 5; k++) {
    J[30 + k] *= 1.e-6;
    J[k * 6 + 5] *= 1.e6;
  }
}

// compute the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian(
  amrex::Real* J,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*consP*/)
{

#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  for (int i = 0; i < 36; i++) {
    J[i] = 0.0;
  }
#else
  amrex::Abort();
#endif
}

// aJacobian, only the entries in aJacobian_csr_pattern, in compressed sparse
// row (CSR) order
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_csr(
  amrex::Real* Jv,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*consP*/)
{
  for (int i = 0; i < 16; i++) {
    Jv[i] = 0.0;
  }
}

// the compressed sparse row (CSR) pattern of aJacobian_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_csr, and col_idx holds the column of each. Rows dwdot[k]/dt then
// dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_JAC_ENTRIES = 16;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[7] = {0, 2, 4, 6, 8, 10, 16};
  constexpr int ci[16] = {0, 5, 1, 5, 2, 5, 3, 5, 4, 5, 0, 1, 2, 3, 4, 5};
  for (int i = 0; i < 7; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 16; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT(
  amrex::Real* J,
  const amrex::Real* sc,
  const amrex::Real* Tp,
  const int* consP)
{
  amrex::Real c[5];

  for (int k = 0; k < 5; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 5; k++) {
    J[30 + k] *= 1.e-6;
    J[k * 6 + 5] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 21;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 630;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 5;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLITE(int* NLITE)
{
  *NLITE = 1;
}

// Patm in ergs/cm3
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPATM(amrex::Real* PATM)
{
  *PATM = 0.1013250000000000E+07;
}

// the molecular weights in g/mol
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetWT(amrex::Real* WT)
{
  get_mw(WT);
}

// the lennard-jones potential well depth eps/kb in K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetEPS(amrex::Real* EPS)
{
  EPS[0] = 1.07400000E+02;
  EPS[1] = 9.75300000E+01;
  EPS[2] = 8.50000000E+02;
  EPS[3] = 8.00000000E+01;
  EPS[4] = 1.07400000E+02;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 3.45800000E+00;
  SIG[1] = 3.62100000E+00;
  SIG[2] = 4.25000000E+02;
  SIG[3] = 2.75000000E+00;
  SIG[4] = 3.45800000E+00;
}

// the dipole moment in Debye
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetDIP(amrex::Real* DIP)
{
  DIP[0] = 0.00000000E+00;
  DIP[1] = 0.00000000E+00;
  DIP[2] = 0.00000000E+00;
  DIP[3] = 0.00000000E+00;
  DIP[4] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 1.60000000E+00;
  POL[1] = 1.76000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 0.00000000E+00;
  POL[4] = 1.60000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 3.80000000E+00;
  ZROT[1] = 4.00000000E+00;
  ZROT[2] = 1.00000000E+00;
  ZROT[3] = 0.00000000E+00;
  ZROT[4] = 3.80000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 1;
  NLIN[1] = 1;
  NLIN[2] = 0;
  NLIN[3] = 0;
  NLIN[4] = 1;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -1.64307945E+01;
  COFETA[1] = 2.34681013E+00;
  COFETA[2] = -2.22189907E-01;
  COFETA[3] = 9.64675292E-03;
  COFETA[4] = -1.58854040E+01;
  COFETA[5] = 2.07792637E+00;
  COFETA[6] = -1.87287455E-01;
  COFETA[7] = 8.13814806E-03;
  COFETA[8] = -2.43659658E+01;
  COFETA[9] = -1.87303818E+00;
  COFETA[10] = 4.68017197E-01;
  COFETA[11] = -2.53558613E-02;
  COFETA[12] = -1.43773848E+01;
  COFETA[13] = 1.60124622E+00;
  COFETA[14] = -1.24655889E-01;
  COFETA[15] = 5.39612306E-03;
  COFETA[16] = -1.64307859E+01;
  COFETA[17] = 2.34681013E+00;
  COFETA[18] = -2.22189907E-01;
  COFETA[19] = 9.64675292E-03;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = -1.09563090E+00;
  COFLAM[1] = 2.54942741E+00;
  COFLAM[2] = -2.25485903E-01;
  COFLAM[3] = 9.53185449E-03;
  COFLAM[4] = 8.92479431E+00;
  COFLAM[5] = -1.72857334E+00;
  COFLAM[6] = 3.77896763E-01;
  COFLAM[7] = -1.87662826E-02;
  COFLAM[8] = 2.70006068E+00;
  COFLAM[9] = -1.87303818E+00;
  COFLAM[10] = 4.68017197E-01;
  COFLAM[11] = -2.53558613E-02;
  COFLAM[12] = 2.40790351E+00;
  COFLAM[13] = 1.60124622E+00;
  COFLAM[14] = -1.24655889E-01;
  COFLAM[15] = 5.39612306E-03;
  COFLAM[16] = -3.59915896E+00;
  COFLAM[17] = 3.61179087E+00;
  COFLAM[18] = -3.65529286E-01;
  COFLAM[19] = 1.52691229E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -1.50207272E+01;
  COFD[1] = 3.23888729E+00;
  COFD[2] = -2.04360339E-01;
  COFD[3] = 8.77381961E-03;
  COFD[4] = -1.47547223E+01;
  COFD[5] = 3.13629537E+00;
  COFD[6] = -1.91388101E-01;
  COFD[7] = 8.22658853E-03;
  COFD[8] = -1.44639860E+01;
  COFD[9] = 3.02088847E+00;
  COFD[10] = -1.76408640E-01;
  COFD[11] = 7.57821112E-03;
  COFD[12] = -2.43884114E+01;
  COFD[13] = 5.35212854E+00;
  COFD[14] = -4.48612707E-01;
  COFD[15] = 1.81838453E-02;
  COFD[16] = -2.42620728E+01;
  COFD[17] = 5.33115922E+00;
  COFD[18] = -4.48776841E-01;
  COFD[19] = 1.82989877E-02;
  COFD[20] = -1.63832488E+01;
  COFD[21] = 9.18382838E-01;
  COFD[22] = 2.16443879E-01;
  COFD[23] = -1.36912323E-02;
  COFD[24] = -1.37155649E+01;
  COFD[25] = 2.90520527E+00;
  COFD[26] = -1.61320619E-01;
  COFD[27] = 6.92131326E-03;
  COFD[28] = -1.34757335E+01;
  COFD[29] = 2.80367946E+00;
  COFD[30] = -1.48124944E-01;
  COFD[31] = 6.34827479E-03;
  COFD[32] = -2.38697029E+01;
  COFD[33] = 5.23456119E+00;
  COFD[34] = -4.41771199E-01;
  COFD[35] = 1.82055352E-02;
  COFD[36] = -1.25662111E+01;
  COFD[37] = 2.61707348E+00;
  COFD[38] = -1.23882320E-01;
  COFD[39] = 5.29699107E-03;
  COFD[40] = -1.50207315E+01;
  COFD[41] = 3.23888729E+00;
  COFD[42] = -2.04360339E-01;
  COFD[43] = 8.77381961E-03;
  COFD[44] = -1.47547263E+01;
  COFD[45] = 3.13629537E+00;
  COFD[46] = -1.91388101E-01;
  COFD[47] = 8.22658853E-03;
  COFD[48] = -2.43884114E+01;
  COFD[49] = 5.35212854E+00;
  COFD[50] = -4.48612707E-01;
  COFD[51] = 1.81838453E-02;
  COFD[52] = -1.37155678E+01;
  COFD[53] = 2.90520527E+00;
  COFD[54] = -1.61320619E-01;
  COFD[55] = 6.92131326E-03;
  COFD[56] = -1.50207358E+01;
  COFD[57] = 3.23888729E+00;
  COFD[58] = -2.04360339E-01;
  COFD[59] = 8.77381961E-03;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 2;
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  COFTD[0] = -1.18727352E-01;
  COFTD[1] = 6.71214013E-04;
  COFTD[2] = -2.08300240E-07;
  COFTD[3] = 2.03186705E-11;
  COFTD[4] = -1.01776884E-01;
  COFTD[5] = 6.66568863E-04;
  COFTD[6] = -2.09223579E-07;
  COFTD[7] = 2.05506334E-11;
  COFTD[8] = 0.00000000E+00;
  COFTD[9] = 0.00000000E+00;
  COFTD[10] = 0.00000000E+00;
  COFTD[11] = 0.00000000E+00;
  COFTD[12] = -6.38430788E-02;
  COFTD[13] = 6.50633865E-04;
  COFTD[14] = -2.08717464E-07;
  COFTD[15] = 2.07764218E-11;
  COFTD[16] = -1.18727352E-01;
  COFTD[17] = 6.71214013E-04;
  COFTD[18] = -2.08300241E-07;
  COFTD[19] = 2.03186705E-11;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[5];
  amrex::Real SIG[5];
  amrex::Real wt[5];
  amrex::Real Rcst = 83.144598; // in bar [CGS] !
  amrex::Real avogadro = 6.02214199e23;
  amrex::Real boltzmann = 1.3806503e-16; // we work in CGS

  egtransetEPS(EPS);
  egtransetSIG(SIG);
  get_mw(wt);

  // species 0: O2
  // Imported from NIST
  Tci[0] = 154.581000;
  ai[0] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[0] * Tci[0] / (wt[0] * wt[0] * 50.430466);
  bi[0] = 0.08664 * Rcst * Tci[0] / (wt[0] * 50.430466);
  acentric_i[0] = 0.022200;

  // species 1: N2
  // Imported from NIST
  Tci[1] = 126.192000;
  ai[1] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[1] * Tci[1] / (wt[1] * wt[1] * 33.958000);
  bi[1] = 0.08664 * Rcst * Tci[1] / (wt[1] * 33.958000);
  acentric_i[1] = 0.037200;

  // species 2: E
  Tci[2] = 1.316 * EPS[2];
  ai[2] = (5.55 * avogadro * avogadro * EPS[2] * boltzmann * 1e-24 * SIG[2] *
           SIG[2] * SIG[2]) /
          (wt[2] * wt[2]);
  bi[2] = 0.855 * avogadro * 1e-24 * SIG[2] * SIG[2] * SIG[2] / (wt[2]);
  acentric_i[2] = 0.0;

  // species 3: On
  Tci[3] = 1.316 * EPS[3];
  ai[3] = (5.55 * avogadro * avogadro * EPS[3] * boltzmann * 1e-24 * SIG[3] *
           SIG[3] * SIG[3]) /
          (wt[3] * wt[3]);
  bi[3] = 0.855 * avogadro * 1e-24 * SIG[3] * SIG[3] * SIG[3] / (wt[3]);
  acentric_i[3] = 0.0;

  // species 4: O2n
  Tci[4] = 1.316 * EPS[4];
  ai[4] = (5.55 * avogadro * avogadro * EPS[4] * boltzmann * 1e-24 * SIG[4] *
           SIG[4] * SIG[4]) /
          (wt[4] * wt[4]);
  bi[4] = 0.855 * avogadro * 1e-24 * SIG[4] * SIG[4] * SIG[4] / (wt[4]);
  acentric_i[4] = 0.0;
}

// compute the critical parameter quantities for each species for SRK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS_SRK(
  amrex::Real* sqrtOneOverTc,
  amrex::Real* sqrtAsti,
  amrex::Real* Bi,
  amrex::Real* Fomega)
{

  // species 0: O2
  // Imported from NIST
  sqrtOneOverTc[0] = 8.0430717653241e-02;
  sqrtAsti[0] = 3.6981006484573e+04;
  Bi[0] = 6.9006941683238e-01;
  Fomega[0] = 5.1945301904908e-01;

  // species 1: N2
  // Imported from NIST
  sqrtOneOverTc[1] = 8.9019282240563e-02;
  sqrtAsti[1] = 4.2022083887070e+04;
  Bi[1] = 9.5558005529504e-01;
  Fomega[1] = 5.4259343186608e-01;

  // species 2: E
  // Computed from Lennard-Jones
  sqrtOneOverTc[2] = 2.9899408206870e-02;
  sqrtAsti[2] = 7.7623333318521e+12;
  Bi[2] = 7.2051661156636e+10;
  Fomega[2] = 4.8508000000000e-01;

  // species 3: On
  // Computed from Lennard-Jones
  sqrtOneOverTc[3] = 9.7460146948181e-02;
  sqrtAsti[3] = 4.2498698800541e+04;
  Bi[3] = 6.6927940000755e-01;
  Fomega[3] = 4.8508000000000e-01;

  // species 4: O2n
  // Computed from Lennard-Jones
  sqrtOneOverTc[4] = 8.4114315417892e-02;
  sqrtAsti[4] = 3.4717518285005e+04;
  Bi[4] = 6.6536782042076e-01;
  Fomega[4] = 4.8508000000000e-01;
}

// gauss-jordan solver external routine
// Replace this routine with the one generated by the Gauss Jordan solver of DW
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
sgjsolve(amrex::Real* /*A*/, amrex::Real* /*x*/, amrex::Real* /*b*/)
{
  amrex::Abort("sgjsolve not implemented, choose a different solver ");
}

// Replace this routine with the one generated by the Gauss Jordan solver of DW
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
sgjsolve_simplified(amrex::Real* /*A*/, amrex::Real* /*x*/, amrex::Real* /*b*/)
{
  amrex::Abort(
    "sgjsolve_simplified not implemented, choose a different solver ");
}

#endif
