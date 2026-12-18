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
0  H
1  O
2  N
*/

// Species
#define H2_ID 0
#define O2_ID 1
#define H2O_ID 2
#define H_ID 3
#define O_ID 4
#define OH_ID 5
#define HO2_ID 6
#define H2O2_ID 7
#define N2_ID 8

#define NUM_GAS_ELEMENTS 3   // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 9    // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 21 // Reactions in the homogeneous phase

#define SITE_DENSITY 0.000000E+00 // mol/cm^2

#define NUM_SURFACE_ELEMENTS 0  // Additional elements in heterogeneous phase
#define NUM_SURFACE_SPECIES 0   // Species in the heterogeneous phase
#define NUM_SURFACE_REACTIONS 0 // Reactions in the heterogeneous phase

#define NUM_ELEMENTS (NUM_GAS_ELEMENTS + NUM_SURFACE_ELEMENTS)
#define NUM_SPECIES (NUM_GAS_SPECIES + NUM_SURFACE_SPECIES)
#define NUM_REACTIONS (NUM_GAS_REACTIONS + NUM_SURFACE_REACTIONS)

#define NUM_IONS 0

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
  kk = 9;
  ii = 21;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 1.008000;  // H
  awt[1] = 15.999000; // O
  awt[2] = 14.007000; // N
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
  for (int id = 0; id < kd * 9; ++id) {
    ncf[id] = 0;
  }

  // H2
  ncf[0 * kd + 0] = 2; // H

  // O2
  ncf[1 * kd + 1] = 2; // O

  // H2O
  ncf[2 * kd + 0] = 2; // H
  ncf[2 * kd + 1] = 1; // O

  // H
  ncf[3 * kd + 0] = 1; // H

  // O
  ncf[4 * kd + 1] = 1; // O

  // OH
  ncf[5 * kd + 0] = 1; // H
  ncf[5 * kd + 1] = 1; // O

  // HO2
  ncf[6 * kd + 0] = 1; // H
  ncf[6 * kd + 1] = 2; // O

  // H2O2
  ncf[7 * kd + 0] = 2; // H
  ncf[7 * kd + 1] = 2; // O

  // N2
  ncf[8 * kd + 2] = 2; // N
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[9] = {
  4.9603174603174605e-01, // H2
  3.1251953247077940e-02, // O2
  5.5509297807382736e-02, // H2O
  9.9206349206349209e-01, // H
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  3.5696437495537948e-02, // N2
};
#endif
const amrex::Real h_global_imw[9] = {
  4.9603174603174605e-01, // H2
  3.1251953247077940e-02, // O2
  5.5509297807382736e-02, // H2O
  9.9206349206349209e-01, // H
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  3.5696437495537948e-02, // N2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[9] = {
  2.0160000000000000e+00, // H2
  3.1998000000000001e+01, // O2
  1.8015000000000001e+01, // H2O
  1.0080000000000000e+00, // H
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  2.8013999999999999e+01, // N2
};
#endif
const amrex::Real h_global_mw[9] = {
  2.0160000000000000e+00, // H2
  3.1998000000000001e+01, // O2
  1.8015000000000001e+01, // H2O
  1.0080000000000000e+00, // H
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  2.8013999999999999e+01, // N2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 4.9603174603174605e-01; // H2
  imw_new[1] = 3.1251953247077940e-02; // O2
  imw_new[2] = 5.5509297807382736e-02; // H2O
  imw_new[3] = 9.9206349206349209e-01; // H
  imw_new[4] = 6.2503906494155881e-02; // O
  imw_new[5] = 5.8799317927912029e-02; // OH
  imw_new[6] = 3.0297521662727988e-02; // HO2
  imw_new[7] = 2.9399658963956014e-02; // H2O2
  imw_new[8] = 3.5696437495537948e-02; // N2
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
  mw_new[0] = 2.0160000000000000e+00; // H2
  mw_new[1] = 3.1998000000000001e+01; // O2
  mw_new[2] = 1.8015000000000001e+01; // H2O
  mw_new[3] = 1.0080000000000000e+00; // H
  mw_new[4] = 1.5999000000000001e+01; // O
  mw_new[5] = 1.7007000000000001e+01; // OH
  mw_new[6] = 3.3006000000000000e+01; // HO2
  mw_new[7] = 3.4014000000000003e+01; // H2O2
  mw_new[8] = 2.8013999999999999e+01; // N2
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
  // species 3: H
  species[3] = +(+2.500000000000000e+00 - Shift);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+3.298124310000000e+00 - Shift) +
      T * (8.249441740000000e-04 +
           T * (-8.143015290000000e-07 +
                T * (-9.475434330000001e-11 + T * (4.134872240000000e-13))));
    // species 1: O2
    species[1] =
      +(+3.212936400000000e+00 - Shift) +
      T * (1.127486350000000e-03 +
           T * (-5.756150470000000e-07 +
                T * (1.313877230000000e-09 + T * (-8.768553920000000e-13))));
    // species 2: H2O
    species[2] =
      +(+3.386842490000000e+00 - Shift) +
      T * (3.474982460000000e-03 +
           T * (-6.354696330000000e-06 +
                T * (6.968581270000000e-09 + T * (-2.506588470000000e-12))));
    // species 4: O
    species[4] =
      +(+2.946428780000000e+00 - Shift) +
      T * (-1.638166490000000e-03 +
           T * (2.421031700000000e-06 +
                T * (-1.602843190000000e-09 + T * (3.890696360000000e-13))));
    // species 5: OH
    species[5] =
      +(+4.125305610000000e+00 - Shift) +
      T * (-3.225449390000000e-03 +
           T * (6.527646910000000e-06 +
                T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))));
    // species 6: HO2
    species[6] =
      +(+4.301798010000000e+00 - Shift) +
      T * (-4.749120510000000e-03 +
           T * (2.115828910000000e-05 +
                T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))));
    // species 7: H2O2
    species[7] =
      +(+3.388753650000000e+00 - Shift) +
      T * (6.569225810000000e-03 +
           T * (-1.485012580000000e-07 +
                T * (-4.625805520000000e-09 + T * (2.471514750000000e-12))));
    // species 8: N2
    species[8] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240000000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))));
  } else {
    // species 0: H2
    species[0] =
      +(+2.991423370000000e+00 - Shift) +
      T * (7.000644110000000e-04 +
           T * (-5.633828690000000e-08 +
                T * (-9.231578180000001e-12 + T * (1.582751790000000e-15))));
    // species 1: O2
    species[1] =
      +(+3.697578190000000e+00 - Shift) +
      T * (6.135196890000000e-04 +
           T * (-1.258841990000000e-07 +
                T * (1.775281480000000e-11 + T * (-1.136435310000000e-15))));
    // species 2: H2O
    species[2] =
      +(+2.672145610000000e+00 - Shift) +
      T * (3.056292890000000e-03 +
           T * (-8.730260110000000e-07 +
                T * (1.200996390000000e-10 + T * (-6.391617870000000e-15))));
    // species 4: O
    species[4] =
      +(+2.542059660000000e+00 - Shift) +
      T * (-2.755061910000000e-05 +
           T * (-3.102803350000000e-09 +
                T * (4.551067420000000e-12 + T * (-4.368051500000000e-16))));
    // species 5: OH
    species[5] =
      +(+2.864728860000000e+00 - Shift) +
      T * (1.056504480000000e-03 +
           T * (-2.590827580000000e-07 +
                T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))));
    // species 6: HO2
    species[6] =
      +(+4.017210900000000e+00 - Shift) +
      T * (2.239820130000000e-03 +
           T * (-6.336581500000000e-07 +
                T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))));
    // species 7: H2O2
    species[7] =
      +(+4.573166850000000e+00 - Shift) +
      T * (4.336136390000000e-03 +
           T * (-1.474688820000000e-06 +
                T * (2.348903570000000e-10 + T * (-1.431653560000000e-14))));
    // species 8: N2
    species[8] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487977000000000e-03 +
           T * (-5.684761000000000e-07 +
                T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))));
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
  // species 3: H
  species[3] = +2.547162700000000e+04 * invT +
               (+2.960117638000000e+00 - Shift) - 2.500000000000000e+00 * logT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      -1.012520870000000e+03 * invT + (+6.592218400000000e+00 - Shift) -
      3.298124310000000e+00 * logT +
      T * (-4.124720870000000e-04 +
           T * (1.357169215000000e-07 +
                T * (7.896195275000000e-12 + T * (-2.067436120000000e-14))));
    // species 1: O2
    species[1] =
      -1.005249020000000e+03 * invT + (-2.821801190000000e+00 - Shift) -
      3.212936400000000e+00 * logT +
      T * (-5.637431750000000e-04 +
           T * (9.593584116666666e-08 +
                T * (-1.094897691666667e-10 + T * (4.384276960000000e-14))));
    // species 2: H2O
    species[2] =
      -3.020811330000000e+04 * invT + (+7.966096399999998e-01 - Shift) -
      3.386842490000000e+00 * logT +
      T * (-1.737491230000000e-03 +
           T * (1.059116055000000e-06 +
                T * (-5.807151058333333e-10 + T * (1.253294235000000e-13))));
    // species 4: O
    species[4] =
      +2.914764450000000e+04 * invT + (-1.756619999999964e-02 - Shift) -
      2.946428780000000e+00 * logT +
      T * (8.190832450000000e-04 +
           T * (-4.035052833333333e-07 +
                T * (1.335702658333333e-10 + T * (-1.945348180000000e-14))));
    // species 5: OH
    species[5] =
      +3.346309130000000e+03 * invT + (+4.815738570000000e+00 - Shift) -
      4.125305610000000e+00 * logT +
      T * (1.612724695000000e-03 +
           T * (-1.087941151666667e-06 +
                T * (4.832113691666666e-10 + T * (-1.031186895000000e-13))));
    // species 6: HO2
    species[6] =
      +2.948080400000000e+02 * invT + (+5.851355599999999e-01 - Shift) -
      4.301798010000000e+00 * logT +
      T * (2.374560255000000e-03 +
           T * (-3.526381516666666e-06 +
                T * (2.023032450000000e-09 + T * (-4.646125620000001e-13))));
    // species 7: H2O2
    species[7] =
      -1.766314650000000e+04 * invT + (-3.396609550000000e+00 - Shift) -
      3.388753650000000e+00 * logT +
      T * (-3.284612905000000e-03 +
           T * (2.475020966666667e-08 +
                T * (3.854837933333333e-10 + T * (-1.235757375000000e-13))));
    // species 8: N2
    species[8] =
      -1.020900000000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041200000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427500000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      -8.350339970000000e+02 * invT + (+4.346533540000000e+00 - Shift) -
      2.991423370000000e+00 * logT +
      T * (-3.500322055000000e-04 +
           T * (9.389714483333333e-09 +
                T * (7.692981816666667e-13 + T * (-7.913758950000000e-17))));
    // species 1: O2
    species[1] =
      -1.233930180000000e+03 * invT + (+5.084126000000002e-01 - Shift) -
      3.697578190000000e+00 * logT +
      T * (-3.067598445000000e-04 +
           T * (2.098069983333333e-08 +
                T * (-1.479401233333333e-12 + T * (5.682176550000000e-17))));
    // species 2: H2O
    species[2] =
      -2.989920900000000e+04 * invT + (-4.190671200000001e+00 - Shift) -
      2.672145610000000e+00 * logT +
      T * (-1.528146445000000e-03 +
           T * (1.455043351666667e-07 +
                T * (-1.000830325000000e-11 + T * (3.195808935000000e-16))));
    // species 4: O
    species[4] =
      +2.923080270000000e+04 * invT + (-2.378248450000000e+00 - Shift) -
      2.542059660000000e+00 * logT +
      T * (1.377530955000000e-05 +
           T * (5.171338916666667e-10 +
                T * (-3.792556183333333e-13 + T * (2.184025750000000e-17))));
    // species 5: OH
    species[5] =
      +3.683628750000000e+03 * invT + (-2.836911870000000e+00 - Shift) -
      2.864728860000000e+00 * logT +
      T * (-5.282522400000000e-04 +
           T * (4.318045966666667e-08 +
                T * (-2.543488950000000e-12 + T * (6.659793800000000e-17))));
    // species 6: HO2
    species[6] =
      +1.118567130000000e+02 * invT + (+2.321087500000001e-01 - Shift) -
      4.017210900000000e+00 * logT +
      T * (-1.119910065000000e-03 +
           T * (1.056096916666667e-07 +
                T * (-9.520530833333334e-12 + T * (5.395426750000000e-16))));
    // species 7: H2O2
    species[7] =
      -1.800696090000000e+04 * invT + (+4.072029891000000e+00 - Shift) -
      4.573166850000000e+00 * logT +
      T * (-2.168068195000000e-03 +
           T * (2.457814700000000e-07 +
                T * (-1.957419641666667e-11 + T * (7.158267800000000e-16))));
    // species 8: N2
    species[8] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439885000000000e-04 +
           T * (9.474601666666666e-08 +
                T * (-8.414199999999999e-12 + T * (3.376675500000000e-16))));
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
  // species 3: H
  species[3] = +(+2.500000000000000e+00 - Shift) + 2.547162700000000e+04 * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+3.298124310000000e+00 - Shift) - 1.012520870000000e+03 * invT +
      T * (4.124720870000000e-04 +
           T * (-2.714338430000000e-07 +
                T * (-2.368858582500000e-11 + T * (8.269744480000000e-14))));
    // species 1: O2
    species[1] =
      +(+3.212936400000000e+00 - Shift) - 1.005249020000000e+03 * invT +
      T * (5.637431750000000e-04 +
           T * (-1.918716823333333e-07 +
                T * (3.284693075000000e-10 + T * (-1.753710784000000e-13))));
    // species 2: H2O
    species[2] =
      +(+3.386842490000000e+00 - Shift) - 3.020811330000000e+04 * invT +
      T * (1.737491230000000e-03 +
           T * (-2.118232110000000e-06 +
                T * (1.742145317500000e-09 + T * (-5.013176940000000e-13))));
    // species 4: O
    species[4] =
      +(+2.946428780000000e+00 - Shift) + 2.914764450000000e+04 * invT +
      T * (-8.190832450000000e-04 +
           T * (8.070105666666667e-07 +
                T * (-4.007107975000000e-10 + T * (7.781392720000000e-14))));
    // species 5: OH
    species[5] =
      +(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
      T * (-1.612724695000000e-03 +
           T * (2.175882303333333e-06 +
                T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))));
    // species 6: HO2
    species[6] =
      +(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
      T * (-2.374560255000000e-03 +
           T * (7.052763033333333e-06 +
                T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))));
    // species 7: H2O2
    species[7] =
      +(+3.388753650000000e+00 - Shift) - 1.766314650000000e+04 * invT +
      T * (3.284612905000000e-03 +
           T * (-4.950041933333333e-08 +
                T * (-1.156451380000000e-09 + T * (4.943029500000000e-13))));
    // species 8: N2
    species[8] =
      +(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
      T * (7.041200000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))));
  } else {
    // species 0: H2
    species[0] =
      +(+2.991423370000000e+00 - Shift) - 8.350339970000000e+02 * invT +
      T * (3.500322055000000e-04 +
           T * (-1.877942896666667e-08 +
                T * (-2.307894545000000e-12 + T * (3.165503580000000e-16))));
    // species 1: O2
    species[1] =
      +(+3.697578190000000e+00 - Shift) - 1.233930180000000e+03 * invT +
      T * (3.067598445000000e-04 +
           T * (-4.196139966666666e-08 +
                T * (4.438203700000000e-12 + T * (-2.272870620000000e-16))));
    // species 2: H2O
    species[2] =
      +(+2.672145610000000e+00 - Shift) - 2.989920900000000e+04 * invT +
      T * (1.528146445000000e-03 +
           T * (-2.910086703333333e-07 +
                T * (3.002490975000000e-11 + T * (-1.278323574000000e-15))));
    // species 4: O
    species[4] =
      +(+2.542059660000000e+00 - Shift) + 2.923080270000000e+04 * invT +
      T * (-1.377530955000000e-05 +
           T * (-1.034267783333333e-09 +
                T * (1.137766855000000e-12 + T * (-8.736102999999999e-17))));
    // species 5: OH
    species[5] =
      +(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
      T * (5.282522400000000e-04 +
           T * (-8.636091933333334e-08 +
                T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))));
    // species 6: HO2
    species[6] =
      +(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
      T * (1.119910065000000e-03 +
           T * (-2.112193833333333e-07 +
                T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))));
    // species 7: H2O2
    species[7] =
      +(+4.573166850000000e+00 - Shift) - 1.800696090000000e+04 * invT +
      T * (2.168068195000000e-03 +
           T * (-4.915629400000000e-07 +
                T * (5.872258925000001e-11 + T * (-2.863307120000000e-15))));
    // species 8: N2
    species[8] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439885000000000e-04 +
           T * (-1.894920333333333e-07 +
                T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))));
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
  // species 3: H
  species[3] = +2.500000000000000e+00 * logT - 4.601176380000000e-01;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +3.298124310000000e+00 * logT - 3.294094090000000e+00 +
      T * (8.249441740000000e-04 +
           T * (-4.071507645000000e-07 +
                T * (-3.158478110000000e-11 + T * (1.033718060000000e-13))));
    // species 1: O2
    species[1] =
      +3.212936400000000e+00 * logT + 6.034737590000000e+00 +
      T * (1.127486350000000e-03 +
           T * (-2.878075235000000e-07 +
                T * (4.379590766666667e-10 + T * (-2.192138480000000e-13))));
    // species 2: H2O
    species[2] =
      +3.386842490000000e+00 * logT + 2.590232850000000e+00 +
      T * (3.474982460000000e-03 +
           T * (-3.177348165000000e-06 +
                T * (2.322860423333333e-09 + T * (-6.266471175000000e-13))));
    // species 4: O
    species[4] =
      +2.946428780000000e+00 * logT + 2.963994980000000e+00 +
      T * (-1.638166490000000e-03 +
           T * (1.210515850000000e-06 +
                T * (-5.342810633333334e-10 + T * (9.726740900000000e-14))));
    // species 5: OH
    species[5] =
      +4.125305610000000e+00 * logT - 6.904329600000000e-01 +
      T * (-3.225449390000000e-03 +
           T * (3.263823455000000e-06 +
                T * (-1.932845476666667e-09 + T * (5.155934475000000e-13))));
    // species 6: HO2
    species[6] =
      +4.301798010000000e+00 * logT + 3.716662450000000e+00 +
      T * (-4.749120510000000e-03 +
           T * (1.057914455000000e-05 +
                T * (-8.092129800000001e-09 + T * (2.323062810000000e-12))));
    // species 7: H2O2
    species[7] =
      +3.388753650000000e+00 * logT + 6.785363200000000e+00 +
      T * (6.569225810000000e-03 +
           T * (-7.425062900000000e-08 +
                T * (-1.541935173333333e-09 + T * (6.178786875000000e-13))));
    // species 8: N2
    species[8] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240000000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112137500000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      +2.991423370000000e+00 * logT - 1.355110170000000e+00 +
      T * (7.000644110000000e-04 +
           T * (-2.816914345000000e-08 +
                T * (-3.077192726666667e-12 + T * (3.956879475000000e-16))));
    // species 1: O2
    species[1] =
      +3.697578190000000e+00 * logT + 3.189165590000000e+00 +
      T * (6.135196890000000e-04 +
           T * (-6.294209950000000e-08 +
                T * (5.917604933333334e-12 + T * (-2.841088275000000e-16))));
    // species 2: H2O
    species[2] =
      +2.672145610000000e+00 * logT + 6.862816810000000e+00 +
      T * (3.056292890000000e-03 +
           T * (-4.365130055000000e-07 +
                T * (4.003321300000000e-11 + T * (-1.597904467500000e-15))));
    // species 4: O
    species[4] =
      +2.542059660000000e+00 * logT + 4.920308110000000e+00 +
      T * (-2.755061910000000e-05 +
           T * (-1.551401675000000e-09 +
                T * (1.517022473333333e-12 + T * (-1.092012875000000e-16))));
    // species 5: OH
    species[5] =
      +2.864728860000000e+00 * logT + 5.701640730000000e+00 +
      T * (1.056504480000000e-03 +
           T * (-1.295413790000000e-07 +
                T * (1.017395580000000e-11 + T * (-3.329896900000000e-16))));
    // species 6: HO2
    species[6] =
      +4.017210900000000e+00 * logT + 3.785102150000000e+00 +
      T * (2.239820130000000e-03 +
           T * (-3.168290750000000e-07 +
                T * (3.808212333333334e-11 + T * (-2.697713375000000e-15))));
    // species 7: H2O2
    species[7] =
      +4.573166850000000e+00 * logT + 5.011369590000000e-01 +
      T * (4.336136390000000e-03 +
           T * (-7.373444100000000e-07 +
                T * (7.829678566666667e-11 + T * (-3.579133900000000e-15))));
    // species 8: N2
    species[8] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487977000000000e-03 +
           T * (-2.842380500000000e-07 +
                T * (3.365680000000000e-11 + T * (-1.688337750000000e-15))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  // species 3: H
  species[3] = 0.0;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +8.249441740000000e-04 +
      T * (-1.628603058000000e-06 +
           T * (-2.842630299000000e-10 + T * (1.653948896000000e-12)));
    // species 1: O2
    species[1] =
      +1.127486350000000e-03 +
      T * (-1.151230094000000e-06 +
           T * (3.941631690000000e-09 + T * (-3.507421568000000e-12)));
    // species 2: H2O
    species[2] =
      +3.474982460000000e-03 +
      T * (-1.270939266000000e-05 +
           T * (2.090574381000000e-08 + T * (-1.002635388000000e-11)));
    // species 4: O
    species[4] =
      -1.638166490000000e-03 +
      T * (4.842063400000000e-06 +
           T * (-4.808529570000000e-09 + T * (1.556278544000000e-12)));
    // species 5: OH
    species[5] =
      -3.225449390000000e-03 +
      T * (1.305529382000000e-05 +
           T * (-1.739560929000000e-08 + T * (8.249495160000000e-12)));
    // species 6: HO2
    species[6] =
      -4.749120510000000e-03 +
      T * (4.231657820000000e-05 +
           T * (-7.282916820000000e-08 + T * (3.716900496000000e-11)));
    // species 7: H2O2
    species[7] =
      +6.569225810000000e-03 +
      T * (-2.970025160000000e-07 +
           T * (-1.387741656000000e-08 + T * (9.886059000000001e-12)));
    // species 8: N2
    species[8] =
      +1.408240000000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779420000000000e-12)));
  } else {
    // species 0: H2
    species[0] =
      +7.000644110000000e-04 +
      T * (-1.126765738000000e-07 +
           T * (-2.769473454000000e-11 + T * (6.331007160000000e-15)));
    // species 1: O2
    species[1] =
      +6.135196890000000e-04 +
      T * (-2.517683980000000e-07 +
           T * (5.325844440000000e-11 + T * (-4.545741240000000e-15)));
    // species 2: H2O
    species[2] =
      +3.056292890000000e-03 +
      T * (-1.746052022000000e-06 +
           T * (3.602989170000000e-10 + T * (-2.556647148000000e-14)));
    // species 4: O
    species[4] =
      -2.755061910000000e-05 +
      T * (-6.205606700000000e-09 +
           T * (1.365320226000000e-11 + T * (-1.747220600000000e-15)));
    // species 5: OH
    species[5] =
      +1.056504480000000e-03 +
      T * (-5.181655160000000e-07 +
           T * (9.156560220000000e-11 + T * (-5.327835040000000e-15)));
    // species 6: HO2
    species[6] =
      +2.239820130000000e-03 +
      T * (-1.267316300000000e-06 +
           T * (3.427391100000000e-10 + T * (-4.316341400000000e-14)));
    // species 7: H2O2
    species[7] =
      +4.336136390000000e-03 +
      T * (-2.949377640000000e-06 +
           T * (7.046710710000001e-10 + T * (-5.726614240000001e-14)));
    // species 8: N2
    species[8] =
      +1.487977000000000e-03 +
      T * (-1.136952200000000e-06 +
           T * (3.029112000000000e-10 + T * (-2.701340400000000e-14)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[9]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 9; ++id) {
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
  // species 3: H
  result += y[3] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result +=
      y[0] *
      (+(+3.298124310000000e+00 - Shift) +
       T * (8.249441740000000e-04 +
            T * (-8.143015290000000e-07 +
                 T * (-9.475434330000001e-11 + T * (4.134872240000000e-13))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.212936400000000e+00 - Shift) +
       T * (1.127486350000000e-03 +
            T * (-5.756150470000000e-07 +
                 T * (1.313877230000000e-09 + T * (-8.768553920000000e-13))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+3.386842490000000e+00 - Shift) +
       T * (3.474982460000000e-03 +
            T * (-6.354696330000000e-06 +
                 T * (6.968581270000000e-09 + T * (-2.506588470000000e-12))))) *
      0.0555092978073827;
    // species 4: O
    result +=
      y[4] *
      (+(+2.946428780000000e+00 - Shift) +
       T * (-1.638166490000000e-03 +
            T * (2.421031700000000e-06 +
                 T * (-1.602843190000000e-09 + T * (3.890696360000000e-13))))) *
      0.0625039064941559;
    // species 5: OH
    result +=
      y[5] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280;
    // species 7: H2O2
    result +=
      y[7] *
      (+(+3.388753650000000e+00 - Shift) +
       T * (6.569225810000000e-03 +
            T * (-1.485012580000000e-07 +
                 T * (-4.625805520000000e-09 + T * (2.471514750000000e-12))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.991423370000000e+00 - Shift) +
       T * (7.000644110000000e-04 +
            T * (-5.633828690000000e-08 +
                 T * (-9.231578180000001e-12 + T * (1.582751790000000e-15))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.697578190000000e+00 - Shift) +
       T * (6.135196890000000e-04 +
            T * (-1.258841990000000e-07 +
                 T * (1.775281480000000e-11 + T * (-1.136435310000000e-15))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+2.672145610000000e+00 - Shift) +
       T * (3.056292890000000e-03 +
            T * (-8.730260110000000e-07 +
                 T * (1.200996390000000e-10 + T * (-6.391617870000000e-15))))) *
      0.0555092978073827;
    // species 4: O
    result +=
      y[4] *
      (+(+2.542059660000000e+00 - Shift) +
       T * (-2.755061910000000e-05 +
            T * (-3.102803350000000e-09 +
                 T * (4.551067420000000e-12 + T * (-4.368051500000000e-16))))) *
      0.0625039064941559;
    // species 5: OH
    result +=
      y[5] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280;
    // species 7: H2O2
    result +=
      y[7] *
      (+(+4.573166850000000e+00 - Shift) +
       T * (4.336136390000000e-03 +
            T * (-1.474688820000000e-06 +
                 T * (2.348903570000000e-10 + T * (-1.431653560000000e-14))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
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
  amrex::Real cvor[9]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 9; ++id) {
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
  amrex::Real hml[9];                        //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 9; ++id) {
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
  // species 3: H
  result += y[3] *
            (+(+2.500000000000000e+00 - Shift) + 2.547162700000000e+04 * invT) *
            0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result +=
      y[0] *
      (+(+3.298124310000000e+00 - Shift) - 1.012520870000000e+03 * invT +
       T * (4.124720870000000e-04 +
            T * (-2.714338430000000e-07 +
                 T * (-2.368858582500000e-11 + T * (8.269744480000000e-14))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.212936400000000e+00 - Shift) - 1.005249020000000e+03 * invT +
       T * (5.637431750000000e-04 +
            T * (-1.918716823333333e-07 +
                 T * (3.284693075000000e-10 + T * (-1.753710784000000e-13))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+3.386842490000000e+00 - Shift) - 3.020811330000000e+04 * invT +
       T * (1.737491230000000e-03 +
            T * (-2.118232110000000e-06 +
                 T * (1.742145317500000e-09 + T * (-5.013176940000000e-13))))) *
      0.0555092978073827;
    // species 4: O
    result +=
      y[4] *
      (+(+2.946428780000000e+00 - Shift) + 2.914764450000000e+04 * invT +
       T * (-8.190832450000000e-04 +
            T * (8.070105666666667e-07 +
                 T * (-4.007107975000000e-10 + T * (7.781392720000000e-14))))) *
      0.0625039064941559;
    // species 5: OH
    result +=
      y[5] *
      (+(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280;
    // species 7: H2O2
    result +=
      y[7] *
      (+(+3.388753650000000e+00 - Shift) - 1.766314650000000e+04 * invT +
       T * (3.284612905000000e-03 +
            T * (-4.950041933333333e-08 +
                 T * (-1.156451380000000e-09 + T * (4.943029500000000e-13))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.991423370000000e+00 - Shift) - 8.350339970000000e+02 * invT +
       T * (3.500322055000000e-04 +
            T * (-1.877942896666667e-08 +
                 T * (-2.307894545000000e-12 + T * (3.165503580000000e-16))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.697578190000000e+00 - Shift) - 1.233930180000000e+03 * invT +
       T * (3.067598445000000e-04 +
            T * (-4.196139966666666e-08 +
                 T * (4.438203700000000e-12 + T * (-2.272870620000000e-16))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+2.672145610000000e+00 - Shift) - 2.989920900000000e+04 * invT +
       T * (1.528146445000000e-03 +
            T * (-2.910086703333333e-07 +
                 T * (3.002490975000000e-11 + T * (-1.278323574000000e-15))))) *
      0.0555092978073827;
    // species 4: O
    result +=
      y[4] *
      (+(+2.542059660000000e+00 - Shift) + 2.923080270000000e+04 * invT +
       T * (-1.377530955000000e-05 +
            T * (-1.034267783333333e-09 +
                 T * (1.137766855000000e-12 + T * (-8.736102999999999e-17))))) *
      0.0625039064941559;
    // species 5: OH
    result +=
      y[5] *
      (+(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280;
    // species 7: H2O2
    result +=
      y[7] *
      (+(+4.573166850000000e+00 - Shift) - 1.800696090000000e+04 * invT +
       T * (2.168068195000000e-03 +
            T * (-4.915629400000000e-07 +
                 T * (5.872258925000001e-11 + T * (-2.863307120000000e-15))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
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
  amrex::Real uml[9];                        //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 9; ++id) {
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
  // species 3: H
  result_mean +=
    y[3] * (+(+2.500000000000000e+00 - Shift) + 2.547162700000000e+04 * invT) *
    0.9920634920634921;
  result_cap += y[3] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result_mean +=
      y[0] *
      (+(+3.298124310000000e+00 - Shift) - 1.012520870000000e+03 * invT +
       T * (4.124720870000000e-04 +
            T * (-2.714338430000000e-07 +
                 T * (-2.368858582500000e-11 + T * (8.269744480000000e-14))))) *
      0.4960317460317460;
    result_cap +=
      y[0] *
      (+(+3.298124310000000e+00 - Shift) +
       T * (8.249441740000000e-04 +
            T * (-8.143015290000000e-07 +
                 T * (-9.475434330000001e-11 + T * (4.134872240000000e-13))))) *
      0.4960317460317460;
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.212936400000000e+00 - Shift) - 1.005249020000000e+03 * invT +
       T * (5.637431750000000e-04 +
            T * (-1.918716823333333e-07 +
                 T * (3.284693075000000e-10 + T * (-1.753710784000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.212936400000000e+00 - Shift) +
       T * (1.127486350000000e-03 +
            T * (-5.756150470000000e-07 +
                 T * (1.313877230000000e-09 + T * (-8.768553920000000e-13))))) *
      0.0312519532470779;
    // species 2: H2O
    result_mean +=
      y[2] *
      (+(+3.386842490000000e+00 - Shift) - 3.020811330000000e+04 * invT +
       T * (1.737491230000000e-03 +
            T * (-2.118232110000000e-06 +
                 T * (1.742145317500000e-09 + T * (-5.013176940000000e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[2] *
      (+(+3.386842490000000e+00 - Shift) +
       T * (3.474982460000000e-03 +
            T * (-6.354696330000000e-06 +
                 T * (6.968581270000000e-09 + T * (-2.506588470000000e-12))))) *
      0.0555092978073827;
    // species 4: O
    result_mean +=
      y[4] *
      (+(+2.946428780000000e+00 - Shift) + 2.914764450000000e+04 * invT +
       T * (-8.190832450000000e-04 +
            T * (8.070105666666667e-07 +
                 T * (-4.007107975000000e-10 + T * (7.781392720000000e-14))))) *
      0.0625039064941559;
    result_cap +=
      y[4] *
      (+(+2.946428780000000e+00 - Shift) +
       T * (-1.638166490000000e-03 +
            T * (2.421031700000000e-06 +
                 T * (-1.602843190000000e-09 + T * (3.890696360000000e-13))))) *
      0.0625039064941559;
    // species 5: OH
    result_mean +=
      y[5] *
      (+(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120;
    result_cap +=
      y[5] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    // species 6: HO2
    result_mean +=
      y[6] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280;
    result_cap +=
      y[6] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280;
    // species 7: H2O2
    result_mean +=
      y[7] *
      (+(+3.388753650000000e+00 - Shift) - 1.766314650000000e+04 * invT +
       T * (3.284612905000000e-03 +
            T * (-4.950041933333333e-08 +
                 T * (-1.156451380000000e-09 + T * (4.943029500000000e-13))))) *
      0.0293996589639560;
    result_cap +=
      y[7] *
      (+(+3.388753650000000e+00 - Shift) +
       T * (6.569225810000000e-03 +
            T * (-1.485012580000000e-07 +
                 T * (-4.625805520000000e-09 + T * (2.471514750000000e-12))))) *
      0.0293996589639560;
    // species 8: N2
    result_mean +=
      y[8] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[8] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
  } else {
    // species 0: H2
    result_mean +=
      y[0] *
      (+(+2.991423370000000e+00 - Shift) - 8.350339970000000e+02 * invT +
       T * (3.500322055000000e-04 +
            T * (-1.877942896666667e-08 +
                 T * (-2.307894545000000e-12 + T * (3.165503580000000e-16))))) *
      0.4960317460317460;
    result_cap +=
      y[0] *
      (+(+2.991423370000000e+00 - Shift) +
       T * (7.000644110000000e-04 +
            T * (-5.633828690000000e-08 +
                 T * (-9.231578180000001e-12 + T * (1.582751790000000e-15))))) *
      0.4960317460317460;
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.697578190000000e+00 - Shift) - 1.233930180000000e+03 * invT +
       T * (3.067598445000000e-04 +
            T * (-4.196139966666666e-08 +
                 T * (4.438203700000000e-12 + T * (-2.272870620000000e-16))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.697578190000000e+00 - Shift) +
       T * (6.135196890000000e-04 +
            T * (-1.258841990000000e-07 +
                 T * (1.775281480000000e-11 + T * (-1.136435310000000e-15))))) *
      0.0312519532470779;
    // species 2: H2O
    result_mean +=
      y[2] *
      (+(+2.672145610000000e+00 - Shift) - 2.989920900000000e+04 * invT +
       T * (1.528146445000000e-03 +
            T * (-2.910086703333333e-07 +
                 T * (3.002490975000000e-11 + T * (-1.278323574000000e-15))))) *
      0.0555092978073827;
    result_cap +=
      y[2] *
      (+(+2.672145610000000e+00 - Shift) +
       T * (3.056292890000000e-03 +
            T * (-8.730260110000000e-07 +
                 T * (1.200996390000000e-10 + T * (-6.391617870000000e-15))))) *
      0.0555092978073827;
    // species 4: O
    result_mean +=
      y[4] *
      (+(+2.542059660000000e+00 - Shift) + 2.923080270000000e+04 * invT +
       T * (-1.377530955000000e-05 +
            T * (-1.034267783333333e-09 +
                 T * (1.137766855000000e-12 + T * (-8.736102999999999e-17))))) *
      0.0625039064941559;
    result_cap +=
      y[4] *
      (+(+2.542059660000000e+00 - Shift) +
       T * (-2.755061910000000e-05 +
            T * (-3.102803350000000e-09 +
                 T * (4.551067420000000e-12 + T * (-4.368051500000000e-16))))) *
      0.0625039064941559;
    // species 5: OH
    result_mean +=
      y[5] *
      (+(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120;
    result_cap +=
      y[5] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    // species 6: HO2
    result_mean +=
      y[6] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280;
    result_cap +=
      y[6] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280;
    // species 7: H2O2
    result_mean +=
      y[7] *
      (+(+4.573166850000000e+00 - Shift) - 1.800696090000000e+04 * invT +
       T * (2.168068195000000e-03 +
            T * (-4.915629400000000e-07 +
                 T * (5.872258925000001e-11 + T * (-2.863307120000000e-15))))) *
      0.0293996589639560;
    result_cap +=
      y[7] *
      (+(+4.573166850000000e+00 - Shift) +
       T * (4.336136390000000e-03 +
            T * (-1.474688820000000e-06 +
                 T * (2.348903570000000e-10 + T * (-1.431653560000000e-14))))) *
      0.0293996589639560;
    // species 8: N2
    result_mean +=
      y[8] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[8] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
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
  amrex::Real sor[9]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 9; ++id) {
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
  amrex::Real sor[9];  //  temporary storage
  amrex::Real x[9];    //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 9; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (2.0160000000000000e+00 * YOW);
  x[1] = y[1] / (3.1998000000000001e+01 * YOW);
  x[2] = y[2] / (1.8015000000000001e+01 * YOW);
  x[3] = y[3] / (1.0080000000000000e+00 * YOW);
  x[4] = y[4] / (1.5999000000000001e+01 * YOW);
  x[5] = y[5] / (1.7007000000000001e+01 * YOW);
  x[6] = y[6] / (3.3006000000000000e+01 * YOW);
  x[7] = y[7] / (3.4014000000000003e+01 * YOW);
  x[8] = y[8] / (2.8013999999999999e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 9; i++) {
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
  const amrex::Real tmax = 3500.0; // min upper bound for thermo def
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
  const amrex::Real tmax = 3500.0; // min upper bound for thermo def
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
  XW += x[0] * 2.0160000000000000e+00;     // H2
  XW += x[1] * 3.1998000000000001e+01;     // O2
  XW += x[2] * 1.8015000000000001e+01;     // H2O
  XW += x[3] * 1.0080000000000000e+00;     // H
  XW += x[4] * 1.5999000000000001e+01;     // O
  XW += x[5] * 1.7007000000000001e+01;     // OH
  XW += x[6] * 3.3006000000000000e+01;     // HO2
  XW += x[7] * 3.4014000000000003e+01;     // H2O2
  XW += x[8] * 2.8013999999999999e+01;     // N2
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

  for (int i = 0; i < 9; i++) {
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
  W += c[0] * 2.0160000000000000e+00; // H2
  W += c[1] * 3.1998000000000001e+01; // O2
  W += c[2] * 1.8015000000000001e+01; // H2O
  W += c[3] * 1.0080000000000000e+00; // H
  W += c[4] * 1.5999000000000001e+01; // O
  W += c[5] * 1.7007000000000001e+01; // OH
  W += c[6] * 3.3006000000000000e+01; // HO2
  W += c[7] * 3.4014000000000003e+01; // H2O2
  W += c[8] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 9; ++id) {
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
  XW += x[0] * 2.0160000000000000e+00;       // H2
  XW += x[1] * 3.1998000000000001e+01;       // O2
  XW += x[2] * 1.8015000000000001e+01;       // H2O
  XW += x[3] * 1.0080000000000000e+00;       // H
  XW += x[4] * 1.5999000000000001e+01;       // O
  XW += x[5] * 1.7007000000000001e+01;       // OH
  XW += x[6] * 3.3006000000000000e+01;       // HO2
  XW += x[7] * 3.4014000000000003e+01;       // H2O2
  XW += x[8] * 2.8013999999999999e+01;       // N2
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

  for (int i = 0; i < 9; i++) {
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
  W += c[0] * 2.0160000000000000e+00; // H2
  W += c[1] * 3.1998000000000001e+01; // O2
  W += c[2] * 1.8015000000000001e+01; // H2O
  W += c[3] * 1.0080000000000000e+00; // H
  W += c[4] * 1.5999000000000001e+01; // O
  W += c[5] * 1.7007000000000001e+01; // OH
  W += c[6] * 3.3006000000000000e+01; // HO2
  W += c[7] * 3.4014000000000003e+01; // H2O2
  W += c[8] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 9; ++id) {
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

  for (int i = 0; i < 9; i++) {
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
  XW += x[0] * 2.0160000000000000e+00; // H2
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 1.0080000000000000e+00; // H
  XW += x[4] * 1.5999000000000001e+01; // O
  XW += x[5] * 1.7007000000000001e+01; // OH
  XW += x[6] * 3.3006000000000000e+01; // HO2
  XW += x[7] * 3.4014000000000003e+01; // H2O2
  XW += x[8] * 2.8013999999999999e+01; // N2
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
  W += c[0] * 2.0160000000000000e+00; // H2
  W += c[1] * 3.1998000000000001e+01; // O2
  W += c[2] * 1.8015000000000001e+01; // H2O
  W += c[3] * 1.0080000000000000e+00; // H
  W += c[4] * 1.5999000000000001e+01; // O
  W += c[5] * 1.7007000000000001e+01; // OH
  W += c[6] * 3.3006000000000000e+01; // HO2
  W += c[7] * 3.4014000000000003e+01; // H2O2
  W += c[8] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 9; ++id) {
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

  for (int i = 0; i < 9; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 9; i++) {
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
  for (int i = 0; i < 9; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 9; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 9; i++) {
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

  for (int i = 0; i < 9; i++) {
    c[i] = rho * y[i] * imw(i);
  }
}

// convert x[species] (mole fracs) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTY(const amrex::Real x[], amrex::Real y[])
{
  amrex::Real XW = 0; // See Eq 4, 9 in CK Manual
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00; // H2
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 1.0080000000000000e+00; // H
  XW += x[4] * 1.5999000000000001e+01; // O
  XW += x[5] * 1.7007000000000001e+01; // OH
  XW += x[6] * 3.3006000000000000e+01; // HO2
  XW += x[7] * 3.4014000000000003e+01; // H2O2
  XW += x[8] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 2.0160000000000000e+00 * XWinv;
  y[1] = x[1] * 3.1998000000000001e+01 * XWinv;
  y[2] = x[2] * 1.8015000000000001e+01 * XWinv;
  y[3] = x[3] * 1.0080000000000000e+00 * XWinv;
  y[4] = x[4] * 1.5999000000000001e+01 * XWinv;
  y[5] = x[5] * 1.7007000000000001e+01 * XWinv;
  y[6] = x[6] * 3.3006000000000000e+01 * XWinv;
  y[7] = x[7] * 3.4014000000000003e+01 * XWinv;
  y[8] = x[8] * 2.8013999999999999e+01 * XWinv;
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
  for (int id = 0; id < 9; ++id) {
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
  XW += x[0] * 2.0160000000000000e+00; // H2
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 1.0080000000000000e+00; // H
  XW += x[4] * 1.5999000000000001e+01; // O
  XW += x[5] * 1.7007000000000001e+01; // OH
  XW += x[6] * 3.3006000000000000e+01; // HO2
  XW += x[7] * 3.4014000000000003e+01; // H2O2
  XW += x[8] * 2.8013999999999999e+01; // N2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 9; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 9; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 9; ++id) {
    x[id] = c[id] * sumCinv;
  }
}

// convert c[species] (molar conc) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTY(const amrex::Real c[], amrex::Real y[])
{
  amrex::Real CW = 0; // See Eq 12 in CK Manual
  // compute denominator in eq 12 first
  CW += c[0] * 2.0160000000000000e+00; // H2
  CW += c[1] * 3.1998000000000001e+01; // O2
  CW += c[2] * 1.8015000000000001e+01; // H2O
  CW += c[3] * 1.0080000000000000e+00; // H
  CW += c[4] * 1.5999000000000001e+01; // O
  CW += c[5] * 1.7007000000000001e+01; // OH
  CW += c[6] * 3.3006000000000000e+01; // HO2
  CW += c[7] * 3.4014000000000003e+01; // H2O2
  CW += c[8] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 2.0160000000000000e+00 * CWinv;
  y[1] = c[1] * 3.1998000000000001e+01 * CWinv;
  y[2] = c[2] * 1.8015000000000001e+01 * CWinv;
  y[3] = c[3] * 1.0080000000000000e+00 * CWinv;
  y[4] = c[4] * 1.5999000000000001e+01 * CWinv;
  y[5] = c[5] * 1.7007000000000001e+01 * CWinv;
  y[6] = c[6] * 3.3006000000000000e+01 * CWinv;
  y[7] = c[7] * 3.4014000000000003e+01 * CWinv;
  y[8] = c[8] * 2.8013999999999999e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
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
  for (int id = 0; id < 9; ++id) {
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
  for (int id = 0; id < 9; ++id) {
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
  for (int id = 0; id < 9; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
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
  cvms[0] *= 4.124237409798234e+07; // H2
  cvms[1] *= 2.598431970171023e+06; // O2
  cvms[2] *= 4.615299815794193e+06; // H2O
  cvms[3] *= 8.248474819596468e+07; // H
  cvms[4] *= 5.196863940342046e+06; // O
  cvms[5] *= 4.888847308845322e+06; // OH
  cvms[6] *= 2.519076112874398e+06; // HO2
  cvms[7] *= 2.444423654422661e+06; // H2O2
  cvms[8] *= 2.967966951578939e+06; // N2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 4.124237409798234e+07; // H2
  cpms[1] *= 2.598431970171023e+06; // O2
  cpms[2] *= 4.615299815794193e+06; // H2O
  cpms[3] *= 8.248474819596468e+07; // H
  cpms[4] *= 5.196863940342046e+06; // O
  cpms[5] *= 4.888847308845322e+06; // OH
  cpms[6] *= 2.519076112874398e+06; // HO2
  cpms[7] *= 2.444423654422661e+06; // H2O2
  cpms[8] *= 2.967966951578939e+06; // N2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 9; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 9; i++) {
    hms[i] *= RT * imw(i);
  }
}

// Returns the entropies in mass units (Eq 28.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSMS(const amrex::Real T, amrex::Real sms[])
{
  speciesEntropy(sms, T);
  // multiply by R/molecularweight
  sms[0] *= 4.124237409798234e+07; // H2
  sms[1] *= 2.598431970171023e+06; // O2
  sms[2] *= 4.615299815794193e+06; // H2O
  sms[3] *= 8.248474819596468e+07; // H
  sms[4] *= 5.196863940342046e+06; // O
  sms[5] *= 4.888847308845322e+06; // OH
  sms[6] *= 2.519076112874398e+06; // HO2
  sms[7] *= 2.444423654422661e+06; // H2O2
  sms[8] *= 2.967966951578939e+06; // N2
}

// GPU version of productionRate: no more use of thermo namespace vectors
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
comp_qfqr(
  amrex::Real* qf,
  amrex::Real* qr,
  const amrex::Real* sc,
  const amrex::Real* /*sc_qss*/,
  const amrex::Real T,
  const amrex::Real invT,
  [[maybe_unused]] const amrex::Real logT)
{

  // reaction 8: H + O2 (+M) <=> HO2 (+M)
  qf[0] = sc[1] * sc[3];
  qr[0] = sc[6];

  // reaction 15: H2O2 (+M) <=> 2 OH (+M)
  qf[1] = sc[7];
  qr[1] = (sc[5] * sc[5]);

  // reaction 4: H2 + M <=> 2 H + M
  qf[2] = sc[0];
  qr[2] = (sc[3] * sc[3]);

  // reaction 5: 2 O + M <=> O2 + M
  qf[3] = (sc[4] * sc[4]);
  qr[3] = sc[1];

  // reaction 6: H + O + M <=> OH + M
  qf[4] = sc[3] * sc[4];
  qr[4] = sc[5];

  // reaction 7: H + OH + M <=> H2O + M
  qf[5] = sc[3] * sc[5];
  qr[5] = sc[2];

  // reaction 0: H + O2 <=> O + OH
  qf[6] = sc[1] * sc[3];
  qr[6] = sc[4] * sc[5];

  // reaction 1: H2 + O <=> H + OH
  qf[7] = sc[0] * sc[4];
  qr[7] = sc[3] * sc[5];

  // reaction 2: H2 + OH <=> H + H2O
  qf[8] = sc[0] * sc[5];
  qr[8] = sc[2] * sc[3];

  // reaction 3: H2O + O <=> 2 OH
  qf[9] = sc[2] * sc[4];
  qr[9] = (sc[5] * sc[5]);

  // reaction 9: H + HO2 <=> H2 + O2
  qf[10] = sc[3] * sc[6];
  qr[10] = sc[0] * sc[1];

  // reaction 10: H + HO2 <=> 2 OH
  qf[11] = sc[3] * sc[6];
  qr[11] = (sc[5] * sc[5]);

  // reaction 11: HO2 + O <=> O2 + OH
  qf[12] = sc[4] * sc[6];
  qr[12] = sc[1] * sc[5];

  // reaction 12: HO2 + OH <=> H2O + O2
  qf[13] = sc[5] * sc[6];
  qr[13] = sc[1] * sc[2];

  // reaction 13: 2 HO2 <=> H2O2 + O2
  qf[14] = (sc[6] * sc[6]);
  qr[14] = sc[1] * sc[7];

  // reaction 14: 2 HO2 <=> H2O2 + O2
  qf[15] = (sc[6] * sc[6]);
  qr[15] = sc[1] * sc[7];

  // reaction 16: H + H2O2 <=> H2O + OH
  qf[16] = sc[3] * sc[7];
  qr[16] = sc[2] * sc[5];

  // reaction 17: H + H2O2 <=> H2 + HO2
  qf[17] = sc[3] * sc[7];
  qr[17] = sc[0] * sc[6];

  // reaction 18: H2O2 + O <=> HO2 + OH
  qf[18] = sc[4] * sc[7];
  qr[18] = sc[5] * sc[6];

  // reaction 19: H2O2 + OH <=> H2O + HO2
  qf[19] = sc[5] * sc[7];
  qr[19] = sc[2] * sc[6];

  // reaction 20: H2O2 + OH <=> H2O + HO2
  qf[20] = sc[5] * sc[7];
  qr[20] = sc[2] * sc[6];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 9; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (1.5) * sc[0] + (11) * sc[2];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  // compute the Gibbs free energy
  amrex::Real g_RT[9];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[9] = {}, inv_ge[9] = {};
  if (kc_fast) {
    for (int i = 0; i < 9; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] amrex::Real refCinv = 1 / refC;

  // Evaluate the kfs
  [[maybe_unused]] amrex::Real k_f, Corr;

  // reaction 0:  H + O2 <=> O + OH
  k_f = 3547000000.0 * exp((-0.406) * logT - (8352.94103654601) * invT);
  qf[6] *= k_f;
  qr[6] *= k_f * (kc_fast ? (inv_ge[5] * ge[1] * ge[3] * inv_ge[4])
                          : exp(-(g_RT[1] + g_RT[3] - g_RT[4] - g_RT[5])));
  // reaction 1:  H2 + O <=> H + OH
  k_f = 0.0508 * exp((2.67) * logT - (3165.25086570724) * invT);
  qf[7] *= k_f;
  qr[7] *= k_f * (kc_fast ? (ge[0] * inv_ge[5] * ge[4] * inv_ge[3])
                          : exp(-(g_RT[0] - g_RT[3] + g_RT[4] - g_RT[5])));
  // reaction 2:  H2 + OH <=> H + H2O
  k_f = 216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[8] *= k_f;
  qr[8] *= k_f * (kc_fast ? (ge[0] * ge[5] * inv_ge[3] * inv_ge[2])
                          : exp(-(g_RT[0] - g_RT[2] - g_RT[3] + g_RT[5])));
  // reaction 3:  H2O + O <=> 2 OH
  k_f = 2.97 * exp((2.02) * logT - (6743.14174888346) * invT);
  qf[9] *= k_f;
  qr[9] *= k_f * (kc_fast ? (inv_ge[5] * inv_ge[5] * ge[4] * ge[2])
                          : exp(-(g_RT[2] + g_RT[4] - 2.000000 * g_RT[5])));
  // reaction 4:  H2 + M <=> 2 H + M
  k_f = 45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
  Corr = tb0;
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[0] * inv_ge[3] * inv_ge[3])
                    : exp(-(g_RT[0] - 2.000000 * g_RT[3]))) *
           (refCinv);
  // reaction 5:  2 O + M <=> O2 + M
  k_f = 6165.0 * exp((-0.5) * logT);
  Corr = tb0;
  qf[3] *= Corr * k_f;
  qr[3] *= Corr * k_f *
           (kc_fast ? (inv_ge[1] * ge[4] * ge[4])
                    : exp(-(-g_RT[1] + 2.000000 * g_RT[4]))) *
           (refC);
  // reaction 6:  H + O + M <=> OH + M
  k_f = 4714000.0 * (invT);
  Corr = tb0;
  qf[4] *= Corr * k_f;
  qr[4] *= Corr * k_f *
           (kc_fast ? (inv_ge[5] * ge[3] * ge[4])
                    : exp(-(g_RT[3] + g_RT[4] - g_RT[5]))) *
           (refC);
  // reaction 7:  H + OH + M <=> H2O + M
  k_f = 38000000000.0 * (invT * invT);
  Corr = tb0;
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (ge[5] * ge[3] * inv_ge[2])
                    : exp(-(-g_RT[2] + g_RT[3] + g_RT[5]))) *
           (refC);
  // reaction 8:  H + O2 (+M) <=> HO2 (+M)
  k_f = 1475000.0 * exp((0.6) * logT);
  Corr = mixture + sc[0] + (-0.22) * sc[1] + (10) * sc[2];
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (6.067483525056209) + (-2.32) * logT -
                               (264.08961118015225) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(0.8);
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[0] *= Corr * k_f;
  qr[0] *= Corr * k_f *
           (kc_fast ? (ge[1] * inv_ge[6] * ge[3])
                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
           (refC);
  // reaction 9:  H + HO2 <=> H2 + O2
  k_f = 16600000.0 * exp(-(414.149676069484) * invT);
  qf[10] *= k_f;
  qr[10] *= k_f * (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[1] * ge[3])
                           : exp(-(-g_RT[0] - g_RT[1] + g_RT[3] + g_RT[6])));
  // reaction 10:  H + HO2 <=> 2 OH
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  qf[11] *= k_f;
  qr[11] *= k_f * (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[5] * ge[3])
                           : exp(-(g_RT[3] - 2.000000 * g_RT[5] + g_RT[6])));
  // reaction 11:  HO2 + O <=> O2 + OH
  k_f = 32500000.0;
  qf[12] *= k_f;
  qr[12] *= k_f * (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[1] * ge[4])
                           : exp(-(-g_RT[1] + g_RT[4] - g_RT[5] + g_RT[6])));
  // reaction 12:  HO2 + OH <=> H2O + O2
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  qf[13] *= k_f;
  qr[13] *= k_f * (kc_fast ? (ge[5] * inv_ge[1] * ge[6] * inv_ge[2])
                           : exp(-(-g_RT[1] - g_RT[2] + g_RT[5] + g_RT[6])));
  // reaction 13:  2 HO2 <=> H2O2 + O2
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  qf[14] *= k_f;
  qr[14] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[7])
                           : exp(-(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7])));
  // reaction 14:  2 HO2 <=> H2O2 + O2
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  qf[15] *= k_f;
  qr[15] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[7])
                           : exp(-(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7])));
  // reaction 15:  H2O2 (+M) <=> 2 OH (+M)
  k_f = 295100000000000.0 * exp(-(24370.9220073452) * invT);
  {
    const amrex::Real lnPred =
      lntb0 + (-7.805912538829923) - (-1474.4332331513833) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(0.5);
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[1] *= Corr * k_f;
  qr[1] *= Corr * k_f *
           (kc_fast ? (inv_ge[5] * inv_ge[5] * ge[7])
                    : exp(-(-2.000000 * g_RT[5] + g_RT[7]))) *
           (refCinv);
  // reaction 16:  H + H2O2 <=> H2O + OH
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  qf[16] *= k_f;
  qr[16] *= k_f * (kc_fast ? (inv_ge[5] * ge[7] * ge[3] * inv_ge[2])
                           : exp(-(-g_RT[2] + g_RT[3] - g_RT[5] + g_RT[7])));
  // reaction 17:  H + H2O2 <=> H2 + HO2
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f * (kc_fast ? (inv_ge[0] * inv_ge[6] * ge[7] * ge[3])
                           : exp(-(-g_RT[0] + g_RT[3] - g_RT[6] + g_RT[7])));
  // reaction 18:  H2O2 + O <=> HO2 + OH
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  qf[18] *= k_f;
  qr[18] *= k_f * (kc_fast ? (inv_ge[5] * inv_ge[6] * ge[7] * ge[4])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[6] + g_RT[7])));
  // reaction 19:  H2O2 + OH <=> H2O + HO2
  k_f = 1000000.0;
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (ge[5] * inv_ge[6] * ge[7] * inv_ge[2])
                           : exp(-(-g_RT[2] + g_RT[5] - g_RT[6] + g_RT[7])));
  // reaction 20:  H2O2 + OH <=> H2O + HO2
  k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (ge[5] * inv_ge[6] * ge[7] * inv_ge[2])
                           : exp(-(-g_RT[2] + g_RT[5] - g_RT[6] + g_RT[7])));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
productionRate(
  amrex::Real* AMREX_RESTRICT wdot,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;
  [[maybe_unused]] const amrex::Real logT = log(T);

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  const amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] const amrex::Real refCinv = 1 / refC;

  for (int i = 0; i < 9; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 9; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[9];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[9] = {}, inv_ge[9] = {};
  if (kc_fast) {
    for (int i = 0; i < 9; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (1.5) * sc[0] + (11) * sc[2];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  {
    // reaction 8:  H + O2 (+M) <=> HO2 (+M)
    const amrex::Real k_f = 1475000.0 * exp((0.6) * logT);
    amrex::Real Corr = mixture + sc[0] + (-0.22) * sc[1] + (10) * sc[2];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (6.067483525056209) + (-2.32) * logT -
                                 (264.08961118015225) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(0.8);
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[3]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[1] * inv_ge[6] * ge[3])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 15:  H2O2 (+M) <=> 2 OH (+M)
    const amrex::Real k_f = 295100000000000.0 * exp(-(24370.9220073452) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred =
        lntb0 + (-7.805912538829923) - (-1474.4332331513833) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(0.5);
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[5] * inv_ge[5] * ge[7])
                                    : exp(-(-2.000000 * g_RT[5] + g_RT[7]))) *
                           (refCinv) * ((sc[5] * sc[5]));
    const amrex::Real qdot = qf - qr;
    wdot[5] += 2.000000 * qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 4:  H2 + M <=> 2 H + M
    const amrex::Real k_f =
      45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[0]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[0] * inv_ge[3] * inv_ge[3])
                                    : exp(-(g_RT[0] - 2.000000 * g_RT[3]))) *
                           (refCinv) * ((sc[3] * sc[3]));
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += 2.000000 * qdot;
  }

  {
    // reaction 5:  2 O + M <=> O2 + M
    const amrex::Real k_f = 6165.0 * exp((-0.5) * logT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * ((sc[4] * sc[4]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[1] * ge[4] * ge[4])
                                    : exp(-(-g_RT[1] + 2.000000 * g_RT[4]))) *
                           (refC) * (sc[1]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= 2.000000 * qdot;
  }

  {
    // reaction 6:  H + O + M <=> OH + M
    const amrex::Real k_f = 4714000.0 * (invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[3] * sc[4]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[5] * ge[3] * ge[4])
                                    : exp(-(g_RT[3] + g_RT[4] - g_RT[5]))) *
                           (refC) * (sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 7:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 38000000000.0 * (invT * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[3] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[5] * ge[3] * inv_ge[2])
                                    : exp(-(-g_RT[2] + g_RT[3] + g_RT[5]))) *
                           (refC) * (sc[2]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 0:  H + O2 <=> O + OH
    const amrex::Real k_f =
      3547000000.0 * exp((-0.406) * logT - (8352.94103654601) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * ge[1] * ge[3] * inv_ge[4])
               : exp(-(g_RT[1] + g_RT[3] - g_RT[4] - g_RT[5]))) *
      (sc[4] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 1:  H2 + O <=> H + OH
    const amrex::Real k_f =
      0.0508 * exp((2.67) * logT - (3165.25086570724) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[5] * ge[4] * inv_ge[3])
               : exp(-(g_RT[0] - g_RT[3] + g_RT[4] - g_RT[5]))) *
      (sc[3] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 2:  H2 + OH <=> H + H2O
    const amrex::Real k_f =
      216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * ge[5] * inv_ge[3] * inv_ge[2])
               : exp(-(g_RT[0] - g_RT[2] - g_RT[3] + g_RT[5]))) *
      (sc[2] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[2] += qdot;
    wdot[3] += qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 3:  H2O + O <=> 2 OH
    const amrex::Real k_f =
      2.97 * exp((2.02) * logT - (6743.14174888346) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * inv_ge[5] * ge[4] * ge[2])
               : exp(-(g_RT[2] + g_RT[4] - 2.000000 * g_RT[5]))) *
      ((sc[5] * sc[5]));
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] -= qdot;
    wdot[5] += 2.000000 * qdot;
  }

  {
    // reaction 9:  H + HO2 <=> H2 + O2
    const amrex::Real k_f = 16600000.0 * exp(-(414.149676069484) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[1] * ge[3])
               : exp(-(-g_RT[0] - g_RT[1] + g_RT[3] + g_RT[6]))) *
      (sc[0] * sc[1]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] += qdot;
    wdot[3] -= qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 10:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 70790000.0 * exp(-(148.449762382136) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[5] * ge[3])
               : exp(-(g_RT[3] - 2.000000 * g_RT[5] + g_RT[6]))) *
      ((sc[5] * sc[5]));
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[5] += 2.000000 * qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 11:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 32500000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[1] * ge[4])
               : exp(-(-g_RT[1] + g_RT[4] - g_RT[5] + g_RT[6]))) *
      (sc[1] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 12:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[5] * inv_ge[1] * ge[6] * inv_ge[2])
               : exp(-(-g_RT[1] - g_RT[2] + g_RT[5] + g_RT[6]))) *
      (sc[1] * sc[2]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] += qdot;
    wdot[5] -= qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 13:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[7])
               : exp(-(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7]))) *
      (sc[1] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[6] -= 2.000000 * qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 14:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 130000.0 * exp(-(-819.895585929539) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[7])
               : exp(-(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7]))) *
      (sc[1] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[6] -= 2.000000 * qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 16:  H + H2O2 <=> H2O + OH
    const amrex::Real k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * ge[7] * ge[3] * inv_ge[2])
               : exp(-(-g_RT[2] + g_RT[3] - g_RT[5] + g_RT[7]))) *
      (sc[2] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[5] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 17:  H + H2O2 <=> H2 + HO2
    const amrex::Real k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[6] * ge[7] * ge[3])
               : exp(-(-g_RT[0] + g_RT[3] - g_RT[6] + g_RT[7]))) *
      (sc[0] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 18:  H2O2 + O <=> HO2 + OH
    const amrex::Real k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * inv_ge[6] * ge[7] * ge[4])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[6] + g_RT[7]))) *
      (sc[5] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 19:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 1000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[5] * inv_ge[6] * ge[7] * inv_ge[2])
               : exp(-(-g_RT[2] + g_RT[5] - g_RT[6] + g_RT[7]))) *
      (sc[2] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 20:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[5] * inv_ge[6] * ge[7] * inv_ge[2])
               : exp(-(-g_RT[2] + g_RT[5] - g_RT[6] + g_RT[7]))) *
      (sc[2] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 9; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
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
  amrex::Real c[9]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 9; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 9; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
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
  amrex::Real c[9]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 9; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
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
  amrex::Real c[9]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 9; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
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
  amrex::Real c[9];   // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00; // H2
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 1.0080000000000000e+00; // H
  XW += x[4] * 1.5999000000000001e+01; // O
  XW += x[5] * 1.7007000000000001e+01; // OH
  XW += x[6] * 3.3006000000000000e+01; // HO2
  XW += x[7] * 3.4014000000000003e+01; // H2O2
  XW += x[8] * 2.8013999999999999e+01; // N2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 9; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 9; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0; // H2
  kcharge[1] = 0; // O2
  kcharge[2] = 0; // H2O
  kcharge[3] = 0; // H
  kcharge[4] = 0; // O
  kcharge[5] = 0; // OH
  kcharge[6] = 0; // HO2
  kcharge[7] = 0; // H2O2
  kcharge[8] = 0; // N2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[9];
  CKCHRG(kchrg);

  for (int id = 0; id < 9; ++id) {
    zk[id] = 6.02214076e+23 * 1.60217663e-19 * kchrg[id] * imw(id);
  }
}

// the position of a Jacobian entry: in the dense matrix, or in the CSR layout
// of aJacobian or aJacobian_precond
template <bool Precond, bool Csr>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int
jacobian_entry(const int dense, const int full, const int precond)
{
  return !Csr ? dense : (Precond ? precond : full);
}

// the reaction Jacobian, or with Precond an approx to it, dense or with Csr in
// CSR: aJacobian, aJacobian_precond and their _csr forms
template <bool Precond, bool Csr>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_impl(
  amrex::Real* AMREX_RESTRICT J,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T,
  const int consP)
{

#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  constexpr int n_entries = jacobian_entry<Precond, Csr>(100, 92, 90);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[9];
  for (auto& val : wdot) {
    val = 0.0;
  }

  const amrex::Real invT = 1.0 / T;
  const amrex::Real invT2 = invT * invT;
  [[maybe_unused]] const amrex::Real logT = log(T);

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  amrex::Real refC = 101325 / 8.31446261815324 / T;
  [[maybe_unused]] amrex::Real refCinv = 1.0 / refC;

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int k = 0; k < 9; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[9];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[9] = {}, inv_ge[9] = {};
  if (kc_fast) {
    for (int i = 0; i < 9; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[9];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (1.5) * sc[0] + (11) * sc[2];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[9];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 8: H + O2 (+M) <=> HO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[0] + (-0.22) * sc[1] + (10) * sc[2];
  // forward
  phi_f = sc[1] * sc[3];
  k_f = 1475000.0 * exp(0.6 * logT);
  dlnkfdT = 0.6 * invT;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (6.067483525056209) +
         (-2.32) * logT - (264.08961118015225) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -1.72 * invT + (264.089611180152) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = 0.;
  Fcent2 = 0.8;
  Fcent3 = 0.;
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT = 1.0 / Fcent * (-Fcent1 / 1e-30 - Fcent2 / 1e+30);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[3])
                          : exp(g_RT[1] + g_RT[3] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[3]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q; // O2
  wdot[3] -= q; // H
  wdot[6] += q; // HO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[3];
    J[jacobian_entry<Precond, Csr>(11, 11, 11)] -= dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(13, 31, 31)] -= dqdci; // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(16, 61, 61)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(31, 13, 13)] -= dqdci; // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(36, 63, 63)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(61, 16, 16)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(63, 36, 36)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(66, 66, 66)] += dqdci; // dwdot[HO2]/d[HO2]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 10, 10)] -= dqdci; // dwdot[O2]/d[H2]
    J[jacobian_entry<Precond, Csr>(3, 30, 30)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(6, 60, 60)] += dqdci; // dwdot[HO2]/d[H2]
    dqdci = (-0.22) * dcdc_fac + k_f * sc[3];
    J[jacobian_entry<Precond, Csr>(11, 11, 11)] -= dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(13, 31, 31)] -= dqdci; // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(16, 61, 61)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = 10 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(21, 12, 12)] -= dqdci; // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(23, 32, 32)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(26, 62, 62)] += dqdci; // dwdot[HO2]/d[H2O]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(31, 13, 13)] -= dqdci; // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(36, 63, 63)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(61, 16, 16)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(63, 36, 36)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(66, 66, 66)] += dqdci; // dwdot[HO2]/d[HO2]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = 0.78 * dcdc_fac + k_f * sc[3];
    dqdc[2] = 11 * dcdc_fac;
    dqdc[3] = dcdc_fac + k_f * sc[1];
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac - k_r;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    for (int k = 0; k < 9; k++) {
      J[jacobian_entry<Precond, Csr>(10 * k + 1, 10 + k, 10 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 3, 30 + k, 30 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 6, 60 + k, 60 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += dqdT; // dwdot[HO2]/dT

  // reaction 15: H2O2 (+M) <=> 2 OH (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[7];
  k_f = 295100000000000.0 * exp(-(24370.9220073452) * invT);
  dlnkfdT = (24370.9220073452) * invT2;
  // pressure-fall-off
  lnPr = lntb0 + (-7.805912538829923) - (-1474.4332331513833) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = (22896.4887741938) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = 0.;
  Fcent2 = 0.5;
  Fcent3 = 0.;
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT = 1.0 / Fcent * (-Fcent1 / 1e-30 - Fcent2 / 1e+30);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = (sc[5] * sc[5]);
  Kc = refC * (kc_fast ? (ge[5] * ge[5] * inv_ge[7])
                       : exp(-2.000000 * g_RT[5] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7]) + (2.000000 * h_RT[5]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[5] += 2 * q; // OH
  wdot[7] -= q;     // H2O2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = -k_r * 2.000000 * sc[5];
    J[jacobian_entry<Precond, Csr>(55, 55, 55)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(57, 74, 74)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(75, 57, 57)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(77, 76, 76)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  } else if (consP == 1) {
    dqdci = 1.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(5, 50, 50)] += 2 * dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(7, 70, 70)] -= dqdci; // dwdot[H2O2]/d[H2]
    dqdci = 11 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(25, 52, 52)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(27, 72, 72)] -= dqdci; // dwdot[H2O2]/d[H2O]
    dqdci = -k_r * 2.000000 * sc[5];
    J[jacobian_entry<Precond, Csr>(55, 55, 55)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(57, 75, 75)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(75, 57, 57)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(77, 77, 77)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  } else {
    dqdc[0] = 2.5 * dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = 12 * dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac - k_r * 2.000000 * sc[5];
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac + k_f;
    dqdc[8] = dcdc_fac;
    for (int k = 0; k < 9; k++) {
      J[jacobian_entry<Precond, Csr>(10 * k + 5, 50 + k, 50 + k)] +=
        2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 7, 70 + k, 70 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] -= dqdT;     // dwdot[H2O2]/dT

  // reaction 4: H2 + M <=> 2 H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[0];
  k_f = 45770000000000.0 * exp(-1.4 * logT - (52526.0549066012) * invT);
  dlnkfdT = -1.4 * invT + (52526.0549066012) * invT2;
  // reverse
  phi_r = (sc[3] * sc[3]);
  Kc = refC * (kc_fast ? (inv_ge[0] * ge[3] * ge[3])
                       : exp(g_RT[0] - 2.000000 * g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0]) + (2.000000 * h_RT[3]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;     // H2
  wdot[3] += 2 * q; // H
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor + k_f;
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;       // dwdot[H2]/d[H2]
    J[jacobian_entry<Precond, Csr>(3, 30, 30)] += 2 * dqdci; // dwdot[H]/d[H2]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(20, 2, 2)] -= dqdci; // dwdot[H2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(23, 32, 32)] += 2 * dqdci; // dwdot[H]/d[H2O]
    dqdci = -k_r * 2.000000 * sc[3];
    J[jacobian_entry<Precond, Csr>(30, 3, 3)] -= dqdci;       // dwdot[H2]/d[H]
    J[jacobian_entry<Precond, Csr>(33, 33, 33)] += 2 * dqdci; // dwdot[H]/d[H]
  } else {
    dqdc[0] = 2.5 * q_nocor + k_f;
    dqdc[1] = q_nocor;
    dqdc[2] = 12 * q_nocor;
    dqdc[3] = q_nocor - k_r * 2.000000 * sc[3];
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    for (int k = 0; k < 9; k++) {
      J[jacobian_entry<Precond, Csr>(10 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 3, 30 + k, 30 + k)] +=
        2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(90, 9, 9)] -= dqdT;       // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] += 2 * dqdT; // dwdot[H]/dT

  // reaction 5: 2 O + M <=> O2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = (sc[4] * sc[4]);
  k_f = 6165.0 * exp(-0.5 * logT);
  dlnkfdT = -0.5 * invT;
  // reverse
  phi_r = sc[1];
  Kc = refCinv * (kc_fast ? (ge[1] * inv_ge[4] * inv_ge[4])
                          : exp(-g_RT[1] + 2.000000 * g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[4]) + (h_RT[1]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;     // O2
  wdot[4] -= 2 * q; // O
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 10, 10)] += dqdci;      // dwdot[O2]/d[H2]
    J[jacobian_entry<Precond, Csr>(4, 40, 40)] += -2 * dqdci; // dwdot[O]/d[H2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(11, 11, 11)] += dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(14, 41, 41)] += -2 * dqdci; // dwdot[O]/d[O2]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(21, 12, 12)] += dqdci; // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(24, 42, 42)] +=
      -2 * dqdci; // dwdot[O]/d[H2O]
    dqdci = +k_f * 2.000000 * sc[4];
    J[jacobian_entry<Precond, Csr>(41, 14, 14)] += dqdci;      // dwdot[O2]/d[O]
    J[jacobian_entry<Precond, Csr>(44, 44, 44)] += -2 * dqdci; // dwdot[O]/d[O]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor - k_r;
    dqdc[2] = 12 * q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor + k_f * 2.000000 * sc[4];
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    for (int k = 0; k < 9; k++) {
      J[jacobian_entry<Precond, Csr>(10 * k + 1, 10 + k, 10 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 4, 40 + k, 40 + k)] +=
        -2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] += dqdT;      // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] += -2 * dqdT; // dwdot[O]/dT

  // reaction 6: H + O + M <=> OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[3] * sc[4];
  k_f = 4714000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[5];
  Kc = refCinv * (kc_fast ? (ge[5] * inv_ge[3] * inv_ge[4])
                          : exp(g_RT[3] + g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[4]) + (h_RT[5]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q; // H
  wdot[4] -= q; // O
  wdot[5] += q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(3, 30, 30)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(4, 40, 40)] -= dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 50, 50)] += dqdci; // dwdot[OH]/d[H2]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(23, 32, 32)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(24, 42, 42)] -= dqdci; // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(25, 52, 52)] += dqdci; // dwdot[OH]/d[H2O]
    dqdci = +k_f * sc[4];
    J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(34, 43, 43)] -= dqdci; // dwdot[O]/d[H]
    J[jacobian_entry<Precond, Csr>(35, 53, 53)] += dqdci; // dwdot[OH]/d[H]
    dqdci = +k_f * sc[3];
    J[jacobian_entry<Precond, Csr>(43, 34, 34)] -= dqdci; // dwdot[H]/d[O]
    J[jacobian_entry<Precond, Csr>(44, 44, 44)] -= dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(45, 54, 54)] += dqdci; // dwdot[OH]/d[O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(53, 35, 35)] -= dqdci; // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(54, 45, 45)] -= dqdci; // dwdot[O]/d[OH]
    J[jacobian_entry<Precond, Csr>(55, 55, 55)] += dqdci; // dwdot[OH]/d[OH]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = 12 * q_nocor;
    dqdc[3] = q_nocor + k_f * sc[4];
    dqdc[4] = q_nocor + k_f * sc[3];
    dqdc[5] = q_nocor - k_r;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    for (int k = 0; k < 9; k++) {
      J[jacobian_entry<Precond, Csr>(10 * k + 3, 30 + k, 30 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 4, 40 + k, 40 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 5, 50 + k, 50 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdT; // dwdot[OH]/dT

  // reaction 7: H + OH + M <=> H2O + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[3] * sc[5];
  k_f = 38000000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[2];
  Kc = refCinv * (kc_fast ? (inv_ge[5] * inv_ge[3] * ge[2])
                          : exp(-g_RT[2] + g_RT[3] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[5]) + (h_RT[2]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q; // H2O
  wdot[3] -= q; // H
  wdot[5] -= q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(2, 20, 20)] += dqdci; // dwdot[H2O]/d[H2]
    J[jacobian_entry<Precond, Csr>(3, 30, 30)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 50, 50)] -= dqdci; // dwdot[OH]/d[H2]
    dqdci = 11 * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(22, 22, 22)] += dqdci; // dwdot[H2O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(23, 32, 32)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(25, 52, 52)] -= dqdci; // dwdot[OH]/d[H2O]
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(32, 23, 23)] += dqdci; // dwdot[H2O]/d[H]
    J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(35, 53, 53)] -= dqdci; // dwdot[OH]/d[H]
    dqdci = +k_f * sc[3];
    J[jacobian_entry<Precond, Csr>(52, 25, 25)] += dqdci; // dwdot[H2O]/d[OH]
    J[jacobian_entry<Precond, Csr>(53, 35, 35)] -= dqdci; // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(55, 55, 55)] -= dqdci; // dwdot[OH]/d[OH]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = 12 * q_nocor - k_r;
    dqdc[3] = q_nocor + k_f * sc[5];
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor + k_f * sc[3];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    for (int k = 0; k < 9; k++) {
      J[jacobian_entry<Precond, Csr>(10 * k + 2, 20 + k, 20 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 3, 30 + k, 30 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(10 * k + 5, 50 + k, 50 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] -= dqdT; // dwdot[OH]/dT

  // reaction 0: H + O2 <=> O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[3];
  k_f = 3547000000.0 * exp(-0.406 * logT - (8352.94103654601) * invT);
  dlnkfdT = -0.406 * invT + (8352.94103654601) * invT2;
  // reverse
  phi_r = sc[4] * sc[5];
  Kc =
    (kc_fast ? (ge[5] * inv_ge[1] * inv_ge[3] * ge[4])
             : exp(g_RT[1] + g_RT[3] - g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[3]) + (h_RT[4] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // O2
  wdot[3] -= q; // H
  wdot[4] += q; // O
  wdot[5] += q; // OH
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(11, 11, 11)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(13, 31, 31)] -= dqdci; // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(14, 41, 41)] += dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(15, 51, 51)] += dqdci; // dwdot[OH]/d[O2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(31, 13, 13)] -= dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(34, 43, 43)] += dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(35, 53, 53)] += dqdci; // dwdot[OH]/d[H]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(41, 14, 14)] -= dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(43, 34, 34)] -= dqdci; // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 44, 44)] += dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 54, 54)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(51, 15, 15)] -= dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(53, 35, 35)] -= dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(54, 45, 45)] += dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] -= dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] += dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdT;  // dwdot[OH]/dT

  // reaction 1: H2 + O <=> H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[4];
  k_f = 0.0508 * exp(2.67 * logT - (3165.25086570724) * invT);
  dlnkfdT = 2.67 * invT + (3165.25086570724) * invT2;
  // reverse
  phi_r = sc[3] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[5] * inv_ge[4] * ge[3])
             : exp(g_RT[0] - g_RT[3] + g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[4]) + (h_RT[3] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[3] += q; // H
  wdot[4] -= q; // O
  wdot[5] += q; // OH
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 30, 30)] += dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(4, 40, 40)] -= dqdci; // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 50, 50)] += dqdci; // dwdot[OH]/d[H2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(30, 3, 3)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(34, 43, 43)] -= dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(35, 53, 53)] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(40, 4, 4)] -= dqdci;   // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(43, 34, 34)] += dqdci; // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 44, 44)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 54, 54)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(50, 5, 5)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(53, 35, 35)] += dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(54, 45, 45)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(90, 9, 9)] -= dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] += dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] -= dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdT;  // dwdot[OH]/dT

  // reaction 2: H2 + OH <=> H + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[5];
  k_f = 216.0 * exp(1.51 * logT - (1726.04299990077) * invT);
  dlnkfdT = 1.51 * invT + (1726.04299990077) * invT2;
  // reverse
  phi_r = sc[2] * sc[3];
  Kc =
    (kc_fast ? (inv_ge[0] * inv_ge[5] * ge[3] * ge[2])
             : exp(g_RT[0] - g_RT[2] - g_RT[3] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[5]) + (h_RT[2] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[2] += q; // H2O
  wdot[3] += q; // H
  wdot[5] -= q; // OH
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(2, 20, 20)] += dqdci; // dwdot[H2O]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 30, 30)] += dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 50, 50)] -= dqdci; // dwdot[OH]/d[H2]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(20, 2, 2)] -= dqdci;   // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(22, 22, 22)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(23, 32, 32)] += dqdci; // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(25, 52, 52)] -= dqdci; // dwdot[OH]/d[H2O]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(30, 3, 3)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(32, 23, 23)] += dqdci; // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(35, 53, 53)] -= dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(50, 5, 5)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(52, 25, 25)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(53, 35, 35)] += dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(90, 9, 9)] -= dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] += dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] -= dqdT;  // dwdot[OH]/dT

  // reaction 3: H2O + O <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[4];
  k_f = 2.97 * exp(2.02 * logT - (6743.14174888346) * invT);
  dlnkfdT = 2.02 * invT + (6743.14174888346) * invT2;
  // reverse
  phi_r = (sc[5] * sc[5]);
  Kc =
    (kc_fast ? (ge[5] * ge[5] * inv_ge[4] * inv_ge[2])
             : exp(g_RT[2] + g_RT[4] - 2.000000 * g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[4]) + (2.000000 * h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;     // H2O
  wdot[4] -= q;     // O
  wdot[5] += 2 * q; // OH
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(22, 22, 22)] -= dqdci;     // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(24, 42, 42)] -= dqdci;     // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(25, 52, 52)] += 2 * dqdci; // dwdot[OH]/d[H2O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(42, 24, 24)] -= dqdci;     // dwdot[H2O]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 44, 44)] -= dqdci;     // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 54, 54)] += 2 * dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * 2.000000 * sc[5];
  J[jacobian_entry<Precond, Csr>(52, 25, 25)] -= dqdci;     // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(54, 45, 45)] -= dqdci;     // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] -= dqdT;      // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] -= dqdT;      // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += 2 * dqdT;  // dwdot[OH]/dT

  // reaction 9: H + HO2 <=> H2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[6];
  k_f = 16600000.0 * exp(-(414.149676069484) * invT);
  dlnkfdT = (414.149676069484) * invT2;
  // reverse
  phi_r = sc[0] * sc[1];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[6] * ge[1] * inv_ge[3])
             : exp(-g_RT[0] - g_RT[1] + g_RT[3] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[6]) + (h_RT[0] + h_RT[1]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H2
  wdot[1] += q; // O2
  wdot[3] -= q; // H
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 10, 10)] += dqdci; // dwdot[O2]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 30, 30)] -= dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 60, 60)] -= dqdci; // dwdot[HO2]/d[H2]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(10, 1, 1)] += dqdci;   // dwdot[H2]/d[O2]
  J[jacobian_entry<Precond, Csr>(11, 11, 11)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(13, 31, 31)] -= dqdci; // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 61, 61)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(30, 3, 3)] += dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(31, 13, 13)] += dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(36, 63, 63)] -= dqdci; // dwdot[HO2]/d[H]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(60, 6, 6)] += dqdci;   // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(61, 16, 16)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(63, 36, 36)] -= dqdci; // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 9, 9)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 10: H + HO2 <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[6];
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  dlnkfdT = (148.449762382136) * invT2;
  // reverse
  phi_r = (sc[5] * sc[5]);
  Kc =
    (kc_fast ? (ge[5] * inv_ge[6] * ge[5] * inv_ge[3])
             : exp(g_RT[3] - 2.000000 * g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[6]) + (2.000000 * h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;     // H
  wdot[5] += 2 * q; // OH
  wdot[6] -= q;     // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci;     // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(35, 53, 53)] += 2 * dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(36, 63, 63)] -= dqdci;     // dwdot[HO2]/d[H]
  dqdci = -k_r * 2.000000 * sc[5];
  J[jacobian_entry<Precond, Csr>(53, 35, 35)] -= dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(56, 65, 65)] -= dqdci;     // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(63, 36, 36)] -= dqdci;     // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(65, 56, 56)] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] -= dqdci;     // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT;      // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += 2 * dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] -= dqdT;      // dwdot[HO2]/dT

  // reaction 11: HO2 + O <=> O2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[6];
  k_f = 32500000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[5];
  Kc =
    (kc_fast ? (ge[5] * inv_ge[6] * ge[1] * inv_ge[4])
             : exp(-g_RT[1] + g_RT[4] - g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[6]) + (h_RT[1] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[4] -= q; // O
  wdot[5] += q; // OH
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(11, 11, 11)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(14, 41, 41)] -= dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(15, 51, 51)] += dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 61, 61)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(41, 14, 14)] += dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 44, 44)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 54, 54)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(46, 64, 64)] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(51, 15, 15)] += dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(54, 45, 45)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(56, 65, 65)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(61, 16, 16)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(64, 46, 46)] -= dqdci; // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(65, 56, 56)] += dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] -= dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 12: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[6];
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  dlnkfdT = (-250.100108148887) * invT2;
  // reverse
  phi_r = sc[1] * sc[2];
  Kc =
    (kc_fast ? (inv_ge[5] * ge[1] * inv_ge[6] * ge[2])
             : exp(-g_RT[1] - g_RT[2] + g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[6]) + (h_RT[1] + h_RT[2]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[2] += q; // H2O
  wdot[5] -= q; // OH
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(11, 11, 11)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(12, 21, 21)] += dqdci; // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(15, 51, 51)] -= dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 61, 61)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(21, 12, 12)] += dqdci; // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(22, 22, 22)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(25, 52, 52)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(26, 62, 62)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(51, 15, 15)] += dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(52, 25, 25)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(56, 65, 65)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(61, 16, 16)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(62, 26, 26)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(65, 56, 56)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] -= dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 13: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  dlnkfdT = (6029.57645038221) * invT2;
  // reverse
  phi_r = sc[1] * sc[7];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[6] * ge[7])
             : exp(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[1] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;     // O2
  wdot[6] -= 2 * q; // HO2
  wdot[7] += q;     // H2O2
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(11, 11, 11)] += dqdci;      // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 61, 61)] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(17, 71, 70)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(61, 16, 16)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(67, 76, 75)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(71, 17, 17)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(76, 67, 67)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] += dqdT;      // dwdot[H2O2]/dT

  // reaction 14: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  dlnkfdT = (-819.895585929539) * invT2;
  // reverse
  phi_r = sc[1] * sc[7];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[6] * ge[7])
             : exp(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[1] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;     // O2
  wdot[6] -= 2 * q; // HO2
  wdot[7] += q;     // H2O2
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(11, 11, 11)] += dqdci;      // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 61, 61)] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(17, 71, 70)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(61, 16, 16)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(67, 76, 75)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(71, 17, 17)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(76, 67, 67)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 19, 19)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] += dqdT;      // dwdot[H2O2]/dT

  // reaction 16: H + H2O2 <=> H2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  dlnkfdT = (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[2] * sc[5];
  Kc =
    (kc_fast ? (ge[5] * inv_ge[7] * inv_ge[3] * ge[2])
             : exp(-g_RT[2] + g_RT[3] - g_RT[5] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[7]) + (h_RT[2] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q; // H2O
  wdot[3] -= q; // H
  wdot[5] += q; // OH
  wdot[7] -= q; // H2O2
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(22, 22, 22)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(23, 32, 32)] -= dqdci; // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(25, 52, 52)] += dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(27, 72, 71)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(32, 23, 23)] += dqdci; // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(35, 53, 53)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(37, 73, 72)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(52, 25, 25)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(53, 35, 35)] -= dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(57, 75, 74)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(72, 27, 27)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(73, 37, 37)] -= dqdci; // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(75, 57, 57)] += dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] -= dqdT;  // dwdot[H2O2]/dT

  // reaction 17: H + H2O2 <=> H2 + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  dlnkfdT = (4000.59529131519) * invT2;
  // reverse
  phi_r = sc[0] * sc[6];
  Kc =
    (kc_fast ? (ge[0] * ge[6] * inv_ge[7] * inv_ge[3])
             : exp(-g_RT[0] + g_RT[3] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[7]) + (h_RT[0] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H2
  wdot[3] -= q; // H
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 30, 30)] -= dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 60, 60)] += dqdci; // dwdot[HO2]/d[H2]
  J[jacobian_entry<Precond, Csr>(7, 70, 69)] -= dqdci; // dwdot[H2O2]/d[H2]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(30, 3, 3)] += dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 33, 33)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(36, 63, 63)] += dqdci; // dwdot[HO2]/d[H]
  J[jacobian_entry<Precond, Csr>(37, 73, 72)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(60, 6, 6)] += dqdci;   // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(63, 36, 36)] -= dqdci; // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(67, 76, 75)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(70, 7, 7)] += dqdci;   // dwdot[H2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(73, 37, 37)] -= dqdci; // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(76, 67, 67)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 9, 9)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(93, 39, 39)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] -= dqdT;  // dwdot[H2O2]/dT

  // reaction 18: H2O2 + O <=> HO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[7];
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  dlnkfdT = 2 * invT + (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[5] * sc[6];
  Kc =
    (kc_fast ? (ge[5] * ge[6] * inv_ge[7] * inv_ge[4])
             : exp(g_RT[4] - g_RT[5] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[7]) + (h_RT[5] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q; // O
  wdot[5] += q; // OH
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(44, 44, 44)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 54, 54)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(46, 64, 64)] += dqdci; // dwdot[HO2]/d[O]
  J[jacobian_entry<Precond, Csr>(47, 74, 73)] -= dqdci; // dwdot[H2O2]/d[O]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(54, 45, 45)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(56, 65, 65)] += dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(57, 75, 74)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(64, 46, 46)] -= dqdci; // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(65, 56, 56)] += dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(67, 76, 75)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(74, 47, 47)] -= dqdci; // dwdot[O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(75, 57, 57)] += dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(76, 67, 67)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(94, 49, 49)] -= dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] -= dqdT;  // dwdot[H2O2]/dT

  // reaction 19: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[7];
  k_f = 1000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[2] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[7] * ge[2])
             : exp(-g_RT[2] + g_RT[5] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[7]) + (h_RT[2] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q; // H2O
  wdot[5] -= q; // OH
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(22, 22, 22)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(25, 52, 52)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(26, 62, 62)] += dqdci; // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(27, 72, 71)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(52, 25, 25)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(56, 65, 65)] += dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(57, 75, 74)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(62, 26, 26)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(65, 56, 56)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(67, 76, 75)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(72, 27, 27)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(75, 57, 57)] -= dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(76, 67, 67)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] -= dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] -= dqdT;  // dwdot[H2O2]/dT

  // reaction 20: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[7];
  k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
  dlnkfdT = (4809.26908164771) * invT2;
  // reverse
  phi_r = sc[2] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[7] * ge[2])
             : exp(-g_RT[2] + g_RT[5] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[7]) + (h_RT[2] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q; // H2O
  wdot[5] -= q; // OH
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(22, 22, 22)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(25, 52, 52)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(26, 62, 62)] += dqdci; // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(27, 72, 71)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(52, 25, 25)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(55, 55, 55)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(56, 65, 65)] += dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(57, 75, 74)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(62, 26, 26)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(65, 56, 56)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(66, 66, 66)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(67, 76, 75)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(72, 27, 27)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(75, 57, 57)] -= dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(76, 67, 67)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(77, 77, 76)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(92, 29, 29)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] -= dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(96, 69, 68)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(97, 79, 77)] -= dqdT;  // dwdot[H2O2]/dT

  amrex::Real c_R[9], dcRdT[9], e_RT[9];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 9; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 9; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[9];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[19];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[29];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[39];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[49];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[59];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[68];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[77];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[79];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[9];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[19];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[29];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[39];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[49];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[59];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[69];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[79];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[81];
    }
  } else {
    for (int k = 0; k < 9; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[90 + k];
    }
  }

  amrex::Real cmixinv = 1.0 / cmix;
  amrex::Real tmp1 = ehmix * cmixinv;
  amrex::Real tmp3 = cmixinv * T;
  amrex::Real tmp2 = tmp1 * tmp3;
  amrex::Real dehmixdc;
  // dTdot/d[X]
  if constexpr (Csr) {
    if constexpr (Precond) {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[10];
      dehmixdc += eh_RT[2] * J[20];
      dehmixdc += eh_RT[3] * J[30];
      dehmixdc += eh_RT[4] * J[40];
      dehmixdc += eh_RT[5] * J[50];
      dehmixdc += eh_RT[6] * J[60];
      dehmixdc += eh_RT[7] * J[69];
      J[80] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[11];
      dehmixdc += eh_RT[2] * J[21];
      dehmixdc += eh_RT[3] * J[31];
      dehmixdc += eh_RT[4] * J[41];
      dehmixdc += eh_RT[5] * J[51];
      dehmixdc += eh_RT[6] * J[61];
      dehmixdc += eh_RT[7] * J[70];
      J[81] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[12];
      dehmixdc += eh_RT[2] * J[22];
      dehmixdc += eh_RT[3] * J[32];
      dehmixdc += eh_RT[4] * J[42];
      dehmixdc += eh_RT[5] * J[52];
      dehmixdc += eh_RT[6] * J[62];
      dehmixdc += eh_RT[7] * J[71];
      J[82] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[13];
      dehmixdc += eh_RT[2] * J[23];
      dehmixdc += eh_RT[3] * J[33];
      dehmixdc += eh_RT[4] * J[43];
      dehmixdc += eh_RT[5] * J[53];
      dehmixdc += eh_RT[6] * J[63];
      dehmixdc += eh_RT[7] * J[72];
      J[83] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[14];
      dehmixdc += eh_RT[2] * J[24];
      dehmixdc += eh_RT[3] * J[34];
      dehmixdc += eh_RT[4] * J[44];
      dehmixdc += eh_RT[5] * J[54];
      dehmixdc += eh_RT[6] * J[64];
      dehmixdc += eh_RT[7] * J[73];
      J[84] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[2] * J[25];
      dehmixdc += eh_RT[3] * J[35];
      dehmixdc += eh_RT[4] * J[45];
      dehmixdc += eh_RT[5] * J[55];
      dehmixdc += eh_RT[6] * J[65];
      dehmixdc += eh_RT[7] * J[74];
      J[85] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[2] * J[26];
      dehmixdc += eh_RT[3] * J[36];
      dehmixdc += eh_RT[4] * J[46];
      dehmixdc += eh_RT[5] * J[56];
      dehmixdc += eh_RT[6] * J[66];
      dehmixdc += eh_RT[7] * J[75];
      J[86] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[27];
      dehmixdc += eh_RT[3] * J[37];
      dehmixdc += eh_RT[4] * J[47];
      dehmixdc += eh_RT[5] * J[57];
      dehmixdc += eh_RT[6] * J[67];
      dehmixdc += eh_RT[7] * J[76];
      J[87] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[28];
      dehmixdc += eh_RT[3] * J[38];
      dehmixdc += eh_RT[4] * J[48];
      dehmixdc += eh_RT[5] * J[58];
      dehmixdc += eh_RT[8] * J[78];
      J[88] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      // dTdot/dT
      J[89] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[10];
      dehmixdc += eh_RT[2] * J[20];
      dehmixdc += eh_RT[3] * J[30];
      dehmixdc += eh_RT[4] * J[40];
      dehmixdc += eh_RT[5] * J[50];
      dehmixdc += eh_RT[6] * J[60];
      dehmixdc += eh_RT[7] * J[70];
      J[82] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[11];
      dehmixdc += eh_RT[2] * J[21];
      dehmixdc += eh_RT[3] * J[31];
      dehmixdc += eh_RT[4] * J[41];
      dehmixdc += eh_RT[5] * J[51];
      dehmixdc += eh_RT[6] * J[61];
      dehmixdc += eh_RT[7] * J[71];
      J[83] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[12];
      dehmixdc += eh_RT[2] * J[22];
      dehmixdc += eh_RT[3] * J[32];
      dehmixdc += eh_RT[4] * J[42];
      dehmixdc += eh_RT[5] * J[52];
      dehmixdc += eh_RT[6] * J[62];
      dehmixdc += eh_RT[7] * J[72];
      J[84] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[13];
      dehmixdc += eh_RT[2] * J[23];
      dehmixdc += eh_RT[3] * J[33];
      dehmixdc += eh_RT[4] * J[43];
      dehmixdc += eh_RT[5] * J[53];
      dehmixdc += eh_RT[6] * J[63];
      dehmixdc += eh_RT[7] * J[73];
      J[85] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[14];
      dehmixdc += eh_RT[2] * J[24];
      dehmixdc += eh_RT[3] * J[34];
      dehmixdc += eh_RT[4] * J[44];
      dehmixdc += eh_RT[5] * J[54];
      dehmixdc += eh_RT[6] * J[64];
      dehmixdc += eh_RT[7] * J[74];
      J[86] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[2] * J[25];
      dehmixdc += eh_RT[3] * J[35];
      dehmixdc += eh_RT[4] * J[45];
      dehmixdc += eh_RT[5] * J[55];
      dehmixdc += eh_RT[6] * J[65];
      dehmixdc += eh_RT[7] * J[75];
      J[87] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[2] * J[26];
      dehmixdc += eh_RT[3] * J[36];
      dehmixdc += eh_RT[4] * J[46];
      dehmixdc += eh_RT[5] * J[56];
      dehmixdc += eh_RT[6] * J[66];
      dehmixdc += eh_RT[7] * J[76];
      J[88] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[27];
      dehmixdc += eh_RT[3] * J[37];
      dehmixdc += eh_RT[4] * J[47];
      dehmixdc += eh_RT[5] * J[57];
      dehmixdc += eh_RT[6] * J[67];
      dehmixdc += eh_RT[7] * J[77];
      J[89] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[28];
      dehmixdc += eh_RT[3] * J[38];
      dehmixdc += eh_RT[4] * J[48];
      dehmixdc += eh_RT[5] * J[58];
      dehmixdc += eh_RT[6] * J[68];
      dehmixdc += eh_RT[7] * J[78];
      dehmixdc += eh_RT[8] * J[80];
      J[90] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      // dTdot/dT
      J[91] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 9; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 9; ++m) {
        dehmixdc += eh_RT[m] * J[k * 10 + m];
      }
      J[k * 10 + 9] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[99] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
  }
#else
  amrex::Abort();
#endif
}

// compute an approx to the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond(
  amrex::Real* AMREX_RESTRICT J,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T,
  const int HP)
{
  aJacobian_impl<true, false>(J, sc, T, HP);
}

// aJacobian_precond, only the entries in aJacobian_precond_csr_pattern, in
// compressed sparse row (CSR) order
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond_csr(
  amrex::Real* AMREX_RESTRICT Jv,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T,
  const int HP)
{
  aJacobian_impl<true, true>(Jv, sc, T, HP);
}

// the compressed sparse row (CSR) pattern of aJacobian_precond_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_precond_csr, and col_idx holds the column of each. Rows dwdot[k]/dt
// then dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_PRECOND_JAC_ENTRIES = 90;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[11] = {0, 10, 20, 30, 40, 50, 60, 69, 78, 80, 90};
  constexpr int ci[90] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7,
                          8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5,
                          6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3,
                          4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 9, 0, 1, 2,
                          3, 4, 5, 6, 7, 9, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  for (int i = 0; i < 11; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 90; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[9];

  for (int k = 0; k < 9; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 9; k++) {
    J[90 + k] *= 1.e-6;
    J[k * 10 + 9] *= 1.e6;
  }
}

// compute the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian(
  amrex::Real* AMREX_RESTRICT J,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T,
  const int consP)
{
  aJacobian_impl<false, false>(J, sc, T, consP);
}

// aJacobian, only the entries in aJacobian_csr_pattern, in compressed sparse
// row (CSR) order
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_csr(
  amrex::Real* AMREX_RESTRICT Jv,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T,
  const int consP)
{
  aJacobian_impl<false, true>(Jv, sc, T, consP);
}

// the compressed sparse row (CSR) pattern of aJacobian_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_csr, and col_idx holds the column of each. Rows dwdot[k]/dt then
// dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_JAC_ENTRIES = 92;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[11] = {0, 10, 20, 30, 40, 50, 60, 70, 80, 82, 92};
  constexpr int ci[92] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2,
    3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  for (int i = 0; i < 11; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 92; ++i) {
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
  amrex::Real c[9];

  for (int k = 0; k < 9; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 9; k++) {
    J[90 + k] *= 1.e-6;
    J[k * 10 + 9] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 38;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 1854;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 9;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLITE(int* NLITE)
{
  *NLITE = 2;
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
  EPS[0] = 3.80000000E+01;
  EPS[1] = 1.07400000E+02;
  EPS[2] = 5.72400000E+02;
  EPS[3] = 1.45000000E+02;
  EPS[4] = 8.00000000E+01;
  EPS[5] = 8.00000000E+01;
  EPS[6] = 1.07400000E+02;
  EPS[7] = 1.07400000E+02;
  EPS[8] = 9.75300000E+01;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.92000000E+00;
  SIG[1] = 3.45800000E+00;
  SIG[2] = 2.60500000E+00;
  SIG[3] = 2.05000000E+00;
  SIG[4] = 2.75000000E+00;
  SIG[5] = 2.75000000E+00;
  SIG[6] = 3.45800000E+00;
  SIG[7] = 3.45800000E+00;
  SIG[8] = 3.62100000E+00;
}

// the dipole moment in Debye
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetDIP(amrex::Real* DIP)
{
  DIP[0] = 0.00000000E+00;
  DIP[1] = 0.00000000E+00;
  DIP[2] = 1.84400000E+00;
  DIP[3] = 0.00000000E+00;
  DIP[4] = 0.00000000E+00;
  DIP[5] = 0.00000000E+00;
  DIP[6] = 0.00000000E+00;
  DIP[7] = 0.00000000E+00;
  DIP[8] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 7.90000000E-01;
  POL[1] = 1.60000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 0.00000000E+00;
  POL[4] = 0.00000000E+00;
  POL[5] = 0.00000000E+00;
  POL[6] = 0.00000000E+00;
  POL[7] = 0.00000000E+00;
  POL[8] = 1.76000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 2.80000000E+02;
  ZROT[1] = 3.80000000E+00;
  ZROT[2] = 4.00000000E+00;
  ZROT[3] = 0.00000000E+00;
  ZROT[4] = 0.00000000E+00;
  ZROT[5] = 0.00000000E+00;
  ZROT[6] = 1.00000000E+00;
  ZROT[7] = 3.80000000E+00;
  ZROT[8] = 4.00000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 1;
  NLIN[1] = 1;
  NLIN[2] = 2;
  NLIN[3] = 0;
  NLIN[4] = 0;
  NLIN[5] = 1;
  NLIN[6] = 2;
  NLIN[7] = 2;
  NLIN[8] = 1;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -1.36873857E+01;
  COFETA[1] = 9.35842797E-01;
  COFETA[2] = -4.02427518E-02;
  COFETA[3] = 1.84930670E-03;
  COFETA[4] = -1.71484544E+01;
  COFETA[5] = 2.66837001E+00;
  COFETA[6] = -2.69879084E-01;
  COFETA[7] = 1.19874371E-02;
  COFETA[8] = -1.12258781E+01;
  COFETA[9] = -1.05997681E+00;
  COFETA[10] = 3.71615427E-01;
  COFETA[11] = -2.15736840E-02;
  COFETA[12] = -2.04335191E+01;
  COFETA[13] = 3.65432323E+00;
  COFETA[14] = -3.96630401E-01;
  COFETA[15] = 1.74218970E-02;
  COFETA[16] = -1.50812536E+01;
  COFETA[17] = 1.91607901E+00;
  COFETA[18] = -1.71255574E-01;
  COFETA[19] = 7.67841973E-03;
  COFETA[20] = -1.50507042E+01;
  COFETA[21] = 1.91607901E+00;
  COFETA[22] = -1.71255574E-01;
  COFETA[23] = 7.67841973E-03;
  COFETA[24] = -1.71329464E+01;
  COFETA[25] = 2.66837001E+00;
  COFETA[26] = -2.69879084E-01;
  COFETA[27] = 1.19874371E-02;
  COFETA[28] = -1.71179050E+01;
  COFETA[29] = 2.66837001E+00;
  COFETA[30] = -2.69879084E-01;
  COFETA[31] = 1.19874371E-02;
  COFETA[32] = -1.66091126E+01;
  COFETA[33] = 2.40153089E+00;
  COFETA[34] = -2.35164458E-01;
  COFETA[35] = 1.04818039E-02;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = 8.32084604E+00;
  COFLAM[1] = -1.23413235E-01;
  COFLAM[2] = 7.42838155E-02;
  COFLAM[3] = -1.02578099E-03;
  COFLAM[4] = -6.68550769E-01;
  COFLAM[5] = 2.35655826E+00;
  COFLAM[6] = -1.96654212E-01;
  COFLAM[7] = 8.10544298E-03;
  COFLAM[8] = 2.06623388E+01;
  COFLAM[9] = -7.80582767E+00;
  COFLAM[10] = 1.36519982E+00;
  COFLAM[11] = -6.83237190E-02;
  COFLAM[12] = -8.83638455E-01;
  COFLAM[13] = 3.65432323E+00;
  COFLAM[14] = -3.96630401E-01;
  COFLAM[15] = 1.74218970E-02;
  COFLAM[16] = 1.70406900E+00;
  COFLAM[17] = 1.91607901E+00;
  COFLAM[18] = -1.71255574E-01;
  COFLAM[19] = 7.67841973E-03;
  COFLAM[20] = 1.35520564E+01;
  COFLAM[21] = -3.02212523E+00;
  COFLAM[22] = 5.08752163E-01;
  COFLAM[23] = -2.24782792E-02;
  COFLAM[24] = 9.69658256E-01;
  COFLAM[25] = 1.40142922E+00;
  COFLAM[26] = -2.42219154E-02;
  COFLAM[27] = -1.01745181E-03;
  COFLAM[28] = 8.61977090E-01;
  COFLAM[29] = 1.33013466E+00;
  COFLAM[30] = 1.91717518E-02;
  COFLAM[31] = -4.59939347E-03;
  COFLAM[32] = 1.15083956E+01;
  COFLAM[33] = -2.88591606E+00;
  COFLAM[34] = 5.49479287E-01;
  COFLAM[35] = -2.71843474E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -1.01101572E+01;
  COFD[1] = 2.09734978E+00;
  COFD[2] = -6.15187222E-02;
  COFD[3] = 2.84073834E-03;
  COFD[4] = -1.17583513E+01;
  COFD[5] = 2.50878138E+00;
  COFD[6] = -1.13680555E-01;
  COFD[7] = 5.03184823E-03;
  COFD[8] = -1.55529334E+01;
  COFD[9] = 3.47737076E+00;
  COFD[10] = -2.39733314E-01;
  COFD[11] = 1.05102929E-02;
  COFD[12] = -1.69932880E+01;
  COFD[13] = 4.56536873E+00;
  COFD[14] = -3.74755086E-01;
  COFD[15] = 1.61113959E-02;
  COFD[16] = -2.10170231E+01;
  COFD[17] = 5.50384428E+00;
  COFD[18] = -4.77353755E-01;
  COFD[19] = 1.97989312E-02;
  COFD[20] = -1.22904449E+01;
  COFD[21] = 1.11322176E+00;
  COFD[22] = 2.12292767E-01;
  COFD[23] = -1.43945474E-02;
  COFD[24] = -1.13693074E+01;
  COFD[25] = 2.74859310E+00;
  COFD[26] = -1.45420669E-01;
  COFD[27] = 6.43551166E-03;
  COFD[28] = -1.46273835E+01;
  COFD[29] = 3.81898453E+00;
  COFD[30] = -2.82823132E-01;
  COFD[31] = 1.23246872E-02;
  COFD[32] = -1.94369504E+01;
  COFD[33] = 5.54662990E+00;
  COFD[34] = -4.80163449E-01;
  COFD[35] = 1.98117670E-02;
  COFD[36] = -1.48105771E+01;
  COFD[37] = 4.22717376E+00;
  COFD[38] = -3.34321453E-01;
  COFD[39] = 1.44958512E-02;
  COFD[40] = -1.08817111E+01;
  COFD[41] = 2.26860923E+00;
  COFD[42] = -8.09985700E-02;
  COFD[43] = 3.54612755E-03;
  COFD[44] = -1.43273141E+01;
  COFD[45] = 3.17801656E+00;
  COFD[46] = -2.01568229E-01;
  COFD[47] = 8.88580743E-03;
  COFD[48] = -1.92926582E+01;
  COFD[49] = 5.10397931E+00;
  COFD[50] = -4.37926838E-01;
  COFD[51] = 1.85817488E-02;
  COFD[52] = -1.34330593E+01;
  COFD[53] = 3.48645367E+00;
  COFD[54] = -2.40933383E-01;
  COFD[55] = 1.05632226E-02;
  COFD[56] = -1.31771458E+01;
  COFD[57] = 2.89024134E+00;
  COFD[58] = -1.64297275E-01;
  COFD[59] = 7.27546966E-03;
  COFD[60] = -1.08850385E+01;
  COFD[61] = 2.26860923E+00;
  COFD[62] = -8.09985700E-02;
  COFD[63] = 3.54612755E-03;
  COFD[64] = -1.43474716E+01;
  COFD[65] = 3.17801656E+00;
  COFD[66] = -2.01568229E-01;
  COFD[67] = 8.88580743E-03;
  COFD[68] = -1.93086055E+01;
  COFD[69] = 5.10397931E+00;
  COFD[70] = -4.37926838E-01;
  COFD[71] = 1.85817488E-02;
  COFD[72] = -1.34348189E+01;
  COFD[73] = 3.48645367E+00;
  COFD[74] = -2.40933383E-01;
  COFD[75] = 1.05632226E-02;
  COFD[76] = -1.31921872E+01;
  COFD[77] = 2.89024134E+00;
  COFD[78] = -1.64297275E-01;
  COFD[79] = 7.27546966E-03;
  COFD[80] = -1.32076952E+01;
  COFD[81] = 2.89024134E+00;
  COFD[82] = -1.64297275E-01;
  COFD[83] = 7.27546966E-03;
  COFD[84] = -1.17592571E+01;
  COFD[85] = 2.50878138E+00;
  COFD[86] = -1.13680555E-01;
  COFD[87] = 5.03184823E-03;
  COFD[88] = -1.55606272E+01;
  COFD[89] = 3.47737076E+00;
  COFD[90] = -2.39733314E-01;
  COFD[91] = 1.05102929E-02;
  COFD[92] = -2.05506234E+01;
  COFD[93] = 5.37081763E+00;
  COFD[94] = -4.66090624E-01;
  COFD[95] = 1.95472205E-02;
  COFD[96] = -1.46278501E+01;
  COFD[97] = 3.81898453E+00;
  COFD[98] = -2.82823132E-01;
  COFD[99] = 1.23246872E-02;
  COFD[100] = -1.43324302E+01;
  COFD[101] = 3.17801656E+00;
  COFD[102] = -2.01568229E-01;
  COFD[103] = 8.88580743E-03;
  COFD[104] = -1.43527993E+01;
  COFD[105] = 3.17801656E+00;
  COFD[106] = -2.01568229E-01;
  COFD[107] = 8.88580743E-03;
  COFD[108] = -1.55684413E+01;
  COFD[109] = 3.47737076E+00;
  COFD[110] = -2.39733314E-01;
  COFD[111] = 1.05102929E-02;
  COFD[112] = -1.17601108E+01;
  COFD[113] = 2.50878138E+00;
  COFD[114] = -1.13680555E-01;
  COFD[115] = 5.03184823E-03;
  COFD[116] = -1.55679748E+01;
  COFD[117] = 3.47737076E+00;
  COFD[118] = -2.39733314E-01;
  COFD[119] = 1.05102929E-02;
  COFD[120] = -2.05558829E+01;
  COFD[121] = 5.37081763E+00;
  COFD[122] = -4.66090624E-01;
  COFD[123] = 1.95472205E-02;
  COFD[124] = -1.46282894E+01;
  COFD[125] = 3.81898453E+00;
  COFD[126] = -2.82823132E-01;
  COFD[127] = 1.23246872E-02;
  COFD[128] = -1.43372913E+01;
  COFD[129] = 3.17801656E+00;
  COFD[130] = -2.01568229E-01;
  COFD[131] = 8.88580743E-03;
  COFD[132] = -1.43578635E+01;
  COFD[133] = 3.17801656E+00;
  COFD[134] = -2.01568229E-01;
  COFD[135] = 8.88580743E-03;
  COFD[136] = -1.55759055E+01;
  COFD[137] = 3.47737076E+00;
  COFD[138] = -2.39733314E-01;
  COFD[139] = 1.05102929E-02;
  COFD[140] = -1.55834828E+01;
  COFD[141] = 3.47737076E+00;
  COFD[142] = -2.39733314E-01;
  COFD[143] = 1.05102929E-02;
  COFD[144] = -1.15142749E+01;
  COFD[145] = 2.39129029E+00;
  COFD[146] = -9.74011757E-02;
  COFD[147] = 4.27981872E-03;
  COFD[148] = -1.52405047E+01;
  COFD[149] = 3.35424451E+00;
  COFD[150] = -2.23763317E-01;
  COFD[151] = 9.81839474E-03;
  COFD[152] = -2.07446991E+01;
  COFD[153] = 5.40970250E+00;
  COFD[154] = -4.67408342E-01;
  COFD[155] = 1.94554134E-02;
  COFD[156] = -1.43969980E+01;
  COFD[157] = 3.71538010E+00;
  COFD[158] = -2.69985830E-01;
  COFD[159] = 1.17938854E-02;
  COFD[160] = -1.40128425E+01;
  COFD[161] = 3.04430574E+00;
  COFD[162] = -1.83804326E-01;
  COFD[163] = 8.09903794E-03;
  COFD[164] = -1.40320699E+01;
  COFD[165] = 3.04430574E+00;
  COFD[166] = -1.83804326E-01;
  COFD[167] = 8.09903794E-03;
  COFD[168] = -1.52476841E+01;
  COFD[169] = 3.35424451E+00;
  COFD[170] = -2.23763317E-01;
  COFD[171] = 9.81839474E-03;
  COFD[172] = -1.52545334E+01;
  COFD[173] = 3.35424451E+00;
  COFD[174] = -2.23763317E-01;
  COFD[175] = 9.81839474E-03;
  COFD[176] = -1.50325607E+01;
  COFD[177] = 3.27500874E+00;
  COFD[178] = -2.13985695E-01;
  COFD[179] = 9.41658443E-03;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 0;
  KTDIF[1] = 3;
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  COFTD[0] = 0.00000000E+00;
  COFTD[1] = 0.00000000E+00;
  COFTD[2] = 0.00000000E+00;
  COFTD[3] = 0.00000000E+00;
  COFTD[4] = 4.21933240E-01;
  COFTD[5] = 1.09392811E-04;
  COFTD[6] = -5.70265230E-08;
  COFTD[7] = 9.47972316E-12;
  COFTD[8] = 2.93840813E-02;
  COFTD[9] = 6.14740363E-04;
  COFTD[10] = -2.79219580E-07;
  COFTD[11] = 3.93773307E-11;
  COFTD[12] = -1.42938361E-01;
  COFTD[13] = -7.20339571E-05;
  COFTD[14] = 3.76490844E-08;
  COFTD[15] = -6.02045275E-12;
  COFTD[16] = 4.01590915E-01;
  COFTD[17] = 3.71667529E-05;
  COFTD[18] = -1.69595200E-08;
  COFTD[19] = 3.02492179E-12;
  COFTD[20] = 4.07726918E-01;
  COFTD[21] = 3.77346326E-05;
  COFTD[22] = -1.72186486E-08;
  COFTD[23] = 3.07114029E-12;
  COFTD[24] = 4.23566379E-01;
  COFTD[25] = 1.09816228E-04;
  COFTD[26] = -5.72472505E-08;
  COFTD[27] = 9.51641548E-12;
  COFTD[28] = 4.25108139E-01;
  COFTD[29] = 1.10215953E-04;
  COFTD[30] = -5.74556276E-08;
  COFTD[31] = 9.55105474E-12;
  COFTD[32] = 4.26375047E-01;
  COFTD[33] = 8.43531681E-05;
  COFTD[34] = -4.33421152E-08;
  COFTD[35] = 7.32435551E-12;
  COFTD[36] = 1.42938361E-01;
  COFTD[37] = 7.20339571E-05;
  COFTD[38] = -3.76490844E-08;
  COFTD[39] = 6.02045275E-12;
  COFTD[40] = 1.83297235E-01;
  COFTD[41] = 5.45489977E-04;
  COFTD[42] = -2.62927358E-07;
  COFTD[43] = 3.85957579E-11;
  COFTD[44] = -1.62004323E-01;
  COFTD[45] = 7.99240856E-04;
  COFTD[46] = -3.19961609E-07;
  COFTD[47] = 4.17818927E-11;
  COFTD[48] = 0.00000000E+00;
  COFTD[49] = 0.00000000E+00;
  COFTD[50] = 0.00000000E+00;
  COFTD[51] = 0.00000000E+00;
  COFTD[52] = 2.36553509E-01;
  COFTD[53] = 4.20793242E-04;
  COFTD[54] = -2.08228234E-07;
  COFTD[55] = 3.11985904E-11;
  COFTD[56] = 2.38333491E-01;
  COFTD[57] = 4.23959563E-04;
  COFTD[58] = -2.09795078E-07;
  COFTD[59] = 3.14333488E-11;
  COFTD[60] = 1.83650603E-01;
  COFTD[61] = 5.46541596E-04;
  COFTD[62] = -2.63434241E-07;
  COFTD[63] = 3.86701645E-11;
  COFTD[64] = 1.83983630E-01;
  COFTD[65] = 5.47532680E-04;
  COFTD[66] = -2.63911945E-07;
  COFTD[67] = 3.87402880E-11;
  COFTD[68] = 2.04261935E-01;
  COFTD[69] = 5.09601696E-04;
  COFTD[70] = -2.47782296E-07;
  COFTD[71] = 3.66104608E-11;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[9];
  amrex::Real SIG[9];
  amrex::Real wt[9];
  amrex::Real Rcst = 83.144598; // in bar [CGS] !
  amrex::Real avogadro = 6.02214199e23;
  amrex::Real boltzmann = 1.3806503e-16; // we work in CGS

  egtransetEPS(EPS);
  egtransetSIG(SIG);
  get_mw(wt);

  // species 0: H2
  // Imported from NIST
  Tci[0] = 33.145000;
  ai[0] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[0] * Tci[0] / (wt[0] * wt[0] * 12.964000);
  bi[0] = 0.08664 * Rcst * Tci[0] / (wt[0] * 12.964000);
  acentric_i[0] = -0.219000;

  // species 1: O2
  // Imported from NIST
  Tci[1] = 154.581000;
  ai[1] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[1] * Tci[1] / (wt[1] * wt[1] * 50.430466);
  bi[1] = 0.08664 * Rcst * Tci[1] / (wt[1] * 50.430466);
  acentric_i[1] = 0.022200;

  // species 2: H2O
  // Imported from NIST
  Tci[2] = 647.096000;
  ai[2] = 1e6 * 0.42748 * Rcst * Rcst * Tci[2] * Tci[2] /
          (wt[2] * wt[2] * 220.640000);
  bi[2] = 0.08664 * Rcst * Tci[2] / (wt[2] * 220.640000);
  acentric_i[2] = 0.344300;

  // species 3: H
  Tci[3] = 1.316 * EPS[3];
  ai[3] = (5.55 * avogadro * avogadro * EPS[3] * boltzmann * 1e-24 * SIG[3] *
           SIG[3] * SIG[3]) /
          (wt[3] * wt[3]);
  bi[3] = 0.855 * avogadro * 1e-24 * SIG[3] * SIG[3] * SIG[3] / (wt[3]);
  acentric_i[3] = 0.0;

  // species 4: O
  Tci[4] = 1.316 * EPS[4];
  ai[4] = (5.55 * avogadro * avogadro * EPS[4] * boltzmann * 1e-24 * SIG[4] *
           SIG[4] * SIG[4]) /
          (wt[4] * wt[4]);
  bi[4] = 0.855 * avogadro * 1e-24 * SIG[4] * SIG[4] * SIG[4] / (wt[4]);
  acentric_i[4] = 0.0;

  // species 5: OH
  Tci[5] = 1.316 * EPS[5];
  ai[5] = (5.55 * avogadro * avogadro * EPS[5] * boltzmann * 1e-24 * SIG[5] *
           SIG[5] * SIG[5]) /
          (wt[5] * wt[5]);
  bi[5] = 0.855 * avogadro * 1e-24 * SIG[5] * SIG[5] * SIG[5] / (wt[5]);
  acentric_i[5] = 0.0;

  // species 6: HO2
  Tci[6] = 1.316 * EPS[6];
  ai[6] = (5.55 * avogadro * avogadro * EPS[6] * boltzmann * 1e-24 * SIG[6] *
           SIG[6] * SIG[6]) /
          (wt[6] * wt[6]);
  bi[6] = 0.855 * avogadro * 1e-24 * SIG[6] * SIG[6] * SIG[6] / (wt[6]);
  acentric_i[6] = 0.0;

  // species 7: H2O2
  Tci[7] = 1.316 * EPS[7];
  ai[7] = (5.55 * avogadro * avogadro * EPS[7] * boltzmann * 1e-24 * SIG[7] *
           SIG[7] * SIG[7]) /
          (wt[7] * wt[7]);
  bi[7] = 0.855 * avogadro * 1e-24 * SIG[7] * SIG[7] * SIG[7] / (wt[7]);
  acentric_i[7] = 0.0;

  // species 8: N2
  // Imported from NIST
  Tci[8] = 126.192000;
  ai[8] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[8] * Tci[8] / (wt[8] * wt[8] * 33.958000);
  bi[8] = 0.08664 * Rcst * Tci[8] / (wt[8] * 33.958000);
  acentric_i[8] = 0.037200;
}

// compute the critical parameter quantities for each species for SRK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS_SRK(
  amrex::Real* sqrtOneOverTc,
  amrex::Real* sqrtAsti,
  amrex::Real* Bi,
  amrex::Real* Fomega)
{

  // species 0: H2
  // Imported from NIST
  sqrtOneOverTc[0] = 1.7369646834812e-01;
  sqrtAsti[0] = 2.4822751673214e+05;
  Bi[0] = 9.1356815940508e+00;
  Fomega[0] = 1.3798618890700e-01;

  // species 1: O2
  // Imported from NIST
  sqrtOneOverTc[1] = 8.0430717653241e-02;
  sqrtAsti[1] = 3.6981006484573e+04;
  Bi[1] = 6.9006941683238e-01;
  Fomega[1] = 5.1945301904908e-01;

  // species 2: H2O
  // Imported from NIST
  sqrtOneOverTc[2] = 3.9311140369715e-02;
  sqrtAsti[2] = 1.3145716516138e+05;
  Bi[2] = 1.1727425465638e+00;
  Fomega[2] = 1.0013577274636e+00;

  // species 3: H
  // Computed from Lennard-Jones
  sqrtOneOverTc[3] = 7.2391579785311e-02;
  sqrtAsti[3] = 5.8451221185793e+05;
  Bi[3] = 4.4006634563410e+00;
  Fomega[3] = 4.8508000000000e-01;

  // species 4: O
  // Computed from Lennard-Jones
  sqrtOneOverTc[4] = 9.7460146948181e-02;
  sqrtAsti[4] = 4.2500156012386e+04;
  Bi[4] = 6.6930234851885e-01;
  Fomega[4] = 4.8508000000000e-01;

  // species 5: OH
  // Computed from Lennard-Jones
  sqrtOneOverTc[5] = 9.7460146948181e-02;
  sqrtAsti[5] = 3.9981183985545e+04;
  Bi[5] = 6.2963299076575e-01;
  Fomega[5] = 4.8508000000000e-01;

  // species 6: HO2
  // Computed from Lennard-Jones
  sqrtOneOverTc[6] = 8.4114315417892e-02;
  sqrtAsti[6] = 3.3657825710980e+04;
  Bi[6] = 6.4505861132042e-01;
  Fomega[6] = 4.8508000000000e-01;

  // species 7: H2O2
  // Computed from Lennard-Jones
  sqrtOneOverTc[7] = 8.4114315417892e-02;
  sqrtAsti[7] = 3.2660380884830e+04;
  Bi[7] = 6.2594239211036e-01;
  Fomega[7] = 4.8508000000000e-01;

  // species 8: N2
  // Imported from NIST
  sqrtOneOverTc[8] = 8.9019282240563e-02;
  sqrtAsti[8] = 4.2022083887070e+04;
  Bi[8] = 9.5558005529504e-01;
  Fomega[8] = 5.4259343186608e-01;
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
