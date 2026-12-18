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
3  Ar
4  He
5  C
*/

// Species
#define H_ID 0
#define H2_ID 1
#define O_ID 2
#define OH_ID 3
#define H2O_ID 4
#define O2_ID 5
#define HO2_ID 6
#define H2O2_ID 7
#define N2_ID 8
#define AR_ID 9
#define HE_ID 10
#define CO_ID 11
#define CO2_ID 12

#define NUM_GAS_ELEMENTS 6   // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 13   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 27 // Reactions in the homogeneous phase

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
  mm = 6;
  kk = 13;
  ii = 27;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 1.008000;  // H
  awt[1] = 15.999000; // O
  awt[2] = 14.007000; // N
  awt[3] = 39.950000; // Ar
  awt[4] = 4.002602;  // He
  awt[5] = 12.011000; // C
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
  int kd = 6;
  // Zero ncf
  for (int id = 0; id < kd * 13; ++id) {
    ncf[id] = 0;
  }

  // H
  ncf[0 * kd + 0] = 1; // H

  // H2
  ncf[1 * kd + 0] = 2; // H

  // O
  ncf[2 * kd + 1] = 1; // O

  // OH
  ncf[3 * kd + 0] = 1; // H
  ncf[3 * kd + 1] = 1; // O

  // H2O
  ncf[4 * kd + 0] = 2; // H
  ncf[4 * kd + 1] = 1; // O

  // O2
  ncf[5 * kd + 1] = 2; // O

  // HO2
  ncf[6 * kd + 0] = 1; // H
  ncf[6 * kd + 1] = 2; // O

  // H2O2
  ncf[7 * kd + 0] = 2; // H
  ncf[7 * kd + 1] = 2; // O

  // N2
  ncf[8 * kd + 2] = 2; // N

  // AR
  ncf[9 * kd + 3] = 1; // Ar

  // HE
  ncf[10 * kd + 4] = 1; // He

  // CO
  ncf[11 * kd + 5] = 1; // C
  ncf[11 * kd + 1] = 1; // O

  // CO2
  ncf[12 * kd + 5] = 1; // C
  ncf[12 * kd + 1] = 2; // O
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[13] = {
  9.9206349206349209e-01, // H
  4.9603174603174605e-01, // H2
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.1251953247077940e-02, // O2
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  3.5696437495537948e-02, // N2
  2.5031289111389236e-02, // AR
  2.4983748071879239e-01, // HE
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
};
#endif
const amrex::Real h_global_imw[13] = {
  9.9206349206349209e-01, // H
  4.9603174603174605e-01, // H2
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.1251953247077940e-02, // O2
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  3.5696437495537948e-02, // N2
  2.5031289111389236e-02, // AR
  2.4983748071879239e-01, // HE
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[13] = {
  1.0080000000000000e+00, // H
  2.0160000000000000e+00, // H2
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  3.1998000000000001e+01, // O2
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  2.8013999999999999e+01, // N2
  3.9950000000000003e+01, // AR
  4.0026020000000004e+00, // HE
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
};
#endif
const amrex::Real h_global_mw[13] = {
  1.0080000000000000e+00, // H
  2.0160000000000000e+00, // H2
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  3.1998000000000001e+01, // O2
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  2.8013999999999999e+01, // N2
  3.9950000000000003e+01, // AR
  4.0026020000000004e+00, // HE
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 9.9206349206349209e-01;  // H
  imw_new[1] = 4.9603174603174605e-01;  // H2
  imw_new[2] = 6.2503906494155881e-02;  // O
  imw_new[3] = 5.8799317927912029e-02;  // OH
  imw_new[4] = 5.5509297807382736e-02;  // H2O
  imw_new[5] = 3.1251953247077940e-02;  // O2
  imw_new[6] = 3.0297521662727988e-02;  // HO2
  imw_new[7] = 2.9399658963956014e-02;  // H2O2
  imw_new[8] = 3.5696437495537948e-02;  // N2
  imw_new[9] = 2.5031289111389236e-02;  // AR
  imw_new[10] = 2.4983748071879239e-01; // HE
  imw_new[11] = 3.5701535166012141e-02; // CO
  imw_new[12] = 2.2722624917630486e-02; // CO2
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
  mw_new[0] = 1.0080000000000000e+00;  // H
  mw_new[1] = 2.0160000000000000e+00;  // H2
  mw_new[2] = 1.5999000000000001e+01;  // O
  mw_new[3] = 1.7007000000000001e+01;  // OH
  mw_new[4] = 1.8015000000000001e+01;  // H2O
  mw_new[5] = 3.1998000000000001e+01;  // O2
  mw_new[6] = 3.3006000000000000e+01;  // HO2
  mw_new[7] = 3.4014000000000003e+01;  // H2O2
  mw_new[8] = 2.8013999999999999e+01;  // N2
  mw_new[9] = 3.9950000000000003e+01;  // AR
  mw_new[10] = 4.0026020000000004e+00; // HE
  mw_new[11] = 2.8009999999999998e+01; // CO
  mw_new[12] = 4.4009000000000000e+01; // CO2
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
  // species 0: H
  species[0] = +(+2.500000000000000e+00 - Shift);
  // species 9: AR
  species[9] = +(+2.500000000000000e+00 - Shift);
  // species 10: HE
  species[10] = +(+2.500000000000000e+00 - Shift);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    species[1] =
      +(+3.298124000000000e+00 - Shift) +
      T * (8.249442000000000e-04 +
           T * (-8.143015000000000e-07 +
                T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))));
    // species 2: O
    species[2] =
      +(+2.946429000000000e+00 - Shift) +
      T * (-1.638166000000000e-03 +
           T * (2.421032000000000e-06 +
                T * (-1.602843000000000e-09 + T * (3.890696000000000e-13))));
    // species 3: OH
    species[3] =
      +(+4.125305610000000e+00 - Shift) +
      T * (-3.225449390000000e-03 +
           T * (6.527646910000000e-06 +
                T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))));
    // species 4: H2O
    species[4] =
      +(+3.386842000000000e+00 - Shift) +
      T * (3.474982000000000e-03 +
           T * (-6.354696000000000e-06 +
                T * (6.968581000000000e-09 + T * (-2.506588000000000e-12))));
    // species 5: O2
    species[5] =
      +(+3.212936000000000e+00 - Shift) +
      T * (1.127486000000000e-03 +
           T * (-5.756150000000000e-07 +
                T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))));
    // species 6: HO2
    species[6] =
      +(+4.301798010000000e+00 - Shift) +
      T * (-4.749120510000000e-03 +
           T * (2.115828910000000e-05 +
                T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))));
    // species 7: H2O2
    species[7] =
      +(+3.388754000000000e+00 - Shift) +
      T * (6.569226000000000e-03 +
           T * (-1.485013000000000e-07 +
                T * (-4.625806000000000e-09 + T * (2.471515000000000e-12))));
    // species 8: N2
    species[8] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240000000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))));
    // species 11: CO
    species[11] =
      +(+3.262452000000000e+00 - Shift) +
      T * (1.511941000000000e-03 +
           T * (-3.881755000000000e-06 +
                T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))));
    // species 12: CO2
    species[12] =
      +(+2.275725000000000e+00 - Shift) +
      T * (9.922072000000001e-03 +
           T * (-1.040911000000000e-05 +
                T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))));
  } else {
    // species 1: H2
    species[1] =
      +(+2.991423000000000e+00 - Shift) +
      T * (7.000644000000001e-04 +
           T * (-5.633829000000000e-08 +
                T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))));
    // species 2: O
    species[2] =
      +(+2.542060000000000e+00 - Shift) +
      T * (-2.755062000000000e-05 +
           T * (-3.102803000000000e-09 +
                T * (4.551067000000000e-12 + T * (-4.368052000000000e-16))));
    // species 3: OH
    species[3] =
      +(+2.864728860000000e+00 - Shift) +
      T * (1.056504480000000e-03 +
           T * (-2.590827580000000e-07 +
                T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))));
    // species 4: H2O
    species[4] =
      +(+2.672146000000000e+00 - Shift) +
      T * (3.056293000000000e-03 +
           T * (-8.730260000000000e-07 +
                T * (1.200996000000000e-10 + T * (-6.391618000000000e-15))));
    // species 5: O2
    species[5] =
      +(+3.697578000000000e+00 - Shift) +
      T * (6.135197000000000e-04 +
           T * (-1.258842000000000e-07 +
                T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))));
    // species 6: HO2
    species[6] =
      +(+4.017210900000000e+00 - Shift) +
      T * (2.239820130000000e-03 +
           T * (-6.336581500000000e-07 +
                T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))));
    // species 7: H2O2
    species[7] =
      +(+4.573167000000000e+00 - Shift) +
      T * (4.336136000000000e-03 +
           T * (-1.474689000000000e-06 +
                T * (2.348904000000000e-10 + T * (-1.431654000000000e-14))));
    // species 8: N2
    species[8] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487977000000000e-03 +
           T * (-5.684761000000000e-07 +
                T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))));
    // species 11: CO
    species[11] =
      +(+3.025078000000000e+00 - Shift) +
      T * (1.442689000000000e-03 +
           T * (-5.630828000000000e-07 +
                T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))));
    // species 12: CO2
    species[12] =
      +(+4.453623000000000e+00 - Shift) +
      T * (3.140169000000000e-03 +
           T * (-1.278411000000000e-06 +
                T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))));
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
  // species 0: H
  species[0] = +2.547163000000000e+04 * invT +
               (+2.960117600000000e+00 - Shift) - 2.500000000000000e+00 * logT;
  // species 9: AR
  species[9] = -7.453750000000000e+02 * invT +
               (-1.866001000000000e+00 - Shift) - 2.500000000000000e+00 * logT;
  // species 10: HE
  species[10] = -7.453750000000000e+02 * invT +
                (+1.584651100000000e+00 - Shift) - 2.500000000000000e+00 * logT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    species[1] =
      -1.012521000000000e+03 * invT + (+6.592218000000000e+00 - Shift) -
      3.298124000000000e+00 * logT +
      T * (-4.124721000000000e-04 +
           T * (1.357169166666667e-07 +
                T * (7.896194999999999e-12 + T * (-2.067436000000000e-14))));
    // species 2: O
    species[2] =
      +2.914764000000000e+04 * invT + (-1.756599999999997e-02 - Shift) -
      2.946429000000000e+00 * logT +
      T * (8.190830000000000e-04 +
           T * (-4.035053333333333e-07 +
                T * (1.335702500000000e-10 + T * (-1.945348000000000e-14))));
    // species 3: OH
    species[3] =
      +3.346309130000000e+03 * invT + (+4.815738570000000e+00 - Shift) -
      4.125305610000000e+00 * logT +
      T * (1.612724695000000e-03 +
           T * (-1.087941151666667e-06 +
                T * (4.832113691666666e-10 + T * (-1.031186895000000e-13))));
    // species 4: H2O
    species[4] =
      -3.020811000000000e+04 * invT + (+7.966090000000001e-01 - Shift) -
      3.386842000000000e+00 * logT +
      T * (-1.737491000000000e-03 +
           T * (1.059116000000000e-06 +
                T * (-5.807150833333333e-10 + T * (1.253294000000000e-13))));
    // species 5: O2
    species[5] =
      -1.005249000000000e+03 * invT + (-2.821802000000000e+00 - Shift) -
      3.212936000000000e+00 * logT +
      T * (-5.637430000000000e-04 +
           T * (9.593583333333333e-08 +
                T * (-1.094897500000000e-10 + T * (4.384277000000000e-14))));
    // species 6: HO2
    species[6] =
      +2.948080400000000e+02 * invT + (+5.851355599999999e-01 - Shift) -
      4.301798010000000e+00 * logT +
      T * (2.374560255000000e-03 +
           T * (-3.526381516666666e-06 +
                T * (2.023032450000000e-09 + T * (-4.646125620000001e-13))));
    // species 7: H2O2
    species[7] =
      -1.766315000000000e+04 * invT + (-3.396609000000000e+00 - Shift) -
      3.388754000000000e+00 * logT +
      T * (-3.284613000000000e-03 +
           T * (2.475021666666666e-08 +
                T * (3.854838333333333e-10 + T * (-1.235757500000000e-13))));
    // species 8: N2
    species[8] =
      -1.020900000000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041200000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427500000000e-13))));
    // species 11: CO
    species[11] =
      -1.431054000000000e+04 * invT + (-1.586445000000000e+00 - Shift) -
      3.262452000000000e+00 * logT +
      T * (-7.559705000000000e-04 +
           T * (6.469591666666667e-07 +
                T * (-4.651620000000000e-10 + T * (1.237475500000000e-13))));
    // species 12: CO2
    species[12] =
      -4.837314000000000e+04 * invT + (-7.912765000000000e+00 - Shift) -
      2.275725000000000e+00 * logT +
      T * (-4.961036000000000e-03 +
           T * (1.734851666666667e-06 +
                T * (-5.722239166666667e-10 + T * (1.058640000000000e-13))));
  } else {
    // species 1: H2
    species[1] =
      -8.350340000000000e+02 * invT + (+4.346533000000000e+00 - Shift) -
      2.991423000000000e+00 * logT +
      T * (-3.500322000000000e-04 +
           T * (9.389715000000000e-09 +
                T * (7.692981666666667e-13 + T * (-7.913760000000000e-17))));
    // species 2: O
    species[2] =
      +2.923080000000000e+04 * invT + (-2.378248000000000e+00 - Shift) -
      2.542060000000000e+00 * logT +
      T * (1.377531000000000e-05 +
           T * (5.171338333333333e-10 +
                T * (-3.792555833333334e-13 + T * (2.184026000000000e-17))));
    // species 3: OH
    species[3] =
      +3.683628750000000e+03 * invT + (-2.836911870000000e+00 - Shift) -
      2.864728860000000e+00 * logT +
      T * (-5.282522400000000e-04 +
           T * (4.318045966666667e-08 +
                T * (-2.543488950000000e-12 + T * (6.659793800000000e-17))));
    // species 4: H2O
    species[4] =
      -2.989921000000000e+04 * invT + (-4.190671000000000e+00 - Shift) -
      2.672146000000000e+00 * logT +
      T * (-1.528146500000000e-03 +
           T * (1.455043333333333e-07 +
                T * (-1.000830000000000e-11 + T * (3.195809000000000e-16))));
    // species 5: O2
    species[5] =
      -1.233930000000000e+03 * invT + (+5.084119999999999e-01 - Shift) -
      3.697578000000000e+00 * logT +
      T * (-3.067598500000000e-04 +
           T * (2.098070000000000e-08 +
                T * (-1.479400833333333e-12 + T * (5.682175000000001e-17))));
    // species 6: HO2
    species[6] =
      +1.118567130000000e+02 * invT + (+2.321087500000001e-01 - Shift) -
      4.017210900000000e+00 * logT +
      T * (-1.119910065000000e-03 +
           T * (1.056096916666667e-07 +
                T * (-9.520530833333334e-12 + T * (5.395426750000000e-16))));
    // species 7: H2O2
    species[7] =
      -1.800696000000000e+04 * invT + (+4.072030000000000e+00 - Shift) -
      4.573167000000000e+00 * logT +
      T * (-2.168068000000000e-03 +
           T * (2.457815000000000e-07 +
                T * (-1.957420000000000e-11 + T * (7.158270000000000e-16))));
    // species 8: N2
    species[8] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439885000000000e-04 +
           T * (9.474601666666666e-08 +
                T * (-8.414199999999999e-12 + T * (3.376675500000000e-16))));
    // species 11: CO
    species[11] =
      -1.426835000000000e+04 * invT + (-3.083140000000000e+00 - Shift) -
      3.025078000000000e+00 * logT +
      T * (-7.213445000000000e-04 +
           T * (9.384713333333334e-08 +
                T * (-8.488174999999999e-12 + T * (3.455476000000000e-16))));
    // species 12: CO2
    species[12] =
      -4.896696000000000e+04 * invT + (+5.409018900000000e+00 - Shift) -
      4.453623000000000e+00 * logT +
      T * (-1.570084500000000e-03 +
           T * (2.130685000000000e-07 +
                T * (-1.994997500000000e-11 + T * (8.345165000000000e-16))));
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
  // species 0: H
  species[0] = +(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT;
  // species 9: AR
  species[9] = +(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT;
  // species 10: HE
  species[10] =
    +(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    species[1] =
      +(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
      T * (4.124721000000000e-04 +
           T * (-2.714338333333333e-07 +
                T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))));
    // species 2: O
    species[2] =
      +(+2.946429000000000e+00 - Shift) + 2.914764000000000e+04 * invT +
      T * (-8.190830000000000e-04 +
           T * (8.070106666666666e-07 +
                T * (-4.007107500000000e-10 + T * (7.781392000000000e-14))));
    // species 3: OH
    species[3] =
      +(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
      T * (-1.612724695000000e-03 +
           T * (2.175882303333333e-06 +
                T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))));
    // species 4: H2O
    species[4] =
      +(+3.386842000000000e+00 - Shift) - 3.020811000000000e+04 * invT +
      T * (1.737491000000000e-03 +
           T * (-2.118232000000000e-06 +
                T * (1.742145250000000e-09 + T * (-5.013176000000001e-13))));
    // species 5: O2
    species[5] =
      +(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
      T * (5.637430000000000e-04 +
           T * (-1.918716666666667e-07 +
                T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))));
    // species 6: HO2
    species[6] =
      +(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
      T * (-2.374560255000000e-03 +
           T * (7.052763033333333e-06 +
                T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))));
    // species 7: H2O2
    species[7] =
      +(+3.388754000000000e+00 - Shift) - 1.766315000000000e+04 * invT +
      T * (3.284613000000000e-03 +
           T * (-4.950043333333333e-08 +
                T * (-1.156451500000000e-09 + T * (4.943029999999999e-13))));
    // species 8: N2
    species[8] =
      +(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
      T * (7.041200000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))));
    // species 11: CO
    species[11] =
      +(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
      T * (7.559705000000000e-04 +
           T * (-1.293918333333333e-06 +
                T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))));
    // species 12: CO2
    species[12] =
      +(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
      T * (4.961036000000000e-03 +
           T * (-3.469703333333333e-06 +
                T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))));
  } else {
    // species 1: H2
    species[1] =
      +(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
      T * (3.500322000000000e-04 +
           T * (-1.877943000000000e-08 +
                T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))));
    // species 2: O
    species[2] =
      +(+2.542060000000000e+00 - Shift) + 2.923080000000000e+04 * invT +
      T * (-1.377531000000000e-05 +
           T * (-1.034267666666667e-09 +
                T * (1.137766750000000e-12 + T * (-8.736104000000000e-17))));
    // species 3: OH
    species[3] =
      +(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
      T * (5.282522400000000e-04 +
           T * (-8.636091933333334e-08 +
                T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))));
    // species 4: H2O
    species[4] =
      +(+2.672146000000000e+00 - Shift) - 2.989921000000000e+04 * invT +
      T * (1.528146500000000e-03 +
           T * (-2.910086666666667e-07 +
                T * (3.002490000000000e-11 + T * (-1.278323600000000e-15))));
    // species 5: O2
    species[5] =
      +(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
      T * (3.067598500000000e-04 +
           T * (-4.196140000000000e-08 +
                T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))));
    // species 6: HO2
    species[6] =
      +(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
      T * (1.119910065000000e-03 +
           T * (-2.112193833333333e-07 +
                T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))));
    // species 7: H2O2
    species[7] =
      +(+4.573167000000000e+00 - Shift) - 1.800696000000000e+04 * invT +
      T * (2.168068000000000e-03 +
           T * (-4.915630000000000e-07 +
                T * (5.872259999999999e-11 + T * (-2.863308000000000e-15))));
    // species 8: N2
    species[8] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439885000000000e-04 +
           T * (-1.894920333333333e-07 +
                T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))));
    // species 11: CO
    species[11] =
      +(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
      T * (7.213445000000000e-04 +
           T * (-1.876942666666667e-07 +
                T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))));
    // species 12: CO2
    species[12] =
      +(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
      T * (1.570084500000000e-03 +
           T * (-4.261370000000000e-07 +
                T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))));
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
  // species 0: H
  species[0] = +2.500000000000000e+00 * logT - 4.601176000000000e-01;
  // species 9: AR
  species[9] = +2.500000000000000e+00 * logT + 4.366001000000000e+00;
  // species 10: HE
  species[10] = +2.500000000000000e+00 * logT + 9.153489000000000e-01;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    species[1] =
      +3.298124000000000e+00 * logT - 3.294094000000000e+00 +
      T * (8.249442000000000e-04 +
           T * (-4.071507500000000e-07 +
                T * (-3.158478000000000e-11 + T * (1.033718000000000e-13))));
    // species 2: O
    species[2] =
      +2.946429000000000e+00 * logT + 2.963995000000000e+00 +
      T * (-1.638166000000000e-03 +
           T * (1.210516000000000e-06 +
                T * (-5.342809999999999e-10 + T * (9.726740000000000e-14))));
    // species 3: OH
    species[3] =
      +4.125305610000000e+00 * logT - 6.904329600000000e-01 +
      T * (-3.225449390000000e-03 +
           T * (3.263823455000000e-06 +
                T * (-1.932845476666667e-09 + T * (5.155934475000000e-13))));
    // species 4: H2O
    species[4] =
      +3.386842000000000e+00 * logT + 2.590233000000000e+00 +
      T * (3.474982000000000e-03 +
           T * (-3.177348000000000e-06 +
                T * (2.322860333333333e-09 + T * (-6.266470000000000e-13))));
    // species 5: O2
    species[5] =
      +3.212936000000000e+00 * logT + 6.034738000000000e+00 +
      T * (1.127486000000000e-03 +
           T * (-2.878075000000000e-07 +
                T * (4.379590000000000e-10 + T * (-2.192138500000000e-13))));
    // species 6: HO2
    species[6] =
      +4.301798010000000e+00 * logT + 3.716662450000000e+00 +
      T * (-4.749120510000000e-03 +
           T * (1.057914455000000e-05 +
                T * (-8.092129800000001e-09 + T * (2.323062810000000e-12))));
    // species 7: H2O2
    species[7] =
      +3.388754000000000e+00 * logT + 6.785363000000000e+00 +
      T * (6.569226000000000e-03 +
           T * (-7.425065000000000e-08 +
                T * (-1.541935333333333e-09 + T * (6.178787500000000e-13))));
    // species 8: N2
    species[8] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240000000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112137500000000e-13))));
    // species 11: CO
    species[11] =
      +3.262452000000000e+00 * logT + 4.848897000000000e+00 +
      T * (1.511941000000000e-03 +
           T * (-1.940877500000000e-06 +
                T * (1.860648000000000e-09 + T * (-6.187377500000000e-13))));
    // species 12: CO2
    species[12] =
      +2.275725000000000e+00 * logT + 1.018849000000000e+01 +
      T * (9.922072000000001e-03 +
           T * (-5.204555000000000e-06 +
                T * (2.288895666666667e-09 + T * (-5.293200000000000e-13))));
  } else {
    // species 1: H2
    species[1] =
      +2.991423000000000e+00 * logT - 1.355110000000000e+00 +
      T * (7.000644000000001e-04 +
           T * (-2.816914500000000e-08 +
                T * (-3.077192666666667e-12 + T * (3.956880000000000e-16))));
    // species 2: O
    species[2] =
      +2.542060000000000e+00 * logT + 4.920308000000000e+00 +
      T * (-2.755062000000000e-05 +
           T * (-1.551401500000000e-09 +
                T * (1.517022333333333e-12 + T * (-1.092013000000000e-16))));
    // species 3: OH
    species[3] =
      +2.864728860000000e+00 * logT + 5.701640730000000e+00 +
      T * (1.056504480000000e-03 +
           T * (-1.295413790000000e-07 +
                T * (1.017395580000000e-11 + T * (-3.329896900000000e-16))));
    // species 4: H2O
    species[4] =
      +2.672146000000000e+00 * logT + 6.862817000000000e+00 +
      T * (3.056293000000000e-03 +
           T * (-4.365130000000000e-07 +
                T * (4.003320000000000e-11 + T * (-1.597904500000000e-15))));
    // species 5: O2
    species[5] =
      +3.697578000000000e+00 * logT + 3.189166000000000e+00 +
      T * (6.135197000000000e-04 +
           T * (-6.294210000000000e-08 +
                T * (5.917603333333333e-12 + T * (-2.841087500000000e-16))));
    // species 6: HO2
    species[6] =
      +4.017210900000000e+00 * logT + 3.785102150000000e+00 +
      T * (2.239820130000000e-03 +
           T * (-3.168290750000000e-07 +
                T * (3.808212333333334e-11 + T * (-2.697713375000000e-15))));
    // species 7: H2O2
    species[7] =
      +4.573167000000000e+00 * logT + 5.011370000000001e-01 +
      T * (4.336136000000000e-03 +
           T * (-7.373445000000000e-07 +
                T * (7.829679999999999e-11 + T * (-3.579135000000000e-15))));
    // species 8: N2
    species[8] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487977000000000e-03 +
           T * (-2.842380500000000e-07 +
                T * (3.365680000000000e-11 + T * (-1.688337750000000e-15))));
    // species 11: CO
    species[11] =
      +3.025078000000000e+00 * logT + 6.108218000000000e+00 +
      T * (1.442689000000000e-03 +
           T * (-2.815414000000000e-07 +
                T * (3.395270000000000e-11 + T * (-1.727738000000000e-15))));
    // species 12: CO2
    species[12] =
      +4.453623000000000e+00 * logT - 9.553959000000000e-01 +
      T * (3.140169000000000e-03 +
           T * (-6.392055000000000e-07 +
                T * (7.979989999999999e-11 + T * (-4.172582500000000e-15))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  // species 0: H
  species[0] = 0.0;
  // species 9: AR
  species[9] = 0.0;
  // species 10: HE
  species[10] = 0.0;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    species[1] =
      +8.249442000000000e-04 +
      T * (-1.628603000000000e-06 +
           T * (-2.842630200000000e-10 + T * (1.653948800000000e-12)));
    // species 2: O
    species[2] =
      -1.638166000000000e-03 +
      T * (4.842064000000000e-06 +
           T * (-4.808529000000000e-09 + T * (1.556278400000000e-12)));
    // species 3: OH
    species[3] =
      -3.225449390000000e-03 +
      T * (1.305529382000000e-05 +
           T * (-1.739560929000000e-08 + T * (8.249495160000000e-12)));
    // species 4: H2O
    species[4] =
      +3.474982000000000e-03 +
      T * (-1.270939200000000e-05 +
           T * (2.090574300000000e-08 + T * (-1.002635200000000e-11)));
    // species 5: O2
    species[5] =
      +1.127486000000000e-03 +
      T * (-1.151230000000000e-06 +
           T * (3.941631000000000e-09 + T * (-3.507421600000000e-12)));
    // species 6: HO2
    species[6] =
      -4.749120510000000e-03 +
      T * (4.231657820000000e-05 +
           T * (-7.282916820000000e-08 + T * (3.716900496000000e-11)));
    // species 7: H2O2
    species[7] =
      +6.569226000000000e-03 +
      T * (-2.970026000000000e-07 +
           T * (-1.387741800000000e-08 + T * (9.886060000000000e-12)));
    // species 8: N2
    species[8] =
      +1.408240000000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779420000000000e-12)));
    // species 11: CO
    species[11] =
      +1.511941000000000e-03 +
      T * (-7.763510000000000e-06 +
           T * (1.674583200000000e-08 + T * (-9.899803999999999e-12)));
    // species 12: CO2
    species[12] =
      +9.922072000000001e-03 +
      T * (-2.081822000000000e-05 +
           T * (2.060006100000000e-08 + T * (-8.469120000000000e-12)));
  } else {
    // species 1: H2
    species[1] =
      +7.000644000000001e-04 +
      T * (-1.126765800000000e-07 +
           T * (-2.769473400000000e-11 + T * (6.331008000000000e-15)));
    // species 2: O
    species[2] =
      -2.755062000000000e-05 +
      T * (-6.205606000000000e-09 +
           T * (1.365320100000000e-11 + T * (-1.747220800000000e-15)));
    // species 3: OH
    species[3] =
      +1.056504480000000e-03 +
      T * (-5.181655160000000e-07 +
           T * (9.156560220000000e-11 + T * (-5.327835040000000e-15)));
    // species 4: H2O
    species[4] =
      +3.056293000000000e-03 +
      T * (-1.746052000000000e-06 +
           T * (3.602988000000000e-10 + T * (-2.556647200000000e-14)));
    // species 5: O2
    species[5] =
      +6.135197000000000e-04 +
      T * (-2.517684000000000e-07 +
           T * (5.325843000000000e-11 + T * (-4.545740000000000e-15)));
    // species 6: HO2
    species[6] =
      +2.239820130000000e-03 +
      T * (-1.267316300000000e-06 +
           T * (3.427391100000000e-10 + T * (-4.316341400000000e-14)));
    // species 7: H2O2
    species[7] =
      +4.336136000000000e-03 +
      T * (-2.949378000000000e-06 +
           T * (7.046712000000000e-10 + T * (-5.726616000000000e-14)));
    // species 8: N2
    species[8] =
      +1.487977000000000e-03 +
      T * (-1.136952200000000e-06 +
           T * (3.029112000000000e-10 + T * (-2.701340400000000e-14)));
    // species 11: CO
    species[11] =
      +1.442689000000000e-03 +
      T * (-1.126165600000000e-06 +
           T * (3.055743000000000e-10 + T * (-2.764380800000000e-14)));
    // species 12: CO2
    species[12] =
      +3.140169000000000e-03 +
      T * (-2.556822000000000e-06 +
           T * (7.181991000000000e-10 + T * (-6.676132000000000e-14)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[13]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 13; ++id) {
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
  // species 0: H
  result += y[0] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;
  // species 9: AR
  result += y[9] * (+(+2.500000000000000e+00 - Shift)) * 0.0250312891113892;
  // species 10: HE
  result += y[10] * (+(+2.500000000000000e+00 - Shift)) * 0.2498374807187924;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    result +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) +
       T * (8.249442000000000e-04 +
            T * (-8.143015000000000e-07 +
                 T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))))) *
      0.4960317460317460;
    // species 2: O
    result +=
      y[2] *
      (+(+2.946429000000000e+00 - Shift) +
       T * (-1.638166000000000e-03 +
            T * (2.421032000000000e-06 +
                 T * (-1.602843000000000e-09 + T * (3.890696000000000e-13))))) *
      0.0625039064941559;
    // species 3: OH
    result +=
      y[3] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    // species 4: H2O
    result +=
      y[4] *
      (+(+3.386842000000000e+00 - Shift) +
       T * (3.474982000000000e-03 +
            T * (-6.354696000000000e-06 +
                 T * (6.968581000000000e-09 + T * (-2.506588000000000e-12))))) *
      0.0555092978073827;
    // species 5: O2
    result +=
      y[5] *
      (+(+3.212936000000000e+00 - Shift) +
       T * (1.127486000000000e-03 +
            T * (-5.756150000000000e-07 +
                 T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))))) *
      0.0312519532470779;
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
      (+(+3.388754000000000e+00 - Shift) +
       T * (6.569226000000000e-03 +
            T * (-1.485013000000000e-07 +
                 T * (-4.625806000000000e-09 + T * (2.471515000000000e-12))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
    // species 11: CO
    result +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) +
       T * (1.511941000000000e-03 +
            T * (-3.881755000000000e-06 +
                 T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+2.275725000000000e+00 - Shift) +
       T * (9.922072000000001e-03 +
            T * (-1.040911000000000e-05 +
                 T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))))) *
      0.0227226249176305;
  } else {
    // species 1: H2
    result +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) +
       T * (7.000644000000001e-04 +
            T * (-5.633829000000000e-08 +
                 T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))))) *
      0.4960317460317460;
    // species 2: O
    result +=
      y[2] *
      (+(+2.542060000000000e+00 - Shift) +
       T * (-2.755062000000000e-05 +
            T * (-3.102803000000000e-09 +
                 T * (4.551067000000000e-12 + T * (-4.368052000000000e-16))))) *
      0.0625039064941559;
    // species 3: OH
    result +=
      y[3] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    // species 4: H2O
    result +=
      y[4] *
      (+(+2.672146000000000e+00 - Shift) +
       T * (3.056293000000000e-03 +
            T * (-8.730260000000000e-07 +
                 T * (1.200996000000000e-10 + T * (-6.391618000000000e-15))))) *
      0.0555092978073827;
    // species 5: O2
    result +=
      y[5] *
      (+(+3.697578000000000e+00 - Shift) +
       T * (6.135197000000000e-04 +
            T * (-1.258842000000000e-07 +
                 T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))))) *
      0.0312519532470779;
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
      (+(+4.573167000000000e+00 - Shift) +
       T * (4.336136000000000e-03 +
            T * (-1.474689000000000e-06 +
                 T * (2.348904000000000e-10 + T * (-1.431654000000000e-14))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 11: CO
    result +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) +
       T * (1.442689000000000e-03 +
            T * (-5.630828000000000e-07 +
                 T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+4.453623000000000e+00 - Shift) +
       T * (3.140169000000000e-03 +
            T * (-1.278411000000000e-06 +
                 T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))))) *
      0.0227226249176305;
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
  amrex::Real cvor[13]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 13; ++id) {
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
  amrex::Real hml[13];                       //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 13; ++id) {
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
  // species 0: H
  result += y[0] *
            (+(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT) *
            0.9920634920634921;
  // species 9: AR
  result += y[9] *
            (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
            0.0250312891113892;
  // species 10: HE
  result += y[10] *
            (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
            0.2498374807187924;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    result +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
       T * (4.124721000000000e-04 +
            T * (-2.714338333333333e-07 +
                 T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))))) *
      0.4960317460317460;
    // species 2: O
    result +=
      y[2] *
      (+(+2.946429000000000e+00 - Shift) + 2.914764000000000e+04 * invT +
       T * (-8.190830000000000e-04 +
            T * (8.070106666666666e-07 +
                 T * (-4.007107500000000e-10 + T * (7.781392000000000e-14))))) *
      0.0625039064941559;
    // species 3: OH
    result +=
      y[3] *
      (+(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120;
    // species 4: H2O
    result +=
      y[4] *
      (+(+3.386842000000000e+00 - Shift) - 3.020811000000000e+04 * invT +
       T * (1.737491000000000e-03 +
            T * (-2.118232000000000e-06 +
                 T * (1.742145250000000e-09 + T * (-5.013176000000001e-13))))) *
      0.0555092978073827;
    // species 5: O2
    result +=
      y[5] *
      (+(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
       T * (5.637430000000000e-04 +
            T * (-1.918716666666667e-07 +
                 T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))))) *
      0.0312519532470779;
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
      (+(+3.388754000000000e+00 - Shift) - 1.766315000000000e+04 * invT +
       T * (3.284613000000000e-03 +
            T * (-4.950043333333333e-08 +
                 T * (-1.156451500000000e-09 + T * (4.943029999999999e-13))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
    // species 11: CO
    result +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
       T * (7.559705000000000e-04 +
            T * (-1.293918333333333e-06 +
                 T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
       T * (4.961036000000000e-03 +
            T * (-3.469703333333333e-06 +
                 T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))))) *
      0.0227226249176305;
  } else {
    // species 1: H2
    result +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
       T * (3.500322000000000e-04 +
            T * (-1.877943000000000e-08 +
                 T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))))) *
      0.4960317460317460;
    // species 2: O
    result +=
      y[2] *
      (+(+2.542060000000000e+00 - Shift) + 2.923080000000000e+04 * invT +
       T * (-1.377531000000000e-05 +
            T * (-1.034267666666667e-09 +
                 T * (1.137766750000000e-12 + T * (-8.736104000000000e-17))))) *
      0.0625039064941559;
    // species 3: OH
    result +=
      y[3] *
      (+(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120;
    // species 4: H2O
    result +=
      y[4] *
      (+(+2.672146000000000e+00 - Shift) - 2.989921000000000e+04 * invT +
       T * (1.528146500000000e-03 +
            T * (-2.910086666666667e-07 +
                 T * (3.002490000000000e-11 + T * (-1.278323600000000e-15))))) *
      0.0555092978073827;
    // species 5: O2
    result +=
      y[5] *
      (+(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
       T * (3.067598500000000e-04 +
            T * (-4.196140000000000e-08 +
                 T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))))) *
      0.0312519532470779;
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
      (+(+4.573167000000000e+00 - Shift) - 1.800696000000000e+04 * invT +
       T * (2.168068000000000e-03 +
            T * (-4.915630000000000e-07 +
                 T * (5.872259999999999e-11 + T * (-2.863308000000000e-15))))) *
      0.0293996589639560;
    // species 8: N2
    result +=
      y[8] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    // species 11: CO
    result +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
       T * (7.213445000000000e-04 +
            T * (-1.876942666666667e-07 +
                 T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
       T * (1.570084500000000e-03 +
            T * (-4.261370000000000e-07 +
                 T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))))) *
      0.0227226249176305;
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
  amrex::Real uml[13];                       //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 13; ++id) {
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
  // species 0: H
  result_mean +=
    y[0] * (+(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT) *
    0.9920634920634921;
  result_cap += y[0] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;
  // species 9: AR
  result_mean +=
    y[9] * (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
    0.0250312891113892;
  result_cap += y[9] * (+(+2.500000000000000e+00 - Shift)) * 0.0250312891113892;
  // species 10: HE
  result_mean +=
    y[10] * (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
    0.2498374807187924;
  result_cap +=
    y[10] * (+(+2.500000000000000e+00 - Shift)) * 0.2498374807187924;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: H2
    result_mean +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
       T * (4.124721000000000e-04 +
            T * (-2.714338333333333e-07 +
                 T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))))) *
      0.4960317460317460;
    result_cap +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) +
       T * (8.249442000000000e-04 +
            T * (-8.143015000000000e-07 +
                 T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))))) *
      0.4960317460317460;
    // species 2: O
    result_mean +=
      y[2] *
      (+(+2.946429000000000e+00 - Shift) + 2.914764000000000e+04 * invT +
       T * (-8.190830000000000e-04 +
            T * (8.070106666666666e-07 +
                 T * (-4.007107500000000e-10 + T * (7.781392000000000e-14))))) *
      0.0625039064941559;
    result_cap +=
      y[2] *
      (+(+2.946429000000000e+00 - Shift) +
       T * (-1.638166000000000e-03 +
            T * (2.421032000000000e-06 +
                 T * (-1.602843000000000e-09 + T * (3.890696000000000e-13))))) *
      0.0625039064941559;
    // species 3: OH
    result_mean +=
      y[3] *
      (+(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120;
    result_cap +=
      y[3] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    // species 4: H2O
    result_mean +=
      y[4] *
      (+(+3.386842000000000e+00 - Shift) - 3.020811000000000e+04 * invT +
       T * (1.737491000000000e-03 +
            T * (-2.118232000000000e-06 +
                 T * (1.742145250000000e-09 + T * (-5.013176000000001e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[4] *
      (+(+3.386842000000000e+00 - Shift) +
       T * (3.474982000000000e-03 +
            T * (-6.354696000000000e-06 +
                 T * (6.968581000000000e-09 + T * (-2.506588000000000e-12))))) *
      0.0555092978073827;
    // species 5: O2
    result_mean +=
      y[5] *
      (+(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
       T * (5.637430000000000e-04 +
            T * (-1.918716666666667e-07 +
                 T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[5] *
      (+(+3.212936000000000e+00 - Shift) +
       T * (1.127486000000000e-03 +
            T * (-5.756150000000000e-07 +
                 T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))))) *
      0.0312519532470779;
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
      (+(+3.388754000000000e+00 - Shift) - 1.766315000000000e+04 * invT +
       T * (3.284613000000000e-03 +
            T * (-4.950043333333333e-08 +
                 T * (-1.156451500000000e-09 + T * (4.943029999999999e-13))))) *
      0.0293996589639560;
    result_cap +=
      y[7] *
      (+(+3.388754000000000e+00 - Shift) +
       T * (6.569226000000000e-03 +
            T * (-1.485013000000000e-07 +
                 T * (-4.625806000000000e-09 + T * (2.471515000000000e-12))))) *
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
    // species 11: CO
    result_mean +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
       T * (7.559705000000000e-04 +
            T * (-1.293918333333333e-06 +
                 T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) +
       T * (1.511941000000000e-03 +
            T * (-3.881755000000000e-06 +
                 T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))))) *
      0.0357015351660121;
    // species 12: CO2
    result_mean +=
      y[12] *
      (+(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
       T * (4.961036000000000e-03 +
            T * (-3.469703333333333e-06 +
                 T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))))) *
      0.0227226249176305;
    result_cap +=
      y[12] *
      (+(+2.275725000000000e+00 - Shift) +
       T * (9.922072000000001e-03 +
            T * (-1.040911000000000e-05 +
                 T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))))) *
      0.0227226249176305;
  } else {
    // species 1: H2
    result_mean +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
       T * (3.500322000000000e-04 +
            T * (-1.877943000000000e-08 +
                 T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))))) *
      0.4960317460317460;
    result_cap +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) +
       T * (7.000644000000001e-04 +
            T * (-5.633829000000000e-08 +
                 T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))))) *
      0.4960317460317460;
    // species 2: O
    result_mean +=
      y[2] *
      (+(+2.542060000000000e+00 - Shift) + 2.923080000000000e+04 * invT +
       T * (-1.377531000000000e-05 +
            T * (-1.034267666666667e-09 +
                 T * (1.137766750000000e-12 + T * (-8.736104000000000e-17))))) *
      0.0625039064941559;
    result_cap +=
      y[2] *
      (+(+2.542060000000000e+00 - Shift) +
       T * (-2.755062000000000e-05 +
            T * (-3.102803000000000e-09 +
                 T * (4.551067000000000e-12 + T * (-4.368052000000000e-16))))) *
      0.0625039064941559;
    // species 3: OH
    result_mean +=
      y[3] *
      (+(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120;
    result_cap +=
      y[3] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    // species 4: H2O
    result_mean +=
      y[4] *
      (+(+2.672146000000000e+00 - Shift) - 2.989921000000000e+04 * invT +
       T * (1.528146500000000e-03 +
            T * (-2.910086666666667e-07 +
                 T * (3.002490000000000e-11 + T * (-1.278323600000000e-15))))) *
      0.0555092978073827;
    result_cap +=
      y[4] *
      (+(+2.672146000000000e+00 - Shift) +
       T * (3.056293000000000e-03 +
            T * (-8.730260000000000e-07 +
                 T * (1.200996000000000e-10 + T * (-6.391618000000000e-15))))) *
      0.0555092978073827;
    // species 5: O2
    result_mean +=
      y[5] *
      (+(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
       T * (3.067598500000000e-04 +
            T * (-4.196140000000000e-08 +
                 T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))))) *
      0.0312519532470779;
    result_cap +=
      y[5] *
      (+(+3.697578000000000e+00 - Shift) +
       T * (6.135197000000000e-04 +
            T * (-1.258842000000000e-07 +
                 T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))))) *
      0.0312519532470779;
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
      (+(+4.573167000000000e+00 - Shift) - 1.800696000000000e+04 * invT +
       T * (2.168068000000000e-03 +
            T * (-4.915630000000000e-07 +
                 T * (5.872259999999999e-11 + T * (-2.863308000000000e-15))))) *
      0.0293996589639560;
    result_cap +=
      y[7] *
      (+(+4.573167000000000e+00 - Shift) +
       T * (4.336136000000000e-03 +
            T * (-1.474689000000000e-06 +
                 T * (2.348904000000000e-10 + T * (-1.431654000000000e-14))))) *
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
    // species 11: CO
    result_mean +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
       T * (7.213445000000000e-04 +
            T * (-1.876942666666667e-07 +
                 T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))))) *
      0.0357015351660121;
    result_cap +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) +
       T * (1.442689000000000e-03 +
            T * (-5.630828000000000e-07 +
                 T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))))) *
      0.0357015351660121;
    // species 12: CO2
    result_mean +=
      y[12] *
      (+(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
       T * (1.570084500000000e-03 +
            T * (-4.261370000000000e-07 +
                 T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[12] *
      (+(+4.453623000000000e+00 - Shift) +
       T * (3.140169000000000e-03 +
            T * (-1.278411000000000e-06 +
                 T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))))) *
      0.0227226249176305;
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
  amrex::Real sor[13]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 13; ++id) {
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
  amrex::Real sor[13]; //  temporary storage
  amrex::Real x[13];   //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 13; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (1.0080000000000000e+00 * YOW);
  x[1] = y[1] / (2.0160000000000000e+00 * YOW);
  x[2] = y[2] / (1.5999000000000001e+01 * YOW);
  x[3] = y[3] / (1.7007000000000001e+01 * YOW);
  x[4] = y[4] / (1.8015000000000001e+01 * YOW);
  x[5] = y[5] / (3.1998000000000001e+01 * YOW);
  x[6] = y[6] / (3.3006000000000000e+01 * YOW);
  x[7] = y[7] / (3.4014000000000003e+01 * YOW);
  x[8] = y[8] / (2.8013999999999999e+01 * YOW);
  x[9] = y[9] / (3.9950000000000003e+01 * YOW);
  x[10] = y[10] / (4.0026020000000004e+00 * YOW);
  x[11] = y[11] / (2.8009999999999998e+01 * YOW);
  x[12] = y[12] / (4.4009000000000000e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 13; i++) {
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
  XW += x[0] * 1.0080000000000000e+00;     // H
  XW += x[1] * 2.0160000000000000e+00;     // H2
  XW += x[2] * 1.5999000000000001e+01;     // O
  XW += x[3] * 1.7007000000000001e+01;     // OH
  XW += x[4] * 1.8015000000000001e+01;     // H2O
  XW += x[5] * 3.1998000000000001e+01;     // O2
  XW += x[6] * 3.3006000000000000e+01;     // HO2
  XW += x[7] * 3.4014000000000003e+01;     // H2O2
  XW += x[8] * 2.8013999999999999e+01;     // N2
  XW += x[9] * 3.9950000000000003e+01;     // AR
  XW += x[10] * 4.0026020000000004e+00;    // HE
  XW += x[11] * 2.8009999999999998e+01;    // CO
  XW += x[12] * 4.4009000000000000e+01;    // CO2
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

  for (int i = 0; i < 13; i++) {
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
  W += c[0] * 1.0080000000000000e+00;  // H
  W += c[1] * 2.0160000000000000e+00;  // H2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.7007000000000001e+01;  // OH
  W += c[4] * 1.8015000000000001e+01;  // H2O
  W += c[5] * 3.1998000000000001e+01;  // O2
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 3.4014000000000003e+01;  // H2O2
  W += c[8] * 2.8013999999999999e+01;  // N2
  W += c[9] * 3.9950000000000003e+01;  // AR
  W += c[10] * 4.0026020000000004e+00; // HE
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 13; ++id) {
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
  XW += x[0] * 1.0080000000000000e+00;       // H
  XW += x[1] * 2.0160000000000000e+00;       // H2
  XW += x[2] * 1.5999000000000001e+01;       // O
  XW += x[3] * 1.7007000000000001e+01;       // OH
  XW += x[4] * 1.8015000000000001e+01;       // H2O
  XW += x[5] * 3.1998000000000001e+01;       // O2
  XW += x[6] * 3.3006000000000000e+01;       // HO2
  XW += x[7] * 3.4014000000000003e+01;       // H2O2
  XW += x[8] * 2.8013999999999999e+01;       // N2
  XW += x[9] * 3.9950000000000003e+01;       // AR
  XW += x[10] * 4.0026020000000004e+00;      // HE
  XW += x[11] * 2.8009999999999998e+01;      // CO
  XW += x[12] * 4.4009000000000000e+01;      // CO2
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

  for (int i = 0; i < 13; i++) {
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
  W += c[0] * 1.0080000000000000e+00;  // H
  W += c[1] * 2.0160000000000000e+00;  // H2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.7007000000000001e+01;  // OH
  W += c[4] * 1.8015000000000001e+01;  // H2O
  W += c[5] * 3.1998000000000001e+01;  // O2
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 3.4014000000000003e+01;  // H2O2
  W += c[8] * 2.8013999999999999e+01;  // N2
  W += c[9] * 3.9950000000000003e+01;  // AR
  W += c[10] * 4.0026020000000004e+00; // HE
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 13; ++id) {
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

  for (int i = 0; i < 13; i++) {
    YOW += y[i] * imw(i);
  }

  wtm = 1.0 / YOW;
}

// given x[species]: mole fractions
// returns mean molecular weight (gm/mole)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKMMWX(const amrex::Real x[], amrex::Real& wtm)
{
  amrex::Real XW = 0;                   //  see Eq 4 in CK Manual
  XW += x[0] * 1.0080000000000000e+00;  // H
  XW += x[1] * 2.0160000000000000e+00;  // H2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 3.1998000000000001e+01;  // O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8013999999999999e+01;  // N2
  XW += x[9] * 3.9950000000000003e+01;  // AR
  XW += x[10] * 4.0026020000000004e+00; // HE
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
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
  W += c[0] * 1.0080000000000000e+00;  // H
  W += c[1] * 2.0160000000000000e+00;  // H2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.7007000000000001e+01;  // OH
  W += c[4] * 1.8015000000000001e+01;  // H2O
  W += c[5] * 3.1998000000000001e+01;  // O2
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 3.4014000000000003e+01;  // H2O2
  W += c[8] * 2.8013999999999999e+01;  // N2
  W += c[9] * 3.9950000000000003e+01;  // AR
  W += c[10] * 4.0026020000000004e+00; // HE
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 13; ++id) {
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

  for (int i = 0; i < 13; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 13; i++) {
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
  for (int i = 0; i < 13; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 13; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 13; i++) {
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

  for (int i = 0; i < 13; i++) {
    c[i] = rho * y[i] * imw(i);
  }
}

// convert x[species] (mole fracs) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTY(const amrex::Real x[], amrex::Real y[])
{
  amrex::Real XW = 0; // See Eq 4, 9 in CK Manual
  // Compute mean molecular wt first
  XW += x[0] * 1.0080000000000000e+00;  // H
  XW += x[1] * 2.0160000000000000e+00;  // H2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 3.1998000000000001e+01;  // O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8013999999999999e+01;  // N2
  XW += x[9] * 3.9950000000000003e+01;  // AR
  XW += x[10] * 4.0026020000000004e+00; // HE
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 1.0080000000000000e+00 * XWinv;
  y[1] = x[1] * 2.0160000000000000e+00 * XWinv;
  y[2] = x[2] * 1.5999000000000001e+01 * XWinv;
  y[3] = x[3] * 1.7007000000000001e+01 * XWinv;
  y[4] = x[4] * 1.8015000000000001e+01 * XWinv;
  y[5] = x[5] * 3.1998000000000001e+01 * XWinv;
  y[6] = x[6] * 3.3006000000000000e+01 * XWinv;
  y[7] = x[7] * 3.4014000000000003e+01 * XWinv;
  y[8] = x[8] * 2.8013999999999999e+01 * XWinv;
  y[9] = x[9] * 3.9950000000000003e+01 * XWinv;
  y[10] = x[10] * 4.0026020000000004e+00 * XWinv;
  y[11] = x[11] * 2.8009999999999998e+01 * XWinv;
  y[12] = x[12] * 4.4009000000000000e+01 * XWinv;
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
  for (int id = 0; id < 13; ++id) {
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
  XW += x[0] * 1.0080000000000000e+00;  // H
  XW += x[1] * 2.0160000000000000e+00;  // H2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 3.1998000000000001e+01;  // O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8013999999999999e+01;  // N2
  XW += x[9] * 3.9950000000000003e+01;  // AR
  XW += x[10] * 4.0026020000000004e+00; // HE
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 13; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 13; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 13; ++id) {
    x[id] = c[id] * sumCinv;
  }
}

// convert c[species] (molar conc) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTY(const amrex::Real c[], amrex::Real y[])
{
  amrex::Real CW = 0; // See Eq 12 in CK Manual
  // compute denominator in eq 12 first
  CW += c[0] * 1.0080000000000000e+00;  // H
  CW += c[1] * 2.0160000000000000e+00;  // H2
  CW += c[2] * 1.5999000000000001e+01;  // O
  CW += c[3] * 1.7007000000000001e+01;  // OH
  CW += c[4] * 1.8015000000000001e+01;  // H2O
  CW += c[5] * 3.1998000000000001e+01;  // O2
  CW += c[6] * 3.3006000000000000e+01;  // HO2
  CW += c[7] * 3.4014000000000003e+01;  // H2O2
  CW += c[8] * 2.8013999999999999e+01;  // N2
  CW += c[9] * 3.9950000000000003e+01;  // AR
  CW += c[10] * 4.0026020000000004e+00; // HE
  CW += c[11] * 2.8009999999999998e+01; // CO
  CW += c[12] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 1.0080000000000000e+00 * CWinv;
  y[1] = c[1] * 2.0160000000000000e+00 * CWinv;
  y[2] = c[2] * 1.5999000000000001e+01 * CWinv;
  y[3] = c[3] * 1.7007000000000001e+01 * CWinv;
  y[4] = c[4] * 1.8015000000000001e+01 * CWinv;
  y[5] = c[5] * 3.1998000000000001e+01 * CWinv;
  y[6] = c[6] * 3.3006000000000000e+01 * CWinv;
  y[7] = c[7] * 3.4014000000000003e+01 * CWinv;
  y[8] = c[8] * 2.8013999999999999e+01 * CWinv;
  y[9] = c[9] * 3.9950000000000003e+01 * CWinv;
  y[10] = c[10] * 4.0026020000000004e+00 * CWinv;
  y[11] = c[11] * 2.8009999999999998e+01 * CWinv;
  y[12] = c[12] * 4.4009000000000000e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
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
  for (int id = 0; id < 13; ++id) {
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
  for (int id = 0; id < 13; ++id) {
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
  for (int id = 0; id < 13; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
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
  cvms[0] *= 8.248474819596468e+07;  // H
  cvms[1] *= 4.124237409798234e+07;  // H2
  cvms[2] *= 5.196863940342046e+06;  // O
  cvms[3] *= 4.888847308845322e+06;  // OH
  cvms[4] *= 4.615299815794193e+06;  // H2O
  cvms[5] *= 2.598431970171023e+06;  // O2
  cvms[6] *= 2.519076112874398e+06;  // HO2
  cvms[7] *= 2.444423654422661e+06;  // H2O2
  cvms[8] *= 2.967966951578939e+06;  // N2
  cvms[9] *= 2.081217176008320e+06;  // AR
  cvms[10] *= 2.077264394049980e+07; // HE
  cvms[11] *= 2.968390795484913e+06; // CO
  cvms[12] *= 1.889264154639560e+06; // CO2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 8.248474819596468e+07;  // H
  cpms[1] *= 4.124237409798234e+07;  // H2
  cpms[2] *= 5.196863940342046e+06;  // O
  cpms[3] *= 4.888847308845322e+06;  // OH
  cpms[4] *= 4.615299815794193e+06;  // H2O
  cpms[5] *= 2.598431970171023e+06;  // O2
  cpms[6] *= 2.519076112874398e+06;  // HO2
  cpms[7] *= 2.444423654422661e+06;  // H2O2
  cpms[8] *= 2.967966951578939e+06;  // N2
  cpms[9] *= 2.081217176008320e+06;  // AR
  cpms[10] *= 2.077264394049980e+07; // HE
  cpms[11] *= 2.968390795484913e+06; // CO
  cpms[12] *= 1.889264154639560e+06; // CO2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 13; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 13; i++) {
    hms[i] *= RT * imw(i);
  }
}

// Returns the entropies in mass units (Eq 28.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSMS(const amrex::Real T, amrex::Real sms[])
{
  speciesEntropy(sms, T);
  // multiply by R/molecularweight
  sms[0] *= 8.248474819596468e+07;  // H
  sms[1] *= 4.124237409798234e+07;  // H2
  sms[2] *= 5.196863940342046e+06;  // O
  sms[3] *= 4.888847308845322e+06;  // OH
  sms[4] *= 4.615299815794193e+06;  // H2O
  sms[5] *= 2.598431970171023e+06;  // O2
  sms[6] *= 2.519076112874398e+06;  // HO2
  sms[7] *= 2.444423654422661e+06;  // H2O2
  sms[8] *= 2.967966951578939e+06;  // N2
  sms[9] *= 2.081217176008320e+06;  // AR
  sms[10] *= 2.077264394049980e+07; // HE
  sms[11] *= 2.968390795484913e+06; // CO
  sms[12] *= 1.889264154639560e+06; // CO2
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

  // reaction 14: H + O2 (+M) <=> HO2 (+M)
  qf[0] = sc[0] * sc[5];
  qr[0] = sc[6];

  // reaction 21: H2O2 (+M) <=> 2 OH (+M)
  qf[1] = sc[7];
  qr[1] = (sc[3] * sc[3]);

  // reaction 5: H2 + M <=> 2 H + M
  qf[2] = sc[1];
  qr[2] = (sc[0] * sc[0]);

  // reaction 6: H2 + AR <=> 2 H + AR
  qf[3] = sc[1] * sc[9];
  qr[3] = (sc[0] * sc[0]) * sc[9];

  // reaction 7: H2 + HE <=> 2 H + HE
  qf[4] = sc[1] * sc[10];
  qr[4] = (sc[0] * sc[0]) * sc[10];

  // reaction 8: 2 O + M <=> O2 + M
  qf[5] = (sc[2] * sc[2]);
  qr[5] = sc[5];

  // reaction 9: 2 O + AR <=> O2 + AR
  qf[6] = (sc[2] * sc[2]) * sc[9];
  qr[6] = sc[5] * sc[9];

  // reaction 10: 2 O + HE <=> O2 + HE
  qf[7] = (sc[2] * sc[2]) * sc[10];
  qr[7] = sc[5] * sc[10];

  // reaction 11: H + O + M <=> OH + M
  qf[8] = sc[0] * sc[2];
  qr[8] = sc[3];

  // reaction 12: H2O + M <=> H + OH + M
  qf[9] = sc[4];
  qr[9] = sc[0] * sc[3];

  // reaction 13: H2O + H2O <=> H + OH + H2O
  qf[10] = (sc[4] * sc[4]);
  qr[10] = sc[0] * sc[3] * sc[4];

  // reaction 0: H + O2 <=> O + OH
  qf[11] = sc[0] * sc[5];
  qr[11] = sc[2] * sc[3];

  // reaction 1: H2 + O <=> H + OH
  qf[12] = sc[1] * sc[2];
  qr[12] = sc[0] * sc[3];

  // reaction 2: H2 + O <=> H + OH
  qf[13] = sc[1] * sc[2];
  qr[13] = sc[0] * sc[3];

  // reaction 3: H2 + OH <=> H + H2O
  qf[14] = sc[1] * sc[3];
  qr[14] = sc[0] * sc[4];

  // reaction 4: 2 OH <=> H2O + O
  qf[15] = (sc[3] * sc[3]);
  qr[15] = sc[2] * sc[4];

  // reaction 15: H + HO2 <=> H2 + O2
  qf[16] = sc[0] * sc[6];
  qr[16] = sc[1] * sc[5];

  // reaction 16: H + HO2 <=> 2 OH
  qf[17] = sc[0] * sc[6];
  qr[17] = (sc[3] * sc[3]);

  // reaction 17: HO2 + O <=> O2 + OH
  qf[18] = sc[2] * sc[6];
  qr[18] = sc[3] * sc[5];

  // reaction 18: HO2 + OH <=> H2O + O2
  qf[19] = sc[3] * sc[6];
  qr[19] = sc[4] * sc[5];

  // reaction 19: 2 HO2 <=> H2O2 + O2
  qf[20] = (sc[6] * sc[6]);
  qr[20] = sc[5] * sc[7];

  // reaction 20: 2 HO2 <=> H2O2 + O2
  qf[21] = (sc[6] * sc[6]);
  qr[21] = sc[5] * sc[7];

  // reaction 22: H + H2O2 <=> H2O + OH
  qf[22] = sc[0] * sc[7];
  qr[22] = sc[3] * sc[4];

  // reaction 23: H + H2O2 <=> H2 + HO2
  qf[23] = sc[0] * sc[7];
  qr[23] = sc[1] * sc[6];

  // reaction 24: H2O2 + O <=> HO2 + OH
  qf[24] = sc[2] * sc[7];
  qr[24] = sc[3] * sc[6];

  // reaction 25: H2O2 + OH <=> H2O + HO2
  qf[25] = sc[3] * sc[7];
  qr[25] = sc[4] * sc[6];

  // reaction 26: H2O2 + OH <=> H2O + HO2
  qf[26] = sc[3] * sc[7];
  qr[26] = sc[4] * sc[6];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 13; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (1.5) * sc[1] + (11) * sc[4] +
                          (-1) * sc[9] + (-1) * sc[10] + (0.9) * sc[11] +
                          (2.8) * sc[12];

  // compute the Gibbs free energy
  amrex::Real g_RT[13];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[13] = {}, inv_ge[13] = {};
  if (kc_fast) {
    for (int i = 0; i < 13; ++i) {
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
  k_f = 104000000.0 * exp(-(7692.21378906213) * invT);
  qf[11] *= k_f;
  qr[11] *= k_f * (kc_fast ? (inv_ge[3] * ge[5] * ge[0] * inv_ge[2])
                           : exp(-(g_RT[0] - g_RT[2] - g_RT[3] + g_RT[5])));
  // reaction 1:  H2 + O <=> H + OH
  k_f = 3818000.0 * exp(-(3999.58885224819) * invT);
  qf[12] *= k_f;
  qr[12] *= k_f * (kc_fast ? (ge[1] * inv_ge[3] * ge[2] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[3])));
  // reaction 2:  H2 + O <=> H + OH
  k_f = 879200000.0 * exp(-(9646.71845717134) * invT);
  qf[13] *= k_f;
  qr[13] *= k_f * (kc_fast ? (ge[1] * inv_ge[3] * ge[2] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[3])));
  // reaction 3:  H2 + OH <=> H + H2O
  k_f = 216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[14] *= k_f;
  qr[14] *= k_f * (kc_fast ? (ge[1] * ge[3] * inv_ge[0] * inv_ge[4])
                           : exp(-(-g_RT[0] + g_RT[1] + g_RT[3] - g_RT[4])));
  // reaction 4:  2 OH <=> H2O + O
  k_f = 0.0334 * exp((2.42) * logT - (-971.213699652618) * invT);
  qf[15] *= k_f;
  qr[15] *= k_f * (kc_fast ? (ge[3] * ge[3] * inv_ge[2] * inv_ge[4])
                           : exp(-(-g_RT[2] + 2.000000 * g_RT[3] - g_RT[4])));
  // reaction 5:  H2 + M <=> 2 H + M
  k_f = 45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
  Corr = tb0;
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                    : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
           (refCinv);
  // reaction 6:  H2 + AR <=> 2 H + AR
  k_f = 5840000000000.0 * exp((-1.1) * logT - (52526.0549066012) * invT);
  qf[3] *= k_f;
  qr[3] *= k_f *
           (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                    : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
           (refCinv);
  // reaction 7:  H2 + HE <=> 2 H + HE
  k_f = 5840000000000.0 * exp((-1.1) * logT - (52526.0549066012) * invT);
  qf[4] *= k_f;
  qr[4] *= k_f *
           (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                    : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
           (refCinv);
  // reaction 8:  2 O + M <=> O2 + M
  k_f = 6165.0 * exp((-0.5) * logT);
  Corr = tb0;
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (inv_ge[5] * ge[2] * ge[2])
                    : exp(-(2.000000 * g_RT[2] - g_RT[5]))) *
           (refC);
  // reaction 9:  2 O + AR <=> O2 + AR
  k_f = 18.86 * exp(-(-899.756525895793) * invT);
  qf[6] *= k_f;
  qr[6] *= k_f *
           (kc_fast ? (inv_ge[5] * ge[2] * ge[2])
                    : exp(-(2.000000 * g_RT[2] - g_RT[5]))) *
           (refC);
  // reaction 10:  2 O + HE <=> O2 + HE
  k_f = 18.86 * exp(-(-899.756525895793) * invT);
  qf[7] *= k_f;
  qr[7] *= k_f *
           (kc_fast ? (inv_ge[5] * ge[2] * ge[2])
                    : exp(-(2.000000 * g_RT[2] - g_RT[5]))) *
           (refC);
  // reaction 11:  H + O + M <=> OH + M
  k_f = 4714000.0 * (invT);
  Corr = mixture + (1.5) * sc[1] + (11) * sc[4] + (-0.25) * sc[9] +
         (-0.25) * sc[10] + (0.9) * sc[11] + (2.8) * sc[12];
  qf[8] *= Corr * k_f;
  qr[8] *= Corr * k_f *
           (kc_fast ? (inv_ge[3] * ge[0] * ge[2])
                    : exp(-(g_RT[0] + g_RT[2] - g_RT[3]))) *
           (refC);
  // reaction 12:  H2O + M <=> H + OH + M
  k_f = 6.064e+21 * exp((-3.322) * logT - (60783.8874513159) * invT);
  Corr = mixture + (2) * sc[1] + (-1) * sc[4] + (0.5) * sc[5] + sc[8] +
         (0.1) * sc[10] + (0.9) * sc[11] + (2.8) * sc[12];
  qf[9] *= Corr * k_f;
  qr[9] *= Corr * k_f *
           (kc_fast ? (inv_ge[3] * inv_ge[0] * ge[4])
                    : exp(-(-g_RT[0] - g_RT[3] + g_RT[4]))) *
           (refCinv);
  // reaction 13:  H2O + H2O <=> H + OH + H2O
  k_f = 1.006e+20 * exp((-2.44) * logT - (60476.9235358817) * invT);
  qf[10] *= k_f;
  qr[10] *= k_f *
            (kc_fast ? (inv_ge[3] * inv_ge[0] * ge[4])
                     : exp(-(-g_RT[0] - g_RT[3] + g_RT[4]))) *
            (refCinv);
  // reaction 14:  H + O2 (+M) <=> HO2 (+M)
  k_f = 4650840.0 * exp((0.44) * logT);
  Corr = mixture + sc[1] + (13) * sc[4] + (-0.22) * sc[5] + (-0.33) * sc[9] +
         (-0.2) * sc[10] + (0.9) * sc[11] + (2.8) * sc[12];
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (4.9190936664018095) + (-2.16) * logT -
                               (264.08961118015225) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(0.5);
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[0] *= Corr * k_f;
  qr[0] *= Corr * k_f *
           (kc_fast ? (ge[5] * inv_ge[6] * ge[0])
                    : exp(-(g_RT[0] + g_RT[5] - g_RT[6]))) *
           (refC);
  // reaction 15:  H + HO2 <=> H2 + O2
  k_f = 2.75 * exp((2.09) * logT - (-730.171543106709) * invT);
  qf[16] *= k_f;
  qr[16] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[5] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[5] + g_RT[6])));
  // reaction 16:  H + HO2 <=> 2 OH
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[3] * ge[0])
                           : exp(-(g_RT[0] - 2.000000 * g_RT[3] + g_RT[6])));
  // reaction 17:  HO2 + O <=> O2 + OH
  k_f = 28500.0 * (T)*exp(-(-364.295716885761) * invT);
  qf[18] *= k_f;
  qr[18] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[5] * ge[2])
                           : exp(-(g_RT[2] - g_RT[3] - g_RT[5] + g_RT[6])));
  // reaction 18:  HO2 + OH <=> H2O + O2
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (ge[3] * inv_ge[5] * ge[6] * inv_ge[4])
                           : exp(-(g_RT[3] - g_RT[4] - g_RT[5] + g_RT[6])));
  // reaction 19:  2 HO2 <=> H2O2 + O2
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (inv_ge[5] * ge[6] * ge[6] * inv_ge[7])
                           : exp(-(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[7])));
  // reaction 20:  2 HO2 <=> H2O2 + O2
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  qf[21] *= k_f;
  qr[21] *= k_f * (kc_fast ? (inv_ge[5] * ge[6] * ge[6] * inv_ge[7])
                           : exp(-(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[7])));
  // reaction 21:  H2O2 (+M) <=> 2 OH (+M)
  k_f = 2000000000000.0 * exp((0.9) * logT - (24531.4490385313) * invT);
  Corr = mixture + (2.7) * sc[1] + (6.5) * sc[4] + (0.2) * sc[5] +
         (6.7) * sc[7] + (0.5) * sc[8] + (-0.35) * sc[10] + (1.8) * sc[11] +
         (0.6) * sc[12];
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (14.034646087880946) +
                               (-3.1999999999999997) * logT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(0.43);
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[1] *= Corr * k_f;
  qr[1] *= Corr * k_f *
           (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[7])
                    : exp(-(-2.000000 * g_RT[3] + g_RT[7]))) *
           (refCinv);
  // reaction 22:  H + H2O2 <=> H2O + OH
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  qf[22] *= k_f;
  qr[22] *= k_f * (kc_fast ? (inv_ge[3] * ge[7] * ge[0] * inv_ge[4])
                           : exp(-(g_RT[0] - g_RT[3] - g_RT[4] + g_RT[7])));
  // reaction 23:  H + H2O2 <=> H2 + HO2
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  qf[23] *= k_f;
  qr[23] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[6] * ge[7] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[6] + g_RT[7])));
  // reaction 24:  H2O2 + O <=> HO2 + OH
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f * (kc_fast ? (inv_ge[3] * inv_ge[6] * ge[7] * ge[2])
                           : exp(-(g_RT[2] - g_RT[3] - g_RT[6] + g_RT[7])));
  // reaction 25:  H2O2 + OH <=> H2O + HO2
  k_f = 1740000.0 * exp(-(160.023811652608) * invT);
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge[7] * inv_ge[4])
                           : exp(-(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7])));
  // reaction 26:  H2O2 + OH <=> H2O + HO2
  k_f = 75900000.0 * exp(-(3658.40600853603) * invT);
  qf[26] *= k_f;
  qr[26] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge[7] * inv_ge[4])
                           : exp(-(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7])));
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

  for (int i = 0; i < 13; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 13; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[13];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[13] = {}, inv_ge[13] = {};
  if (kc_fast) {
    for (int i = 0; i < 13; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (1.5) * sc[1] + (11) * sc[4] +
                          (-1) * sc[9] + (-1) * sc[10] + (0.9) * sc[11] +
                          (2.8) * sc[12];

  {
    // reaction 14:  H + O2 (+M) <=> HO2 (+M)
    const amrex::Real k_f = 4650840.0 * exp((0.44) * logT);
    amrex::Real Corr = mixture + sc[1] + (13) * sc[4] + (-0.22) * sc[5] +
                       (-0.33) * sc[9] + (-0.2) * sc[10] + (0.9) * sc[11] +
                       (2.8) * sc[12];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (4.9190936664018095) + (-2.16) * logT -
                                 (264.08961118015225) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(0.5);
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[5] * inv_ge[6] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[5] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 21:  H2O2 (+M) <=> 2 OH (+M)
    const amrex::Real k_f =
      2000000000000.0 * exp((0.9) * logT - (24531.4490385313) * invT);
    amrex::Real Corr = mixture + (2.7) * sc[1] + (6.5) * sc[4] + (0.2) * sc[5] +
                       (6.7) * sc[7] + (0.5) * sc[8] + (-0.35) * sc[10] +
                       (1.8) * sc[11] + (0.6) * sc[12];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (14.034646087880946) +
                                 (-3.1999999999999997) * logT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(0.43);
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[7])
                                    : exp(-(-2.000000 * g_RT[3] + g_RT[7]))) *
                           (refCinv) * ((sc[3] * sc[3]));
    const amrex::Real qdot = qf - qr;
    wdot[3] += 2.000000 * qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 5:  H2 + M <=> 2 H + M
    const amrex::Real k_f =
      45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[1]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                                    : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
                           (refCinv) * ((sc[0] * sc[0]));
    const amrex::Real qdot = qf - qr;
    wdot[0] += 2.000000 * qdot;
    wdot[1] -= qdot;
  }

  {
    // reaction 6:  H2 + AR <=> 2 H + AR
    const amrex::Real k_f =
      5840000000000.0 * exp((-1.1) * logT - (52526.0549066012) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[9]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                                    : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
                           (refCinv) * ((sc[0] * sc[0]) * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += 2.000000 * qdot;
    wdot[1] -= qdot;
  }

  {
    // reaction 7:  H2 + HE <=> 2 H + HE
    const amrex::Real k_f =
      5840000000000.0 * exp((-1.1) * logT - (52526.0549066012) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[10]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                                    : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
                           (refCinv) * ((sc[0] * sc[0]) * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += 2.000000 * qdot;
    wdot[1] -= qdot;
  }

  {
    // reaction 8:  2 O + M <=> O2 + M
    const amrex::Real k_f = 6165.0 * exp((-0.5) * logT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * ((sc[2] * sc[2]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[5] * ge[2] * ge[2])
                                    : exp(-(2.000000 * g_RT[2] - g_RT[5]))) *
                           (refC) * (sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= 2.000000 * qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 9:  2 O + AR <=> O2 + AR
    const amrex::Real k_f = 18.86 * exp(-(-899.756525895793) * invT);
    const amrex::Real qf = k_f * ((sc[2] * sc[2]) * sc[9]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[5] * ge[2] * ge[2])
                                    : exp(-(2.000000 * g_RT[2] - g_RT[5]))) *
                           (refC) * (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= 2.000000 * qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 10:  2 O + HE <=> O2 + HE
    const amrex::Real k_f = 18.86 * exp(-(-899.756525895793) * invT);
    const amrex::Real qf = k_f * ((sc[2] * sc[2]) * sc[10]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[5] * ge[2] * ge[2])
                                    : exp(-(2.000000 * g_RT[2] - g_RT[5]))) *
                           (refC) * (sc[5] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= 2.000000 * qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 11:  H + O + M <=> OH + M
    const amrex::Real k_f = 4714000.0 * (invT);
    const amrex::Real Corr = mixture + (1.5) * sc[1] + (11) * sc[4] +
                             (-0.25) * sc[9] + (-0.25) * sc[10] +
                             (0.9) * sc[11] + (2.8) * sc[12];
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[2]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[3] * ge[0] * ge[2])
                                    : exp(-(g_RT[0] + g_RT[2] - g_RT[3]))) *
                           (refC) * (sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[2] -= qdot;
    wdot[3] += qdot;
  }

  {
    // reaction 12:  H2O + M <=> H + OH + M
    const amrex::Real k_f =
      6.064e+21 * exp((-3.322) * logT - (60783.8874513159) * invT);
    const amrex::Real Corr = mixture + (2) * sc[1] + (-1) * sc[4] +
                             (0.5) * sc[5] + sc[8] + (0.1) * sc[10] +
                             (0.9) * sc[11] + (2.8) * sc[12];
    const amrex::Real qf = Corr * k_f * (sc[4]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[3] * inv_ge[0] * ge[4])
                                    : exp(-(-g_RT[0] - g_RT[3] + g_RT[4]))) *
                           (refCinv) * (sc[0] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] += qdot;
    wdot[4] -= qdot;
  }

  {
    // reaction 13:  H2O + H2O <=> H + OH + H2O
    const amrex::Real k_f =
      1.006e+20 * exp((-2.44) * logT - (60476.9235358817) * invT);
    const amrex::Real qf = k_f * ((sc[4] * sc[4]));
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[3] * inv_ge[0] * ge[4])
                                    : exp(-(-g_RT[0] - g_RT[3] + g_RT[4]))) *
                           (refCinv) * (sc[0] * sc[3] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] += qdot;
    wdot[4] -= qdot;
  }

  {
    // reaction 0:  H + O2 <=> O + OH
    const amrex::Real k_f = 104000000.0 * exp(-(7692.21378906213) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[5] * ge[0] * inv_ge[2])
               : exp(-(g_RT[0] - g_RT[2] - g_RT[3] + g_RT[5]))) *
      (sc[2] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[2] += qdot;
    wdot[3] += qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 1:  H2 + O <=> H + OH
    const amrex::Real k_f = 3818000.0 * exp(-(3999.58885224819) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[3] * ge[2] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[3]))) *
      (sc[0] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[2] -= qdot;
    wdot[3] += qdot;
  }

  {
    // reaction 2:  H2 + O <=> H + OH
    const amrex::Real k_f = 879200000.0 * exp(-(9646.71845717134) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[3] * ge[2] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[3]))) *
      (sc[0] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[2] -= qdot;
    wdot[3] += qdot;
  }

  {
    // reaction 3:  H2 + OH <=> H + H2O
    const amrex::Real k_f =
      216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * ge[3] * inv_ge[0] * inv_ge[4])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[3] - g_RT[4]))) *
      (sc[0] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 4:  2 OH <=> H2O + O
    const amrex::Real k_f =
      0.0334 * exp((2.42) * logT - (-971.213699652618) * invT);
    const amrex::Real qf = k_f * ((sc[3] * sc[3]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * ge[3] * inv_ge[2] * inv_ge[4])
               : exp(-(-g_RT[2] + 2.000000 * g_RT[3] - g_RT[4]))) *
      (sc[2] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= 2.000000 * qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 15:  H + HO2 <=> H2 + O2
    const amrex::Real k_f =
      2.75 * exp((2.09) * logT - (-730.171543106709) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[5] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[5] + g_RT[6]))) *
      (sc[1] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[5] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 16:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 70790000.0 * exp(-(148.449762382136) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[3] * ge[0])
               : exp(-(g_RT[0] - 2.000000 * g_RT[3] + g_RT[6]))) *
      ((sc[3] * sc[3]));
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += 2.000000 * qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 17:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 28500.0 * (T)*exp(-(-364.295716885761) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[5] * ge[2])
               : exp(-(g_RT[2] - g_RT[3] - g_RT[5] + g_RT[6]))) *
      (sc[3] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[3] += qdot;
    wdot[5] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 18:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[5] * ge[6] * inv_ge[4])
               : exp(-(g_RT[3] - g_RT[4] - g_RT[5] + g_RT[6]))) *
      (sc[4] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[5] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 19:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * ge[6] * ge[6] * inv_ge[7])
               : exp(-(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[7]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[6] -= 2.000000 * qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 20:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 130000.0 * exp(-(-819.895585929539) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[5] * ge[6] * ge[6] * inv_ge[7])
               : exp(-(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[7]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[6] -= 2.000000 * qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 22:  H + H2O2 <=> H2O + OH
    const amrex::Real k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[7] * ge[0] * inv_ge[4])
               : exp(-(g_RT[0] - g_RT[3] - g_RT[4] + g_RT[7]))) *
      (sc[3] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += qdot;
    wdot[4] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 23:  H + H2O2 <=> H2 + HO2
    const amrex::Real k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[6] * ge[7] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[6] + g_RT[7]))) *
      (sc[1] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 24:  H2O2 + O <=> HO2 + OH
    const amrex::Real k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * inv_ge[6] * ge[7] * ge[2])
               : exp(-(g_RT[2] - g_RT[3] - g_RT[6] + g_RT[7]))) *
      (sc[3] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[3] += qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 25:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 1740000.0 * exp(-(160.023811652608) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge[7] * inv_ge[4])
               : exp(-(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7]))) *
      (sc[4] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 26:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 75900000.0 * exp(-(3658.40600853603) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge[7] * inv_ge[4])
               : exp(-(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7]))) *
      (sc[4] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 13; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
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
  amrex::Real c[13]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 13; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 13; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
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
  amrex::Real c[13]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 13; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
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
  amrex::Real c[13]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 13; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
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
  amrex::Real c[13];  // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 1.0080000000000000e+00;  // H
  XW += x[1] * 2.0160000000000000e+00;  // H2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 3.1998000000000001e+01;  // O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8013999999999999e+01;  // N2
  XW += x[9] * 3.9950000000000003e+01;  // AR
  XW += x[10] * 4.0026020000000004e+00; // HE
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 13; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 13; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // H
  kcharge[1] = 0;  // H2
  kcharge[2] = 0;  // O
  kcharge[3] = 0;  // OH
  kcharge[4] = 0;  // H2O
  kcharge[5] = 0;  // O2
  kcharge[6] = 0;  // HO2
  kcharge[7] = 0;  // H2O2
  kcharge[8] = 0;  // N2
  kcharge[9] = 0;  // AR
  kcharge[10] = 0; // HE
  kcharge[11] = 0; // CO
  kcharge[12] = 0; // CO2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[13];
  CKCHRG(kchrg);

  for (int id = 0; id < 13; ++id) {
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
  constexpr int n_entries = jacobian_entry<Precond, Csr>(196, 136, 126);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[13];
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
  for (int k = 0; k < 13; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[13];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[13] = {}, inv_ge[13] = {};
  if (kc_fast) {
    for (int i = 0; i < 13; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[13];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (1.5) * sc[1] + (11) * sc[4] +
                          (-1) * sc[9] + (-1) * sc[10] + (0.9) * sc[11] +
                          (2.8) * sc[12];

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[13];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 14: H + O2 (+M) <=> HO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[1] + (13) * sc[4] + (-0.22) * sc[5] + (-0.33) * sc[9] +
          (-0.2) * sc[10] + (0.9) * sc[11] + (2.8) * sc[12];
  // forward
  phi_f = sc[0] * sc[5];
  k_f = 4650840.0 * exp(0.44 * logT);
  dlnkfdT = 0.44 * invT;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (4.9190936664018095) +
         (-2.16) * logT - (264.08961118015225) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -1.72 * invT + (264.089611180152) * invT2;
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
  phi_r = sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[5] * ge[6] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[5]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[0] -= q; // H
  wdot[5] -= q; // O2
  wdot[6] += q; // HO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(5, 70, 70)] -= dqdci; // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(6, 84, 84)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(70, 5, 5)] -= dqdci;   // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(75, 75, 75)] -= dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(76, 89, 89)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(84, 6, 6)] -= dqdci;   // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(89, 76, 76)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci; // dwdot[HO2]/d[HO2]
  } else if (consP == 1) {
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(5, 70, 70)] -= dqdci; // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(6, 84, 84)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(14, 1, 1)] -= dqdci;   // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(19, 71, 71)] -= dqdci; // dwdot[O2]/d[H2]
    J[jacobian_entry<Precond, Csr>(20, 85, 85)] += dqdci; // dwdot[HO2]/d[H2]
    dqdci = 13 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(56, 4, 4)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(61, 74, 74)] -= dqdci; // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(62, 88, 88)] += dqdci; // dwdot[HO2]/d[H2O]
    dqdci = (-0.22) * dcdc_fac + k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(70, 5, 5)] -= dqdci;   // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(75, 75, 75)] -= dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(76, 89, 89)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(84, 6, 6)] -= dqdci;   // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(89, 76, 76)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci; // dwdot[HO2]/d[HO2]
    dqdci = (-0.33) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(126, 9, 9)] -= dqdci;   // dwdot[H]/d[AR]
    J[jacobian_entry<Precond, Csr>(131, 79, 79)] -= dqdci; // dwdot[O2]/d[AR]
    J[jacobian_entry<Precond, Csr>(132, 93, 93)] += dqdci; // dwdot[HO2]/d[AR]
    dqdci = (-0.2) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(140, 10, 10)] -= dqdci; // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(145, 80, 80)] -= dqdci; // dwdot[O2]/d[HE]
    J[jacobian_entry<Precond, Csr>(146, 94, 94)] += dqdci; // dwdot[HO2]/d[HE]
    dqdci = 0.9 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(154, 11, 11)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(159, 81, 81)] -= dqdci; // dwdot[O2]/d[CO]
    J[jacobian_entry<Precond, Csr>(160, 95, 95)] += dqdci; // dwdot[HO2]/d[CO]
    dqdci = 2.8 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(168, 12, 12)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(173, 82, 82)] -= dqdci; // dwdot[O2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(174, 96, 96)] += dqdci; // dwdot[HO2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[5];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = 14 * dcdc_fac;
    dqdc[5] = 0.78 * dcdc_fac + k_f * sc[0];
    dqdc[6] = dcdc_fac - k_r;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = 0.67 * dcdc_fac;
    dqdc[10] = 0.8 * dcdc_fac;
    dqdc[11] = 1.9 * dcdc_fac;
    dqdc[12] = 3.8 * dcdc_fac;
    for (int k = 0; k < 13; k++) {
      J[jacobian_entry<Precond, Csr>(14 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 5, 70 + k, 70 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 6, 84 + k, 84 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += dqdT; // dwdot[HO2]/dT

  // reaction 21: H2O2 (+M) <=> 2 OH (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (2.7) * sc[1] + (6.5) * sc[4] + (0.2) * sc[5] +
          (6.7) * sc[7] + (0.5) * sc[8] + (-0.35) * sc[10] + (1.8) * sc[11] +
          (0.6) * sc[12];
  // forward
  phi_f = sc[7];
  k_f = 2000000000000.0 * exp(0.9 * logT - (24531.4490385313) * invT);
  dlnkfdT = 0.9 * invT + (24531.4490385313) * invT2;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (14.034646087880946) +
         (-3.1999999999999997) * logT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -2.3 * invT + (24531.4490385313) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = 0.;
  Fcent2 = 0.43;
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
  phi_r = (sc[3] * sc[3]);
  Kc = refC * (kc_fast ? (ge[3] * ge[3] * inv_ge[7])
                       : exp(-2.000000 * g_RT[3] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7]) + (2.000000 * h_RT[3]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[3] += 2 * q; // OH
  wdot[7] -= q;     // H2O2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = -k_r * 2.000000 * sc[3];
    J[jacobian_entry<Precond, Csr>(45, 45, 45)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(49, 96, 96)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(101, 49, 49)] +=
      2 * dqdci; // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(105, 100, 100)] -=
      dqdci; // dwdot[H2O2]/d[H2O2]
  } else if (consP == 1) {
    dqdci = 2.7 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(17, 43, 43)] += 2 * dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(21, 99, 99)] -= dqdci; // dwdot[H2O2]/d[H2]
    dqdci = -k_r * 2.000000 * sc[3];
    J[jacobian_entry<Precond, Csr>(45, 45, 45)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(49, 101, 101)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = 6.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(59, 46, 46)] +=
      2 * dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(63, 102, 102)] -=
      dqdci; // dwdot[H2O2]/d[H2O]
    dqdci = 0.2 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(73, 47, 47)] += 2 * dqdci; // dwdot[OH]/d[O2]
    J[jacobian_entry<Precond, Csr>(77, 103, 103)] -= dqdci; // dwdot[H2O2]/d[O2]
    dqdci = 6.7 * dcdc_fac + k_f;
    J[jacobian_entry<Precond, Csr>(101, 49, 49)] +=
      2 * dqdci; // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(105, 105, 105)] -=
      dqdci; // dwdot[H2O2]/d[H2O2]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(115, 50, 50)] +=
      2 * dqdci; // dwdot[OH]/d[N2]
    J[jacobian_entry<Precond, Csr>(119, 106, 106)] -=
      dqdci; // dwdot[H2O2]/d[N2]
    dqdci = (-0.35) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(143, 52, 52)] +=
      2 * dqdci; // dwdot[OH]/d[HE]
    J[jacobian_entry<Precond, Csr>(147, 108, 108)] -=
      dqdci; // dwdot[H2O2]/d[HE]
    dqdci = 1.8 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(157, 53, 53)] +=
      2 * dqdci; // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(161, 109, 109)] -=
      dqdci; // dwdot[H2O2]/d[CO]
    dqdci = 0.6 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(171, 54, 54)] +=
      2 * dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(175, 110, 110)] -=
      dqdci; // dwdot[H2O2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = 3.7 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac - k_r * 2.000000 * sc[3];
    dqdc[4] = 7.5 * dcdc_fac;
    dqdc[5] = 1.2 * dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = 7.7 * dcdc_fac + k_f;
    dqdc[8] = 1.5 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = 0.65 * dcdc_fac;
    dqdc[11] = 2.8 * dcdc_fac;
    dqdc[12] = 1.6 * dcdc_fac;
    for (int k = 0; k < 13; k++) {
      J[jacobian_entry<Precond, Csr>(14 * k + 3, 42 + k, 42 + k)] +=
        2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 7, 98 + k, 98 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] -= dqdT;   // dwdot[H2O2]/dT

  // reaction 5: H2 + M <=> 2 H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1];
  k_f = 45770000000000.0 * exp(-1.4 * logT - (52526.0549066012) * invT);
  dlnkfdT = -1.4 * invT + (52526.0549066012) * invT2;
  // reverse
  phi_r = (sc[0] * sc[0]);
  Kc = refC * (kc_fast ? (inv_ge[1] * ge[0] * ge[0])
                       : exp(-2.000000 * g_RT[0] + g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1]) + (2.000000 * h_RT[0]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += 2 * q; // H
  wdot[1] -= q;     // H2
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * 2.000000 * sc[0];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] += 2 * dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(1, 14, 14)] -= dqdci;   // dwdot[H2]/d[H]
    dqdci = 1.5 * q_nocor + k_f;
    J[jacobian_entry<Precond, Csr>(14, 1, 1)] += 2 * dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(15, 15, 15)] -= dqdci;   // dwdot[H2]/d[H2]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(56, 4, 4)] += 2 * dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(57, 18, 18)] -= dqdci;   // dwdot[H2]/d[H2O]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(126, 9, 9)] += 2 * dqdci; // dwdot[H]/d[AR]
    J[jacobian_entry<Precond, Csr>(127, 23, 23)] -= dqdci;   // dwdot[H2]/d[AR]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(140, 10, 10)] += 2 * dqdci; // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(141, 24, 24)] -= dqdci; // dwdot[H2]/d[HE]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(154, 11, 11)] += 2 * dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(155, 25, 25)] -= dqdci; // dwdot[H2]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(168, 12, 12)] +=
      2 * dqdci;                                           // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(169, 26, 26)] -= dqdci; // dwdot[H2]/d[CO2]
  } else {
    dqdc[0] = q_nocor - k_r * 2.000000 * sc[0];
    dqdc[1] = 2.5 * q_nocor + k_f;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 12 * q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 0.0;
    dqdc[10] = 0.0;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = 3.8 * q_nocor;
    for (int k = 0; k < 13; k++) {
      J[jacobian_entry<Precond, Csr>(14 * k + 0, 0 + k, 0 + k)] += 2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 1, 14 + k, 14 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += 2 * dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] -= dqdT;     // dwdot[H2]/dT

  // reaction 6: H2 + AR <=> 2 H + AR
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[9];
  k_f = 5840000000000.0 * exp(-1.1 * logT - (52526.0549066012) * invT);
  dlnkfdT = -1.1 * invT + (52526.0549066012) * invT2;
  // reverse
  phi_r = (sc[0] * sc[0]) * sc[9];
  Kc = refC * (kc_fast ? (inv_ge[1] * ge[0] * ge[0])
                       : exp(-2.000000 * g_RT[0] + g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[1] + h_RT[9]) + (2.000000 * h_RT[0] + h_RT[9]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += 2 * q; // H
  wdot[1] -= q;     // H2
  dqdci = -k_r * 2.000000 * sc[0] * sc[9];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += 2 * dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] -= dqdci;   // dwdot[H2]/d[H]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] += 2 * dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] -= dqdci;   // dwdot[H2]/d[H2]
  dqdci = +k_f * sc[1] - k_r * sc[0] * sc[0];
  J[jacobian_entry<Precond, Csr>(126, 9, 9)] += 2 * dqdci;  // dwdot[H]/d[AR]
  J[jacobian_entry<Precond, Csr>(127, 23, 23)] -= dqdci;    // dwdot[H2]/d[AR]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += 2 * dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] -= dqdT;     // dwdot[H2]/dT

  // reaction 7: H2 + HE <=> 2 H + HE
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[10];
  k_f = 5840000000000.0 * exp(-1.1 * logT - (52526.0549066012) * invT);
  dlnkfdT = -1.1 * invT + (52526.0549066012) * invT2;
  // reverse
  phi_r = (sc[0] * sc[0]) * sc[10];
  Kc = refC * (kc_fast ? (inv_ge[1] * ge[0] * ge[0])
                       : exp(-2.000000 * g_RT[0] + g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[1] + h_RT[10]) + (2.000000 * h_RT[0] + h_RT[10]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += 2 * q; // H
  wdot[1] -= q;     // H2
  dqdci = -k_r * 2.000000 * sc[0] * sc[10];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += 2 * dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] -= dqdci;   // dwdot[H2]/d[H]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] += 2 * dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] -= dqdci;   // dwdot[H2]/d[H2]
  dqdci = +k_f * sc[1] - k_r * sc[0] * sc[0];
  J[jacobian_entry<Precond, Csr>(140, 10, 10)] += 2 * dqdci; // dwdot[H]/d[HE]
  J[jacobian_entry<Precond, Csr>(141, 24, 24)] -= dqdci;     // dwdot[H2]/d[HE]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += 2 * dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] -= dqdT;      // dwdot[H2]/dT

  // reaction 8: 2 O + M <=> O2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = (sc[2] * sc[2]);
  k_f = 6165.0 * exp(-0.5 * logT);
  dlnkfdT = -0.5 * invT;
  // reverse
  phi_r = sc[5];
  Kc = refCinv * (kc_fast ? (ge[5] * inv_ge[2] * inv_ge[2])
                          : exp(2.000000 * g_RT[2] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[2]) + (h_RT[5]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= 2 * q; // O
  wdot[5] += q;     // O2
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(16, 29, 29)] += -2 * dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(19, 71, 71)] += dqdci; // dwdot[O2]/d[H2]
    dqdci = +k_f * 2.000000 * sc[2];
    J[jacobian_entry<Precond, Csr>(30, 30, 30)] += -2 * dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(33, 72, 72)] += dqdci;      // dwdot[O2]/d[O]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(58, 32, 32)] +=
      -2 * dqdci;                                         // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(61, 74, 74)] += dqdci; // dwdot[O2]/d[H2O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(72, 33, 33)] += -2 * dqdci; // dwdot[O]/d[O2]
    J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci; // dwdot[O2]/d[O2]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(128, 37, 37)] +=
      -2 * dqdci;                                          // dwdot[O]/d[AR]
    J[jacobian_entry<Precond, Csr>(131, 79, 79)] += dqdci; // dwdot[O2]/d[AR]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(142, 38, 38)] +=
      -2 * dqdci;                                          // dwdot[O]/d[HE]
    J[jacobian_entry<Precond, Csr>(145, 80, 80)] += dqdci; // dwdot[O2]/d[HE]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(156, 39, 39)] +=
      -2 * dqdci;                                          // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(159, 81, 81)] += dqdci; // dwdot[O2]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(170, 40, 40)] +=
      -2 * dqdci;                                          // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(173, 82, 82)] += dqdci; // dwdot[O2]/d[CO2]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor + k_f * 2.000000 * sc[2];
    dqdc[3] = q_nocor;
    dqdc[4] = 12 * q_nocor;
    dqdc[5] = q_nocor - k_r;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 0.0;
    dqdc[10] = 0.0;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = 3.8 * q_nocor;
    for (int k = 0; k < 13; k++) {
      J[jacobian_entry<Precond, Csr>(14 * k + 2, 28 + k, 28 + k)] +=
        -2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 5, 70 + k, 70 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] += -2 * dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT;      // dwdot[O2]/dT

  // reaction 9: 2 O + AR <=> O2 + AR
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[2] * sc[2]) * sc[9];
  k_f = 18.86 * exp(-(-899.756525895793) * invT);
  dlnkfdT = (-899.756525895793) * invT2;
  // reverse
  phi_r = sc[5] * sc[9];
  Kc = refCinv * (kc_fast ? (ge[5] * inv_ge[2] * inv_ge[2])
                          : exp(2.000000 * g_RT[2] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[2] + h_RT[9]) + (h_RT[5] + h_RT[9]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= 2 * q; // O
  wdot[5] += q;     // O2
  dqdci = +k_f * 2.000000 * sc[2] * sc[9];
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] += -2 * dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(33, 72, 72)] += dqdci;      // dwdot[O2]/d[O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(72, 33, 33)] += -2 * dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci;      // dwdot[O2]/d[O2]
  dqdci = +k_f * sc[2] * sc[2] - k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(128, 37, 37)] += -2 * dqdci; // dwdot[O]/d[AR]
  J[jacobian_entry<Precond, Csr>(131, 79, 79)] += dqdci;      // dwdot[O2]/d[AR]
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] += -2 * dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT;       // dwdot[O2]/dT

  // reaction 10: 2 O + HE <=> O2 + HE
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[2] * sc[2]) * sc[10];
  k_f = 18.86 * exp(-(-899.756525895793) * invT);
  dlnkfdT = (-899.756525895793) * invT2;
  // reverse
  phi_r = sc[5] * sc[10];
  Kc = refCinv * (kc_fast ? (ge[5] * inv_ge[2] * inv_ge[2])
                          : exp(2.000000 * g_RT[2] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[2] + h_RT[10]) + (h_RT[5] + h_RT[10]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= 2 * q; // O
  wdot[5] += q;     // O2
  dqdci = +k_f * 2.000000 * sc[2] * sc[10];
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] += -2 * dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(33, 72, 72)] += dqdci;      // dwdot[O2]/d[O]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(72, 33, 33)] += -2 * dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci;      // dwdot[O2]/d[O2]
  dqdci = +k_f * sc[2] * sc[2] - k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(142, 38, 38)] += -2 * dqdci; // dwdot[O]/d[HE]
  J[jacobian_entry<Precond, Csr>(145, 80, 80)] += dqdci;      // dwdot[O2]/d[HE]
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] += -2 * dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT;       // dwdot[O2]/dT

  // reaction 11: H + O + M <=> OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (1.5) * sc[1] + (11) * sc[4] + (-0.25) * sc[9] +
          (-0.25) * sc[10] + (0.9) * sc[11] + (2.8) * sc[12];
  // forward
  phi_f = sc[0] * sc[2];
  k_f = 4714000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[3];
  Kc = refCinv * (kc_fast ? (ge[3] * inv_ge[0] * inv_ge[2])
                          : exp(g_RT[0] + g_RT[2] - g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[2]) + (h_RT[3]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(2, 28, 28)] -= dqdci; // dwdot[O]/d[H]
    J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(14, 1, 1)] -= dqdci;   // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(16, 29, 29)] -= dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(17, 43, 43)] += dqdci; // dwdot[OH]/d[H2]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(28, 2, 2)] -= dqdci;   // dwdot[H]/d[O]
    J[jacobian_entry<Precond, Csr>(30, 30, 30)] -= dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(31, 44, 44)] += dqdci; // dwdot[OH]/d[O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(42, 3, 3)] -= dqdci;   // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(44, 31, 31)] -= dqdci; // dwdot[O]/d[OH]
    J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(56, 4, 4)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(58, 32, 32)] -= dqdci; // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(59, 46, 46)] += dqdci; // dwdot[OH]/d[H2O]
    dqdci = (-0.25) * q_nocor;
    J[jacobian_entry<Precond, Csr>(126, 9, 9)] -= dqdci;   // dwdot[H]/d[AR]
    J[jacobian_entry<Precond, Csr>(128, 37, 37)] -= dqdci; // dwdot[O]/d[AR]
    J[jacobian_entry<Precond, Csr>(129, 51, 51)] += dqdci; // dwdot[OH]/d[AR]
    dqdci = (-0.25) * q_nocor;
    J[jacobian_entry<Precond, Csr>(140, 10, 10)] -= dqdci; // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(142, 38, 38)] -= dqdci; // dwdot[O]/d[HE]
    J[jacobian_entry<Precond, Csr>(143, 52, 52)] += dqdci; // dwdot[OH]/d[HE]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(154, 11, 11)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(156, 39, 39)] -= dqdci; // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(157, 53, 53)] += dqdci; // dwdot[OH]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(168, 12, 12)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(170, 40, 40)] -= dqdci; // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(171, 54, 54)] += dqdci; // dwdot[OH]/d[CO2]
  } else {
    dqdc[0] = q_nocor + k_f * sc[2];
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor + k_f * sc[0];
    dqdc[3] = q_nocor - k_r;
    dqdc[4] = 12 * q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 0.75 * q_nocor;
    dqdc[10] = 0.75 * q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = 3.8 * q_nocor;
    for (int k = 0; k < 13; k++) {
      J[jacobian_entry<Precond, Csr>(14 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 2, 28 + k, 28 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 3, 42 + k, 42 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT

  // reaction 12: H2O + M <=> H + OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (2) * sc[1] + (-1) * sc[4] + (0.5) * sc[5] + sc[8] +
          (0.1) * sc[10] + (0.9) * sc[11] + (2.8) * sc[12];
  // forward
  phi_f = sc[4];
  k_f = 6.064e+21 * exp(-3.322 * logT - (60783.8874513159) * invT);
  dlnkfdT = -3.322 * invT + (60783.8874513159) * invT2;
  // reverse
  phi_r = sc[0] * sc[3];
  Kc = refC * (kc_fast ? (ge[3] * ge[0] * inv_ge[4])
                       : exp(-g_RT[0] - g_RT[3] + g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4]) + (h_RT[0] + h_RT[3]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[3] += q; // OH
  wdot[4] -= q; // H2O
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[3];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
    J[jacobian_entry<Precond, Csr>(4, 56, 56)] -= dqdci; // dwdot[H2O]/d[H]
    dqdci = 2 * q_nocor;
    J[jacobian_entry<Precond, Csr>(14, 1, 1)] += dqdci;   // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(17, 43, 43)] += dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(18, 57, 57)] -= dqdci; // dwdot[H2O]/d[H2]
    dqdci = -k_r * sc[0];
    J[jacobian_entry<Precond, Csr>(42, 3, 3)] += dqdci;   // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(46, 59, 59)] -= dqdci; // dwdot[H2O]/d[OH]
    dqdci = (-1) * q_nocor + k_f;
    J[jacobian_entry<Precond, Csr>(56, 4, 4)] += dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(59, 46, 46)] += dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(60, 60, 60)] -= dqdci; // dwdot[H2O]/d[H2O]
    dqdci = 0.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(70, 5, 5)] += dqdci;   // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(73, 47, 47)] += dqdci; // dwdot[OH]/d[O2]
    J[jacobian_entry<Precond, Csr>(74, 61, 61)] -= dqdci; // dwdot[H2O]/d[O2]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(112, 8, 8)] += dqdci;   // dwdot[H]/d[N2]
    J[jacobian_entry<Precond, Csr>(115, 50, 50)] += dqdci; // dwdot[OH]/d[N2]
    J[jacobian_entry<Precond, Csr>(116, 64, 64)] -= dqdci; // dwdot[H2O]/d[N2]
    dqdci = 0.1 * q_nocor;
    J[jacobian_entry<Precond, Csr>(140, 10, 10)] += dqdci; // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(143, 52, 52)] += dqdci; // dwdot[OH]/d[HE]
    J[jacobian_entry<Precond, Csr>(144, 66, 66)] -= dqdci; // dwdot[H2O]/d[HE]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(154, 11, 11)] += dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(157, 53, 53)] += dqdci; // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(158, 67, 67)] -= dqdci; // dwdot[H2O]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(168, 12, 12)] += dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(171, 54, 54)] += dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(172, 68, 68)] -= dqdci; // dwdot[H2O]/d[CO2]
  } else {
    dqdc[0] = q_nocor - k_r * sc[3];
    dqdc[1] = 3 * q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor - k_r * sc[0];
    dqdc[4] = +k_f;
    dqdc[5] = 1.5 * q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 2 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 1.1 * q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = 3.8 * q_nocor;
    for (int k = 0; k < 13; k++) {
      J[jacobian_entry<Precond, Csr>(14 * k + 0, 0 + k, 0 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 3, 42 + k, 42 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(14 * k + 4, 56 + k, 56 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] -= dqdT; // dwdot[H2O]/dT

  // reaction 13: H2O + H2O <=> H + OH + H2O
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[4] * sc[4]);
  k_f = 1.006e+20 * exp(-2.44 * logT - (60476.9235358817) * invT);
  dlnkfdT = -2.44 * invT + (60476.9235358817) * invT2;
  // reverse
  phi_r = sc[0] * sc[3] * sc[4];
  Kc = refC * (kc_fast ? (ge[3] * ge[0] * inv_ge[4])
                       : exp(-g_RT[0] - g_RT[3] + g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[4]) + (h_RT[0] + h_RT[3] + h_RT[4]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[3] += q; // OH
  wdot[4] -= q; // H2O
  dqdci = -k_r * sc[3] * sc[4];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 56, 56)] -= dqdci; // dwdot[H2O]/d[H]
  dqdci = -k_r * sc[0] * sc[4];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] -= dqdci; // dwdot[H2O]/d[OH]
  dqdci = +k_f * 2.000000 * sc[4] - k_r * sc[0] * sc[3];
  J[jacobian_entry<Precond, Csr>(56, 4, 4)] += dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] += dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] -= dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] -= dqdT; // dwdot[H2O]/dT

  // reaction 0: H + O2 <=> O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[5];
  k_f = 104000000.0 * exp(-(7692.21378906213) * invT);
  dlnkfdT = (7692.21378906213) * invT2;
  // reverse
  phi_r = sc[2] * sc[3];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[5] * inv_ge[0] * ge[2])
             : exp(g_RT[0] - g_RT[2] - g_RT[3] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[5]) + (h_RT[2] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[2] += q; // O
  wdot[3] += q; // OH
  wdot[5] -= q; // O2
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(2, 28, 28)] += dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(5, 70, 70)] -= dqdci; // dwdot[O2]/d[H]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(28, 2, 2)] -= dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] += dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 44, 44)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(33, 72, 72)] -= dqdci; // dwdot[O2]/d[O]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] -= dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 31, 31)] += dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(47, 73, 73)] -= dqdci; // dwdot[O2]/d[OH]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(70, 5, 5)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(72, 33, 33)] += dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(73, 47, 47)] += dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] += dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] -= dqdT; // dwdot[O2]/dT

  // reaction 1: H2 + O <=> H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[2];
  k_f = 3818000.0 * exp(-(3999.58885224819) * invT);
  dlnkfdT = (3999.58885224819) * invT2;
  // reverse
  phi_r = sc[0] * sc[3];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[3] * inv_ge[2] * ge[0])
             : exp(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[2]) + (h_RT[0] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] -= dqdci; // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(2, 28, 28)] -= dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] += dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] -= dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(16, 29, 29)] -= dqdci; // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(17, 43, 43)] += dqdci; // dwdot[OH]/d[H2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(28, 2, 2)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 16, 16)] -= dqdci; // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 44, 44)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 17, 17)] -= dqdci; // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 31, 31)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT

  // reaction 2: H2 + O <=> H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[2];
  k_f = 879200000.0 * exp(-(9646.71845717134) * invT);
  dlnkfdT = (9646.71845717134) * invT2;
  // reverse
  phi_r = sc[0] * sc[3];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[3] * inv_ge[2] * ge[0])
             : exp(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[2]) + (h_RT[0] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] -= dqdci; // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(2, 28, 28)] -= dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] += dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] -= dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(16, 29, 29)] -= dqdci; // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(17, 43, 43)] += dqdci; // dwdot[OH]/d[H2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(28, 2, 2)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 16, 16)] -= dqdci; // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 44, 44)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 17, 17)] -= dqdci; // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 31, 31)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT

  // reaction 3: H2 + OH <=> H + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[3];
  k_f = 216.0 * exp(1.51 * logT - (1726.04299990077) * invT);
  dlnkfdT = 1.51 * invT + (1726.04299990077) * invT2;
  // reverse
  phi_r = sc[0] * sc[4];
  Kc =
    (kc_fast ? (inv_ge[1] * inv_ge[3] * ge[0] * ge[4])
             : exp(-g_RT[0] + g_RT[1] + g_RT[3] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[3]) + (h_RT[0] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] -= dqdci; // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] -= dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 56, 56)] += dqdci; // dwdot[H2O]/d[H]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] += dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] -= dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(17, 43, 43)] -= dqdci; // dwdot[OH]/d[H2]
  J[jacobian_entry<Precond, Csr>(18, 57, 57)] += dqdci; // dwdot[H2O]/d[H2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 17, 17)] -= dqdci; // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(56, 4, 4)] += dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 18, 18)] -= dqdci; // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] -= dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] += dqdT; // dwdot[H2O]/dT

  // reaction 4: 2 OH <=> H2O + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[3] * sc[3]);
  k_f = 0.0334 * exp(2.42 * logT - (-971.213699652618) * invT);
  dlnkfdT = 2.42 * invT + (-971.213699652618) * invT2;
  // reverse
  phi_r = sc[2] * sc[4];
  Kc =
    (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[2] * ge[4])
             : exp(-g_RT[2] + 2.000000 * g_RT[3] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[3]) + (h_RT[2] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q;     // O
  wdot[3] -= 2 * q; // OH
  wdot[4] += q;     // H2O
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] += dqdci;      // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 44, 44)] += -2 * dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(32, 58, 58)] += dqdci;      // dwdot[H2O]/d[O]
  dqdci = +k_f * 2.000000 * sc[3];
  J[jacobian_entry<Precond, Csr>(44, 31, 31)] += dqdci;      // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += -2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] += dqdci;      // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(58, 32, 32)] += dqdci;      // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] += -2 * dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] += dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += -2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] += dqdT;      // dwdot[H2O]/dT

  // reaction 15: H + HO2 <=> H2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[6];
  k_f = 2.75 * exp(2.09 * logT - (-730.171543106709) * invT);
  dlnkfdT = 2.09 * invT + (-730.171543106709) * invT2;
  // reverse
  phi_r = sc[1] * sc[5];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * ge[5] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[6]) + (h_RT[1] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[1] += q; // H2
  wdot[5] += q; // O2
  wdot[6] -= q; // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] += dqdci; // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(5, 70, 70)] += dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(6, 84, 84)] -= dqdci; // dwdot[HO2]/d[H]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] -= dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] += dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(19, 71, 71)] += dqdci; // dwdot[O2]/d[H2]
  J[jacobian_entry<Precond, Csr>(20, 85, 85)] -= dqdci; // dwdot[HO2]/d[H2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(70, 5, 5)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(71, 19, 19)] += dqdci; // dwdot[H2]/d[O2]
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(76, 89, 89)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(84, 6, 6)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 20, 20)] += dqdci; // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(89, 76, 76)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] += dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] -= dqdT; // dwdot[HO2]/dT

  // reaction 16: H + HO2 <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[6];
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  dlnkfdT = (148.449762382136) * invT2;
  // reverse
  phi_r = (sc[3] * sc[3]);
  Kc =
    (kc_fast ? (ge[3] * inv_ge[6] * ge[3] * inv_ge[0])
             : exp(g_RT[0] - 2.000000 * g_RT[3] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[6]) + (2.000000 * h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;     // H
  wdot[3] += 2 * q; // OH
  wdot[6] -= q;     // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;       // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] += 2 * dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(6, 84, 84)] -= dqdci;     // dwdot[HO2]/d[H]
  dqdci = -k_r * 2.000000 * sc[3];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] -= dqdci;       // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 87, 87)] -= dqdci;     // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(84, 6, 6)] -= dqdci;       // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(87, 48, 48)] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci;     // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT;     // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] -= dqdT;     // dwdot[HO2]/dT

  // reaction 17: HO2 + O <=> O2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[6];
  k_f = 28500.0 * (T)*exp(-(-364.295716885761) * invT);
  dlnkfdT = 1 * invT + (-364.295716885761) * invT2;
  // reverse
  phi_r = sc[3] * sc[5];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[6] * ge[5] * inv_ge[2])
             : exp(g_RT[2] - g_RT[3] - g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[6]) + (h_RT[3] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  wdot[5] += q; // O2
  wdot[6] -= q; // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 44, 44)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(33, 72, 72)] += dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(34, 86, 86)] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(44, 31, 31)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(47, 73, 73)] += dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 87, 87)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(72, 33, 33)] -= dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(73, 47, 47)] += dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(76, 89, 89)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(86, 34, 34)] -= dqdci; // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(87, 48, 48)] += dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(89, 76, 76)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] -= dqdT; // dwdot[HO2]/dT

  // reaction 18: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[6];
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  dlnkfdT = (-250.100108148887) * invT2;
  // reverse
  phi_r = sc[4] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[5] * inv_ge[6] * ge[4])
             : exp(g_RT[3] - g_RT[4] - g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[6]) + (h_RT[4] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  wdot[5] += q; // O2
  wdot[6] -= q; // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(47, 73, 73)] += dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 87, 87)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(61, 74, 74)] += dqdci; // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(62, 88, 88)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(73, 47, 47)] -= dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(74, 61, 61)] += dqdci; // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(76, 89, 89)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(87, 48, 48)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(88, 62, 62)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(89, 76, 76)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] -= dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] -= dqdT; // dwdot[HO2]/dT

  // reaction 19: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  dlnkfdT = (6029.57645038221) * invT2;
  // reverse
  phi_r = sc[5] * sc[7];
  Kc =
    (kc_fast ? (ge[5] * inv_ge[6] * inv_ge[6] * ge[7])
             : exp(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[5] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;     // O2
  wdot[6] -= 2 * q; // HO2
  wdot[7] += q;     // H2O2
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci;      // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(76, 89, 89)] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(77, 103, 98)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(89, 76, 76)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] +=
    -2 * dqdci;                                          // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 104, 99)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(103, 77, 77)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(104, 91, 91)] +=
    -2 * dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] +=
    dqdci;                                              // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] += dqdT;    // dwdot[H2O2]/dT

  // reaction 20: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  dlnkfdT = (-819.895585929539) * invT2;
  // reverse
  phi_r = sc[5] * sc[7];
  Kc =
    (kc_fast ? (ge[5] * inv_ge[6] * inv_ge[6] * ge[7])
             : exp(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[5] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;     // O2
  wdot[6] -= 2 * q; // HO2
  wdot[7] += q;     // H2O2
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(75, 75, 75)] += dqdci;      // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(76, 89, 89)] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(77, 103, 98)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(89, 76, 76)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] +=
    -2 * dqdci;                                          // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 104, 99)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(103, 77, 77)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(104, 91, 91)] +=
    -2 * dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] +=
    dqdci;                                              // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(187, 83, 83)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] += dqdT;    // dwdot[H2O2]/dT

  // reaction 22: H + H2O2 <=> H2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[7];
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  dlnkfdT = (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[3] * sc[4];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[7] * inv_ge[0] * ge[4])
             : exp(g_RT[0] - g_RT[3] - g_RT[4] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[7]) + (h_RT[3] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[3] += q; // OH
  wdot[4] += q; // H2O
  wdot[7] -= q; // H2O2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 42, 42)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 56, 56)] += dqdci; // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(7, 98, 93)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(42, 3, 3)] -= dqdci;    // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci;  // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] += dqdci;  // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(49, 101, 96)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(56, 4, 4)] -= dqdci;    // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] += dqdci;  // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] += dqdci;  // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(63, 102, 97)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(98, 7, 7)] -= dqdci;    // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(101, 49, 49)] += dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(102, 63, 63)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] += dqdT;   // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 23: H + H2O2 <=> H2 + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[7];
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  dlnkfdT = (4000.59529131519) * invT2;
  // reverse
  phi_r = sc[1] * sc[6];
  Kc =
    (kc_fast ? (ge[1] * ge[6] * inv_ge[7] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[7]) + (h_RT[1] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[1] += q; // H2
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 14, 14)] += dqdci; // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(6, 84, 84)] += dqdci; // dwdot[HO2]/d[H]
  J[jacobian_entry<Precond, Csr>(7, 98, 93)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(14, 1, 1)] -= dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 15, 15)] += dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(20, 85, 85)] += dqdci; // dwdot[HO2]/d[H2]
  J[jacobian_entry<Precond, Csr>(21, 99, 94)] -= dqdci; // dwdot[H2O2]/d[H2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(84, 6, 6)] -= dqdci;    // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 20, 20)] += dqdci;  // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;  // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 104, 99)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(98, 7, 7)] -= dqdci;    // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(99, 21, 21)] += dqdci;  // dwdot[H2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(104, 91, 91)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(182, 13, 13)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(183, 27, 27)] += dqdT;   // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 24: H2O2 + O <=> HO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[7];
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  dlnkfdT = 2 * invT + (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[3] * sc[6];
  Kc =
    (kc_fast ? (ge[3] * ge[6] * inv_ge[7] * inv_ge[2])
             : exp(g_RT[2] - g_RT[3] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[7]) + (h_RT[3] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(30, 30, 30)] -= dqdci;  // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 44, 44)] += dqdci;  // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(34, 86, 86)] += dqdci;  // dwdot[HO2]/d[O]
  J[jacobian_entry<Precond, Csr>(35, 100, 95)] -= dqdci; // dwdot[H2O2]/d[O]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(44, 31, 31)] -= dqdci;  // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] += dqdci;  // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 87, 87)] += dqdci;  // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(49, 101, 96)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(86, 34, 34)] -= dqdci;  // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(87, 48, 48)] += dqdci;  // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;  // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 104, 99)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(100, 35, 35)] -= dqdci; // dwdot[O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(101, 49, 49)] += dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(104, 91, 91)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(184, 41, 41)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 25: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 1740000.0 * exp(-(160.023811652608) * invT);
  dlnkfdT = (160.023811652608) * invT2;
  // reverse
  phi_r = sc[4] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[7] * ge[4])
             : exp(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[7]) + (h_RT[4] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] -= dqdci;  // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] += dqdci;  // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 87, 87)] += dqdci;  // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(49, 101, 96)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] -= dqdci;  // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] += dqdci;  // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(62, 88, 88)] += dqdci;  // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(63, 102, 97)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(87, 48, 48)] -= dqdci;  // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(88, 62, 62)] += dqdci;  // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;  // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 104, 99)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(101, 49, 49)] -= dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(102, 63, 63)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(104, 91, 91)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] += dqdT;   // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 26: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 75900000.0 * exp(-(3658.40600853603) * invT);
  dlnkfdT = (3658.40600853603) * invT2;
  // reverse
  phi_r = sc[4] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[7] * ge[4])
             : exp(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[7]) + (h_RT[4] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(45, 45, 45)] -= dqdci;  // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 59, 59)] += dqdci;  // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 87, 87)] += dqdci;  // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(49, 101, 96)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(59, 46, 46)] -= dqdci;  // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 60, 60)] += dqdci;  // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(62, 88, 88)] += dqdci;  // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(63, 102, 97)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(87, 48, 48)] -= dqdci;  // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(88, 62, 62)] += dqdci;  // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;  // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(91, 104, 99)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(101, 49, 49)] -= dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(102, 63, 63)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(104, 91, 91)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(105, 105, 100)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(185, 55, 55)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(186, 69, 69)] += dqdT;   // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(188, 97, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(189, 111, 101)] -= dqdT; // dwdot[H2O2]/dT

  amrex::Real c_R[13], dcRdT[13], e_RT[13];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 13; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 13; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[13];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[27];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[41];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[55];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[69];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[83];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[92];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[101];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[103];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[105];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[107];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[109];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[111];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[13];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[27];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[41];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[55];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[69];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[83];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[97];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[111];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[113];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[115];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[117];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[119];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[121];
    }
  } else {
    for (int k = 0; k < 13; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[182 + k];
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
      dehmixdc += eh_RT[1] * J[14];
      dehmixdc += eh_RT[2] * J[28];
      dehmixdc += eh_RT[3] * J[42];
      dehmixdc += eh_RT[4] * J[56];
      dehmixdc += eh_RT[5] * J[70];
      dehmixdc += eh_RT[6] * J[84];
      dehmixdc += eh_RT[7] * J[93];
      J[112] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[2] * J[29];
      dehmixdc += eh_RT[3] * J[43];
      dehmixdc += eh_RT[4] * J[57];
      dehmixdc += eh_RT[5] * J[71];
      dehmixdc += eh_RT[6] * J[85];
      dehmixdc += eh_RT[7] * J[94];
      J[113] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[2] * J[30];
      dehmixdc += eh_RT[3] * J[44];
      dehmixdc += eh_RT[4] * J[58];
      dehmixdc += eh_RT[5] * J[72];
      dehmixdc += eh_RT[6] * J[86];
      dehmixdc += eh_RT[7] * J[95];
      J[114] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[31];
      dehmixdc += eh_RT[3] * J[45];
      dehmixdc += eh_RT[4] * J[59];
      dehmixdc += eh_RT[5] * J[73];
      dehmixdc += eh_RT[6] * J[87];
      dehmixdc += eh_RT[7] * J[96];
      J[115] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[32];
      dehmixdc += eh_RT[3] * J[46];
      dehmixdc += eh_RT[4] * J[60];
      dehmixdc += eh_RT[5] * J[74];
      dehmixdc += eh_RT[6] * J[88];
      dehmixdc += eh_RT[7] * J[97];
      J[116] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[33];
      dehmixdc += eh_RT[3] * J[47];
      dehmixdc += eh_RT[4] * J[61];
      dehmixdc += eh_RT[5] * J[75];
      dehmixdc += eh_RT[6] * J[89];
      dehmixdc += eh_RT[7] * J[98];
      J[117] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[34];
      dehmixdc += eh_RT[3] * J[48];
      dehmixdc += eh_RT[4] * J[62];
      dehmixdc += eh_RT[5] * J[76];
      dehmixdc += eh_RT[6] * J[90];
      dehmixdc += eh_RT[7] * J[99];
      J[118] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[35];
      dehmixdc += eh_RT[3] * J[49];
      dehmixdc += eh_RT[4] * J[63];
      dehmixdc += eh_RT[5] * J[77];
      dehmixdc += eh_RT[6] * J[91];
      dehmixdc += eh_RT[7] * J[100];
      J[119] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[50];
      dehmixdc += eh_RT[4] * J[64];
      dehmixdc += eh_RT[5] * J[78];
      dehmixdc += eh_RT[8] * J[102];
      J[120] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[51];
      dehmixdc += eh_RT[4] * J[65];
      dehmixdc += eh_RT[5] * J[79];
      dehmixdc += eh_RT[9] * J[104];
      J[121] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[38];
      dehmixdc += eh_RT[3] * J[52];
      dehmixdc += eh_RT[4] * J[66];
      dehmixdc += eh_RT[5] * J[80];
      dehmixdc += eh_RT[10] * J[106];
      J[122] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[2] * J[39];
      dehmixdc += eh_RT[3] * J[53];
      dehmixdc += eh_RT[4] * J[67];
      dehmixdc += eh_RT[5] * J[81];
      dehmixdc += eh_RT[11] * J[108];
      J[123] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[2] * J[40];
      dehmixdc += eh_RT[3] * J[54];
      dehmixdc += eh_RT[4] * J[68];
      dehmixdc += eh_RT[5] * J[82];
      dehmixdc += eh_RT[12] * J[110];
      J[124] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      // dTdot/dT
      J[125] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[14];
      dehmixdc += eh_RT[2] * J[28];
      dehmixdc += eh_RT[3] * J[42];
      dehmixdc += eh_RT[4] * J[56];
      dehmixdc += eh_RT[5] * J[70];
      dehmixdc += eh_RT[6] * J[84];
      dehmixdc += eh_RT[7] * J[98];
      J[122] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[2] * J[29];
      dehmixdc += eh_RT[3] * J[43];
      dehmixdc += eh_RT[4] * J[57];
      dehmixdc += eh_RT[5] * J[71];
      dehmixdc += eh_RT[6] * J[85];
      dehmixdc += eh_RT[7] * J[99];
      J[123] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[2] * J[30];
      dehmixdc += eh_RT[3] * J[44];
      dehmixdc += eh_RT[4] * J[58];
      dehmixdc += eh_RT[5] * J[72];
      dehmixdc += eh_RT[6] * J[86];
      dehmixdc += eh_RT[7] * J[100];
      J[124] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[31];
      dehmixdc += eh_RT[3] * J[45];
      dehmixdc += eh_RT[4] * J[59];
      dehmixdc += eh_RT[5] * J[73];
      dehmixdc += eh_RT[6] * J[87];
      dehmixdc += eh_RT[7] * J[101];
      J[125] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[32];
      dehmixdc += eh_RT[3] * J[46];
      dehmixdc += eh_RT[4] * J[60];
      dehmixdc += eh_RT[5] * J[74];
      dehmixdc += eh_RT[6] * J[88];
      dehmixdc += eh_RT[7] * J[102];
      J[126] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[33];
      dehmixdc += eh_RT[3] * J[47];
      dehmixdc += eh_RT[4] * J[61];
      dehmixdc += eh_RT[5] * J[75];
      dehmixdc += eh_RT[6] * J[89];
      dehmixdc += eh_RT[7] * J[103];
      J[127] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[34];
      dehmixdc += eh_RT[3] * J[48];
      dehmixdc += eh_RT[4] * J[62];
      dehmixdc += eh_RT[5] * J[76];
      dehmixdc += eh_RT[6] * J[90];
      dehmixdc += eh_RT[7] * J[104];
      J[128] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[35];
      dehmixdc += eh_RT[3] * J[49];
      dehmixdc += eh_RT[4] * J[63];
      dehmixdc += eh_RT[5] * J[77];
      dehmixdc += eh_RT[6] * J[91];
      dehmixdc += eh_RT[7] * J[105];
      J[129] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[50];
      dehmixdc += eh_RT[4] * J[64];
      dehmixdc += eh_RT[5] * J[78];
      dehmixdc += eh_RT[6] * J[92];
      dehmixdc += eh_RT[7] * J[106];
      dehmixdc += eh_RT[8] * J[112];
      J[130] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[51];
      dehmixdc += eh_RT[4] * J[65];
      dehmixdc += eh_RT[5] * J[79];
      dehmixdc += eh_RT[6] * J[93];
      dehmixdc += eh_RT[7] * J[107];
      dehmixdc += eh_RT[9] * J[114];
      J[131] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[38];
      dehmixdc += eh_RT[3] * J[52];
      dehmixdc += eh_RT[4] * J[66];
      dehmixdc += eh_RT[5] * J[80];
      dehmixdc += eh_RT[6] * J[94];
      dehmixdc += eh_RT[7] * J[108];
      dehmixdc += eh_RT[10] * J[116];
      J[132] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[2] * J[39];
      dehmixdc += eh_RT[3] * J[53];
      dehmixdc += eh_RT[4] * J[67];
      dehmixdc += eh_RT[5] * J[81];
      dehmixdc += eh_RT[6] * J[95];
      dehmixdc += eh_RT[7] * J[109];
      dehmixdc += eh_RT[11] * J[118];
      J[133] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[2] * J[40];
      dehmixdc += eh_RT[3] * J[54];
      dehmixdc += eh_RT[4] * J[68];
      dehmixdc += eh_RT[5] * J[82];
      dehmixdc += eh_RT[6] * J[96];
      dehmixdc += eh_RT[7] * J[110];
      dehmixdc += eh_RT[12] * J[120];
      J[134] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      // dTdot/dT
      J[135] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 13; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 13; ++m) {
        dehmixdc += eh_RT[m] * J[k * 14 + m];
      }
      J[k * 14 + 13] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[195] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
constexpr int NUM_PRECOND_JAC_ENTRIES = 126;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[15] = {0,   14,  28,  42,  56,  70,  84, 93,
                          102, 104, 106, 108, 110, 112, 126};
  constexpr int ci[126] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,  3,  4,  5,  6,  7,
    8,  9,  10, 11, 12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
    12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,  3,  4,  5,
    6,  7,  13, 0,  1,  2,  3,  4,  5,  6,  7,  13, 8,  13, 9,  13, 10, 13,
    11, 13, 12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13};
  for (int i = 0; i < 15; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 126; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[13];

  for (int k = 0; k < 13; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 13; k++) {
    J[182 + k] *= 1.e-6;
    J[k * 14 + 13] *= 1.e6;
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
constexpr int NUM_JAC_ENTRIES = 136;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[15] = {0,   14,  28,  42,  56,  70,  84, 98,
                          112, 114, 116, 118, 120, 122, 136};
  constexpr int ci[136] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,
    9,  10, 11, 12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
    12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 8,  13, 9,  13, 10, 13, 11,
    13, 12, 13, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13};
  for (int i = 0; i < 15; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 136; ++i) {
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
  amrex::Real c[13];

  for (int k = 0; k < 13; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 13; k++) {
    J[182 + k] *= 1.e-6;
    J[k * 14 + 13] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 55;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 3718;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 13;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLITE(int* NLITE)
{
  *NLITE = 3;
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
  EPS[0] = 1.45000000E+02;
  EPS[1] = 3.80000000E+01;
  EPS[2] = 8.00000000E+01;
  EPS[3] = 8.00000000E+01;
  EPS[4] = 5.72400000E+02;
  EPS[5] = 1.07400000E+02;
  EPS[6] = 1.07400000E+02;
  EPS[7] = 1.07400000E+02;
  EPS[8] = 9.75300000E+01;
  EPS[9] = 1.36500000E+02;
  EPS[10] = 1.02000000E+01;
  EPS[11] = 9.81000000E+01;
  EPS[12] = 2.44000000E+02;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.05000000E+00;
  SIG[1] = 2.92000000E+00;
  SIG[2] = 2.75000000E+00;
  SIG[3] = 2.75000000E+00;
  SIG[4] = 2.60500000E+00;
  SIG[5] = 3.45800000E+00;
  SIG[6] = 3.45800000E+00;
  SIG[7] = 3.45800000E+00;
  SIG[8] = 3.62100000E+00;
  SIG[9] = 3.33000000E+00;
  SIG[10] = 2.57600000E+00;
  SIG[11] = 3.65000000E+00;
  SIG[12] = 3.76300000E+00;
}

// the dipole moment in Debye
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetDIP(amrex::Real* DIP)
{
  DIP[0] = 0.00000000E+00;
  DIP[1] = 0.00000000E+00;
  DIP[2] = 0.00000000E+00;
  DIP[3] = 0.00000000E+00;
  DIP[4] = 1.84400000E+00;
  DIP[5] = 0.00000000E+00;
  DIP[6] = 0.00000000E+00;
  DIP[7] = 0.00000000E+00;
  DIP[8] = 0.00000000E+00;
  DIP[9] = 0.00000000E+00;
  DIP[10] = 0.00000000E+00;
  DIP[11] = 0.00000000E+00;
  DIP[12] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 0.00000000E+00;
  POL[1] = 7.90000000E-01;
  POL[2] = 0.00000000E+00;
  POL[3] = 0.00000000E+00;
  POL[4] = 0.00000000E+00;
  POL[5] = 1.60000000E+00;
  POL[6] = 0.00000000E+00;
  POL[7] = 0.00000000E+00;
  POL[8] = 1.76000000E+00;
  POL[9] = 0.00000000E+00;
  POL[10] = 0.00000000E+00;
  POL[11] = 1.95000000E+00;
  POL[12] = 2.65000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 0.00000000E+00;
  ZROT[1] = 2.80000000E+02;
  ZROT[2] = 0.00000000E+00;
  ZROT[3] = 0.00000000E+00;
  ZROT[4] = 4.00000000E+00;
  ZROT[5] = 3.80000000E+00;
  ZROT[6] = 1.00000000E+00;
  ZROT[7] = 3.80000000E+00;
  ZROT[8] = 4.00000000E+00;
  ZROT[9] = 0.00000000E+00;
  ZROT[10] = 0.00000000E+00;
  ZROT[11] = 1.80000000E+00;
  ZROT[12] = 2.10000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 0;
  NLIN[1] = 1;
  NLIN[2] = 0;
  NLIN[3] = 1;
  NLIN[4] = 2;
  NLIN[5] = 1;
  NLIN[6] = 2;
  NLIN[7] = 2;
  NLIN[8] = 1;
  NLIN[9] = 0;
  NLIN[10] = 0;
  NLIN[11] = 1;
  NLIN[12] = 1;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -2.04335191E+01;
  COFETA[1] = 3.65432323E+00;
  COFETA[2] = -3.96630401E-01;
  COFETA[3] = 1.74218970E-02;
  COFETA[4] = -1.36873857E+01;
  COFETA[5] = 9.35842797E-01;
  COFETA[6] = -4.02427518E-02;
  COFETA[7] = 1.84930670E-03;
  COFETA[8] = -1.50812536E+01;
  COFETA[9] = 1.91607901E+00;
  COFETA[10] = -1.71255574E-01;
  COFETA[11] = 7.67841973E-03;
  COFETA[12] = -1.50507042E+01;
  COFETA[13] = 1.91607901E+00;
  COFETA[14] = -1.71255574E-01;
  COFETA[15] = 7.67841973E-03;
  COFETA[16] = -1.12258781E+01;
  COFETA[17] = -1.05997681E+00;
  COFETA[18] = 3.71615427E-01;
  COFETA[19] = -2.15736840E-02;
  COFETA[20] = -1.71484544E+01;
  COFETA[21] = 2.66837001E+00;
  COFETA[22] = -2.69879084E-01;
  COFETA[23] = 1.19874371E-02;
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
  COFETA[36] = -1.90935436E+01;
  COFETA[37] = 3.48365884E+00;
  COFETA[38] = -3.75660714E-01;
  COFETA[39] = 1.65658909E-02;
  COFETA[40] = -1.16661145E+01;
  COFETA[41] = 4.36188811E-01;
  COFETA[42] = 2.54310947E-02;
  COFETA[43] = -9.36781736E-04;
  COFETA[44] = -1.66554379E+01;
  COFETA[45] = 2.41275472E+00;
  COFETA[46] = -2.36590412E-01;
  COFETA[47] = 1.05422004E-02;
  COFETA[48] = -2.38575564E+01;
  COFETA[49] = 5.07472310E+00;
  COFETA[50] = -5.63400391E-01;
  COFETA[51] = 2.39279367E-02;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = -8.83638455E-01;
  COFLAM[1] = 3.65432323E+00;
  COFLAM[2] = -3.96630401E-01;
  COFLAM[3] = 1.74218970E-02;
  COFLAM[4] = 8.32084189E+00;
  COFLAM[5] = -1.23411426E-01;
  COFLAM[6] = 7.42835501E-02;
  COFLAM[7] = -1.02576815E-03;
  COFLAM[8] = 1.70406900E+00;
  COFLAM[9] = 1.91607901E+00;
  COFLAM[10] = -1.71255574E-01;
  COFLAM[11] = 7.67841973E-03;
  COFLAM[12] = 1.35520564E+01;
  COFLAM[13] = -3.02212523E+00;
  COFLAM[14] = 5.08752163E-01;
  COFLAM[15] = -2.24782792E-02;
  COFLAM[16] = 2.06623844E+01;
  COFLAM[17] = -7.80584836E+00;
  COFLAM[18] = 1.36520291E+00;
  COFLAM[19] = -6.83238709E-02;
  COFLAM[20] = -6.68527755E-01;
  COFLAM[21] = 2.35654806E+00;
  COFLAM[22] = -1.96652732E-01;
  COFLAM[23] = 8.10537220E-03;
  COFLAM[24] = 9.69658256E-01;
  COFLAM[25] = 1.40142922E+00;
  COFLAM[26] = -2.42219154E-02;
  COFLAM[27] = -1.01745181E-03;
  COFLAM[28] = 8.61968931E-01;
  COFLAM[29] = 1.33013818E+00;
  COFLAM[30] = 1.91712682E-02;
  COFLAM[31] = -4.59937236E-03;
  COFLAM[32] = 1.15083956E+01;
  COFLAM[33] = -2.88591606E+00;
  COFLAM[34] = 5.49479287E-01;
  COFLAM[35] = -2.71843474E-02;
  COFLAM[36] = -3.22332336E+00;
  COFLAM[37] = 3.48365884E+00;
  COFLAM[38] = -3.75660714E-01;
  COFLAM[39] = 1.65658909E-02;
  COFLAM[40] = 6.50478968E+00;
  COFLAM[41] = 4.36188811E-01;
  COFLAM[42] = 2.54310947E-02;
  COFLAM[43] = -9.36781736E-04;
  COFLAM[44] = 1.04746138E+01;
  COFLAM[45] = -2.51061032E+00;
  COFLAM[46] = 5.04132294E-01;
  COFLAM[47] = -2.54006574E-02;
  COFLAM[48] = -1.11923802E+01;
  COFLAM[49] = 5.82890610E+00;
  COFLAM[50] = -5.64451093E-01;
  COFLAM[51] = 2.03286534E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -1.48105771E+01;
  COFD[1] = 4.22717376E+00;
  COFD[2] = -3.34321453E-01;
  COFD[3] = 1.44958512E-02;
  COFD[4] = -1.13693074E+01;
  COFD[5] = 2.74859310E+00;
  COFD[6] = -1.45420669E-01;
  COFD[7] = 6.43551166E-03;
  COFD[8] = -1.01101572E+01;
  COFD[9] = 2.09734978E+00;
  COFD[10] = -6.15187222E-02;
  COFD[11] = 2.84073834E-03;
  COFD[12] = -1.34330593E+01;
  COFD[13] = 3.48645367E+00;
  COFD[14] = -2.40933383E-01;
  COFD[15] = 1.05632226E-02;
  COFD[16] = -1.08817111E+01;
  COFD[17] = 2.26860923E+00;
  COFD[18] = -8.09985700E-02;
  COFD[19] = 3.54612755E-03;
  COFD[20] = -1.31771458E+01;
  COFD[21] = 2.89024134E+00;
  COFD[22] = -1.64297275E-01;
  COFD[23] = 7.27546966E-03;
  COFD[24] = -1.34348189E+01;
  COFD[25] = 3.48645367E+00;
  COFD[26] = -2.40933383E-01;
  COFD[27] = 1.05632226E-02;
  COFD[28] = -1.08850385E+01;
  COFD[29] = 2.26860923E+00;
  COFD[30] = -8.09985700E-02;
  COFD[31] = 3.54612755E-03;
  COFD[32] = -1.31921872E+01;
  COFD[33] = 2.89024134E+00;
  COFD[34] = -1.64297275E-01;
  COFD[35] = 7.27546966E-03;
  COFD[36] = -1.32076952E+01;
  COFD[37] = 2.89024134E+00;
  COFD[38] = -1.64297275E-01;
  COFD[39] = 7.27546966E-03;
  COFD[40] = -1.94369504E+01;
  COFD[41] = 5.54662990E+00;
  COFD[42] = -4.80163449E-01;
  COFD[43] = 1.98117670E-02;
  COFD[44] = -1.69932880E+01;
  COFD[45] = 4.56536873E+00;
  COFD[46] = -3.74755086E-01;
  COFD[47] = 1.61113959E-02;
  COFD[48] = -1.92926582E+01;
  COFD[49] = 5.10397931E+00;
  COFD[50] = -4.37926838E-01;
  COFD[51] = 1.85817488E-02;
  COFD[52] = -1.93086055E+01;
  COFD[53] = 5.10397931E+00;
  COFD[54] = -4.37926838E-01;
  COFD[55] = 1.85817488E-02;
  COFD[56] = -1.22904449E+01;
  COFD[57] = 1.11322176E+00;
  COFD[58] = 2.12292767E-01;
  COFD[59] = -1.43945474E-02;
  COFD[60] = -1.46273835E+01;
  COFD[61] = 3.81898453E+00;
  COFD[62] = -2.82823132E-01;
  COFD[63] = 1.23246872E-02;
  COFD[64] = -1.17583513E+01;
  COFD[65] = 2.50878138E+00;
  COFD[66] = -1.13680555E-01;
  COFD[67] = 5.03184823E-03;
  COFD[68] = -1.43273141E+01;
  COFD[69] = 3.17801656E+00;
  COFD[70] = -2.01568229E-01;
  COFD[71] = 8.88580743E-03;
  COFD[72] = -1.43474716E+01;
  COFD[73] = 3.17801656E+00;
  COFD[74] = -2.01568229E-01;
  COFD[75] = 8.88580743E-03;
  COFD[76] = -2.10170231E+01;
  COFD[77] = 5.50384428E+00;
  COFD[78] = -4.77353755E-01;
  COFD[79] = 1.97989312E-02;
  COFD[80] = -1.55529334E+01;
  COFD[81] = 3.47737076E+00;
  COFD[82] = -2.39733314E-01;
  COFD[83] = 1.05102929E-02;
  COFD[84] = -1.46278501E+01;
  COFD[85] = 3.81898453E+00;
  COFD[86] = -2.82823132E-01;
  COFD[87] = 1.23246872E-02;
  COFD[88] = -1.17592571E+01;
  COFD[89] = 2.50878138E+00;
  COFD[90] = -1.13680555E-01;
  COFD[91] = 5.03184823E-03;
  COFD[92] = -1.43324302E+01;
  COFD[93] = 3.17801656E+00;
  COFD[94] = -2.01568229E-01;
  COFD[95] = 8.88580743E-03;
  COFD[96] = -1.43527993E+01;
  COFD[97] = 3.17801656E+00;
  COFD[98] = -2.01568229E-01;
  COFD[99] = 8.88580743E-03;
  COFD[100] = -2.05506234E+01;
  COFD[101] = 5.37081763E+00;
  COFD[102] = -4.66090624E-01;
  COFD[103] = 1.95472205E-02;
  COFD[104] = -1.55606272E+01;
  COFD[105] = 3.47737076E+00;
  COFD[106] = -2.39733314E-01;
  COFD[107] = 1.05102929E-02;
  COFD[108] = -1.55684413E+01;
  COFD[109] = 3.47737076E+00;
  COFD[110] = -2.39733314E-01;
  COFD[111] = 1.05102929E-02;
  COFD[112] = -1.46282894E+01;
  COFD[113] = 3.81898453E+00;
  COFD[114] = -2.82823132E-01;
  COFD[115] = 1.23246872E-02;
  COFD[116] = -1.17601108E+01;
  COFD[117] = 2.50878138E+00;
  COFD[118] = -1.13680555E-01;
  COFD[119] = 5.03184823E-03;
  COFD[120] = -1.43372913E+01;
  COFD[121] = 3.17801656E+00;
  COFD[122] = -2.01568229E-01;
  COFD[123] = 8.88580743E-03;
  COFD[124] = -1.43578635E+01;
  COFD[125] = 3.17801656E+00;
  COFD[126] = -2.01568229E-01;
  COFD[127] = 8.88580743E-03;
  COFD[128] = -2.05558829E+01;
  COFD[129] = 5.37081763E+00;
  COFD[130] = -4.66090624E-01;
  COFD[131] = 1.95472205E-02;
  COFD[132] = -1.55679748E+01;
  COFD[133] = 3.47737076E+00;
  COFD[134] = -2.39733314E-01;
  COFD[135] = 1.05102929E-02;
  COFD[136] = -1.55759055E+01;
  COFD[137] = 3.47737076E+00;
  COFD[138] = -2.39733314E-01;
  COFD[139] = 1.05102929E-02;
  COFD[140] = -1.55834828E+01;
  COFD[141] = 3.47737076E+00;
  COFD[142] = -2.39733314E-01;
  COFD[143] = 1.05102929E-02;
  COFD[144] = -1.43969980E+01;
  COFD[145] = 3.71538010E+00;
  COFD[146] = -2.69985830E-01;
  COFD[147] = 1.17938854E-02;
  COFD[148] = -1.15142749E+01;
  COFD[149] = 2.39129029E+00;
  COFD[150] = -9.74011757E-02;
  COFD[151] = 4.27981872E-03;
  COFD[152] = -1.40128425E+01;
  COFD[153] = 3.04430574E+00;
  COFD[154] = -1.83804326E-01;
  COFD[155] = 8.09903794E-03;
  COFD[156] = -1.40320699E+01;
  COFD[157] = 3.04430574E+00;
  COFD[158] = -1.83804326E-01;
  COFD[159] = 8.09903794E-03;
  COFD[160] = -2.07446991E+01;
  COFD[161] = 5.40970250E+00;
  COFD[162] = -4.67408342E-01;
  COFD[163] = 1.94554134E-02;
  COFD[164] = -1.52405047E+01;
  COFD[165] = 3.35424451E+00;
  COFD[166] = -2.23763317E-01;
  COFD[167] = 9.81839474E-03;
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
  COFD[180] = -1.55286958E+01;
  COFD[181] = 4.17327361E+00;
  COFD[182] = -3.28126652E-01;
  COFD[183] = 1.42616392E-02;
  COFD[184] = -1.22696976E+01;
  COFD[185] = 2.71973743E+00;
  COFD[186] = -1.41866042E-01;
  COFD[187] = 6.28973630E-03;
  COFD[188] = -1.49172663E+01;
  COFD[189] = 3.39658043E+00;
  COFD[190] = -2.29111919E-01;
  COFD[191] = 1.00439169E-02;
  COFD[192] = -1.49388877E+01;
  COFD[193] = 3.39658043E+00;
  COFD[194] = -2.29111919E-01;
  COFD[195] = 1.00439169E-02;
  COFD[196] = -2.11022983E+01;
  COFD[197] = 5.52489654E+00;
  COFD[198] = -4.79318672E-01;
  COFD[199] = 1.98538757E-02;
  COFD[200] = -1.62701897E+01;
  COFD[201] = 3.73440936E+00;
  COFD[202] = -2.71982345E-01;
  COFD[203] = 1.18602836E-02;
  COFD[204] = -1.62787413E+01;
  COFD[205] = 3.73440936E+00;
  COFD[206] = -2.71982345E-01;
  COFD[207] = 1.18602836E-02;
  COFD[208] = -1.62869217E+01;
  COFD[209] = 3.73440936E+00;
  COFD[210] = -2.71982345E-01;
  COFD[211] = 1.18602836E-02;
  COFD[212] = -1.60991413E+01;
  COFD[213] = 3.67608716E+00;
  COFD[214] = -2.65562756E-01;
  COFD[215] = 1.16312092E-02;
  COFD[216] = -1.72698193E+01;
  COFD[217] = 4.10517459E+00;
  COFD[218] = -3.19864222E-01;
  COFD[219] = 1.39281841E-02;
  COFD[220] = -9.58577512E+00;
  COFD[221] = 2.11986284E+00;
  COFD[222] = -6.47547344E-02;
  COFD[223] = 2.99558037E-03;
  COFD[224] = -9.84296255E+00;
  COFD[225] = 2.04744784E+00;
  COFD[226] = -5.86375202E-02;
  COFD[227] = 2.90007685E-03;
  COFD[228] = -9.74958685E+00;
  COFD[229] = 1.79501641E+00;
  COFD[230] = -1.86884086E-02;
  COFD[231] = 8.23011210E-04;
  COFD[232] = -9.75555266E+00;
  COFD[233] = 1.79501641E+00;
  COFD[234] = -1.86884086E-02;
  COFD[235] = 8.23011210E-04;
  COFD[236] = -1.23877494E+01;
  COFD[237] = 2.80440451E+00;
  COFD[238] = -1.52911839E-01;
  COFD[239] = 6.77111257E-03;
  COFD[240] = -1.03129916E+01;
  COFD[241] = 1.89584781E+00;
  COFD[242] = -3.28933113E-02;
  COFD[243] = 1.48864410E-03;
  COFD[244] = -1.03146922E+01;
  COFD[245] = 1.89584781E+00;
  COFD[246] = -3.28933113E-02;
  COFD[247] = 1.48864410E-03;
  COFD[248] = -1.03162973E+01;
  COFD[249] = 1.89584781E+00;
  COFD[250] = -3.28933113E-02;
  COFD[251] = 1.48864410E-03;
  COFD[252] = -1.03264318E+01;
  COFD[253] = 1.88664573E+00;
  COFD[254] = -3.17337542E-02;
  COFD[255] = 1.43891672E-03;
  COFD[256] = -1.07010539E+01;
  COFD[257] = 2.06684208E+00;
  COFD[258] = -5.71223136E-02;
  COFD[259] = 2.62981464E-03;
  COFD[260] = -8.13566391E+00;
  COFD[261] = 1.31178477E+00;
  COFD[262] = 4.78944841E-02;
  COFD[263] = -2.18745932E-03;
  COFD[264] = -1.44167015E+01;
  COFD[265] = 3.71828459E+00;
  COFD[266] = -2.70283303E-01;
  COFD[267] = 1.18033669E-02;
  COFD[268] = -1.15390117E+01;
  COFD[269] = 2.39766432E+00;
  COFD[270] = -9.82793103E-02;
  COFD[271] = 4.32017385E-03;
  COFD[272] = -1.40404440E+01;
  COFD[273] = 3.05140842E+00;
  COFD[274] = -1.84733119E-01;
  COFD[275] = 8.13948922E-03;
  COFD[276] = -1.40596703E+01;
  COFD[277] = 3.05140842E+00;
  COFD[278] = -1.84733119E-01;
  COFD[279] = 8.13948922E-03;
  COFD[280] = -2.08190297E+01;
  COFD[281] = 5.43015948E+00;
  COFD[282] = -4.69521166E-01;
  COFD[283] = 1.95260663E-02;
  COFD[284] = -1.52655779E+01;
  COFD[285] = 3.36052328E+00;
  COFD[286] = -2.24561609E-01;
  COFD[287] = 9.85226394E-03;
  COFD[288] = -1.52727568E+01;
  COFD[289] = 3.36052328E+00;
  COFD[290] = -2.24561609E-01;
  COFD[291] = 9.85226394E-03;
  COFD[292] = -1.52796056E+01;
  COFD[293] = 3.36052328E+00;
  COFD[294] = -2.24561609E-01;
  COFD[295] = 9.85226394E-03;
  COFD[296] = -1.50514837E+01;
  COFD[297] = 3.27883501E+00;
  COFD[298] = -2.14449247E-01;
  COFD[299] = 9.43528002E-03;
  COFD[300] = -1.61210459E+01;
  COFD[301] = 3.68086573E+00;
  COFD[302] = -2.66140600E-01;
  COFD[303] = 1.16544950E-02;
  COFD[304] = -1.03365059E+01;
  COFD[305] = 1.88669724E+00;
  COFD[306] = -3.17327200E-02;
  COFD[307] = 1.43858362E-03;
  COFD[308] = -1.50704901E+01;
  COFD[309] = 3.28270831E+00;
  COFD[310] = -2.14919154E-01;
  COFD[311] = 9.45426015E-03;
  COFD[312] = -1.76350845E+01;
  COFD[313] = 4.86306236E+00;
  COFD[314] = -4.11591341E-01;
  COFD[315] = 1.76374697E-02;
  COFD[316] = -1.38334846E+01;
  COFD[317] = 3.25876188E+00;
  COFD[318] = -2.12025538E-01;
  COFD[319] = 9.33788540E-03;
  COFD[320] = -1.71054606E+01;
  COFD[321] = 4.15727089E+00;
  COFD[322] = -3.26197712E-01;
  COFD[323] = 1.41845166E-02;
  COFD[324] = -1.71276808E+01;
  COFD[325] = 4.15727089E+00;
  COFD[326] = -3.26197712E-01;
  COFD[327] = 1.41845166E-02;
  COFD[328] = -2.04711744E+01;
  COFD[329] = 4.90612781E+00;
  COFD[330] = -3.64461703E-01;
  COFD[331] = 1.35314079E-02;
  COFD[332] = -1.83320058E+01;
  COFD[333] = 4.42763083E+00;
  COFD[334] = -3.57799694E-01;
  COFD[335] = 1.54119802E-02;
  COFD[336] = -1.83409264E+01;
  COFD[337] = 4.42763083E+00;
  COFD[338] = -3.57799694E-01;
  COFD[339] = 1.54119802E-02;
  COFD[340] = -1.83494661E+01;
  COFD[341] = 4.42763083E+00;
  COFD[342] = -3.57799694E-01;
  COFD[343] = 1.54119802E-02;
  COFD[344] = -1.80463808E+01;
  COFD[345] = 4.32625410E+00;
  COFD[346] = -3.45671307E-01;
  COFD[347] = 1.49267419E-02;
  COFD[348] = -1.93301494E+01;
  COFD[349] = 4.78013207E+00;
  COFD[350] = -4.01398431E-01;
  COFD[351] = 1.72170446E-02;
  COFD[352] = -1.12017190E+01;
  COFD[353] = 2.17307173E+00;
  COFD[354] = -6.86685544E-02;
  COFD[355] = 3.01635175E-03;
  COFD[356] = -1.80746607E+01;
  COFD[357] = 4.33375078E+00;
  COFD[358] = -3.46613360E-01;
  COFD[359] = 1.49664854E-02;
  COFD[360] = -2.12741450E+01;
  COFD[361] = 5.36983045E+00;
  COFD[362] = -4.66949298E-01;
  COFD[363] = 1.96230747E-02;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 0;
  KTDIF[1] = 1;
  KTDIF[2] = 10;
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  COFTD[0] = 0.00000000E+00;
  COFTD[1] = 0.00000000E+00;
  COFTD[2] = 0.00000000E+00;
  COFTD[3] = 0.00000000E+00;
  COFTD[4] = 1.42938361E-01;
  COFTD[5] = 7.20339571E-05;
  COFTD[6] = -3.76490844E-08;
  COFTD[7] = 6.02045275E-12;
  COFTD[8] = 2.36553509E-01;
  COFTD[9] = 4.20793242E-04;
  COFTD[10] = -2.08228234E-07;
  COFTD[11] = 3.11985904E-11;
  COFTD[12] = 2.38333491E-01;
  COFTD[13] = 4.23959563E-04;
  COFTD[14] = -2.09795078E-07;
  COFTD[15] = 3.14333488E-11;
  COFTD[16] = -1.62004323E-01;
  COFTD[17] = 7.99240856E-04;
  COFTD[18] = -3.19961609E-07;
  COFTD[19] = 4.17818927E-11;
  COFTD[20] = 1.83297235E-01;
  COFTD[21] = 5.45489977E-04;
  COFTD[22] = -2.62927358E-07;
  COFTD[23] = 3.85957579E-11;
  COFTD[24] = 1.83650603E-01;
  COFTD[25] = 5.46541596E-04;
  COFTD[26] = -2.63434241E-07;
  COFTD[27] = 3.86701645E-11;
  COFTD[28] = 1.83983630E-01;
  COFTD[29] = 5.47532680E-04;
  COFTD[30] = -2.63911945E-07;
  COFTD[31] = 3.87402880E-11;
  COFTD[32] = 2.04261935E-01;
  COFTD[33] = 5.09601696E-04;
  COFTD[34] = -2.47782296E-07;
  COFTD[35] = 3.66104608E-11;
  COFTD[36] = 1.27433177E-01;
  COFTD[37] = 6.27559418E-04;
  COFTD[38] = -2.95847161E-07;
  COFTD[39] = 4.27522154E-11;
  COFTD[40] = 3.38485826E-01;
  COFTD[41] = -3.51120878E-05;
  COFTD[42] = 2.95771832E-08;
  COFTD[43] = -5.71202417E-12;
  COFTD[44] = 2.02900996E-01;
  COFTD[45] = 5.11489444E-04;
  COFTD[46] = -2.48569774E-07;
  COFTD[47] = 3.67121815E-11;
  COFTD[48] = -1.08255079E-02;
  COFTD[49] = 7.78686183E-04;
  COFTD[50] = -3.46573249E-07;
  COFTD[51] = 4.82597196E-11;
  COFTD[52] = -1.42938361E-01;
  COFTD[53] = -7.20339571E-05;
  COFTD[54] = 3.76490844E-08;
  COFTD[55] = -6.02045275E-12;
  COFTD[56] = 0.00000000E+00;
  COFTD[57] = 0.00000000E+00;
  COFTD[58] = 0.00000000E+00;
  COFTD[59] = 0.00000000E+00;
  COFTD[60] = 4.01590915E-01;
  COFTD[61] = 3.71667529E-05;
  COFTD[62] = -1.69595200E-08;
  COFTD[63] = 3.02492179E-12;
  COFTD[64] = 4.07726918E-01;
  COFTD[65] = 3.77346326E-05;
  COFTD[66] = -1.72186486E-08;
  COFTD[67] = 3.07114029E-12;
  COFTD[68] = 2.93840813E-02;
  COFTD[69] = 6.14740363E-04;
  COFTD[70] = -2.79219580E-07;
  COFTD[71] = 3.93773307E-11;
  COFTD[72] = 4.21933240E-01;
  COFTD[73] = 1.09392811E-04;
  COFTD[74] = -5.70265230E-08;
  COFTD[75] = 9.47972316E-12;
  COFTD[76] = 4.23566379E-01;
  COFTD[77] = 1.09816228E-04;
  COFTD[78] = -5.72472505E-08;
  COFTD[79] = 9.51641548E-12;
  COFTD[80] = 4.25108139E-01;
  COFTD[81] = 1.10215953E-04;
  COFTD[82] = -5.74556276E-08;
  COFTD[83] = 9.55105474E-12;
  COFTD[84] = 4.26375047E-01;
  COFTD[85] = 8.43531681E-05;
  COFTD[86] = -4.33421152E-08;
  COFTD[87] = 7.32435551E-12;
  COFTD[88] = 3.97404535E-01;
  COFTD[89] = 1.77736112E-04;
  COFTD[90] = -9.30908136E-08;
  COFTD[91] = 1.49881801E-11;
  COFTD[92] = 1.66791840E-01;
  COFTD[93] = 3.85663591E-05;
  COFTD[94] = -1.28004830E-08;
  COFTD[95] = -2.37799811E-12;
  COFTD[96] = 4.25669899E-01;
  COFTD[97] = 8.57080839E-05;
  COFTD[98] = -4.40938041E-08;
  COFTD[99] = 7.44327050E-12;
  COFTD[100] = 2.93003439E-01;
  COFTD[101] = 3.61965587E-04;
  COFTD[102] = -1.82569446E-07;
  COFTD[103] = 2.78232356E-11;
  COFTD[104] = -3.38485826E-01;
  COFTD[105] = 3.51120878E-05;
  COFTD[106] = -2.95771832E-08;
  COFTD[107] = 5.71202417E-12;
  COFTD[108] = -1.66791840E-01;
  COFTD[109] = -3.85663591E-05;
  COFTD[110] = 1.28004830E-08;
  COFTD[111] = 2.37799811E-12;
  COFTD[112] = 3.35623746E-01;
  COFTD[113] = -2.56272727E-05;
  COFTD[114] = 3.23260493E-08;
  COFTD[115] = -8.60888773E-12;
  COFTD[116] = 3.46369006E-01;
  COFTD[117] = -2.64477501E-05;
  COFTD[118] = 3.33609934E-08;
  COFTD[119] = -8.88450808E-12;
  COFTD[120] = 2.66072004E-01;
  COFTD[121] = 1.49656669E-04;
  COFTD[122] = -7.80098976E-08;
  COFTD[123] = 1.23971169E-11;
  COFTD[124] = 4.41597692E-01;
  COFTD[125] = -4.91934263E-05;
  COFTD[126] = 4.60281913E-08;
  COFTD[127] = -1.00329784E-11;
  COFTD[128] = 4.45036995E-01;
  COFTD[129] = -4.95765602E-05;
  COFTD[130] = 4.63866734E-08;
  COFTD[131] = -1.01111185E-11;
  COFTD[132] = 4.48293913E-01;
  COFTD[133] = -4.99393768E-05;
  COFTD[134] = 4.67261455E-08;
  COFTD[135] = -1.01851147E-11;
  COFTD[136] = 4.24609817E-01;
  COFTD[137] = -4.44663795E-05;
  COFTD[138] = 4.43841849E-08;
  COFTD[139] = -1.01962435E-11;
  COFTD[140] = 4.64155500E-01;
  COFTD[141] = -5.04439810E-05;
  COFTD[142] = 4.29821073E-08;
  COFTD[143] = -8.47543132E-12;
  COFTD[144] = 0.00000000E+00;
  COFTD[145] = 0.00000000E+00;
  COFTD[146] = 0.00000000E+00;
  COFTD[147] = 0.00000000E+00;
  COFTD[148] = 4.24690811E-01;
  COFTD[149] = -4.47013244E-05;
  COFTD[150] = 4.44172902E-08;
  COFTD[151] = -1.01686913E-11;
  COFTD[152] = 4.47933801E-01;
  COFTD[153] = 4.93319290E-06;
  COFTD[154] = 2.91557598E-09;
  COFTD[155] = -3.49955786E-13;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[13];
  amrex::Real SIG[13];
  amrex::Real wt[13];
  amrex::Real Rcst = 83.144598; // in bar [CGS] !
  amrex::Real avogadro = 6.02214199e23;
  amrex::Real boltzmann = 1.3806503e-16; // we work in CGS

  egtransetEPS(EPS);
  egtransetSIG(SIG);
  get_mw(wt);

  // species 0: H
  Tci[0] = 1.316 * EPS[0];
  ai[0] = (5.55 * avogadro * avogadro * EPS[0] * boltzmann * 1e-24 * SIG[0] *
           SIG[0] * SIG[0]) /
          (wt[0] * wt[0]);
  bi[0] = 0.855 * avogadro * 1e-24 * SIG[0] * SIG[0] * SIG[0] / (wt[0]);
  acentric_i[0] = 0.0;

  // species 1: H2
  // Imported from NIST
  Tci[1] = 33.145000;
  ai[1] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[1] * Tci[1] / (wt[1] * wt[1] * 12.964000);
  bi[1] = 0.08664 * Rcst * Tci[1] / (wt[1] * 12.964000);
  acentric_i[1] = -0.219000;

  // species 2: O
  Tci[2] = 1.316 * EPS[2];
  ai[2] = (5.55 * avogadro * avogadro * EPS[2] * boltzmann * 1e-24 * SIG[2] *
           SIG[2] * SIG[2]) /
          (wt[2] * wt[2]);
  bi[2] = 0.855 * avogadro * 1e-24 * SIG[2] * SIG[2] * SIG[2] / (wt[2]);
  acentric_i[2] = 0.0;

  // species 3: OH
  Tci[3] = 1.316 * EPS[3];
  ai[3] = (5.55 * avogadro * avogadro * EPS[3] * boltzmann * 1e-24 * SIG[3] *
           SIG[3] * SIG[3]) /
          (wt[3] * wt[3]);
  bi[3] = 0.855 * avogadro * 1e-24 * SIG[3] * SIG[3] * SIG[3] / (wt[3]);
  acentric_i[3] = 0.0;

  // species 4: H2O
  // Imported from NIST
  Tci[4] = 647.096000;
  ai[4] = 1e6 * 0.42748 * Rcst * Rcst * Tci[4] * Tci[4] /
          (wt[4] * wt[4] * 220.640000);
  bi[4] = 0.08664 * Rcst * Tci[4] / (wt[4] * 220.640000);
  acentric_i[4] = 0.344300;

  // species 5: O2
  // Imported from NIST
  Tci[5] = 154.581000;
  ai[5] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[5] * Tci[5] / (wt[5] * wt[5] * 50.430466);
  bi[5] = 0.08664 * Rcst * Tci[5] / (wt[5] * 50.430466);
  acentric_i[5] = 0.022200;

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

  // species 9: AR
  // Imported from NIST
  Tci[9] = 150.860000;
  ai[9] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[9] * Tci[9] / (wt[9] * wt[9] * 48.980000);
  bi[9] = 0.08664 * Rcst * Tci[9] / (wt[9] * 48.980000);
  acentric_i[9] = -0.002000;

  // species 10: HE
  Tci[10] = 1.316 * EPS[10];
  ai[10] = (5.55 * avogadro * avogadro * EPS[10] * boltzmann * 1e-24 * SIG[10] *
            SIG[10] * SIG[10]) /
           (wt[10] * wt[10]);
  bi[10] = 0.855 * avogadro * 1e-24 * SIG[10] * SIG[10] * SIG[10] / (wt[10]);
  acentric_i[10] = 0.0;

  // species 11: CO
  // Imported from NIST
  Tci[11] = 132.850000;
  ai[11] = 1e6 * 0.42748 * Rcst * Rcst * Tci[11] * Tci[11] /
           (wt[11] * wt[11] * 34.940000);
  bi[11] = 0.08664 * Rcst * Tci[11] / (wt[11] * 34.940000);
  acentric_i[11] = 0.045000;

  // species 12: CO2
  // Imported from NIST
  Tci[12] = 304.120000;
  ai[12] = 1e6 * 0.42748 * Rcst * Rcst * Tci[12] * Tci[12] /
           (wt[12] * wt[12] * 73.740000);
  bi[12] = 0.08664 * Rcst * Tci[12] / (wt[12] * 73.740000);
  acentric_i[12] = 0.225000;
}

// compute the critical parameter quantities for each species for SRK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS_SRK(
  amrex::Real* sqrtOneOverTc,
  amrex::Real* sqrtAsti,
  amrex::Real* Bi,
  amrex::Real* Fomega)
{

  // species 0: H
  // Computed from Lennard-Jones
  sqrtOneOverTc[0] = 7.2391579785311e-02;
  sqrtAsti[0] = 5.8451221185793e+05;
  Bi[0] = 4.4006634563410e+00;
  Fomega[0] = 4.8508000000000e-01;

  // species 1: H2
  // Imported from NIST
  sqrtOneOverTc[1] = 1.7369646834812e-01;
  sqrtAsti[1] = 2.4822751673214e+05;
  Bi[1] = 9.1356815940508e+00;
  Fomega[1] = 1.3798618890700e-01;

  // species 2: O
  // Computed from Lennard-Jones
  sqrtOneOverTc[2] = 9.7460146948181e-02;
  sqrtAsti[2] = 4.2500156012386e+04;
  Bi[2] = 6.6930234851885e-01;
  Fomega[2] = 4.8508000000000e-01;

  // species 3: OH
  // Computed from Lennard-Jones
  sqrtOneOverTc[3] = 9.7460146948181e-02;
  sqrtAsti[3] = 3.9981183985545e+04;
  Bi[3] = 6.2963299076575e-01;
  Fomega[3] = 4.8508000000000e-01;

  // species 4: H2O
  // Imported from NIST
  sqrtOneOverTc[4] = 3.9311140369715e-02;
  sqrtAsti[4] = 1.3145716516138e+05;
  Bi[4] = 1.1727425465638e+00;
  Fomega[4] = 1.0013577274636e+00;

  // species 5: O2
  // Imported from NIST
  sqrtOneOverTc[5] = 8.0430717653241e-02;
  sqrtAsti[5] = 3.6981006484573e+04;
  Bi[5] = 6.9006941683238e-01;
  Fomega[5] = 5.1945301904908e-01;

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

  // species 9: AR
  // Imported from NIST
  sqrtOneOverTc[9] = 8.1416597423011e-02;
  sqrtAsti[9] = 2.9331877837114e+04;
  Bi[9] = 5.5538100292925e-01;
  Fomega[9] = 4.8197599354800e-01;

  // species 10: HE
  // Computed from Lennard-Jones
  sqrtOneOverTc[10] = 2.7294300551596e-01;
  sqrtAsti[10] = 5.4994061413731e+04;
  Bi[10] = 2.1989344021800e+00;
  Fomega[10] = 4.8508000000000e-01;

  // species 11: CO
  // Imported from NIST
  sqrtOneOverTc[11] = 8.6759935530451e-02;
  sqrtAsti[11] = 4.3619324712923e+04;
  Bi[11] = 9.7786303823350e-01;
  Fomega[11] = 5.5459948367500e-01;

  // species 12: CO2
  // Imported from NIST
  sqrtOneOverTc[12] = 5.7342616962522e-02;
  sqrtAsti[12] = 4.3746554457255e+04;
  Bi[12] = 6.7507625063210e-01;
  Fomega[12] = 8.2653709187500e-01;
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
