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
0  C
1  H
2  O
3  N
*/

// Species
#define H2_ID 0
#define O2_ID 1
#define O_ID 2
#define OH_ID 3
#define H2O_ID 4
#define H_ID 5
#define HO2_ID 6
#define H2O2_ID 7
#define CO_ID 8
#define CO2_ID 9
#define HCO_ID 10
#define N2_ID 11

#define NUM_GAS_ELEMENTS 4   // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 12   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 29 // Reactions in the homogeneous phase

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
  mm = 4;
  kk = 12;
  ii = 29;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 12.011000; // C
  awt[1] = 1.008000;  // H
  awt[2] = 15.999000; // O
  awt[3] = 14.007000; // N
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
  int kd = 4;
  // Zero ncf
  for (int id = 0; id < kd * 12; ++id) {
    ncf[id] = 0;
  }

  // H2
  ncf[0 * kd + 1] = 2; // H

  // O2
  ncf[1 * kd + 2] = 2; // O

  // O
  ncf[2 * kd + 2] = 1; // O

  // OH
  ncf[3 * kd + 1] = 1; // H
  ncf[3 * kd + 2] = 1; // O

  // H2O
  ncf[4 * kd + 1] = 2; // H
  ncf[4 * kd + 2] = 1; // O

  // H
  ncf[5 * kd + 1] = 1; // H

  // HO2
  ncf[6 * kd + 1] = 1; // H
  ncf[6 * kd + 2] = 2; // O

  // H2O2
  ncf[7 * kd + 1] = 2; // H
  ncf[7 * kd + 2] = 2; // O

  // CO
  ncf[8 * kd + 0] = 1; // C
  ncf[8 * kd + 2] = 1; // O

  // CO2
  ncf[9 * kd + 0] = 1; // C
  ncf[9 * kd + 2] = 2; // O

  // HCO
  ncf[10 * kd + 0] = 1; // C
  ncf[10 * kd + 1] = 1; // H
  ncf[10 * kd + 2] = 1; // O

  // N2
  ncf[11 * kd + 3] = 2; // N
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[12] = {
  4.9603174603174605e-01, // H2
  3.1251953247077940e-02, // O2
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  9.9206349206349209e-01, // H
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  3.4461368805568958e-02, // HCO
  3.5696437495537948e-02, // N2
};
#endif
const amrex::Real h_global_imw[12] = {
  4.9603174603174605e-01, // H2
  3.1251953247077940e-02, // O2
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  9.9206349206349209e-01, // H
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  3.4461368805568958e-02, // HCO
  3.5696437495537948e-02, // N2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[12] = {
  2.0160000000000000e+00, // H2
  3.1998000000000001e+01, // O2
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  1.0080000000000000e+00, // H
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  2.9018000000000001e+01, // HCO
  2.8013999999999999e+01, // N2
};
#endif
const amrex::Real h_global_mw[12] = {
  2.0160000000000000e+00, // H2
  3.1998000000000001e+01, // O2
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  1.0080000000000000e+00, // H
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  2.9018000000000001e+01, // HCO
  2.8013999999999999e+01, // N2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 4.9603174603174605e-01;  // H2
  imw_new[1] = 3.1251953247077940e-02;  // O2
  imw_new[2] = 6.2503906494155881e-02;  // O
  imw_new[3] = 5.8799317927912029e-02;  // OH
  imw_new[4] = 5.5509297807382736e-02;  // H2O
  imw_new[5] = 9.9206349206349209e-01;  // H
  imw_new[6] = 3.0297521662727988e-02;  // HO2
  imw_new[7] = 2.9399658963956014e-02;  // H2O2
  imw_new[8] = 3.5701535166012141e-02;  // CO
  imw_new[9] = 2.2722624917630486e-02;  // CO2
  imw_new[10] = 3.4461368805568958e-02; // HCO
  imw_new[11] = 3.5696437495537948e-02; // N2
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
  mw_new[0] = 2.0160000000000000e+00;  // H2
  mw_new[1] = 3.1998000000000001e+01;  // O2
  mw_new[2] = 1.5999000000000001e+01;  // O
  mw_new[3] = 1.7007000000000001e+01;  // OH
  mw_new[4] = 1.8015000000000001e+01;  // H2O
  mw_new[5] = 1.0080000000000000e+00;  // H
  mw_new[6] = 3.3006000000000000e+01;  // HO2
  mw_new[7] = 3.4014000000000003e+01;  // H2O2
  mw_new[8] = 2.8009999999999998e+01;  // CO
  mw_new[9] = 4.4009000000000000e+01;  // CO2
  mw_new[10] = 2.9018000000000001e+01; // HCO
  mw_new[11] = 2.8013999999999999e+01; // N2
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
  // species 5: H
  species[5] = +(+2.500000000000000e+00 - Shift);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+3.298124000000000e+00 - Shift) +
      T * (8.249442000000000e-04 +
           T * (-8.143015000000000e-07 +
                T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))));
    // species 1: O2
    species[1] =
      +(+3.212936000000000e+00 - Shift) +
      T * (1.127486000000000e-03 +
           T * (-5.756150000000000e-07 +
                T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))));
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
    // species 8: CO
    species[8] =
      +(+3.262452000000000e+00 - Shift) +
      T * (1.511941000000000e-03 +
           T * (-3.881755000000000e-06 +
                T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))));
    // species 9: CO2
    species[9] =
      +(+2.275725000000000e+00 - Shift) +
      T * (9.922072000000001e-03 +
           T * (-1.040911000000000e-05 +
                T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))));
    // species 10: HCO
    species[10] =
      +(+2.898330000000000e+00 - Shift) +
      T * (6.199147000000000e-03 +
           T * (-9.623084000000001e-06 +
                T * (1.089825000000000e-08 + T * (-4.574885000000000e-12))));
    // species 11: N2
    species[11] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240000000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))));
  } else {
    // species 0: H2
    species[0] =
      +(+2.991423000000000e+00 - Shift) +
      T * (7.000644000000001e-04 +
           T * (-5.633829000000000e-08 +
                T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))));
    // species 1: O2
    species[1] =
      +(+3.697578000000000e+00 - Shift) +
      T * (6.135197000000000e-04 +
           T * (-1.258842000000000e-07 +
                T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))));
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
    // species 8: CO
    species[8] =
      +(+3.025078000000000e+00 - Shift) +
      T * (1.442689000000000e-03 +
           T * (-5.630828000000000e-07 +
                T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))));
    // species 9: CO2
    species[9] =
      +(+4.453623000000000e+00 - Shift) +
      T * (3.140169000000000e-03 +
           T * (-1.278411000000000e-06 +
                T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))));
    // species 10: HCO
    species[10] =
      +(+3.557271000000000e+00 - Shift) +
      T * (3.345573000000000e-03 +
           T * (-1.335006000000000e-06 +
                T * (2.470573000000000e-10 + T * (-1.713851000000000e-14))));
    // species 11: N2
    species[11] =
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
  // species 5: H
  species[5] = +2.547163000000000e+04 * invT +
               (+2.960117600000000e+00 - Shift) - 2.500000000000000e+00 * logT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      -1.012521000000000e+03 * invT + (+6.592218000000000e+00 - Shift) -
      3.298124000000000e+00 * logT +
      T * (-4.124721000000000e-04 +
           T * (1.357169166666667e-07 +
                T * (7.896194999999999e-12 + T * (-2.067436000000000e-14))));
    // species 1: O2
    species[1] =
      -1.005249000000000e+03 * invT + (-2.821802000000000e+00 - Shift) -
      3.212936000000000e+00 * logT +
      T * (-5.637430000000000e-04 +
           T * (9.593583333333333e-08 +
                T * (-1.094897500000000e-10 + T * (4.384277000000000e-14))));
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
    // species 8: CO
    species[8] =
      -1.431054000000000e+04 * invT + (-1.586445000000000e+00 - Shift) -
      3.262452000000000e+00 * logT +
      T * (-7.559705000000000e-04 +
           T * (6.469591666666667e-07 +
                T * (-4.651620000000000e-10 + T * (1.237475500000000e-13))));
    // species 9: CO2
    species[9] =
      -4.837314000000000e+04 * invT + (-7.912765000000000e+00 - Shift) -
      2.275725000000000e+00 * logT +
      T * (-4.961036000000000e-03 +
           T * (1.734851666666667e-06 +
                T * (-5.722239166666667e-10 + T * (1.058640000000000e-13))));
    // species 10: HCO
    species[10] =
      +4.159922000000000e+03 * invT + (-6.085284000000000e+00 - Shift) -
      2.898330000000000e+00 * logT +
      T * (-3.099573500000000e-03 +
           T * (1.603847333333333e-06 +
                T * (-9.081875000000000e-10 + T * (2.287442500000000e-13))));
    // species 11: N2
    species[11] =
      -1.020900000000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041200000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427500000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      -8.350340000000000e+02 * invT + (+4.346533000000000e+00 - Shift) -
      2.991423000000000e+00 * logT +
      T * (-3.500322000000000e-04 +
           T * (9.389715000000000e-09 +
                T * (7.692981666666667e-13 + T * (-7.913760000000000e-17))));
    // species 1: O2
    species[1] =
      -1.233930000000000e+03 * invT + (+5.084119999999999e-01 - Shift) -
      3.697578000000000e+00 * logT +
      T * (-3.067598500000000e-04 +
           T * (2.098070000000000e-08 +
                T * (-1.479400833333333e-12 + T * (5.682175000000001e-17))));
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
    // species 8: CO
    species[8] =
      -1.426835000000000e+04 * invT + (-3.083140000000000e+00 - Shift) -
      3.025078000000000e+00 * logT +
      T * (-7.213445000000000e-04 +
           T * (9.384713333333334e-08 +
                T * (-8.488174999999999e-12 + T * (3.455476000000000e-16))));
    // species 9: CO2
    species[9] =
      -4.896696000000000e+04 * invT + (+5.409018900000000e+00 - Shift) -
      4.453623000000000e+00 * logT +
      T * (-1.570084500000000e-03 +
           T * (2.130685000000000e-07 +
                T * (-1.994997500000000e-11 + T * (8.345165000000000e-16))));
    // species 10: HCO
    species[10] =
      +3.916324000000000e+03 * invT + (-1.995028000000000e+00 - Shift) -
      3.557271000000000e+00 * logT +
      T * (-1.672786500000000e-03 +
           T * (2.225010000000000e-07 +
                T * (-2.058810833333333e-11 + T * (8.569255000000000e-16))));
    // species 11: N2
    species[11] =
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
  // species 5: H
  species[5] = +(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
      T * (4.124721000000000e-04 +
           T * (-2.714338333333333e-07 +
                T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))));
    // species 1: O2
    species[1] =
      +(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
      T * (5.637430000000000e-04 +
           T * (-1.918716666666667e-07 +
                T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))));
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
    // species 8: CO
    species[8] =
      +(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
      T * (7.559705000000000e-04 +
           T * (-1.293918333333333e-06 +
                T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))));
    // species 9: CO2
    species[9] =
      +(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
      T * (4.961036000000000e-03 +
           T * (-3.469703333333333e-06 +
                T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))));
    // species 10: HCO
    species[10] =
      +(+2.898330000000000e+00 - Shift) + 4.159922000000000e+03 * invT +
      T * (3.099573500000000e-03 +
           T * (-3.207694666666667e-06 +
                T * (2.724562500000000e-09 + T * (-9.149770000000001e-13))));
    // species 11: N2
    species[11] =
      +(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
      T * (7.041200000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))));
  } else {
    // species 0: H2
    species[0] =
      +(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
      T * (3.500322000000000e-04 +
           T * (-1.877943000000000e-08 +
                T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))));
    // species 1: O2
    species[1] =
      +(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
      T * (3.067598500000000e-04 +
           T * (-4.196140000000000e-08 +
                T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))));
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
    // species 8: CO
    species[8] =
      +(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
      T * (7.213445000000000e-04 +
           T * (-1.876942666666667e-07 +
                T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))));
    // species 9: CO2
    species[9] =
      +(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
      T * (1.570084500000000e-03 +
           T * (-4.261370000000000e-07 +
                T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))));
    // species 10: HCO
    species[10] =
      +(+3.557271000000000e+00 - Shift) + 3.916324000000000e+03 * invT +
      T * (1.672786500000000e-03 +
           T * (-4.450020000000000e-07 +
                T * (6.176432500000000e-11 + T * (-3.427702000000000e-15))));
    // species 11: N2
    species[11] =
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
  // species 5: H
  species[5] = +2.500000000000000e+00 * logT - 4.601176000000000e-01;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +3.298124000000000e+00 * logT - 3.294094000000000e+00 +
      T * (8.249442000000000e-04 +
           T * (-4.071507500000000e-07 +
                T * (-3.158478000000000e-11 + T * (1.033718000000000e-13))));
    // species 1: O2
    species[1] =
      +3.212936000000000e+00 * logT + 6.034738000000000e+00 +
      T * (1.127486000000000e-03 +
           T * (-2.878075000000000e-07 +
                T * (4.379590000000000e-10 + T * (-2.192138500000000e-13))));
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
    // species 8: CO
    species[8] =
      +3.262452000000000e+00 * logT + 4.848897000000000e+00 +
      T * (1.511941000000000e-03 +
           T * (-1.940877500000000e-06 +
                T * (1.860648000000000e-09 + T * (-6.187377500000000e-13))));
    // species 9: CO2
    species[9] =
      +2.275725000000000e+00 * logT + 1.018849000000000e+01 +
      T * (9.922072000000001e-03 +
           T * (-5.204555000000000e-06 +
                T * (2.288895666666667e-09 + T * (-5.293200000000000e-13))));
    // species 10: HCO
    species[10] =
      +2.898330000000000e+00 * logT + 8.983613999999999e+00 +
      T * (6.199147000000000e-03 +
           T * (-4.811542000000000e-06 +
                T * (3.632750000000000e-09 + T * (-1.143721250000000e-12))));
    // species 11: N2
    species[11] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240000000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112137500000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      +2.991423000000000e+00 * logT - 1.355110000000000e+00 +
      T * (7.000644000000001e-04 +
           T * (-2.816914500000000e-08 +
                T * (-3.077192666666667e-12 + T * (3.956880000000000e-16))));
    // species 1: O2
    species[1] =
      +3.697578000000000e+00 * logT + 3.189166000000000e+00 +
      T * (6.135197000000000e-04 +
           T * (-6.294210000000000e-08 +
                T * (5.917603333333333e-12 + T * (-2.841087500000000e-16))));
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
    // species 8: CO
    species[8] =
      +3.025078000000000e+00 * logT + 6.108218000000000e+00 +
      T * (1.442689000000000e-03 +
           T * (-2.815414000000000e-07 +
                T * (3.395270000000000e-11 + T * (-1.727738000000000e-15))));
    // species 9: CO2
    species[9] =
      +4.453623000000000e+00 * logT - 9.553959000000000e-01 +
      T * (3.140169000000000e-03 +
           T * (-6.392055000000000e-07 +
                T * (7.979989999999999e-11 + T * (-4.172582500000000e-15))));
    // species 10: HCO
    species[10] =
      +3.557271000000000e+00 * logT + 5.552299000000000e+00 +
      T * (3.345573000000000e-03 +
           T * (-6.675030000000000e-07 +
                T * (8.235243333333333e-11 + T * (-4.284627500000000e-15))));
    // species 11: N2
    species[11] =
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
  // species 5: H
  species[5] = 0.0;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +8.249442000000000e-04 +
      T * (-1.628603000000000e-06 +
           T * (-2.842630200000000e-10 + T * (1.653948800000000e-12)));
    // species 1: O2
    species[1] =
      +1.127486000000000e-03 +
      T * (-1.151230000000000e-06 +
           T * (3.941631000000000e-09 + T * (-3.507421600000000e-12)));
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
    // species 8: CO
    species[8] =
      +1.511941000000000e-03 +
      T * (-7.763510000000000e-06 +
           T * (1.674583200000000e-08 + T * (-9.899803999999999e-12)));
    // species 9: CO2
    species[9] =
      +9.922072000000001e-03 +
      T * (-2.081822000000000e-05 +
           T * (2.060006100000000e-08 + T * (-8.469120000000000e-12)));
    // species 10: HCO
    species[10] =
      +6.199147000000000e-03 +
      T * (-1.924616800000000e-05 +
           T * (3.269475000000000e-08 + T * (-1.829954000000000e-11)));
    // species 11: N2
    species[11] =
      +1.408240000000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779420000000000e-12)));
  } else {
    // species 0: H2
    species[0] =
      +7.000644000000001e-04 +
      T * (-1.126765800000000e-07 +
           T * (-2.769473400000000e-11 + T * (6.331008000000000e-15)));
    // species 1: O2
    species[1] =
      +6.135197000000000e-04 +
      T * (-2.517684000000000e-07 +
           T * (5.325843000000000e-11 + T * (-4.545740000000000e-15)));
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
    // species 8: CO
    species[8] =
      +1.442689000000000e-03 +
      T * (-1.126165600000000e-06 +
           T * (3.055743000000000e-10 + T * (-2.764380800000000e-14)));
    // species 9: CO2
    species[9] =
      +3.140169000000000e-03 +
      T * (-2.556822000000000e-06 +
           T * (7.181991000000000e-10 + T * (-6.676132000000000e-14)));
    // species 10: HCO
    species[10] =
      +3.345573000000000e-03 +
      T * (-2.670012000000000e-06 +
           T * (7.411719000000000e-10 + T * (-6.855404000000000e-14)));
    // species 11: N2
    species[11] =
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
  amrex::Real cpor[12]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 12; ++id) {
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
  // species 5: H
  result += y[5] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result +=
      y[0] *
      (+(+3.298124000000000e+00 - Shift) +
       T * (8.249442000000000e-04 +
            T * (-8.143015000000000e-07 +
                 T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.212936000000000e+00 - Shift) +
       T * (1.127486000000000e-03 +
            T * (-5.756150000000000e-07 +
                 T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))))) *
      0.0312519532470779;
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
    // species 8: CO
    result +=
      y[8] *
      (+(+3.262452000000000e+00 - Shift) +
       T * (1.511941000000000e-03 +
            T * (-3.881755000000000e-06 +
                 T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))))) *
      0.0357015351660121;
    // species 9: CO2
    result +=
      y[9] *
      (+(+2.275725000000000e+00 - Shift) +
       T * (9.922072000000001e-03 +
            T * (-1.040911000000000e-05 +
                 T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))))) *
      0.0227226249176305;
    // species 10: HCO
    result +=
      y[10] *
      (+(+2.898330000000000e+00 - Shift) +
       T * (6.199147000000000e-03 +
            T * (-9.623084000000001e-06 +
                 T * (1.089825000000000e-08 + T * (-4.574885000000000e-12))))) *
      0.0344613688055690;
    // species 11: N2
    result +=
      y[11] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.991423000000000e+00 - Shift) +
       T * (7.000644000000001e-04 +
            T * (-5.633829000000000e-08 +
                 T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.697578000000000e+00 - Shift) +
       T * (6.135197000000000e-04 +
            T * (-1.258842000000000e-07 +
                 T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))))) *
      0.0312519532470779;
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
    // species 8: CO
    result +=
      y[8] *
      (+(+3.025078000000000e+00 - Shift) +
       T * (1.442689000000000e-03 +
            T * (-5.630828000000000e-07 +
                 T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))))) *
      0.0357015351660121;
    // species 9: CO2
    result +=
      y[9] *
      (+(+4.453623000000000e+00 - Shift) +
       T * (3.140169000000000e-03 +
            T * (-1.278411000000000e-06 +
                 T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))))) *
      0.0227226249176305;
    // species 10: HCO
    result +=
      y[10] *
      (+(+3.557271000000000e+00 - Shift) +
       T * (3.345573000000000e-03 +
            T * (-1.335006000000000e-06 +
                 T * (2.470573000000000e-10 + T * (-1.713851000000000e-14))))) *
      0.0344613688055690;
    // species 11: N2
    result +=
      y[11] *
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
  amrex::Real cvor[12]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 12; ++id) {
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
  amrex::Real hml[12];                       //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 12; ++id) {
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
  // species 5: H
  result += y[5] *
            (+(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT) *
            0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result +=
      y[0] *
      (+(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
       T * (4.124721000000000e-04 +
            T * (-2.714338333333333e-07 +
                 T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
       T * (5.637430000000000e-04 +
            T * (-1.918716666666667e-07 +
                 T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))))) *
      0.0312519532470779;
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
    // species 8: CO
    result +=
      y[8] *
      (+(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
       T * (7.559705000000000e-04 +
            T * (-1.293918333333333e-06 +
                 T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))))) *
      0.0357015351660121;
    // species 9: CO2
    result +=
      y[9] *
      (+(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
       T * (4.961036000000000e-03 +
            T * (-3.469703333333333e-06 +
                 T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))))) *
      0.0227226249176305;
    // species 10: HCO
    result +=
      y[10] *
      (+(+2.898330000000000e+00 - Shift) + 4.159922000000000e+03 * invT +
       T * (3.099573500000000e-03 +
            T * (-3.207694666666667e-06 +
                 T * (2.724562500000000e-09 + T * (-9.149770000000001e-13))))) *
      0.0344613688055690;
    // species 11: N2
    result +=
      y[11] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
       T * (3.500322000000000e-04 +
            T * (-1.877943000000000e-08 +
                 T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))))) *
      0.4960317460317460;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
       T * (3.067598500000000e-04 +
            T * (-4.196140000000000e-08 +
                 T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))))) *
      0.0312519532470779;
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
    // species 8: CO
    result +=
      y[8] *
      (+(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
       T * (7.213445000000000e-04 +
            T * (-1.876942666666667e-07 +
                 T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))))) *
      0.0357015351660121;
    // species 9: CO2
    result +=
      y[9] *
      (+(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
       T * (1.570084500000000e-03 +
            T * (-4.261370000000000e-07 +
                 T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))))) *
      0.0227226249176305;
    // species 10: HCO
    result +=
      y[10] *
      (+(+3.557271000000000e+00 - Shift) + 3.916324000000000e+03 * invT +
       T * (1.672786500000000e-03 +
            T * (-4.450020000000000e-07 +
                 T * (6.176432500000000e-11 + T * (-3.427702000000000e-15))))) *
      0.0344613688055690;
    // species 11: N2
    result +=
      y[11] *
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
  amrex::Real uml[12];                       //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 12; ++id) {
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
  // species 5: H
  result_mean +=
    y[5] * (+(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT) *
    0.9920634920634921;
  result_cap += y[5] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result_mean +=
      y[0] *
      (+(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
       T * (4.124721000000000e-04 +
            T * (-2.714338333333333e-07 +
                 T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))))) *
      0.4960317460317460;
    result_cap +=
      y[0] *
      (+(+3.298124000000000e+00 - Shift) +
       T * (8.249442000000000e-04 +
            T * (-8.143015000000000e-07 +
                 T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))))) *
      0.4960317460317460;
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
       T * (5.637430000000000e-04 +
            T * (-1.918716666666667e-07 +
                 T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.212936000000000e+00 - Shift) +
       T * (1.127486000000000e-03 +
            T * (-5.756150000000000e-07 +
                 T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))))) *
      0.0312519532470779;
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
    // species 8: CO
    result_mean +=
      y[8] *
      (+(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
       T * (7.559705000000000e-04 +
            T * (-1.293918333333333e-06 +
                 T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[8] *
      (+(+3.262452000000000e+00 - Shift) +
       T * (1.511941000000000e-03 +
            T * (-3.881755000000000e-06 +
                 T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))))) *
      0.0357015351660121;
    // species 9: CO2
    result_mean +=
      y[9] *
      (+(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
       T * (4.961036000000000e-03 +
            T * (-3.469703333333333e-06 +
                 T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))))) *
      0.0227226249176305;
    result_cap +=
      y[9] *
      (+(+2.275725000000000e+00 - Shift) +
       T * (9.922072000000001e-03 +
            T * (-1.040911000000000e-05 +
                 T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))))) *
      0.0227226249176305;
    // species 10: HCO
    result_mean +=
      y[10] *
      (+(+2.898330000000000e+00 - Shift) + 4.159922000000000e+03 * invT +
       T * (3.099573500000000e-03 +
            T * (-3.207694666666667e-06 +
                 T * (2.724562500000000e-09 + T * (-9.149770000000001e-13))))) *
      0.0344613688055690;
    result_cap +=
      y[10] *
      (+(+2.898330000000000e+00 - Shift) +
       T * (6.199147000000000e-03 +
            T * (-9.623084000000001e-06 +
                 T * (1.089825000000000e-08 + T * (-4.574885000000000e-12))))) *
      0.0344613688055690;
    // species 11: N2
    result_mean +=
      y[11] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[11] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
  } else {
    // species 0: H2
    result_mean +=
      y[0] *
      (+(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
       T * (3.500322000000000e-04 +
            T * (-1.877943000000000e-08 +
                 T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))))) *
      0.4960317460317460;
    result_cap +=
      y[0] *
      (+(+2.991423000000000e+00 - Shift) +
       T * (7.000644000000001e-04 +
            T * (-5.633829000000000e-08 +
                 T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))))) *
      0.4960317460317460;
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
       T * (3.067598500000000e-04 +
            T * (-4.196140000000000e-08 +
                 T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.697578000000000e+00 - Shift) +
       T * (6.135197000000000e-04 +
            T * (-1.258842000000000e-07 +
                 T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))))) *
      0.0312519532470779;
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
    // species 8: CO
    result_mean +=
      y[8] *
      (+(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
       T * (7.213445000000000e-04 +
            T * (-1.876942666666667e-07 +
                 T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))))) *
      0.0357015351660121;
    result_cap +=
      y[8] *
      (+(+3.025078000000000e+00 - Shift) +
       T * (1.442689000000000e-03 +
            T * (-5.630828000000000e-07 +
                 T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))))) *
      0.0357015351660121;
    // species 9: CO2
    result_mean +=
      y[9] *
      (+(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
       T * (1.570084500000000e-03 +
            T * (-4.261370000000000e-07 +
                 T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[9] *
      (+(+4.453623000000000e+00 - Shift) +
       T * (3.140169000000000e-03 +
            T * (-1.278411000000000e-06 +
                 T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))))) *
      0.0227226249176305;
    // species 10: HCO
    result_mean +=
      y[10] *
      (+(+3.557271000000000e+00 - Shift) + 3.916324000000000e+03 * invT +
       T * (1.672786500000000e-03 +
            T * (-4.450020000000000e-07 +
                 T * (6.176432500000000e-11 + T * (-3.427702000000000e-15))))) *
      0.0344613688055690;
    result_cap +=
      y[10] *
      (+(+3.557271000000000e+00 - Shift) +
       T * (3.345573000000000e-03 +
            T * (-1.335006000000000e-06 +
                 T * (2.470573000000000e-10 + T * (-1.713851000000000e-14))))) *
      0.0344613688055690;
    // species 11: N2
    result_mean +=
      y[11] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[11] *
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
  amrex::Real sor[12]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 12; ++id) {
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
  amrex::Real sor[12]; //  temporary storage
  amrex::Real x[12];   //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 12; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (2.0160000000000000e+00 * YOW);
  x[1] = y[1] / (3.1998000000000001e+01 * YOW);
  x[2] = y[2] / (1.5999000000000001e+01 * YOW);
  x[3] = y[3] / (1.7007000000000001e+01 * YOW);
  x[4] = y[4] / (1.8015000000000001e+01 * YOW);
  x[5] = y[5] / (1.0080000000000000e+00 * YOW);
  x[6] = y[6] / (3.3006000000000000e+01 * YOW);
  x[7] = y[7] / (3.4014000000000003e+01 * YOW);
  x[8] = y[8] / (2.8009999999999998e+01 * YOW);
  x[9] = y[9] / (4.4009000000000000e+01 * YOW);
  x[10] = y[10] / (2.9018000000000001e+01 * YOW);
  x[11] = y[11] / (2.8013999999999999e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 12; i++) {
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
  XW += x[2] * 1.5999000000000001e+01;     // O
  XW += x[3] * 1.7007000000000001e+01;     // OH
  XW += x[4] * 1.8015000000000001e+01;     // H2O
  XW += x[5] * 1.0080000000000000e+00;     // H
  XW += x[6] * 3.3006000000000000e+01;     // HO2
  XW += x[7] * 3.4014000000000003e+01;     // H2O2
  XW += x[8] * 2.8009999999999998e+01;     // CO
  XW += x[9] * 4.4009000000000000e+01;     // CO2
  XW += x[10] * 2.9018000000000001e+01;    // HCO
  XW += x[11] * 2.8013999999999999e+01;    // N2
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

  for (int i = 0; i < 12; i++) {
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
  W += c[0] * 2.0160000000000000e+00;  // H2
  W += c[1] * 3.1998000000000001e+01;  // O2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.7007000000000001e+01;  // OH
  W += c[4] * 1.8015000000000001e+01;  // H2O
  W += c[5] * 1.0080000000000000e+00;  // H
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 3.4014000000000003e+01;  // H2O2
  W += c[8] * 2.8009999999999998e+01;  // CO
  W += c[9] * 4.4009000000000000e+01;  // CO2
  W += c[10] * 2.9018000000000001e+01; // HCO
  W += c[11] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 12; ++id) {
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
  XW += x[2] * 1.5999000000000001e+01;       // O
  XW += x[3] * 1.7007000000000001e+01;       // OH
  XW += x[4] * 1.8015000000000001e+01;       // H2O
  XW += x[5] * 1.0080000000000000e+00;       // H
  XW += x[6] * 3.3006000000000000e+01;       // HO2
  XW += x[7] * 3.4014000000000003e+01;       // H2O2
  XW += x[8] * 2.8009999999999998e+01;       // CO
  XW += x[9] * 4.4009000000000000e+01;       // CO2
  XW += x[10] * 2.9018000000000001e+01;      // HCO
  XW += x[11] * 2.8013999999999999e+01;      // N2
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

  for (int i = 0; i < 12; i++) {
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
  W += c[0] * 2.0160000000000000e+00;  // H2
  W += c[1] * 3.1998000000000001e+01;  // O2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.7007000000000001e+01;  // OH
  W += c[4] * 1.8015000000000001e+01;  // H2O
  W += c[5] * 1.0080000000000000e+00;  // H
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 3.4014000000000003e+01;  // H2O2
  W += c[8] * 2.8009999999999998e+01;  // CO
  W += c[9] * 4.4009000000000000e+01;  // CO2
  W += c[10] * 2.9018000000000001e+01; // HCO
  W += c[11] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 12; ++id) {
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

  for (int i = 0; i < 12; i++) {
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
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 1.0080000000000000e+00;  // H
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8009999999999998e+01;  // CO
  XW += x[9] * 4.4009000000000000e+01;  // CO2
  XW += x[10] * 2.9018000000000001e+01; // HCO
  XW += x[11] * 2.8013999999999999e+01; // N2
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
  W += c[0] * 2.0160000000000000e+00;  // H2
  W += c[1] * 3.1998000000000001e+01;  // O2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.7007000000000001e+01;  // OH
  W += c[4] * 1.8015000000000001e+01;  // H2O
  W += c[5] * 1.0080000000000000e+00;  // H
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 3.4014000000000003e+01;  // H2O2
  W += c[8] * 2.8009999999999998e+01;  // CO
  W += c[9] * 4.4009000000000000e+01;  // CO2
  W += c[10] * 2.9018000000000001e+01; // HCO
  W += c[11] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 12; ++id) {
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

  for (int i = 0; i < 12; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 12; i++) {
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
  for (int i = 0; i < 12; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 12; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 12; i++) {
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

  for (int i = 0; i < 12; i++) {
    c[i] = rho * y[i] * imw(i);
  }
}

// convert x[species] (mole fracs) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTY(const amrex::Real x[], amrex::Real y[])
{
  amrex::Real XW = 0; // See Eq 4, 9 in CK Manual
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 1.0080000000000000e+00;  // H
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8009999999999998e+01;  // CO
  XW += x[9] * 4.4009000000000000e+01;  // CO2
  XW += x[10] * 2.9018000000000001e+01; // HCO
  XW += x[11] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 2.0160000000000000e+00 * XWinv;
  y[1] = x[1] * 3.1998000000000001e+01 * XWinv;
  y[2] = x[2] * 1.5999000000000001e+01 * XWinv;
  y[3] = x[3] * 1.7007000000000001e+01 * XWinv;
  y[4] = x[4] * 1.8015000000000001e+01 * XWinv;
  y[5] = x[5] * 1.0080000000000000e+00 * XWinv;
  y[6] = x[6] * 3.3006000000000000e+01 * XWinv;
  y[7] = x[7] * 3.4014000000000003e+01 * XWinv;
  y[8] = x[8] * 2.8009999999999998e+01 * XWinv;
  y[9] = x[9] * 4.4009000000000000e+01 * XWinv;
  y[10] = x[10] * 2.9018000000000001e+01 * XWinv;
  y[11] = x[11] * 2.8013999999999999e+01 * XWinv;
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
  for (int id = 0; id < 12; ++id) {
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
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 1.0080000000000000e+00;  // H
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8009999999999998e+01;  // CO
  XW += x[9] * 4.4009000000000000e+01;  // CO2
  XW += x[10] * 2.9018000000000001e+01; // HCO
  XW += x[11] * 2.8013999999999999e+01; // N2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 12; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 12; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 12; ++id) {
    x[id] = c[id] * sumCinv;
  }
}

// convert c[species] (molar conc) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTY(const amrex::Real c[], amrex::Real y[])
{
  amrex::Real CW = 0; // See Eq 12 in CK Manual
  // compute denominator in eq 12 first
  CW += c[0] * 2.0160000000000000e+00;  // H2
  CW += c[1] * 3.1998000000000001e+01;  // O2
  CW += c[2] * 1.5999000000000001e+01;  // O
  CW += c[3] * 1.7007000000000001e+01;  // OH
  CW += c[4] * 1.8015000000000001e+01;  // H2O
  CW += c[5] * 1.0080000000000000e+00;  // H
  CW += c[6] * 3.3006000000000000e+01;  // HO2
  CW += c[7] * 3.4014000000000003e+01;  // H2O2
  CW += c[8] * 2.8009999999999998e+01;  // CO
  CW += c[9] * 4.4009000000000000e+01;  // CO2
  CW += c[10] * 2.9018000000000001e+01; // HCO
  CW += c[11] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 2.0160000000000000e+00 * CWinv;
  y[1] = c[1] * 3.1998000000000001e+01 * CWinv;
  y[2] = c[2] * 1.5999000000000001e+01 * CWinv;
  y[3] = c[3] * 1.7007000000000001e+01 * CWinv;
  y[4] = c[4] * 1.8015000000000001e+01 * CWinv;
  y[5] = c[5] * 1.0080000000000000e+00 * CWinv;
  y[6] = c[6] * 3.3006000000000000e+01 * CWinv;
  y[7] = c[7] * 3.4014000000000003e+01 * CWinv;
  y[8] = c[8] * 2.8009999999999998e+01 * CWinv;
  y[9] = c[9] * 4.4009000000000000e+01 * CWinv;
  y[10] = c[10] * 2.9018000000000001e+01 * CWinv;
  y[11] = c[11] * 2.8013999999999999e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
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
  for (int id = 0; id < 12; ++id) {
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
  for (int id = 0; id < 12; ++id) {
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
  for (int id = 0; id < 12; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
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
  cvms[0] *= 4.124237409798234e+07;  // H2
  cvms[1] *= 2.598431970171023e+06;  // O2
  cvms[2] *= 5.196863940342046e+06;  // O
  cvms[3] *= 4.888847308845322e+06;  // OH
  cvms[4] *= 4.615299815794193e+06;  // H2O
  cvms[5] *= 8.248474819596468e+07;  // H
  cvms[6] *= 2.519076112874398e+06;  // HO2
  cvms[7] *= 2.444423654422661e+06;  // H2O2
  cvms[8] *= 2.968390795484913e+06;  // CO
  cvms[9] *= 1.889264154639560e+06;  // CO2
  cvms[10] *= 2.865277627042952e+06; // HCO
  cvms[11] *= 2.967966951578939e+06; // N2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 4.124237409798234e+07;  // H2
  cpms[1] *= 2.598431970171023e+06;  // O2
  cpms[2] *= 5.196863940342046e+06;  // O
  cpms[3] *= 4.888847308845322e+06;  // OH
  cpms[4] *= 4.615299815794193e+06;  // H2O
  cpms[5] *= 8.248474819596468e+07;  // H
  cpms[6] *= 2.519076112874398e+06;  // HO2
  cpms[7] *= 2.444423654422661e+06;  // H2O2
  cpms[8] *= 2.968390795484913e+06;  // CO
  cpms[9] *= 1.889264154639560e+06;  // CO2
  cpms[10] *= 2.865277627042952e+06; // HCO
  cpms[11] *= 2.967966951578939e+06; // N2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 12; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 12; i++) {
    hms[i] *= RT * imw(i);
  }
}

// Returns the entropies in mass units (Eq 28.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSMS(const amrex::Real T, amrex::Real sms[])
{
  speciesEntropy(sms, T);
  // multiply by R/molecularweight
  sms[0] *= 4.124237409798234e+07;  // H2
  sms[1] *= 2.598431970171023e+06;  // O2
  sms[2] *= 5.196863940342046e+06;  // O
  sms[3] *= 4.888847308845322e+06;  // OH
  sms[4] *= 4.615299815794193e+06;  // H2O
  sms[5] *= 8.248474819596468e+07;  // H
  sms[6] *= 2.519076112874398e+06;  // HO2
  sms[7] *= 2.444423654422661e+06;  // H2O2
  sms[8] *= 2.968390795484913e+06;  // CO
  sms[9] *= 1.889264154639560e+06;  // CO2
  sms[10] *= 2.865277627042952e+06; // HCO
  sms[11] *= 2.967966951578939e+06; // N2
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
  qf[0] = sc[1] * sc[5];
  qr[0] = sc[6];

  // reaction 15: H2O2 (+M) <=> 2 OH (+M)
  qf[1] = sc[7];
  qr[1] = (sc[3] * sc[3]);

  // reaction 21: CO + O (+M) <=> CO2 (+M)
  qf[2] = sc[2] * sc[8];
  qr[2] = sc[9];

  // reaction 4: H2 + M <=> 2 H + M
  qf[3] = sc[0];
  qr[3] = (sc[5] * sc[5]);

  // reaction 5: 2 O + M <=> O2 + M
  qf[4] = (sc[2] * sc[2]);
  qr[4] = sc[1];

  // reaction 6: H + O + M <=> OH + M
  qf[5] = sc[2] * sc[5];
  qr[5] = sc[3];

  // reaction 7: H + OH + M <=> H2O + M
  qf[6] = sc[3] * sc[5];
  qr[6] = sc[4];

  // reaction 25: HCO + M <=> CO + H + M
  qf[7] = sc[10];
  qr[7] = sc[5] * sc[8];

  // reaction 0: H + O2 <=> O + OH
  qf[8] = sc[1] * sc[5];
  qr[8] = sc[2] * sc[3];

  // reaction 1: H2 + O <=> H + OH
  qf[9] = sc[0] * sc[2];
  qr[9] = sc[3] * sc[5];

  // reaction 2: H2 + OH <=> H + H2O
  qf[10] = sc[0] * sc[3];
  qr[10] = sc[4] * sc[5];

  // reaction 3: H2O + O <=> 2 OH
  qf[11] = sc[2] * sc[4];
  qr[11] = (sc[3] * sc[3]);

  // reaction 9: H + HO2 <=> H2 + O2
  qf[12] = sc[5] * sc[6];
  qr[12] = sc[0] * sc[1];

  // reaction 10: H + HO2 <=> 2 OH
  qf[13] = sc[5] * sc[6];
  qr[13] = (sc[3] * sc[3]);

  // reaction 11: HO2 + O <=> O2 + OH
  qf[14] = sc[2] * sc[6];
  qr[14] = sc[1] * sc[3];

  // reaction 12: HO2 + OH <=> H2O + O2
  qf[15] = sc[3] * sc[6];
  qr[15] = sc[1] * sc[4];

  // reaction 13: 2 HO2 <=> H2O2 + O2
  qf[16] = (sc[6] * sc[6]);
  qr[16] = sc[1] * sc[7];

  // reaction 14: 2 HO2 <=> H2O2 + O2
  qf[17] = (sc[6] * sc[6]);
  qr[17] = sc[1] * sc[7];

  // reaction 16: H + H2O2 <=> H2O + OH
  qf[18] = sc[5] * sc[7];
  qr[18] = sc[3] * sc[4];

  // reaction 17: H + H2O2 <=> H2 + HO2
  qf[19] = sc[5] * sc[7];
  qr[19] = sc[0] * sc[6];

  // reaction 18: H2O2 + O <=> HO2 + OH
  qf[20] = sc[2] * sc[7];
  qr[20] = sc[3] * sc[6];

  // reaction 19: H2O2 + OH <=> H2O + HO2
  qf[21] = sc[3] * sc[7];
  qr[21] = sc[4] * sc[6];

  // reaction 20: H2O2 + OH <=> H2O + HO2
  qf[22] = sc[3] * sc[7];
  qr[22] = sc[4] * sc[6];

  // reaction 22: CO + O2 <=> CO2 + O
  qf[23] = sc[1] * sc[8];
  qr[23] = sc[2] * sc[9];

  // reaction 23: CO + HO2 <=> CO2 + OH
  qf[24] = sc[6] * sc[8];
  qr[24] = sc[3] * sc[9];

  // reaction 24: CO + OH <=> CO2 + H
  qf[25] = sc[3] * sc[8];
  qr[25] = sc[5] * sc[9];

  // reaction 26: HCO + O2 <=> CO + HO2
  qf[26] = sc[1] * sc[10];
  qr[26] = sc[6] * sc[8];

  // reaction 27: H + HCO <=> CO + H2
  qf[27] = sc[5] * sc[10];
  qr[27] = sc[0] * sc[8];

  // reaction 28: HCO + O <=> CO2 + H
  qf[28] = sc[2] * sc[10];
  qr[28] = sc[5] * sc[9];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 12; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + (1.5) * sc[0] + (11) * sc[4] + (0.9) * sc[8] + (2.8) * sc[9];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  // compute the Gibbs free energy
  amrex::Real g_RT[12];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[12] = {}, inv_ge[12] = {};
  if (kc_fast) {
    for (int i = 0; i < 12; ++i) {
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
  qf[8] *= k_f;
  qr[8] *= k_f * (kc_fast ? (inv_ge[3] * ge[1] * ge[5] * inv_ge[2])
                          : exp(-(g_RT[1] - g_RT[2] - g_RT[3] + g_RT[5])));
  // reaction 1:  H2 + O <=> H + OH
  k_f = 0.0508 * exp((2.67) * logT - (3165.25086570724) * invT);
  qf[9] *= k_f;
  qr[9] *= k_f * (kc_fast ? (ge[0] * inv_ge[3] * ge[2] * inv_ge[5])
                          : exp(-(g_RT[0] + g_RT[2] - g_RT[3] - g_RT[5])));
  // reaction 2:  H2 + OH <=> H + H2O
  k_f = 216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[10] *= k_f;
  qr[10] *= k_f * (kc_fast ? (ge[0] * ge[3] * inv_ge[5] * inv_ge[4])
                           : exp(-(g_RT[0] + g_RT[3] - g_RT[4] - g_RT[5])));
  // reaction 3:  H2O + O <=> 2 OH
  k_f = 2.97 * exp((2.02) * logT - (6743.14174888346) * invT);
  qf[11] *= k_f;
  qr[11] *= k_f * (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[2] * ge[4])
                           : exp(-(g_RT[2] - 2.000000 * g_RT[3] + g_RT[4])));
  // reaction 4:  H2 + M <=> 2 H + M
  k_f = 45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
  Corr = tb0;
  qf[3] *= Corr * k_f;
  qr[3] *= Corr * k_f *
           (kc_fast ? (ge[0] * inv_ge[5] * inv_ge[5])
                    : exp(-(g_RT[0] - 2.000000 * g_RT[5]))) *
           (refCinv);
  // reaction 5:  2 O + M <=> O2 + M
  k_f = 6165.0 * exp((-0.5) * logT);
  Corr = tb0;
  qf[4] *= Corr * k_f;
  qr[4] *= Corr * k_f *
           (kc_fast ? (inv_ge[1] * ge[2] * ge[2])
                    : exp(-(-g_RT[1] + 2.000000 * g_RT[2]))) *
           (refC);
  // reaction 6:  H + O + M <=> OH + M
  k_f = 4714000.0 * (invT);
  Corr = tb0;
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (inv_ge[3] * ge[5] * ge[2])
                    : exp(-(g_RT[2] - g_RT[3] + g_RT[5]))) *
           (refC);
  // reaction 7:  H + OH + M <=> H2O + M
  k_f = 38000000000.0 * (invT * invT);
  Corr = tb0;
  qf[6] *= Corr * k_f;
  qr[6] *= Corr * k_f *
           (kc_fast ? (ge[3] * ge[5] * inv_ge[4])
                    : exp(-(g_RT[3] - g_RT[4] + g_RT[5]))) *
           (refC);
  // reaction 8:  H + O2 (+M) <=> HO2 (+M)
  k_f = 1475000.0 * exp((0.6) * logT);
  Corr = mixture + sc[0] + (-0.22) * sc[1] + (10) * sc[4] + (0.9) * sc[8] +
         (2.8) * sc[9];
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
           (kc_fast ? (ge[1] * inv_ge[6] * ge[5])
                    : exp(-(g_RT[1] + g_RT[5] - g_RT[6]))) *
           (refC);
  // reaction 9:  H + HO2 <=> H2 + O2
  k_f = 16600000.0 * exp(-(414.149676069484) * invT);
  qf[12] *= k_f;
  qr[12] *= k_f * (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[1] * ge[5])
                           : exp(-(-g_RT[0] - g_RT[1] + g_RT[5] + g_RT[6])));
  // reaction 10:  H + HO2 <=> 2 OH
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  qf[13] *= k_f;
  qr[13] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[3] * ge[5])
                           : exp(-(-2.000000 * g_RT[3] + g_RT[5] + g_RT[6])));
  // reaction 11:  HO2 + O <=> O2 + OH
  k_f = 32500000.0;
  qf[14] *= k_f;
  qr[14] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[1] * ge[2])
                           : exp(-(-g_RT[1] + g_RT[2] - g_RT[3] + g_RT[6])));
  // reaction 12:  HO2 + OH <=> H2O + O2
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  qf[15] *= k_f;
  qr[15] *= k_f * (kc_fast ? (ge[3] * inv_ge[1] * ge[6] * inv_ge[4])
                           : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] + g_RT[6])));
  // reaction 13:  2 HO2 <=> H2O2 + O2
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  qf[16] *= k_f;
  qr[16] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[7])
                           : exp(-(-g_RT[1] + 2.000000 * g_RT[6] - g_RT[7])));
  // reaction 14:  2 HO2 <=> H2O2 + O2
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[7])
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
           (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[7])
                    : exp(-(-2.000000 * g_RT[3] + g_RT[7]))) *
           (refCinv);
  // reaction 16:  H + H2O2 <=> H2O + OH
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  qf[18] *= k_f;
  qr[18] *= k_f * (kc_fast ? (inv_ge[3] * ge[7] * ge[5] * inv_ge[4])
                           : exp(-(-g_RT[3] - g_RT[4] + g_RT[5] + g_RT[7])));
  // reaction 17:  H + H2O2 <=> H2 + HO2
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (inv_ge[0] * inv_ge[6] * ge[7] * ge[5])
                           : exp(-(-g_RT[0] + g_RT[5] - g_RT[6] + g_RT[7])));
  // reaction 18:  H2O2 + O <=> HO2 + OH
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (inv_ge[3] * inv_ge[6] * ge[7] * ge[2])
                           : exp(-(g_RT[2] - g_RT[3] - g_RT[6] + g_RT[7])));
  // reaction 19:  H2O2 + OH <=> H2O + HO2
  k_f = 1000000.0;
  qf[21] *= k_f;
  qr[21] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge[7] * inv_ge[4])
                           : exp(-(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7])));
  // reaction 20:  H2O2 + OH <=> H2O + HO2
  k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
  qf[22] *= k_f;
  qr[22] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge[7] * inv_ge[4])
                           : exp(-(g_RT[3] - g_RT[4] - g_RT[6] + g_RT[7])));
  // reaction 21:  CO + O (+M) <=> CO2 (+M)
  k_f = 18000.0 * exp(-(1199.67536786106) * invT);
  Corr = tb0;
  {
    const amrex::Real redP = Corr / k_f * 1550000000000.0 *
                             exp(-2.79 * logT - (2108.99306489333) * invT);
    Corr = redP / (1.0 + redP);
  }
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[8] * ge[2] * inv_ge[9])
                    : exp(-(g_RT[2] + g_RT[8] - g_RT[9]))) *
           (refC);
  // reaction 22:  CO + O2 <=> CO2 + O
  k_f = 2530000.0 * exp(-(24003.5717478911) * invT);
  qf[23] *= k_f;
  qr[23] *= k_f * (kc_fast ? (ge[1] * ge[8] * inv_ge[9] * inv_ge[2])
                           : exp(-(g_RT[1] - g_RT[2] + g_RT[8] - g_RT[9])));
  // reaction 23:  CO + HO2 <=> CO2 + OH
  k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * ge[8] * inv_ge[9])
                           : exp(-(-g_RT[3] + g_RT[6] + g_RT[8] - g_RT[9])));
  // reaction 24:  CO + OH <=> CO2 + H
  k_f = 0.2229 * exp((1.89) * logT - (-583.08047346502) * invT);
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (ge[3] * ge[8] * inv_ge[9] * inv_ge[5])
                           : exp(-(g_RT[3] - g_RT[5] + g_RT[8] - g_RT[9])));
  // reaction 25:  HCO + M <=> CO + H + M
  k_f = 474850.0 * exp((0.659) * logT - (7484.88734126064) * invT);
  Corr = mixture + (1.5) * sc[0] + (5) * sc[4] + (0.9) * sc[8] + (2.8) * sc[9];
  qf[7] *= Corr * k_f;
  qr[7] *= Corr * k_f *
           (kc_fast ? (ge[10] * inv_ge[8] * inv_ge[5])
                    : exp(-(-g_RT[5] - g_RT[8] + g_RT[10]))) *
           (refCinv);
  // reaction 26:  HCO + O2 <=> CO + HO2
  k_f = 7580000.0 * exp(-(206.320008734494) * invT);
  qf[26] *= k_f;
  qr[26] *= k_f * (kc_fast ? (ge[1] * inv_ge[6] * ge[10] * inv_ge[8])
                           : exp(-(g_RT[1] - g_RT[6] - g_RT[8] + g_RT[10])));
  // reaction 27:  H + HCO <=> CO + H2
  k_f = 72300000.0;
  qf[27] *= k_f;
  qr[27] *= k_f * (kc_fast ? (inv_ge[0] * ge[10] * inv_ge[8] * ge[5])
                           : exp(-(-g_RT[0] + g_RT[5] - g_RT[8] + g_RT[10])));
  // reaction 28:  HCO + O <=> CO2 + H
  k_f = 30000000.0;
  qf[28] *= k_f;
  qr[28] *= k_f * (kc_fast ? (ge[10] * inv_ge[5] * ge[2] * inv_ge[9])
                           : exp(-(g_RT[2] - g_RT[5] - g_RT[9] + g_RT[10])));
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

  for (int i = 0; i < 12; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 12; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[12];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[12] = {}, inv_ge[12] = {};
  if (kc_fast) {
    for (int i = 0; i < 12; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + (1.5) * sc[0] + (11) * sc[4] + (0.9) * sc[8] + (2.8) * sc[9];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  {
    // reaction 8:  H + O2 (+M) <=> HO2 (+M)
    const amrex::Real k_f = 1475000.0 * exp((0.6) * logT);
    amrex::Real Corr = mixture + sc[0] + (-0.22) * sc[1] + (10) * sc[4] +
                       (0.9) * sc[8] + (2.8) * sc[9];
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[1] * inv_ge[6] * ge[5])
                                    : exp(-(g_RT[1] + g_RT[5] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] -= qdot;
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
                           (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[7])
                                    : exp(-(-2.000000 * g_RT[3] + g_RT[7]))) *
                           (refCinv) * ((sc[3] * sc[3]));
    const amrex::Real qdot = qf - qr;
    wdot[3] += 2.000000 * qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 21:  CO + O (+M) <=> CO2 (+M)
    const amrex::Real k_f = 18000.0 * exp(-(1199.67536786106) * invT);
    amrex::Real Corr = tb0;
    {
      const amrex::Real redP = Corr / k_f * 1550000000000.0 *
                               exp(-2.79 * logT - (2108.99306489333) * invT);
      Corr = redP / (1.0 + redP);
    }
    const amrex::Real qf = Corr * k_f * (sc[2] * sc[8]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[8] * ge[2] * inv_ge[9])
                                    : exp(-(g_RT[2] + g_RT[8] - g_RT[9]))) *
                           (refC) * (sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 4:  H2 + M <=> 2 H + M
    const amrex::Real k_f =
      45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[0]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[0] * inv_ge[5] * inv_ge[5])
                                    : exp(-(g_RT[0] - 2.000000 * g_RT[5]))) *
                           (refCinv) * ((sc[5] * sc[5]));
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[5] += 2.000000 * qdot;
  }

  {
    // reaction 5:  2 O + M <=> O2 + M
    const amrex::Real k_f = 6165.0 * exp((-0.5) * logT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * ((sc[2] * sc[2]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[1] * ge[2] * ge[2])
                                    : exp(-(-g_RT[1] + 2.000000 * g_RT[2]))) *
                           (refC) * (sc[1]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= 2.000000 * qdot;
  }

  {
    // reaction 6:  H + O + M <=> OH + M
    const amrex::Real k_f = 4714000.0 * (invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[2] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[3] * ge[5] * ge[2])
                                    : exp(-(g_RT[2] - g_RT[3] + g_RT[5]))) *
                           (refC) * (sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[3] += qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 7:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 38000000000.0 * (invT * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[3] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[3] * ge[5] * inv_ge[4])
                                    : exp(-(g_RT[3] - g_RT[4] + g_RT[5]))) *
                           (refC) * (sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 25:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      474850.0 * exp((0.659) * logT - (7484.88734126064) * invT);
    const amrex::Real Corr =
      mixture + (1.5) * sc[0] + (5) * sc[4] + (0.9) * sc[8] + (2.8) * sc[9];
    const amrex::Real qf = Corr * k_f * (sc[10]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[10] * inv_ge[8] * inv_ge[5])
                                    : exp(-(-g_RT[5] - g_RT[8] + g_RT[10]))) *
                           (refCinv) * (sc[5] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[8] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 0:  H + O2 <=> O + OH
    const amrex::Real k_f =
      3547000000.0 * exp((-0.406) * logT - (8352.94103654601) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[1] * ge[5] * inv_ge[2])
               : exp(-(g_RT[1] - g_RT[2] - g_RT[3] + g_RT[5]))) *
      (sc[2] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[3] += qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 1:  H2 + O <=> H + OH
    const amrex::Real k_f =
      0.0508 * exp((2.67) * logT - (3165.25086570724) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[3] * ge[2] * inv_ge[5])
               : exp(-(g_RT[0] + g_RT[2] - g_RT[3] - g_RT[5]))) *
      (sc[3] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[2] -= qdot;
    wdot[3] += qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 2:  H2 + OH <=> H + H2O
    const amrex::Real k_f =
      216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * ge[3] * inv_ge[5] * inv_ge[4])
               : exp(-(g_RT[0] + g_RT[3] - g_RT[4] - g_RT[5]))) *
      (sc[4] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 3:  H2O + O <=> 2 OH
    const amrex::Real k_f =
      2.97 * exp((2.02) * logT - (6743.14174888346) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * inv_ge[3] * ge[2] * ge[4])
               : exp(-(g_RT[2] - 2.000000 * g_RT[3] + g_RT[4]))) *
      ((sc[3] * sc[3]));
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[3] += 2.000000 * qdot;
    wdot[4] -= qdot;
  }

  {
    // reaction 9:  H + HO2 <=> H2 + O2
    const amrex::Real k_f = 16600000.0 * exp(-(414.149676069484) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[1] * ge[5])
               : exp(-(-g_RT[0] - g_RT[1] + g_RT[5] + g_RT[6]))) *
      (sc[0] * sc[1]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] += qdot;
    wdot[5] -= qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 10:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 70790000.0 * exp(-(148.449762382136) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[3] * ge[5])
               : exp(-(-2.000000 * g_RT[3] + g_RT[5] + g_RT[6]))) *
      ((sc[3] * sc[3]));
    const amrex::Real qdot = qf - qr;
    wdot[3] += 2.000000 * qdot;
    wdot[5] -= qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 11:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 32500000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[1] * ge[2])
               : exp(-(-g_RT[1] + g_RT[2] - g_RT[3] + g_RT[6]))) *
      (sc[1] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[3] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 12:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[1] * ge[6] * inv_ge[4])
               : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] + g_RT[6]))) *
      (sc[1] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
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
    const amrex::Real qf = k_f * (sc[5] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[7] * ge[5] * inv_ge[4])
               : exp(-(-g_RT[3] - g_RT[4] + g_RT[5] + g_RT[7]))) *
      (sc[3] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] += qdot;
    wdot[5] -= qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 17:  H + H2O2 <=> H2 + HO2
    const amrex::Real k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[6] * ge[7] * ge[5])
               : exp(-(-g_RT[0] + g_RT[5] - g_RT[6] + g_RT[7]))) *
      (sc[0] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 18:  H2O2 + O <=> HO2 + OH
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
    // reaction 19:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 1000000.0;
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
    // reaction 20:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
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
    // reaction 22:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 2530000.0 * exp(-(24003.5717478911) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * ge[8] * inv_ge[9] * inv_ge[2])
               : exp(-(g_RT[1] - g_RT[2] + g_RT[8] - g_RT[9]))) *
      (sc[2] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 23:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * ge[8] * inv_ge[9])
               : exp(-(-g_RT[3] + g_RT[6] + g_RT[8] - g_RT[9]))) *
      (sc[3] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[6] -= qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 24:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      0.2229 * exp((1.89) * logT - (-583.08047346502) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * ge[8] * inv_ge[9] * inv_ge[5])
               : exp(-(g_RT[3] - g_RT[5] + g_RT[8] - g_RT[9]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[5] += qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 26:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f = 7580000.0 * exp(-(206.320008734494) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[6] * ge[10] * inv_ge[8])
               : exp(-(g_RT[1] - g_RT[6] - g_RT[8] + g_RT[10]))) *
      (sc[6] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] += qdot;
    wdot[8] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 27:  H + HCO <=> CO + H2
    const amrex::Real k_f = 72300000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[10] * inv_ge[8] * ge[5])
               : exp(-(-g_RT[0] + g_RT[5] - g_RT[8] + g_RT[10]))) *
      (sc[0] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[5] -= qdot;
    wdot[8] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 28:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[10] * inv_ge[5] * ge[2] * inv_ge[9])
               : exp(-(g_RT[2] - g_RT[5] - g_RT[9] + g_RT[10]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[5] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 12; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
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
  amrex::Real c[12]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 12; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 12; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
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
  amrex::Real c[12]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 12; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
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
  amrex::Real c[12]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 12; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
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
  amrex::Real c[12];  // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.7007000000000001e+01;  // OH
  XW += x[4] * 1.8015000000000001e+01;  // H2O
  XW += x[5] * 1.0080000000000000e+00;  // H
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 3.4014000000000003e+01;  // H2O2
  XW += x[8] * 2.8009999999999998e+01;  // CO
  XW += x[9] * 4.4009000000000000e+01;  // CO2
  XW += x[10] * 2.9018000000000001e+01; // HCO
  XW += x[11] * 2.8013999999999999e+01; // N2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 12; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 12; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // H2
  kcharge[1] = 0;  // O2
  kcharge[2] = 0;  // O
  kcharge[3] = 0;  // OH
  kcharge[4] = 0;  // H2O
  kcharge[5] = 0;  // H
  kcharge[6] = 0;  // HO2
  kcharge[7] = 0;  // H2O2
  kcharge[8] = 0;  // CO
  kcharge[9] = 0;  // CO2
  kcharge[10] = 0; // HCO
  kcharge[11] = 0; // N2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[12];
  CKCHRG(kchrg);

  for (int id = 0; id < 12; ++id) {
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
  constexpr int n_entries = jacobian_entry<Precond, Csr>(169, 158, 149);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[12];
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
  for (int k = 0; k < 12; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[12];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[12] = {}, inv_ge[12] = {};
  if (kc_fast) {
    for (int i = 0; i < 12; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[12];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + (1.5) * sc[0] + (11) * sc[4] + (0.9) * sc[8] + (2.8) * sc[9];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[12];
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
  alpha = mixture + sc[0] + (-0.22) * sc[1] + (10) * sc[4] + (0.9) * sc[8] +
          (2.8) * sc[9];
  // forward
  phi_f = sc[1] * sc[5];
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
  Kc = refCinv * (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[5])
                          : exp(g_RT[1] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[5]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q; // O2
  wdot[5] -= q; // H
  wdot[6] += q; // HO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(14, 14, 14)] -= dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(18, 66, 66)] -= dqdci; // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(19, 79, 79)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(66, 18, 18)] -= dqdci; // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(71, 83, 83)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(79, 19, 19)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(83, 71, 71)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci; // dwdot[HO2]/d[HO2]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 13, 13)] -= dqdci; // dwdot[O2]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 65, 65)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(6, 78, 78)] += dqdci; // dwdot[HO2]/d[H2]
    dqdci = (-0.22) * dcdc_fac + k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(14, 14, 14)] -= dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(18, 66, 66)] -= dqdci; // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(19, 79, 79)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = 10 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(53, 17, 17)] -= dqdci; // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(57, 69, 69)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(58, 82, 82)] += dqdci; // dwdot[HO2]/d[H2O]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(66, 18, 18)] -= dqdci; // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(71, 83, 83)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(79, 19, 19)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(83, 71, 71)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci; // dwdot[HO2]/d[HO2]
    dqdci = 0.9 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(105, 21, 21)] -= dqdci; // dwdot[O2]/d[CO]
    J[jacobian_entry<Precond, Csr>(109, 73, 73)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(110, 86, 86)] += dqdci; // dwdot[HO2]/d[CO]
    dqdci = 2.8 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(118, 22, 22)] -= dqdci; // dwdot[O2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(122, 74, 74)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(123, 87, 87)] += dqdci; // dwdot[HO2]/d[CO2]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = 0.78 * dcdc_fac + k_f * sc[5];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = 11 * dcdc_fac;
    dqdc[5] = dcdc_fac + k_f * sc[1];
    dqdc[6] = dcdc_fac - k_r;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 1.9 * dcdc_fac;
    dqdc[9] = 3.8 * dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 1, 13 + k, 13 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 5, 65 + k, 65 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 6, 78 + k, 78 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += dqdT; // dwdot[HO2]/dT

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
    J[jacobian_entry<Precond, Csr>(42, 42, 42)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(46, 93, 93)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(94, 46, 46)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(98, 97, 97)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  } else if (consP == 1) {
    dqdci = 1.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(3, 39, 39)] += 2 * dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(7, 91, 91)] -= dqdci; // dwdot[H2O2]/d[H2]
    dqdci = -k_r * 2.000000 * sc[3];
    J[jacobian_entry<Precond, Csr>(42, 42, 42)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(46, 94, 94)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = 11 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(55, 43, 43)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(59, 95, 95)] -= dqdci; // dwdot[H2O2]/d[H2O]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(94, 46, 46)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(98, 98, 98)] -= dqdci; // dwdot[H2O2]/d[H2O2]
    dqdci = 0.9 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(107, 47, 47)] +=
      2 * dqdci;                                           // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(111, 99, 99)] -= dqdci; // dwdot[H2O2]/d[CO]
    dqdci = 2.8 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(120, 48, 48)] +=
      2 * dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(124, 100, 100)] -=
      dqdci; // dwdot[H2O2]/d[CO2]
  } else {
    dqdc[0] = 2.5 * dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac - k_r * 2.000000 * sc[3];
    dqdc[4] = 12 * dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac + k_f;
    dqdc[8] = 1.9 * dcdc_fac;
    dqdc[9] = 3.8 * dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 3, 39 + k, 39 + k)] +=
        2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 7, 91 + k, 91 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] -= dqdT;    // dwdot[H2O2]/dT

  // reaction 21: CO + O (+M) <=> CO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[2] * sc[8];
  k_f = 18000.0 * exp(-(1199.67536786106) * invT);
  dlnkfdT = (1199.67536786106) * invT2;
  // pressure-fall-off
  k_0 = 1550000000000.0 * exp(-2.79 * logT - (2108.99306489333) * invT);
  Pr = alpha / k_f * k_0;
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -2.79 * invT + (2108.99306489333) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Lindemann form
  F = 1.0;
  dlnFdlnPr = 0.0;
  dlnFdT = 0.0;
  // reverse
  phi_r = sc[9];
  Kc = refCinv * (kc_fast ? (inv_ge[8] * inv_ge[2] * ge[9])
                          : exp(g_RT[2] + g_RT[8] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[8]) + (h_RT[9]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[2] -= q; // O
  wdot[8] -= q; // CO
  wdot[9] += q; // CO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[8];
    J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(34, 101, 101)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(35, 113, 113)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = +k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(106, 34, 34)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(112, 107, 107)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(113, 117, 117)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(119, 35, 35)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(125, 108, 108)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(126, 118, 118)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else if (consP == 1) {
    dqdci = 1.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(2, 26, 26)] -= dqdci;   // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(8, 104, 104)] -= dqdci; // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(9, 117, 117)] += dqdci; // dwdot[CO2]/d[H2]
    dqdci = +k_f * sc[8];
    J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(34, 106, 106)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(35, 119, 119)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = 11 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(54, 30, 30)] -= dqdci;   // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(60, 108, 108)] -= dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(61, 121, 121)] += dqdci; // dwdot[CO2]/d[H2O]
    dqdci = 0.9 * dcdc_fac + k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(106, 34, 34)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(112, 112, 112)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(113, 125, 125)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = 2.8 * dcdc_fac - k_r;
    J[jacobian_entry<Precond, Csr>(119, 35, 35)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(125, 113, 113)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(126, 126, 126)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else {
    dqdc[0] = 2.5 * dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac + k_f * sc[8];
    dqdc[3] = dcdc_fac;
    dqdc[4] = 12 * dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 1.9 * dcdc_fac + k_f * sc[2];
    dqdc[9] = 3.8 * dcdc_fac - k_r;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 2, 26 + k, 26 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 8, 104 + k, 104 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 9, 117 + k, 117 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] -= dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(165, 129, 120)] += dqdT; // dwdot[CO2]/dT

  // reaction 4: H2 + M <=> 2 H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[0];
  k_f = 45770000000000.0 * exp(-1.4 * logT - (52526.0549066012) * invT);
  dlnkfdT = -1.4 * invT + (52526.0549066012) * invT2;
  // reverse
  phi_r = (sc[5] * sc[5]);
  Kc = refC * (kc_fast ? (inv_ge[0] * ge[5] * ge[5])
                       : exp(g_RT[0] - 2.000000 * g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0]) + (2.000000 * h_RT[5]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;     // H2
  wdot[5] += 2 * q; // H
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor + k_f;
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;       // dwdot[H2]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 65, 65)] += 2 * dqdci; // dwdot[H]/d[H2]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(52, 4, 4)] -= dqdci; // dwdot[H2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(57, 69, 69)] += 2 * dqdci; // dwdot[H]/d[H2O]
    dqdci = -k_r * 2.000000 * sc[5];
    J[jacobian_entry<Precond, Csr>(65, 5, 5)] -= dqdci;       // dwdot[H2]/d[H]
    J[jacobian_entry<Precond, Csr>(70, 70, 70)] += 2 * dqdci; // dwdot[H]/d[H]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(104, 8, 8)] -= dqdci; // dwdot[H2]/d[CO]
    J[jacobian_entry<Precond, Csr>(109, 73, 73)] += 2 * dqdci; // dwdot[H]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(117, 9, 9)] -= dqdci; // dwdot[H2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(122, 74, 74)] +=
      2 * dqdci; // dwdot[H]/d[CO2]
  } else {
    dqdc[0] = 2.5 * q_nocor + k_f;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 12 * q_nocor;
    dqdc[5] = q_nocor - k_r * 2.000000 * sc[5];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 1.9 * q_nocor;
    dqdc[9] = 3.8 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 5, 65 + k, 65 + k)] +=
        2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(156, 12, 12)] -= dqdT;     // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] += 2 * dqdT; // dwdot[H]/dT

  // reaction 5: 2 O + M <=> O2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = (sc[2] * sc[2]);
  k_f = 6165.0 * exp(-0.5 * logT);
  dlnkfdT = -0.5 * invT;
  // reverse
  phi_r = sc[1];
  Kc = refCinv * (kc_fast ? (ge[1] * inv_ge[2] * inv_ge[2])
                          : exp(-g_RT[1] + 2.000000 * g_RT[2]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[2]) + (h_RT[1]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;     // O2
  wdot[2] -= 2 * q; // O
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 13, 13)] += dqdci;      // dwdot[O2]/d[H2]
    J[jacobian_entry<Precond, Csr>(2, 26, 26)] += -2 * dqdci; // dwdot[O]/d[H2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(14, 14, 14)] += dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(15, 27, 27)] += -2 * dqdci; // dwdot[O]/d[O2]
    dqdci = +k_f * 2.000000 * sc[2];
    J[jacobian_entry<Precond, Csr>(27, 15, 15)] += dqdci;      // dwdot[O2]/d[O]
    J[jacobian_entry<Precond, Csr>(28, 28, 28)] += -2 * dqdci; // dwdot[O]/d[O]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(53, 17, 17)] += dqdci; // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(54, 30, 30)] +=
      -2 * dqdci; // dwdot[O]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(105, 21, 21)] += dqdci; // dwdot[O2]/d[CO]
    J[jacobian_entry<Precond, Csr>(106, 34, 34)] +=
      -2 * dqdci; // dwdot[O]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(118, 22, 22)] += dqdci; // dwdot[O2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(119, 35, 35)] +=
      -2 * dqdci; // dwdot[O]/d[CO2]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor - k_r;
    dqdc[2] = q_nocor + k_f * 2.000000 * sc[2];
    dqdc[3] = q_nocor;
    dqdc[4] = 12 * q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 1.9 * q_nocor;
    dqdc[9] = 3.8 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 1, 13 + k, 13 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 2, 26 + k, 26 + k)] +=
        -2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] += dqdT;      // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] += -2 * dqdT; // dwdot[O]/dT

  // reaction 6: H + O + M <=> OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[2] * sc[5];
  k_f = 4714000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[3];
  Kc = refCinv * (kc_fast ? (ge[3] * inv_ge[5] * inv_ge[2])
                          : exp(g_RT[2] - g_RT[3] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[5]) + (h_RT[3]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  wdot[5] -= q; // H
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(2, 26, 26)] -= dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(3, 39, 39)] += dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 65, 65)] -= dqdci; // dwdot[H]/d[H2]
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(29, 41, 41)] += dqdci; // dwdot[OH]/d[O]
    J[jacobian_entry<Precond, Csr>(31, 67, 67)] -= dqdci; // dwdot[H]/d[O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(41, 29, 29)] -= dqdci; // dwdot[O]/d[OH]
    J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(44, 68, 68)] -= dqdci; // dwdot[H]/d[OH]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(54, 30, 30)] -= dqdci; // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(55, 43, 43)] += dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(57, 69, 69)] -= dqdci; // dwdot[H]/d[H2O]
    dqdci = +k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(67, 31, 31)] -= dqdci; // dwdot[O]/d[H]
    J[jacobian_entry<Precond, Csr>(68, 44, 44)] += dqdci; // dwdot[OH]/d[H]
    J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(106, 34, 34)] -= dqdci; // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(107, 47, 47)] += dqdci; // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(109, 73, 73)] -= dqdci; // dwdot[H]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(119, 35, 35)] -= dqdci; // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(120, 48, 48)] += dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(122, 74, 74)] -= dqdci; // dwdot[H]/d[CO2]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor + k_f * sc[5];
    dqdc[3] = q_nocor - k_r;
    dqdc[4] = 12 * q_nocor;
    dqdc[5] = q_nocor + k_f * sc[2];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 1.9 * q_nocor;
    dqdc[9] = 3.8 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 2, 26 + k, 26 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 3, 39 + k, 39 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 5, 65 + k, 65 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT; // dwdot[H]/dT

  // reaction 7: H + OH + M <=> H2O + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[3] * sc[5];
  k_f = 38000000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[4];
  Kc = refCinv * (kc_fast ? (inv_ge[3] * inv_ge[5] * ge[4])
                          : exp(g_RT[3] - g_RT[4] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[5]) + (h_RT[4]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  wdot[5] -= q; // H
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(3, 39, 39)] -= dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(4, 52, 52)] += dqdci; // dwdot[H2O]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 65, 65)] -= dqdci; // dwdot[H]/d[H2]
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(42, 42, 42)] -= dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(43, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
    J[jacobian_entry<Precond, Csr>(44, 68, 68)] -= dqdci; // dwdot[H]/d[OH]
    dqdci = 11 * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(55, 43, 43)] -= dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(56, 56, 56)] += dqdci; // dwdot[H2O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(57, 69, 69)] -= dqdci; // dwdot[H]/d[H2O]
    dqdci = +k_f * sc[3];
    J[jacobian_entry<Precond, Csr>(68, 44, 44)] -= dqdci; // dwdot[OH]/d[H]
    J[jacobian_entry<Precond, Csr>(69, 57, 57)] += dqdci; // dwdot[H2O]/d[H]
    J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(107, 47, 47)] -= dqdci; // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(108, 60, 60)] += dqdci; // dwdot[H2O]/d[CO]
    J[jacobian_entry<Precond, Csr>(109, 73, 73)] -= dqdci; // dwdot[H]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(120, 48, 48)] -= dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(121, 61, 61)] += dqdci; // dwdot[H2O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(122, 74, 74)] -= dqdci; // dwdot[H]/d[CO2]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor + k_f * sc[5];
    dqdc[4] = 12 * q_nocor - k_r;
    dqdc[5] = q_nocor + k_f * sc[3];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 1.9 * q_nocor;
    dqdc[9] = 3.8 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 3, 39 + k, 39 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 4, 52 + k, 52 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 5, 65 + k, 65 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] -= dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT; // dwdot[H]/dT

  // reaction 25: HCO + M <=> CO + H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (1.5) * sc[0] + (5) * sc[4] + (0.9) * sc[8] + (2.8) * sc[9];
  // forward
  phi_f = sc[10];
  k_f = 474850.0 * exp(0.659 * logT - (7484.88734126064) * invT);
  dlnkfdT = 0.659 * invT + (7484.88734126064) * invT2;
  // reverse
  phi_r = sc[5] * sc[8];
  Kc = refC * (kc_fast ? (inv_ge[10] * ge[8] * ge[5])
                       : exp(-g_RT[5] - g_RT[8] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10]) + (h_RT[5] + h_RT[8]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;  // H
  wdot[8] += q;  // CO
  wdot[10] -= q; // HCO
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(5, 65, 65)] += dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(8, 104, 104)] += dqdci;  // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(10, 130, 130)] -= dqdci; // dwdot[HCO]/d[H2]
    dqdci = 5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(57, 69, 69)] += dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(60, 108, 108)] += dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(62, 134, 134)] -= dqdci; // dwdot[HCO]/d[H2O]
    dqdci = -k_r * sc[8];
    J[jacobian_entry<Precond, Csr>(70, 70, 70)] += dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(73, 109, 109)] += dqdci; // dwdot[CO]/d[H]
    J[jacobian_entry<Precond, Csr>(75, 135, 135)] -= dqdci; // dwdot[HCO]/d[H]
    dqdci = 0.9 * q_nocor - k_r * sc[5];
    J[jacobian_entry<Precond, Csr>(109, 73, 73)] += dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(112, 112, 112)] += dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(114, 138, 138)] -= dqdci; // dwdot[HCO]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(122, 74, 74)] += dqdci;   // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(125, 113, 113)] += dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(127, 139, 139)] -=
      dqdci; // dwdot[HCO]/d[CO2]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(135, 75, 75)] += dqdci;   // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(138, 114, 114)] += dqdci; // dwdot[CO]/d[HCO]
    J[jacobian_entry<Precond, Csr>(140, 140, 140)] -=
      dqdci; // dwdot[HCO]/d[HCO]
  } else {
    dqdc[0] = 2.5 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 6 * q_nocor;
    dqdc[5] = q_nocor - k_r * sc[8];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 1.9 * q_nocor - k_r * sc[5];
    dqdc[9] = 3.8 * q_nocor;
    dqdc[10] = q_nocor + k_f;
    dqdc[11] = q_nocor;
    for (int k = 0; k < 12; k++) {
      J[jacobian_entry<Precond, Csr>(13 * k + 5, 65 + k, 65 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 8, 104 + k, 99 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(13 * k + 10, 130 + k, 121 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] += dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(166, 142, 133)] -= dqdT; // dwdot[HCO]/dT

  // reaction 0: H + O2 <=> O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[5];
  k_f = 3547000000.0 * exp(-0.406 * logT - (8352.94103654601) * invT);
  dlnkfdT = -0.406 * invT + (8352.94103654601) * invT2;
  // reverse
  phi_r = sc[2] * sc[3];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[1] * inv_ge[5] * ge[2])
             : exp(g_RT[1] - g_RT[2] - g_RT[3] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[5]) + (h_RT[2] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // O2
  wdot[2] += q; // O
  wdot[3] += q; // OH
  wdot[5] -= q; // H
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(15, 27, 27)] += dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 40, 40)] += dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(18, 66, 66)] -= dqdci; // dwdot[H]/d[O2]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(27, 15, 15)] -= dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] += dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 41, 41)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 67, 67)] -= dqdci; // dwdot[H]/d[O]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(40, 16, 16)] -= dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(41, 29, 29)] += dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 68, 68)] -= dqdci; // dwdot[H]/d[OH]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(66, 18, 18)] -= dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(67, 31, 31)] += dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(68, 44, 44)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] += dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT; // dwdot[H]/dT

  // reaction 1: H2 + O <=> H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[2];
  k_f = 0.0508 * exp(2.67 * logT - (3165.25086570724) * invT);
  dlnkfdT = 2.67 * invT + (3165.25086570724) * invT2;
  // reverse
  phi_r = sc[3] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[3] * inv_ge[2] * ge[5])
             : exp(g_RT[0] + g_RT[2] - g_RT[3] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[2]) + (h_RT[3] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  wdot[5] += q; // H
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(2, 26, 26)] -= dqdci; // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 39, 39)] += dqdci; // dwdot[OH]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 65, 65)] += dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(26, 2, 2)] -= dqdci;   // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 41, 41)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 67, 67)] += dqdci; // dwdot[H]/d[O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(39, 3, 3)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(41, 29, 29)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 68, 68)] += dqdci; // dwdot[H]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(65, 5, 5)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(67, 31, 31)] -= dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(68, 44, 44)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(156, 12, 12)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] += dqdT; // dwdot[H]/dT

  // reaction 2: H2 + OH <=> H + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[3];
  k_f = 216.0 * exp(1.51 * logT - (1726.04299990077) * invT);
  dlnkfdT = 1.51 * invT + (1726.04299990077) * invT2;
  // reverse
  phi_r = sc[4] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[0] * inv_ge[3] * ge[5] * ge[4])
             : exp(g_RT[0] + g_RT[3] - g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[3]) + (h_RT[4] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  wdot[5] += q; // H
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 39, 39)] -= dqdci; // dwdot[OH]/d[H2]
  J[jacobian_entry<Precond, Csr>(4, 52, 52)] += dqdci; // dwdot[H2O]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 65, 65)] += dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(39, 3, 3)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 68, 68)] += dqdci; // dwdot[H]/d[OH]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(52, 4, 4)] -= dqdci;   // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 43, 43)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 56, 56)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 69, 69)] += dqdci; // dwdot[H]/d[H2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(65, 5, 5)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(68, 44, 44)] -= dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(69, 57, 57)] += dqdci; // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(156, 12, 12)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] -= dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] += dqdT; // dwdot[H]/dT

  // reaction 3: H2O + O <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[4];
  k_f = 2.97 * exp(2.02 * logT - (6743.14174888346) * invT);
  dlnkfdT = 2.02 * invT + (6743.14174888346) * invT2;
  // reverse
  phi_r = (sc[3] * sc[3]);
  Kc =
    (kc_fast ? (ge[3] * ge[3] * inv_ge[2] * inv_ge[4])
             : exp(g_RT[2] - 2.000000 * g_RT[3] + g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[4]) + (2.000000 * h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;     // O
  wdot[3] += 2 * q; // OH
  wdot[4] -= q;     // H2O
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci;     // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 41, 41)] += 2 * dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(30, 54, 54)] -= dqdci;     // dwdot[H2O]/d[O]
  dqdci = -k_r * 2.000000 * sc[3];
  J[jacobian_entry<Precond, Csr>(41, 29, 29)] -= dqdci;     // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 55, 55)] -= dqdci;     // dwdot[H2O]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(54, 30, 30)] -= dqdci;     // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 43, 43)] += 2 * dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 56, 56)] -= dqdci;     // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT;     // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] -= dqdT;     // dwdot[H2O]/dT

  // reaction 9: H + HO2 <=> H2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[6];
  k_f = 16600000.0 * exp(-(414.149676069484) * invT);
  dlnkfdT = (414.149676069484) * invT2;
  // reverse
  phi_r = sc[0] * sc[1];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[6] * ge[1] * inv_ge[5])
             : exp(-g_RT[0] - g_RT[1] + g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[6]) + (h_RT[0] + h_RT[1]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H2
  wdot[1] += q; // O2
  wdot[5] -= q; // H
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 13, 13)] += dqdci; // dwdot[O2]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 65, 65)] -= dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 78, 78)] -= dqdci; // dwdot[HO2]/d[H2]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(13, 1, 1)] += dqdci;   // dwdot[H2]/d[O2]
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(18, 66, 66)] -= dqdci; // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 79, 79)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(65, 5, 5)] += dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(66, 18, 18)] += dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(71, 83, 83)] -= dqdci; // dwdot[HO2]/d[H]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(78, 6, 6)] += dqdci;   // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(79, 19, 19)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(83, 71, 71)] -= dqdci; // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(156, 12, 12)] += dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] -= dqdT; // dwdot[HO2]/dT

  // reaction 10: H + HO2 <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[6];
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  dlnkfdT = (148.449762382136) * invT2;
  // reverse
  phi_r = (sc[3] * sc[3]);
  Kc =
    (kc_fast ? (ge[3] * inv_ge[6] * ge[3] * inv_ge[5])
             : exp(-2.000000 * g_RT[3] + g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[6]) + (2.000000 * h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += 2 * q; // OH
  wdot[5] -= q;     // H
  wdot[6] -= q;     // HO2
  dqdci = -k_r * 2.000000 * sc[3];
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 68, 68)] -= dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] -= dqdci;     // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(68, 44, 44)] += 2 * dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci;     // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(71, 83, 83)] -= dqdci;     // dwdot[HO2]/d[H]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(83, 71, 71)] -= dqdci;     // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] -= dqdci;     // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT;     // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] -= dqdT;     // dwdot[HO2]/dT

  // reaction 11: HO2 + O <=> O2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[6];
  k_f = 32500000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[3];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[6] * ge[1] * inv_ge[2])
             : exp(-g_RT[1] + g_RT[2] - g_RT[3] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[6]) + (h_RT[1] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[2] -= q; // O
  wdot[3] += q; // OH
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(15, 27, 27)] -= dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 40, 40)] += dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 79, 79)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(27, 15, 15)] += dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 41, 41)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(32, 80, 80)] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(40, 16, 16)] += dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(41, 29, 29)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(79, 19, 19)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(80, 32, 32)] -= dqdci; // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] += dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] -= dqdT; // dwdot[HO2]/dT

  // reaction 12: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[6];
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  dlnkfdT = (-250.100108148887) * invT2;
  // reverse
  phi_r = sc[1] * sc[4];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[1] * inv_ge[6] * ge[4])
             : exp(-g_RT[1] + g_RT[3] - g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[6]) + (h_RT[1] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[3] -= q; // OH
  wdot[4] += q; // H2O
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(16, 40, 40)] -= dqdci; // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(17, 53, 53)] += dqdci; // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 79, 79)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(40, 16, 16)] += dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(53, 17, 17)] += dqdci; // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 43, 43)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 56, 56)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(58, 82, 82)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(79, 19, 19)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(82, 58, 58)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] -= dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] -= dqdT; // dwdot[HO2]/dT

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
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] += dqdci;      // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 79, 79)] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(20, 92, 91)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(79, 19, 19)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 97, 96)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(92, 20, 20)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 85, 85)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] += dqdT;     // dwdot[H2O2]/dT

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
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] += dqdci;      // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 79, 79)] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(20, 92, 91)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(79, 19, 19)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 97, 96)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(92, 20, 20)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 85, 85)] +=
    -2 * dqdci;                                         // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] += dqdT;     // dwdot[H2O2]/dT

  // reaction 16: H + H2O2 <=> H2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[7];
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  dlnkfdT = (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[3] * sc[4];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[7] * inv_ge[5] * ge[4])
             : exp(-g_RT[3] - g_RT[4] + g_RT[5] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[7]) + (h_RT[3] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q; // OH
  wdot[4] += q; // H2O
  wdot[5] -= q; // H
  wdot[7] -= q; // H2O2
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 68, 68)] -= dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 94, 93)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(55, 43, 43)] += dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 56, 56)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 69, 69)] -= dqdci; // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 95, 94)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(68, 44, 44)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(69, 57, 57)] += dqdci; // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(72, 96, 95)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(94, 46, 46)] += dqdci;  // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdci;  // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(96, 72, 72)] -= dqdci;  // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] -= dqdci;  // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 17: H + H2O2 <=> H2 + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[7];
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  dlnkfdT = (4000.59529131519) * invT2;
  // reverse
  phi_r = sc[0] * sc[6];
  Kc =
    (kc_fast ? (ge[0] * ge[6] * inv_ge[7] * inv_ge[5])
             : exp(-g_RT[0] + g_RT[5] - g_RT[6] + g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[7]) + (h_RT[0] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H2
  wdot[5] -= q; // H
  wdot[6] += q; // HO2
  wdot[7] -= q; // H2O2
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 65, 65)] -= dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 78, 78)] += dqdci; // dwdot[HO2]/d[H2]
  J[jacobian_entry<Precond, Csr>(7, 91, 90)] -= dqdci; // dwdot[H2O2]/d[H2]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(65, 5, 5)] += dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(71, 83, 83)] += dqdci; // dwdot[HO2]/d[H]
  J[jacobian_entry<Precond, Csr>(72, 96, 95)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(78, 6, 6)] += dqdci;   // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(83, 71, 71)] -= dqdci; // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 97, 96)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(91, 7, 7)] += dqdci;    // dwdot[H2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(96, 72, 72)] -= dqdci;  // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 85, 85)] += dqdci;  // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] -= dqdci;  // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(156, 12, 12)] += dqdT;  // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 18: H2O2 + O <=> HO2 + OH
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
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(29, 41, 41)] += dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(32, 80, 80)] += dqdci; // dwdot[HO2]/d[O]
  J[jacobian_entry<Precond, Csr>(33, 93, 92)] -= dqdci; // dwdot[H2O2]/d[O]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(41, 29, 29)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] += dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 94, 93)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(80, 32, 32)] -= dqdci; // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] += dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 97, 96)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(93, 33, 33)] -= dqdci;  // dwdot[O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(94, 46, 46)] += dqdci;  // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 85, 85)] += dqdci;  // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] -= dqdci;  // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT;  // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 19: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 1000000.0;
  dlnkfdT = 0.0;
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
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] += dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 94, 93)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(55, 43, 43)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 56, 56)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(58, 82, 82)] += dqdci; // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 95, 94)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(82, 58, 58)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 97, 96)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(94, 46, 46)] -= dqdci;  // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdci;  // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 85, 85)] += dqdci;  // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] -= dqdci;  // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] -= dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 20: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
  dlnkfdT = (4809.26908164771) * invT2;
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
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(43, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] += dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(46, 94, 93)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(55, 43, 43)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 56, 56)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(58, 82, 82)] += dqdci; // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(59, 95, 94)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] -= dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(82, 58, 58)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(85, 97, 96)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(94, 46, 46)] -= dqdci;  // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(95, 59, 59)] += dqdci;  // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 85, 85)] += dqdci;  // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 98, 97)] -= dqdci;  // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] -= dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(160, 64, 64)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(163, 103, 98)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 22: CO + O2 <=> CO2 + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[8];
  k_f = 2530000.0 * exp(-(24003.5717478911) * invT);
  dlnkfdT = (24003.5717478911) * invT2;
  // reverse
  phi_r = sc[2] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[1] * inv_ge[8] * ge[9] * ge[2])
             : exp(g_RT[1] - g_RT[2] + g_RT[8] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[8]) + (h_RT[2] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // O2
  wdot[2] += q; // O
  wdot[8] -= q; // CO
  wdot[9] += q; // CO2
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(15, 27, 27)] += dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 105, 100)] -= dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(22, 118, 112)] += dqdci; // dwdot[CO2]/d[O2]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(27, 15, 15)] -= dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(34, 106, 101)] -= dqdci; // dwdot[CO]/d[O]
  J[jacobian_entry<Precond, Csr>(35, 119, 113)] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(105, 21, 21)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(106, 34, 34)] += dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(112, 112, 107)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(113, 125, 117)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(118, 22, 22)] -= dqdci;   // dwdot[O2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(119, 35, 35)] += dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(125, 113, 108)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(126, 126, 118)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(165, 129, 120)] += dqdT;  // dwdot[CO2]/dT

  // reaction 23: CO + HO2 <=> CO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[8];
  k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
  dlnkfdT = (11574.0492704716) * invT2;
  // reverse
  phi_r = sc[3] * sc[9];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[6] * inv_ge[8] * ge[9])
             : exp(-g_RT[3] + g_RT[6] + g_RT[8] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[8]) + (h_RT[3] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q; // OH
  wdot[6] -= q; // HO2
  wdot[8] -= q; // CO
  wdot[9] += q; // CO2
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(45, 81, 81)] -= dqdci;   // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(47, 107, 102)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 120, 114)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(81, 45, 45)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] -= dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(86, 110, 105)] -= dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(87, 123, 116)] += dqdci; // dwdot[CO2]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(107, 47, 47)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(110, 86, 86)] -= dqdci;   // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(112, 112, 107)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(113, 125, 117)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(120, 48, 48)] += dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(123, 87, 87)] -= dqdci;   // dwdot[HO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(125, 113, 108)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(126, 126, 118)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] -= dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(165, 129, 120)] += dqdT;  // dwdot[CO2]/dT

  // reaction 24: CO + OH <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[8];
  k_f = 0.2229 * exp(1.89 * logT - (-583.08047346502) * invT);
  dlnkfdT = 1.89 * invT + (-583.08047346502) * invT2;
  // reverse
  phi_r = sc[5] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[3] * inv_ge[8] * ge[9] * ge[5])
             : exp(g_RT[3] - g_RT[5] + g_RT[8] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[8]) + (h_RT[5] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q; // OH
  wdot[5] += q; // H
  wdot[8] -= q; // CO
  wdot[9] += q; // CO2
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(42, 42, 42)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(44, 68, 68)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(47, 107, 102)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(48, 120, 114)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(68, 44, 44)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(73, 109, 104)] -= dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(74, 122, 115)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(107, 47, 47)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(109, 73, 73)] += dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(112, 112, 107)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(113, 125, 117)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(120, 48, 48)] -= dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(122, 74, 74)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(125, 113, 108)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(126, 126, 118)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(159, 51, 51)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(165, 129, 120)] += dqdT;  // dwdot[CO2]/dT

  // reaction 26: HCO + O2 <=> CO + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[10];
  k_f = 7580000.0 * exp(-(206.320008734494) * invT);
  dlnkfdT = (206.320008734494) * invT2;
  // reverse
  phi_r = sc[6] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[10] * ge[8])
             : exp(g_RT[1] - g_RT[6] - g_RT[8] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[10]) + (h_RT[6] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[8] += q;  // CO
  wdot[10] -= q; // HCO
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(14, 14, 14)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 79, 79)] += dqdci;   // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 105, 100)] += dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 131, 122)] -= dqdci; // dwdot[HCO]/d[O2]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(79, 19, 19)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(84, 84, 84)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(86, 110, 105)] += dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(88, 136, 127)] -= dqdci; // dwdot[HCO]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(105, 21, 21)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(110, 86, 86)] += dqdci;   // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(112, 112, 107)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(114, 138, 129)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(131, 23, 23)] -= dqdci;   // dwdot[O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(136, 88, 88)] += dqdci;   // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(138, 114, 109)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(140, 140, 131)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(157, 25, 25)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(162, 90, 89)] += dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(166, 142, 133)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 27: H + HCO <=> CO + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[10];
  k_f = 72300000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[0] * sc[8];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[10] * ge[8] * inv_ge[5])
             : exp(-g_RT[0] + g_RT[5] - g_RT[8] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[10]) + (h_RT[0] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[5] -= q;  // H
  wdot[8] += q;  // CO
  wdot[10] -= q; // HCO
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 65, 65)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(8, 104, 99)] += dqdci;   // dwdot[CO]/d[H2]
  J[jacobian_entry<Precond, Csr>(10, 130, 121)] -= dqdci; // dwdot[HCO]/d[H2]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(65, 5, 5)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(73, 109, 104)] += dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(75, 135, 126)] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(104, 8, 8)] += dqdci;     // dwdot[H2]/d[CO]
  J[jacobian_entry<Precond, Csr>(109, 73, 73)] -= dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(112, 112, 107)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(114, 138, 129)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(130, 10, 10)] += dqdci;   // dwdot[H2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(135, 75, 75)] -= dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(138, 114, 109)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(140, 140, 131)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(156, 12, 12)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(164, 116, 111)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(166, 142, 133)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 28: HCO + O <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[10];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[10] * ge[5] * inv_ge[2] * ge[9])
             : exp(g_RT[2] - g_RT[5] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[10]) + (h_RT[5] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[5] += q;  // H
  wdot[9] += q;  // CO2
  wdot[10] -= q; // HCO
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(28, 28, 28)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(31, 67, 67)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(35, 119, 113)] += dqdci; // dwdot[CO2]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 132, 123)] -= dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(67, 31, 31)] -= dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(70, 70, 70)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(74, 122, 115)] += dqdci; // dwdot[CO2]/d[H]
  J[jacobian_entry<Precond, Csr>(75, 135, 126)] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(119, 35, 35)] -= dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(122, 74, 74)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(126, 126, 118)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(127, 139, 130)] -= dqdci; // dwdot[HCO]/d[CO2]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(132, 36, 36)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(135, 75, 75)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(139, 127, 119)] += dqdci; // dwdot[CO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(140, 140, 131)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(158, 38, 38)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(161, 77, 77)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(165, 129, 120)] += dqdT;  // dwdot[CO2]/dT
  J[jacobian_entry<Precond, Csr>(166, 142, 133)] -= dqdT;  // dwdot[HCO]/dT

  amrex::Real c_R[12], dcRdT[12], e_RT[12];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 12; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 12; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[12];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[25];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[38];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[51];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[64];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[77];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[89];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[98];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[111];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[120];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[133];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[135];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[12];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[25];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[38];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[51];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[64];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[77];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[90];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[103];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[116];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[129];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[142];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[144];
    }
  } else {
    for (int k = 0; k < 12; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[156 + k];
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
      dehmixdc += eh_RT[1] * J[13];
      dehmixdc += eh_RT[2] * J[26];
      dehmixdc += eh_RT[3] * J[39];
      dehmixdc += eh_RT[4] * J[52];
      dehmixdc += eh_RT[5] * J[65];
      dehmixdc += eh_RT[6] * J[78];
      dehmixdc += eh_RT[7] * J[90];
      dehmixdc += eh_RT[8] * J[99];
      dehmixdc += eh_RT[10] * J[121];
      J[136] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[14];
      dehmixdc += eh_RT[2] * J[27];
      dehmixdc += eh_RT[3] * J[40];
      dehmixdc += eh_RT[4] * J[53];
      dehmixdc += eh_RT[5] * J[66];
      dehmixdc += eh_RT[6] * J[79];
      dehmixdc += eh_RT[7] * J[91];
      dehmixdc += eh_RT[8] * J[100];
      dehmixdc += eh_RT[9] * J[112];
      dehmixdc += eh_RT[10] * J[122];
      J[137] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[2] * J[28];
      dehmixdc += eh_RT[3] * J[41];
      dehmixdc += eh_RT[4] * J[54];
      dehmixdc += eh_RT[5] * J[67];
      dehmixdc += eh_RT[6] * J[80];
      dehmixdc += eh_RT[7] * J[92];
      dehmixdc += eh_RT[8] * J[101];
      dehmixdc += eh_RT[9] * J[113];
      dehmixdc += eh_RT[10] * J[123];
      J[138] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[2] * J[29];
      dehmixdc += eh_RT[3] * J[42];
      dehmixdc += eh_RT[4] * J[55];
      dehmixdc += eh_RT[5] * J[68];
      dehmixdc += eh_RT[6] * J[81];
      dehmixdc += eh_RT[7] * J[93];
      dehmixdc += eh_RT[8] * J[102];
      dehmixdc += eh_RT[9] * J[114];
      dehmixdc += eh_RT[10] * J[124];
      J[139] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[30];
      dehmixdc += eh_RT[3] * J[43];
      dehmixdc += eh_RT[4] * J[56];
      dehmixdc += eh_RT[5] * J[69];
      dehmixdc += eh_RT[6] * J[82];
      dehmixdc += eh_RT[7] * J[94];
      dehmixdc += eh_RT[8] * J[103];
      dehmixdc += eh_RT[10] * J[125];
      J[140] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[31];
      dehmixdc += eh_RT[3] * J[44];
      dehmixdc += eh_RT[4] * J[57];
      dehmixdc += eh_RT[5] * J[70];
      dehmixdc += eh_RT[6] * J[83];
      dehmixdc += eh_RT[7] * J[95];
      dehmixdc += eh_RT[8] * J[104];
      dehmixdc += eh_RT[9] * J[115];
      dehmixdc += eh_RT[10] * J[126];
      J[141] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[32];
      dehmixdc += eh_RT[3] * J[45];
      dehmixdc += eh_RT[4] * J[58];
      dehmixdc += eh_RT[5] * J[71];
      dehmixdc += eh_RT[6] * J[84];
      dehmixdc += eh_RT[7] * J[96];
      dehmixdc += eh_RT[8] * J[105];
      dehmixdc += eh_RT[9] * J[116];
      dehmixdc += eh_RT[10] * J[127];
      J[142] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[33];
      dehmixdc += eh_RT[3] * J[46];
      dehmixdc += eh_RT[4] * J[59];
      dehmixdc += eh_RT[5] * J[72];
      dehmixdc += eh_RT[6] * J[85];
      dehmixdc += eh_RT[7] * J[97];
      dehmixdc += eh_RT[8] * J[106];
      dehmixdc += eh_RT[10] * J[128];
      J[143] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[34];
      dehmixdc += eh_RT[3] * J[47];
      dehmixdc += eh_RT[4] * J[60];
      dehmixdc += eh_RT[5] * J[73];
      dehmixdc += eh_RT[6] * J[86];
      dehmixdc += eh_RT[8] * J[107];
      dehmixdc += eh_RT[9] * J[117];
      dehmixdc += eh_RT[10] * J[129];
      J[144] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[35];
      dehmixdc += eh_RT[3] * J[48];
      dehmixdc += eh_RT[4] * J[61];
      dehmixdc += eh_RT[5] * J[74];
      dehmixdc += eh_RT[6] * J[87];
      dehmixdc += eh_RT[8] * J[108];
      dehmixdc += eh_RT[9] * J[118];
      dehmixdc += eh_RT[10] * J[130];
      J[145] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[49];
      dehmixdc += eh_RT[4] * J[62];
      dehmixdc += eh_RT[5] * J[75];
      dehmixdc += eh_RT[6] * J[88];
      dehmixdc += eh_RT[8] * J[109];
      dehmixdc += eh_RT[9] * J[119];
      dehmixdc += eh_RT[10] * J[131];
      J[146] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[50];
      dehmixdc += eh_RT[4] * J[63];
      dehmixdc += eh_RT[5] * J[76];
      dehmixdc += eh_RT[8] * J[110];
      dehmixdc += eh_RT[10] * J[132];
      dehmixdc += eh_RT[11] * J[134];
      J[147] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      // dTdot/dT
      J[148] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[13];
      dehmixdc += eh_RT[2] * J[26];
      dehmixdc += eh_RT[3] * J[39];
      dehmixdc += eh_RT[4] * J[52];
      dehmixdc += eh_RT[5] * J[65];
      dehmixdc += eh_RT[6] * J[78];
      dehmixdc += eh_RT[7] * J[91];
      dehmixdc += eh_RT[8] * J[104];
      dehmixdc += eh_RT[9] * J[117];
      dehmixdc += eh_RT[10] * J[130];
      J[145] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[14];
      dehmixdc += eh_RT[2] * J[27];
      dehmixdc += eh_RT[3] * J[40];
      dehmixdc += eh_RT[4] * J[53];
      dehmixdc += eh_RT[5] * J[66];
      dehmixdc += eh_RT[6] * J[79];
      dehmixdc += eh_RT[7] * J[92];
      dehmixdc += eh_RT[8] * J[105];
      dehmixdc += eh_RT[9] * J[118];
      dehmixdc += eh_RT[10] * J[131];
      J[146] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[2] * J[28];
      dehmixdc += eh_RT[3] * J[41];
      dehmixdc += eh_RT[4] * J[54];
      dehmixdc += eh_RT[5] * J[67];
      dehmixdc += eh_RT[6] * J[80];
      dehmixdc += eh_RT[7] * J[93];
      dehmixdc += eh_RT[8] * J[106];
      dehmixdc += eh_RT[9] * J[119];
      dehmixdc += eh_RT[10] * J[132];
      J[147] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[2] * J[29];
      dehmixdc += eh_RT[3] * J[42];
      dehmixdc += eh_RT[4] * J[55];
      dehmixdc += eh_RT[5] * J[68];
      dehmixdc += eh_RT[6] * J[81];
      dehmixdc += eh_RT[7] * J[94];
      dehmixdc += eh_RT[8] * J[107];
      dehmixdc += eh_RT[9] * J[120];
      dehmixdc += eh_RT[10] * J[133];
      J[148] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[30];
      dehmixdc += eh_RT[3] * J[43];
      dehmixdc += eh_RT[4] * J[56];
      dehmixdc += eh_RT[5] * J[69];
      dehmixdc += eh_RT[6] * J[82];
      dehmixdc += eh_RT[7] * J[95];
      dehmixdc += eh_RT[8] * J[108];
      dehmixdc += eh_RT[9] * J[121];
      dehmixdc += eh_RT[10] * J[134];
      J[149] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[31];
      dehmixdc += eh_RT[3] * J[44];
      dehmixdc += eh_RT[4] * J[57];
      dehmixdc += eh_RT[5] * J[70];
      dehmixdc += eh_RT[6] * J[83];
      dehmixdc += eh_RT[7] * J[96];
      dehmixdc += eh_RT[8] * J[109];
      dehmixdc += eh_RT[9] * J[122];
      dehmixdc += eh_RT[10] * J[135];
      J[150] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[32];
      dehmixdc += eh_RT[3] * J[45];
      dehmixdc += eh_RT[4] * J[58];
      dehmixdc += eh_RT[5] * J[71];
      dehmixdc += eh_RT[6] * J[84];
      dehmixdc += eh_RT[7] * J[97];
      dehmixdc += eh_RT[8] * J[110];
      dehmixdc += eh_RT[9] * J[123];
      dehmixdc += eh_RT[10] * J[136];
      J[151] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[33];
      dehmixdc += eh_RT[3] * J[46];
      dehmixdc += eh_RT[4] * J[59];
      dehmixdc += eh_RT[5] * J[72];
      dehmixdc += eh_RT[6] * J[85];
      dehmixdc += eh_RT[7] * J[98];
      dehmixdc += eh_RT[8] * J[111];
      dehmixdc += eh_RT[9] * J[124];
      dehmixdc += eh_RT[10] * J[137];
      J[152] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[34];
      dehmixdc += eh_RT[3] * J[47];
      dehmixdc += eh_RT[4] * J[60];
      dehmixdc += eh_RT[5] * J[73];
      dehmixdc += eh_RT[6] * J[86];
      dehmixdc += eh_RT[7] * J[99];
      dehmixdc += eh_RT[8] * J[112];
      dehmixdc += eh_RT[9] * J[125];
      dehmixdc += eh_RT[10] * J[138];
      J[153] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[35];
      dehmixdc += eh_RT[3] * J[48];
      dehmixdc += eh_RT[4] * J[61];
      dehmixdc += eh_RT[5] * J[74];
      dehmixdc += eh_RT[6] * J[87];
      dehmixdc += eh_RT[7] * J[100];
      dehmixdc += eh_RT[8] * J[113];
      dehmixdc += eh_RT[9] * J[126];
      dehmixdc += eh_RT[10] * J[139];
      J[154] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[49];
      dehmixdc += eh_RT[4] * J[62];
      dehmixdc += eh_RT[5] * J[75];
      dehmixdc += eh_RT[6] * J[88];
      dehmixdc += eh_RT[7] * J[101];
      dehmixdc += eh_RT[8] * J[114];
      dehmixdc += eh_RT[9] * J[127];
      dehmixdc += eh_RT[10] * J[140];
      J[155] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[50];
      dehmixdc += eh_RT[4] * J[63];
      dehmixdc += eh_RT[5] * J[76];
      dehmixdc += eh_RT[6] * J[89];
      dehmixdc += eh_RT[7] * J[102];
      dehmixdc += eh_RT[8] * J[115];
      dehmixdc += eh_RT[9] * J[128];
      dehmixdc += eh_RT[10] * J[141];
      dehmixdc += eh_RT[11] * J[143];
      J[156] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      // dTdot/dT
      J[157] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 12; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 12; ++m) {
        dehmixdc += eh_RT[m] * J[k * 13 + m];
      }
      J[k * 13 + 12] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[168] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
constexpr int NUM_PRECOND_JAC_ENTRIES = 149;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[14] = {0,  13, 26,  39,  52,  65,  78,
                          90, 99, 112, 121, 134, 136, 149};
  constexpr int ci[149] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8, 9, 10, 11, 12, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 0,  1, 2, 3,  4,  5,  6,  7,  8,  9,  10, 11,
    12, 0,  1,  2,  3,  4,  5,  6,  7, 8, 9,  10, 11, 12, 0,  1,  2,  3,  4,
    5,  6,  7,  8,  9,  10, 11, 12, 0, 1, 2,  3,  4,  5,  6,  7,  8,  9,  10,
    11, 12, 0,  1,  2,  3,  4,  5,  6, 7, 8,  9,  10, 12, 0,  1,  2,  3,  4,
    5,  6,  7,  12, 0,  1,  2,  3,  4, 5, 6,  7,  8,  9,  10, 11, 12, 1,  2,
    3,  5,  6,  8,  9,  10, 12, 0,  1, 2, 3,  4,  5,  6,  7,  8,  9,  10, 11,
    12, 11, 12, 0,  1,  2,  3,  4,  5, 6, 7,  8,  9,  10, 11, 12};
  for (int i = 0; i < 14; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 149; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[12];

  for (int k = 0; k < 12; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 12; k++) {
    J[156 + k] *= 1.e-6;
    J[k * 13 + 12] *= 1.e6;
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
constexpr int NUM_JAC_ENTRIES = 158;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[14] = {0,  13,  26,  39,  52,  65,  78,
                          91, 104, 117, 130, 143, 145, 158};
  constexpr int ci[158] = {
    0,  1,  2,  3,  4,  5,  6, 7,  8,  9,  10, 11, 12, 0, 1,  2,  3,  4,  5,  6,
    7,  8,  9,  10, 11, 12, 0, 1,  2,  3,  4,  5,  6,  7, 8,  9,  10, 11, 12, 0,
    1,  2,  3,  4,  5,  6,  7, 8,  9,  10, 11, 12, 0,  1, 2,  3,  4,  5,  6,  7,
    8,  9,  10, 11, 12, 0,  1, 2,  3,  4,  5,  6,  7,  8, 9,  10, 11, 12, 0,  1,
    2,  3,  4,  5,  6,  7,  8, 9,  10, 11, 12, 0,  1,  2, 3,  4,  5,  6,  7,  8,
    9,  10, 11, 12, 0,  1,  2, 3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 0,  1,  2,
    3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 0,  1,  2,  3, 4,  5,  6,  7,  8,  9,
    10, 11, 12, 11, 12, 0,  1, 2,  3,  4,  5,  6,  7,  8, 9,  10, 11, 12};
  for (int i = 0; i < 14; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 158; ++i) {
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
  amrex::Real c[12];

  for (int k = 0; k < 12; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 12; k++) {
    J[156 + k] *= 1.e-6;
    J[k * 13 + 12] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 50;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 3156;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 12;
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
  EPS[2] = 8.00000000E+01;
  EPS[3] = 8.00000000E+01;
  EPS[4] = 5.72400000E+02;
  EPS[5] = 1.45000000E+02;
  EPS[6] = 1.07400000E+02;
  EPS[7] = 1.07400000E+02;
  EPS[8] = 9.81000000E+01;
  EPS[9] = 2.44000000E+02;
  EPS[10] = 4.98000000E+02;
  EPS[11] = 9.75300000E+01;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.92000000E+00;
  SIG[1] = 3.45800000E+00;
  SIG[2] = 2.75000000E+00;
  SIG[3] = 2.75000000E+00;
  SIG[4] = 2.60500000E+00;
  SIG[5] = 2.05000000E+00;
  SIG[6] = 3.45800000E+00;
  SIG[7] = 3.45800000E+00;
  SIG[8] = 3.65000000E+00;
  SIG[9] = 3.76300000E+00;
  SIG[10] = 3.59000000E+00;
  SIG[11] = 3.62100000E+00;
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
  POL[8] = 1.95000000E+00;
  POL[9] = 2.65000000E+00;
  POL[10] = 0.00000000E+00;
  POL[11] = 1.76000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 2.80000000E+02;
  ZROT[1] = 3.80000000E+00;
  ZROT[2] = 0.00000000E+00;
  ZROT[3] = 0.00000000E+00;
  ZROT[4] = 4.00000000E+00;
  ZROT[5] = 0.00000000E+00;
  ZROT[6] = 1.00000000E+00;
  ZROT[7] = 3.80000000E+00;
  ZROT[8] = 1.80000000E+00;
  ZROT[9] = 2.10000000E+00;
  ZROT[10] = 0.00000000E+00;
  ZROT[11] = 4.00000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 1;
  NLIN[1] = 1;
  NLIN[2] = 0;
  NLIN[3] = 1;
  NLIN[4] = 2;
  NLIN[5] = 0;
  NLIN[6] = 2;
  NLIN[7] = 2;
  NLIN[8] = 1;
  NLIN[9] = 1;
  NLIN[10] = 2;
  NLIN[11] = 1;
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
  COFETA[20] = -2.04335191E+01;
  COFETA[21] = 3.65432323E+00;
  COFETA[22] = -3.96630401E-01;
  COFETA[23] = 1.74218970E-02;
  COFETA[24] = -1.71329464E+01;
  COFETA[25] = 2.66837001E+00;
  COFETA[26] = -2.69879084E-01;
  COFETA[27] = 1.19874371E-02;
  COFETA[28] = -1.71179050E+01;
  COFETA[29] = 2.66837001E+00;
  COFETA[30] = -2.69879084E-01;
  COFETA[31] = 1.19874371E-02;
  COFETA[32] = -1.66554379E+01;
  COFETA[33] = 2.41275472E+00;
  COFETA[34] = -2.36590412E-01;
  COFETA[35] = 1.05422004E-02;
  COFETA[36] = -2.38575564E+01;
  COFETA[37] = 5.07472310E+00;
  COFETA[38] = -5.63400391E-01;
  COFETA[39] = 2.39279367E-02;
  COFETA[40] = -1.95158773E+01;
  COFETA[41] = 2.57529286E+00;
  COFETA[42] = -1.52695010E-01;
  COFETA[43] = 2.72072746E-03;
  COFETA[44] = -1.66091126E+01;
  COFETA[45] = 2.40153089E+00;
  COFETA[46] = -2.35164458E-01;
  COFETA[47] = 1.04818039E-02;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = 8.32084189E+00;
  COFLAM[1] = -1.23411426E-01;
  COFLAM[2] = 7.42835501E-02;
  COFLAM[3] = -1.02576815E-03;
  COFLAM[4] = -6.68527755E-01;
  COFLAM[5] = 2.35654806E+00;
  COFLAM[6] = -1.96652732E-01;
  COFLAM[7] = 8.10537220E-03;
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
  COFLAM[20] = -8.83638455E-01;
  COFLAM[21] = 3.65432323E+00;
  COFLAM[22] = -3.96630401E-01;
  COFLAM[23] = 1.74218970E-02;
  COFLAM[24] = 9.69658256E-01;
  COFLAM[25] = 1.40142922E+00;
  COFLAM[26] = -2.42219154E-02;
  COFLAM[27] = -1.01745181E-03;
  COFLAM[28] = 8.61968931E-01;
  COFLAM[29] = 1.33013818E+00;
  COFLAM[30] = 1.91712682E-02;
  COFLAM[31] = -4.59937236E-03;
  COFLAM[32] = 1.04746138E+01;
  COFLAM[33] = -2.51061032E+00;
  COFLAM[34] = 5.04132294E-01;
  COFLAM[35] = -2.54006574E-02;
  COFLAM[36] = -1.11923802E+01;
  COFLAM[37] = 5.82890610E+00;
  COFLAM[38] = -5.64451093E-01;
  COFLAM[39] = 2.03286534E-02;
  COFLAM[40] = 5.37423620E+00;
  COFLAM[41] = -1.73169418E+00;
  COFLAM[42] = 5.51905146E-01;
  COFLAM[43] = -3.33396863E-02;
  COFLAM[44] = 1.15083956E+01;
  COFLAM[45] = -2.88591606E+00;
  COFLAM[46] = 5.49479287E-01;
  COFLAM[47] = -2.71843474E-02;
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
  COFD[12] = -1.08817111E+01;
  COFD[13] = 2.26860923E+00;
  COFD[14] = -8.09985700E-02;
  COFD[15] = 3.54612755E-03;
  COFD[16] = -1.43273141E+01;
  COFD[17] = 3.17801656E+00;
  COFD[18] = -2.01568229E-01;
  COFD[19] = 8.88580743E-03;
  COFD[20] = -1.31771458E+01;
  COFD[21] = 2.89024134E+00;
  COFD[22] = -1.64297275E-01;
  COFD[23] = 7.27546966E-03;
  COFD[24] = -1.08850385E+01;
  COFD[25] = 2.26860923E+00;
  COFD[26] = -8.09985700E-02;
  COFD[27] = 3.54612755E-03;
  COFD[28] = -1.43474716E+01;
  COFD[29] = 3.17801656E+00;
  COFD[30] = -2.01568229E-01;
  COFD[31] = 8.88580743E-03;
  COFD[32] = -1.31921872E+01;
  COFD[33] = 2.89024134E+00;
  COFD[34] = -1.64297275E-01;
  COFD[35] = 7.27546966E-03;
  COFD[36] = -1.32076952E+01;
  COFD[37] = 2.89024134E+00;
  COFD[38] = -1.64297275E-01;
  COFD[39] = 7.27546966E-03;
  COFD[40] = -1.69932880E+01;
  COFD[41] = 4.56536873E+00;
  COFD[42] = -3.74755086E-01;
  COFD[43] = 1.61113959E-02;
  COFD[44] = -2.10170231E+01;
  COFD[45] = 5.50384428E+00;
  COFD[46] = -4.77353755E-01;
  COFD[47] = 1.97989312E-02;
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
  COFD[60] = -1.13693074E+01;
  COFD[61] = 2.74859310E+00;
  COFD[62] = -1.45420669E-01;
  COFD[63] = 6.43551166E-03;
  COFD[64] = -1.46273835E+01;
  COFD[65] = 3.81898453E+00;
  COFD[66] = -2.82823132E-01;
  COFD[67] = 1.23246872E-02;
  COFD[68] = -1.34330593E+01;
  COFD[69] = 3.48645367E+00;
  COFD[70] = -2.40933383E-01;
  COFD[71] = 1.05632226E-02;
  COFD[72] = -1.34348189E+01;
  COFD[73] = 3.48645367E+00;
  COFD[74] = -2.40933383E-01;
  COFD[75] = 1.05632226E-02;
  COFD[76] = -1.94369504E+01;
  COFD[77] = 5.54662990E+00;
  COFD[78] = -4.80163449E-01;
  COFD[79] = 1.98117670E-02;
  COFD[80] = -1.48105771E+01;
  COFD[81] = 4.22717376E+00;
  COFD[82] = -3.34321453E-01;
  COFD[83] = 1.44958512E-02;
  COFD[84] = -1.17592571E+01;
  COFD[85] = 2.50878138E+00;
  COFD[86] = -1.13680555E-01;
  COFD[87] = 5.03184823E-03;
  COFD[88] = -1.55606272E+01;
  COFD[89] = 3.47737076E+00;
  COFD[90] = -2.39733314E-01;
  COFD[91] = 1.05102929E-02;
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
  COFD[104] = -1.46278501E+01;
  COFD[105] = 3.81898453E+00;
  COFD[106] = -2.82823132E-01;
  COFD[107] = 1.23246872E-02;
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
  COFD[132] = -1.46282894E+01;
  COFD[133] = 3.81898453E+00;
  COFD[134] = -2.82823132E-01;
  COFD[135] = 1.23246872E-02;
  COFD[136] = -1.55759055E+01;
  COFD[137] = 3.47737076E+00;
  COFD[138] = -2.39733314E-01;
  COFD[139] = 1.05102929E-02;
  COFD[140] = -1.55834828E+01;
  COFD[141] = 3.47737076E+00;
  COFD[142] = -2.39733314E-01;
  COFD[143] = 1.05102929E-02;
  COFD[144] = -1.15390117E+01;
  COFD[145] = 2.39766432E+00;
  COFD[146] = -9.82793103E-02;
  COFD[147] = 4.32017385E-03;
  COFD[148] = -1.52655779E+01;
  COFD[149] = 3.36052328E+00;
  COFD[150] = -2.24561609E-01;
  COFD[151] = 9.85226394E-03;
  COFD[152] = -1.40404440E+01;
  COFD[153] = 3.05140842E+00;
  COFD[154] = -1.84733119E-01;
  COFD[155] = 8.13948922E-03;
  COFD[156] = -1.40596703E+01;
  COFD[157] = 3.05140842E+00;
  COFD[158] = -1.84733119E-01;
  COFD[159] = 8.13948922E-03;
  COFD[160] = -2.08190297E+01;
  COFD[161] = 5.43015948E+00;
  COFD[162] = -4.69521166E-01;
  COFD[163] = 1.95260663E-02;
  COFD[164] = -1.44167015E+01;
  COFD[165] = 3.71828459E+00;
  COFD[166] = -2.70283303E-01;
  COFD[167] = 1.18033669E-02;
  COFD[168] = -1.52727568E+01;
  COFD[169] = 3.36052328E+00;
  COFD[170] = -2.24561609E-01;
  COFD[171] = 9.85226394E-03;
  COFD[172] = -1.52796056E+01;
  COFD[173] = 3.36052328E+00;
  COFD[174] = -2.24561609E-01;
  COFD[175] = 9.85226394E-03;
  COFD[176] = -1.50704901E+01;
  COFD[177] = 3.28270831E+00;
  COFD[178] = -2.14919154E-01;
  COFD[179] = 9.45426015E-03;
  COFD[180] = -1.38334846E+01;
  COFD[181] = 3.25876188E+00;
  COFD[182] = -2.12025538E-01;
  COFD[183] = 9.33788540E-03;
  COFD[184] = -1.83320058E+01;
  COFD[185] = 4.42763083E+00;
  COFD[186] = -3.57799694E-01;
  COFD[187] = 1.54119802E-02;
  COFD[188] = -1.71054606E+01;
  COFD[189] = 4.15727089E+00;
  COFD[190] = -3.26197712E-01;
  COFD[191] = 1.41845166E-02;
  COFD[192] = -1.71276808E+01;
  COFD[193] = 4.15727089E+00;
  COFD[194] = -3.26197712E-01;
  COFD[195] = 1.41845166E-02;
  COFD[196] = -2.04711744E+01;
  COFD[197] = 4.90612781E+00;
  COFD[198] = -3.64461703E-01;
  COFD[199] = 1.35314079E-02;
  COFD[200] = -1.76350845E+01;
  COFD[201] = 4.86306236E+00;
  COFD[202] = -4.11591341E-01;
  COFD[203] = 1.76374697E-02;
  COFD[204] = -1.83409264E+01;
  COFD[205] = 4.42763083E+00;
  COFD[206] = -3.57799694E-01;
  COFD[207] = 1.54119802E-02;
  COFD[208] = -1.83494661E+01;
  COFD[209] = 4.42763083E+00;
  COFD[210] = -3.57799694E-01;
  COFD[211] = 1.54119802E-02;
  COFD[212] = -1.80746607E+01;
  COFD[213] = 4.33375078E+00;
  COFD[214] = -3.46613360E-01;
  COFD[215] = 1.49664854E-02;
  COFD[216] = -2.12741450E+01;
  COFD[217] = 5.36983045E+00;
  COFD[218] = -4.66949298E-01;
  COFD[219] = 1.96230747E-02;
  COFD[220] = -1.60922262E+01;
  COFD[221] = 4.12239975E+00;
  COFD[222] = -3.21967435E-01;
  COFD[223] = 1.40137861E-02;
  COFD[224] = -2.07872947E+01;
  COFD[225] = 5.33167186E+00;
  COFD[226] = -4.64969079E-01;
  COFD[227] = 1.96541793E-02;
  COFD[228] = -1.93391909E+01;
  COFD[229] = 4.98023556E+00;
  COFD[230] = -4.24662415E-01;
  COFD[231] = 1.81182271E-02;
  COFD[232] = -1.93586681E+01;
  COFD[233] = 4.98023556E+00;
  COFD[234] = -4.24662415E-01;
  COFD[235] = 1.81182271E-02;
  COFD[236] = -1.74800050E+01;
  COFD[237] = 3.47858122E+00;
  COFD[238] = -1.45832160E-01;
  COFD[239] = 2.78394781E-03;
  COFD[240] = -1.94969431E+01;
  COFD[241] = 5.45465813E+00;
  COFD[242] = -4.72191282E-01;
  COFD[243] = 1.96222670E-02;
  COFD[244] = -2.07946100E+01;
  COFD[245] = 5.33167186E+00;
  COFD[246] = -4.64969079E-01;
  COFD[247] = 1.96541793E-02;
  COFD[248] = -2.08015909E+01;
  COFD[249] = 5.33167186E+00;
  COFD[250] = -4.64969079E-01;
  COFD[251] = 1.96541793E-02;
  COFD[252] = -2.04109531E+01;
  COFD[253] = 5.19184762E+00;
  COFD[254] = -4.48214261E-01;
  COFD[255] = 1.89828776E-02;
  COFD[256] = -2.15418618E+01;
  COFD[257] = 5.29044987E+00;
  COFD[258] = -4.30176835E-01;
  COFD[259] = 1.69893929E-02;
  COFD[260] = -1.88958739E+01;
  COFD[261] = 3.94989870E+00;
  COFD[262] = -2.16444590E-01;
  COFD[263] = 6.20106378E-03;
  COFD[264] = -1.15142749E+01;
  COFD[265] = 2.39129029E+00;
  COFD[266] = -9.74011757E-02;
  COFD[267] = 4.27981872E-03;
  COFD[268] = -1.52405047E+01;
  COFD[269] = 3.35424451E+00;
  COFD[270] = -2.23763317E-01;
  COFD[271] = 9.81839474E-03;
  COFD[272] = -1.40128425E+01;
  COFD[273] = 3.04430574E+00;
  COFD[274] = -1.83804326E-01;
  COFD[275] = 8.09903794E-03;
  COFD[276] = -1.40320699E+01;
  COFD[277] = 3.04430574E+00;
  COFD[278] = -1.83804326E-01;
  COFD[279] = 8.09903794E-03;
  COFD[280] = -2.07446991E+01;
  COFD[281] = 5.40970250E+00;
  COFD[282] = -4.67408342E-01;
  COFD[283] = 1.94554134E-02;
  COFD[284] = -1.43969980E+01;
  COFD[285] = 3.71538010E+00;
  COFD[286] = -2.69985830E-01;
  COFD[287] = 1.17938854E-02;
  COFD[288] = -1.52476841E+01;
  COFD[289] = 3.35424451E+00;
  COFD[290] = -2.23763317E-01;
  COFD[291] = 9.81839474E-03;
  COFD[292] = -1.52545334E+01;
  COFD[293] = 3.35424451E+00;
  COFD[294] = -2.23763317E-01;
  COFD[295] = 9.81839474E-03;
  COFD[296] = -1.50514837E+01;
  COFD[297] = 3.27883501E+00;
  COFD[298] = -2.14449247E-01;
  COFD[299] = 9.43528002E-03;
  COFD[300] = -1.80463808E+01;
  COFD[301] = 4.32625410E+00;
  COFD[302] = -3.45671307E-01;
  COFD[303] = 1.49267419E-02;
  COFD[304] = -2.03794511E+01;
  COFD[305] = 5.18377705E+00;
  COFD[306] = -4.47275096E-01;
  COFD[307] = 1.89465872E-02;
  COFD[308] = -1.50325607E+01;
  COFD[309] = 3.27500874E+00;
  COFD[310] = -2.13985695E-01;
  COFD[311] = 9.41658443E-03;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 0;
  KTDIF[1] = 5;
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
  COFTD[8] = 4.01590915E-01;
  COFTD[9] = 3.71667529E-05;
  COFTD[10] = -1.69595200E-08;
  COFTD[11] = 3.02492179E-12;
  COFTD[12] = 4.07726918E-01;
  COFTD[13] = 3.77346326E-05;
  COFTD[14] = -1.72186486E-08;
  COFTD[15] = 3.07114029E-12;
  COFTD[16] = 2.93840813E-02;
  COFTD[17] = 6.14740363E-04;
  COFTD[18] = -2.79219580E-07;
  COFTD[19] = 3.93773307E-11;
  COFTD[20] = -1.42938361E-01;
  COFTD[21] = -7.20339571E-05;
  COFTD[22] = 3.76490844E-08;
  COFTD[23] = -6.02045275E-12;
  COFTD[24] = 4.23566379E-01;
  COFTD[25] = 1.09816228E-04;
  COFTD[26] = -5.72472505E-08;
  COFTD[27] = 9.51641548E-12;
  COFTD[28] = 4.25108139E-01;
  COFTD[29] = 1.10215953E-04;
  COFTD[30] = -5.74556276E-08;
  COFTD[31] = 9.55105474E-12;
  COFTD[32] = 4.25669899E-01;
  COFTD[33] = 8.57080839E-05;
  COFTD[34] = -4.40938041E-08;
  COFTD[35] = 7.44327050E-12;
  COFTD[36] = 2.93003439E-01;
  COFTD[37] = 3.61965587E-04;
  COFTD[38] = -1.82569446E-07;
  COFTD[39] = 2.78232356E-11;
  COFTD[40] = 1.26617710E-01;
  COFTD[41] = 5.61850794E-04;
  COFTD[42] = -2.65987131E-07;
  COFTD[43] = 3.85485209E-11;
  COFTD[44] = 4.26375047E-01;
  COFTD[45] = 8.43531681E-05;
  COFTD[46] = -4.33421152E-08;
  COFTD[47] = 7.32435551E-12;
  COFTD[48] = 1.42938361E-01;
  COFTD[49] = 7.20339571E-05;
  COFTD[50] = -3.76490844E-08;
  COFTD[51] = 6.02045275E-12;
  COFTD[52] = 1.83297235E-01;
  COFTD[53] = 5.45489977E-04;
  COFTD[54] = -2.62927358E-07;
  COFTD[55] = 3.85957579E-11;
  COFTD[56] = 2.36553509E-01;
  COFTD[57] = 4.20793242E-04;
  COFTD[58] = -2.08228234E-07;
  COFTD[59] = 3.11985904E-11;
  COFTD[60] = 2.38333491E-01;
  COFTD[61] = 4.23959563E-04;
  COFTD[62] = -2.09795078E-07;
  COFTD[63] = 3.14333488E-11;
  COFTD[64] = -1.62004323E-01;
  COFTD[65] = 7.99240856E-04;
  COFTD[66] = -3.19961609E-07;
  COFTD[67] = 4.17818927E-11;
  COFTD[68] = 0.00000000E+00;
  COFTD[69] = 0.00000000E+00;
  COFTD[70] = 0.00000000E+00;
  COFTD[71] = 0.00000000E+00;
  COFTD[72] = 1.83650603E-01;
  COFTD[73] = 5.46541596E-04;
  COFTD[74] = -2.63434241E-07;
  COFTD[75] = 3.86701645E-11;
  COFTD[76] = 1.83983630E-01;
  COFTD[77] = 5.47532680E-04;
  COFTD[78] = -2.63911945E-07;
  COFTD[79] = 3.87402880E-11;
  COFTD[80] = 2.02900996E-01;
  COFTD[81] = 5.11489444E-04;
  COFTD[82] = -2.48569774E-07;
  COFTD[83] = 3.67121815E-11;
  COFTD[84] = -1.08255079E-02;
  COFTD[85] = 7.78686183E-04;
  COFTD[86] = -3.46573249E-07;
  COFTD[87] = 4.82597196E-11;
  COFTD[88] = -1.48536606E-01;
  COFTD[89] = 8.35893509E-04;
  COFTD[90] = -3.41519408E-07;
  COFTD[91] = 4.51536160E-11;
  COFTD[92] = 2.04261935E-01;
  COFTD[93] = 5.09601696E-04;
  COFTD[94] = -2.47782296E-07;
  COFTD[95] = 3.66104608E-11;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[12];
  amrex::Real SIG[12];
  amrex::Real wt[12];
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

  // species 5: H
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

  // species 8: CO
  // Imported from NIST
  Tci[8] = 132.850000;
  ai[8] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[8] * Tci[8] / (wt[8] * wt[8] * 34.940000);
  bi[8] = 0.08664 * Rcst * Tci[8] / (wt[8] * 34.940000);
  acentric_i[8] = 0.045000;

  // species 9: CO2
  // Imported from NIST
  Tci[9] = 304.120000;
  ai[9] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[9] * Tci[9] / (wt[9] * wt[9] * 73.740000);
  bi[9] = 0.08664 * Rcst * Tci[9] / (wt[9] * 73.740000);
  acentric_i[9] = 0.225000;

  // species 10: HCO
  Tci[10] = 1.316 * EPS[10];
  ai[10] = (5.55 * avogadro * avogadro * EPS[10] * boltzmann * 1e-24 * SIG[10] *
            SIG[10] * SIG[10]) /
           (wt[10] * wt[10]);
  bi[10] = 0.855 * avogadro * 1e-24 * SIG[10] * SIG[10] * SIG[10] / (wt[10]);
  acentric_i[10] = 0.0;

  // species 11: N2
  // Imported from NIST
  Tci[11] = 126.192000;
  ai[11] = 1e6 * 0.42748 * Rcst * Rcst * Tci[11] * Tci[11] /
           (wt[11] * wt[11] * 33.958000);
  bi[11] = 0.08664 * Rcst * Tci[11] / (wt[11] * 33.958000);
  acentric_i[11] = 0.037200;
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

  // species 5: H
  // Computed from Lennard-Jones
  sqrtOneOverTc[5] = 7.2391579785311e-02;
  sqrtAsti[5] = 5.8451221185793e+05;
  Bi[5] = 4.4006634563410e+00;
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

  // species 8: CO
  // Imported from NIST
  sqrtOneOverTc[8] = 8.6759935530451e-02;
  sqrtAsti[8] = 4.3619324712923e+04;
  Bi[8] = 9.7786303823350e-01;
  Fomega[8] = 5.5459948367500e-01;

  // species 9: CO2
  // Imported from NIST
  sqrtOneOverTc[9] = 5.7342616962522e-02;
  sqrtAsti[9] = 4.3746554457255e+04;
  Bi[9] = 6.7507625063210e-01;
  Fomega[9] = 8.2653709187500e-01;

  // species 10: HCO
  // Computed from Lennard-Jones
  sqrtOneOverTc[10] = 3.9062261583604e-02;
  sqrtAsti[10] = 8.7202351509582e+04;
  Bi[10] = 8.2098075206475e-01;
  Fomega[10] = 4.8508000000000e-01;

  // species 11: N2
  // Imported from NIST
  sqrtOneOverTc[11] = 8.9019282240563e-02;
  sqrtAsti[11] = 4.2022083887070e+04;
  Bi[11] = 9.5558005529504e-01;
  Fomega[11] = 5.4259343186608e-01;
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
