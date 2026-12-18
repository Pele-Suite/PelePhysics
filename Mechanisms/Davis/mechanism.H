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
1  H
2  C
3  N
4  Ar
5  He
*/

// Species
#define H2_ID 0
#define H_ID 1
#define AR_ID 2
#define N2_ID 3
#define HE_ID 4
#define O_ID 5
#define OH_ID 6
#define HCO_ID 7
#define HO2_ID 8
#define H2O_ID 9
#define CO_ID 10
#define O2_ID 11
#define H2O2_ID 12
#define CO2_ID 13

#define NUM_GAS_ELEMENTS 6   // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 14   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 38 // Reactions in the homogeneous phase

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
  kk = 14;
  ii = 38;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 15.999000; // O
  awt[1] = 1.008000;  // H
  awt[2] = 12.011000; // C
  awt[3] = 14.007000; // N
  awt[4] = 39.950000; // Ar
  awt[5] = 4.002602;  // He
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
  for (int id = 0; id < kd * 14; ++id) {
    ncf[id] = 0;
  }

  // H2
  ncf[0 * kd + 1] = 2; // H

  // H
  ncf[1 * kd + 1] = 1; // H

  // AR
  ncf[2 * kd + 4] = 1; // Ar

  // N2
  ncf[3 * kd + 3] = 2; // N

  // HE
  ncf[4 * kd + 5] = 1; // He

  // O
  ncf[5 * kd + 0] = 1; // O

  // OH
  ncf[6 * kd + 1] = 1; // H
  ncf[6 * kd + 0] = 1; // O

  // HCO
  ncf[7 * kd + 2] = 1; // C
  ncf[7 * kd + 1] = 1; // H
  ncf[7 * kd + 0] = 1; // O

  // HO2
  ncf[8 * kd + 1] = 1; // H
  ncf[8 * kd + 0] = 2; // O

  // H2O
  ncf[9 * kd + 1] = 2; // H
  ncf[9 * kd + 0] = 1; // O

  // CO
  ncf[10 * kd + 2] = 1; // C
  ncf[10 * kd + 0] = 1; // O

  // O2
  ncf[11 * kd + 0] = 2; // O

  // H2O2
  ncf[12 * kd + 1] = 2; // H
  ncf[12 * kd + 0] = 2; // O

  // CO2
  ncf[13 * kd + 2] = 1; // C
  ncf[13 * kd + 0] = 2; // O
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[14] = {
  4.9603174603174605e-01, // H2
  9.9206349206349209e-01, // H
  2.5031289111389236e-02, // AR
  3.5696437495537948e-02, // N2
  2.4983748071879239e-01, // HE
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  3.4461368805568958e-02, // HCO
  3.0297521662727988e-02, // HO2
  5.5509297807382736e-02, // H2O
  3.5701535166012141e-02, // CO
  3.1251953247077940e-02, // O2
  2.9399658963956014e-02, // H2O2
  2.2722624917630486e-02, // CO2
};
#endif
const amrex::Real h_global_imw[14] = {
  4.9603174603174605e-01, // H2
  9.9206349206349209e-01, // H
  2.5031289111389236e-02, // AR
  3.5696437495537948e-02, // N2
  2.4983748071879239e-01, // HE
  6.2503906494155881e-02, // O
  5.8799317927912029e-02, // OH
  3.4461368805568958e-02, // HCO
  3.0297521662727988e-02, // HO2
  5.5509297807382736e-02, // H2O
  3.5701535166012141e-02, // CO
  3.1251953247077940e-02, // O2
  2.9399658963956014e-02, // H2O2
  2.2722624917630486e-02, // CO2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[14] = {
  2.0160000000000000e+00, // H2
  1.0080000000000000e+00, // H
  3.9950000000000003e+01, // AR
  2.8013999999999999e+01, // N2
  4.0026020000000004e+00, // HE
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  2.9018000000000001e+01, // HCO
  3.3006000000000000e+01, // HO2
  1.8015000000000001e+01, // H2O
  2.8009999999999998e+01, // CO
  3.1998000000000001e+01, // O2
  3.4014000000000003e+01, // H2O2
  4.4009000000000000e+01, // CO2
};
#endif
const amrex::Real h_global_mw[14] = {
  2.0160000000000000e+00, // H2
  1.0080000000000000e+00, // H
  3.9950000000000003e+01, // AR
  2.8013999999999999e+01, // N2
  4.0026020000000004e+00, // HE
  1.5999000000000001e+01, // O
  1.7007000000000001e+01, // OH
  2.9018000000000001e+01, // HCO
  3.3006000000000000e+01, // HO2
  1.8015000000000001e+01, // H2O
  2.8009999999999998e+01, // CO
  3.1998000000000001e+01, // O2
  3.4014000000000003e+01, // H2O2
  4.4009000000000000e+01, // CO2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 4.9603174603174605e-01;  // H2
  imw_new[1] = 9.9206349206349209e-01;  // H
  imw_new[2] = 2.5031289111389236e-02;  // AR
  imw_new[3] = 3.5696437495537948e-02;  // N2
  imw_new[4] = 2.4983748071879239e-01;  // HE
  imw_new[5] = 6.2503906494155881e-02;  // O
  imw_new[6] = 5.8799317927912029e-02;  // OH
  imw_new[7] = 3.4461368805568958e-02;  // HCO
  imw_new[8] = 3.0297521662727988e-02;  // HO2
  imw_new[9] = 5.5509297807382736e-02;  // H2O
  imw_new[10] = 3.5701535166012141e-02; // CO
  imw_new[11] = 3.1251953247077940e-02; // O2
  imw_new[12] = 2.9399658963956014e-02; // H2O2
  imw_new[13] = 2.2722624917630486e-02; // CO2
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
  mw_new[1] = 1.0080000000000000e+00;  // H
  mw_new[2] = 3.9950000000000003e+01;  // AR
  mw_new[3] = 2.8013999999999999e+01;  // N2
  mw_new[4] = 4.0026020000000004e+00;  // HE
  mw_new[5] = 1.5999000000000001e+01;  // O
  mw_new[6] = 1.7007000000000001e+01;  // OH
  mw_new[7] = 2.9018000000000001e+01;  // HCO
  mw_new[8] = 3.3006000000000000e+01;  // HO2
  mw_new[9] = 1.8015000000000001e+01;  // H2O
  mw_new[10] = 2.8009999999999998e+01; // CO
  mw_new[11] = 3.1998000000000001e+01; // O2
  mw_new[12] = 3.4014000000000003e+01; // H2O2
  mw_new[13] = 4.4009000000000000e+01; // CO2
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
  // species 2: AR
  species[2] = +(+2.500000000000000e+00 - Shift);
  // species 4: HE
  species[4] = +(+2.500000000000000e+00 - Shift);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+2.344331120000000e+00 - Shift) +
      T * (7.980520749999999e-03 +
           T * (-1.947815100000000e-05 +
                T * (2.015720940000000e-08 + T * (-7.376117610000001e-12))));
    // species 1: H
    species[1] =
      +(+2.500000000000000e+00 - Shift) +
      T * (7.053328190000000e-13 +
           T * (-1.995919640000000e-15 +
                T * (2.300816320000000e-18 + T * (-9.277323320000001e-22))));
    // species 3: N2
    species[3] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240400000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))));
    // species 5: O
    species[5] =
      +(+3.168267100000000e+00 - Shift) +
      T * (-3.279318840000000e-03 +
           T * (6.643063960000000e-06 +
                T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))));
    // species 6: OH
    species[6] =
      +(+4.125305610000000e+00 - Shift) +
      T * (-3.225449390000000e-03 +
           T * (6.527646910000000e-06 +
                T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))));
    // species 7: HCO
    species[7] =
      +(+4.221185840000000e+00 - Shift) +
      T * (-3.243925320000000e-03 +
           T * (1.377994460000000e-05 +
                T * (-1.331440930000000e-08 + T * (4.337688650000000e-12))));
    // species 8: HO2
    species[8] =
      +(+4.301798010000000e+00 - Shift) +
      T * (-4.749120510000000e-03 +
           T * (2.115828910000000e-05 +
                T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))));
    // species 9: H2O
    species[9] =
      +(+4.198640560000000e+00 - Shift) +
      T * (-2.036434100000000e-03 +
           T * (6.520402110000000e-06 +
                T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))));
    // species 10: CO
    species[10] =
      +(+3.579533470000000e+00 - Shift) +
      T * (-6.103536800000000e-04 +
           T * (1.016814330000000e-06 +
                T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))));
    // species 11: O2
    species[11] =
      +(+3.782456360000000e+00 - Shift) +
      T * (-2.996734160000000e-03 +
           T * (9.847302010000000e-06 +
                T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))));
    // species 12: H2O2
    species[12] =
      +(+4.276112690000000e+00 - Shift) +
      T * (-5.428224169999999e-04 +
           T * (1.673357010000000e-05 +
                T * (-2.157708130000000e-08 + T * (8.624543630000000e-12))));
    // species 13: CO2
    species[13] =
      +(+2.356773520000000e+00 - Shift) +
      T * (8.984596770000000e-03 +
           T * (-7.123562690000000e-06 +
                T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      +(+3.337279200000000e+00 - Shift) +
      T * (-4.940247310000000e-05 +
           T * (4.994567780000000e-07 +
                T * (-1.795663940000000e-10 + T * (2.002553760000000e-14))));
    // species 1: H
    species[1] =
      +(+2.500000010000000e+00 - Shift) +
      T * (-2.308429730000000e-11 +
           T * (1.615619480000000e-14 +
                T * (-4.735152350000000e-18 + T * (4.981973570000000e-22))));
    // species 3: N2
    species[3] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487976800000000e-03 +
           T * (-5.684760000000000e-07 +
                T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))));
    // species 5: O
    species[5] =
      +(+2.569420780000000e+00 - Shift) +
      T * (-8.597411370000000e-05 +
           T * (4.194845890000000e-08 +
                T * (-1.001777990000000e-11 + T * (1.228336910000000e-15))));
    // species 6: OH
    species[6] =
      +(+2.864728860000000e+00 - Shift) +
      T * (1.056504480000000e-03 +
           T * (-2.590827580000000e-07 +
                T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))));
    // species 7: HCO
    species[7] =
      +(+2.772174380000000e+00 - Shift) +
      T * (4.956955260000000e-03 +
           T * (-2.484456130000000e-06 +
                T * (5.891617780000000e-10 + T * (-5.335087110000000e-14))));
    // species 8: HO2
    species[8] =
      +(+4.017210900000000e+00 - Shift) +
      T * (2.239820130000000e-03 +
           T * (-6.336581500000000e-07 +
                T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))));
    // species 9: H2O
    species[9] =
      +(+3.033992490000000e+00 - Shift) +
      T * (2.176918040000000e-03 +
           T * (-1.640725180000000e-07 +
                T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))));
    // species 10: CO
    species[10] =
      +(+2.715185610000000e+00 - Shift) +
      T * (2.062527430000000e-03 +
           T * (-9.988257710000001e-07 +
                T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))));
    // species 11: O2
    species[11] =
      +(+3.282537840000000e+00 - Shift) +
      T * (1.483087540000000e-03 +
           T * (-7.579666690000000e-07 +
                T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))));
    // species 12: H2O2
    species[12] =
      +(+4.165002850000000e+00 - Shift) +
      T * (4.908316940000000e-03 +
           T * (-1.901392250000000e-06 +
                T * (3.711859860000000e-10 + T * (-2.879083050000000e-14))));
    // species 13: CO2
    species[13] =
      +(+3.857460290000000e+00 - Shift) +
      T * (4.414370260000000e-03 +
           T * (-2.214814040000000e-06 +
                T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))));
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
  // species 2: AR
  species[2] = -7.453750000000000e+02 * invT +
               (-1.866000000000000e+00 - Shift) - 2.500000000000000e+00 * logT;
  // species 4: HE
  species[4] = -7.453750000000000e+02 * invT +
               (+1.571276026000000e+00 - Shift) - 2.500000000000000e+00 * logT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      -9.179351730000000e+02 * invT + (+1.661320882000000e+00 - Shift) -
      2.344331120000000e+00 * logT +
      T * (-3.990260375000000e-03 +
           T * (3.246358500000000e-06 +
                T * (-1.679767450000000e-09 + T * (3.688058805000000e-13))));
    // species 1: H
    species[1] =
      +2.547365990000000e+04 * invT + (+2.946682853000000e+00 - Shift) -
      2.500000000000000e+00 * logT +
      T * (-3.526664095000000e-13 +
           T * (3.326532733333333e-16 +
                T * (-1.917346933333333e-19 + T * (4.638661660000000e-23))));
    // species 3: N2
    species[3] =
      -1.020899900000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041202000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427000000000e-13))));
    // species 5: O
    species[5] =
      +2.912225920000000e+04 * invT + (+1.116333640000000e+00 - Shift) -
      3.168267100000000e+00 * logT +
      T * (1.639659420000000e-03 +
           T * (-1.107177326666667e-06 +
                T * (5.106721866666666e-10 + T * (-1.056329855000000e-13))));
    // species 6: OH
    species[6] =
      +3.381538120000000e+03 * invT + (+4.815738570000000e+00 - Shift) -
      4.125305610000000e+00 * logT +
      T * (1.612724695000000e-03 +
           T * (-1.087941151666667e-06 +
                T * (4.832113691666666e-10 + T * (-1.031186895000000e-13))));
    // species 7: HCO
    species[7] =
      +3.839564960000000e+03 * invT + (+8.268134100000002e-01 - Shift) -
      4.221185840000000e+00 * logT +
      T * (1.621962660000000e-03 +
           T * (-2.296657433333333e-06 +
                T * (1.109534108333333e-09 + T * (-2.168844325000000e-13))));
    // species 8: HO2
    species[8] =
      +2.948080400000000e+02 * invT + (+5.851355599999999e-01 - Shift) -
      4.301798010000000e+00 * logT +
      T * (2.374560255000000e-03 +
           T * (-3.526381516666666e-06 +
                T * (2.023032450000000e-09 + T * (-4.646125620000001e-13))));
    // species 9: H2O
    species[9] =
      -3.029372670000000e+04 * invT + (+5.047672768000000e+00 - Shift) -
      4.198640560000000e+00 * logT +
      T * (1.018217050000000e-03 +
           T * (-1.086733685000000e-06 +
                T * (4.573308850000000e-10 + T * (-8.859890850000000e-14))));
    // species 10: CO
    species[10] =
      -1.434408600000000e+04 * invT + (+7.112418999999992e-02 - Shift) -
      3.579533470000000e+00 * logT +
      T * (3.051768400000000e-04 +
           T * (-1.694690550000000e-07 +
                T * (-7.558382366666667e-11 + T * (4.522122495000000e-14))));
    // species 11: O2
    species[11] =
      -1.063943560000000e+03 * invT + (+1.247806300000001e-01 - Shift) -
      3.782456360000000e+00 * logT +
      T * (1.498367080000000e-03 +
           T * (-1.641217001666667e-06 +
                T * (8.067745908333334e-10 + T * (-1.621864185000000e-13))));
    // species 12: H2O2
    species[12] =
      -1.770258210000000e+04 * invT + (+8.410619499999998e-01 - Shift) -
      4.276112690000000e+00 * logT +
      T * (2.714112085000000e-04 +
           T * (-2.788928350000000e-06 +
                T * (1.798090108333333e-09 + T * (-4.312271815000000e-13))));
    // species 13: CO2
    species[13] =
      -4.837196970000000e+04 * invT + (-7.544278700000000e+00 - Shift) -
      2.356773520000000e+00 * logT +
      T * (-4.492298385000000e-03 +
           T * (1.187260448333333e-06 +
                T * (-2.049325183333333e-10 + T * (7.184977399999999e-15))));
  } else {
    // species 0: H2
    species[0] =
      -9.501589220000000e+02 * invT + (+6.542302510000000e+00 - Shift) -
      3.337279200000000e+00 * logT +
      T * (2.470123655000000e-05 +
           T * (-8.324279633333333e-08 +
                T * (1.496386616666667e-11 + T * (-1.001276880000000e-15))));
    // species 1: H
    species[1] =
      +2.547365990000000e+04 * invT + (+2.946682924000000e+00 - Shift) -
      2.500000010000000e+00 * logT +
      T * (1.154214865000000e-11 +
           T * (-2.692699133333334e-15 +
                T * (3.945960291666667e-19 + T * (-2.490986785000000e-23))));
    // species 3: N2
    species[3] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439884000000000e-04 +
           T * (9.474600000000001e-08 +
                T * (-8.414198333333333e-12 + T * (3.376675500000000e-16))));
    // species 5: O
    species[5] =
      +2.921757910000000e+04 * invT + (-2.214917859999999e+00 - Shift) -
      2.569420780000000e+00 * logT +
      T * (4.298705685000000e-05 +
           T * (-6.991409816666667e-09 +
                T * (8.348149916666666e-13 + T * (-6.141684549999999e-17))));
    // species 6: OH
    species[6] =
      +3.718857740000000e+03 * invT + (-2.836911870000000e+00 - Shift) -
      2.864728860000000e+00 * logT +
      T * (-5.282522400000000e-04 +
           T * (4.318045966666667e-08 +
                T * (-2.543488950000000e-12 + T * (6.659793800000000e-17))));
    // species 7: HCO
    species[7] =
      +4.011918150000000e+03 * invT + (-7.026170540000000e+00 - Shift) -
      2.772174380000000e+00 * logT +
      T * (-2.478477630000000e-03 +
           T * (4.140760216666667e-07 +
                T * (-4.909681483333334e-11 + T * (2.667543555000000e-15))));
    // species 8: HO2
    species[8] =
      +1.118567130000000e+02 * invT + (+2.321087500000001e-01 - Shift) -
      4.017210900000000e+00 * logT +
      T * (-1.119910065000000e-03 +
           T * (1.056096916666667e-07 +
                T * (-9.520530833333334e-12 + T * (5.395426750000000e-16))));
    // species 9: H2O
    species[9] =
      -3.000429710000000e+04 * invT + (-1.932777610000000e+00 - Shift) -
      3.033992490000000e+00 * logT +
      T * (-1.088459020000000e-03 +
           T * (2.734541966666666e-08 +
                T * (8.086832250000000e-12 + T * (-8.410049600000000e-16))));
    // species 10: CO
    species[10] =
      -1.415187240000000e+04 * invT + (-5.103502110000000e+00 - Shift) -
      2.715185610000000e+00 * logT +
      T * (-1.031263715000000e-03 +
           T * (1.664709618333334e-07 +
                T * (-1.917108400000000e-11 + T * (1.018238580000000e-15))));
    // species 11: O2
    species[11] =
      -1.088457720000000e+03 * invT + (-2.170693450000000e+00 - Shift) -
      3.282537840000000e+00 * logT +
      T * (-7.415437700000000e-04 +
           T * (1.263277781666667e-07 +
                T * (-1.745587958333333e-11 + T * (1.083588970000000e-15))));
    // species 12: H2O2
    species[12] =
      -1.786178770000000e+04 * invT + (+1.248846229999999e+00 - Shift) -
      4.165002850000000e+00 * logT +
      T * (-2.454158470000000e-03 +
           T * (3.168987083333333e-07 +
                T * (-3.093216550000000e-11 + T * (1.439541525000000e-15))));
    // species 13: CO2
    species[13] =
      -4.875916600000000e+04 * invT + (+1.585822230000000e+00 - Shift) -
      3.857460290000000e+00 * logT +
      T * (-2.207185130000000e-03 +
           T * (3.691356733333334e-07 +
                T * (-4.362418233333334e-11 + T * (2.360420820000000e-15))));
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
  // species 2: AR
  species[2] = +(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT;
  // species 4: HE
  species[4] = +(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+2.344331120000000e+00 - Shift) - 9.179351730000000e+02 * invT +
      T * (3.990260375000000e-03 +
           T * (-6.492717000000000e-06 +
                T * (5.039302350000000e-09 + T * (-1.475223522000000e-12))));
    // species 1: H
    species[1] =
      +(+2.500000000000000e+00 - Shift) + 2.547365990000000e+04 * invT +
      T * (3.526664095000000e-13 +
           T * (-6.653065466666667e-16 +
                T * (5.752040800000000e-19 + T * (-1.855464664000000e-22))));
    // species 3: N2
    species[3] =
      +(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
      T * (7.041202000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))));
    // species 5: O
    species[5] =
      +(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
      T * (-1.639659420000000e-03 +
           T * (2.214354653333333e-06 +
                T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))));
    // species 6: OH
    species[6] =
      +(+4.125305610000000e+00 - Shift) + 3.381538120000000e+03 * invT +
      T * (-1.612724695000000e-03 +
           T * (2.175882303333333e-06 +
                T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))));
    // species 7: HCO
    species[7] =
      +(+4.221185840000000e+00 - Shift) + 3.839564960000000e+03 * invT +
      T * (-1.621962660000000e-03 +
           T * (4.593314866666667e-06 +
                T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))));
    // species 8: HO2
    species[8] =
      +(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
      T * (-2.374560255000000e-03 +
           T * (7.052763033333333e-06 +
                T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))));
    // species 9: H2O
    species[9] =
      +(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
      T * (-1.018217050000000e-03 +
           T * (2.173467370000000e-06 +
                T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))));
    // species 10: CO
    species[10] =
      +(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
      T * (-3.051768400000000e-04 +
           T * (3.389381100000000e-07 +
                T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))));
    // species 11: O2
    species[11] =
      +(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
      T * (-1.498367080000000e-03 +
           T * (3.282434003333333e-06 +
                T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))));
    // species 12: H2O2
    species[12] =
      +(+4.276112690000000e+00 - Shift) - 1.770258210000000e+04 * invT +
      T * (-2.714112085000000e-04 +
           T * (5.577856700000000e-06 +
                T * (-5.394270325000000e-09 + T * (1.724908726000000e-12))));
    // species 13: CO2
    species[13] =
      +(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
      T * (4.492298385000000e-03 +
           T * (-2.374520896666666e-06 +
                T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))));
  } else {
    // species 0: H2
    species[0] =
      +(+3.337279200000000e+00 - Shift) - 9.501589220000000e+02 * invT +
      T * (-2.470123655000000e-05 +
           T * (1.664855926666667e-07 +
                T * (-4.489159850000000e-11 + T * (4.005107520000000e-15))));
    // species 1: H
    species[1] =
      +(+2.500000010000000e+00 - Shift) + 2.547365990000000e+04 * invT +
      T * (-1.154214865000000e-11 +
           T * (5.385398266666667e-15 +
                T * (-1.183788087500000e-18 + T * (9.963947140000001e-23))));
    // species 3: N2
    species[3] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439884000000000e-04 +
           T * (-1.894920000000000e-07 +
                T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))));
    // species 5: O
    species[5] =
      +(+2.569420780000000e+00 - Shift) + 2.921757910000000e+04 * invT +
      T * (-4.298705685000000e-05 +
           T * (1.398281963333333e-08 +
                T * (-2.504444975000000e-12 + T * (2.456673820000000e-16))));
    // species 6: OH
    species[6] =
      +(+2.864728860000000e+00 - Shift) + 3.718857740000000e+03 * invT +
      T * (5.282522400000000e-04 +
           T * (-8.636091933333334e-08 +
                T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))));
    // species 7: HCO
    species[7] =
      +(+2.772174380000000e+00 - Shift) + 4.011918150000000e+03 * invT +
      T * (2.478477630000000e-03 +
           T * (-8.281520433333334e-07 +
                T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))));
    // species 8: HO2
    species[8] =
      +(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
      T * (1.119910065000000e-03 +
           T * (-2.112193833333333e-07 +
                T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))));
    // species 9: H2O
    species[9] =
      +(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
      T * (1.088459020000000e-03 +
           T * (-5.469083933333333e-08 +
                T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))));
    // species 10: CO
    species[10] =
      +(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
      T * (1.031263715000000e-03 +
           T * (-3.329419236666667e-07 +
                T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))));
    // species 11: O2
    species[11] =
      +(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
      T * (7.415437700000000e-04 +
           T * (-2.526555563333333e-07 +
                T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))));
    // species 12: H2O2
    species[12] =
      +(+4.165002850000000e+00 - Shift) - 1.786178770000000e+04 * invT +
      T * (2.454158470000000e-03 +
           T * (-6.337974166666666e-07 +
                T * (9.279649650000000e-11 + T * (-5.758166100000000e-15))));
    // species 13: CO2
    species[13] =
      +(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
      T * (2.207185130000000e-03 +
           T * (-7.382713466666667e-07 +
                T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))));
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
  // species 2: AR
  species[2] = +2.500000000000000e+00 * logT + 4.366000000000000e+00;
  // species 4: HE
  species[4] = +2.500000000000000e+00 * logT + 9.287239740000000e-01;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +2.344331120000000e+00 * logT + 6.830102380000000e-01 +
      T * (7.980520749999999e-03 +
           T * (-9.739075499999999e-06 +
                T * (6.719069800000000e-09 + T * (-1.844029402500000e-12))));
    // species 1: H
    species[1] =
      +2.500000000000000e+00 * logT - 4.466828530000000e-01 +
      T * (7.053328190000000e-13 +
           T * (-9.979598200000000e-16 +
                T * (7.669387733333333e-19 + T * (-2.319330830000000e-22))));
    // species 3: N2
    species[3] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240400000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112135000000000e-13))));
    // species 5: O
    species[5] =
      +3.168267100000000e+00 * logT + 2.051933460000000e+00 +
      T * (-3.279318840000000e-03 +
           T * (3.321531980000000e-06 +
                T * (-2.042688746666667e-09 + T * (5.281649275000000e-13))));
    // species 6: OH
    species[6] =
      +4.125305610000000e+00 * logT - 6.904329600000000e-01 +
      T * (-3.225449390000000e-03 +
           T * (3.263823455000000e-06 +
                T * (-1.932845476666667e-09 + T * (5.155934475000000e-13))));
    // species 7: HCO
    species[7] =
      +4.221185840000000e+00 * logT + 3.394372430000000e+00 +
      T * (-3.243925320000000e-03 +
           T * (6.889972300000000e-06 +
                T * (-4.438136433333333e-09 + T * (1.084422162500000e-12))));
    // species 8: HO2
    species[8] =
      +4.301798010000000e+00 * logT + 3.716662450000000e+00 +
      T * (-4.749120510000000e-03 +
           T * (1.057914455000000e-05 +
                T * (-8.092129800000001e-09 + T * (2.323062810000000e-12))));
    // species 9: H2O
    species[9] =
      +4.198640560000000e+00 * logT - 8.490322080000000e-01 +
      T * (-2.036434100000000e-03 +
           T * (3.260201055000000e-06 +
                T * (-1.829323540000000e-09 + T * (4.429945425000000e-13))));
    // species 10: CO
    species[10] =
      +3.579533470000000e+00 * logT + 3.508409280000000e+00 +
      T * (-6.103536800000000e-04 +
           T * (5.084071650000000e-07 +
                T * (3.023352946666667e-10 + T * (-2.261061247500000e-13))));
    // species 11: O2
    species[11] =
      +3.782456360000000e+00 * logT + 3.657675730000000e+00 +
      T * (-2.996734160000000e-03 +
           T * (4.923651005000000e-06 +
                T * (-3.227098363333333e-09 + T * (8.109320925000000e-13))));
    // species 12: H2O2
    species[12] =
      +4.276112690000000e+00 * logT + 3.435050740000000e+00 +
      T * (-5.428224169999999e-04 +
           T * (8.366785050000001e-06 +
                T * (-7.192360433333333e-09 + T * (2.156135907500000e-12))));
    // species 13: CO2
    species[13] =
      +2.356773520000000e+00 * logT + 9.901052220000000e+00 +
      T * (8.984596770000000e-03 +
           T * (-3.561781345000000e-06 +
                T * (8.197300733333333e-10 + T * (-3.592488700000000e-14))));
  } else {
    // species 0: H2
    species[0] =
      +3.337279200000000e+00 * logT - 3.205023310000000e+00 +
      T * (-4.940247310000000e-05 +
           T * (2.497283890000000e-07 +
                T * (-5.985546466666667e-11 + T * (5.006384400000000e-15))));
    // species 1: H
    species[1] =
      +2.500000010000000e+00 * logT - 4.466829140000000e-01 +
      T * (-2.308429730000000e-11 +
           T * (8.078097400000001e-15 +
                T * (-1.578384116666667e-18 + T * (1.245493392500000e-22))));
    // species 3: N2
    species[3] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487976800000000e-03 +
           T * (-2.842380000000000e-07 +
                T * (3.365679333333333e-11 + T * (-1.688337750000000e-15))));
    // species 5: O
    species[5] =
      +2.569420780000000e+00 * logT + 4.784338640000000e+00 +
      T * (-8.597411370000000e-05 +
           T * (2.097422945000000e-08 +
                T * (-3.339259966666666e-12 + T * (3.070842275000000e-16))));
    // species 6: OH
    species[6] =
      +2.864728860000000e+00 * logT + 5.701640730000000e+00 +
      T * (1.056504480000000e-03 +
           T * (-1.295413790000000e-07 +
                T * (1.017395580000000e-11 + T * (-3.329896900000000e-16))));
    // species 7: HCO
    species[7] =
      +2.772174380000000e+00 * logT + 9.798344920000000e+00 +
      T * (4.956955260000000e-03 +
           T * (-1.242228065000000e-06 +
                T * (1.963872593333333e-10 + T * (-1.333771777500000e-14))));
    // species 8: HO2
    species[8] =
      +4.017210900000000e+00 * logT + 3.785102150000000e+00 +
      T * (2.239820130000000e-03 +
           T * (-3.168290750000000e-07 +
                T * (3.808212333333334e-11 + T * (-2.697713375000000e-15))));
    // species 9: H2O
    species[9] =
      +3.033992490000000e+00 * logT + 4.966770100000000e+00 +
      T * (2.176918040000000e-03 +
           T * (-8.203625899999999e-08 +
                T * (-3.234732900000000e-11 + T * (4.205024800000000e-15))));
    // species 10: CO
    species[10] =
      +2.715185610000000e+00 * logT + 7.818687720000000e+00 +
      T * (2.062527430000000e-03 +
           T * (-4.994128855000000e-07 +
                T * (7.668433600000000e-11 + T * (-5.091192900000000e-15))));
    // species 11: O2
    species[11] =
      +3.282537840000000e+00 * logT + 5.453231290000000e+00 +
      T * (1.483087540000000e-03 +
           T * (-3.789833345000000e-07 +
                T * (6.982351833333333e-11 + T * (-5.417944850000000e-15))));
    // species 12: H2O2
    species[12] =
      +4.165002850000000e+00 * logT + 2.916156620000000e+00 +
      T * (4.908316940000000e-03 +
           T * (-9.506961250000000e-07 +
                T * (1.237286620000000e-10 + T * (-7.197707625000000e-15))));
    // species 13: CO2
    species[13] =
      +3.857460290000000e+00 * logT + 2.271638060000000e+00 +
      T * (4.414370260000000e-03 +
           T * (-1.107407020000000e-06 +
                T * (1.744967293333334e-10 + T * (-1.180210410000000e-14))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  // species 2: AR
  species[2] = 0.0;
  // species 4: HE
  species[4] = 0.0;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +7.980520749999999e-03 +
      T * (-3.895630200000000e-05 +
           T * (6.047162820000000e-08 + T * (-2.950447044000000e-11)));
    // species 1: H
    species[1] =
      +7.053328190000000e-13 +
      T * (-3.991839280000000e-15 +
           T * (6.902448959999999e-18 + T * (-3.710929328000000e-21)));
    // species 3: N2
    species[3] =
      +1.408240400000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779416000000000e-12)));
    // species 5: O
    species[5] =
      -3.279318840000000e-03 +
      T * (1.328612792000000e-05 +
           T * (-1.838419872000000e-08 + T * (8.450638840000000e-12)));
    // species 6: OH
    species[6] =
      -3.225449390000000e-03 +
      T * (1.305529382000000e-05 +
           T * (-1.739560929000000e-08 + T * (8.249495160000000e-12)));
    // species 7: HCO
    species[7] =
      -3.243925320000000e-03 +
      T * (2.755988920000000e-05 +
           T * (-3.994322790000000e-08 + T * (1.735075460000000e-11)));
    // species 8: HO2
    species[8] =
      -4.749120510000000e-03 +
      T * (4.231657820000000e-05 +
           T * (-7.282916820000000e-08 + T * (3.716900496000000e-11)));
    // species 9: H2O
    species[9] =
      -2.036434100000000e-03 +
      T * (1.304080422000000e-05 +
           T * (-1.646391186000000e-08 + T * (7.087912680000000e-12)));
    // species 10: CO
    species[10] =
      -6.103536800000000e-04 +
      T * (2.033628660000000e-06 +
           T * (2.721017652000000e-09 + T * (-3.617697996000000e-12)));
    // species 11: O2
    species[11] =
      -2.996734160000000e-03 +
      T * (1.969460402000000e-05 +
           T * (-2.904388527000000e-08 + T * (1.297491348000000e-11)));
    // species 12: H2O2
    species[12] =
      -5.428224169999999e-04 +
      T * (3.346714020000000e-05 +
           T * (-6.473124390000000e-08 + T * (3.449817452000000e-11)));
    // species 13: CO2
    species[13] =
      +8.984596770000000e-03 +
      T * (-1.424712538000000e-05 +
           T * (7.377570659999999e-09 + T * (-5.747981920000000e-13)));
  } else {
    // species 0: H2
    species[0] =
      -4.940247310000000e-05 +
      T * (9.989135559999999e-07 +
           T * (-5.386991820000000e-10 + T * (8.010215040000000e-14)));
    // species 1: H
    species[1] =
      -2.308429730000000e-11 +
      T * (3.231238960000000e-14 +
           T * (-1.420545705000000e-17 + T * (1.992789428000000e-21)));
    // species 3: N2
    species[3] =
      +1.487976800000000e-03 +
      T * (-1.136952000000000e-06 +
           T * (3.029111400000000e-10 + T * (-2.701340400000000e-14)));
    // species 5: O
    species[5] =
      -8.597411370000000e-05 +
      T * (8.389691780000000e-08 +
           T * (-3.005333970000000e-11 + T * (4.913347640000000e-15)));
    // species 6: OH
    species[6] =
      +1.056504480000000e-03 +
      T * (-5.181655160000000e-07 +
           T * (9.156560220000000e-11 + T * (-5.327835040000000e-15)));
    // species 7: HCO
    species[7] =
      +4.956955260000000e-03 +
      T * (-4.968912260000000e-06 +
           T * (1.767485334000000e-09 + T * (-2.134034844000000e-13)));
    // species 8: HO2
    species[8] =
      +2.239820130000000e-03 +
      T * (-1.267316300000000e-06 +
           T * (3.427391100000000e-10 + T * (-4.316341400000000e-14)));
    // species 9: H2O
    species[9] =
      +2.176918040000000e-03 +
      T * (-3.281450360000000e-07 +
           T * (-2.911259610000000e-10 + T * (6.728039680000000e-14)));
    // species 10: CO
    species[10] =
      +2.062527430000000e-03 +
      T * (-1.997651542000000e-06 +
           T * (6.901590240000000e-10 + T * (-8.145908640000000e-14)));
    // species 11: O2
    species[11] =
      +1.483087540000000e-03 +
      T * (-1.515933338000000e-06 +
           T * (6.284116650000000e-10 + T * (-8.668711760000000e-14)));
    // species 12: H2O2
    species[12] =
      +4.908316940000000e-03 +
      T * (-3.802784500000000e-06 +
           T * (1.113557958000000e-09 + T * (-1.151633220000000e-13)));
    // species 13: CO2
    species[13] =
      +4.414370260000000e-03 +
      T * (-4.429628080000000e-06 +
           T * (1.570470564000000e-09 + T * (-1.888336656000000e-13)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[14]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 14; ++id) {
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
  // species 2: AR
  result += y[2] * (+(+2.500000000000000e+00 - Shift)) * 0.0250312891113892;
  // species 4: HE
  result += y[4] * (+(+2.500000000000000e+00 - Shift)) * 0.2498374807187924;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.344331120000000e+00 - Shift) +
       T * (7.980520749999999e-03 +
            T * (-1.947815100000000e-05 +
                 T * (2.015720940000000e-08 + T * (-7.376117610000001e-12))))) *
      0.4960317460317460;
    // species 1: H
    result +=
      y[1] *
      (+(+2.500000000000000e+00 - Shift) +
       T * (7.053328190000000e-13 +
            T * (-1.995919640000000e-15 +
                 T * (2.300816320000000e-18 + T * (-9.277323320000001e-22))))) *
      0.9920634920634921;
    // species 3: N2
    result +=
      y[3] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
    // species 5: O
    result +=
      y[5] *
      (+(+3.168267100000000e+00 - Shift) +
       T * (-3.279318840000000e-03 +
            T * (6.643063960000000e-06 +
                 T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))))) *
      0.0625039064941559;
    // species 6: OH
    result +=
      y[6] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    // species 7: HCO
    result +=
      y[7] *
      (+(+4.221185840000000e+00 - Shift) +
       T * (-3.243925320000000e-03 +
            T * (1.377994460000000e-05 +
                 T * (-1.331440930000000e-08 + T * (4.337688650000000e-12))))) *
      0.0344613688055690;
    // species 8: HO2
    result +=
      y[8] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280;
    // species 9: H2O
    result +=
      y[9] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
    // species 10: CO
    result +=
      y[10] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 11: O2
    result +=
      y[11] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 12: H2O2
    result +=
      y[12] *
      (+(+4.276112690000000e+00 - Shift) +
       T * (-5.428224169999999e-04 +
            T * (1.673357010000000e-05 +
                 T * (-2.157708130000000e-08 + T * (8.624543630000000e-12))))) *
      0.0293996589639560;
    // species 13: CO2
    result +=
      y[13] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+3.337279200000000e+00 - Shift) +
       T * (-4.940247310000000e-05 +
            T * (4.994567780000000e-07 +
                 T * (-1.795663940000000e-10 + T * (2.002553760000000e-14))))) *
      0.4960317460317460;
    // species 1: H
    result +=
      y[1] *
      (+(+2.500000010000000e+00 - Shift) +
       T * (-2.308429730000000e-11 +
            T * (1.615619480000000e-14 +
                 T * (-4.735152350000000e-18 + T * (4.981973570000000e-22))))) *
      0.9920634920634921;
    // species 3: N2
    result +=
      y[3] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 5: O
    result +=
      y[5] *
      (+(+2.569420780000000e+00 - Shift) +
       T * (-8.597411370000000e-05 +
            T * (4.194845890000000e-08 +
                 T * (-1.001777990000000e-11 + T * (1.228336910000000e-15))))) *
      0.0625039064941559;
    // species 6: OH
    result +=
      y[6] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    // species 7: HCO
    result +=
      y[7] *
      (+(+2.772174380000000e+00 - Shift) +
       T * (4.956955260000000e-03 +
            T * (-2.484456130000000e-06 +
                 T * (5.891617780000000e-10 + T * (-5.335087110000000e-14))))) *
      0.0344613688055690;
    // species 8: HO2
    result +=
      y[8] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280;
    // species 9: H2O
    result +=
      y[9] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
    // species 10: CO
    result +=
      y[10] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 11: O2
    result +=
      y[11] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 12: H2O2
    result +=
      y[12] *
      (+(+4.165002850000000e+00 - Shift) +
       T * (4.908316940000000e-03 +
            T * (-1.901392250000000e-06 +
                 T * (3.711859860000000e-10 + T * (-2.879083050000000e-14))))) *
      0.0293996589639560;
    // species 13: CO2
    result +=
      y[13] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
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
  amrex::Real cvor[14]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 14; ++id) {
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
  amrex::Real hml[14];                       //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 14; ++id) {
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
  // species 2: AR
  result += y[2] *
            (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
            0.0250312891113892;
  // species 4: HE
  result += y[4] *
            (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
            0.2498374807187924;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.344331120000000e+00 - Shift) - 9.179351730000000e+02 * invT +
       T * (3.990260375000000e-03 +
            T * (-6.492717000000000e-06 +
                 T * (5.039302350000000e-09 + T * (-1.475223522000000e-12))))) *
      0.4960317460317460;
    // species 1: H
    result +=
      y[1] *
      (+(+2.500000000000000e+00 - Shift) + 2.547365990000000e+04 * invT +
       T * (3.526664095000000e-13 +
            T * (-6.653065466666667e-16 +
                 T * (5.752040800000000e-19 + T * (-1.855464664000000e-22))))) *
      0.9920634920634921;
    // species 3: N2
    result +=
      y[3] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    // species 5: O
    result +=
      y[5] *
      (+(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
       T * (-1.639659420000000e-03 +
            T * (2.214354653333333e-06 +
                 T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))))) *
      0.0625039064941559;
    // species 6: OH
    result +=
      y[6] *
      (+(+4.125305610000000e+00 - Shift) + 3.381538120000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120;
    // species 7: HCO
    result +=
      y[7] *
      (+(+4.221185840000000e+00 - Shift) + 3.839564960000000e+03 * invT +
       T * (-1.621962660000000e-03 +
            T * (4.593314866666667e-06 +
                 T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))))) *
      0.0344613688055690;
    // species 8: HO2
    result +=
      y[8] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280;
    // species 9: H2O
    result +=
      y[9] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    // species 10: CO
    result +=
      y[10] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    // species 11: O2
    result +=
      y[11] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    // species 12: H2O2
    result +=
      y[12] *
      (+(+4.276112690000000e+00 - Shift) - 1.770258210000000e+04 * invT +
       T * (-2.714112085000000e-04 +
            T * (5.577856700000000e-06 +
                 T * (-5.394270325000000e-09 + T * (1.724908726000000e-12))))) *
      0.0293996589639560;
    // species 13: CO2
    result +=
      y[13] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+3.337279200000000e+00 - Shift) - 9.501589220000000e+02 * invT +
       T * (-2.470123655000000e-05 +
            T * (1.664855926666667e-07 +
                 T * (-4.489159850000000e-11 + T * (4.005107520000000e-15))))) *
      0.4960317460317460;
    // species 1: H
    result +=
      y[1] *
      (+(+2.500000010000000e+00 - Shift) + 2.547365990000000e+04 * invT +
       T * (-1.154214865000000e-11 +
            T * (5.385398266666667e-15 +
                 T * (-1.183788087500000e-18 + T * (9.963947140000001e-23))))) *
      0.9920634920634921;
    // species 3: N2
    result +=
      y[3] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    // species 5: O
    result +=
      y[5] *
      (+(+2.569420780000000e+00 - Shift) + 2.921757910000000e+04 * invT +
       T * (-4.298705685000000e-05 +
            T * (1.398281963333333e-08 +
                 T * (-2.504444975000000e-12 + T * (2.456673820000000e-16))))) *
      0.0625039064941559;
    // species 6: OH
    result +=
      y[6] *
      (+(+2.864728860000000e+00 - Shift) + 3.718857740000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120;
    // species 7: HCO
    result +=
      y[7] *
      (+(+2.772174380000000e+00 - Shift) + 4.011918150000000e+03 * invT +
       T * (2.478477630000000e-03 +
            T * (-8.281520433333334e-07 +
                 T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))))) *
      0.0344613688055690;
    // species 8: HO2
    result +=
      y[8] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280;
    // species 9: H2O
    result +=
      y[9] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    // species 10: CO
    result +=
      y[10] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    // species 11: O2
    result +=
      y[11] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    // species 12: H2O2
    result +=
      y[12] *
      (+(+4.165002850000000e+00 - Shift) - 1.786178770000000e+04 * invT +
       T * (2.454158470000000e-03 +
            T * (-6.337974166666666e-07 +
                 T * (9.279649650000000e-11 + T * (-5.758166100000000e-15))))) *
      0.0293996589639560;
    // species 13: CO2
    result +=
      y[13] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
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
  amrex::Real uml[14];                       //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 14; ++id) {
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
  // species 2: AR
  result_mean +=
    y[2] * (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
    0.0250312891113892;
  result_cap += y[2] * (+(+2.500000000000000e+00 - Shift)) * 0.0250312891113892;
  // species 4: HE
  result_mean +=
    y[4] * (+(+2.500000000000000e+00 - Shift) - 7.453750000000000e+02 * invT) *
    0.2498374807187924;
  result_cap += y[4] * (+(+2.500000000000000e+00 - Shift)) * 0.2498374807187924;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    result_mean +=
      y[0] *
      (+(+2.344331120000000e+00 - Shift) - 9.179351730000000e+02 * invT +
       T * (3.990260375000000e-03 +
            T * (-6.492717000000000e-06 +
                 T * (5.039302350000000e-09 + T * (-1.475223522000000e-12))))) *
      0.4960317460317460;
    result_cap +=
      y[0] *
      (+(+2.344331120000000e+00 - Shift) +
       T * (7.980520749999999e-03 +
            T * (-1.947815100000000e-05 +
                 T * (2.015720940000000e-08 + T * (-7.376117610000001e-12))))) *
      0.4960317460317460;
    // species 1: H
    result_mean +=
      y[1] *
      (+(+2.500000000000000e+00 - Shift) + 2.547365990000000e+04 * invT +
       T * (3.526664095000000e-13 +
            T * (-6.653065466666667e-16 +
                 T * (5.752040800000000e-19 + T * (-1.855464664000000e-22))))) *
      0.9920634920634921;
    result_cap +=
      y[1] *
      (+(+2.500000000000000e+00 - Shift) +
       T * (7.053328190000000e-13 +
            T * (-1.995919640000000e-15 +
                 T * (2.300816320000000e-18 + T * (-9.277323320000001e-22))))) *
      0.9920634920634921;
    // species 3: N2
    result_mean +=
      y[3] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[3] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
    // species 5: O
    result_mean +=
      y[5] *
      (+(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
       T * (-1.639659420000000e-03 +
            T * (2.214354653333333e-06 +
                 T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))))) *
      0.0625039064941559;
    result_cap +=
      y[5] *
      (+(+3.168267100000000e+00 - Shift) +
       T * (-3.279318840000000e-03 +
            T * (6.643063960000000e-06 +
                 T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))))) *
      0.0625039064941559;
    // species 6: OH
    result_mean +=
      y[6] *
      (+(+4.125305610000000e+00 - Shift) + 3.381538120000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120;
    result_cap +=
      y[6] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    // species 7: HCO
    result_mean +=
      y[7] *
      (+(+4.221185840000000e+00 - Shift) + 3.839564960000000e+03 * invT +
       T * (-1.621962660000000e-03 +
            T * (4.593314866666667e-06 +
                 T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))))) *
      0.0344613688055690;
    result_cap +=
      y[7] *
      (+(+4.221185840000000e+00 - Shift) +
       T * (-3.243925320000000e-03 +
            T * (1.377994460000000e-05 +
                 T * (-1.331440930000000e-08 + T * (4.337688650000000e-12))))) *
      0.0344613688055690;
    // species 8: HO2
    result_mean +=
      y[8] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280;
    result_cap +=
      y[8] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280;
    // species 9: H2O
    result_mean +=
      y[9] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[9] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
    // species 10: CO
    result_mean +=
      y[10] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[10] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 11: O2
    result_mean +=
      y[11] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[11] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 12: H2O2
    result_mean +=
      y[12] *
      (+(+4.276112690000000e+00 - Shift) - 1.770258210000000e+04 * invT +
       T * (-2.714112085000000e-04 +
            T * (5.577856700000000e-06 +
                 T * (-5.394270325000000e-09 + T * (1.724908726000000e-12))))) *
      0.0293996589639560;
    result_cap +=
      y[12] *
      (+(+4.276112690000000e+00 - Shift) +
       T * (-5.428224169999999e-04 +
            T * (1.673357010000000e-05 +
                 T * (-2.157708130000000e-08 + T * (8.624543630000000e-12))))) *
      0.0293996589639560;
    // species 13: CO2
    result_mean +=
      y[13] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[13] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
  } else {
    // species 0: H2
    result_mean +=
      y[0] *
      (+(+3.337279200000000e+00 - Shift) - 9.501589220000000e+02 * invT +
       T * (-2.470123655000000e-05 +
            T * (1.664855926666667e-07 +
                 T * (-4.489159850000000e-11 + T * (4.005107520000000e-15))))) *
      0.4960317460317460;
    result_cap +=
      y[0] *
      (+(+3.337279200000000e+00 - Shift) +
       T * (-4.940247310000000e-05 +
            T * (4.994567780000000e-07 +
                 T * (-1.795663940000000e-10 + T * (2.002553760000000e-14))))) *
      0.4960317460317460;
    // species 1: H
    result_mean +=
      y[1] *
      (+(+2.500000010000000e+00 - Shift) + 2.547365990000000e+04 * invT +
       T * (-1.154214865000000e-11 +
            T * (5.385398266666667e-15 +
                 T * (-1.183788087500000e-18 + T * (9.963947140000001e-23))))) *
      0.9920634920634921;
    result_cap +=
      y[1] *
      (+(+2.500000010000000e+00 - Shift) +
       T * (-2.308429730000000e-11 +
            T * (1.615619480000000e-14 +
                 T * (-4.735152350000000e-18 + T * (4.981973570000000e-22))))) *
      0.9920634920634921;
    // species 3: N2
    result_mean +=
      y[3] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[3] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 5: O
    result_mean +=
      y[5] *
      (+(+2.569420780000000e+00 - Shift) + 2.921757910000000e+04 * invT +
       T * (-4.298705685000000e-05 +
            T * (1.398281963333333e-08 +
                 T * (-2.504444975000000e-12 + T * (2.456673820000000e-16))))) *
      0.0625039064941559;
    result_cap +=
      y[5] *
      (+(+2.569420780000000e+00 - Shift) +
       T * (-8.597411370000000e-05 +
            T * (4.194845890000000e-08 +
                 T * (-1.001777990000000e-11 + T * (1.228336910000000e-15))))) *
      0.0625039064941559;
    // species 6: OH
    result_mean +=
      y[6] *
      (+(+2.864728860000000e+00 - Shift) + 3.718857740000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120;
    result_cap +=
      y[6] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    // species 7: HCO
    result_mean +=
      y[7] *
      (+(+2.772174380000000e+00 - Shift) + 4.011918150000000e+03 * invT +
       T * (2.478477630000000e-03 +
            T * (-8.281520433333334e-07 +
                 T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))))) *
      0.0344613688055690;
    result_cap +=
      y[7] *
      (+(+2.772174380000000e+00 - Shift) +
       T * (4.956955260000000e-03 +
            T * (-2.484456130000000e-06 +
                 T * (5.891617780000000e-10 + T * (-5.335087110000000e-14))))) *
      0.0344613688055690;
    // species 8: HO2
    result_mean +=
      y[8] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280;
    result_cap +=
      y[8] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280;
    // species 9: H2O
    result_mean +=
      y[9] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    result_cap +=
      y[9] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
    // species 10: CO
    result_mean +=
      y[10] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    result_cap +=
      y[10] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 11: O2
    result_mean +=
      y[11] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    result_cap +=
      y[11] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 12: H2O2
    result_mean +=
      y[12] *
      (+(+4.165002850000000e+00 - Shift) - 1.786178770000000e+04 * invT +
       T * (2.454158470000000e-03 +
            T * (-6.337974166666666e-07 +
                 T * (9.279649650000000e-11 + T * (-5.758166100000000e-15))))) *
      0.0293996589639560;
    result_cap +=
      y[12] *
      (+(+4.165002850000000e+00 - Shift) +
       T * (4.908316940000000e-03 +
            T * (-1.901392250000000e-06 +
                 T * (3.711859860000000e-10 + T * (-2.879083050000000e-14))))) *
      0.0293996589639560;
    // species 13: CO2
    result_mean +=
      y[13] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[13] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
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
  amrex::Real sor[14]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 14; ++id) {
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
  amrex::Real sor[14]; //  temporary storage
  amrex::Real x[14];   //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 14; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (2.0160000000000000e+00 * YOW);
  x[1] = y[1] / (1.0080000000000000e+00 * YOW);
  x[2] = y[2] / (3.9950000000000003e+01 * YOW);
  x[3] = y[3] / (2.8013999999999999e+01 * YOW);
  x[4] = y[4] / (4.0026020000000004e+00 * YOW);
  x[5] = y[5] / (1.5999000000000001e+01 * YOW);
  x[6] = y[6] / (1.7007000000000001e+01 * YOW);
  x[7] = y[7] / (2.9018000000000001e+01 * YOW);
  x[8] = y[8] / (3.3006000000000000e+01 * YOW);
  x[9] = y[9] / (1.8015000000000001e+01 * YOW);
  x[10] = y[10] / (2.8009999999999998e+01 * YOW);
  x[11] = y[11] / (3.1998000000000001e+01 * YOW);
  x[12] = y[12] / (3.4014000000000003e+01 * YOW);
  x[13] = y[13] / (4.4009000000000000e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 14; i++) {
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
  XW += x[1] * 1.0080000000000000e+00;     // H
  XW += x[2] * 3.9950000000000003e+01;     // AR
  XW += x[3] * 2.8013999999999999e+01;     // N2
  XW += x[4] * 4.0026020000000004e+00;     // HE
  XW += x[5] * 1.5999000000000001e+01;     // O
  XW += x[6] * 1.7007000000000001e+01;     // OH
  XW += x[7] * 2.9018000000000001e+01;     // HCO
  XW += x[8] * 3.3006000000000000e+01;     // HO2
  XW += x[9] * 1.8015000000000001e+01;     // H2O
  XW += x[10] * 2.8009999999999998e+01;    // CO
  XW += x[11] * 3.1998000000000001e+01;    // O2
  XW += x[12] * 3.4014000000000003e+01;    // H2O2
  XW += x[13] * 4.4009000000000000e+01;    // CO2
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

  for (int i = 0; i < 14; i++) {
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
  W += c[1] * 1.0080000000000000e+00;  // H
  W += c[2] * 3.9950000000000003e+01;  // AR
  W += c[3] * 2.8013999999999999e+01;  // N2
  W += c[4] * 4.0026020000000004e+00;  // HE
  W += c[5] * 1.5999000000000001e+01;  // O
  W += c[6] * 1.7007000000000001e+01;  // OH
  W += c[7] * 2.9018000000000001e+01;  // HCO
  W += c[8] * 3.3006000000000000e+01;  // HO2
  W += c[9] * 1.8015000000000001e+01;  // H2O
  W += c[10] * 2.8009999999999998e+01; // CO
  W += c[11] * 3.1998000000000001e+01; // O2
  W += c[12] * 3.4014000000000003e+01; // H2O2
  W += c[13] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 14; ++id) {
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
  XW += x[1] * 1.0080000000000000e+00;       // H
  XW += x[2] * 3.9950000000000003e+01;       // AR
  XW += x[3] * 2.8013999999999999e+01;       // N2
  XW += x[4] * 4.0026020000000004e+00;       // HE
  XW += x[5] * 1.5999000000000001e+01;       // O
  XW += x[6] * 1.7007000000000001e+01;       // OH
  XW += x[7] * 2.9018000000000001e+01;       // HCO
  XW += x[8] * 3.3006000000000000e+01;       // HO2
  XW += x[9] * 1.8015000000000001e+01;       // H2O
  XW += x[10] * 2.8009999999999998e+01;      // CO
  XW += x[11] * 3.1998000000000001e+01;      // O2
  XW += x[12] * 3.4014000000000003e+01;      // H2O2
  XW += x[13] * 4.4009000000000000e+01;      // CO2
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

  for (int i = 0; i < 14; i++) {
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
  W += c[1] * 1.0080000000000000e+00;  // H
  W += c[2] * 3.9950000000000003e+01;  // AR
  W += c[3] * 2.8013999999999999e+01;  // N2
  W += c[4] * 4.0026020000000004e+00;  // HE
  W += c[5] * 1.5999000000000001e+01;  // O
  W += c[6] * 1.7007000000000001e+01;  // OH
  W += c[7] * 2.9018000000000001e+01;  // HCO
  W += c[8] * 3.3006000000000000e+01;  // HO2
  W += c[9] * 1.8015000000000001e+01;  // H2O
  W += c[10] * 2.8009999999999998e+01; // CO
  W += c[11] * 3.1998000000000001e+01; // O2
  W += c[12] * 3.4014000000000003e+01; // H2O2
  W += c[13] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 14; ++id) {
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

  for (int i = 0; i < 14; i++) {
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
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 3.9950000000000003e+01;  // AR
  XW += x[3] * 2.8013999999999999e+01;  // N2
  XW += x[4] * 4.0026020000000004e+00;  // HE
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.7007000000000001e+01;  // OH
  XW += x[7] * 2.9018000000000001e+01;  // HCO
  XW += x[8] * 3.3006000000000000e+01;  // HO2
  XW += x[9] * 1.8015000000000001e+01;  // H2O
  XW += x[10] * 2.8009999999999998e+01; // CO
  XW += x[11] * 3.1998000000000001e+01; // O2
  XW += x[12] * 3.4014000000000003e+01; // H2O2
  XW += x[13] * 4.4009000000000000e+01; // CO2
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
  W += c[1] * 1.0080000000000000e+00;  // H
  W += c[2] * 3.9950000000000003e+01;  // AR
  W += c[3] * 2.8013999999999999e+01;  // N2
  W += c[4] * 4.0026020000000004e+00;  // HE
  W += c[5] * 1.5999000000000001e+01;  // O
  W += c[6] * 1.7007000000000001e+01;  // OH
  W += c[7] * 2.9018000000000001e+01;  // HCO
  W += c[8] * 3.3006000000000000e+01;  // HO2
  W += c[9] * 1.8015000000000001e+01;  // H2O
  W += c[10] * 2.8009999999999998e+01; // CO
  W += c[11] * 3.1998000000000001e+01; // O2
  W += c[12] * 3.4014000000000003e+01; // H2O2
  W += c[13] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 14; ++id) {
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

  for (int i = 0; i < 14; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 14; i++) {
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
  for (int i = 0; i < 14; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 14; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 14; i++) {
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

  for (int i = 0; i < 14; i++) {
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
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 3.9950000000000003e+01;  // AR
  XW += x[3] * 2.8013999999999999e+01;  // N2
  XW += x[4] * 4.0026020000000004e+00;  // HE
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.7007000000000001e+01;  // OH
  XW += x[7] * 2.9018000000000001e+01;  // HCO
  XW += x[8] * 3.3006000000000000e+01;  // HO2
  XW += x[9] * 1.8015000000000001e+01;  // H2O
  XW += x[10] * 2.8009999999999998e+01; // CO
  XW += x[11] * 3.1998000000000001e+01; // O2
  XW += x[12] * 3.4014000000000003e+01; // H2O2
  XW += x[13] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 2.0160000000000000e+00 * XWinv;
  y[1] = x[1] * 1.0080000000000000e+00 * XWinv;
  y[2] = x[2] * 3.9950000000000003e+01 * XWinv;
  y[3] = x[3] * 2.8013999999999999e+01 * XWinv;
  y[4] = x[4] * 4.0026020000000004e+00 * XWinv;
  y[5] = x[5] * 1.5999000000000001e+01 * XWinv;
  y[6] = x[6] * 1.7007000000000001e+01 * XWinv;
  y[7] = x[7] * 2.9018000000000001e+01 * XWinv;
  y[8] = x[8] * 3.3006000000000000e+01 * XWinv;
  y[9] = x[9] * 1.8015000000000001e+01 * XWinv;
  y[10] = x[10] * 2.8009999999999998e+01 * XWinv;
  y[11] = x[11] * 3.1998000000000001e+01 * XWinv;
  y[12] = x[12] * 3.4014000000000003e+01 * XWinv;
  y[13] = x[13] * 4.4009000000000000e+01 * XWinv;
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
  for (int id = 0; id < 14; ++id) {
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
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 3.9950000000000003e+01;  // AR
  XW += x[3] * 2.8013999999999999e+01;  // N2
  XW += x[4] * 4.0026020000000004e+00;  // HE
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.7007000000000001e+01;  // OH
  XW += x[7] * 2.9018000000000001e+01;  // HCO
  XW += x[8] * 3.3006000000000000e+01;  // HO2
  XW += x[9] * 1.8015000000000001e+01;  // H2O
  XW += x[10] * 2.8009999999999998e+01; // CO
  XW += x[11] * 3.1998000000000001e+01; // O2
  XW += x[12] * 3.4014000000000003e+01; // H2O2
  XW += x[13] * 4.4009000000000000e+01; // CO2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 14; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 14; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 14; ++id) {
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
  CW += c[1] * 1.0080000000000000e+00;  // H
  CW += c[2] * 3.9950000000000003e+01;  // AR
  CW += c[3] * 2.8013999999999999e+01;  // N2
  CW += c[4] * 4.0026020000000004e+00;  // HE
  CW += c[5] * 1.5999000000000001e+01;  // O
  CW += c[6] * 1.7007000000000001e+01;  // OH
  CW += c[7] * 2.9018000000000001e+01;  // HCO
  CW += c[8] * 3.3006000000000000e+01;  // HO2
  CW += c[9] * 1.8015000000000001e+01;  // H2O
  CW += c[10] * 2.8009999999999998e+01; // CO
  CW += c[11] * 3.1998000000000001e+01; // O2
  CW += c[12] * 3.4014000000000003e+01; // H2O2
  CW += c[13] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 2.0160000000000000e+00 * CWinv;
  y[1] = c[1] * 1.0080000000000000e+00 * CWinv;
  y[2] = c[2] * 3.9950000000000003e+01 * CWinv;
  y[3] = c[3] * 2.8013999999999999e+01 * CWinv;
  y[4] = c[4] * 4.0026020000000004e+00 * CWinv;
  y[5] = c[5] * 1.5999000000000001e+01 * CWinv;
  y[6] = c[6] * 1.7007000000000001e+01 * CWinv;
  y[7] = c[7] * 2.9018000000000001e+01 * CWinv;
  y[8] = c[8] * 3.3006000000000000e+01 * CWinv;
  y[9] = c[9] * 1.8015000000000001e+01 * CWinv;
  y[10] = c[10] * 2.8009999999999998e+01 * CWinv;
  y[11] = c[11] * 3.1998000000000001e+01 * CWinv;
  y[12] = c[12] * 3.4014000000000003e+01 * CWinv;
  y[13] = c[13] * 4.4009000000000000e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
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
  for (int id = 0; id < 14; ++id) {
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
  for (int id = 0; id < 14; ++id) {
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
  for (int id = 0; id < 14; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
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
  cvms[1] *= 8.248474819596468e+07;  // H
  cvms[2] *= 2.081217176008320e+06;  // AR
  cvms[3] *= 2.967966951578939e+06;  // N2
  cvms[4] *= 2.077264394049980e+07;  // HE
  cvms[5] *= 5.196863940342046e+06;  // O
  cvms[6] *= 4.888847308845322e+06;  // OH
  cvms[7] *= 2.865277627042952e+06;  // HCO
  cvms[8] *= 2.519076112874398e+06;  // HO2
  cvms[9] *= 4.615299815794193e+06;  // H2O
  cvms[10] *= 2.968390795484913e+06; // CO
  cvms[11] *= 2.598431970171023e+06; // O2
  cvms[12] *= 2.444423654422661e+06; // H2O2
  cvms[13] *= 1.889264154639560e+06; // CO2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 4.124237409798234e+07;  // H2
  cpms[1] *= 8.248474819596468e+07;  // H
  cpms[2] *= 2.081217176008320e+06;  // AR
  cpms[3] *= 2.967966951578939e+06;  // N2
  cpms[4] *= 2.077264394049980e+07;  // HE
  cpms[5] *= 5.196863940342046e+06;  // O
  cpms[6] *= 4.888847308845322e+06;  // OH
  cpms[7] *= 2.865277627042952e+06;  // HCO
  cpms[8] *= 2.519076112874398e+06;  // HO2
  cpms[9] *= 4.615299815794193e+06;  // H2O
  cpms[10] *= 2.968390795484913e+06; // CO
  cpms[11] *= 2.598431970171023e+06; // O2
  cpms[12] *= 2.444423654422661e+06; // H2O2
  cpms[13] *= 1.889264154639560e+06; // CO2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 14; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 14; i++) {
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
  sms[1] *= 8.248474819596468e+07;  // H
  sms[2] *= 2.081217176008320e+06;  // AR
  sms[3] *= 2.967966951578939e+06;  // N2
  sms[4] *= 2.077264394049980e+07;  // HE
  sms[5] *= 5.196863940342046e+06;  // O
  sms[6] *= 4.888847308845322e+06;  // OH
  sms[7] *= 2.865277627042952e+06;  // HCO
  sms[8] *= 2.519076112874398e+06;  // HO2
  sms[9] *= 4.615299815794193e+06;  // H2O
  sms[10] *= 2.968390795484913e+06; // CO
  sms[11] *= 2.598431970171023e+06; // O2
  sms[12] *= 2.444423654422661e+06; // H2O2
  sms[13] *= 1.889264154639560e+06; // CO2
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

  // reaction 11: H + O2 (+M) <=> HO2 (+M)
  qf[0] = sc[1] * sc[11];
  qr[0] = sc[8];

  // reaction 13: 2 OH (+M) <=> H2O2 (+M)
  qf[1] = (sc[6] * sc[6]);
  qr[1] = sc[12];

  // reaction 26: CO + O (+M) <=> CO2 (+M)
  qf[2] = sc[5] * sc[10];
  qr[2] = sc[13];

  // reaction 4: 2 H + M <=> H2 + M
  qf[3] = (sc[1] * sc[1]);
  qr[3] = sc[0];

  // reaction 5: 2 H + H2 <=> H2 + H2
  qf[4] = sc[0] * (sc[1] * sc[1]);
  qr[4] = (sc[0] * sc[0]);

  // reaction 6: 2 H + H2O <=> H2 + H2O
  qf[5] = (sc[1] * sc[1]) * sc[9];
  qr[5] = sc[0] * sc[9];

  // reaction 7: 2 H + CO2 <=> H2 + CO2
  qf[6] = (sc[1] * sc[1]) * sc[13];
  qr[6] = sc[0] * sc[13];

  // reaction 8: H + OH + M <=> H2O + M
  qf[7] = sc[1] * sc[6];
  qr[7] = sc[9];

  // reaction 9: H + O + M <=> OH + M
  qf[8] = sc[1] * sc[5];
  qr[8] = sc[6];

  // reaction 10: 2 O + M <=> O2 + M
  qf[9] = (sc[5] * sc[5]);
  qr[9] = sc[11];

  // reaction 35: HCO + M <=> CO + H + M
  qf[10] = sc[7];
  qr[10] = sc[1] * sc[10];

  // reaction 36: HCO + H2O <=> CO + H + H2O
  qf[11] = sc[7] * sc[9];
  qr[11] = sc[1] * sc[9] * sc[10];

  // reaction 0: H + O2 <=> O + OH
  qf[12] = sc[1] * sc[11];
  qr[12] = sc[5] * sc[6];

  // reaction 1: H2 + O <=> H + OH
  qf[13] = sc[0] * sc[5];
  qr[13] = sc[1] * sc[6];

  // reaction 2: H2 + OH <=> H + H2O
  qf[14] = sc[0] * sc[6];
  qr[14] = sc[1] * sc[9];

  // reaction 3: 2 OH <=> H2O + O
  qf[15] = (sc[6] * sc[6]);
  qr[15] = sc[5] * sc[9];

  // reaction 12: H2 + O2 <=> H + HO2
  qf[16] = sc[0] * sc[11];
  qr[16] = sc[1] * sc[8];

  // reaction 14: H + HO2 <=> H2O + O
  qf[17] = sc[1] * sc[8];
  qr[17] = sc[5] * sc[9];

  // reaction 15: H + HO2 <=> 2 OH
  qf[18] = sc[1] * sc[8];
  qr[18] = (sc[6] * sc[6]);

  // reaction 16: HO2 + O <=> O2 + OH
  qf[19] = sc[5] * sc[8];
  qr[19] = sc[6] * sc[11];

  // reaction 17: HO2 + OH <=> H2O + O2
  qf[20] = sc[6] * sc[8];
  qr[20] = sc[9] * sc[11];

  // reaction 18: HO2 + OH <=> H2O + O2
  qf[21] = sc[6] * sc[8];
  qr[21] = sc[9] * sc[11];

  // reaction 19: 2 HO2 <=> H2O2 + O2
  qf[22] = (sc[8] * sc[8]);
  qr[22] = sc[11] * sc[12];

  // reaction 20: 2 HO2 <=> H2O2 + O2
  qf[23] = (sc[8] * sc[8]);
  qr[23] = sc[11] * sc[12];

  // reaction 21: H + H2O2 <=> H2 + HO2
  qf[24] = sc[1] * sc[12];
  qr[24] = sc[0] * sc[8];

  // reaction 22: H + H2O2 <=> H2O + OH
  qf[25] = sc[1] * sc[12];
  qr[25] = sc[6] * sc[9];

  // reaction 23: H2O2 + O <=> HO2 + OH
  qf[26] = sc[5] * sc[12];
  qr[26] = sc[6] * sc[8];

  // reaction 24: H2O2 + OH <=> H2O + HO2
  qf[27] = sc[6] * sc[12];
  qr[27] = sc[8] * sc[9];

  // reaction 25: H2O2 + OH <=> H2O + HO2
  qf[28] = sc[6] * sc[12];
  qr[28] = sc[8] * sc[9];

  // reaction 27: CO + OH <=> CO2 + H
  qf[29] = sc[6] * sc[10];
  qr[29] = sc[1] * sc[13];

  // reaction 28: CO + OH <=> CO2 + H
  qf[30] = sc[6] * sc[10];
  qr[30] = sc[1] * sc[13];

  // reaction 29: CO + O2 <=> CO2 + O
  qf[31] = sc[10] * sc[11];
  qr[31] = sc[5] * sc[13];

  // reaction 30: CO + HO2 <=> CO2 + OH
  qf[32] = sc[8] * sc[10];
  qr[32] = sc[6] * sc[13];

  // reaction 31: H + HCO <=> CO + H2
  qf[33] = sc[1] * sc[7];
  qr[33] = sc[0] * sc[10];

  // reaction 32: HCO + O <=> CO + OH
  qf[34] = sc[5] * sc[7];
  qr[34] = sc[6] * sc[10];

  // reaction 33: HCO + O <=> CO2 + H
  qf[35] = sc[5] * sc[7];
  qr[35] = sc[1] * sc[13];

  // reaction 34: HCO + OH <=> CO + H2O
  qf[36] = sc[6] * sc[7];
  qr[36] = sc[9] * sc[10];

  // reaction 37: HCO + O2 <=> CO + HO2
  qf[37] = sc[7] * sc[11];
  qr[37] = sc[8] * sc[10];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 14; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + sc[0] + (-0.3) * sc[2] + (-0.3) * sc[4] +
                          (11) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];

  // compute the Gibbs free energy
  amrex::Real g_RT[14];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[14] = {}, inv_ge[14] = {};
  if (kc_fast) {
    for (int i = 0; i < 14; ++i) {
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
  k_f = 26440000000.0 * exp((-0.6707) * logT - (8575.36407035247) * invT);
  qf[12] *= k_f;
  qr[12] *= k_f * (kc_fast ? (inv_ge[6] * ge[11] * ge[1] * inv_ge[5])
                           : exp(-(g_RT[1] - g_RT[5] - g_RT[6] + g_RT[11])));
  // reaction 1:  H2 + O <=> H + OH
  k_f = 0.04589 * exp((2.7) * logT - (3150.15427970227) * invT);
  qf[13] *= k_f;
  qr[13] *= k_f * (kc_fast ? (ge[0] * inv_ge[6] * ge[5] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[5] - g_RT[6])));
  // reaction 2:  H2 + OH <=> H + H2O
  k_f = 173.4 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[14] *= k_f;
  qr[14] *= k_f * (kc_fast ? (ge[0] * ge[6] * inv_ge[1] * inv_ge[9])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[6] - g_RT[9])));
  // reaction 3:  2 OH <=> H2O + O
  k_f = 0.03973 * exp((2.4) * logT - (-1061.7932156824) * invT);
  qf[15] *= k_f;
  qr[15] *= k_f * (kc_fast ? (ge[6] * ge[6] * inv_ge[5] * inv_ge[9])
                           : exp(-(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[9])));
  // reaction 4:  2 H + M <=> H2 + M
  k_f = 1780000.0 * (invT);
  Corr = mixture + (-1) * sc[0] + (-0.37) * sc[2] + (-0.37) * sc[4] +
         (-1) * sc[9] + (-1) * sc[13];
  qf[3] *= Corr * k_f;
  qr[3] *= Corr * k_f *
           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
           (refC);
  // reaction 5:  2 H + H2 <=> H2 + H2
  k_f = 90000.0 * exp((-0.6) * logT);
  qf[4] *= k_f;
  qr[4] *= k_f *
           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
           (refC);
  // reaction 6:  2 H + H2O <=> H2 + H2O
  k_f = 56240000.0 * exp((-1.25) * logT);
  qf[5] *= k_f;
  qr[5] *= k_f *
           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
           (refC);
  // reaction 7:  2 H + CO2 <=> H2 + CO2
  k_f = 550000000.0 * (invT * invT);
  qf[6] *= k_f;
  qr[6] *= k_f *
           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
           (refC);
  // reaction 8:  H + OH + M <=> H2O + M
  k_f = 44000000000.0 * (invT * invT);
  Corr = mixture + sc[0] + (-0.62) * sc[2] + (-0.62) * sc[4] + (5.3) * sc[9] +
         (0.75) * sc[10] + (2.6) * sc[13];
  qf[7] *= Corr * k_f;
  qr[7] *= Corr * k_f *
           (kc_fast ? (ge[6] * ge[1] * inv_ge[9])
                    : exp(-(g_RT[1] + g_RT[6] - g_RT[9]))) *
           (refC);
  // reaction 9:  H + O + M <=> OH + M
  k_f = 9428000.0 * (invT);
  Corr = tb0;
  qf[8] *= Corr * k_f;
  qr[8] *= Corr * k_f *
           (kc_fast ? (inv_ge[6] * ge[1] * ge[5])
                    : exp(-(g_RT[1] + g_RT[5] - g_RT[6]))) *
           (refC);
  // reaction 10:  2 O + M <=> O2 + M
  k_f = 120000.0 * (invT);
  Corr = mixture + (1.4) * sc[0] + (-0.17) * sc[2] + (-0.17) * sc[4] +
         (14.4) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];
  qf[9] *= Corr * k_f;
  qr[9] *= Corr * k_f *
           (kc_fast ? (inv_ge[11] * ge[5] * ge[5])
                    : exp(-(2.000000 * g_RT[5] - g_RT[11]))) *
           (refC);
  // reaction 11:  H + O2 (+M) <=> HO2 (+M)
  k_f = 5116000.0 * exp((0.44) * logT);
  Corr = mixture + (-0.25) * sc[0] + (-0.6) * sc[2] + (-0.54) * sc[4] +
         (10.89) * sc[9] + (0.0900000000000001) * sc[10] + (-0.15) * sc[11] +
         (1.18) * sc[13];
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (2.515196439742802) +
                               (-1.8399999999999999) * logT;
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
           (kc_fast ? (ge[11] * inv_ge[8] * ge[1])
                    : exp(-(g_RT[1] - g_RT[8] + g_RT[11]))) *
           (refC);
  // reaction 12:  H2 + O2 <=> H + HO2
  k_f = 0.5916 * exp((2.433) * logT - (26923.251481251) * invT);
  qf[16] *= k_f;
  qr[16] *= k_f * (kc_fast ? (ge[0] * inv_ge[8] * ge[11] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[8] + g_RT[11])));
  // reaction 13:  2 OH (+M) <=> H2O2 (+M)
  k_f = 111000000.0 * exp((-0.37) * logT);
  Corr = mixture + sc[0] + (-0.3) * sc[2] + (-0.3) * sc[4] + (5) * sc[9] +
         (0.75) * sc[10] + (2.6) * sc[13];
  {
    const amrex::Real lnPred =
      log(amrex::max(Corr, amrex::Real(1e-20))) + (-6.313980572235396) +
      (-0.21399999999999997) * logT - (-1153.88239031267) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.2654 * exp(-T * 0.0106382978723404) +
      0.7346 * exp(-T * 0.000569476082004556) + exp(-5182.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[1] *= Corr * k_f;
  qr[1] *= Corr * k_f *
           (kc_fast ? (ge[6] * ge[6] * inv_ge[12])
                    : exp(-(2.000000 * g_RT[6] - g_RT[12]))) *
           (refC);
  // reaction 14:  H + HO2 <=> H2O + O
  k_f = 3970000.0 * exp(-(337.660306977672) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f * (kc_fast ? (ge[8] * ge[1] * inv_ge[5] * inv_ge[9])
                           : exp(-(g_RT[1] - g_RT[5] + g_RT[8] - g_RT[9])));
  // reaction 15:  H + HO2 <=> 2 OH
  k_f = 74850000.0 * exp(-(148.449762382136) * invT);
  qf[18] *= k_f;
  qr[18] *= k_f * (kc_fast ? (inv_ge[6] * ge[8] * inv_ge[6] * ge[1])
                           : exp(-(g_RT[1] - 2.000000 * g_RT[6] + g_RT[8])));
  // reaction 16:  HO2 + O <=> O2 + OH
  k_f = 40000000.0;
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (inv_ge[6] * ge[8] * inv_ge[11] * ge[5])
                           : exp(-(g_RT[5] - g_RT[6] + g_RT[8] - g_RT[11])));
  // reaction 17:  HO2 + OH <=> H2O + O2
  k_f = 23750000.0 * exp(-(-251.609766749383) * invT);
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (ge[6] * inv_ge[11] * ge[8] * inv_ge[9])
                           : exp(-(g_RT[6] + g_RT[8] - g_RT[9] - g_RT[11])));
  // reaction 18:  HO2 + OH <=> H2O + O2
  k_f = 10000000000.0 * exp(-(8720.79451553361) * invT);
  qf[21] *= k_f;
  qr[21] *= k_f * (kc_fast ? (ge[6] * inv_ge[11] * ge[8] * inv_ge[9])
                           : exp(-(g_RT[6] + g_RT[8] - g_RT[9] - g_RT[11])));
  // reaction 19:  2 HO2 <=> H2O2 + O2
  k_f = 130000.0 * exp(-(-820.247839602988) * invT);
  qf[22] *= k_f;
  qr[22] *= k_f * (kc_fast ? (inv_ge[11] * ge[8] * ge[8] * inv_ge[12])
                           : exp(-(2.000000 * g_RT[8] - g_RT[11] - g_RT[12])));
  // reaction 20:  2 HO2 <=> H2O2 + O2
  k_f = 365800000.0 * exp(-(6038.63440198519) * invT);
  qf[23] *= k_f;
  qr[23] *= k_f * (kc_fast ? (inv_ge[11] * ge[8] * ge[8] * inv_ge[12])
                           : exp(-(2.000000 * g_RT[8] - g_RT[11] - g_RT[12])));
  // reaction 21:  H + H2O2 <=> H2 + HO2
  k_f = 6.05 * (T * T) * exp(-(2616.74157419358) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f * (kc_fast ? (inv_ge[0] * inv_ge[8] * ge[12] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[8] + g_RT[12])));
  // reaction 22:  H + H2O2 <=> H2O + OH
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (inv_ge[6] * ge[12] * ge[1] * inv_ge[9])
                           : exp(-(g_RT[1] - g_RT[6] - g_RT[9] + g_RT[12])));
  // reaction 23:  H2O2 + O <=> HO2 + OH
  k_f = 9.63 * (T * T) * exp(-(1997.7815479901) * invT);
  qf[26] *= k_f;
  qr[26] *= k_f * (kc_fast ? (inv_ge[6] * inv_ge[8] * ge[12] * ge[5])
                           : exp(-(g_RT[5] - g_RT[6] - g_RT[8] + g_RT[12])));
  // reaction 24:  H2O2 + OH <=> H2O + HO2
  k_f = 2000000.0 * exp(-(214.874740803973) * invT);
  qf[27] *= k_f;
  qr[27] *= k_f * (kc_fast ? (ge[6] * inv_ge[8] * ge[12] * inv_ge[9])
                           : exp(-(g_RT[6] - g_RT[8] - g_RT[9] + g_RT[12])));
  // reaction 25:  H2O2 + OH <=> H2O + HO2
  k_f = 2.67e+35 * exp((-7) * logT - (18921.0544595536) * invT);
  qf[28] *= k_f;
  qr[28] *= k_f * (kc_fast ? (ge[6] * inv_ge[8] * ge[12] * inv_ge[9])
                           : exp(-(g_RT[6] - g_RT[8] - g_RT[9] + g_RT[12])));
  // reaction 26:  CO + O (+M) <=> CO2 (+M)
  k_f = 13620.0 * exp(-(1199.67536786106) * invT);
  Corr = tb0;
  {
    const amrex::Real redP = Corr / k_f * 1173000000000.0 *
                             exp(-2.79 * logT - (2108.99306489333) * invT);
    Corr = redP / (1.0 + redP);
  }
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[10] * ge[5] * inv_ge[13])
                    : exp(-(g_RT[5] + g_RT[10] - g_RT[13]))) *
           (refC);
  // reaction 27:  CO + OH <=> CO2 + H
  k_f = 800000.0 * exp((0.14) * logT - (3699.67001028293) * invT);
  qf[29] *= k_f;
  qr[29] *= k_f * (kc_fast ? (ge[6] * ge[10] * inv_ge[13] * inv_ge[1])
                           : exp(-(-g_RT[1] + g_RT[6] + g_RT[10] - g_RT[13])));
  // reaction 28:  CO + OH <=> CO2 + H
  k_f = 87840.0 * exp((0.03) * logT - (-8.05151253598025) * invT);
  qf[30] *= k_f;
  qr[30] *= k_f * (kc_fast ? (ge[6] * ge[10] * inv_ge[13] * inv_ge[1])
                           : exp(-(-g_RT[1] + g_RT[6] + g_RT[10] - g_RT[13])));
  // reaction 29:  CO + O2 <=> CO2 + O
  k_f = 1119000.0 * exp(-(24003.5717478911) * invT);
  qf[31] *= k_f;
  qr[31] *= k_f * (kc_fast ? (ge[11] * ge[10] * inv_ge[13] * inv_ge[5])
                           : exp(-(-g_RT[5] + g_RT[10] + g_RT[11] - g_RT[13])));
  // reaction 30:  CO + HO2 <=> CO2 + OH
  k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
  qf[32] *= k_f;
  qr[32] *= k_f * (kc_fast ? (inv_ge[6] * ge[8] * ge[10] * inv_ge[13])
                           : exp(-(-g_RT[6] + g_RT[8] + g_RT[10] - g_RT[13])));
  // reaction 31:  H + HCO <=> CO + H2
  k_f = 120000000.0;
  qf[33] *= k_f;
  qr[33] *= k_f * (kc_fast ? (inv_ge[0] * ge[7] * inv_ge[10] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT[10])));
  // reaction 32:  HCO + O <=> CO + OH
  k_f = 30000000.0;
  qf[34] *= k_f;
  qr[34] *= k_f * (kc_fast ? (inv_ge[6] * ge[7] * inv_ge[10] * ge[5])
                           : exp(-(g_RT[5] - g_RT[6] + g_RT[7] - g_RT[10])));
  // reaction 33:  HCO + O <=> CO2 + H
  k_f = 30000000.0;
  qf[35] *= k_f;
  qr[35] *= k_f * (kc_fast ? (ge[7] * inv_ge[1] * ge[5] * inv_ge[13])
                           : exp(-(-g_RT[1] + g_RT[5] + g_RT[7] - g_RT[13])));
  // reaction 34:  HCO + OH <=> CO + H2O
  k_f = 30200000.0;
  qf[36] *= k_f;
  qr[36] *= k_f * (kc_fast ? (ge[6] * ge[7] * inv_ge[10] * inv_ge[9])
                           : exp(-(g_RT[6] + g_RT[7] - g_RT[9] - g_RT[10])));
  // reaction 35:  HCO + M <=> CO + H + M
  k_f = 187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  Corr = mixture + sc[0] + (-1) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];
  qf[10] *= Corr * k_f;
  qr[10] *= Corr * k_f *
            (kc_fast ? (ge[7] * inv_ge[10] * inv_ge[1])
                     : exp(-(-g_RT[1] + g_RT[7] - g_RT[10]))) *
            (refCinv);
  // reaction 36:  HCO + H2O <=> CO + H + H2O
  k_f = 2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  qf[11] *= k_f;
  qr[11] *= k_f *
            (kc_fast ? (ge[7] * inv_ge[10] * inv_ge[1])
                     : exp(-(-g_RT[1] + g_RT[7] - g_RT[10]))) *
            (refCinv);
  // reaction 37:  HCO + O2 <=> CO + HO2
  k_f = 12040.0 * exp((0.807) * logT - (-365.840600853603) * invT);
  qf[37] *= k_f;
  qr[37] *= k_f * (kc_fast ? (ge[11] * inv_ge[8] * ge[7] * inv_ge[10])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[10] + g_RT[11])));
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

  for (int i = 0; i < 14; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 14; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[14];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[14] = {}, inv_ge[14] = {};
  if (kc_fast) {
    for (int i = 0; i < 14; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + sc[0] + (-0.3) * sc[2] + (-0.3) * sc[4] +
                          (11) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];

  {
    // reaction 11:  H + O2 (+M) <=> HO2 (+M)
    const amrex::Real k_f = 5116000.0 * exp((0.44) * logT);
    amrex::Real Corr = mixture + (-0.25) * sc[0] + (-0.6) * sc[2] +
                       (-0.54) * sc[4] + (10.89) * sc[9] +
                       (0.0900000000000001) * sc[10] + (-0.15) * sc[11] +
                       (1.18) * sc[13];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (2.515196439742802) +
                                 (-1.8399999999999999) * logT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(0.5);
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[11]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[11] * inv_ge[8] * ge[1])
                                    : exp(-(g_RT[1] - g_RT[8] + g_RT[11]))) *
                           (refC) * (sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[8] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 13:  2 OH (+M) <=> H2O2 (+M)
    const amrex::Real k_f = 111000000.0 * exp((-0.37) * logT);
    amrex::Real Corr = mixture + sc[0] + (-0.3) * sc[2] + (-0.3) * sc[4] +
                       (5) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];
    {
      const amrex::Real lnPred =
        log(amrex::max(Corr, amrex::Real(1e-20))) + (-6.313980572235396) +
        (-0.21399999999999997) * logT - (-1153.88239031267) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.2654 * exp(-T * 0.0106382978723404) +
        0.7346 * exp(-T * 0.000569476082004556) + exp(-5182.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * ((sc[6] * sc[6]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[6] * ge[6] * inv_ge[12])
                                    : exp(-(2.000000 * g_RT[6] - g_RT[12]))) *
                           (refC) * (sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[6] -= 2.000000 * qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 26:  CO + O (+M) <=> CO2 (+M)
    const amrex::Real k_f = 13620.0 * exp(-(1199.67536786106) * invT);
    amrex::Real Corr = tb0;
    {
      const amrex::Real redP = Corr / k_f * 1173000000000.0 *
                               exp(-2.79 * logT - (2108.99306489333) * invT);
      Corr = redP / (1.0 + redP);
    }
    const amrex::Real qf = Corr * k_f * (sc[5] * sc[10]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[10] * ge[5] * inv_ge[13])
                                    : exp(-(g_RT[5] + g_RT[10] - g_RT[13]))) *
                           (refC) * (sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 4:  2 H + M <=> H2 + M
    const amrex::Real k_f = 1780000.0 * (invT);
    const amrex::Real Corr = mixture + (-1) * sc[0] + (-0.37) * sc[2] +
                             (-0.37) * sc[4] + (-1) * sc[9] + (-1) * sc[13];
    const amrex::Real qf = Corr * k_f * ((sc[1] * sc[1]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 5:  2 H + H2 <=> H2 + H2
    const amrex::Real k_f = 90000.0 * exp((-0.6) * logT);
    const amrex::Real qf = k_f * (sc[0] * (sc[1] * sc[1]));
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * ((sc[0] * sc[0]));
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 6:  2 H + H2O <=> H2 + H2O
    const amrex::Real k_f = 56240000.0 * exp((-1.25) * logT);
    const amrex::Real qf = k_f * ((sc[1] * sc[1]) * sc[9]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 7:  2 H + CO2 <=> H2 + CO2
    const amrex::Real k_f = 550000000.0 * (invT * invT);
    const amrex::Real qf = k_f * ((sc[1] * sc[1]) * sc[13]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 8:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 44000000000.0 * (invT * invT);
    const amrex::Real Corr = mixture + sc[0] + (-0.62) * sc[2] +
                             (-0.62) * sc[4] + (5.3) * sc[9] + (0.75) * sc[10] +
                             (2.6) * sc[13];
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[6]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[6] * ge[1] * inv_ge[9])
                                    : exp(-(g_RT[1] + g_RT[6] - g_RT[9]))) *
                           (refC) * (sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 9:  H + O + M <=> OH + M
    const amrex::Real k_f = 9428000.0 * (invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[6] * ge[1] * ge[5])
                                    : exp(-(g_RT[1] + g_RT[5] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 10:  2 O + M <=> O2 + M
    const amrex::Real k_f = 120000.0 * (invT);
    const amrex::Real Corr = mixture + (1.4) * sc[0] + (-0.17) * sc[2] +
                             (-0.17) * sc[4] + (14.4) * sc[9] +
                             (0.75) * sc[10] + (2.6) * sc[13];
    const amrex::Real qf = Corr * k_f * ((sc[5] * sc[5]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[11] * ge[5] * ge[5])
                                    : exp(-(2.000000 * g_RT[5] - g_RT[11]))) *
                           (refC) * (sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= 2.000000 * qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 35:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real Corr =
      mixture + sc[0] + (-1) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];
    const amrex::Real qf = Corr * k_f * (sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[7] * inv_ge[10] * inv_ge[1])
                                    : exp(-(-g_RT[1] + g_RT[7] - g_RT[10]))) *
                           (refCinv) * (sc[1] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[7] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 36:  HCO + H2O <=> CO + H + H2O
    const amrex::Real k_f =
      2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[9]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[7] * inv_ge[10] * inv_ge[1])
                                    : exp(-(-g_RT[1] + g_RT[7] - g_RT[10]))) *
                           (refCinv) * (sc[1] * sc[9] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[7] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 0:  H + O2 <=> O + OH
    const amrex::Real k_f =
      26440000000.0 * exp((-0.6707) * logT - (8575.36407035247) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[11] * ge[1] * inv_ge[5])
               : exp(-(g_RT[1] - g_RT[5] - g_RT[6] + g_RT[11]))) *
      (sc[5] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] += qdot;
    wdot[6] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 1:  H2 + O <=> H + OH
    const amrex::Real k_f =
      0.04589 * exp((2.7) * logT - (3150.15427970227) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[6] * ge[5] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] + g_RT[5] - g_RT[6]))) *
      (sc[1] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 2:  H2 + OH <=> H + H2O
    const amrex::Real k_f =
      173.4 * exp((1.51) * logT - (1726.04299990077) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * ge[6] * inv_ge[1] * inv_ge[9])
               : exp(-(g_RT[0] - g_RT[1] + g_RT[6] - g_RT[9]))) *
      (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[6] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 3:  2 OH <=> H2O + O
    const amrex::Real k_f =
      0.03973 * exp((2.4) * logT - (-1061.7932156824) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * ge[6] * inv_ge[5] * inv_ge[9])
               : exp(-(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[9]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[6] -= 2.000000 * qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 12:  H2 + O2 <=> H + HO2
    const amrex::Real k_f =
      0.5916 * exp((2.433) * logT - (26923.251481251) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[8] * ge[11] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[8] + g_RT[11]))) *
      (sc[1] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[8] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 14:  H + HO2 <=> H2O + O
    const amrex::Real k_f = 3970000.0 * exp(-(337.660306977672) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[8] * ge[1] * inv_ge[5] * inv_ge[9])
               : exp(-(g_RT[1] - g_RT[5] + g_RT[8] - g_RT[9]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] += qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 15:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 74850000.0 * exp(-(148.449762382136) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[8] * inv_ge[6] * ge[1])
               : exp(-(g_RT[1] - 2.000000 * g_RT[6] + g_RT[8]))) *
      ((sc[6] * sc[6]));
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] += 2.000000 * qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 16:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 40000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[8] * inv_ge[11] * ge[5])
               : exp(-(g_RT[5] - g_RT[6] + g_RT[8] - g_RT[11]))) *
      (sc[6] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[8] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 17:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 23750000.0 * exp(-(-251.609766749383) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * inv_ge[11] * ge[8] * inv_ge[9])
               : exp(-(g_RT[6] + g_RT[8] - g_RT[9] - g_RT[11]))) *
      (sc[9] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[6] -= qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 18:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 10000000000.0 * exp(-(8720.79451553361) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * inv_ge[11] * ge[8] * inv_ge[9])
               : exp(-(g_RT[6] + g_RT[8] - g_RT[9] - g_RT[11]))) *
      (sc[9] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[6] -= qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 19:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 130000.0 * exp(-(-820.247839602988) * invT);
    const amrex::Real qf = k_f * ((sc[8] * sc[8]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[11] * ge[8] * ge[8] * inv_ge[12])
               : exp(-(2.000000 * g_RT[8] - g_RT[11] - g_RT[12]))) *
      (sc[11] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[8] -= 2.000000 * qdot;
    wdot[11] += qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 20:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 365800000.0 * exp(-(6038.63440198519) * invT);
    const amrex::Real qf = k_f * ((sc[8] * sc[8]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[11] * ge[8] * ge[8] * inv_ge[12])
               : exp(-(2.000000 * g_RT[8] - g_RT[11] - g_RT[12]))) *
      (sc[11] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[8] -= 2.000000 * qdot;
    wdot[11] += qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 21:  H + H2O2 <=> H2 + HO2
    const amrex::Real k_f = 6.05 * (T * T) * exp(-(2616.74157419358) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[8] * ge[12] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[8] + g_RT[12]))) *
      (sc[0] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[8] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 22:  H + H2O2 <=> H2O + OH
    const amrex::Real k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[12] * ge[1] * inv_ge[9])
               : exp(-(g_RT[1] - g_RT[6] - g_RT[9] + g_RT[12]))) *
      (sc[6] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] += qdot;
    wdot[9] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 23:  H2O2 + O <=> HO2 + OH
    const amrex::Real k_f = 9.63 * (T * T) * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * inv_ge[8] * ge[12] * ge[5])
               : exp(-(g_RT[5] - g_RT[6] - g_RT[8] + g_RT[12]))) *
      (sc[6] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[8] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 24:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 2000000.0 * exp(-(214.874740803973) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * inv_ge[8] * ge[12] * inv_ge[9])
               : exp(-(g_RT[6] - g_RT[8] - g_RT[9] + g_RT[12]))) *
      (sc[8] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[6] -= qdot;
    wdot[8] += qdot;
    wdot[9] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 25:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f =
      2.67e+35 * exp((-7) * logT - (18921.0544595536) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * inv_ge[8] * ge[12] * inv_ge[9])
               : exp(-(g_RT[6] - g_RT[8] - g_RT[9] + g_RT[12]))) *
      (sc[8] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[6] -= qdot;
    wdot[8] += qdot;
    wdot[9] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 27:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      800000.0 * exp((0.14) * logT - (3699.67001028293) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * ge[10] * inv_ge[13] * inv_ge[1])
               : exp(-(-g_RT[1] + g_RT[6] + g_RT[10] - g_RT[13]))) *
      (sc[1] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[6] -= qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 28:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      87840.0 * exp((0.03) * logT - (-8.05151253598025) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * ge[10] * inv_ge[13] * inv_ge[1])
               : exp(-(-g_RT[1] + g_RT[6] + g_RT[10] - g_RT[13]))) *
      (sc[1] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[6] -= qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 29:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 1119000.0 * exp(-(24003.5717478911) * invT);
    const amrex::Real qf = k_f * (sc[10] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[11] * ge[10] * inv_ge[13] * inv_ge[5])
               : exp(-(-g_RT[5] + g_RT[10] + g_RT[11] - g_RT[13]))) *
      (sc[5] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[10] -= qdot;
    wdot[11] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 30:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[8] * ge[10] * inv_ge[13])
               : exp(-(-g_RT[6] + g_RT[8] + g_RT[10] - g_RT[13]))) *
      (sc[6] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[6] += qdot;
    wdot[8] -= qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 31:  H + HCO <=> CO + H2
    const amrex::Real k_f = 120000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[7] * inv_ge[10] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT[10]))) *
      (sc[0] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[7] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 32:  HCO + O <=> CO + OH
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[7] * inv_ge[10] * ge[5])
               : exp(-(g_RT[5] - g_RT[6] + g_RT[7] - g_RT[10]))) *
      (sc[6] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[7] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 33:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[1] * ge[5] * inv_ge[13])
               : exp(-(-g_RT[1] + g_RT[5] + g_RT[7] - g_RT[13]))) *
      (sc[1] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[5] -= qdot;
    wdot[7] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 34:  HCO + OH <=> CO + H2O
    const amrex::Real k_f = 30200000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * ge[7] * inv_ge[10] * inv_ge[9])
               : exp(-(g_RT[6] + g_RT[7] - g_RT[9] - g_RT[10]))) *
      (sc[9] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[6] -= qdot;
    wdot[7] -= qdot;
    wdot[9] += qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 37:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f =
      12040.0 * exp((0.807) * logT - (-365.840600853603) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[11] * inv_ge[8] * ge[7] * inv_ge[10])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[10] + g_RT[11]))) *
      (sc[8] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[10] += qdot;
    wdot[11] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 14; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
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
  amrex::Real c[14]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 14; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 14; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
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
  amrex::Real c[14]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 14; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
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
  amrex::Real c[14]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 14; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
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
  amrex::Real c[14];  // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 3.9950000000000003e+01;  // AR
  XW += x[3] * 2.8013999999999999e+01;  // N2
  XW += x[4] * 4.0026020000000004e+00;  // HE
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.7007000000000001e+01;  // OH
  XW += x[7] * 2.9018000000000001e+01;  // HCO
  XW += x[8] * 3.3006000000000000e+01;  // HO2
  XW += x[9] * 1.8015000000000001e+01;  // H2O
  XW += x[10] * 2.8009999999999998e+01; // CO
  XW += x[11] * 3.1998000000000001e+01; // O2
  XW += x[12] * 3.4014000000000003e+01; // H2O2
  XW += x[13] * 4.4009000000000000e+01; // CO2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 14; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 14; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // H2
  kcharge[1] = 0;  // H
  kcharge[2] = 0;  // AR
  kcharge[3] = 0;  // N2
  kcharge[4] = 0;  // HE
  kcharge[5] = 0;  // O
  kcharge[6] = 0;  // OH
  kcharge[7] = 0;  // HCO
  kcharge[8] = 0;  // HO2
  kcharge[9] = 0;  // H2O
  kcharge[10] = 0; // CO
  kcharge[11] = 0; // O2
  kcharge[12] = 0; // H2O2
  kcharge[13] = 0; // CO2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[14];
  CKCHRG(kchrg);

  for (int id = 0; id < 14; ++id) {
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
  constexpr int n_entries = jacobian_entry<Precond, Csr>(225, 186, 171);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[14];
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
  for (int k = 0; k < 14; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[14];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[14] = {}, inv_ge[14] = {};
  if (kc_fast) {
    for (int i = 0; i < 14; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[14];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + sc[0] + (-0.3) * sc[2] + (-0.3) * sc[4] +
                          (11) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[14];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 11: H + O2 (+M) <=> HO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (-0.25) * sc[0] + (-0.6) * sc[2] + (-0.54) * sc[4] +
          (10.89) * sc[9] + (0.0900000000000001) * sc[10] + (-0.15) * sc[11] +
          (1.18) * sc[13];
  // forward
  phi_f = sc[1] * sc[11];
  k_f = 5116000.0 * exp(0.44 * logT);
  dlnkfdT = 0.44 * invT;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (2.515196439742802) +
         (-1.8399999999999999) * logT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -1.4 * invT;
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
  phi_r = sc[8];
  Kc = refCinv * (kc_fast ? (inv_ge[11] * ge[8] * inv_ge[1])
                          : exp(g_RT[1] - g_RT[8] + g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[11]) + (h_RT[8]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q;  // H
  wdot[8] += q;  // HO2
  wdot[11] -= q; // O2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[11];
    J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(23, 82, 82)] += dqdci;   // dwdot[HO2]/d[H]
    J[jacobian_entry<Precond, Csr>(26, 124, 124)] -= dqdci; // dwdot[O2]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(121, 23, 23)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(128, 86, 86)] += dqdci; // dwdot[HO2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(131, 131, 131)] -= dqdci; // dwdot[O2]/d[HO2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(166, 26, 26)] -= dqdci;   // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(173, 89, 89)] += dqdci;   // dwdot[HO2]/d[O2]
    J[jacobian_entry<Precond, Csr>(176, 134, 134)] -= dqdci; // dwdot[O2]/d[O2]
  } else if (consP == 1) {
    dqdci = (-0.25) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 15, 15)] -= dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(8, 81, 81)] += dqdci;    // dwdot[HO2]/d[H2]
    J[jacobian_entry<Precond, Csr>(11, 126, 126)] -= dqdci; // dwdot[O2]/d[H2]
    dqdci = +k_f * sc[11];
    J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(23, 82, 82)] += dqdci;   // dwdot[HO2]/d[H]
    J[jacobian_entry<Precond, Csr>(26, 127, 127)] -= dqdci; // dwdot[O2]/d[H]
    dqdci = (-0.6) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(31, 17, 17)] -= dqdci;   // dwdot[H]/d[AR]
    J[jacobian_entry<Precond, Csr>(38, 83, 83)] += dqdci;   // dwdot[HO2]/d[AR]
    J[jacobian_entry<Precond, Csr>(41, 128, 128)] -= dqdci; // dwdot[O2]/d[AR]
    dqdci = (-0.54) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(61, 19, 19)] -= dqdci;   // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(68, 85, 85)] += dqdci;   // dwdot[HO2]/d[HE]
    J[jacobian_entry<Precond, Csr>(71, 130, 130)] -= dqdci; // dwdot[O2]/d[HE]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(121, 23, 23)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(128, 89, 89)] += dqdci; // dwdot[HO2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(131, 134, 134)] -= dqdci; // dwdot[O2]/d[HO2]
    dqdci = 10.89 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(136, 24, 24)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(143, 90, 90)] += dqdci; // dwdot[HO2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(146, 135, 135)] -= dqdci; // dwdot[O2]/d[H2O]
    dqdci = 0.0900000000000001 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(151, 25, 25)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(158, 91, 91)] += dqdci;   // dwdot[HO2]/d[CO]
    J[jacobian_entry<Precond, Csr>(161, 136, 136)] -= dqdci; // dwdot[O2]/d[CO]
    dqdci = (-0.15) * dcdc_fac + k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(166, 26, 26)] -= dqdci;   // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(173, 92, 92)] += dqdci;   // dwdot[HO2]/d[O2]
    J[jacobian_entry<Precond, Csr>(176, 137, 137)] -= dqdci; // dwdot[O2]/d[O2]
    dqdci = 1.18 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(196, 28, 28)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(203, 94, 94)] += dqdci; // dwdot[HO2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(206, 139, 139)] -= dqdci; // dwdot[O2]/d[CO2]
  } else {
    dqdc[0] = 0.75 * dcdc_fac;
    dqdc[1] = dcdc_fac + k_f * sc[11];
    dqdc[2] = 0.4 * dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = 0.46 * dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac - k_r;
    dqdc[9] = 11.89 * dcdc_fac;
    dqdc[10] = 1.09 * dcdc_fac;
    dqdc[11] = 0.85 * dcdc_fac + k_f * sc[1];
    dqdc[12] = dcdc_fac;
    dqdc[13] = 2.18 * dcdc_fac;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 1, 15 + k, 15 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 8, 81 + k, 81 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 11, 126 + k, 126 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] -= dqdT; // dwdot[O2]/dT

  // reaction 13: 2 OH (+M) <=> H2O2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[0] + (-0.3) * sc[2] + (-0.3) * sc[4] + (5) * sc[9] +
          (0.75) * sc[10] + (2.6) * sc[13];
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 111000000.0 * exp(-0.37 * logT);
  dlnkfdT = -0.37 * invT;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (-6.313980572235396) +
         (-0.21399999999999997) * logT - (-1153.88239031267) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -0.584 * invT + (-1153.88239031267) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.7346) * exp(-T / 94.0);
  Fcent2 = 0.7346 * exp(-T / 1756.0);
  Fcent3 = exp(-5182.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 94.0 - Fcent2 / 1756.0 + Fcent3 * 5182.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[12];
  Kc = refCinv * (kc_fast ? (inv_ge[6] * inv_ge[6] * ge[12])
                          : exp(2.000000 * g_RT[6] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[12]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[6] -= 2 * q; // OH
  wdot[12] += q;    // H2O2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * 2.000000 * sc[6];
    J[jacobian_entry<Precond, Csr>(96, 57, 57)] +=
      -2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(102, 141, 141)] +=
      dqdci; // dwdot[H2O2]/d[OH]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(186, 63, 63)] +=
      -2 * dqdci; // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(192, 145, 145)] +=
      dqdci; // dwdot[H2O2]/d[H2O2]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(6, 51, 51)] += -2 * dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(12, 141, 141)] += dqdci; // dwdot[H2O2]/d[H2]
    dqdci = (-0.3) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(36, 53, 53)] +=
      -2 * dqdci;                                           // dwdot[OH]/d[AR]
    J[jacobian_entry<Precond, Csr>(42, 143, 143)] += dqdci; // dwdot[H2O2]/d[AR]
    dqdci = (-0.3) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(66, 55, 55)] +=
      -2 * dqdci;                                           // dwdot[OH]/d[HE]
    J[jacobian_entry<Precond, Csr>(72, 145, 145)] += dqdci; // dwdot[H2O2]/d[HE]
    dqdci = +k_f * 2.000000 * sc[6];
    J[jacobian_entry<Precond, Csr>(96, 57, 57)] +=
      -2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(102, 147, 147)] +=
      dqdci; // dwdot[H2O2]/d[OH]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(141, 60, 60)] +=
      -2 * dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(147, 150, 150)] +=
      dqdci; // dwdot[H2O2]/d[H2O]
    dqdci = 0.75 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(156, 61, 61)] +=
      -2 * dqdci; // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(162, 151, 151)] +=
      dqdci; // dwdot[H2O2]/d[CO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(186, 63, 63)] +=
      -2 * dqdci; // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(192, 153, 153)] +=
      dqdci; // dwdot[H2O2]/d[H2O2]
    dqdci = 2.6 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(201, 64, 64)] +=
      -2 * dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(207, 154, 154)] +=
      dqdci; // dwdot[H2O2]/d[CO2]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = 0.7 * dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = 0.7 * dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac + k_f * 2.000000 * sc[6];
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = 6 * dcdc_fac;
    dqdc[10] = 1.75 * dcdc_fac;
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac - k_r;
    dqdc[13] = 3.6 * dcdc_fac;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 6, 51 + k, 51 + k)] +=
        -2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 12, 141 + k, 141 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += -2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] += dqdT;    // dwdot[H2O2]/dT

  // reaction 26: CO + O (+M) <=> CO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[5] * sc[10];
  k_f = 13620.0 * exp(-(1199.67536786106) * invT);
  dlnkfdT = (1199.67536786106) * invT2;
  // pressure-fall-off
  k_0 = 1173000000000.0 * exp(-2.79 * logT - (2108.99306489333) * invT);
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
  phi_r = sc[13];
  Kc = refCinv * (kc_fast ? (inv_ge[10] * inv_ge[5] * ge[13])
                          : exp(g_RT[5] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[10]) + (h_RT[13]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[5] -= q;  // O
  wdot[10] -= q; // CO
  wdot[13] += q; // CO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[10];
    J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(85, 113, 113)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(88, 148, 148)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(155, 46, 46)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(160, 118, 118)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(163, 152, 152)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(200, 49, 49)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(205, 121, 121)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(208, 154, 154)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(5, 36, 36)] -= dqdci;    // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(10, 111, 111)] -= dqdci; // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(13, 156, 156)] += dqdci; // dwdot[CO2]/d[H2]
    dqdci = (-0.3) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(35, 38, 38)] -= dqdci;   // dwdot[O]/d[AR]
    J[jacobian_entry<Precond, Csr>(40, 113, 113)] -= dqdci; // dwdot[CO]/d[AR]
    J[jacobian_entry<Precond, Csr>(43, 158, 158)] += dqdci; // dwdot[CO2]/d[AR]
    dqdci = (-0.3) * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(65, 40, 40)] -= dqdci;   // dwdot[O]/d[HE]
    J[jacobian_entry<Precond, Csr>(70, 115, 115)] -= dqdci; // dwdot[CO]/d[HE]
    J[jacobian_entry<Precond, Csr>(73, 160, 160)] += dqdci; // dwdot[CO2]/d[HE]
    dqdci = +k_f * sc[10];
    J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(85, 116, 116)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(88, 161, 161)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = 11 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(140, 45, 45)] -= dqdci;   // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(145, 120, 120)] -= dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(148, 165, 165)] +=
      dqdci; // dwdot[CO2]/d[H2O]
    dqdci = 0.75 * dcdc_fac + k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(155, 46, 46)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(160, 121, 121)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(163, 166, 166)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = 2.6 * dcdc_fac - k_r;
    J[jacobian_entry<Precond, Csr>(200, 49, 49)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(205, 124, 124)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(208, 169, 169)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = 0.7 * dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = 0.7 * dcdc_fac;
    dqdc[5] = dcdc_fac + k_f * sc[10];
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = 12 * dcdc_fac;
    dqdc[10] = 1.75 * dcdc_fac + k_f * sc[5];
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = 3.6 * dcdc_fac - k_r;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 5, 36 + k, 36 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 10, 111 + k, 111 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 13, 156 + k, 156 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] -= dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(223, 170, 155)] += dqdT; // dwdot[CO2]/dT

  // reaction 4: 2 H + M <=> H2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (-1) * sc[0] + (-0.37) * sc[2] + (-0.37) * sc[4] +
          (-1) * sc[9] + (-1) * sc[13];
  // forward
  phi_f = (sc[1] * sc[1]);
  k_f = 1780000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[0];
  Kc = refCinv * (kc_fast ? (ge[0] * inv_ge[1] * inv_ge[1])
                          : exp(-g_RT[0] + 2.000000 * g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[1]) + (h_RT[0]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;     // H2
  wdot[1] -= 2 * q; // H
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = (-1) * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;        // dwdot[H2]/d[H2]
    J[jacobian_entry<Precond, Csr>(1, 15, 15)] += -2 * dqdci; // dwdot[H]/d[H2]
    dqdci = +k_f * 2.000000 * sc[1];
    J[jacobian_entry<Precond, Csr>(15, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
    J[jacobian_entry<Precond, Csr>(16, 16, 16)] += -2 * dqdci; // dwdot[H]/d[H]
    dqdci = (-0.37) * q_nocor;
    J[jacobian_entry<Precond, Csr>(30, 2, 2)] += dqdci; // dwdot[H2]/d[AR]
    J[jacobian_entry<Precond, Csr>(31, 17, 17)] += -2 * dqdci; // dwdot[H]/d[AR]
    dqdci = (-0.37) * q_nocor;
    J[jacobian_entry<Precond, Csr>(60, 4, 4)] += dqdci; // dwdot[H2]/d[HE]
    J[jacobian_entry<Precond, Csr>(61, 19, 19)] += -2 * dqdci; // dwdot[H]/d[HE]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(135, 9, 9)] += dqdci; // dwdot[H2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(136, 24, 24)] +=
      -2 * dqdci; // dwdot[H]/d[H2O]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(195, 13, 13)] += dqdci; // dwdot[H2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(196, 28, 28)] +=
      -2 * dqdci; // dwdot[H]/d[CO2]
  } else {
    dqdc[0] = -k_r;
    dqdc[1] = q_nocor + k_f * 2.000000 * sc[1];
    dqdc[2] = 0.63 * q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 0.63 * q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 0.0;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = 0.0;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 0, 0 + k, 0 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 1, 15 + k, 15 + k)] +=
        -2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] += dqdT;      // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += -2 * dqdT; // dwdot[H]/dT

  // reaction 5: 2 H + H2 <=> H2 + H2
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * (sc[1] * sc[1]);
  k_f = 90000.0 * exp(-0.6 * logT);
  dlnkfdT = -0.6 * invT;
  // reverse
  phi_r = (sc[0] * sc[0]);
  Kc = refCinv * (kc_fast ? (ge[0] * inv_ge[1] * inv_ge[1])
                          : exp(-g_RT[0] + 2.000000 * g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[0] + 2.000000 * h_RT[1]) + (2.000000 * h_RT[0]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;     // H2
  wdot[1] -= 2 * q; // H
  dqdci = +k_f * sc[1] * sc[1] - k_r * 2.000000 * sc[0];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;        // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] += -2 * dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * sc[0] * 2.000000 * sc[1];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += -2 * dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] += dqdT;      // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += -2 * dqdT; // dwdot[H]/dT

  // reaction 6: 2 H + H2O <=> H2 + H2O
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[1] * sc[1]) * sc[9];
  k_f = 56240000.0 * exp(-1.25 * logT);
  dlnkfdT = -1.25 * invT;
  // reverse
  phi_r = sc[0] * sc[9];
  Kc = refCinv * (kc_fast ? (ge[0] * inv_ge[1] * inv_ge[1])
                          : exp(-g_RT[0] + 2.000000 * g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[1] + h_RT[9]) + (h_RT[0] + h_RT[9]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;     // H2
  wdot[1] -= 2 * q; // H
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;        // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] += -2 * dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * 2.000000 * sc[1] * sc[9];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += -2 * dqdci; // dwdot[H]/d[H]
  dqdci = +k_f * sc[1] * sc[1] - k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(135, 9, 9)] += dqdci; // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(136, 24, 24)] += -2 * dqdci; // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] += dqdT;       // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += -2 * dqdT;  // dwdot[H]/dT

  // reaction 7: 2 H + CO2 <=> H2 + CO2
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[1] * sc[1]) * sc[13];
  k_f = 550000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[0] * sc[13];
  Kc = refCinv * (kc_fast ? (ge[0] * inv_ge[1] * inv_ge[1])
                          : exp(-g_RT[0] + 2.000000 * g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[1] + h_RT[13]) + (h_RT[0] + h_RT[13]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;     // H2
  wdot[1] -= 2 * q; // H
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;        // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] += -2 * dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * 2.000000 * sc[1] * sc[13];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += -2 * dqdci; // dwdot[H]/d[H]
  dqdci = +k_f * sc[1] * sc[1] - k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(195, 13, 13)] += dqdci; // dwdot[H2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(196, 28, 28)] += -2 * dqdci; // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] += dqdT;       // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += -2 * dqdT;  // dwdot[H]/dT

  // reaction 8: H + OH + M <=> H2O + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[0] + (-0.62) * sc[2] + (-0.62) * sc[4] + (5.3) * sc[9] +
          (0.75) * sc[10] + (2.6) * sc[13];
  // forward
  phi_f = sc[1] * sc[6];
  k_f = 44000000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[9];
  Kc = refCinv * (kc_fast ? (inv_ge[6] * inv_ge[1] * ge[9])
                          : exp(g_RT[1] + g_RT[6] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[6]) + (h_RT[9]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[6] -= q; // OH
  wdot[9] += q; // H2O
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 15, 15)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(6, 51, 51)] -= dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(9, 96, 96)] += dqdci; // dwdot[H2O]/d[H2]
    dqdci = +k_f * sc[6];
    J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(21, 52, 52)] -= dqdci; // dwdot[OH]/d[H]
    J[jacobian_entry<Precond, Csr>(24, 97, 97)] += dqdci; // dwdot[H2O]/d[H]
    dqdci = (-0.62) * q_nocor;
    J[jacobian_entry<Precond, Csr>(31, 17, 17)] -= dqdci; // dwdot[H]/d[AR]
    J[jacobian_entry<Precond, Csr>(36, 53, 53)] -= dqdci; // dwdot[OH]/d[AR]
    J[jacobian_entry<Precond, Csr>(39, 98, 98)] += dqdci; // dwdot[H2O]/d[AR]
    dqdci = (-0.62) * q_nocor;
    J[jacobian_entry<Precond, Csr>(61, 19, 19)] -= dqdci;   // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(66, 55, 55)] -= dqdci;   // dwdot[OH]/d[HE]
    J[jacobian_entry<Precond, Csr>(69, 100, 100)] += dqdci; // dwdot[H2O]/d[HE]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(91, 21, 21)] -= dqdci;   // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;   // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(99, 102, 102)] += dqdci; // dwdot[H2O]/d[OH]
    dqdci = 5.3 * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(136, 24, 24)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(144, 105, 105)] +=
      dqdci; // dwdot[H2O]/d[H2O]
    dqdci = 0.75 * q_nocor;
    J[jacobian_entry<Precond, Csr>(151, 25, 25)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(156, 61, 61)] -= dqdci;   // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(159, 106, 106)] += dqdci; // dwdot[H2O]/d[CO]
    dqdci = 2.6 * q_nocor;
    J[jacobian_entry<Precond, Csr>(196, 28, 28)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(201, 64, 64)] -= dqdci; // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(204, 109, 109)] +=
      dqdci; // dwdot[H2O]/d[CO2]
  } else {
    dqdc[0] = 2 * q_nocor;
    dqdc[1] = q_nocor + k_f * sc[6];
    dqdc[2] = 0.38 * q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 0.38 * q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor + k_f * sc[1];
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 6.3 * q_nocor - k_r;
    dqdc[10] = 1.75 * q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = 3.6 * q_nocor;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 1, 15 + k, 15 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 6, 51 + k, 51 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 9, 96 + k, 93 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT; // dwdot[H2O]/dT

  // reaction 9: H + O + M <=> OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1] * sc[5];
  k_f = 9428000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[6];
  Kc = refCinv * (kc_fast ? (ge[6] * inv_ge[1] * inv_ge[5])
                          : exp(g_RT[1] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[5]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[5] -= q; // O
  wdot[6] += q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 15, 15)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 36, 36)] -= dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(6, 51, 51)] += dqdci; // dwdot[OH]/d[H2]
    dqdci = +k_f * sc[5];
    J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci; // dwdot[O]/d[H]
    J[jacobian_entry<Precond, Csr>(21, 52, 52)] += dqdci; // dwdot[OH]/d[H]
    dqdci = (-0.3) * q_nocor;
    J[jacobian_entry<Precond, Csr>(31, 17, 17)] -= dqdci; // dwdot[H]/d[AR]
    J[jacobian_entry<Precond, Csr>(35, 38, 38)] -= dqdci; // dwdot[O]/d[AR]
    J[jacobian_entry<Precond, Csr>(36, 53, 53)] += dqdci; // dwdot[OH]/d[AR]
    dqdci = (-0.3) * q_nocor;
    J[jacobian_entry<Precond, Csr>(61, 19, 19)] -= dqdci; // dwdot[H]/d[HE]
    J[jacobian_entry<Precond, Csr>(65, 40, 40)] -= dqdci; // dwdot[O]/d[HE]
    J[jacobian_entry<Precond, Csr>(66, 55, 55)] += dqdci; // dwdot[OH]/d[HE]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(76, 20, 20)] -= dqdci; // dwdot[H]/d[O]
    J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(81, 56, 56)] += dqdci; // dwdot[OH]/d[O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(91, 21, 21)] -= dqdci; // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(95, 42, 42)] -= dqdci; // dwdot[O]/d[OH]
    J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci; // dwdot[OH]/d[OH]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(136, 24, 24)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(140, 45, 45)] -= dqdci; // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(141, 60, 60)] += dqdci; // dwdot[OH]/d[H2O]
    dqdci = 0.75 * q_nocor;
    J[jacobian_entry<Precond, Csr>(151, 25, 25)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(155, 46, 46)] -= dqdci; // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(156, 61, 61)] += dqdci; // dwdot[OH]/d[CO]
    dqdci = 2.6 * q_nocor;
    J[jacobian_entry<Precond, Csr>(196, 28, 28)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(200, 49, 49)] -= dqdci; // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(201, 64, 64)] += dqdci; // dwdot[OH]/d[CO2]
  } else {
    dqdc[0] = 2 * q_nocor;
    dqdc[1] = q_nocor + k_f * sc[5];
    dqdc[2] = 0.7 * q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 0.7 * q_nocor;
    dqdc[5] = q_nocor + k_f * sc[1];
    dqdc[6] = q_nocor - k_r;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 12 * q_nocor;
    dqdc[10] = 1.75 * q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = 3.6 * q_nocor;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 1, 15 + k, 15 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 5, 36 + k, 36 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 6, 51 + k, 51 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT; // dwdot[OH]/dT

  // reaction 10: 2 O + M <=> O2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (1.4) * sc[0] + (-0.17) * sc[2] + (-0.17) * sc[4] +
          (14.4) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];
  // forward
  phi_f = (sc[5] * sc[5]);
  k_f = 120000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[11];
  Kc = refCinv * (kc_fast ? (ge[11] * inv_ge[5] * inv_ge[5])
                          : exp(2.000000 * g_RT[5] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[5]) + (h_RT[11]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] -= 2 * q; // O
  wdot[11] += q;    // O2
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.4 * q_nocor;
    J[jacobian_entry<Precond, Csr>(5, 36, 36)] += -2 * dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(11, 126, 126)] += dqdci;   // dwdot[O2]/d[H2]
    dqdci = (-0.17) * q_nocor;
    J[jacobian_entry<Precond, Csr>(35, 38, 38)] += -2 * dqdci; // dwdot[O]/d[AR]
    J[jacobian_entry<Precond, Csr>(41, 128, 128)] += dqdci; // dwdot[O2]/d[AR]
    dqdci = (-0.17) * q_nocor;
    J[jacobian_entry<Precond, Csr>(65, 40, 40)] += -2 * dqdci; // dwdot[O]/d[HE]
    J[jacobian_entry<Precond, Csr>(71, 130, 130)] += dqdci; // dwdot[O2]/d[HE]
    dqdci = +k_f * 2.000000 * sc[5];
    J[jacobian_entry<Precond, Csr>(80, 41, 41)] += -2 * dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(86, 131, 131)] += dqdci;    // dwdot[O2]/d[O]
    dqdci = 14.4 * q_nocor;
    J[jacobian_entry<Precond, Csr>(140, 45, 45)] +=
      -2 * dqdci;                                            // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(146, 135, 135)] += dqdci; // dwdot[O2]/d[H2O]
    dqdci = 0.75 * q_nocor;
    J[jacobian_entry<Precond, Csr>(155, 46, 46)] +=
      -2 * dqdci;                                            // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(161, 136, 136)] += dqdci; // dwdot[O2]/d[CO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(170, 47, 47)] +=
      -2 * dqdci;                                            // dwdot[O]/d[O2]
    J[jacobian_entry<Precond, Csr>(176, 137, 137)] += dqdci; // dwdot[O2]/d[O2]
    dqdci = 2.6 * q_nocor;
    J[jacobian_entry<Precond, Csr>(200, 49, 49)] +=
      -2 * dqdci;                                            // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(206, 139, 139)] += dqdci; // dwdot[O2]/d[CO2]
  } else {
    dqdc[0] = 2.4 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = 0.83 * q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = 0.83 * q_nocor;
    dqdc[5] = q_nocor + k_f * 2.000000 * sc[5];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 15.4 * q_nocor;
    dqdc[10] = 1.75 * q_nocor;
    dqdc[11] = q_nocor - k_r;
    dqdc[12] = q_nocor;
    dqdc[13] = 3.6 * q_nocor;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 5, 36 + k, 36 + k)] +=
        -2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 11, 126 + k, 123 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] += -2 * dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] += dqdT;    // dwdot[O2]/dT

  // reaction 35: HCO + M <=> CO + H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[0] + (-1) * sc[9] + (0.75) * sc[10] + (2.6) * sc[13];
  // forward
  phi_f = sc[7];
  k_f = 187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  dlnkfdT = -1 * invT + (8554.73206947902) * invT2;
  // reverse
  phi_r = sc[1] * sc[10];
  Kc = refC * (kc_fast ? (inv_ge[7] * ge[10] * ge[1])
                       : exp(-g_RT[1] + g_RT[7] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7]) + (h_RT[1] + h_RT[10]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[7] -= q;  // HCO
  wdot[10] += q; // CO
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 15, 15)] += dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(7, 66, 66)] -= dqdci;    // dwdot[HCO]/d[H2]
    J[jacobian_entry<Precond, Csr>(10, 111, 111)] += dqdci; // dwdot[CO]/d[H2]
    dqdci = -k_r * sc[10];
    J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(22, 67, 67)] -= dqdci;   // dwdot[HCO]/d[H]
    J[jacobian_entry<Precond, Csr>(25, 112, 112)] += dqdci; // dwdot[CO]/d[H]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(106, 22, 22)] += dqdci; // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci; // dwdot[HCO]/d[HCO]
    J[jacobian_entry<Precond, Csr>(115, 118, 118)] += dqdci; // dwdot[CO]/d[HCO]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(136, 24, 24)] += dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(142, 75, 75)] -= dqdci; // dwdot[HCO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(145, 120, 120)] += dqdci; // dwdot[CO]/d[H2O]
    dqdci = 0.75 * q_nocor - k_r * sc[1];
    J[jacobian_entry<Precond, Csr>(151, 25, 25)] += dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(157, 76, 76)] -= dqdci;   // dwdot[HCO]/d[CO]
    J[jacobian_entry<Precond, Csr>(160, 121, 121)] += dqdci; // dwdot[CO]/d[CO]
    dqdci = 2.6 * q_nocor;
    J[jacobian_entry<Precond, Csr>(196, 28, 28)] += dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(202, 79, 79)] -= dqdci; // dwdot[HCO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(205, 124, 124)] += dqdci; // dwdot[CO]/d[CO2]
  } else {
    dqdc[0] = 2 * q_nocor;
    dqdc[1] = q_nocor - k_r * sc[10];
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor + k_f;
    dqdc[8] = q_nocor;
    dqdc[9] = 0.0;
    dqdc[10] = 1.75 * q_nocor - k_r * sc[1];
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = 3.6 * q_nocor;
    for (int k = 0; k < 14; k++) {
      J[jacobian_entry<Precond, Csr>(15 * k + 1, 15 + k, 15 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 7, 66 + k, 66 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(15 * k + 10, 111 + k, 108 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;   // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] += dqdT; // dwdot[CO]/dT

  // reaction 36: HCO + H2O <=> CO + H + H2O
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[7] * sc[9];
  k_f = 2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  dlnkfdT = -1 * invT + (8554.73206947902) * invT2;
  // reverse
  phi_r = sc[1] * sc[9] * sc[10];
  Kc = refC * (kc_fast ? (inv_ge[7] * ge[10] * ge[1])
                       : exp(-g_RT[1] + g_RT[7] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[7] + h_RT[9]) + (h_RT[1] + h_RT[9] + h_RT[10]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[7] -= q;  // HCO
  wdot[10] += q; // CO
  dqdci = -k_r * sc[9] * sc[10];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 67, 67)] -= dqdci;   // dwdot[HCO]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 112, 109)] += dqdci; // dwdot[CO]/d[H]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(106, 22, 22)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci;   // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(115, 118, 115)] += dqdci; // dwdot[CO]/d[HCO]
  dqdci = +k_f * sc[7] - k_r * sc[1] * sc[10];
  J[jacobian_entry<Precond, Csr>(136, 24, 24)] += dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(142, 75, 75)] -= dqdci;   // dwdot[HCO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(145, 120, 117)] += dqdci; // dwdot[CO]/d[H2O]
  dqdci = -k_r * sc[1] * sc[9];
  J[jacobian_entry<Precond, Csr>(151, 25, 25)] += dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(157, 76, 76)] -= dqdci;   // dwdot[HCO]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;    // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] += dqdT;  // dwdot[CO]/dT

  // reaction 0: H + O2 <=> O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[11];
  k_f = 26440000000.0 * exp(-0.6707 * logT - (8575.36407035247) * invT);
  dlnkfdT = -0.6707 * invT + (8575.36407035247) * invT2;
  // reverse
  phi_r = sc[5] * sc[6];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[11] * inv_ge[1] * ge[5])
             : exp(g_RT[1] - g_RT[5] - g_RT[6] + g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[11]) + (h_RT[5] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // H
  wdot[5] += q;  // O
  wdot[6] += q;  // OH
  wdot[11] -= q; // O2
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] += dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] += dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(26, 127, 124)] -= dqdci; // dwdot[O2]/d[H]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(76, 20, 20)] -= dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(81, 56, 56)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(86, 131, 128)] -= dqdci; // dwdot[O2]/d[O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] -= dqdci;    // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(95, 42, 42)] += dqdci;    // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(101, 132, 129)] -= dqdci; // dwdot[O2]/d[OH]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(166, 26, 26)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(170, 47, 47)] += dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(171, 62, 62)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] -= dqdT;  // dwdot[O2]/dT

  // reaction 1: H2 + O <=> H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[5];
  k_f = 0.04589 * exp(2.7 * logT - (3150.15427970227) * invT);
  dlnkfdT = 2.7 * invT + (3150.15427970227) * invT2;
  // reverse
  phi_r = sc[1] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[5] * ge[1])
             : exp(g_RT[0] - g_RT[1] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[5]) + (h_RT[1] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[1] += q; // H
  wdot[5] -= q; // O
  wdot[6] += q; // OH
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] += dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 36, 36)] -= dqdci; // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 51, 51)] += dqdci; // dwdot[OH]/d[H2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(75, 5, 5)] -= dqdci;   // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(76, 20, 20)] += dqdci; // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(81, 56, 56)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(90, 6, 6)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] += dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(95, 42, 42)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT; // dwdot[OH]/dT

  // reaction 2: H2 + OH <=> H + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[6];
  k_f = 173.4 * exp(1.51 * logT - (1726.04299990077) * invT);
  dlnkfdT = 1.51 * invT + (1726.04299990077) * invT2;
  // reverse
  phi_r = sc[1] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[0] * inv_ge[6] * ge[1] * ge[9])
             : exp(g_RT[0] - g_RT[1] + g_RT[6] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[6]) + (h_RT[1] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[1] += q; // H
  wdot[6] -= q; // OH
  wdot[9] += q; // H2O
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] += dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 51, 51)] -= dqdci; // dwdot[OH]/d[H2]
  J[jacobian_entry<Precond, Csr>(9, 96, 93)] += dqdci; // dwdot[H2O]/d[H2]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] -= dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 97, 94)] += dqdci; // dwdot[H2O]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(90, 6, 6)] -= dqdci;    // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] += dqdci;  // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;  // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(135, 9, 9)] -= dqdci;     // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(136, 24, 24)] += dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] -= dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT;  // dwdot[H2O]/dT

  // reaction 3: 2 OH <=> H2O + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 0.03973 * exp(2.4 * logT - (-1061.7932156824) * invT);
  dlnkfdT = 2.4 * invT + (-1061.7932156824) * invT2;
  // reverse
  phi_r = sc[5] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[6] * inv_ge[6] * ge[5] * ge[9])
             : exp(-g_RT[5] + 2.000000 * g_RT[6] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[5] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;     // O
  wdot[6] -= 2 * q; // OH
  wdot[9] += q;     // H2O
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] += dqdci;      // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(81, 56, 56)] += -2 * dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(84, 101, 98)] += dqdci;     // dwdot[H2O]/d[O]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(95, 42, 42)] += dqdci;      // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += -2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;     // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(140, 45, 45)] += dqdci; // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] +=
    -2 * dqdci;                                            // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += -2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT;    // dwdot[H2O]/dT

  // reaction 12: H2 + O2 <=> H + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[11];
  k_f = 0.5916 * exp(2.433 * logT - (26923.251481251) * invT);
  dlnkfdT = 2.433 * invT + (26923.251481251) * invT2;
  // reverse
  phi_r = sc[1] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[8] * inv_ge[11] * ge[1])
             : exp(g_RT[0] - g_RT[1] - g_RT[8] + g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[11]) + (h_RT[1] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;  // H2
  wdot[1] += q;  // H
  wdot[8] += q;  // HO2
  wdot[11] -= q; // O2
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] += dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(8, 81, 81)] += dqdci;    // dwdot[HO2]/d[H2]
  J[jacobian_entry<Precond, Csr>(11, 126, 123)] -= dqdci; // dwdot[O2]/d[H2]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] -= dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 82, 82)] += dqdci;   // dwdot[HO2]/d[H]
  J[jacobian_entry<Precond, Csr>(26, 127, 124)] -= dqdci; // dwdot[O2]/d[H]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(120, 8, 8)] -= dqdci;     // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(121, 23, 23)] += dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] -= dqdci; // dwdot[O2]/d[HO2]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(165, 11, 11)] -= dqdci;   // dwdot[H2]/d[O2]
  J[jacobian_entry<Precond, Csr>(166, 26, 26)] += dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] += dqdci;   // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] -= dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] -= dqdT;  // dwdot[O2]/dT

  // reaction 14: H + HO2 <=> H2O + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[8];
  k_f = 3970000.0 * exp(-(337.660306977672) * invT);
  dlnkfdT = (337.660306977672) * invT2;
  // reverse
  phi_r = sc[5] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[8] * inv_ge[1] * ge[5] * ge[9])
             : exp(g_RT[1] - g_RT[5] + g_RT[8] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[8]) + (h_RT[5] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[5] += q; // O
  wdot[8] -= q; // HO2
  wdot[9] += q; // H2O
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] += dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 82, 82)] -= dqdci; // dwdot[HO2]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 97, 94)] += dqdci; // dwdot[H2O]/d[H]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(76, 20, 20)] -= dqdci;  // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] += dqdci;  // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(83, 86, 83)] -= dqdci;  // dwdot[HO2]/d[O]
  J[jacobian_entry<Precond, Csr>(84, 101, 98)] += dqdci; // dwdot[H2O]/d[O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(121, 23, 23)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(125, 44, 44)] += dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] -= dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(129, 104, 101)] += dqdci; // dwdot[H2O]/d[HO2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(136, 24, 24)] -= dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(140, 45, 45)] += dqdci;   // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(143, 90, 87)] -= dqdci;   // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] -= dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT;  // dwdot[H2O]/dT

  // reaction 15: H + HO2 <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[8];
  k_f = 74850000.0 * exp(-(148.449762382136) * invT);
  dlnkfdT = (148.449762382136) * invT2;
  // reverse
  phi_r = (sc[6] * sc[6]);
  Kc =
    (kc_fast ? (ge[6] * inv_ge[8] * ge[6] * inv_ge[1])
             : exp(g_RT[1] - 2.000000 * g_RT[6] + g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[8]) + (2.000000 * h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;     // H
  wdot[6] += 2 * q; // OH
  wdot[8] -= q;     // HO2
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;     // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] += 2 * dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 82, 82)] -= dqdci;     // dwdot[HO2]/d[H]
  dqdci = -k_r * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] -= dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] -= dqdci;     // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(121, 23, 23)] -= dqdci;     // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] -= dqdci;    // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;     // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] -= dqdT;     // dwdot[HO2]/dT

  // reaction 16: HO2 + O <=> O2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[8];
  k_f = 40000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[6] * sc[11];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[8] * ge[11] * inv_ge[5])
             : exp(g_RT[5] - g_RT[6] + g_RT[8] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[8]) + (h_RT[6] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] -= q;  // O
  wdot[6] += q;  // OH
  wdot[8] -= q;  // HO2
  wdot[11] += q; // O2
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(81, 56, 56)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(83, 86, 83)] -= dqdci;   // dwdot[HO2]/d[O]
  J[jacobian_entry<Precond, Csr>(86, 131, 128)] += dqdci; // dwdot[O2]/d[O]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(95, 42, 42)] -= dqdci;    // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] -= dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(101, 132, 129)] += dqdci; // dwdot[O2]/d[OH]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(125, 44, 44)] -= dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] -= dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] += dqdci; // dwdot[O2]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(170, 47, 47)] -= dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(171, 62, 62)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] -= dqdci;   // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] -= dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] += dqdT;  // dwdot[O2]/dT

  // reaction 17: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[8];
  k_f = 23750000.0 * exp(-(-251.609766749383) * invT);
  dlnkfdT = (-251.609766749383) * invT2;
  // reverse
  phi_r = sc[9] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[6] * ge[11] * inv_ge[8] * ge[9])
             : exp(g_RT[6] + g_RT[8] - g_RT[9] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[8]) + (h_RT[9] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[6] -= q;  // OH
  wdot[8] -= q;  // HO2
  wdot[9] += q;  // H2O
  wdot[11] += q; // O2
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] -= dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(101, 132, 129)] += dqdci; // dwdot[O2]/d[OH]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] -= dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(129, 104, 101)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] += dqdci; // dwdot[O2]/d[HO2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(143, 90, 87)] -= dqdci;   // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(146, 135, 132)] += dqdci; // dwdot[O2]/d[H2O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(171, 62, 62)] -= dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] -= dqdci;   // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(174, 107, 104)] += dqdci; // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] -= dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] += dqdT;  // dwdot[O2]/dT

  // reaction 18: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[8];
  k_f = 10000000000.0 * exp(-(8720.79451553361) * invT);
  dlnkfdT = (8720.79451553361) * invT2;
  // reverse
  phi_r = sc[9] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[6] * ge[11] * inv_ge[8] * ge[9])
             : exp(g_RT[6] + g_RT[8] - g_RT[9] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[8]) + (h_RT[9] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[6] -= q;  // OH
  wdot[8] -= q;  // HO2
  wdot[9] += q;  // H2O
  wdot[11] += q; // O2
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] -= dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(101, 132, 129)] += dqdci; // dwdot[O2]/d[OH]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] -= dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(129, 104, 101)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] += dqdci; // dwdot[O2]/d[HO2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(143, 90, 87)] -= dqdci;   // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(146, 135, 132)] += dqdci; // dwdot[O2]/d[H2O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(171, 62, 62)] -= dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] -= dqdci;   // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(174, 107, 104)] += dqdci; // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] -= dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] += dqdT;  // dwdot[O2]/dT

  // reaction 19: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[8] * sc[8]);
  k_f = 130000.0 * exp(-(-820.247839602988) * invT);
  dlnkfdT = (-820.247839602988) * invT2;
  // reverse
  phi_r = sc[11] * sc[12];
  Kc =
    (kc_fast ? (ge[11] * inv_ge[8] * inv_ge[8] * ge[12])
             : exp(2.000000 * g_RT[8] - g_RT[11] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[8]) + (h_RT[11] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[8] -= 2 * q; // HO2
  wdot[11] += q;    // O2
  wdot[12] += q;    // H2O2
  dqdci = +k_f * 2.000000 * sc[8];
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] +=
    -2 * dqdci;                                            // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(132, 149, 142)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] +=
    -2 * dqdci;                                            // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(177, 152, 144)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(188, 93, 90)] +=
    -2 * dqdci;                                            // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(191, 138, 135)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] +=
    dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] += dqdT;    // dwdot[H2O2]/dT

  // reaction 20: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[8] * sc[8]);
  k_f = 365800000.0 * exp(-(6038.63440198519) * invT);
  dlnkfdT = (6038.63440198519) * invT2;
  // reverse
  phi_r = sc[11] * sc[12];
  Kc =
    (kc_fast ? (ge[11] * inv_ge[8] * inv_ge[8] * ge[12])
             : exp(2.000000 * g_RT[8] - g_RT[11] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[8]) + (h_RT[11] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[8] -= 2 * q; // HO2
  wdot[11] += q;    // O2
  wdot[12] += q;    // H2O2
  dqdci = +k_f * 2.000000 * sc[8];
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] +=
    -2 * dqdci;                                            // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(132, 149, 142)] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] +=
    -2 * dqdci;                                            // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(177, 152, 144)] += dqdci; // dwdot[H2O2]/d[O2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(188, 93, 90)] +=
    -2 * dqdci;                                            // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(191, 138, 135)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] +=
    dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += -2 * dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] += dqdT;    // dwdot[H2O2]/dT

  // reaction 21: H + H2O2 <=> H2 + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[12];
  k_f = 6.05 * (T * T) * exp(-(2616.74157419358) * invT);
  dlnkfdT = 2 * invT + (2616.74157419358) * invT2;
  // reverse
  phi_r = sc[0] * sc[8];
  Kc =
    (kc_fast ? (ge[0] * ge[8] * inv_ge[12] * inv_ge[1])
             : exp(-g_RT[0] + g_RT[1] - g_RT[8] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[12]) + (h_RT[0] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[1] -= q;  // H
  wdot[8] += q;  // HO2
  wdot[12] -= q; // H2O2
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(8, 81, 81)] += dqdci;    // dwdot[HO2]/d[H2]
  J[jacobian_entry<Precond, Csr>(12, 141, 138)] -= dqdci; // dwdot[H2O2]/d[H2]
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 82, 82)] += dqdci;   // dwdot[HO2]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 142, 139)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(120, 8, 8)] += dqdci;     // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(121, 23, 23)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(132, 149, 142)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(180, 12, 12)] += dqdci; // dwdot[H2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(181, 27, 27)] -= dqdci; // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(188, 93, 90)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] += dqdT;   // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 22: H + H2O2 <=> H2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[12];
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  dlnkfdT = (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[6] * sc[9];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[12] * inv_ge[1] * ge[9])
             : exp(g_RT[1] - g_RT[6] - g_RT[9] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[12]) + (h_RT[6] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // H
  wdot[6] += q;  // OH
  wdot[9] += q;  // H2O
  wdot[12] -= q; // H2O2
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] += dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 97, 94)] += dqdci;   // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 142, 139)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] -= dqdci;    // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(102, 147, 141)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(136, 24, 24)] -= dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] += dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(147, 150, 143)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(181, 27, 27)] -= dqdci;   // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(186, 63, 63)] += dqdci;   // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(189, 108, 105)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 23: H2O2 + O <=> HO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[12];
  k_f = 9.63 * (T * T) * exp(-(1997.7815479901) * invT);
  dlnkfdT = 2 * invT + (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[6] * sc[8];
  Kc =
    (kc_fast ? (ge[6] * ge[8] * inv_ge[12] * inv_ge[5])
             : exp(g_RT[5] - g_RT[6] - g_RT[8] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[12]) + (h_RT[6] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] -= q;  // O
  wdot[6] += q;  // OH
  wdot[8] += q;  // HO2
  wdot[12] -= q; // H2O2
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(81, 56, 56)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(83, 86, 83)] += dqdci;   // dwdot[HO2]/d[O]
  J[jacobian_entry<Precond, Csr>(87, 146, 140)] -= dqdci; // dwdot[H2O2]/d[O]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(95, 42, 42)] -= dqdci;    // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] += dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(102, 147, 141)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(125, 44, 44)] -= dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(132, 149, 142)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(185, 48, 48)] -= dqdci; // dwdot[O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(186, 63, 63)] += dqdci; // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(188, 93, 90)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 24: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[12];
  k_f = 2000000.0 * exp(-(214.874740803973) * invT);
  dlnkfdT = (214.874740803973) * invT2;
  // reverse
  phi_r = sc[8] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[6] * ge[8] * inv_ge[12] * ge[9])
             : exp(g_RT[6] - g_RT[8] - g_RT[9] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[12]) + (h_RT[8] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[6] -= q;  // OH
  wdot[8] += q;  // HO2
  wdot[9] += q;  // H2O
  wdot[12] -= q; // H2O2
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] += dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(102, 147, 141)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(129, 104, 101)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(132, 149, 142)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(143, 90, 87)] += dqdci;   // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(147, 150, 143)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(186, 63, 63)] -= dqdci;   // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(188, 93, 90)] += dqdci;   // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(189, 108, 105)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 25: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[12];
  k_f = 2.67e+35 * exp(-7 * logT - (18921.0544595536) * invT);
  dlnkfdT = -7 * invT + (18921.0544595536) * invT2;
  // reverse
  phi_r = sc[8] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[6] * ge[8] * inv_ge[12] * ge[9])
             : exp(g_RT[6] - g_RT[8] - g_RT[9] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[12]) + (h_RT[8] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[6] -= q;  // OH
  wdot[8] += q;  // HO2
  wdot[9] += q;  // H2O
  wdot[12] -= q; // H2O2
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] += dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(102, 147, 141)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(129, 104, 101)] += dqdci; // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(132, 149, 142)] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(143, 90, 87)] += dqdci;   // dwdot[HO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(147, 150, 143)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(186, 63, 63)] -= dqdci;   // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(188, 93, 90)] += dqdci;   // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(189, 108, 105)] += dqdci; // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(192, 153, 145)] -=
    dqdci;                                                // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;   // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(222, 155, 146)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 27: CO + OH <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[10];
  k_f = 800000.0 * exp(0.14 * logT - (3699.67001028293) * invT);
  dlnkfdT = 0.14 * invT + (3699.67001028293) * invT2;
  // reverse
  phi_r = sc[1] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[6] * inv_ge[10] * ge[13] * ge[1])
             : exp(-g_RT[1] + g_RT[6] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[10]) + (h_RT[1] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[6] -= q;  // OH
  wdot[10] -= q; // CO
  wdot[13] += q; // CO2
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 112, 109)] -= dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(28, 157, 147)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] += dqdci;    // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(100, 117, 114)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(103, 162, 149)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(151, 25, 25)] += dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(156, 61, 61)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(163, 166, 152)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(196, 28, 28)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(201, 64, 64)] -= dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(205, 124, 121)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(208, 169, 154)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(223, 170, 155)] += dqdT;  // dwdot[CO2]/dT

  // reaction 28: CO + OH <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[10];
  k_f = 87840.0 * exp(0.03 * logT - (-8.05151253598025) * invT);
  dlnkfdT = 0.03 * invT + (-8.05151253598025) * invT2;
  // reverse
  phi_r = sc[1] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[6] * inv_ge[10] * ge[13] * ge[1])
             : exp(-g_RT[1] + g_RT[6] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[10]) + (h_RT[1] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[6] -= q;  // OH
  wdot[10] -= q; // CO
  wdot[13] += q; // CO2
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 52, 52)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 112, 109)] -= dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(28, 157, 147)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(91, 21, 21)] += dqdci;    // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(100, 117, 114)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(103, 162, 149)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(151, 25, 25)] += dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(156, 61, 61)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(163, 166, 152)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(196, 28, 28)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(201, 64, 64)] -= dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(205, 124, 121)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(208, 169, 154)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(223, 170, 155)] += dqdT;  // dwdot[CO2]/dT

  // reaction 29: CO + O2 <=> CO2 + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[10] * sc[11];
  k_f = 1119000.0 * exp(-(24003.5717478911) * invT);
  dlnkfdT = (24003.5717478911) * invT2;
  // reverse
  phi_r = sc[5] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[11] * inv_ge[10] * ge[13] * ge[5])
             : exp(-g_RT[5] + g_RT[10] + g_RT[11] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[11]) + (h_RT[5] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;  // O
  wdot[10] -= q; // CO
  wdot[11] -= q; // O2
  wdot[13] += q; // CO2
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(85, 116, 113)] -= dqdci; // dwdot[CO]/d[O]
  J[jacobian_entry<Precond, Csr>(86, 131, 128)] -= dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(88, 161, 148)] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(155, 46, 46)] += dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(161, 136, 133)] -= dqdci; // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(163, 166, 152)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(170, 47, 47)] += dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(175, 122, 119)] -= dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(178, 167, 153)] += dqdci; // dwdot[CO2]/d[O2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(200, 49, 49)] += dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(205, 124, 121)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(206, 139, 136)] -= dqdci; // dwdot[O2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(208, 169, 154)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] -= dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(223, 170, 155)] += dqdT;  // dwdot[CO2]/dT

  // reaction 30: CO + HO2 <=> CO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[8] * sc[10];
  k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
  dlnkfdT = (11574.0492704716) * invT2;
  // reverse
  phi_r = sc[6] * sc[13];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[8] * inv_ge[10] * ge[13])
             : exp(-g_RT[6] + g_RT[8] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[8] + h_RT[10]) + (h_RT[6] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[6] += q;  // OH
  wdot[8] -= q;  // HO2
  wdot[10] -= q; // CO
  wdot[13] += q; // CO2
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(98, 87, 84)] -= dqdci;    // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(100, 117, 114)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(103, 162, 149)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(126, 59, 59)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] -= dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(130, 119, 116)] -= dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(133, 164, 151)] += dqdci; // dwdot[CO2]/d[HO2]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(156, 61, 61)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(158, 91, 88)] -= dqdci;   // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(163, 166, 152)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(201, 64, 64)] += dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(203, 94, 91)] -= dqdci;   // dwdot[HO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(205, 124, 121)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(208, 169, 154)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] -= dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(223, 170, 155)] += dqdT;  // dwdot[CO2]/dT

  // reaction 31: H + HCO <=> CO + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[7];
  k_f = 120000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[0] * sc[10];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[7] * ge[10] * inv_ge[1])
             : exp(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[7]) + (h_RT[0] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[1] -= q;  // H
  wdot[7] -= q;  // HCO
  wdot[10] += q; // CO
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 15, 15)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(7, 66, 66)] -= dqdci;    // dwdot[HCO]/d[H2]
  J[jacobian_entry<Precond, Csr>(10, 111, 108)] += dqdci; // dwdot[CO]/d[H2]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(15, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 67, 67)] -= dqdci;   // dwdot[HCO]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 112, 109)] += dqdci; // dwdot[CO]/d[H]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(105, 7, 7)] += dqdci;     // dwdot[H2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(106, 22, 22)] -= dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci;   // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(115, 118, 115)] += dqdci; // dwdot[CO]/d[HCO]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(150, 10, 10)] += dqdci;   // dwdot[H2]/d[CO]
  J[jacobian_entry<Precond, Csr>(151, 25, 25)] -= dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(157, 76, 76)] -= dqdci;   // dwdot[HCO]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(210, 14, 14)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;    // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] += dqdT;  // dwdot[CO]/dT

  // reaction 32: HCO + O <=> CO + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[7];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[6] * sc[10];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[7] * ge[10] * inv_ge[5])
             : exp(g_RT[5] - g_RT[6] + g_RT[7] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[7]) + (h_RT[6] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] -= q;  // O
  wdot[6] += q;  // OH
  wdot[7] -= q;  // HCO
  wdot[10] += q; // CO
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(81, 56, 56)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(82, 71, 71)] -= dqdci;   // dwdot[HCO]/d[O]
  J[jacobian_entry<Precond, Csr>(85, 116, 113)] += dqdci; // dwdot[CO]/d[O]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(95, 42, 42)] -= dqdci;    // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] += dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(97, 72, 72)] -= dqdci;    // dwdot[HCO]/d[OH]
  J[jacobian_entry<Precond, Csr>(100, 117, 114)] += dqdci; // dwdot[CO]/d[OH]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(110, 43, 43)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(111, 58, 58)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci;   // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(115, 118, 115)] += dqdci; // dwdot[CO]/d[HCO]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(155, 46, 46)] -= dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(156, 61, 61)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(157, 76, 76)] -= dqdci;   // dwdot[HCO]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;    // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] += dqdT;  // dwdot[CO]/dT

  // reaction 33: HCO + O <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[7];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[1] * inv_ge[5] * ge[13])
             : exp(-g_RT[1] + g_RT[5] + g_RT[7] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[7]) + (h_RT[1] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[5] -= q;  // O
  wdot[7] -= q;  // HCO
  wdot[13] += q; // CO2
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(16, 16, 16)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 67, 67)] -= dqdci;   // dwdot[HCO]/d[H]
  J[jacobian_entry<Precond, Csr>(28, 157, 147)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(76, 20, 20)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(80, 41, 41)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(82, 71, 71)] -= dqdci;   // dwdot[HCO]/d[O]
  J[jacobian_entry<Precond, Csr>(88, 161, 148)] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(106, 22, 22)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(110, 43, 43)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci;   // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(118, 163, 150)] += dqdci; // dwdot[CO2]/d[HCO]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(196, 28, 28)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(200, 49, 49)] -= dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(202, 79, 79)] -= dqdci;   // dwdot[HCO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(208, 169, 154)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(211, 29, 29)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(215, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;    // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(223, 170, 155)] += dqdT;  // dwdot[CO2]/dT

  // reaction 34: HCO + OH <=> CO + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[7];
  k_f = 30200000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[9] * sc[10];
  Kc =
    (kc_fast ? (inv_ge[6] * inv_ge[7] * ge[10] * ge[9])
             : exp(g_RT[6] + g_RT[7] - g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[7]) + (h_RT[9] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[6] -= q;  // OH
  wdot[7] -= q;  // HCO
  wdot[9] += q;  // H2O
  wdot[10] += q; // CO
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(96, 57, 57)] -= dqdci;    // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(97, 72, 72)] -= dqdci;    // dwdot[HCO]/d[OH]
  J[jacobian_entry<Precond, Csr>(99, 102, 99)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(100, 117, 114)] += dqdci; // dwdot[CO]/d[OH]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(111, 58, 58)] -= dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci;   // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(114, 103, 100)] += dqdci; // dwdot[H2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(115, 118, 115)] += dqdci; // dwdot[CO]/d[HCO]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(141, 60, 60)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(142, 75, 75)] -= dqdci;   // dwdot[HCO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(144, 105, 102)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(145, 120, 117)] += dqdci; // dwdot[CO]/d[H2O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(156, 61, 61)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(157, 76, 76)] -= dqdci;   // dwdot[HCO]/d[CO]
  J[jacobian_entry<Precond, Csr>(159, 106, 103)] += dqdci; // dwdot[H2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(216, 65, 65)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;    // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(219, 110, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] += dqdT;  // dwdot[CO]/dT

  // reaction 37: HCO + O2 <=> CO + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[7] * sc[11];
  k_f = 12040.0 * exp(0.807 * logT - (-365.840600853603) * invT);
  dlnkfdT = 0.807 * invT + (-365.840600853603) * invT2;
  // reverse
  phi_r = sc[8] * sc[10];
  Kc =
    (kc_fast ? (inv_ge[11] * ge[8] * inv_ge[7] * ge[10])
             : exp(g_RT[7] - g_RT[8] - g_RT[10] + g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[11]) + (h_RT[8] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] -= q;  // HCO
  wdot[8] += q;  // HO2
  wdot[10] += q; // CO
  wdot[11] -= q; // O2
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(112, 73, 73)] -= dqdci;   // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(113, 88, 85)] += dqdci;   // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(115, 118, 115)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(116, 133, 130)] -= dqdci; // dwdot[O2]/d[HCO]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(127, 74, 74)] -= dqdci;   // dwdot[HCO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(128, 89, 86)] += dqdci;   // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(130, 119, 116)] += dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(131, 134, 131)] -= dqdci; // dwdot[O2]/d[HO2]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(157, 76, 76)] -= dqdci;   // dwdot[HCO]/d[CO]
  J[jacobian_entry<Precond, Csr>(158, 91, 88)] += dqdci;   // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(160, 121, 118)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(161, 136, 133)] -= dqdci; // dwdot[O2]/d[CO]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(172, 77, 77)] -= dqdci;   // dwdot[HCO]/d[O2]
  J[jacobian_entry<Precond, Csr>(173, 92, 89)] += dqdci;   // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(175, 122, 119)] += dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(176, 137, 134)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(217, 80, 80)] -= dqdT;    // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(218, 95, 92)] += dqdT;    // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(220, 125, 122)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(221, 140, 137)] -= dqdT;  // dwdot[O2]/dT

  amrex::Real c_R[14], dcRdT[14], e_RT[14];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 14; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 14; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[14];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[29];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[31];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[33];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[35];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[50];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[65];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[80];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[92];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[107];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[122];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[137];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[146];
      dehmixdT += invT * (c_R[13] - eh_RT[13]) * wdot[13] + eh_RT[13] * J[155];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[14];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[29];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[31];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[33];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[35];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[50];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[65];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[80];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[95];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[110];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[125];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[140];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[155];
      dehmixdT += invT * (c_R[13] - eh_RT[13]) * wdot[13] + eh_RT[13] * J[170];
    }
  } else {
    for (int k = 0; k < 14; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[210 + k];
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
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[5] * J[36];
      dehmixdc += eh_RT[6] * J[51];
      dehmixdc += eh_RT[7] * J[66];
      dehmixdc += eh_RT[8] * J[81];
      dehmixdc += eh_RT[9] * J[93];
      dehmixdc += eh_RT[10] * J[108];
      dehmixdc += eh_RT[11] * J[123];
      dehmixdc += eh_RT[12] * J[138];
      J[156] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[5] * J[37];
      dehmixdc += eh_RT[6] * J[52];
      dehmixdc += eh_RT[7] * J[67];
      dehmixdc += eh_RT[8] * J[82];
      dehmixdc += eh_RT[9] * J[94];
      dehmixdc += eh_RT[10] * J[109];
      dehmixdc += eh_RT[11] * J[124];
      dehmixdc += eh_RT[12] * J[139];
      dehmixdc += eh_RT[13] * J[147];
      J[157] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[30];
      dehmixdc += eh_RT[5] * J[38];
      dehmixdc += eh_RT[6] * J[53];
      dehmixdc += eh_RT[7] * J[68];
      dehmixdc += eh_RT[9] * J[95];
      dehmixdc += eh_RT[10] * J[110];
      dehmixdc += eh_RT[11] * J[125];
      J[158] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[3] * J[32];
      dehmixdc += eh_RT[5] * J[39];
      dehmixdc += eh_RT[6] * J[54];
      dehmixdc += eh_RT[7] * J[69];
      dehmixdc += eh_RT[9] * J[96];
      dehmixdc += eh_RT[10] * J[111];
      dehmixdc += eh_RT[11] * J[126];
      J[159] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[4] * J[34];
      dehmixdc += eh_RT[5] * J[40];
      dehmixdc += eh_RT[6] * J[55];
      dehmixdc += eh_RT[7] * J[70];
      dehmixdc += eh_RT[9] * J[97];
      dehmixdc += eh_RT[10] * J[112];
      dehmixdc += eh_RT[11] * J[127];
      J[160] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[5] * J[41];
      dehmixdc += eh_RT[6] * J[56];
      dehmixdc += eh_RT[7] * J[71];
      dehmixdc += eh_RT[8] * J[83];
      dehmixdc += eh_RT[9] * J[98];
      dehmixdc += eh_RT[10] * J[113];
      dehmixdc += eh_RT[11] * J[128];
      dehmixdc += eh_RT[12] * J[140];
      dehmixdc += eh_RT[13] * J[148];
      J[161] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[5] * J[42];
      dehmixdc += eh_RT[6] * J[57];
      dehmixdc += eh_RT[7] * J[72];
      dehmixdc += eh_RT[8] * J[84];
      dehmixdc += eh_RT[9] * J[99];
      dehmixdc += eh_RT[10] * J[114];
      dehmixdc += eh_RT[11] * J[129];
      dehmixdc += eh_RT[12] * J[141];
      dehmixdc += eh_RT[13] * J[149];
      J[162] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[5] * J[43];
      dehmixdc += eh_RT[6] * J[58];
      dehmixdc += eh_RT[7] * J[73];
      dehmixdc += eh_RT[8] * J[85];
      dehmixdc += eh_RT[9] * J[100];
      dehmixdc += eh_RT[10] * J[115];
      dehmixdc += eh_RT[11] * J[130];
      dehmixdc += eh_RT[13] * J[150];
      J[163] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[5] * J[44];
      dehmixdc += eh_RT[6] * J[59];
      dehmixdc += eh_RT[7] * J[74];
      dehmixdc += eh_RT[8] * J[86];
      dehmixdc += eh_RT[9] * J[101];
      dehmixdc += eh_RT[10] * J[116];
      dehmixdc += eh_RT[11] * J[131];
      dehmixdc += eh_RT[12] * J[142];
      dehmixdc += eh_RT[13] * J[151];
      J[164] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[5] * J[45];
      dehmixdc += eh_RT[6] * J[60];
      dehmixdc += eh_RT[7] * J[75];
      dehmixdc += eh_RT[8] * J[87];
      dehmixdc += eh_RT[9] * J[102];
      dehmixdc += eh_RT[10] * J[117];
      dehmixdc += eh_RT[11] * J[132];
      dehmixdc += eh_RT[12] * J[143];
      J[165] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[5] * J[46];
      dehmixdc += eh_RT[6] * J[61];
      dehmixdc += eh_RT[7] * J[76];
      dehmixdc += eh_RT[8] * J[88];
      dehmixdc += eh_RT[9] * J[103];
      dehmixdc += eh_RT[10] * J[118];
      dehmixdc += eh_RT[11] * J[133];
      dehmixdc += eh_RT[13] * J[152];
      J[166] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[5] * J[47];
      dehmixdc += eh_RT[6] * J[62];
      dehmixdc += eh_RT[7] * J[77];
      dehmixdc += eh_RT[8] * J[89];
      dehmixdc += eh_RT[9] * J[104];
      dehmixdc += eh_RT[10] * J[119];
      dehmixdc += eh_RT[11] * J[134];
      dehmixdc += eh_RT[12] * J[144];
      dehmixdc += eh_RT[13] * J[153];
      J[167] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[27];
      dehmixdc += eh_RT[5] * J[48];
      dehmixdc += eh_RT[6] * J[63];
      dehmixdc += eh_RT[7] * J[78];
      dehmixdc += eh_RT[8] * J[90];
      dehmixdc += eh_RT[9] * J[105];
      dehmixdc += eh_RT[10] * J[120];
      dehmixdc += eh_RT[11] * J[135];
      dehmixdc += eh_RT[12] * J[145];
      J[168] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[13];
      dehmixdc += eh_RT[1] * J[28];
      dehmixdc += eh_RT[5] * J[49];
      dehmixdc += eh_RT[6] * J[64];
      dehmixdc += eh_RT[7] * J[79];
      dehmixdc += eh_RT[8] * J[91];
      dehmixdc += eh_RT[9] * J[106];
      dehmixdc += eh_RT[10] * J[121];
      dehmixdc += eh_RT[11] * J[136];
      dehmixdc += eh_RT[13] * J[154];
      J[169] = tmp2 * c_R[13] - tmp3 * dehmixdc;
      // dTdot/dT
      J[170] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[15];
      dehmixdc += eh_RT[5] * J[36];
      dehmixdc += eh_RT[6] * J[51];
      dehmixdc += eh_RT[7] * J[66];
      dehmixdc += eh_RT[8] * J[81];
      dehmixdc += eh_RT[9] * J[96];
      dehmixdc += eh_RT[10] * J[111];
      dehmixdc += eh_RT[11] * J[126];
      dehmixdc += eh_RT[12] * J[141];
      dehmixdc += eh_RT[13] * J[156];
      J[171] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[16];
      dehmixdc += eh_RT[5] * J[37];
      dehmixdc += eh_RT[6] * J[52];
      dehmixdc += eh_RT[7] * J[67];
      dehmixdc += eh_RT[8] * J[82];
      dehmixdc += eh_RT[9] * J[97];
      dehmixdc += eh_RT[10] * J[112];
      dehmixdc += eh_RT[11] * J[127];
      dehmixdc += eh_RT[12] * J[142];
      dehmixdc += eh_RT[13] * J[157];
      J[172] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[30];
      dehmixdc += eh_RT[5] * J[38];
      dehmixdc += eh_RT[6] * J[53];
      dehmixdc += eh_RT[7] * J[68];
      dehmixdc += eh_RT[8] * J[83];
      dehmixdc += eh_RT[9] * J[98];
      dehmixdc += eh_RT[10] * J[113];
      dehmixdc += eh_RT[11] * J[128];
      dehmixdc += eh_RT[12] * J[143];
      dehmixdc += eh_RT[13] * J[158];
      J[173] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[3] * J[32];
      dehmixdc += eh_RT[5] * J[39];
      dehmixdc += eh_RT[6] * J[54];
      dehmixdc += eh_RT[7] * J[69];
      dehmixdc += eh_RT[8] * J[84];
      dehmixdc += eh_RT[9] * J[99];
      dehmixdc += eh_RT[10] * J[114];
      dehmixdc += eh_RT[11] * J[129];
      dehmixdc += eh_RT[12] * J[144];
      dehmixdc += eh_RT[13] * J[159];
      J[174] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[4] * J[34];
      dehmixdc += eh_RT[5] * J[40];
      dehmixdc += eh_RT[6] * J[55];
      dehmixdc += eh_RT[7] * J[70];
      dehmixdc += eh_RT[8] * J[85];
      dehmixdc += eh_RT[9] * J[100];
      dehmixdc += eh_RT[10] * J[115];
      dehmixdc += eh_RT[11] * J[130];
      dehmixdc += eh_RT[12] * J[145];
      dehmixdc += eh_RT[13] * J[160];
      J[175] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[5] * J[41];
      dehmixdc += eh_RT[6] * J[56];
      dehmixdc += eh_RT[7] * J[71];
      dehmixdc += eh_RT[8] * J[86];
      dehmixdc += eh_RT[9] * J[101];
      dehmixdc += eh_RT[10] * J[116];
      dehmixdc += eh_RT[11] * J[131];
      dehmixdc += eh_RT[12] * J[146];
      dehmixdc += eh_RT[13] * J[161];
      J[176] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[5] * J[42];
      dehmixdc += eh_RT[6] * J[57];
      dehmixdc += eh_RT[7] * J[72];
      dehmixdc += eh_RT[8] * J[87];
      dehmixdc += eh_RT[9] * J[102];
      dehmixdc += eh_RT[10] * J[117];
      dehmixdc += eh_RT[11] * J[132];
      dehmixdc += eh_RT[12] * J[147];
      dehmixdc += eh_RT[13] * J[162];
      J[177] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[5] * J[43];
      dehmixdc += eh_RT[6] * J[58];
      dehmixdc += eh_RT[7] * J[73];
      dehmixdc += eh_RT[8] * J[88];
      dehmixdc += eh_RT[9] * J[103];
      dehmixdc += eh_RT[10] * J[118];
      dehmixdc += eh_RT[11] * J[133];
      dehmixdc += eh_RT[12] * J[148];
      dehmixdc += eh_RT[13] * J[163];
      J[178] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[5] * J[44];
      dehmixdc += eh_RT[6] * J[59];
      dehmixdc += eh_RT[7] * J[74];
      dehmixdc += eh_RT[8] * J[89];
      dehmixdc += eh_RT[9] * J[104];
      dehmixdc += eh_RT[10] * J[119];
      dehmixdc += eh_RT[11] * J[134];
      dehmixdc += eh_RT[12] * J[149];
      dehmixdc += eh_RT[13] * J[164];
      J[179] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[5] * J[45];
      dehmixdc += eh_RT[6] * J[60];
      dehmixdc += eh_RT[7] * J[75];
      dehmixdc += eh_RT[8] * J[90];
      dehmixdc += eh_RT[9] * J[105];
      dehmixdc += eh_RT[10] * J[120];
      dehmixdc += eh_RT[11] * J[135];
      dehmixdc += eh_RT[12] * J[150];
      dehmixdc += eh_RT[13] * J[165];
      J[180] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[5] * J[46];
      dehmixdc += eh_RT[6] * J[61];
      dehmixdc += eh_RT[7] * J[76];
      dehmixdc += eh_RT[8] * J[91];
      dehmixdc += eh_RT[9] * J[106];
      dehmixdc += eh_RT[10] * J[121];
      dehmixdc += eh_RT[11] * J[136];
      dehmixdc += eh_RT[12] * J[151];
      dehmixdc += eh_RT[13] * J[166];
      J[181] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[5] * J[47];
      dehmixdc += eh_RT[6] * J[62];
      dehmixdc += eh_RT[7] * J[77];
      dehmixdc += eh_RT[8] * J[92];
      dehmixdc += eh_RT[9] * J[107];
      dehmixdc += eh_RT[10] * J[122];
      dehmixdc += eh_RT[11] * J[137];
      dehmixdc += eh_RT[12] * J[152];
      dehmixdc += eh_RT[13] * J[167];
      J[182] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[27];
      dehmixdc += eh_RT[5] * J[48];
      dehmixdc += eh_RT[6] * J[63];
      dehmixdc += eh_RT[7] * J[78];
      dehmixdc += eh_RT[8] * J[93];
      dehmixdc += eh_RT[9] * J[108];
      dehmixdc += eh_RT[10] * J[123];
      dehmixdc += eh_RT[11] * J[138];
      dehmixdc += eh_RT[12] * J[153];
      dehmixdc += eh_RT[13] * J[168];
      J[183] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[13];
      dehmixdc += eh_RT[1] * J[28];
      dehmixdc += eh_RT[5] * J[49];
      dehmixdc += eh_RT[6] * J[64];
      dehmixdc += eh_RT[7] * J[79];
      dehmixdc += eh_RT[8] * J[94];
      dehmixdc += eh_RT[9] * J[109];
      dehmixdc += eh_RT[10] * J[124];
      dehmixdc += eh_RT[11] * J[139];
      dehmixdc += eh_RT[12] * J[154];
      dehmixdc += eh_RT[13] * J[169];
      J[184] = tmp2 * c_R[13] - tmp3 * dehmixdc;
      // dTdot/dT
      J[185] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 14; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 14; ++m) {
        dehmixdc += eh_RT[m] * J[k * 15 + m];
      }
      J[k * 15 + 14] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[224] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
constexpr int NUM_PRECOND_JAC_ENTRIES = 171;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[16] = {0,  15, 30,  32,  34,  36,  51,  66,
                          81, 93, 108, 123, 138, 147, 156, 171};
  constexpr int ci[171] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 2,  14, 3,  14, 4,  14, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 0,  1,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 0,  1,  5,  6,  8,  9,  11, 12, 14, 1,  5,  6,  7,  8,
    10, 11, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14};
  for (int i = 0; i < 16; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 171; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[14];

  for (int k = 0; k < 14; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 14; k++) {
    J[210 + k] *= 1.e-6;
    J[k * 15 + 14] *= 1.e6;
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
constexpr int NUM_JAC_ENTRIES = 186;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[16] = {0,  15, 30,  32,  34,  36,  51,  66,
                          81, 96, 111, 126, 141, 156, 171, 186};
  constexpr int ci[186] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 2,  14, 3,  14, 4,  14, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
    14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,
    7,  8,  9,  10, 11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
    11, 12, 13, 14, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14};
  for (int i = 0; i < 16; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 186; ++i) {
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
  amrex::Real c[14];

  for (int k = 0; k < 14; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 14; k++) {
    J[210 + k] *= 1.e-6;
    J[k * 15 + 14] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 59;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 4270;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 14;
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
  EPS[0] = 3.80000000E+01;
  EPS[1] = 1.45000000E+02;
  EPS[2] = 1.36500000E+02;
  EPS[3] = 9.75300000E+01;
  EPS[4] = 1.02000000E+01;
  EPS[5] = 8.00000000E+01;
  EPS[6] = 8.00000000E+01;
  EPS[7] = 4.98000000E+02;
  EPS[8] = 1.07400000E+02;
  EPS[9] = 5.72400000E+02;
  EPS[10] = 9.81000000E+01;
  EPS[11] = 1.07400000E+02;
  EPS[12] = 1.07400000E+02;
  EPS[13] = 2.44000000E+02;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.92000000E+00;
  SIG[1] = 2.05000000E+00;
  SIG[2] = 3.33000000E+00;
  SIG[3] = 3.62100000E+00;
  SIG[4] = 2.57600000E+00;
  SIG[5] = 2.75000000E+00;
  SIG[6] = 2.75000000E+00;
  SIG[7] = 3.59000000E+00;
  SIG[8] = 3.45800000E+00;
  SIG[9] = 2.60500000E+00;
  SIG[10] = 3.65000000E+00;
  SIG[11] = 3.45800000E+00;
  SIG[12] = 3.45800000E+00;
  SIG[13] = 3.76300000E+00;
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
  DIP[5] = 0.00000000E+00;
  DIP[6] = 0.00000000E+00;
  DIP[7] = 0.00000000E+00;
  DIP[8] = 0.00000000E+00;
  DIP[9] = 1.84400000E+00;
  DIP[10] = 0.00000000E+00;
  DIP[11] = 0.00000000E+00;
  DIP[12] = 0.00000000E+00;
  DIP[13] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 7.90000000E-01;
  POL[1] = 0.00000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 1.76000000E+00;
  POL[4] = 0.00000000E+00;
  POL[5] = 0.00000000E+00;
  POL[6] = 0.00000000E+00;
  POL[7] = 0.00000000E+00;
  POL[8] = 0.00000000E+00;
  POL[9] = 0.00000000E+00;
  POL[10] = 1.95000000E+00;
  POL[11] = 1.60000000E+00;
  POL[12] = 0.00000000E+00;
  POL[13] = 2.65000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 2.80000000E+02;
  ZROT[1] = 0.00000000E+00;
  ZROT[2] = 0.00000000E+00;
  ZROT[3] = 4.00000000E+00;
  ZROT[4] = 0.00000000E+00;
  ZROT[5] = 0.00000000E+00;
  ZROT[6] = 0.00000000E+00;
  ZROT[7] = 0.00000000E+00;
  ZROT[8] = 1.00000000E+00;
  ZROT[9] = 4.00000000E+00;
  ZROT[10] = 1.80000000E+00;
  ZROT[11] = 3.80000000E+00;
  ZROT[12] = 3.80000000E+00;
  ZROT[13] = 2.10000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 1;
  NLIN[1] = 0;
  NLIN[2] = 0;
  NLIN[3] = 1;
  NLIN[4] = 0;
  NLIN[5] = 0;
  NLIN[6] = 1;
  NLIN[7] = 2;
  NLIN[8] = 2;
  NLIN[9] = 2;
  NLIN[10] = 1;
  NLIN[11] = 1;
  NLIN[12] = 2;
  NLIN[13] = 1;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -1.36873857E+01;
  COFETA[1] = 9.35842797E-01;
  COFETA[2] = -4.02427518E-02;
  COFETA[3] = 1.84930670E-03;
  COFETA[4] = -2.04335191E+01;
  COFETA[5] = 3.65432323E+00;
  COFETA[6] = -3.96630401E-01;
  COFETA[7] = 1.74218970E-02;
  COFETA[8] = -1.90935436E+01;
  COFETA[9] = 3.48365884E+00;
  COFETA[10] = -3.75660714E-01;
  COFETA[11] = 1.65658909E-02;
  COFETA[12] = -1.66091126E+01;
  COFETA[13] = 2.40153089E+00;
  COFETA[14] = -2.35164458E-01;
  COFETA[15] = 1.04818039E-02;
  COFETA[16] = -1.16661145E+01;
  COFETA[17] = 4.36188811E-01;
  COFETA[18] = 2.54310947E-02;
  COFETA[19] = -9.36781736E-04;
  COFETA[20] = -1.50812536E+01;
  COFETA[21] = 1.91607901E+00;
  COFETA[22] = -1.71255574E-01;
  COFETA[23] = 7.67841973E-03;
  COFETA[24] = -1.50507042E+01;
  COFETA[25] = 1.91607901E+00;
  COFETA[26] = -1.71255574E-01;
  COFETA[27] = 7.67841973E-03;
  COFETA[28] = -1.95158773E+01;
  COFETA[29] = 2.57529286E+00;
  COFETA[30] = -1.52695010E-01;
  COFETA[31] = 2.72072746E-03;
  COFETA[32] = -1.71329464E+01;
  COFETA[33] = 2.66837001E+00;
  COFETA[34] = -2.69879084E-01;
  COFETA[35] = 1.19874371E-02;
  COFETA[36] = -1.12258781E+01;
  COFETA[37] = -1.05997681E+00;
  COFETA[38] = 3.71615427E-01;
  COFETA[39] = -2.15736840E-02;
  COFETA[40] = -1.66554379E+01;
  COFETA[41] = 2.41275472E+00;
  COFETA[42] = -2.36590412E-01;
  COFETA[43] = 1.05422004E-02;
  COFETA[44] = -1.71484544E+01;
  COFETA[45] = 2.66837001E+00;
  COFETA[46] = -2.69879084E-01;
  COFETA[47] = 1.19874371E-02;
  COFETA[48] = -1.71179050E+01;
  COFETA[49] = 2.66837001E+00;
  COFETA[50] = -2.69879084E-01;
  COFETA[51] = 1.19874371E-02;
  COFETA[52] = -2.38575564E+01;
  COFETA[53] = 5.07472310E+00;
  COFETA[54] = -5.63400391E-01;
  COFETA[55] = 2.39279367E-02;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = 8.43271753E+00;
  COFLAM[1] = -1.66935217E-01;
  COFLAM[2] = 7.99823241E-02;
  COFLAM[3] = -1.27814832E-03;
  COFLAM[4] = -8.83638455E-01;
  COFLAM[5] = 3.65432323E+00;
  COFLAM[6] = -3.96630401E-01;
  COFLAM[7] = 1.74218970E-02;
  COFLAM[8] = -3.22332336E+00;
  COFLAM[9] = 3.48365884E+00;
  COFLAM[10] = -3.75660714E-01;
  COFLAM[11] = 1.65658909E-02;
  COFLAM[12] = 1.15083669E+01;
  COFLAM[13] = -2.88590379E+00;
  COFLAM[14] = 5.49477563E-01;
  COFLAM[15] = -2.71842677E-02;
  COFLAM[16] = 6.50478968E+00;
  COFLAM[17] = 4.36188811E-01;
  COFLAM[18] = 2.54310947E-02;
  COFLAM[19] = -9.36781736E-04;
  COFLAM[20] = 1.70406900E+00;
  COFLAM[21] = 1.91607901E+00;
  COFLAM[22] = -1.71255574E-01;
  COFLAM[23] = 7.67841973E-03;
  COFLAM[24] = 1.35520564E+01;
  COFLAM[25] = -3.02212523E+00;
  COFLAM[26] = 5.08752163E-01;
  COFLAM[27] = -2.24782792E-02;
  COFLAM[28] = 6.12050459E+00;
  COFLAM[29] = -2.06001330E+00;
  COFLAM[30] = 5.99425394E-01;
  COFLAM[31] = -3.56052319E-02;
  COFLAM[32] = 9.69658256E-01;
  COFLAM[33] = 1.40142922E+00;
  COFLAM[34] = -2.42219154E-02;
  COFLAM[35] = -1.01745181E-03;
  COFLAM[36] = 2.14323049E+01;
  COFLAM[37] = -8.11752651E+00;
  COFLAM[38] = 1.40569224E+00;
  COFLAM[39] = -6.99854940E-02;
  COFLAM[40] = 1.07693097E+01;
  COFLAM[41] = -2.63761853E+00;
  COFLAM[42] = 5.22230696E-01;
  COFLAM[43] = -2.62543565E-02;
  COFLAM[44] = -7.71495843E-01;
  COFLAM[45] = 2.40932659E+00;
  COFLAM[46] = -2.05632349E-01;
  COFLAM[47] = 8.61076452E-03;
  COFLAM[48] = 9.15025406E-01;
  COFLAM[49] = 1.30721840E+00;
  COFLAM[50] = 1.94616266E-02;
  COFLAM[51] = -4.38496844E-03;
  COFLAM[52] = -1.15090990E+01;
  COFLAM[53] = 5.96351283E+00;
  COFLAM[54] = -5.83372723E-01;
  COFLAM[55] = 2.12079443E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -1.01101572E+01;
  COFD[1] = 2.09734978E+00;
  COFD[2] = -6.15187222E-02;
  COFD[3] = 2.84073834E-03;
  COFD[4] = -1.13693074E+01;
  COFD[5] = 2.74859310E+00;
  COFD[6] = -1.45420669E-01;
  COFD[7] = 6.43551166E-03;
  COFD[8] = -1.48105771E+01;
  COFD[9] = 4.22717376E+00;
  COFD[10] = -3.34321453E-01;
  COFD[11] = 1.44958512E-02;
  COFD[12] = -1.22696976E+01;
  COFD[13] = 2.71973743E+00;
  COFD[14] = -1.41866042E-01;
  COFD[15] = 6.28973630E-03;
  COFD[16] = -1.55286958E+01;
  COFD[17] = 4.17327361E+00;
  COFD[18] = -3.28126652E-01;
  COFD[19] = 1.42616392E-02;
  COFD[20] = -1.72698193E+01;
  COFD[21] = 4.10517459E+00;
  COFD[22] = -3.19864222E-01;
  COFD[23] = 1.39281841E-02;
  COFD[24] = -1.15142749E+01;
  COFD[25] = 2.39129029E+00;
  COFD[26] = -9.74011757E-02;
  COFD[27] = 4.27981872E-03;
  COFD[28] = -1.43969980E+01;
  COFD[29] = 3.71538010E+00;
  COFD[30] = -2.69985830E-01;
  COFD[31] = 1.17938854E-02;
  COFD[32] = -1.60991413E+01;
  COFD[33] = 3.67608716E+00;
  COFD[34] = -2.65562756E-01;
  COFD[35] = 1.16312092E-02;
  COFD[36] = -1.50325607E+01;
  COFD[37] = 3.27500874E+00;
  COFD[38] = -2.13985695E-01;
  COFD[39] = 9.41658443E-03;
  COFD[40] = -9.84296255E+00;
  COFD[41] = 2.04744784E+00;
  COFD[42] = -5.86375202E-02;
  COFD[43] = 2.90007685E-03;
  COFD[44] = -9.58577512E+00;
  COFD[45] = 2.11986284E+00;
  COFD[46] = -6.47547344E-02;
  COFD[47] = 2.99558037E-03;
  COFD[48] = -1.07010539E+01;
  COFD[49] = 2.06684208E+00;
  COFD[50] = -5.71223136E-02;
  COFD[51] = 2.62981464E-03;
  COFD[52] = -1.03264318E+01;
  COFD[53] = 1.88664573E+00;
  COFD[54] = -3.17337542E-02;
  COFD[55] = 1.43891672E-03;
  COFD[56] = -8.13566391E+00;
  COFD[57] = 1.31178477E+00;
  COFD[58] = 4.78944841E-02;
  COFD[59] = -2.18745932E-03;
  COFD[60] = -1.08817111E+01;
  COFD[61] = 2.26860923E+00;
  COFD[62] = -8.09985700E-02;
  COFD[63] = 3.54612755E-03;
  COFD[64] = -1.34330593E+01;
  COFD[65] = 3.48645367E+00;
  COFD[66] = -2.40933383E-01;
  COFD[67] = 1.05632226E-02;
  COFD[68] = -1.49172663E+01;
  COFD[69] = 3.39658043E+00;
  COFD[70] = -2.29111919E-01;
  COFD[71] = 1.00439169E-02;
  COFD[72] = -1.40128425E+01;
  COFD[73] = 3.04430574E+00;
  COFD[74] = -1.83804326E-01;
  COFD[75] = 8.09903794E-03;
  COFD[76] = -9.74958685E+00;
  COFD[77] = 1.79501641E+00;
  COFD[78] = -1.86884086E-02;
  COFD[79] = 8.23011210E-04;
  COFD[80] = -1.31771458E+01;
  COFD[81] = 2.89024134E+00;
  COFD[82] = -1.64297275E-01;
  COFD[83] = 7.27546966E-03;
  COFD[84] = -1.08850385E+01;
  COFD[85] = 2.26860923E+00;
  COFD[86] = -8.09985700E-02;
  COFD[87] = 3.54612755E-03;
  COFD[88] = -1.34348189E+01;
  COFD[89] = 3.48645367E+00;
  COFD[90] = -2.40933383E-01;
  COFD[91] = 1.05632226E-02;
  COFD[92] = -1.49388877E+01;
  COFD[93] = 3.39658043E+00;
  COFD[94] = -2.29111919E-01;
  COFD[95] = 1.00439169E-02;
  COFD[96] = -1.40320699E+01;
  COFD[97] = 3.04430574E+00;
  COFD[98] = -1.83804326E-01;
  COFD[99] = 8.09903794E-03;
  COFD[100] = -9.75555266E+00;
  COFD[101] = 1.79501641E+00;
  COFD[102] = -1.86884086E-02;
  COFD[103] = 8.23011210E-04;
  COFD[104] = -1.31921872E+01;
  COFD[105] = 2.89024134E+00;
  COFD[106] = -1.64297275E-01;
  COFD[107] = 7.27546966E-03;
  COFD[108] = -1.32076952E+01;
  COFD[109] = 2.89024134E+00;
  COFD[110] = -1.64297275E-01;
  COFD[111] = 7.27546966E-03;
  COFD[112] = -1.60922262E+01;
  COFD[113] = 4.12239975E+00;
  COFD[114] = -3.21967435E-01;
  COFD[115] = 1.40137861E-02;
  COFD[116] = -1.94969431E+01;
  COFD[117] = 5.45465813E+00;
  COFD[118] = -4.72191282E-01;
  COFD[119] = 1.96222670E-02;
  COFD[120] = -2.11611179E+01;
  COFD[121] = 5.40408858E+00;
  COFD[122] = -4.67167480E-01;
  COFD[123] = 1.94641687E-02;
  COFD[124] = -2.03794511E+01;
  COFD[125] = 5.18377705E+00;
  COFD[126] = -4.47275096E-01;
  COFD[127] = 1.89465872E-02;
  COFD[128] = -1.25190221E+01;
  COFD[129] = 2.71086988E+00;
  COFD[130] = -1.40829937E-01;
  COFD[131] = 6.25008141E-03;
  COFD[132] = -1.93391909E+01;
  COFD[133] = 4.98023556E+00;
  COFD[134] = -4.24662415E-01;
  COFD[135] = 1.81182271E-02;
  COFD[136] = -1.93586681E+01;
  COFD[137] = 4.98023556E+00;
  COFD[138] = -4.24662415E-01;
  COFD[139] = 1.81182271E-02;
  COFD[140] = -1.88958739E+01;
  COFD[141] = 3.94989870E+00;
  COFD[142] = -2.16444590E-01;
  COFD[143] = 6.20106378E-03;
  COFD[144] = -1.17592571E+01;
  COFD[145] = 2.50878138E+00;
  COFD[146] = -1.13680555E-01;
  COFD[147] = 5.03184823E-03;
  COFD[148] = -1.46278501E+01;
  COFD[149] = 3.81898453E+00;
  COFD[150] = -2.82823132E-01;
  COFD[151] = 1.23246872E-02;
  COFD[152] = -1.62787413E+01;
  COFD[153] = 3.73440936E+00;
  COFD[154] = -2.71982345E-01;
  COFD[155] = 1.18602836E-02;
  COFD[156] = -1.52476841E+01;
  COFD[157] = 3.35424451E+00;
  COFD[158] = -2.23763317E-01;
  COFD[159] = 9.81839474E-03;
  COFD[160] = -1.03146922E+01;
  COFD[161] = 1.89584781E+00;
  COFD[162] = -3.28933113E-02;
  COFD[163] = 1.48864410E-03;
  COFD[164] = -1.43324302E+01;
  COFD[165] = 3.17801656E+00;
  COFD[166] = -2.01568229E-01;
  COFD[167] = 8.88580743E-03;
  COFD[168] = -1.43527993E+01;
  COFD[169] = 3.17801656E+00;
  COFD[170] = -2.01568229E-01;
  COFD[171] = 8.88580743E-03;
  COFD[172] = -2.07946100E+01;
  COFD[173] = 5.33167186E+00;
  COFD[174] = -4.64969079E-01;
  COFD[175] = 1.96541793E-02;
  COFD[176] = -1.55684413E+01;
  COFD[177] = 3.47737076E+00;
  COFD[178] = -2.39733314E-01;
  COFD[179] = 1.05102929E-02;
  COFD[180] = -1.69932880E+01;
  COFD[181] = 4.56536873E+00;
  COFD[182] = -3.74755086E-01;
  COFD[183] = 1.61113959E-02;
  COFD[184] = -1.94369504E+01;
  COFD[185] = 5.54662990E+00;
  COFD[186] = -4.80163449E-01;
  COFD[187] = 1.98117670E-02;
  COFD[188] = -2.11022983E+01;
  COFD[189] = 5.52489654E+00;
  COFD[190] = -4.79318672E-01;
  COFD[191] = 1.98538757E-02;
  COFD[192] = -2.07446991E+01;
  COFD[193] = 5.40970250E+00;
  COFD[194] = -4.67408342E-01;
  COFD[195] = 1.94554134E-02;
  COFD[196] = -1.23877494E+01;
  COFD[197] = 2.80440451E+00;
  COFD[198] = -1.52911839E-01;
  COFD[199] = 6.77111257E-03;
  COFD[200] = -1.92926582E+01;
  COFD[201] = 5.10397931E+00;
  COFD[202] = -4.37926838E-01;
  COFD[203] = 1.85817488E-02;
  COFD[204] = -1.93086055E+01;
  COFD[205] = 5.10397931E+00;
  COFD[206] = -4.37926838E-01;
  COFD[207] = 1.85817488E-02;
  COFD[208] = -1.74800050E+01;
  COFD[209] = 3.47858122E+00;
  COFD[210] = -1.45832160E-01;
  COFD[211] = 2.78394781E-03;
  COFD[212] = -2.05506234E+01;
  COFD[213] = 5.37081763E+00;
  COFD[214] = -4.66090624E-01;
  COFD[215] = 1.95472205E-02;
  COFD[216] = -1.22904449E+01;
  COFD[217] = 1.11322176E+00;
  COFD[218] = 2.12292767E-01;
  COFD[219] = -1.43945474E-02;
  COFD[220] = -1.15390117E+01;
  COFD[221] = 2.39766432E+00;
  COFD[222] = -9.82793103E-02;
  COFD[223] = 4.32017385E-03;
  COFD[224] = -1.44167015E+01;
  COFD[225] = 3.71828459E+00;
  COFD[226] = -2.70283303E-01;
  COFD[227] = 1.18033669E-02;
  COFD[228] = -1.61210459E+01;
  COFD[229] = 3.68086573E+00;
  COFD[230] = -2.66140600E-01;
  COFD[231] = 1.16544950E-02;
  COFD[232] = -1.50514837E+01;
  COFD[233] = 3.27883501E+00;
  COFD[234] = -2.14449247E-01;
  COFD[235] = 9.43528002E-03;
  COFD[236] = -1.03365059E+01;
  COFD[237] = 1.88669724E+00;
  COFD[238] = -3.17327200E-02;
  COFD[239] = 1.43858362E-03;
  COFD[240] = -1.40404440E+01;
  COFD[241] = 3.05140842E+00;
  COFD[242] = -1.84733119E-01;
  COFD[243] = 8.13948922E-03;
  COFD[244] = -1.40596703E+01;
  COFD[245] = 3.05140842E+00;
  COFD[246] = -1.84733119E-01;
  COFD[247] = 8.13948922E-03;
  COFD[248] = -2.04109531E+01;
  COFD[249] = 5.19184762E+00;
  COFD[250] = -4.48214261E-01;
  COFD[251] = 1.89828776E-02;
  COFD[252] = -1.52727568E+01;
  COFD[253] = 3.36052328E+00;
  COFD[254] = -2.24561609E-01;
  COFD[255] = 9.85226394E-03;
  COFD[256] = -2.08190297E+01;
  COFD[257] = 5.43015948E+00;
  COFD[258] = -4.69521166E-01;
  COFD[259] = 1.95260663E-02;
  COFD[260] = -1.50704901E+01;
  COFD[261] = 3.28270831E+00;
  COFD[262] = -2.14919154E-01;
  COFD[263] = 9.45426015E-03;
  COFD[264] = -1.17583513E+01;
  COFD[265] = 2.50878138E+00;
  COFD[266] = -1.13680555E-01;
  COFD[267] = 5.03184823E-03;
  COFD[268] = -1.46273835E+01;
  COFD[269] = 3.81898453E+00;
  COFD[270] = -2.82823132E-01;
  COFD[271] = 1.23246872E-02;
  COFD[272] = -1.62701897E+01;
  COFD[273] = 3.73440936E+00;
  COFD[274] = -2.71982345E-01;
  COFD[275] = 1.18602836E-02;
  COFD[276] = -1.52405047E+01;
  COFD[277] = 3.35424451E+00;
  COFD[278] = -2.23763317E-01;
  COFD[279] = 9.81839474E-03;
  COFD[280] = -1.03129916E+01;
  COFD[281] = 1.89584781E+00;
  COFD[282] = -3.28933113E-02;
  COFD[283] = 1.48864410E-03;
  COFD[284] = -1.43273141E+01;
  COFD[285] = 3.17801656E+00;
  COFD[286] = -2.01568229E-01;
  COFD[287] = 8.88580743E-03;
  COFD[288] = -1.43474716E+01;
  COFD[289] = 3.17801656E+00;
  COFD[290] = -2.01568229E-01;
  COFD[291] = 8.88580743E-03;
  COFD[292] = -2.07872947E+01;
  COFD[293] = 5.33167186E+00;
  COFD[294] = -4.64969079E-01;
  COFD[295] = 1.96541793E-02;
  COFD[296] = -1.55606272E+01;
  COFD[297] = 3.47737076E+00;
  COFD[298] = -2.39733314E-01;
  COFD[299] = 1.05102929E-02;
  COFD[300] = -2.10170231E+01;
  COFD[301] = 5.50384428E+00;
  COFD[302] = -4.77353755E-01;
  COFD[303] = 1.97989312E-02;
  COFD[304] = -1.52655779E+01;
  COFD[305] = 3.36052328E+00;
  COFD[306] = -2.24561609E-01;
  COFD[307] = 9.85226394E-03;
  COFD[308] = -1.55529334E+01;
  COFD[309] = 3.47737076E+00;
  COFD[310] = -2.39733314E-01;
  COFD[311] = 1.05102929E-02;
  COFD[312] = -1.17601108E+01;
  COFD[313] = 2.50878138E+00;
  COFD[314] = -1.13680555E-01;
  COFD[315] = 5.03184823E-03;
  COFD[316] = -1.46282894E+01;
  COFD[317] = 3.81898453E+00;
  COFD[318] = -2.82823132E-01;
  COFD[319] = 1.23246872E-02;
  COFD[320] = -1.62869217E+01;
  COFD[321] = 3.73440936E+00;
  COFD[322] = -2.71982345E-01;
  COFD[323] = 1.18602836E-02;
  COFD[324] = -1.52545334E+01;
  COFD[325] = 3.35424451E+00;
  COFD[326] = -2.23763317E-01;
  COFD[327] = 9.81839474E-03;
  COFD[328] = -1.03162973E+01;
  COFD[329] = 1.89584781E+00;
  COFD[330] = -3.28933113E-02;
  COFD[331] = 1.48864410E-03;
  COFD[332] = -1.43372913E+01;
  COFD[333] = 3.17801656E+00;
  COFD[334] = -2.01568229E-01;
  COFD[335] = 8.88580743E-03;
  COFD[336] = -1.43578635E+01;
  COFD[337] = 3.17801656E+00;
  COFD[338] = -2.01568229E-01;
  COFD[339] = 8.88580743E-03;
  COFD[340] = -2.08015909E+01;
  COFD[341] = 5.33167186E+00;
  COFD[342] = -4.64969079E-01;
  COFD[343] = 1.96541793E-02;
  COFD[344] = -1.55759055E+01;
  COFD[345] = 3.47737076E+00;
  COFD[346] = -2.39733314E-01;
  COFD[347] = 1.05102929E-02;
  COFD[348] = -2.05558829E+01;
  COFD[349] = 5.37081763E+00;
  COFD[350] = -4.66090624E-01;
  COFD[351] = 1.95472205E-02;
  COFD[352] = -1.52796056E+01;
  COFD[353] = 3.36052328E+00;
  COFD[354] = -2.24561609E-01;
  COFD[355] = 9.85226394E-03;
  COFD[356] = -1.55679748E+01;
  COFD[357] = 3.47737076E+00;
  COFD[358] = -2.39733314E-01;
  COFD[359] = 1.05102929E-02;
  COFD[360] = -1.55834828E+01;
  COFD[361] = 3.47737076E+00;
  COFD[362] = -2.39733314E-01;
  COFD[363] = 1.05102929E-02;
  COFD[364] = -1.38334846E+01;
  COFD[365] = 3.25876188E+00;
  COFD[366] = -2.12025538E-01;
  COFD[367] = 9.33788540E-03;
  COFD[368] = -1.76350845E+01;
  COFD[369] = 4.86306236E+00;
  COFD[370] = -4.11591341E-01;
  COFD[371] = 1.76374697E-02;
  COFD[372] = -1.93301494E+01;
  COFD[373] = 4.78013207E+00;
  COFD[374] = -4.01398431E-01;
  COFD[375] = 1.72170446E-02;
  COFD[376] = -1.80463808E+01;
  COFD[377] = 4.32625410E+00;
  COFD[378] = -3.45671307E-01;
  COFD[379] = 1.49267419E-02;
  COFD[380] = -1.12017190E+01;
  COFD[381] = 2.17307173E+00;
  COFD[382] = -6.86685544E-02;
  COFD[383] = 3.01635175E-03;
  COFD[384] = -1.71054606E+01;
  COFD[385] = 4.15727089E+00;
  COFD[386] = -3.26197712E-01;
  COFD[387] = 1.41845166E-02;
  COFD[388] = -1.71276808E+01;
  COFD[389] = 4.15727089E+00;
  COFD[390] = -3.26197712E-01;
  COFD[391] = 1.41845166E-02;
  COFD[392] = -2.15418618E+01;
  COFD[393] = 5.29044987E+00;
  COFD[394] = -4.30176835E-01;
  COFD[395] = 1.69893929E-02;
  COFD[396] = -1.83409264E+01;
  COFD[397] = 4.42763083E+00;
  COFD[398] = -3.57799694E-01;
  COFD[399] = 1.54119802E-02;
  COFD[400] = -2.04711744E+01;
  COFD[401] = 4.90612781E+00;
  COFD[402] = -3.64461703E-01;
  COFD[403] = 1.35314079E-02;
  COFD[404] = -1.80746607E+01;
  COFD[405] = 4.33375078E+00;
  COFD[406] = -3.46613360E-01;
  COFD[407] = 1.49664854E-02;
  COFD[408] = -1.83320058E+01;
  COFD[409] = 4.42763083E+00;
  COFD[410] = -3.57799694E-01;
  COFD[411] = 1.54119802E-02;
  COFD[412] = -1.83494661E+01;
  COFD[413] = 4.42763083E+00;
  COFD[414] = -3.57799694E-01;
  COFD[415] = 1.54119802E-02;
  COFD[416] = -2.12741450E+01;
  COFD[417] = 5.36983045E+00;
  COFD[418] = -4.66949298E-01;
  COFD[419] = 1.96230747E-02;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 0;
  KTDIF[1] = 1;
  KTDIF[2] = 4;
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  COFTD[0] = 0.00000000E+00;
  COFTD[1] = 0.00000000E+00;
  COFTD[2] = 0.00000000E+00;
  COFTD[3] = 0.00000000E+00;
  COFTD[4] = -1.42938361E-01;
  COFTD[5] = -7.20339571E-05;
  COFTD[6] = 3.76490844E-08;
  COFTD[7] = -6.02045275E-12;
  COFTD[8] = 3.97404535E-01;
  COFTD[9] = 1.77736112E-04;
  COFTD[10] = -9.30908136E-08;
  COFTD[11] = 1.49881801E-11;
  COFTD[12] = 4.26375047E-01;
  COFTD[13] = 8.43531681E-05;
  COFTD[14] = -4.33421152E-08;
  COFTD[15] = 7.32435551E-12;
  COFTD[16] = 1.66791840E-01;
  COFTD[17] = 3.85663591E-05;
  COFTD[18] = -1.28004830E-08;
  COFTD[19] = -2.37799811E-12;
  COFTD[20] = 4.01590915E-01;
  COFTD[21] = 3.71667529E-05;
  COFTD[22] = -1.69595200E-08;
  COFTD[23] = 3.02492179E-12;
  COFTD[24] = 4.07726918E-01;
  COFTD[25] = 3.77346326E-05;
  COFTD[26] = -1.72186486E-08;
  COFTD[27] = 3.07114029E-12;
  COFTD[28] = 1.26617710E-01;
  COFTD[29] = 5.61850794E-04;
  COFTD[30] = -2.65987131E-07;
  COFTD[31] = 3.85485209E-11;
  COFTD[32] = 4.23566379E-01;
  COFTD[33] = 1.09816228E-04;
  COFTD[34] = -5.72472505E-08;
  COFTD[35] = 9.51641548E-12;
  COFTD[36] = 2.93840813E-02;
  COFTD[37] = 6.14740363E-04;
  COFTD[38] = -2.79219580E-07;
  COFTD[39] = 3.93773307E-11;
  COFTD[40] = 4.25669899E-01;
  COFTD[41] = 8.57080839E-05;
  COFTD[42] = -4.40938041E-08;
  COFTD[43] = 7.44327050E-12;
  COFTD[44] = 4.21933240E-01;
  COFTD[45] = 1.09392811E-04;
  COFTD[46] = -5.70265230E-08;
  COFTD[47] = 9.47972316E-12;
  COFTD[48] = 4.25108139E-01;
  COFTD[49] = 1.10215953E-04;
  COFTD[50] = -5.74556276E-08;
  COFTD[51] = 9.55105474E-12;
  COFTD[52] = 2.93003439E-01;
  COFTD[53] = 3.61965587E-04;
  COFTD[54] = -1.82569446E-07;
  COFTD[55] = 2.78232356E-11;
  COFTD[56] = 1.42938361E-01;
  COFTD[57] = 7.20339571E-05;
  COFTD[58] = -3.76490844E-08;
  COFTD[59] = 6.02045275E-12;
  COFTD[60] = 0.00000000E+00;
  COFTD[61] = 0.00000000E+00;
  COFTD[62] = 0.00000000E+00;
  COFTD[63] = 0.00000000E+00;
  COFTD[64] = 1.27433177E-01;
  COFTD[65] = 6.27559418E-04;
  COFTD[66] = -2.95847161E-07;
  COFTD[67] = 4.27522154E-11;
  COFTD[68] = 2.04261935E-01;
  COFTD[69] = 5.09601696E-04;
  COFTD[70] = -2.47782296E-07;
  COFTD[71] = 3.66104608E-11;
  COFTD[72] = 3.38485826E-01;
  COFTD[73] = -3.51120878E-05;
  COFTD[74] = 2.95771832E-08;
  COFTD[75] = -5.71202417E-12;
  COFTD[76] = 2.36553509E-01;
  COFTD[77] = 4.20793242E-04;
  COFTD[78] = -2.08228234E-07;
  COFTD[79] = 3.11985904E-11;
  COFTD[80] = 2.38333491E-01;
  COFTD[81] = 4.23959563E-04;
  COFTD[82] = -2.09795078E-07;
  COFTD[83] = 3.14333488E-11;
  COFTD[84] = -1.48536606E-01;
  COFTD[85] = 8.35893509E-04;
  COFTD[86] = -3.41519408E-07;
  COFTD[87] = 4.51536160E-11;
  COFTD[88] = 1.83650603E-01;
  COFTD[89] = 5.46541596E-04;
  COFTD[90] = -2.63434241E-07;
  COFTD[91] = 3.86701645E-11;
  COFTD[92] = -1.62004323E-01;
  COFTD[93] = 7.99240856E-04;
  COFTD[94] = -3.19961609E-07;
  COFTD[95] = 4.17818927E-11;
  COFTD[96] = 2.02900996E-01;
  COFTD[97] = 5.11489444E-04;
  COFTD[98] = -2.48569774E-07;
  COFTD[99] = 3.67121815E-11;
  COFTD[100] = 1.83297235E-01;
  COFTD[101] = 5.45489977E-04;
  COFTD[102] = -2.62927358E-07;
  COFTD[103] = 3.85957579E-11;
  COFTD[104] = 1.83983630E-01;
  COFTD[105] = 5.47532680E-04;
  COFTD[106] = -2.63911945E-07;
  COFTD[107] = 3.87402880E-11;
  COFTD[108] = -1.08255079E-02;
  COFTD[109] = 7.78686183E-04;
  COFTD[110] = -3.46573249E-07;
  COFTD[111] = 4.82597196E-11;
  COFTD[112] = -1.66791840E-01;
  COFTD[113] = -3.85663591E-05;
  COFTD[114] = 1.28004830E-08;
  COFTD[115] = 2.37799811E-12;
  COFTD[116] = -3.38485826E-01;
  COFTD[117] = 3.51120878E-05;
  COFTD[118] = -2.95771832E-08;
  COFTD[119] = 5.71202417E-12;
  COFTD[120] = 4.64155500E-01;
  COFTD[121] = -5.04439810E-05;
  COFTD[122] = 4.29821073E-08;
  COFTD[123] = -8.47543132E-12;
  COFTD[124] = 4.24609817E-01;
  COFTD[125] = -4.44663795E-05;
  COFTD[126] = 4.43841849E-08;
  COFTD[127] = -1.01962435E-11;
  COFTD[128] = 0.00000000E+00;
  COFTD[129] = 0.00000000E+00;
  COFTD[130] = 0.00000000E+00;
  COFTD[131] = 0.00000000E+00;
  COFTD[132] = 3.35623746E-01;
  COFTD[133] = -2.56272727E-05;
  COFTD[134] = 3.23260493E-08;
  COFTD[135] = -8.60888773E-12;
  COFTD[136] = 3.46369006E-01;
  COFTD[137] = -2.64477501E-05;
  COFTD[138] = 3.33609934E-08;
  COFTD[139] = -8.88450808E-12;
  COFTD[140] = 3.35834184E-01;
  COFTD[141] = 1.43926975E-04;
  COFTD[142] = -7.54226771E-08;
  COFTD[143] = 1.21733725E-11;
  COFTD[144] = 4.45036995E-01;
  COFTD[145] = -4.95765602E-05;
  COFTD[146] = 4.63866734E-08;
  COFTD[147] = -1.01111185E-11;
  COFTD[148] = 2.66072004E-01;
  COFTD[149] = 1.49656669E-04;
  COFTD[150] = -7.80098976E-08;
  COFTD[151] = 1.23971169E-11;
  COFTD[152] = 4.24690811E-01;
  COFTD[153] = -4.47013244E-05;
  COFTD[154] = 4.44172902E-08;
  COFTD[155] = -1.01686913E-11;
  COFTD[156] = 4.41597692E-01;
  COFTD[157] = -4.91934263E-05;
  COFTD[158] = 4.60281913E-08;
  COFTD[159] = -1.00329784E-11;
  COFTD[160] = 4.48293913E-01;
  COFTD[161] = -4.99393768E-05;
  COFTD[162] = 4.67261455E-08;
  COFTD[163] = -1.01851147E-11;
  COFTD[164] = 4.47933801E-01;
  COFTD[165] = 4.93319290E-06;
  COFTD[166] = 2.91557598E-09;
  COFTD[167] = -3.49955786E-13;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[14];
  amrex::Real SIG[14];
  amrex::Real wt[14];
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

  // species 1: H
  Tci[1] = 1.316 * EPS[1];
  ai[1] = (5.55 * avogadro * avogadro * EPS[1] * boltzmann * 1e-24 * SIG[1] *
           SIG[1] * SIG[1]) /
          (wt[1] * wt[1]);
  bi[1] = 0.855 * avogadro * 1e-24 * SIG[1] * SIG[1] * SIG[1] / (wt[1]);
  acentric_i[1] = 0.0;

  // species 2: AR
  // Imported from NIST
  Tci[2] = 150.860000;
  ai[2] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[2] * Tci[2] / (wt[2] * wt[2] * 48.980000);
  bi[2] = 0.08664 * Rcst * Tci[2] / (wt[2] * 48.980000);
  acentric_i[2] = -0.002000;

  // species 3: N2
  // Imported from NIST
  Tci[3] = 126.192000;
  ai[3] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[3] * Tci[3] / (wt[3] * wt[3] * 33.958000);
  bi[3] = 0.08664 * Rcst * Tci[3] / (wt[3] * 33.958000);
  acentric_i[3] = 0.037200;

  // species 4: HE
  Tci[4] = 1.316 * EPS[4];
  ai[4] = (5.55 * avogadro * avogadro * EPS[4] * boltzmann * 1e-24 * SIG[4] *
           SIG[4] * SIG[4]) /
          (wt[4] * wt[4]);
  bi[4] = 0.855 * avogadro * 1e-24 * SIG[4] * SIG[4] * SIG[4] / (wt[4]);
  acentric_i[4] = 0.0;

  // species 5: O
  Tci[5] = 1.316 * EPS[5];
  ai[5] = (5.55 * avogadro * avogadro * EPS[5] * boltzmann * 1e-24 * SIG[5] *
           SIG[5] * SIG[5]) /
          (wt[5] * wt[5]);
  bi[5] = 0.855 * avogadro * 1e-24 * SIG[5] * SIG[5] * SIG[5] / (wt[5]);
  acentric_i[5] = 0.0;

  // species 6: OH
  Tci[6] = 1.316 * EPS[6];
  ai[6] = (5.55 * avogadro * avogadro * EPS[6] * boltzmann * 1e-24 * SIG[6] *
           SIG[6] * SIG[6]) /
          (wt[6] * wt[6]);
  bi[6] = 0.855 * avogadro * 1e-24 * SIG[6] * SIG[6] * SIG[6] / (wt[6]);
  acentric_i[6] = 0.0;

  // species 7: HCO
  Tci[7] = 1.316 * EPS[7];
  ai[7] = (5.55 * avogadro * avogadro * EPS[7] * boltzmann * 1e-24 * SIG[7] *
           SIG[7] * SIG[7]) /
          (wt[7] * wt[7]);
  bi[7] = 0.855 * avogadro * 1e-24 * SIG[7] * SIG[7] * SIG[7] / (wt[7]);
  acentric_i[7] = 0.0;

  // species 8: HO2
  Tci[8] = 1.316 * EPS[8];
  ai[8] = (5.55 * avogadro * avogadro * EPS[8] * boltzmann * 1e-24 * SIG[8] *
           SIG[8] * SIG[8]) /
          (wt[8] * wt[8]);
  bi[8] = 0.855 * avogadro * 1e-24 * SIG[8] * SIG[8] * SIG[8] / (wt[8]);
  acentric_i[8] = 0.0;

  // species 9: H2O
  // Imported from NIST
  Tci[9] = 647.096000;
  ai[9] = 1e6 * 0.42748 * Rcst * Rcst * Tci[9] * Tci[9] /
          (wt[9] * wt[9] * 220.640000);
  bi[9] = 0.08664 * Rcst * Tci[9] / (wt[9] * 220.640000);
  acentric_i[9] = 0.344300;

  // species 10: CO
  // Imported from NIST
  Tci[10] = 132.850000;
  ai[10] = 1e6 * 0.42748 * Rcst * Rcst * Tci[10] * Tci[10] /
           (wt[10] * wt[10] * 34.940000);
  bi[10] = 0.08664 * Rcst * Tci[10] / (wt[10] * 34.940000);
  acentric_i[10] = 0.045000;

  // species 11: O2
  // Imported from NIST
  Tci[11] = 154.581000;
  ai[11] = 1e6 * 0.42748 * Rcst * Rcst * Tci[11] * Tci[11] /
           (wt[11] * wt[11] * 50.430466);
  bi[11] = 0.08664 * Rcst * Tci[11] / (wt[11] * 50.430466);
  acentric_i[11] = 0.022200;

  // species 12: H2O2
  Tci[12] = 1.316 * EPS[12];
  ai[12] = (5.55 * avogadro * avogadro * EPS[12] * boltzmann * 1e-24 * SIG[12] *
            SIG[12] * SIG[12]) /
           (wt[12] * wt[12]);
  bi[12] = 0.855 * avogadro * 1e-24 * SIG[12] * SIG[12] * SIG[12] / (wt[12]);
  acentric_i[12] = 0.0;

  // species 13: CO2
  // Imported from NIST
  Tci[13] = 304.120000;
  ai[13] = 1e6 * 0.42748 * Rcst * Rcst * Tci[13] * Tci[13] /
           (wt[13] * wt[13] * 73.740000);
  bi[13] = 0.08664 * Rcst * Tci[13] / (wt[13] * 73.740000);
  acentric_i[13] = 0.225000;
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

  // species 1: H
  // Computed from Lennard-Jones
  sqrtOneOverTc[1] = 7.2391579785311e-02;
  sqrtAsti[1] = 5.8451221185793e+05;
  Bi[1] = 4.4006634563410e+00;
  Fomega[1] = 4.8508000000000e-01;

  // species 2: AR
  // Imported from NIST
  sqrtOneOverTc[2] = 8.1416597423011e-02;
  sqrtAsti[2] = 2.9331877837114e+04;
  Bi[2] = 5.5538100292925e-01;
  Fomega[2] = 4.8197599354800e-01;

  // species 3: N2
  // Imported from NIST
  sqrtOneOverTc[3] = 8.9019282240563e-02;
  sqrtAsti[3] = 4.2022083887070e+04;
  Bi[3] = 9.5558005529504e-01;
  Fomega[3] = 5.4259343186608e-01;

  // species 4: HE
  // Computed from Lennard-Jones
  sqrtOneOverTc[4] = 2.7294300551596e-01;
  sqrtAsti[4] = 5.4994061413731e+04;
  Bi[4] = 2.1989344021800e+00;
  Fomega[4] = 4.8508000000000e-01;

  // species 5: O
  // Computed from Lennard-Jones
  sqrtOneOverTc[5] = 9.7460146948181e-02;
  sqrtAsti[5] = 4.2500156012386e+04;
  Bi[5] = 6.6930234851885e-01;
  Fomega[5] = 4.8508000000000e-01;

  // species 6: OH
  // Computed from Lennard-Jones
  sqrtOneOverTc[6] = 9.7460146948181e-02;
  sqrtAsti[6] = 3.9981183985545e+04;
  Bi[6] = 6.2963299076575e-01;
  Fomega[6] = 4.8508000000000e-01;

  // species 7: HCO
  // Computed from Lennard-Jones
  sqrtOneOverTc[7] = 3.9062261583604e-02;
  sqrtAsti[7] = 8.7202351509582e+04;
  Bi[7] = 8.2098075206475e-01;
  Fomega[7] = 4.8508000000000e-01;

  // species 8: HO2
  // Computed from Lennard-Jones
  sqrtOneOverTc[8] = 8.4114315417892e-02;
  sqrtAsti[8] = 3.3657825710980e+04;
  Bi[8] = 6.4505861132042e-01;
  Fomega[8] = 4.8508000000000e-01;

  // species 9: H2O
  // Imported from NIST
  sqrtOneOverTc[9] = 3.9311140369715e-02;
  sqrtAsti[9] = 1.3145716516138e+05;
  Bi[9] = 1.1727425465638e+00;
  Fomega[9] = 1.0013577274636e+00;

  // species 10: CO
  // Imported from NIST
  sqrtOneOverTc[10] = 8.6759935530451e-02;
  sqrtAsti[10] = 4.3619324712923e+04;
  Bi[10] = 9.7786303823350e-01;
  Fomega[10] = 5.5459948367500e-01;

  // species 11: O2
  // Imported from NIST
  sqrtOneOverTc[11] = 8.0430717653241e-02;
  sqrtAsti[11] = 3.6981006484573e+04;
  Bi[11] = 6.9006941683238e-01;
  Fomega[11] = 5.1945301904908e-01;

  // species 12: H2O2
  // Computed from Lennard-Jones
  sqrtOneOverTc[12] = 8.4114315417892e-02;
  sqrtAsti[12] = 3.2660380884830e+04;
  Bi[12] = 6.2594239211036e-01;
  Fomega[12] = 4.8508000000000e-01;

  // species 13: CO2
  // Imported from NIST
  sqrtOneOverTc[13] = 5.7342616962522e-02;
  sqrtAsti[13] = 4.3746554457255e+04;
  Bi[13] = 6.7507625063210e-01;
  Fomega[13] = 8.2653709187500e-01;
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
