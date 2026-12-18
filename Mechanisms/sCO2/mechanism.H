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
3  C
*/

// Species
#define H_ID 0
#define O2_ID 1
#define O_ID 2
#define H2O_ID 3
#define OH_ID 4
#define H2O2_ID 5
#define HO2_ID 6
#define CO_ID 7
#define CO2_ID 8
#define CH4_ID 9
#define CH3_ID 10
#define CH3O2H_ID 11
#define CH3O2_ID 12
#define CH3O_ID 13
#define CH2O_ID 14
#define HCO_ID 15

#define NUM_GAS_ELEMENTS 4   // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 16   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 60 // Reactions in the homogeneous phase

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
  kk = 16;
  ii = 60;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 1.008000;  // H
  awt[1] = 15.999000; // O
  awt[2] = 14.007000; // N
  awt[3] = 12.011000; // C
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
  for (int id = 0; id < kd * 16; ++id) {
    ncf[id] = 0;
  }

  // H
  ncf[0 * kd + 0] = 1; // H

  // O2
  ncf[1 * kd + 1] = 2; // O

  // O
  ncf[2 * kd + 1] = 1; // O

  // H2O
  ncf[3 * kd + 0] = 2; // H
  ncf[3 * kd + 1] = 1; // O

  // OH
  ncf[4 * kd + 0] = 1; // H
  ncf[4 * kd + 1] = 1; // O

  // H2O2
  ncf[5 * kd + 0] = 2; // H
  ncf[5 * kd + 1] = 2; // O

  // HO2
  ncf[6 * kd + 0] = 1; // H
  ncf[6 * kd + 1] = 2; // O

  // CO
  ncf[7 * kd + 3] = 1; // C
  ncf[7 * kd + 1] = 1; // O

  // CO2
  ncf[8 * kd + 3] = 1; // C
  ncf[8 * kd + 1] = 2; // O

  // CH4
  ncf[9 * kd + 3] = 1; // C
  ncf[9 * kd + 0] = 4; // H

  // CH3
  ncf[10 * kd + 3] = 1; // C
  ncf[10 * kd + 0] = 3; // H

  // CH3O2H
  ncf[11 * kd + 3] = 1; // C
  ncf[11 * kd + 0] = 4; // H
  ncf[11 * kd + 1] = 2; // O

  // CH3O2
  ncf[12 * kd + 3] = 1; // C
  ncf[12 * kd + 0] = 3; // H
  ncf[12 * kd + 1] = 2; // O

  // CH3O
  ncf[13 * kd + 3] = 1; // C
  ncf[13 * kd + 0] = 3; // H
  ncf[13 * kd + 1] = 1; // O

  // CH2O
  ncf[14 * kd + 3] = 1; // C
  ncf[14 * kd + 0] = 2; // H
  ncf[14 * kd + 1] = 1; // O

  // HCO
  ncf[15 * kd + 3] = 1; // C
  ncf[15 * kd + 0] = 1; // H
  ncf[15 * kd + 1] = 1; // O
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[16] = {
  9.9206349206349209e-01, // H
  3.1251953247077940e-02, // O2
  6.2503906494155881e-02, // O
  5.5509297807382736e-02, // H2O
  5.8799317927912029e-02, // OH
  2.9399658963956014e-02, // H2O2
  3.0297521662727988e-02, // HO2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  6.2332481456086768e-02, // CH4
  6.6511473229132020e-02, // CH3
  2.0815553381486648e-02, // CH3O2H
  2.1261667339952800e-02, // CH3O2
  3.2222723464587225e-02, // CH3O
  3.3304469459801506e-02, // CH2O
  3.4461368805568958e-02, // HCO
};
#endif
const amrex::Real h_global_imw[16] = {
  9.9206349206349209e-01, // H
  3.1251953247077940e-02, // O2
  6.2503906494155881e-02, // O
  5.5509297807382736e-02, // H2O
  5.8799317927912029e-02, // OH
  2.9399658963956014e-02, // H2O2
  3.0297521662727988e-02, // HO2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  6.2332481456086768e-02, // CH4
  6.6511473229132020e-02, // CH3
  2.0815553381486648e-02, // CH3O2H
  2.1261667339952800e-02, // CH3O2
  3.2222723464587225e-02, // CH3O
  3.3304469459801506e-02, // CH2O
  3.4461368805568958e-02, // HCO
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[16] = {
  1.0080000000000000e+00, // H
  3.1998000000000001e+01, // O2
  1.5999000000000001e+01, // O
  1.8015000000000001e+01, // H2O
  1.7007000000000001e+01, // OH
  3.4014000000000003e+01, // H2O2
  3.3006000000000000e+01, // HO2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  1.6042999999999999e+01, // CH4
  1.5035000000000000e+01, // CH3
  4.8040999999999997e+01, // CH3O2H
  4.7033000000000001e+01, // CH3O2
  3.1033999999999999e+01, // CH3O
  3.0026000000000000e+01, // CH2O
  2.9018000000000001e+01, // HCO
};
#endif
const amrex::Real h_global_mw[16] = {
  1.0080000000000000e+00, // H
  3.1998000000000001e+01, // O2
  1.5999000000000001e+01, // O
  1.8015000000000001e+01, // H2O
  1.7007000000000001e+01, // OH
  3.4014000000000003e+01, // H2O2
  3.3006000000000000e+01, // HO2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  1.6042999999999999e+01, // CH4
  1.5035000000000000e+01, // CH3
  4.8040999999999997e+01, // CH3O2H
  4.7033000000000001e+01, // CH3O2
  3.1033999999999999e+01, // CH3O
  3.0026000000000000e+01, // CH2O
  2.9018000000000001e+01, // HCO
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 9.9206349206349209e-01;  // H
  imw_new[1] = 3.1251953247077940e-02;  // O2
  imw_new[2] = 6.2503906494155881e-02;  // O
  imw_new[3] = 5.5509297807382736e-02;  // H2O
  imw_new[4] = 5.8799317927912029e-02;  // OH
  imw_new[5] = 2.9399658963956014e-02;  // H2O2
  imw_new[6] = 3.0297521662727988e-02;  // HO2
  imw_new[7] = 3.5701535166012141e-02;  // CO
  imw_new[8] = 2.2722624917630486e-02;  // CO2
  imw_new[9] = 6.2332481456086768e-02;  // CH4
  imw_new[10] = 6.6511473229132020e-02; // CH3
  imw_new[11] = 2.0815553381486648e-02; // CH3O2H
  imw_new[12] = 2.1261667339952800e-02; // CH3O2
  imw_new[13] = 3.2222723464587225e-02; // CH3O
  imw_new[14] = 3.3304469459801506e-02; // CH2O
  imw_new[15] = 3.4461368805568958e-02; // HCO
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
  mw_new[1] = 3.1998000000000001e+01;  // O2
  mw_new[2] = 1.5999000000000001e+01;  // O
  mw_new[3] = 1.8015000000000001e+01;  // H2O
  mw_new[4] = 1.7007000000000001e+01;  // OH
  mw_new[5] = 3.4014000000000003e+01;  // H2O2
  mw_new[6] = 3.3006000000000000e+01;  // HO2
  mw_new[7] = 2.8009999999999998e+01;  // CO
  mw_new[8] = 4.4009000000000000e+01;  // CO2
  mw_new[9] = 1.6042999999999999e+01;  // CH4
  mw_new[10] = 1.5035000000000000e+01; // CH3
  mw_new[11] = 4.8040999999999997e+01; // CH3O2H
  mw_new[12] = 4.7033000000000001e+01; // CH3O2
  mw_new[13] = 3.1033999999999999e+01; // CH3O
  mw_new[14] = 3.0026000000000000e+01; // CH2O
  mw_new[15] = 2.9018000000000001e+01; // HCO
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

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    species[1] =
      +(+3.782456360000000e+00 - Shift) +
      T * (-2.996734160000000e-03 +
           T * (9.847302010000000e-06 +
                T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))));
    // species 2: O
    species[2] =
      +(+3.168267100000000e+00 - Shift) +
      T * (-3.279318840000000e-03 +
           T * (6.643063960000000e-06 +
                T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))));
    // species 3: H2O
    species[3] =
      +(+4.198635200000000e+00 - Shift) +
      T * (-2.036401700000000e-03 +
           T * (6.520341600000000e-06 +
                T * (-5.487926900000000e-09 + T * (1.771968000000000e-12))));
    // species 4: OH
    species[4] =
      +(+3.991984240000000e+00 - Shift) +
      T * (-2.401066550000000e-03 +
           T * (4.616640330000000e-06 +
                T * (-3.879163060000000e-09 + T * (1.363195020000000e-12))));
    // species 5: H2O2
    species[5] =
      +(+4.315151490000000e+00 - Shift) +
      T * (-8.473906220000000e-04 +
           T * (1.764043230000000e-05 +
                T * (-2.267629440000000e-08 + T * (9.089501580000000e-12))));
    // species 6: HO2
    species[6] =
      +(+4.301798070000000e+00 - Shift) +
      T * (-4.749120970000000e-03 +
           T * (2.115829050000000e-05 +
                T * (-2.427639140000000e-08 + T * (9.292252250000001e-12))));
    // species 7: CO
    species[7] =
      +(+3.579533500000000e+00 - Shift) +
      T * (-6.103536900000000e-04 +
           T * (1.016814300000000e-06 +
                T * (9.070058600000000e-10 + T * (-9.044244900000000e-13))));
    // species 8: CO2
    species[8] =
      +(+2.356813000000000e+00 - Shift) +
      T * (8.984129900000000e-03 +
           T * (-7.122063200000000e-06 +
                T * (2.457300800000000e-09 + T * (-1.428854800000000e-13))));
    // species 9: CH4
    species[9] =
      +(+5.149114680000000e+00 - Shift) +
      T * (-1.366220090000000e-02 +
           T * (4.914539210000000e-05 +
                T * (-4.842467670000000e-08 + T * (1.666034410000000e-11))));
    // species 10: CH3
    species[10] =
      +(+3.657179700000000e+00 - Shift) +
      T * (2.126597900000000e-03 +
           T * (5.458388300000000e-06 +
                T * (-6.618100300000000e-09 + T * (2.465707400000000e-12))));
    // species 11: CH3O2H
    species[11] =
      +(+2.905408970000000e+00 - Shift) +
      T * (1.749947350000000e-02 +
           T * (5.282436300000000e-06 +
                T * (-2.528272750000000e-08 + T * (1.343682120000000e-11))));
    // species 13: CH3O
    species[13] =
      +(+3.711805020000000e+00 - Shift) +
      T * (-2.804633060000000e-03 +
           T * (3.765509710000000e-05 +
                T * (-4.730720890000000e-08 + T * (1.865884200000000e-11))));
    // species 14: CH2O
    species[14] =
      +(+4.793723120000000e+00 - Shift) +
      T * (-9.908333219999999e-03 +
           T * (3.732199900000000e-05 +
                T * (-3.792852370000000e-08 + T * (1.317726410000000e-11))));
    // species 15: HCO
    species[15] =
      +(+4.237546100000000e+00 - Shift) +
      T * (-3.320752570000000e-03 +
           T * (1.400302640000000e-05 +
                T * (-1.342399950000000e-08 + T * (4.374162080000000e-12))));
  } else {
    // species 1: O2
    species[1] =
      +(+3.660960650000000e+00 - Shift) +
      T * (6.563658110000000e-04 +
           T * (-1.411496270000000e-07 +
                T * (2.057979350000000e-11 + T * (-1.299134360000000e-15))));
    // species 2: O
    species[2] =
      +(+2.543636970000000e+00 - Shift) +
      T * (-2.731624860000000e-05 +
           T * (-4.190295200000000e-09 +
                T * (4.954818450000000e-12 + T * (-4.795536940000000e-16))));
    // species 3: H2O
    species[3] =
      +(+2.677038900000000e+00 - Shift) +
      T * (2.973181600000000e-03 +
           T * (-7.737688900000000e-07 +
                T * (9.443351400000000e-11 + T * (-4.268999100000000e-15))));
    // species 4: OH
    species[4] =
      +(+2.838530330000000e+00 - Shift) +
      T * (1.107412890000000e-03 +
           T * (-2.940002090000000e-07 +
                T * (4.206987290000000e-11 + T * (-2.422898900000000e-15))));
    // species 5: H2O2
    species[5] =
      +(+4.579773050000000e+00 - Shift) +
      T * (4.053260030000000e-03 +
           T * (-1.298447300000000e-06 +
                T * (1.982114000000000e-10 + T * (-1.139687920000000e-14))));
    // species 6: HO2
    species[6] =
      +(+4.172287410000000e+00 - Shift) +
      T * (1.881176270000000e-03 +
           T * (-3.462772860000000e-07 +
                T * (1.946575490000000e-11 + T * (1.762569050000000e-16))));
    // species 7: CO
    species[7] =
      +(+3.048485900000000e+00 - Shift) +
      T * (1.351728100000000e-03 +
           T * (-4.857940500000000e-07 +
                T * (7.885364400000000e-11 + T * (-4.698074600000000e-15))));
    // species 8: CO2
    species[8] =
      +(+4.636511100000000e+00 - Shift) +
      T * (2.741456900000000e-03 +
           T * (-9.958975900000000e-07 +
                T * (1.603866600000000e-10 + T * (-9.161985700000000e-15))));
    // species 9: CH4
    species[9] =
      +(+1.653262260000000e+00 - Shift) +
      T * (1.002630990000000e-02 +
           T * (-3.316612380000000e-06 +
                T * (5.364831380000000e-10 + T * (-3.146967580000000e-14))));
    // species 10: CH3
    species[10] =
      +(+2.978120600000000e+00 - Shift) +
      T * (5.797852000000000e-03 +
           T * (-1.975580000000000e-06 +
                T * (3.072979000000000e-10 + T * (-1.791741600000000e-14))));
    // species 11: CH3O2H
    species[11] =
      +(+7.765380580000000e+00 - Shift) +
      T * (8.614997120000000e-03 +
           T * (-2.980069350000000e-06 +
                T * (4.686380710000000e-10 + T * (-2.753392550000000e-14))));
    // species 13: CH3O
    species[13] =
      +(+4.757792380000000e+00 - Shift) +
      T * (7.441424740000000e-03 +
           T * (-2.697051760000000e-06 +
                T * (4.380905040000000e-10 + T * (-2.635370980000000e-14))));
    // species 14: CH2O
    species[14] =
      +(+3.169526650000000e+00 - Shift) +
      T * (6.193205600000000e-03 +
           T * (-2.250563660000000e-06 +
                T * (3.659756600000000e-10 + T * (-2.201494580000000e-14))));
    // species 15: HCO
    species[15] =
      +(+3.920015420000000e+00 - Shift) +
      T * (2.522793240000000e-03 +
           T * (-6.710041640000000e-07 +
                T * (1.056159480000000e-10 + T * (-7.437982610000000e-15))));
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    species[12] =
      +(+1.973392050000000e+00 - Shift) +
      T * (1.535423400000000e-02 +
           T * (-6.373148910000000e-06 +
                T * (3.199305650000000e-10 + T * (2.821939150000000e-13))));
  } else {
    // species 12: CH3O2
    species[12] =
      +(+6.479704870000000e+00 - Shift) +
      T * (7.444010800000000e-03 +
           T * (-2.523485550000000e-06 +
                T * (3.895772960000000e-10 + T * (-2.251823990000000e-14))));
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
  species[0] = +2.547366000000000e+04 * invT +
               (+2.946682850000000e+00 - Shift) - 2.500000000000000e+00 * logT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    species[1] =
      -1.063943560000000e+03 * invT + (+1.247806300000001e-01 - Shift) -
      3.782456360000000e+00 * logT +
      T * (1.498367080000000e-03 +
           T * (-1.641217001666667e-06 +
                T * (8.067745908333334e-10 + T * (-1.621864185000000e-13))));
    // species 2: O
    species[2] =
      +2.912225920000000e+04 * invT + (+1.116333640000000e+00 - Shift) -
      3.168267100000000e+00 * logT +
      T * (1.639659420000000e-03 +
           T * (-1.107177326666667e-06 +
                T * (5.106721866666666e-10 + T * (-1.056329855000000e-13))));
    // species 3: H2O
    species[3] =
      -3.029372600000000e+04 * invT + (+5.047644210000000e+00 - Shift) -
      4.198635200000000e+00 * logT +
      T * (1.018200850000000e-03 +
           T * (-1.086723600000000e-06 +
                T * (4.573272416666666e-10 + T * (-8.859840000000001e-14))));
    // species 4: OH
    species[4] =
      +3.368898360000000e+03 * invT + (+4.095982717000000e+00 - Shift) -
      3.991984240000000e+00 * logT +
      T * (1.200533275000000e-03 +
           T * (-7.694400550000000e-07 +
                T * (3.232635883333333e-10 + T * (-6.815975100000000e-14))));
    // species 5: H2O2
    species[5] =
      -1.770674370000000e+04 * invT + (+1.041418300000000e+00 - Shift) -
      4.315151490000000e+00 * logT +
      T * (4.236953110000000e-04 +
           T * (-2.940072050000000e-06 +
                T * (1.889691200000000e-09 + T * (-4.544750790000000e-13))));
    // species 6: HO2
    species[6] =
      +2.640184850000000e+02 * invT + (+5.851358700000002e-01 - Shift) -
      4.301798070000000e+00 * logT +
      T * (2.374560485000000e-03 +
           T * (-3.526381750000000e-06 +
                T * (2.023032616666667e-09 + T * (-4.646126125000001e-13))));
    // species 7: CO
    species[7] =
      -1.434408600000000e+04 * invT + (+7.112420000000030e-02 - Shift) -
      3.579533500000000e+00 * logT +
      T * (3.051768450000000e-04 +
           T * (-1.694690500000000e-07 +
                T * (-7.558382166666667e-11 + T * (4.522122450000000e-14))));
    // species 8: CO2
    species[8] =
      -4.837197100000000e+04 * invT + (-7.544090500000000e+00 - Shift) -
      2.356813000000000e+00 * logT +
      T * (-4.492064950000000e-03 +
           T * (1.187010533333333e-06 +
                T * (-2.047750666666667e-10 + T * (7.144273999999999e-15))));
    // species 9: CH4
    species[9] =
      -1.024659830000000e+04 * invT + (+9.787603100000000e+00 - Shift) -
      5.149114680000000e+00 * logT +
      T * (6.831100450000000e-03 +
           T * (-8.190898683333333e-06 +
                T * (4.035389725000000e-09 + T * (-8.330172050000000e-13))));
    // species 10: CH3
    species[10] =
      +1.642271600000000e+04 * invT + (+1.983644300000000e+00 - Shift) -
      3.657179700000000e+00 * logT +
      T * (-1.063298950000000e-03 +
           T * (-9.097313833333333e-07 +
                T * (5.515083583333334e-10 + T * (-1.232853700000000e-13))));
    // species 11: CH3O2H
    species[11] =
      -1.688946320000000e+04 * invT + (-8.468789730000001e+00 - Shift) -
      2.905408970000000e+00 * logT +
      T * (-8.749736750000001e-03 +
           T * (-8.804060500000001e-07 +
                T * (2.106893958333333e-09 + T * (-6.718410600000000e-13))));
    // species 13: CH3O
    species[13] =
      +1.295697600000000e+03 * invT + (-2.860603620000000e+00 - Shift) -
      3.711805020000000e+00 * logT +
      T * (1.402316530000000e-03 +
           T * (-6.275849516666667e-06 +
                T * (3.942267408333333e-09 + T * (-9.329421000000001e-13))));
    // species 14: CH2O
    species[14] =
      -1.437919530000000e+04 * invT + (+4.190925062000000e+00 - Shift) -
      4.793723120000000e+00 * logT +
      T * (4.954166610000000e-03 +
           T * (-6.220333166666666e-06 +
                T * (3.160710308333333e-09 + T * (-6.588632050000001e-13))));
    // species 15: HCO
    species[15] =
      +3.872411850000000e+03 * invT + (+9.291974100000004e-01 - Shift) -
      4.237546100000000e+00 * logT +
      T * (1.660376285000000e-03 +
           T * (-2.333837733333333e-06 +
                T * (1.118666625000000e-09 + T * (-2.187081040000000e-13))));
  } else {
    // species 1: O2
    species[1] =
      -1.215977180000000e+03 * invT + (+2.455978599999997e-01 - Shift) -
      3.660960650000000e+00 * logT +
      T * (-3.281829055000000e-04 +
           T * (2.352493783333333e-08 +
                T * (-1.714982791666666e-12 + T * (6.495671800000001e-17))));
    // species 2: O
    species[2] =
      +2.922601200000000e+04 * invT + (-2.378657600000000e+00 - Shift) -
      2.543636970000000e+00 * logT +
      T * (1.365812430000000e-05 +
           T * (6.983825333333333e-10 +
                T * (-4.129015375000000e-13 + T * (2.397768470000000e-17))));
    // species 3: H2O
    species[3] =
      -2.988589400000000e+04 * invT + (-4.205511100000001e+00 - Shift) -
      2.677038900000000e+00 * logT +
      T * (-1.486590800000000e-03 +
           T * (1.289614816666667e-07 +
                T * (-7.869459500000001e-12 + T * (2.134499550000000e-16))));
    // species 4: OH
    species[4] =
      +3.697808080000000e+03 * invT + (-3.006416189999999e+00 - Shift) -
      2.838530330000000e+00 * logT +
      T * (-5.537064450000000e-04 +
           T * (4.900003483333333e-08 +
                T * (-3.505822741666666e-12 + T * (1.211449450000000e-16))));
    // species 5: H2O2
    species[5] =
      -1.800717750000000e+04 * invT + (+3.914802356000000e+00 - Shift) -
      4.579773050000000e+00 * logT +
      T * (-2.026630015000000e-03 +
           T * (2.164078833333333e-07 +
                T * (-1.651761666666667e-11 + T * (5.698439600000000e-16))));
    // species 6: HO2
    species[6] =
      +3.102068390000000e+01 * invT + (+1.214610690000000e+00 - Shift) -
      4.172287410000000e+00 * logT +
      T * (-9.405881350000000e-04 +
           T * (5.771288100000000e-08 +
                T * (-1.622146241666667e-12 + T * (-8.812845250000000e-18))));
    // species 7: CO
    species[7] =
      -1.426611700000000e+04 * invT + (-2.968611800000000e+00 - Shift) -
      3.048485900000000e+00 * logT +
      T * (-6.758640500000000e-04 +
           T * (8.096567500000000e-08 +
                T * (-6.571137000000000e-12 + T * (2.349037300000000e-16))));
    // species 8: CO2
    species[8] =
      -4.902490400000000e+04 * invT + (+6.571406600000000e+00 - Shift) -
      4.636511100000000e+00 * logT +
      T * (-1.370728450000000e-03 +
           T * (1.659829316666667e-07 +
                T * (-1.336555500000000e-11 + T * (4.580992850000000e-16))));
    // species 9: CH4
    species[9] =
      -1.000959360000000e+04 * invT + (-8.251800570000000e+00 - Shift) -
      1.653262260000000e+00 * logT +
      T * (-5.013154950000000e-03 +
           T * (5.527687300000000e-07 +
                T * (-4.470692816666667e-11 + T * (1.573483790000000e-15))));
    // species 10: CH3
    species[10] =
      +1.650951300000000e+04 * invT + (-1.744359300000000e+00 - Shift) -
      2.978120600000000e+00 * logT +
      T * (-2.898926000000000e-03 +
           T * (3.292633333333333e-07 +
                T * (-2.560815833333334e-11 + T * (8.958708000000000e-16))));
    // species 11: CH3O2H
    species[11] =
      -1.829799840000000e+04 * invT + (+2.216464688000000e+01 - Shift) -
      7.765380580000000e+00 * logT +
      T * (-4.307498560000000e-03 +
           T * (4.966782250000000e-07 +
                T * (-3.905317258333333e-11 + T * (1.376696275000000e-15))));
    // species 13: CH3O
    species[13] =
      +3.781119400000000e+02 * invT + (+6.724592660000000e+00 - Shift) -
      4.757792380000000e+00 * logT +
      T * (-3.720712370000000e-03 +
           T * (4.495086266666666e-07 +
                T * (-3.650754200000000e-11 + T * (1.317685490000000e-15))));
    // species 14: CH2O
    species[14] =
      -1.454868310000000e+04 * invT + (-2.872552330000000e+00 - Shift) -
      3.169526650000000e+00 * logT +
      T * (-3.096602800000000e-03 +
           T * (3.750939433333333e-07 +
                T * (-3.049797166666667e-11 + T * (1.100747290000000e-15))));
    // species 15: HCO
    species[15] =
      +3.653429280000000e+03 * invT + (+3.392448600000000e-01 - Shift) -
      3.920015420000000e+00 * logT +
      T * (-1.261396620000000e-03 +
           T * (1.118340273333333e-07 +
                T * (-8.801329000000001e-12 + T * (3.718991305000000e-16))));
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    species[12] =
      +2.542788350000000e+02 * invT + (-1.494602945000000e+01 - Shift) -
      1.973392050000000e+00 * logT +
      T * (-7.677117000000000e-03 +
           T * (1.062191485000000e-06 +
                T * (-2.666088041666666e-11 + T * (-1.410969575000000e-14))));
  } else {
    // species 12: CH3O2
    species[12] =
      -1.562854410000000e+03 * invT + (+1.467447561000000e+01 - Shift) -
      6.479704870000000e+00 * logT +
      T * (-3.722005400000000e-03 +
           T * (4.205809250000000e-07 +
                T * (-3.246477466666667e-11 + T * (1.125911995000000e-15))));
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
  species[0] = +(+2.500000000000000e+00 - Shift) + 2.547366000000000e+04 * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    species[1] =
      +(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
      T * (-1.498367080000000e-03 +
           T * (3.282434003333333e-06 +
                T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))));
    // species 2: O
    species[2] =
      +(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
      T * (-1.639659420000000e-03 +
           T * (2.214354653333333e-06 +
                T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))));
    // species 3: H2O
    species[3] =
      +(+4.198635200000000e+00 - Shift) - 3.029372600000000e+04 * invT +
      T * (-1.018200850000000e-03 +
           T * (2.173447200000000e-06 +
                T * (-1.371981725000000e-09 + T * (3.543936000000000e-13))));
    // species 4: OH
    species[4] =
      +(+3.991984240000000e+00 - Shift) + 3.368898360000000e+03 * invT +
      T * (-1.200533275000000e-03 +
           T * (1.538880110000000e-06 +
                T * (-9.697907650000000e-10 + T * (2.726390040000000e-13))));
    // species 5: H2O2
    species[5] =
      +(+4.315151490000000e+00 - Shift) - 1.770674370000000e+04 * invT +
      T * (-4.236953110000000e-04 +
           T * (5.880144100000000e-06 +
                T * (-5.669073600000000e-09 + T * (1.817900316000000e-12))));
    // species 6: HO2
    species[6] =
      +(+4.301798070000000e+00 - Shift) + 2.640184850000000e+02 * invT +
      T * (-2.374560485000000e-03 +
           T * (7.052763500000001e-06 +
                T * (-6.069097850000000e-09 + T * (1.858450450000000e-12))));
    // species 7: CO
    species[7] =
      +(+3.579533500000000e+00 - Shift) - 1.434408600000000e+04 * invT +
      T * (-3.051768450000000e-04 +
           T * (3.389381000000000e-07 +
                T * (2.267514650000000e-10 + T * (-1.808848980000000e-13))));
    // species 8: CO2
    species[8] =
      +(+2.356813000000000e+00 - Shift) - 4.837197100000000e+04 * invT +
      T * (4.492064950000000e-03 +
           T * (-2.374021066666667e-06 +
                T * (6.143252000000000e-10 + T * (-2.857709600000000e-14))));
    // species 9: CH4
    species[9] =
      +(+5.149114680000000e+00 - Shift) - 1.024659830000000e+04 * invT +
      T * (-6.831100450000000e-03 +
           T * (1.638179736666667e-05 +
                T * (-1.210616917500000e-08 + T * (3.332068820000000e-12))));
    // species 10: CH3
    species[10] =
      +(+3.657179700000000e+00 - Shift) + 1.642271600000000e+04 * invT +
      T * (1.063298950000000e-03 +
           T * (1.819462766666667e-06 +
                T * (-1.654525075000000e-09 + T * (4.931414800000000e-13))));
    // species 11: CH3O2H
    species[11] =
      +(+2.905408970000000e+00 - Shift) - 1.688946320000000e+04 * invT +
      T * (8.749736750000001e-03 +
           T * (1.760812100000000e-06 +
                T * (-6.320681875000000e-09 + T * (2.687364240000000e-12))));
    // species 13: CH3O
    species[13] =
      +(+3.711805020000000e+00 - Shift) + 1.295697600000000e+03 * invT +
      T * (-1.402316530000000e-03 +
           T * (1.255169903333333e-05 +
                T * (-1.182680222500000e-08 + T * (3.731768400000000e-12))));
    // species 14: CH2O
    species[14] =
      +(+4.793723120000000e+00 - Shift) - 1.437919530000000e+04 * invT +
      T * (-4.954166610000000e-03 +
           T * (1.244066633333333e-05 +
                T * (-9.482130924999999e-09 + T * (2.635452820000000e-12))));
    // species 15: HCO
    species[15] =
      +(+4.237546100000000e+00 - Shift) + 3.872411850000000e+03 * invT +
      T * (-1.660376285000000e-03 +
           T * (4.667675466666667e-06 +
                T * (-3.355999875000000e-09 + T * (8.748324160000001e-13))));
  } else {
    // species 1: O2
    species[1] =
      +(+3.660960650000000e+00 - Shift) - 1.215977180000000e+03 * invT +
      T * (3.281829055000000e-04 +
           T * (-4.704987566666666e-08 +
                T * (5.144948375000000e-12 + T * (-2.598268720000000e-16))));
    // species 2: O
    species[2] =
      +(+2.543636970000000e+00 - Shift) + 2.922601200000000e+04 * invT +
      T * (-1.365812430000000e-05 +
           T * (-1.396765066666667e-09 +
                T * (1.238704612500000e-12 + T * (-9.591073879999999e-17))));
    // species 3: H2O
    species[3] =
      +(+2.677038900000000e+00 - Shift) - 2.988589400000000e+04 * invT +
      T * (1.486590800000000e-03 +
           T * (-2.579229633333333e-07 +
                T * (2.360837850000000e-11 + T * (-8.537998200000000e-16))));
    // species 4: OH
    species[4] =
      +(+2.838530330000000e+00 - Shift) + 3.697808080000000e+03 * invT +
      T * (5.537064450000000e-04 +
           T * (-9.800006966666665e-08 +
                T * (1.051746822500000e-11 + T * (-4.845797800000000e-16))));
    // species 5: H2O2
    species[5] =
      +(+4.579773050000000e+00 - Shift) - 1.800717750000000e+04 * invT +
      T * (2.026630015000000e-03 +
           T * (-4.328157666666667e-07 +
                T * (4.955285000000000e-11 + T * (-2.279375840000000e-15))));
    // species 6: HO2
    species[6] =
      +(+4.172287410000000e+00 - Shift) + 3.102068390000000e+01 * invT +
      T * (9.405881350000000e-04 +
           T * (-1.154257620000000e-07 +
                T * (4.866438725000000e-12 + T * (3.525138100000000e-17))));
    // species 7: CO
    species[7] =
      +(+3.048485900000000e+00 - Shift) - 1.426611700000000e+04 * invT +
      T * (6.758640500000000e-04 +
           T * (-1.619313500000000e-07 +
                T * (1.971341100000000e-11 + T * (-9.396149200000000e-16))));
    // species 8: CO2
    species[8] =
      +(+4.636511100000000e+00 - Shift) - 4.902490400000000e+04 * invT +
      T * (1.370728450000000e-03 +
           T * (-3.319658633333334e-07 +
                T * (4.009666500000000e-11 + T * (-1.832397140000000e-15))));
    // species 9: CH4
    species[9] =
      +(+1.653262260000000e+00 - Shift) - 1.000959360000000e+04 * invT +
      T * (5.013154950000000e-03 +
           T * (-1.105537460000000e-06 +
                T * (1.341207845000000e-10 + T * (-6.293935160000000e-15))));
    // species 10: CH3
    species[10] =
      +(+2.978120600000000e+00 - Shift) + 1.650951300000000e+04 * invT +
      T * (2.898926000000000e-03 +
           T * (-6.585266666666667e-07 +
                T * (7.682447500000000e-11 + T * (-3.583483200000000e-15))));
    // species 11: CH3O2H
    species[11] =
      +(+7.765380580000000e+00 - Shift) - 1.829799840000000e+04 * invT +
      T * (4.307498560000000e-03 +
           T * (-9.933564500000001e-07 +
                T * (1.171595177500000e-10 + T * (-5.506785100000000e-15))));
    // species 13: CH3O
    species[13] =
      +(+4.757792380000000e+00 - Shift) + 3.781119400000000e+02 * invT +
      T * (3.720712370000000e-03 +
           T * (-8.990172533333333e-07 +
                T * (1.095226260000000e-10 + T * (-5.270741960000000e-15))));
    // species 14: CH2O
    species[14] =
      +(+3.169526650000000e+00 - Shift) - 1.454868310000000e+04 * invT +
      T * (3.096602800000000e-03 +
           T * (-7.501878866666666e-07 +
                T * (9.149391500000000e-11 + T * (-4.402989160000000e-15))));
    // species 15: HCO
    species[15] =
      +(+3.920015420000000e+00 - Shift) + 3.653429280000000e+03 * invT +
      T * (1.261396620000000e-03 +
           T * (-2.236680546666667e-07 +
                T * (2.640398700000000e-11 + T * (-1.487596522000000e-15))));
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    species[12] =
      +(+1.973392050000000e+00 - Shift) + 2.542788350000000e+02 * invT +
      T * (7.677117000000000e-03 +
           T * (-2.124382970000000e-06 +
                T * (7.998264125000000e-11 + T * (5.643878300000000e-14))));
  } else {
    // species 12: CH3O2
    species[12] =
      +(+6.479704870000000e+00 - Shift) - 1.562854410000000e+03 * invT +
      T * (3.722005400000000e-03 +
           T * (-8.411618500000000e-07 +
                T * (9.739432400000000e-11 + T * (-4.503647980000000e-15))));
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
  species[0] = +2.500000000000000e+00 * logT - 4.466828500000000e-01;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    species[1] =
      +3.782456360000000e+00 * logT + 3.657675730000000e+00 +
      T * (-2.996734160000000e-03 +
           T * (4.923651005000000e-06 +
                T * (-3.227098363333333e-09 + T * (8.109320925000000e-13))));
    // species 2: O
    species[2] =
      +3.168267100000000e+00 * logT + 2.051933460000000e+00 +
      T * (-3.279318840000000e-03 +
           T * (3.321531980000000e-06 +
                T * (-2.042688746666667e-09 + T * (5.281649275000000e-13))));
    // species 3: H2O
    species[3] =
      +4.198635200000000e+00 * logT - 8.490090100000000e-01 +
      T * (-2.036401700000000e-03 +
           T * (3.260170800000000e-06 +
                T * (-1.829308966666667e-09 + T * (4.429920000000000e-13))));
    // species 4: OH
    species[4] =
      +3.991984240000000e+00 * logT - 1.039984770000000e-01 +
      T * (-2.401066550000000e-03 +
           T * (2.308320165000000e-06 +
                T * (-1.293054353333333e-09 + T * (3.407987550000000e-13))));
    // species 5: H2O2
    species[5] =
      +4.315151490000000e+00 * logT + 3.273733190000000e+00 +
      T * (-8.473906220000000e-04 +
           T * (8.820216150000000e-06 +
                T * (-7.558764800000000e-09 + T * (2.272375395000000e-12))));
    // species 6: HO2
    species[6] =
      +4.301798070000000e+00 * logT + 3.716662200000000e+00 +
      T * (-4.749120970000000e-03 +
           T * (1.057914525000000e-05 +
                T * (-8.092130466666667e-09 + T * (2.323063062500000e-12))));
    // species 7: CO
    species[7] =
      +3.579533500000000e+00 * logT + 3.508409300000000e+00 +
      T * (-6.103536900000000e-04 +
           T * (5.084071500000000e-07 +
                T * (3.023352866666667e-10 + T * (-2.261061225000000e-13))));
    // species 8: CO2
    species[8] =
      +2.356813000000000e+00 * logT + 9.900903500000000e+00 +
      T * (8.984129900000000e-03 +
           T * (-3.561031600000000e-06 +
                T * (8.191002666666667e-10 + T * (-3.572137000000000e-14))));
    // species 9: CH4
    species[9] =
      +5.149114680000000e+00 * logT - 4.638488420000000e+00 +
      T * (-1.366220090000000e-02 +
           T * (2.457269605000000e-05 +
                T * (-1.614155890000000e-08 + T * (4.165086025000000e-12))));
    // species 10: CH3
    species[10] =
      +3.657179700000000e+00 * logT + 1.673535400000000e+00 +
      T * (2.126597900000000e-03 +
           T * (2.729194150000000e-06 +
                T * (-2.206033433333333e-09 + T * (6.164268500000000e-13))));
    // species 11: CH3O2H
    species[11] =
      +2.905408970000000e+00 * logT + 1.137419870000000e+01 +
      T * (1.749947350000000e-02 +
           T * (2.641218150000000e-06 +
                T * (-8.427575833333334e-09 + T * (3.359205300000000e-12))));
    // species 13: CH3O
    species[13] =
      +3.711805020000000e+00 * logT + 6.572408640000000e+00 +
      T * (-2.804633060000000e-03 +
           T * (1.882754855000000e-05 +
                T * (-1.576906963333333e-08 + T * (4.664710500000000e-12))));
    // species 14: CH2O
    species[14] =
      +4.793723120000000e+00 * logT + 6.027980580000000e-01 +
      T * (-9.908333219999999e-03 +
           T * (1.866099950000000e-05 +
                T * (-1.264284123333333e-08 + T * (3.294316025000000e-12))));
    // species 15: HCO
    species[15] =
      +4.237546100000000e+00 * logT + 3.308348690000000e+00 +
      T * (-3.320752570000000e-03 +
           T * (7.001513200000000e-06 +
                T * (-4.474666500000000e-09 + T * (1.093540520000000e-12))));
  } else {
    // species 1: O2
    species[1] =
      +3.660960650000000e+00 * logT + 3.415362790000000e+00 +
      T * (6.563658110000000e-04 +
           T * (-7.057481349999999e-08 +
                T * (6.859931166666666e-12 + T * (-3.247835900000000e-16))));
    // species 2: O
    species[2] =
      +2.543636970000000e+00 * logT + 4.922294570000000e+00 +
      T * (-2.731624860000000e-05 +
           T * (-2.095147600000000e-09 +
                T * (1.651606150000000e-12 + T * (-1.198884235000000e-16))));
    // species 3: H2O
    species[3] =
      +2.677038900000000e+00 * logT + 6.882550000000000e+00 +
      T * (2.973181600000000e-03 +
           T * (-3.868844450000000e-07 +
                T * (3.147783800000000e-11 + T * (-1.067249775000000e-15))));
    // species 4: OH
    species[4] =
      +2.838530330000000e+00 * logT + 5.844946520000000e+00 +
      T * (1.107412890000000e-03 +
           T * (-1.470001045000000e-07 +
                T * (1.402329096666667e-11 + T * (-6.057247250000000e-16))));
    // species 5: H2O2
    species[5] =
      +4.579773050000000e+00 * logT + 6.649706940000000e-01 +
      T * (4.053260030000000e-03 +
           T * (-6.492236500000000e-07 +
                T * (6.607046666666666e-11 + T * (-2.849219800000000e-15))));
    // species 6: HO2
    species[6] =
      +4.172287410000000e+00 * logT + 2.957676720000000e+00 +
      T * (1.881176270000000e-03 +
           T * (-1.731386430000000e-07 +
                T * (6.488584966666667e-12 + T * (4.406422625000000e-17))));
    // species 7: CO
    species[7] =
      +3.048485900000000e+00 * logT + 6.017097700000000e+00 +
      T * (1.351728100000000e-03 +
           T * (-2.428970250000000e-07 +
                T * (2.628454800000000e-11 + T * (-1.174518650000000e-15))));
    // species 8: CO2
    species[8] =
      +4.636511100000000e+00 * logT - 1.934895500000000e+00 +
      T * (2.741456900000000e-03 +
           T * (-4.979487950000000e-07 +
                T * (5.346222000000000e-11 + T * (-2.290496425000000e-15))));
    // species 9: CH4
    species[9] =
      +1.653262260000000e+00 * logT + 9.905062830000000e+00 +
      T * (1.002630990000000e-02 +
           T * (-1.658306190000000e-06 +
                T * (1.788277126666667e-10 + T * (-7.867418950000000e-15))));
    // species 10: CH3
    species[10] =
      +2.978120600000000e+00 * logT + 4.722479900000000e+00 +
      T * (5.797852000000000e-03 +
           T * (-9.877900000000000e-07 +
                T * (1.024326333333333e-10 + T * (-4.479354000000000e-15))));
    // species 11: CH3O2H
    species[11] =
      +7.765380580000000e+00 * logT - 1.439926630000000e+01 +
      T * (8.614997120000000e-03 +
           T * (-1.490034675000000e-06 +
                T * (1.562126903333333e-10 + T * (-6.883481375000000e-15))));
    // species 13: CH3O
    species[13] =
      +4.757792380000000e+00 * logT - 1.966800280000000e+00 +
      T * (7.441424740000000e-03 +
           T * (-1.348525880000000e-06 +
                T * (1.460301680000000e-10 + T * (-6.588427450000000e-15))));
    // species 14: CH2O
    species[14] =
      +3.169526650000000e+00 * logT + 6.042078980000000e+00 +
      T * (6.193205600000000e-03 +
           T * (-1.125281830000000e-06 +
                T * (1.219918866666667e-10 + T * (-5.503736450000000e-15))));
    // species 15: HCO
    species[15] =
      +3.920015420000000e+00 * logT + 3.580770560000000e+00 +
      T * (2.522793240000000e-03 +
           T * (-3.355020820000000e-07 +
                T * (3.520531600000000e-11 + T * (-1.859495652500000e-15))));
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    species[12] =
      +1.973392050000000e+00 * logT + 1.691942150000000e+01 +
      T * (1.535423400000000e-02 +
           T * (-3.186574455000000e-06 +
                T * (1.066435216666667e-10 + T * (7.054847875000000e-14))));
  } else {
    // species 12: CH3O2
    species[12] =
      +6.479704870000000e+00 * logT - 8.194770739999999e+00 +
      T * (7.444010800000000e-03 +
           T * (-1.261742775000000e-06 +
                T * (1.298590986666667e-10 + T * (-5.629559975000000e-15))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  // species 0: H
  species[0] = 0.0;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    species[1] =
      -2.996734160000000e-03 +
      T * (1.969460402000000e-05 +
           T * (-2.904388527000000e-08 + T * (1.297491348000000e-11)));
    // species 2: O
    species[2] =
      -3.279318840000000e-03 +
      T * (1.328612792000000e-05 +
           T * (-1.838419872000000e-08 + T * (8.450638840000000e-12)));
    // species 3: H2O
    species[3] =
      -2.036401700000000e-03 +
      T * (1.304068320000000e-05 +
           T * (-1.646378070000000e-08 + T * (7.087872000000000e-12)));
    // species 4: OH
    species[4] =
      -2.401066550000000e-03 +
      T * (9.233280660000001e-06 +
           T * (-1.163748918000000e-08 + T * (5.452780080000000e-12)));
    // species 5: H2O2
    species[5] =
      -8.473906220000000e-04 +
      T * (3.528086460000000e-05 +
           T * (-6.802888320000000e-08 + T * (3.635800632000000e-11)));
    // species 6: HO2
    species[6] =
      -4.749120970000000e-03 +
      T * (4.231658100000000e-05 +
           T * (-7.282917420000001e-08 + T * (3.716900900000000e-11)));
    // species 7: CO
    species[7] =
      -6.103536900000000e-04 +
      T * (2.033628600000000e-06 +
           T * (2.721017580000000e-09 + T * (-3.617697960000000e-12)));
    // species 8: CO2
    species[8] =
      +8.984129900000000e-03 +
      T * (-1.424412640000000e-05 +
           T * (7.371902400000000e-09 + T * (-5.715419200000000e-13)));
    // species 9: CH4
    species[9] =
      -1.366220090000000e-02 +
      T * (9.829078420000000e-05 +
           T * (-1.452740301000000e-07 + T * (6.664137640000000e-11)));
    // species 10: CH3
    species[10] =
      +2.126597900000000e-03 +
      T * (1.091677660000000e-05 +
           T * (-1.985430090000000e-08 + T * (9.862829600000000e-12)));
    // species 11: CH3O2H
    species[11] =
      +1.749947350000000e-02 +
      T * (1.056487260000000e-05 +
           T * (-7.584818250000001e-08 + T * (5.374728480000000e-11)));
    // species 13: CH3O
    species[13] =
      -2.804633060000000e-03 +
      T * (7.531019420000000e-05 +
           T * (-1.419216267000000e-07 + T * (7.463536800000000e-11)));
    // species 14: CH2O
    species[14] =
      -9.908333219999999e-03 +
      T * (7.464399799999999e-05 +
           T * (-1.137855711000000e-07 + T * (5.270905640000000e-11)));
    // species 15: HCO
    species[15] =
      -3.320752570000000e-03 +
      T * (2.800605280000000e-05 +
           T * (-4.027199850000000e-08 + T * (1.749664832000000e-11)));
  } else {
    // species 1: O2
    species[1] =
      +6.563658110000000e-04 +
      T * (-2.822992540000000e-07 +
           T * (6.173938050000000e-11 + T * (-5.196537440000000e-15)));
    // species 2: O
    species[2] =
      -2.731624860000000e-05 +
      T * (-8.380590399999999e-09 +
           T * (1.486445535000000e-11 + T * (-1.918214776000000e-15)));
    // species 3: H2O
    species[3] =
      +2.973181600000000e-03 +
      T * (-1.547537780000000e-06 +
           T * (2.833005420000000e-10 + T * (-1.707599640000000e-14)));
    // species 4: OH
    species[4] =
      +1.107412890000000e-03 +
      T * (-5.880004180000000e-07 +
           T * (1.262096187000000e-10 + T * (-9.691595600000001e-15)));
    // species 5: H2O2
    species[5] =
      +4.053260030000000e-03 +
      T * (-2.596894600000000e-06 +
           T * (5.946341999999999e-10 + T * (-4.558751680000000e-14)));
    // species 6: HO2
    species[6] =
      +1.881176270000000e-03 +
      T * (-6.925545720000000e-07 +
           T * (5.839726470000000e-11 + T * (7.050276200000000e-16)));
    // species 7: CO
    species[7] =
      +1.351728100000000e-03 +
      T * (-9.715881000000000e-07 +
           T * (2.365609320000000e-10 + T * (-1.879229840000000e-14)));
    // species 8: CO2
    species[8] =
      +2.741456900000000e-03 +
      T * (-1.991795180000000e-06 +
           T * (4.811599800000000e-10 + T * (-3.664794280000000e-14)));
    // species 9: CH4
    species[9] =
      +1.002630990000000e-02 +
      T * (-6.633224760000000e-06 +
           T * (1.609449414000000e-09 + T * (-1.258787032000000e-13)));
    // species 10: CH3
    species[10] =
      +5.797852000000000e-03 +
      T * (-3.951160000000000e-06 +
           T * (9.218937000000001e-10 + T * (-7.166966400000000e-14)));
    // species 11: CH3O2H
    species[11] =
      +8.614997120000000e-03 +
      T * (-5.960138700000000e-06 +
           T * (1.405914213000000e-09 + T * (-1.101357020000000e-13)));
    // species 13: CH3O
    species[13] =
      +7.441424740000000e-03 +
      T * (-5.394103520000000e-06 +
           T * (1.314271512000000e-09 + T * (-1.054148392000000e-13)));
    // species 14: CH2O
    species[14] =
      +6.193205600000000e-03 +
      T * (-4.501127320000000e-06 +
           T * (1.097926980000000e-09 + T * (-8.805978319999999e-14)));
    // species 15: HCO
    species[15] =
      +2.522793240000000e-03 +
      T * (-1.342008328000000e-06 +
           T * (3.168478440000000e-10 + T * (-2.975193044000000e-14)));
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    species[12] =
      +1.535423400000000e-02 +
      T * (-1.274629782000000e-05 +
           T * (9.597916949999998e-10 + T * (1.128775660000000e-12)));
  } else {
    // species 12: CH3O2
    species[12] =
      +7.444010800000000e-03 +
      T * (-5.046971100000000e-06 +
           T * (1.168731888000000e-09 + T * (-9.007295960000000e-14)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[16]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 16; ++id) {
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

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    result +=
      y[1] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 2: O
    result +=
      y[2] *
      (+(+3.168267100000000e+00 - Shift) +
       T * (-3.279318840000000e-03 +
            T * (6.643063960000000e-06 +
                 T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))))) *
      0.0625039064941559;
    // species 3: H2O
    result +=
      y[3] *
      (+(+4.198635200000000e+00 - Shift) +
       T * (-2.036401700000000e-03 +
            T * (6.520341600000000e-06 +
                 T * (-5.487926900000000e-09 + T * (1.771968000000000e-12))))) *
      0.0555092978073827;
    // species 4: OH
    result +=
      y[4] *
      (+(+3.991984240000000e+00 - Shift) +
       T * (-2.401066550000000e-03 +
            T * (4.616640330000000e-06 +
                 T * (-3.879163060000000e-09 + T * (1.363195020000000e-12))))) *
      0.0587993179279120;
    // species 5: H2O2
    result +=
      y[5] *
      (+(+4.315151490000000e+00 - Shift) +
       T * (-8.473906220000000e-04 +
            T * (1.764043230000000e-05 +
                 T * (-2.267629440000000e-08 + T * (9.089501580000000e-12))))) *
      0.0293996589639560;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.301798070000000e+00 - Shift) +
       T * (-4.749120970000000e-03 +
            T * (2.115829050000000e-05 +
                 T * (-2.427639140000000e-08 + T * (9.292252250000001e-12))))) *
      0.0302975216627280;
    // species 7: CO
    result +=
      y[7] *
      (+(+3.579533500000000e+00 - Shift) +
       T * (-6.103536900000000e-04 +
            T * (1.016814300000000e-06 +
                 T * (9.070058600000000e-10 + T * (-9.044244900000000e-13))))) *
      0.0357015351660121;
    // species 8: CO2
    result +=
      y[8] *
      (+(+2.356813000000000e+00 - Shift) +
       T * (8.984129900000000e-03 +
            T * (-7.122063200000000e-06 +
                 T * (2.457300800000000e-09 + T * (-1.428854800000000e-13))))) *
      0.0227226249176305;
    // species 9: CH4
    result +=
      y[9] *
      (+(+5.149114680000000e+00 - Shift) +
       T * (-1.366220090000000e-02 +
            T * (4.914539210000000e-05 +
                 T * (-4.842467670000000e-08 + T * (1.666034410000000e-11))))) *
      0.0623324814560868;
    // species 10: CH3
    result +=
      y[10] *
      (+(+3.657179700000000e+00 - Shift) +
       T * (2.126597900000000e-03 +
            T * (5.458388300000000e-06 +
                 T * (-6.618100300000000e-09 + T * (2.465707400000000e-12))))) *
      0.0665114732291320;
    // species 11: CH3O2H
    result +=
      y[11] *
      (+(+2.905408970000000e+00 - Shift) +
       T * (1.749947350000000e-02 +
            T * (5.282436300000000e-06 +
                 T * (-2.528272750000000e-08 + T * (1.343682120000000e-11))))) *
      0.0208155533814866;
    // species 13: CH3O
    result +=
      y[13] *
      (+(+3.711805020000000e+00 - Shift) +
       T * (-2.804633060000000e-03 +
            T * (3.765509710000000e-05 +
                 T * (-4.730720890000000e-08 + T * (1.865884200000000e-11))))) *
      0.0322227234645872;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+4.793723120000000e+00 - Shift) +
       T * (-9.908333219999999e-03 +
            T * (3.732199900000000e-05 +
                 T * (-3.792852370000000e-08 + T * (1.317726410000000e-11))))) *
      0.0333044694598015;
    // species 15: HCO
    result +=
      y[15] *
      (+(+4.237546100000000e+00 - Shift) +
       T * (-3.320752570000000e-03 +
            T * (1.400302640000000e-05 +
                 T * (-1.342399950000000e-08 + T * (4.374162080000000e-12))))) *
      0.0344613688055690;
  } else {
    // species 1: O2
    result +=
      y[1] *
      (+(+3.660960650000000e+00 - Shift) +
       T * (6.563658110000000e-04 +
            T * (-1.411496270000000e-07 +
                 T * (2.057979350000000e-11 + T * (-1.299134360000000e-15))))) *
      0.0312519532470779;
    // species 2: O
    result +=
      y[2] *
      (+(+2.543636970000000e+00 - Shift) +
       T * (-2.731624860000000e-05 +
            T * (-4.190295200000000e-09 +
                 T * (4.954818450000000e-12 + T * (-4.795536940000000e-16))))) *
      0.0625039064941559;
    // species 3: H2O
    result +=
      y[3] *
      (+(+2.677038900000000e+00 - Shift) +
       T * (2.973181600000000e-03 +
            T * (-7.737688900000000e-07 +
                 T * (9.443351400000000e-11 + T * (-4.268999100000000e-15))))) *
      0.0555092978073827;
    // species 4: OH
    result +=
      y[4] *
      (+(+2.838530330000000e+00 - Shift) +
       T * (1.107412890000000e-03 +
            T * (-2.940002090000000e-07 +
                 T * (4.206987290000000e-11 + T * (-2.422898900000000e-15))))) *
      0.0587993179279120;
    // species 5: H2O2
    result +=
      y[5] *
      (+(+4.579773050000000e+00 - Shift) +
       T * (4.053260030000000e-03 +
            T * (-1.298447300000000e-06 +
                 T * (1.982114000000000e-10 + T * (-1.139687920000000e-14))))) *
      0.0293996589639560;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.172287410000000e+00 - Shift) +
       T * (1.881176270000000e-03 +
            T * (-3.462772860000000e-07 +
                 T * (1.946575490000000e-11 + T * (1.762569050000000e-16))))) *
      0.0302975216627280;
    // species 7: CO
    result +=
      y[7] *
      (+(+3.048485900000000e+00 - Shift) +
       T * (1.351728100000000e-03 +
            T * (-4.857940500000000e-07 +
                 T * (7.885364400000000e-11 + T * (-4.698074600000000e-15))))) *
      0.0357015351660121;
    // species 8: CO2
    result +=
      y[8] *
      (+(+4.636511100000000e+00 - Shift) +
       T * (2.741456900000000e-03 +
            T * (-9.958975900000000e-07 +
                 T * (1.603866600000000e-10 + T * (-9.161985700000000e-15))))) *
      0.0227226249176305;
    // species 9: CH4
    result +=
      y[9] *
      (+(+1.653262260000000e+00 - Shift) +
       T * (1.002630990000000e-02 +
            T * (-3.316612380000000e-06 +
                 T * (5.364831380000000e-10 + T * (-3.146967580000000e-14))))) *
      0.0623324814560868;
    // species 10: CH3
    result +=
      y[10] *
      (+(+2.978120600000000e+00 - Shift) +
       T * (5.797852000000000e-03 +
            T * (-1.975580000000000e-06 +
                 T * (3.072979000000000e-10 + T * (-1.791741600000000e-14))))) *
      0.0665114732291320;
    // species 11: CH3O2H
    result +=
      y[11] *
      (+(+7.765380580000000e+00 - Shift) +
       T * (8.614997120000000e-03 +
            T * (-2.980069350000000e-06 +
                 T * (4.686380710000000e-10 + T * (-2.753392550000000e-14))))) *
      0.0208155533814866;
    // species 13: CH3O
    result +=
      y[13] *
      (+(+4.757792380000000e+00 - Shift) +
       T * (7.441424740000000e-03 +
            T * (-2.697051760000000e-06 +
                 T * (4.380905040000000e-10 + T * (-2.635370980000000e-14))))) *
      0.0322227234645872;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+3.169526650000000e+00 - Shift) +
       T * (6.193205600000000e-03 +
            T * (-2.250563660000000e-06 +
                 T * (3.659756600000000e-10 + T * (-2.201494580000000e-14))))) *
      0.0333044694598015;
    // species 15: HCO
    result +=
      y[15] *
      (+(+3.920015420000000e+00 - Shift) +
       T * (2.522793240000000e-03 +
            T * (-6.710041640000000e-07 +
                 T * (1.056159480000000e-10 + T * (-7.437982610000000e-15))))) *
      0.0344613688055690;
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    result +=
      y[12] *
      (+(+1.973392050000000e+00 - Shift) +
       T * (1.535423400000000e-02 +
            T * (-6.373148910000000e-06 +
                 T * (3.199305650000000e-10 + T * (2.821939150000000e-13))))) *
      0.0212616673399528;
  } else {
    // species 12: CH3O2
    result +=
      y[12] *
      (+(+6.479704870000000e+00 - Shift) +
       T * (7.444010800000000e-03 +
            T * (-2.523485550000000e-06 +
                 T * (3.895772960000000e-10 + T * (-2.251823990000000e-14))))) *
      0.0212616673399528;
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
  amrex::Real cvor[16]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 16; ++id) {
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
  amrex::Real hml[16];                       //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 16; ++id) {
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
            (+(+2.500000000000000e+00 - Shift) + 2.547366000000000e+04 * invT) *
            0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    result +=
      y[1] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    // species 2: O
    result +=
      y[2] *
      (+(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
       T * (-1.639659420000000e-03 +
            T * (2.214354653333333e-06 +
                 T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))))) *
      0.0625039064941559;
    // species 3: H2O
    result +=
      y[3] *
      (+(+4.198635200000000e+00 - Shift) - 3.029372600000000e+04 * invT +
       T * (-1.018200850000000e-03 +
            T * (2.173447200000000e-06 +
                 T * (-1.371981725000000e-09 + T * (3.543936000000000e-13))))) *
      0.0555092978073827;
    // species 4: OH
    result +=
      y[4] *
      (+(+3.991984240000000e+00 - Shift) + 3.368898360000000e+03 * invT +
       T * (-1.200533275000000e-03 +
            T * (1.538880110000000e-06 +
                 T * (-9.697907650000000e-10 + T * (2.726390040000000e-13))))) *
      0.0587993179279120;
    // species 5: H2O2
    result +=
      y[5] *
      (+(+4.315151490000000e+00 - Shift) - 1.770674370000000e+04 * invT +
       T * (-4.236953110000000e-04 +
            T * (5.880144100000000e-06 +
                 T * (-5.669073600000000e-09 + T * (1.817900316000000e-12))))) *
      0.0293996589639560;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.301798070000000e+00 - Shift) + 2.640184850000000e+02 * invT +
       T * (-2.374560485000000e-03 +
            T * (7.052763500000001e-06 +
                 T * (-6.069097850000000e-09 + T * (1.858450450000000e-12))))) *
      0.0302975216627280;
    // species 7: CO
    result +=
      y[7] *
      (+(+3.579533500000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768450000000e-04 +
            T * (3.389381000000000e-07 +
                 T * (2.267514650000000e-10 + T * (-1.808848980000000e-13))))) *
      0.0357015351660121;
    // species 8: CO2
    result +=
      y[8] *
      (+(+2.356813000000000e+00 - Shift) - 4.837197100000000e+04 * invT +
       T * (4.492064950000000e-03 +
            T * (-2.374021066666667e-06 +
                 T * (6.143252000000000e-10 + T * (-2.857709600000000e-14))))) *
      0.0227226249176305;
    // species 9: CH4
    result +=
      y[9] *
      (+(+5.149114680000000e+00 - Shift) - 1.024659830000000e+04 * invT +
       T * (-6.831100450000000e-03 +
            T * (1.638179736666667e-05 +
                 T * (-1.210616917500000e-08 + T * (3.332068820000000e-12))))) *
      0.0623324814560868;
    // species 10: CH3
    result +=
      y[10] *
      (+(+3.657179700000000e+00 - Shift) + 1.642271600000000e+04 * invT +
       T * (1.063298950000000e-03 +
            T * (1.819462766666667e-06 +
                 T * (-1.654525075000000e-09 + T * (4.931414800000000e-13))))) *
      0.0665114732291320;
    // species 11: CH3O2H
    result +=
      y[11] *
      (+(+2.905408970000000e+00 - Shift) - 1.688946320000000e+04 * invT +
       T * (8.749736750000001e-03 +
            T * (1.760812100000000e-06 +
                 T * (-6.320681875000000e-09 + T * (2.687364240000000e-12))))) *
      0.0208155533814866;
    // species 13: CH3O
    result +=
      y[13] *
      (+(+3.711805020000000e+00 - Shift) + 1.295697600000000e+03 * invT +
       T * (-1.402316530000000e-03 +
            T * (1.255169903333333e-05 +
                 T * (-1.182680222500000e-08 + T * (3.731768400000000e-12))))) *
      0.0322227234645872;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+4.793723120000000e+00 - Shift) - 1.437919530000000e+04 * invT +
       T * (-4.954166610000000e-03 +
            T * (1.244066633333333e-05 +
                 T * (-9.482130924999999e-09 + T * (2.635452820000000e-12))))) *
      0.0333044694598015;
    // species 15: HCO
    result +=
      y[15] *
      (+(+4.237546100000000e+00 - Shift) + 3.872411850000000e+03 * invT +
       T * (-1.660376285000000e-03 +
            T * (4.667675466666667e-06 +
                 T * (-3.355999875000000e-09 + T * (8.748324160000001e-13))))) *
      0.0344613688055690;
  } else {
    // species 1: O2
    result +=
      y[1] *
      (+(+3.660960650000000e+00 - Shift) - 1.215977180000000e+03 * invT +
       T * (3.281829055000000e-04 +
            T * (-4.704987566666666e-08 +
                 T * (5.144948375000000e-12 + T * (-2.598268720000000e-16))))) *
      0.0312519532470779;
    // species 2: O
    result +=
      y[2] *
      (+(+2.543636970000000e+00 - Shift) + 2.922601200000000e+04 * invT +
       T * (-1.365812430000000e-05 +
            T * (-1.396765066666667e-09 +
                 T * (1.238704612500000e-12 + T * (-9.591073879999999e-17))))) *
      0.0625039064941559;
    // species 3: H2O
    result +=
      y[3] *
      (+(+2.677038900000000e+00 - Shift) - 2.988589400000000e+04 * invT +
       T * (1.486590800000000e-03 +
            T * (-2.579229633333333e-07 +
                 T * (2.360837850000000e-11 + T * (-8.537998200000000e-16))))) *
      0.0555092978073827;
    // species 4: OH
    result +=
      y[4] *
      (+(+2.838530330000000e+00 - Shift) + 3.697808080000000e+03 * invT +
       T * (5.537064450000000e-04 +
            T * (-9.800006966666665e-08 +
                 T * (1.051746822500000e-11 + T * (-4.845797800000000e-16))))) *
      0.0587993179279120;
    // species 5: H2O2
    result +=
      y[5] *
      (+(+4.579773050000000e+00 - Shift) - 1.800717750000000e+04 * invT +
       T * (2.026630015000000e-03 +
            T * (-4.328157666666667e-07 +
                 T * (4.955285000000000e-11 + T * (-2.279375840000000e-15))))) *
      0.0293996589639560;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.172287410000000e+00 - Shift) + 3.102068390000000e+01 * invT +
       T * (9.405881350000000e-04 +
            T * (-1.154257620000000e-07 +
                 T * (4.866438725000000e-12 + T * (3.525138100000000e-17))))) *
      0.0302975216627280;
    // species 7: CO
    result +=
      y[7] *
      (+(+3.048485900000000e+00 - Shift) - 1.426611700000000e+04 * invT +
       T * (6.758640500000000e-04 +
            T * (-1.619313500000000e-07 +
                 T * (1.971341100000000e-11 + T * (-9.396149200000000e-16))))) *
      0.0357015351660121;
    // species 8: CO2
    result +=
      y[8] *
      (+(+4.636511100000000e+00 - Shift) - 4.902490400000000e+04 * invT +
       T * (1.370728450000000e-03 +
            T * (-3.319658633333334e-07 +
                 T * (4.009666500000000e-11 + T * (-1.832397140000000e-15))))) *
      0.0227226249176305;
    // species 9: CH4
    result +=
      y[9] *
      (+(+1.653262260000000e+00 - Shift) - 1.000959360000000e+04 * invT +
       T * (5.013154950000000e-03 +
            T * (-1.105537460000000e-06 +
                 T * (1.341207845000000e-10 + T * (-6.293935160000000e-15))))) *
      0.0623324814560868;
    // species 10: CH3
    result +=
      y[10] *
      (+(+2.978120600000000e+00 - Shift) + 1.650951300000000e+04 * invT +
       T * (2.898926000000000e-03 +
            T * (-6.585266666666667e-07 +
                 T * (7.682447500000000e-11 + T * (-3.583483200000000e-15))))) *
      0.0665114732291320;
    // species 11: CH3O2H
    result +=
      y[11] *
      (+(+7.765380580000000e+00 - Shift) - 1.829799840000000e+04 * invT +
       T * (4.307498560000000e-03 +
            T * (-9.933564500000001e-07 +
                 T * (1.171595177500000e-10 + T * (-5.506785100000000e-15))))) *
      0.0208155533814866;
    // species 13: CH3O
    result +=
      y[13] *
      (+(+4.757792380000000e+00 - Shift) + 3.781119400000000e+02 * invT +
       T * (3.720712370000000e-03 +
            T * (-8.990172533333333e-07 +
                 T * (1.095226260000000e-10 + T * (-5.270741960000000e-15))))) *
      0.0322227234645872;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+3.169526650000000e+00 - Shift) - 1.454868310000000e+04 * invT +
       T * (3.096602800000000e-03 +
            T * (-7.501878866666666e-07 +
                 T * (9.149391500000000e-11 + T * (-4.402989160000000e-15))))) *
      0.0333044694598015;
    // species 15: HCO
    result +=
      y[15] *
      (+(+3.920015420000000e+00 - Shift) + 3.653429280000000e+03 * invT +
       T * (1.261396620000000e-03 +
            T * (-2.236680546666667e-07 +
                 T * (2.640398700000000e-11 + T * (-1.487596522000000e-15))))) *
      0.0344613688055690;
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    result +=
      y[12] *
      (+(+1.973392050000000e+00 - Shift) + 2.542788350000000e+02 * invT +
       T * (7.677117000000000e-03 +
            T * (-2.124382970000000e-06 +
                 T * (7.998264125000000e-11 + T * (5.643878300000000e-14))))) *
      0.0212616673399528;
  } else {
    // species 12: CH3O2
    result +=
      y[12] *
      (+(+6.479704870000000e+00 - Shift) - 1.562854410000000e+03 * invT +
       T * (3.722005400000000e-03 +
            T * (-8.411618500000000e-07 +
                 T * (9.739432400000000e-11 + T * (-4.503647980000000e-15))))) *
      0.0212616673399528;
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
  amrex::Real uml[16];                       //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 16; ++id) {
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
    y[0] * (+(+2.500000000000000e+00 - Shift) + 2.547366000000000e+04 * invT) *
    0.9920634920634921;
  result_cap += y[0] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 2: O
    result_mean +=
      y[2] *
      (+(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
       T * (-1.639659420000000e-03 +
            T * (2.214354653333333e-06 +
                 T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))))) *
      0.0625039064941559;
    result_cap +=
      y[2] *
      (+(+3.168267100000000e+00 - Shift) +
       T * (-3.279318840000000e-03 +
            T * (6.643063960000000e-06 +
                 T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))))) *
      0.0625039064941559;
    // species 3: H2O
    result_mean +=
      y[3] *
      (+(+4.198635200000000e+00 - Shift) - 3.029372600000000e+04 * invT +
       T * (-1.018200850000000e-03 +
            T * (2.173447200000000e-06 +
                 T * (-1.371981725000000e-09 + T * (3.543936000000000e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[3] *
      (+(+4.198635200000000e+00 - Shift) +
       T * (-2.036401700000000e-03 +
            T * (6.520341600000000e-06 +
                 T * (-5.487926900000000e-09 + T * (1.771968000000000e-12))))) *
      0.0555092978073827;
    // species 4: OH
    result_mean +=
      y[4] *
      (+(+3.991984240000000e+00 - Shift) + 3.368898360000000e+03 * invT +
       T * (-1.200533275000000e-03 +
            T * (1.538880110000000e-06 +
                 T * (-9.697907650000000e-10 + T * (2.726390040000000e-13))))) *
      0.0587993179279120;
    result_cap +=
      y[4] *
      (+(+3.991984240000000e+00 - Shift) +
       T * (-2.401066550000000e-03 +
            T * (4.616640330000000e-06 +
                 T * (-3.879163060000000e-09 + T * (1.363195020000000e-12))))) *
      0.0587993179279120;
    // species 5: H2O2
    result_mean +=
      y[5] *
      (+(+4.315151490000000e+00 - Shift) - 1.770674370000000e+04 * invT +
       T * (-4.236953110000000e-04 +
            T * (5.880144100000000e-06 +
                 T * (-5.669073600000000e-09 + T * (1.817900316000000e-12))))) *
      0.0293996589639560;
    result_cap +=
      y[5] *
      (+(+4.315151490000000e+00 - Shift) +
       T * (-8.473906220000000e-04 +
            T * (1.764043230000000e-05 +
                 T * (-2.267629440000000e-08 + T * (9.089501580000000e-12))))) *
      0.0293996589639560;
    // species 6: HO2
    result_mean +=
      y[6] *
      (+(+4.301798070000000e+00 - Shift) + 2.640184850000000e+02 * invT +
       T * (-2.374560485000000e-03 +
            T * (7.052763500000001e-06 +
                 T * (-6.069097850000000e-09 + T * (1.858450450000000e-12))))) *
      0.0302975216627280;
    result_cap +=
      y[6] *
      (+(+4.301798070000000e+00 - Shift) +
       T * (-4.749120970000000e-03 +
            T * (2.115829050000000e-05 +
                 T * (-2.427639140000000e-08 + T * (9.292252250000001e-12))))) *
      0.0302975216627280;
    // species 7: CO
    result_mean +=
      y[7] *
      (+(+3.579533500000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768450000000e-04 +
            T * (3.389381000000000e-07 +
                 T * (2.267514650000000e-10 + T * (-1.808848980000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[7] *
      (+(+3.579533500000000e+00 - Shift) +
       T * (-6.103536900000000e-04 +
            T * (1.016814300000000e-06 +
                 T * (9.070058600000000e-10 + T * (-9.044244900000000e-13))))) *
      0.0357015351660121;
    // species 8: CO2
    result_mean +=
      y[8] *
      (+(+2.356813000000000e+00 - Shift) - 4.837197100000000e+04 * invT +
       T * (4.492064950000000e-03 +
            T * (-2.374021066666667e-06 +
                 T * (6.143252000000000e-10 + T * (-2.857709600000000e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[8] *
      (+(+2.356813000000000e+00 - Shift) +
       T * (8.984129900000000e-03 +
            T * (-7.122063200000000e-06 +
                 T * (2.457300800000000e-09 + T * (-1.428854800000000e-13))))) *
      0.0227226249176305;
    // species 9: CH4
    result_mean +=
      y[9] *
      (+(+5.149114680000000e+00 - Shift) - 1.024659830000000e+04 * invT +
       T * (-6.831100450000000e-03 +
            T * (1.638179736666667e-05 +
                 T * (-1.210616917500000e-08 + T * (3.332068820000000e-12))))) *
      0.0623324814560868;
    result_cap +=
      y[9] *
      (+(+5.149114680000000e+00 - Shift) +
       T * (-1.366220090000000e-02 +
            T * (4.914539210000000e-05 +
                 T * (-4.842467670000000e-08 + T * (1.666034410000000e-11))))) *
      0.0623324814560868;
    // species 10: CH3
    result_mean +=
      y[10] *
      (+(+3.657179700000000e+00 - Shift) + 1.642271600000000e+04 * invT +
       T * (1.063298950000000e-03 +
            T * (1.819462766666667e-06 +
                 T * (-1.654525075000000e-09 + T * (4.931414800000000e-13))))) *
      0.0665114732291320;
    result_cap +=
      y[10] *
      (+(+3.657179700000000e+00 - Shift) +
       T * (2.126597900000000e-03 +
            T * (5.458388300000000e-06 +
                 T * (-6.618100300000000e-09 + T * (2.465707400000000e-12))))) *
      0.0665114732291320;
    // species 11: CH3O2H
    result_mean +=
      y[11] *
      (+(+2.905408970000000e+00 - Shift) - 1.688946320000000e+04 * invT +
       T * (8.749736750000001e-03 +
            T * (1.760812100000000e-06 +
                 T * (-6.320681875000000e-09 + T * (2.687364240000000e-12))))) *
      0.0208155533814866;
    result_cap +=
      y[11] *
      (+(+2.905408970000000e+00 - Shift) +
       T * (1.749947350000000e-02 +
            T * (5.282436300000000e-06 +
                 T * (-2.528272750000000e-08 + T * (1.343682120000000e-11))))) *
      0.0208155533814866;
    // species 13: CH3O
    result_mean +=
      y[13] *
      (+(+3.711805020000000e+00 - Shift) + 1.295697600000000e+03 * invT +
       T * (-1.402316530000000e-03 +
            T * (1.255169903333333e-05 +
                 T * (-1.182680222500000e-08 + T * (3.731768400000000e-12))))) *
      0.0322227234645872;
    result_cap +=
      y[13] *
      (+(+3.711805020000000e+00 - Shift) +
       T * (-2.804633060000000e-03 +
            T * (3.765509710000000e-05 +
                 T * (-4.730720890000000e-08 + T * (1.865884200000000e-11))))) *
      0.0322227234645872;
    // species 14: CH2O
    result_mean +=
      y[14] *
      (+(+4.793723120000000e+00 - Shift) - 1.437919530000000e+04 * invT +
       T * (-4.954166610000000e-03 +
            T * (1.244066633333333e-05 +
                 T * (-9.482130924999999e-09 + T * (2.635452820000000e-12))))) *
      0.0333044694598015;
    result_cap +=
      y[14] *
      (+(+4.793723120000000e+00 - Shift) +
       T * (-9.908333219999999e-03 +
            T * (3.732199900000000e-05 +
                 T * (-3.792852370000000e-08 + T * (1.317726410000000e-11))))) *
      0.0333044694598015;
    // species 15: HCO
    result_mean +=
      y[15] *
      (+(+4.237546100000000e+00 - Shift) + 3.872411850000000e+03 * invT +
       T * (-1.660376285000000e-03 +
            T * (4.667675466666667e-06 +
                 T * (-3.355999875000000e-09 + T * (8.748324160000001e-13))))) *
      0.0344613688055690;
    result_cap +=
      y[15] *
      (+(+4.237546100000000e+00 - Shift) +
       T * (-3.320752570000000e-03 +
            T * (1.400302640000000e-05 +
                 T * (-1.342399950000000e-08 + T * (4.374162080000000e-12))))) *
      0.0344613688055690;
  } else {
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.660960650000000e+00 - Shift) - 1.215977180000000e+03 * invT +
       T * (3.281829055000000e-04 +
            T * (-4.704987566666666e-08 +
                 T * (5.144948375000000e-12 + T * (-2.598268720000000e-16))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.660960650000000e+00 - Shift) +
       T * (6.563658110000000e-04 +
            T * (-1.411496270000000e-07 +
                 T * (2.057979350000000e-11 + T * (-1.299134360000000e-15))))) *
      0.0312519532470779;
    // species 2: O
    result_mean +=
      y[2] *
      (+(+2.543636970000000e+00 - Shift) + 2.922601200000000e+04 * invT +
       T * (-1.365812430000000e-05 +
            T * (-1.396765066666667e-09 +
                 T * (1.238704612500000e-12 + T * (-9.591073879999999e-17))))) *
      0.0625039064941559;
    result_cap +=
      y[2] *
      (+(+2.543636970000000e+00 - Shift) +
       T * (-2.731624860000000e-05 +
            T * (-4.190295200000000e-09 +
                 T * (4.954818450000000e-12 + T * (-4.795536940000000e-16))))) *
      0.0625039064941559;
    // species 3: H2O
    result_mean +=
      y[3] *
      (+(+2.677038900000000e+00 - Shift) - 2.988589400000000e+04 * invT +
       T * (1.486590800000000e-03 +
            T * (-2.579229633333333e-07 +
                 T * (2.360837850000000e-11 + T * (-8.537998200000000e-16))))) *
      0.0555092978073827;
    result_cap +=
      y[3] *
      (+(+2.677038900000000e+00 - Shift) +
       T * (2.973181600000000e-03 +
            T * (-7.737688900000000e-07 +
                 T * (9.443351400000000e-11 + T * (-4.268999100000000e-15))))) *
      0.0555092978073827;
    // species 4: OH
    result_mean +=
      y[4] *
      (+(+2.838530330000000e+00 - Shift) + 3.697808080000000e+03 * invT +
       T * (5.537064450000000e-04 +
            T * (-9.800006966666665e-08 +
                 T * (1.051746822500000e-11 + T * (-4.845797800000000e-16))))) *
      0.0587993179279120;
    result_cap +=
      y[4] *
      (+(+2.838530330000000e+00 - Shift) +
       T * (1.107412890000000e-03 +
            T * (-2.940002090000000e-07 +
                 T * (4.206987290000000e-11 + T * (-2.422898900000000e-15))))) *
      0.0587993179279120;
    // species 5: H2O2
    result_mean +=
      y[5] *
      (+(+4.579773050000000e+00 - Shift) - 1.800717750000000e+04 * invT +
       T * (2.026630015000000e-03 +
            T * (-4.328157666666667e-07 +
                 T * (4.955285000000000e-11 + T * (-2.279375840000000e-15))))) *
      0.0293996589639560;
    result_cap +=
      y[5] *
      (+(+4.579773050000000e+00 - Shift) +
       T * (4.053260030000000e-03 +
            T * (-1.298447300000000e-06 +
                 T * (1.982114000000000e-10 + T * (-1.139687920000000e-14))))) *
      0.0293996589639560;
    // species 6: HO2
    result_mean +=
      y[6] *
      (+(+4.172287410000000e+00 - Shift) + 3.102068390000000e+01 * invT +
       T * (9.405881350000000e-04 +
            T * (-1.154257620000000e-07 +
                 T * (4.866438725000000e-12 + T * (3.525138100000000e-17))))) *
      0.0302975216627280;
    result_cap +=
      y[6] *
      (+(+4.172287410000000e+00 - Shift) +
       T * (1.881176270000000e-03 +
            T * (-3.462772860000000e-07 +
                 T * (1.946575490000000e-11 + T * (1.762569050000000e-16))))) *
      0.0302975216627280;
    // species 7: CO
    result_mean +=
      y[7] *
      (+(+3.048485900000000e+00 - Shift) - 1.426611700000000e+04 * invT +
       T * (6.758640500000000e-04 +
            T * (-1.619313500000000e-07 +
                 T * (1.971341100000000e-11 + T * (-9.396149200000000e-16))))) *
      0.0357015351660121;
    result_cap +=
      y[7] *
      (+(+3.048485900000000e+00 - Shift) +
       T * (1.351728100000000e-03 +
            T * (-4.857940500000000e-07 +
                 T * (7.885364400000000e-11 + T * (-4.698074600000000e-15))))) *
      0.0357015351660121;
    // species 8: CO2
    result_mean +=
      y[8] *
      (+(+4.636511100000000e+00 - Shift) - 4.902490400000000e+04 * invT +
       T * (1.370728450000000e-03 +
            T * (-3.319658633333334e-07 +
                 T * (4.009666500000000e-11 + T * (-1.832397140000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[8] *
      (+(+4.636511100000000e+00 - Shift) +
       T * (2.741456900000000e-03 +
            T * (-9.958975900000000e-07 +
                 T * (1.603866600000000e-10 + T * (-9.161985700000000e-15))))) *
      0.0227226249176305;
    // species 9: CH4
    result_mean +=
      y[9] *
      (+(+1.653262260000000e+00 - Shift) - 1.000959360000000e+04 * invT +
       T * (5.013154950000000e-03 +
            T * (-1.105537460000000e-06 +
                 T * (1.341207845000000e-10 + T * (-6.293935160000000e-15))))) *
      0.0623324814560868;
    result_cap +=
      y[9] *
      (+(+1.653262260000000e+00 - Shift) +
       T * (1.002630990000000e-02 +
            T * (-3.316612380000000e-06 +
                 T * (5.364831380000000e-10 + T * (-3.146967580000000e-14))))) *
      0.0623324814560868;
    // species 10: CH3
    result_mean +=
      y[10] *
      (+(+2.978120600000000e+00 - Shift) + 1.650951300000000e+04 * invT +
       T * (2.898926000000000e-03 +
            T * (-6.585266666666667e-07 +
                 T * (7.682447500000000e-11 + T * (-3.583483200000000e-15))))) *
      0.0665114732291320;
    result_cap +=
      y[10] *
      (+(+2.978120600000000e+00 - Shift) +
       T * (5.797852000000000e-03 +
            T * (-1.975580000000000e-06 +
                 T * (3.072979000000000e-10 + T * (-1.791741600000000e-14))))) *
      0.0665114732291320;
    // species 11: CH3O2H
    result_mean +=
      y[11] *
      (+(+7.765380580000000e+00 - Shift) - 1.829799840000000e+04 * invT +
       T * (4.307498560000000e-03 +
            T * (-9.933564500000001e-07 +
                 T * (1.171595177500000e-10 + T * (-5.506785100000000e-15))))) *
      0.0208155533814866;
    result_cap +=
      y[11] *
      (+(+7.765380580000000e+00 - Shift) +
       T * (8.614997120000000e-03 +
            T * (-2.980069350000000e-06 +
                 T * (4.686380710000000e-10 + T * (-2.753392550000000e-14))))) *
      0.0208155533814866;
    // species 13: CH3O
    result_mean +=
      y[13] *
      (+(+4.757792380000000e+00 - Shift) + 3.781119400000000e+02 * invT +
       T * (3.720712370000000e-03 +
            T * (-8.990172533333333e-07 +
                 T * (1.095226260000000e-10 + T * (-5.270741960000000e-15))))) *
      0.0322227234645872;
    result_cap +=
      y[13] *
      (+(+4.757792380000000e+00 - Shift) +
       T * (7.441424740000000e-03 +
            T * (-2.697051760000000e-06 +
                 T * (4.380905040000000e-10 + T * (-2.635370980000000e-14))))) *
      0.0322227234645872;
    // species 14: CH2O
    result_mean +=
      y[14] *
      (+(+3.169526650000000e+00 - Shift) - 1.454868310000000e+04 * invT +
       T * (3.096602800000000e-03 +
            T * (-7.501878866666666e-07 +
                 T * (9.149391500000000e-11 + T * (-4.402989160000000e-15))))) *
      0.0333044694598015;
    result_cap +=
      y[14] *
      (+(+3.169526650000000e+00 - Shift) +
       T * (6.193205600000000e-03 +
            T * (-2.250563660000000e-06 +
                 T * (3.659756600000000e-10 + T * (-2.201494580000000e-14))))) *
      0.0333044694598015;
    // species 15: HCO
    result_mean +=
      y[15] *
      (+(+3.920015420000000e+00 - Shift) + 3.653429280000000e+03 * invT +
       T * (1.261396620000000e-03 +
            T * (-2.236680546666667e-07 +
                 T * (2.640398700000000e-11 + T * (-1.487596522000000e-15))))) *
      0.0344613688055690;
    result_cap +=
      y[15] *
      (+(+3.920015420000000e+00 - Shift) +
       T * (2.522793240000000e-03 +
            T * (-6.710041640000000e-07 +
                 T * (1.056159480000000e-10 + T * (-7.437982610000000e-15))))) *
      0.0344613688055690;
  }

  // species with midpoint at T=1374 kelvin
  if (T < 1374) {
    // species 12: CH3O2
    result_mean +=
      y[12] *
      (+(+1.973392050000000e+00 - Shift) + 2.542788350000000e+02 * invT +
       T * (7.677117000000000e-03 +
            T * (-2.124382970000000e-06 +
                 T * (7.998264125000000e-11 + T * (5.643878300000000e-14))))) *
      0.0212616673399528;
    result_cap +=
      y[12] *
      (+(+1.973392050000000e+00 - Shift) +
       T * (1.535423400000000e-02 +
            T * (-6.373148910000000e-06 +
                 T * (3.199305650000000e-10 + T * (2.821939150000000e-13))))) *
      0.0212616673399528;
  } else {
    // species 12: CH3O2
    result_mean +=
      y[12] *
      (+(+6.479704870000000e+00 - Shift) - 1.562854410000000e+03 * invT +
       T * (3.722005400000000e-03 +
            T * (-8.411618500000000e-07 +
                 T * (9.739432400000000e-11 + T * (-4.503647980000000e-15))))) *
      0.0212616673399528;
    result_cap +=
      y[12] *
      (+(+6.479704870000000e+00 - Shift) +
       T * (7.444010800000000e-03 +
            T * (-2.523485550000000e-06 +
                 T * (3.895772960000000e-10 + T * (-2.251823990000000e-14))))) *
      0.0212616673399528;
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
  amrex::Real sor[16]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 16; ++id) {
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
  amrex::Real sor[16]; //  temporary storage
  amrex::Real x[16];   //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 16; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (1.0080000000000000e+00 * YOW);
  x[1] = y[1] / (3.1998000000000001e+01 * YOW);
  x[2] = y[2] / (1.5999000000000001e+01 * YOW);
  x[3] = y[3] / (1.8015000000000001e+01 * YOW);
  x[4] = y[4] / (1.7007000000000001e+01 * YOW);
  x[5] = y[5] / (3.4014000000000003e+01 * YOW);
  x[6] = y[6] / (3.3006000000000000e+01 * YOW);
  x[7] = y[7] / (2.8009999999999998e+01 * YOW);
  x[8] = y[8] / (4.4009000000000000e+01 * YOW);
  x[9] = y[9] / (1.6042999999999999e+01 * YOW);
  x[10] = y[10] / (1.5035000000000000e+01 * YOW);
  x[11] = y[11] / (4.8040999999999997e+01 * YOW);
  x[12] = y[12] / (4.7033000000000001e+01 * YOW);
  x[13] = y[13] / (3.1033999999999999e+01 * YOW);
  x[14] = y[14] / (3.0026000000000000e+01 * YOW);
  x[15] = y[15] / (2.9018000000000001e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 16; i++) {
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
  XW += x[0] * 1.0080000000000000e+00;     // H
  XW += x[1] * 3.1998000000000001e+01;     // O2
  XW += x[2] * 1.5999000000000001e+01;     // O
  XW += x[3] * 1.8015000000000001e+01;     // H2O
  XW += x[4] * 1.7007000000000001e+01;     // OH
  XW += x[5] * 3.4014000000000003e+01;     // H2O2
  XW += x[6] * 3.3006000000000000e+01;     // HO2
  XW += x[7] * 2.8009999999999998e+01;     // CO
  XW += x[8] * 4.4009000000000000e+01;     // CO2
  XW += x[9] * 1.6042999999999999e+01;     // CH4
  XW += x[10] * 1.5035000000000000e+01;    // CH3
  XW += x[11] * 4.8040999999999997e+01;    // CH3O2H
  XW += x[12] * 4.7033000000000001e+01;    // CH3O2
  XW += x[13] * 3.1033999999999999e+01;    // CH3O
  XW += x[14] * 3.0026000000000000e+01;    // CH2O
  XW += x[15] * 2.9018000000000001e+01;    // HCO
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

  for (int i = 0; i < 16; i++) {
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
  W += c[1] * 3.1998000000000001e+01;  // O2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.8015000000000001e+01;  // H2O
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 3.4014000000000003e+01;  // H2O2
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 2.8009999999999998e+01;  // CO
  W += c[8] * 4.4009000000000000e+01;  // CO2
  W += c[9] * 1.6042999999999999e+01;  // CH4
  W += c[10] * 1.5035000000000000e+01; // CH3
  W += c[11] * 4.8040999999999997e+01; // CH3O2H
  W += c[12] * 4.7033000000000001e+01; // CH3O2
  W += c[13] * 3.1033999999999999e+01; // CH3O
  W += c[14] * 3.0026000000000000e+01; // CH2O
  W += c[15] * 2.9018000000000001e+01; // HCO

  for (int id = 0; id < 16; ++id) {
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
  XW += x[1] * 3.1998000000000001e+01;       // O2
  XW += x[2] * 1.5999000000000001e+01;       // O
  XW += x[3] * 1.8015000000000001e+01;       // H2O
  XW += x[4] * 1.7007000000000001e+01;       // OH
  XW += x[5] * 3.4014000000000003e+01;       // H2O2
  XW += x[6] * 3.3006000000000000e+01;       // HO2
  XW += x[7] * 2.8009999999999998e+01;       // CO
  XW += x[8] * 4.4009000000000000e+01;       // CO2
  XW += x[9] * 1.6042999999999999e+01;       // CH4
  XW += x[10] * 1.5035000000000000e+01;      // CH3
  XW += x[11] * 4.8040999999999997e+01;      // CH3O2H
  XW += x[12] * 4.7033000000000001e+01;      // CH3O2
  XW += x[13] * 3.1033999999999999e+01;      // CH3O
  XW += x[14] * 3.0026000000000000e+01;      // CH2O
  XW += x[15] * 2.9018000000000001e+01;      // HCO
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

  for (int i = 0; i < 16; i++) {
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
  W += c[1] * 3.1998000000000001e+01;  // O2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.8015000000000001e+01;  // H2O
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 3.4014000000000003e+01;  // H2O2
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 2.8009999999999998e+01;  // CO
  W += c[8] * 4.4009000000000000e+01;  // CO2
  W += c[9] * 1.6042999999999999e+01;  // CH4
  W += c[10] * 1.5035000000000000e+01; // CH3
  W += c[11] * 4.8040999999999997e+01; // CH3O2H
  W += c[12] * 4.7033000000000001e+01; // CH3O2
  W += c[13] * 3.1033999999999999e+01; // CH3O
  W += c[14] * 3.0026000000000000e+01; // CH2O
  W += c[15] * 2.9018000000000001e+01; // HCO

  for (int id = 0; id < 16; ++id) {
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

  for (int i = 0; i < 16; i++) {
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
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.8015000000000001e+01;  // H2O
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 3.4014000000000003e+01;  // H2O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 2.8009999999999998e+01;  // CO
  XW += x[8] * 4.4009000000000000e+01;  // CO2
  XW += x[9] * 1.6042999999999999e+01;  // CH4
  XW += x[10] * 1.5035000000000000e+01; // CH3
  XW += x[11] * 4.8040999999999997e+01; // CH3O2H
  XW += x[12] * 4.7033000000000001e+01; // CH3O2
  XW += x[13] * 3.1033999999999999e+01; // CH3O
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 2.9018000000000001e+01; // HCO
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
  W += c[1] * 3.1998000000000001e+01;  // O2
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 1.8015000000000001e+01;  // H2O
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 3.4014000000000003e+01;  // H2O2
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 2.8009999999999998e+01;  // CO
  W += c[8] * 4.4009000000000000e+01;  // CO2
  W += c[9] * 1.6042999999999999e+01;  // CH4
  W += c[10] * 1.5035000000000000e+01; // CH3
  W += c[11] * 4.8040999999999997e+01; // CH3O2H
  W += c[12] * 4.7033000000000001e+01; // CH3O2
  W += c[13] * 3.1033999999999999e+01; // CH3O
  W += c[14] * 3.0026000000000000e+01; // CH2O
  W += c[15] * 2.9018000000000001e+01; // HCO

  for (int id = 0; id < 16; ++id) {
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

  for (int i = 0; i < 16; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 16; i++) {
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
  for (int i = 0; i < 16; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 16; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 16; i++) {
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

  for (int i = 0; i < 16; i++) {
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
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.8015000000000001e+01;  // H2O
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 3.4014000000000003e+01;  // H2O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 2.8009999999999998e+01;  // CO
  XW += x[8] * 4.4009000000000000e+01;  // CO2
  XW += x[9] * 1.6042999999999999e+01;  // CH4
  XW += x[10] * 1.5035000000000000e+01; // CH3
  XW += x[11] * 4.8040999999999997e+01; // CH3O2H
  XW += x[12] * 4.7033000000000001e+01; // CH3O2
  XW += x[13] * 3.1033999999999999e+01; // CH3O
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 2.9018000000000001e+01; // HCO
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 1.0080000000000000e+00 * XWinv;
  y[1] = x[1] * 3.1998000000000001e+01 * XWinv;
  y[2] = x[2] * 1.5999000000000001e+01 * XWinv;
  y[3] = x[3] * 1.8015000000000001e+01 * XWinv;
  y[4] = x[4] * 1.7007000000000001e+01 * XWinv;
  y[5] = x[5] * 3.4014000000000003e+01 * XWinv;
  y[6] = x[6] * 3.3006000000000000e+01 * XWinv;
  y[7] = x[7] * 2.8009999999999998e+01 * XWinv;
  y[8] = x[8] * 4.4009000000000000e+01 * XWinv;
  y[9] = x[9] * 1.6042999999999999e+01 * XWinv;
  y[10] = x[10] * 1.5035000000000000e+01 * XWinv;
  y[11] = x[11] * 4.8040999999999997e+01 * XWinv;
  y[12] = x[12] * 4.7033000000000001e+01 * XWinv;
  y[13] = x[13] * 3.1033999999999999e+01 * XWinv;
  y[14] = x[14] * 3.0026000000000000e+01 * XWinv;
  y[15] = x[15] * 2.9018000000000001e+01 * XWinv;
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
  for (int id = 0; id < 16; ++id) {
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
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.8015000000000001e+01;  // H2O
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 3.4014000000000003e+01;  // H2O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 2.8009999999999998e+01;  // CO
  XW += x[8] * 4.4009000000000000e+01;  // CO2
  XW += x[9] * 1.6042999999999999e+01;  // CH4
  XW += x[10] * 1.5035000000000000e+01; // CH3
  XW += x[11] * 4.8040999999999997e+01; // CH3O2H
  XW += x[12] * 4.7033000000000001e+01; // CH3O2
  XW += x[13] * 3.1033999999999999e+01; // CH3O
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 2.9018000000000001e+01; // HCO
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 16; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 16; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 16; ++id) {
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
  CW += c[1] * 3.1998000000000001e+01;  // O2
  CW += c[2] * 1.5999000000000001e+01;  // O
  CW += c[3] * 1.8015000000000001e+01;  // H2O
  CW += c[4] * 1.7007000000000001e+01;  // OH
  CW += c[5] * 3.4014000000000003e+01;  // H2O2
  CW += c[6] * 3.3006000000000000e+01;  // HO2
  CW += c[7] * 2.8009999999999998e+01;  // CO
  CW += c[8] * 4.4009000000000000e+01;  // CO2
  CW += c[9] * 1.6042999999999999e+01;  // CH4
  CW += c[10] * 1.5035000000000000e+01; // CH3
  CW += c[11] * 4.8040999999999997e+01; // CH3O2H
  CW += c[12] * 4.7033000000000001e+01; // CH3O2
  CW += c[13] * 3.1033999999999999e+01; // CH3O
  CW += c[14] * 3.0026000000000000e+01; // CH2O
  CW += c[15] * 2.9018000000000001e+01; // HCO
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 1.0080000000000000e+00 * CWinv;
  y[1] = c[1] * 3.1998000000000001e+01 * CWinv;
  y[2] = c[2] * 1.5999000000000001e+01 * CWinv;
  y[3] = c[3] * 1.8015000000000001e+01 * CWinv;
  y[4] = c[4] * 1.7007000000000001e+01 * CWinv;
  y[5] = c[5] * 3.4014000000000003e+01 * CWinv;
  y[6] = c[6] * 3.3006000000000000e+01 * CWinv;
  y[7] = c[7] * 2.8009999999999998e+01 * CWinv;
  y[8] = c[8] * 4.4009000000000000e+01 * CWinv;
  y[9] = c[9] * 1.6042999999999999e+01 * CWinv;
  y[10] = c[10] * 1.5035000000000000e+01 * CWinv;
  y[11] = c[11] * 4.8040999999999997e+01 * CWinv;
  y[12] = c[12] * 4.7033000000000001e+01 * CWinv;
  y[13] = c[13] * 3.1033999999999999e+01 * CWinv;
  y[14] = c[14] * 3.0026000000000000e+01 * CWinv;
  y[15] = c[15] * 2.9018000000000001e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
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
  for (int id = 0; id < 16; ++id) {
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
  for (int id = 0; id < 16; ++id) {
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
  for (int id = 0; id < 16; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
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
  cvms[1] *= 2.598431970171023e+06;  // O2
  cvms[2] *= 5.196863940342046e+06;  // O
  cvms[3] *= 4.615299815794193e+06;  // H2O
  cvms[4] *= 4.888847308845322e+06;  // OH
  cvms[5] *= 2.444423654422661e+06;  // H2O2
  cvms[6] *= 2.519076112874398e+06;  // HO2
  cvms[7] *= 2.968390795484913e+06;  // CO
  cvms[8] *= 1.889264154639560e+06;  // CO2
  cvms[9] *= 5.182610869633635e+06;  // CH4
  cvms[10] *= 5.530071578419182e+06; // CH3
  cvms[11] *= 1.730701404665440e+06; // CH3O2H
  cvms[12] *= 1.767793382976472e+06; // CH3O2
  cvms[13] *= 2.679146297013998e+06; // CH3O
  cvms[14] *= 2.769087663409458e+06; // CH2O
  cvms[15] *= 2.865277627042952e+06; // HCO
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 8.248474819596468e+07;  // H
  cpms[1] *= 2.598431970171023e+06;  // O2
  cpms[2] *= 5.196863940342046e+06;  // O
  cpms[3] *= 4.615299815794193e+06;  // H2O
  cpms[4] *= 4.888847308845322e+06;  // OH
  cpms[5] *= 2.444423654422661e+06;  // H2O2
  cpms[6] *= 2.519076112874398e+06;  // HO2
  cpms[7] *= 2.968390795484913e+06;  // CO
  cpms[8] *= 1.889264154639560e+06;  // CO2
  cpms[9] *= 5.182610869633635e+06;  // CH4
  cpms[10] *= 5.530071578419182e+06; // CH3
  cpms[11] *= 1.730701404665440e+06; // CH3O2H
  cpms[12] *= 1.767793382976472e+06; // CH3O2
  cpms[13] *= 2.679146297013998e+06; // CH3O
  cpms[14] *= 2.769087663409458e+06; // CH2O
  cpms[15] *= 2.865277627042952e+06; // HCO
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 16; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 16; i++) {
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
  sms[1] *= 2.598431970171023e+06;  // O2
  sms[2] *= 5.196863940342046e+06;  // O
  sms[3] *= 4.615299815794193e+06;  // H2O
  sms[4] *= 4.888847308845322e+06;  // OH
  sms[5] *= 2.444423654422661e+06;  // H2O2
  sms[6] *= 2.519076112874398e+06;  // HO2
  sms[7] *= 2.968390795484913e+06;  // CO
  sms[8] *= 1.889264154639560e+06;  // CO2
  sms[9] *= 5.182610869633635e+06;  // CH4
  sms[10] *= 5.530071578419182e+06; // CH3
  sms[11] *= 1.730701404665440e+06; // CH3O2H
  sms[12] *= 1.767793382976472e+06; // CH3O2
  sms[13] *= 2.679146297013998e+06; // CH3O
  sms[14] *= 2.769087663409458e+06; // CH2O
  sms[15] *= 2.865277627042952e+06; // HCO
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

  // reaction 5: H2O2 (+M) <=> 2 OH (+M)
  qf[0] = sc[5];
  qr[0] = (sc[4] * sc[4]);

  // reaction 16: H + O2 (+M) <=> HO2 (+M)
  qf[1] = sc[0] * sc[1];
  qr[1] = sc[6];

  // reaction 22: CH3 + H (+M) <=> CH4 (+M)
  qf[2] = sc[0] * sc[10];
  qr[2] = sc[9];

  // reaction 28: CH3 + O2 (+M) <=> CH3O2 (+M)
  qf[3] = sc[1] * sc[10];
  qr[3] = sc[12];

  // reaction 44: H + HCO (+M) <=> CH2O (+M)
  qf[4] = sc[0] * sc[15];
  qr[4] = sc[14];

  // reaction 59: CH3O (+M) <=> CH2O + H (+M)
  qf[5] = sc[13];
  qr[5] = sc[0] * sc[14];

  // reaction 17: CO + O (+M) <=> CO2 (+M)
  qf[6] = sc[2] * sc[7];
  qr[6] = sc[8];

  // reaction 0: 2 O + M <=> O2 + M
  qf[7] = (sc[2] * sc[2]);
  qr[7] = sc[1];

  // reaction 2: H + OH + M <=> H2O + M
  qf[8] = sc[0] * sc[4];
  qr[8] = sc[3];

  // reaction 4: H + O + M <=> OH + M
  qf[9] = sc[0] * sc[2];
  qr[9] = sc[4];

  // reaction 51: HCO + M <=> CO + H + M
  qf[10] = sc[15];
  qr[10] = sc[0] * sc[7];

  // reaction 1: H + O2 <=> O + OH
  qf[11] = sc[0] * sc[1];
  qr[11] = sc[2] * sc[4];

  // reaction 3: H2O + O <=> 2 OH
  qf[12] = sc[2] * sc[3];
  qr[12] = (sc[4] * sc[4]);

  // reaction 6: H + H2O2 <=> H2O + OH
  qf[13] = sc[0] * sc[5];
  qr[13] = sc[3] * sc[4];

  // reaction 7: H2O2 + O <=> HO2 + OH
  qf[14] = sc[2] * sc[5];
  qr[14] = sc[4] * sc[6];

  // reaction 8: H2O2 + OH <=> H2O + HO2
  qf[15] = sc[4] * sc[5];
  qr[15] = sc[3] * sc[6];

  // reaction 9: H2O2 + OH <=> H2O + HO2
  qf[16] = sc[4] * sc[5];
  qr[16] = sc[3] * sc[6];

  // reaction 10: H + HO2 <=> 2 OH
  qf[17] = sc[0] * sc[6];
  qr[17] = (sc[4] * sc[4]);

  // reaction 11: HO2 + O <=> O2 + OH
  qf[18] = sc[2] * sc[6];
  qr[18] = sc[1] * sc[4];

  // reaction 12: HO2 + OH <=> H2O + O2
  qf[19] = sc[4] * sc[6];
  qr[19] = sc[1] * sc[3];

  // reaction 13: HO2 + OH <=> H2O + O2
  qf[20] = sc[4] * sc[6];
  qr[20] = sc[1] * sc[3];

  // reaction 14: 2 HO2 <=> H2O2 + O2
  qf[21] = (sc[6] * sc[6]);
  qr[21] = sc[1] * sc[5];

  // reaction 15: 2 HO2 <=> H2O2 + O2
  qf[22] = (sc[6] * sc[6]);
  qr[22] = sc[1] * sc[5];

  // reaction 18: CO + OH <=> CO2 + H
  qf[23] = sc[4] * sc[7];
  qr[23] = sc[0] * sc[8];

  // reaction 19: CO + OH <=> CO2 + H
  qf[24] = sc[4] * sc[7];
  qr[24] = sc[0] * sc[8];

  // reaction 20: CO + HO2 <=> CO2 + OH
  qf[25] = sc[6] * sc[7];
  qr[25] = sc[4] * sc[8];

  // reaction 21: CO + O2 <=> CO2 + O
  qf[26] = sc[1] * sc[7];
  qr[26] = sc[2] * sc[8];

  // reaction 23: CH4 + O <=> CH3 + OH
  qf[27] = sc[2] * sc[9];
  qr[27] = sc[4] * sc[10];

  // reaction 24: CH4 + OH <=> CH3 + H2O
  qf[28] = sc[4] * sc[9];
  qr[28] = sc[3] * sc[10];

  // reaction 25: CH4 + HO2 <=> CH3 + H2O2
  qf[29] = sc[6] * sc[9];
  qr[29] = sc[5] * sc[10];

  // reaction 26: CH3O2 + CH4 <=> CH3 + CH3O2H
  qf[30] = sc[9] * sc[12];
  qr[30] = sc[10] * sc[11];

  // reaction 27: CH3 + HO2 <=> CH4 + O2
  qf[31] = sc[6] * sc[10];
  qr[31] = sc[1] * sc[9];

  // reaction 29: CH3 + O2 <=> CH3O + O
  qf[32] = sc[1] * sc[10];
  qr[32] = sc[2] * sc[13];

  // reaction 30: CH3 + O2 <=> CH2O + OH
  qf[33] = sc[1] * sc[10];
  qr[33] = sc[4] * sc[14];

  // reaction 31: CH3 + O <=> CH2O + H
  qf[34] = sc[2] * sc[10];
  qr[34] = sc[0] * sc[14];

  // reaction 32: CH3 + OH <=> CH3O + H
  qf[35] = sc[4] * sc[10];
  qr[35] = sc[0] * sc[13];

  // reaction 33: CH3 + HO2 <=> CH3O + OH
  qf[36] = sc[6] * sc[10];
  qr[36] = sc[4] * sc[13];

  // reaction 34: CH3O2 + O <=> CH3O + O2
  qf[37] = sc[2] * sc[12];
  qr[37] = sc[1] * sc[13];

  // reaction 35: CH3O2 + H <=> CH3O + OH
  qf[38] = sc[0] * sc[12];
  qr[38] = sc[4] * sc[13];

  // reaction 36: CH3O2 + HO2 <=> CH3O2H + O2
  qf[39] = sc[6] * sc[12];
  qr[39] = sc[1] * sc[11];

  // reaction 37: CH3O2 + H2O2 <=> CH3O2H + HO2
  qf[40] = sc[5] * sc[12];
  qr[40] = sc[6] * sc[11];

  // reaction 38: CH3 + CH3O2 <=> 2 CH3O
  qf[41] = sc[10] * sc[12];
  qr[41] = (sc[13] * sc[13]);

  // reaction 39: 2 CH3O2 => 2 CH3O + O2
  qf[42] = (sc[12] * sc[12]);
  qr[42] = 0.0;

  // reaction 40: CH3O2H <=> CH3O + OH
  qf[43] = sc[11];
  qr[43] = sc[4] * sc[13];

  // reaction 41: CH3O + O2 <=> CH2O + HO2
  qf[44] = sc[1] * sc[13];
  qr[44] = sc[6] * sc[14];

  // reaction 42: CH3O + HO2 <=> CH2O + H2O2
  qf[45] = sc[6] * sc[13];
  qr[45] = sc[5] * sc[14];

  // reaction 43: CH3 + CH3O <=> CH2O + CH4
  qf[46] = sc[10] * sc[13];
  qr[46] = sc[9] * sc[14];

  // reaction 45: CH2O + O2 <=> HCO + HO2
  qf[47] = sc[1] * sc[14];
  qr[47] = sc[6] * sc[15];

  // reaction 46: CH2O + O <=> HCO + OH
  qf[48] = sc[2] * sc[14];
  qr[48] = sc[4] * sc[15];

  // reaction 47: CH2O + OH <=> H2O + HCO
  qf[49] = sc[4] * sc[14];
  qr[49] = sc[3] * sc[15];

  // reaction 48: CH2O + HO2 <=> H2O2 + HCO
  qf[50] = sc[6] * sc[14];
  qr[50] = sc[5] * sc[15];

  // reaction 49: CH2O + CH3 <=> CH4 + HCO
  qf[51] = sc[10] * sc[14];
  qr[51] = sc[9] * sc[15];

  // reaction 50: CH2O + CH3O2 <=> CH3O2H + HCO
  qf[52] = sc[12] * sc[14];
  qr[52] = sc[11] * sc[15];

  // reaction 52: HCO + O2 <=> CO + HO2
  qf[53] = sc[1] * sc[15];
  qr[53] = sc[6] * sc[7];

  // reaction 53: HCO + O <=> CO + OH
  qf[54] = sc[2] * sc[15];
  qr[54] = sc[4] * sc[7];

  // reaction 54: HCO + OH <=> CO + H2O
  qf[55] = sc[4] * sc[15];
  qr[55] = sc[3] * sc[7];

  // reaction 55: CH3 + HCO <=> CH4 + CO
  qf[56] = sc[10] * sc[15];
  qr[56] = sc[7] * sc[9];

  // reaction 56: 2 HCO <=> CH2O + CO
  qf[57] = (sc[15] * sc[15]);
  qr[57] = sc[7] * sc[14];

  // reaction 57: HCO + O <=> CO2 + H
  qf[58] = sc[2] * sc[15];
  qr[58] = sc[0] * sc[8];

  // reaction 58: HCO + HO2 => CO2 + H + OH
  qf[59] = sc[6] * sc[15];
  qr[59] = 0.0;

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 16; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (5) * sc[3] + (0.5) * sc[7] + sc[8] + sc[9];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  // compute the Gibbs free energy
  amrex::Real g_RT[16];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[16] = {}, inv_ge[16] = {};
  if (kc_fast) {
    for (int i = 0; i < 16; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] amrex::Real refCinv = 1 / refC;

  // Evaluate the kfs
  [[maybe_unused]] amrex::Real k_f, Corr;

  // reaction 0:  2 O + M <=> O2 + M
  k_f = 6165.0 * exp((-0.5) * logT);
  Corr = mixture + (11) * sc[3] + (0.9) * sc[7] + (2.8) * sc[8] + sc[9];
  qf[7] *= Corr * k_f;
  qr[7] *= Corr * k_f *
           (kc_fast ? (inv_ge[1] * ge[2] * ge[2])
                    : exp(-(-g_RT[1] + 2.000000 * g_RT[2]))) *
           (refC);
  // reaction 1:  H + O2 <=> O + OH
  k_f = 104000000.0 * exp(-(7692.21378906213) * invT);
  qf[11] *= k_f;
  qr[11] *= k_f * (kc_fast ? (inv_ge[4] * ge[1] * ge[0] * inv_ge[2])
                           : exp(-(g_RT[0] + g_RT[1] - g_RT[2] - g_RT[4])));
  // reaction 2:  H + OH + M <=> H2O + M
  k_f = 35000000000.0 * (invT * invT);
  Corr = mixture + (2.65) * sc[3] + sc[9];
  qf[8] *= Corr * k_f;
  qr[8] *= Corr * k_f *
           (kc_fast ? (ge[4] * ge[0] * inv_ge[3])
                    : exp(-(g_RT[0] - g_RT[3] + g_RT[4]))) *
           (refC);
  // reaction 3:  H2O + O <=> 2 OH
  k_f = 67.0 * exp((1.704) * logT - (7541.6505046393) * invT);
  qf[12] *= k_f;
  qr[12] *= k_f * (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[2] * ge[3])
                           : exp(-(g_RT[2] + g_RT[3] - 2.000000 * g_RT[4])));
  // reaction 4:  H + O + M <=> OH + M
  k_f = 4714000.0 * (invT);
  Corr = mixture + (11) * sc[3] + (0.5) * sc[7] + sc[8] + sc[9];
  qf[9] *= Corr * k_f;
  qr[9] *= Corr * k_f *
           (kc_fast ? (inv_ge[4] * ge[0] * ge[2])
                    : exp(-(g_RT[0] + g_RT[2] - g_RT[4]))) *
           (refC);
  // reaction 5:  H2O2 (+M) <=> 2 OH (+M)
  k_f = 2000000000000.0 * exp((0.9) * logT - (24531.4490385313) * invT);
  Corr = mixture + (0.2) * sc[1] + (6.65) * sc[3] + (6.7) * sc[5] +
         (1.8) * sc[7] + (0.6) * sc[8];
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
  qf[0] *= Corr * k_f;
  qr[0] *= Corr * k_f *
           (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[5])
                    : exp(-(-2.000000 * g_RT[4] + g_RT[5]))) *
           (refCinv);
  // reaction 6:  H + H2O2 <=> H2O + OH
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  qf[13] *= k_f;
  qr[13] *= k_f * (kc_fast ? (inv_ge[4] * ge[5] * ge[0] * inv_ge[3])
                           : exp(-(g_RT[0] - g_RT[3] - g_RT[4] + g_RT[5])));
  // reaction 7:  H2O2 + O <=> HO2 + OH
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  qf[14] *= k_f;
  qr[14] *= k_f * (kc_fast ? (inv_ge[4] * inv_ge[6] * ge[5] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] + g_RT[5] - g_RT[6])));
  // reaction 8:  H2O2 + OH <=> H2O + HO2
  k_f = 1740000.0 * exp(-(160.023811652608) * invT);
  qf[15] *= k_f;
  qr[15] *= k_f * (kc_fast ? (ge[4] * inv_ge[6] * ge[5] * inv_ge[3])
                           : exp(-(-g_RT[3] + g_RT[4] + g_RT[5] - g_RT[6])));
  // reaction 9:  H2O2 + OH <=> H2O + HO2
  k_f = 75900000.0 * exp(-(3657.90278900253) * invT);
  qf[16] *= k_f;
  qr[16] *= k_f * (kc_fast ? (ge[4] * inv_ge[6] * ge[5] * inv_ge[3])
                           : exp(-(-g_RT[3] + g_RT[4] + g_RT[5] - g_RT[6])));
  // reaction 10:  H + HO2 <=> 2 OH
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[4] * ge[0])
                           : exp(-(g_RT[0] - 2.000000 * g_RT[4] + g_RT[6])));
  // reaction 11:  HO2 + O <=> O2 + OH
  k_f = 32500000.0;
  qf[18] *= k_f;
  qr[18] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[1] * ge[2])
                           : exp(-(-g_RT[1] + g_RT[2] - g_RT[4] + g_RT[6])));
  // reaction 12:  HO2 + OH <=> H2O + O2
  k_f = 7000000.0 * exp(-(-549.998821332811) * invT);
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (ge[4] * inv_ge[1] * ge[6] * inv_ge[3])
                           : exp(-(-g_RT[1] - g_RT[3] + g_RT[4] + g_RT[6])));
  // reaction 13:  HO2 + OH <=> H2O + O2
  k_f = 450000000.0 * exp(-(5499.98821332811) * invT);
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (ge[4] * inv_ge[1] * ge[6] * inv_ge[3])
                           : exp(-(-g_RT[1] - g_RT[3] + g_RT[4] + g_RT[6])));
  // reaction 14:  2 HO2 <=> H2O2 + O2
  k_f = 100000000.0 * exp(-(5555.98799267445) * invT);
  qf[21] *= k_f;
  qr[21] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[5])
                           : exp(-(-g_RT[1] - g_RT[5] + 2.000000 * g_RT[6])));
  // reaction 15:  2 HO2 <=> H2O2 + O2
  k_f = 190000.0 * exp(-(-708.998480590842) * invT);
  qf[22] *= k_f;
  qr[22] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[5])
                           : exp(-(-g_RT[1] - g_RT[5] + 2.000000 * g_RT[6])));
  // reaction 16:  H + O2 (+M) <=> HO2 (+M)
  k_f = 4650000.0 * exp((0.44) * logT);
  Corr = mixture + (9) * sc[3] + (0.9) * sc[7] + (2.8) * sc[8] + sc[9];
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (1.3178773606537486) + (-1.67) * logT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(0.67);
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[1] *= Corr * k_f;
  qr[1] *= Corr * k_f *
           (kc_fast ? (ge[1] * inv_ge[6] * ge[0])
                    : exp(-(g_RT[0] + g_RT[1] - g_RT[6]))) *
           (refC);
  // reaction 17:  CO + O (+M) <=> CO2 (+M)
  k_f = 13620.0 * exp(-(1199.67536786106) * invT);
  Corr = mixture + (11) * sc[3] + (0.75) * sc[7] + (2.6) * sc[8];
  {
    const amrex::Real redP = Corr / k_f * 1173000000000.0 *
                             exp(-2.79 * logT - (2108.99306489333) * invT);
    Corr = redP / (1.0 + redP);
  }
  qf[6] *= Corr * k_f;
  qr[6] *= Corr * k_f *
           (kc_fast ? (ge[7] * ge[2] * inv_ge[8])
                    : exp(-(g_RT[2] + g_RT[7] - g_RT[8]))) *
           (refC);
  // reaction 18:  CO + OH <=> CO2 + H
  k_f = 0.07015 * exp((2.053) * logT - (-178.995188065511) * invT);
  qf[23] *= k_f;
  qr[23] *= k_f * (kc_fast ? (ge[4] * ge[7] * inv_ge[8] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[4] + g_RT[7] - g_RT[8])));
  // reaction 19:  CO + OH <=> CO2 + H
  k_f = 5757000.0 * exp((-0.664) * logT - (166.96824121489) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f * (kc_fast ? (ge[4] * ge[7] * inv_ge[8] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[4] + g_RT[7] - g_RT[8])));
  // reaction 20:  CO + HO2 <=> CO2 + OH
  k_f = 0.157 * exp((2.18) * logT - (9027.75843096786) * invT);
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * ge[7] * inv_ge[8])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[8])));
  // reaction 21:  CO + O2 <=> CO2 + O
  k_f = 1119000.0 * exp(-(24003.5717478911) * invT);
  qf[26] *= k_f;
  qr[26] *= k_f * (kc_fast ? (ge[1] * ge[7] * inv_ge[8] * inv_ge[2])
                           : exp(-(g_RT[1] - g_RT[2] + g_RT[7] - g_RT[8])));
  // reaction 22:  CH3 + H (+M) <=> CH4 (+M)
  k_f = 12700000000.0 * exp((-0.63) * logT - (192.733081330027) * invT);
  {
    const amrex::Real lnPred = lntb0 + (25.996467272971223) + (-4.13) * logT -
                               (1035.1225804069613) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.217 * exp(-T * 0.0135135135135135) +
      0.783 * exp(-T * 0.000340020401224073) + exp(-6964.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[10] * inv_ge[9] * ge[0])
                    : exp(-(g_RT[0] - g_RT[9] + g_RT[10]))) *
           (refC);
  // reaction 23:  CH4 + O <=> CH3 + OH
  k_f = 1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
  qf[27] *= k_f;
  qr[27] *= k_f * (kc_fast ? (inv_ge[4] * ge[9] * ge[2] * inv_ge[10])
                           : exp(-(g_RT[2] - g_RT[4] + g_RT[9] - g_RT[10])));
  // reaction 24:  CH4 + OH <=> CH3 + H2O
  k_f = 0.0583 * exp((2.6) * logT - (1102.0507783623) * invT);
  qf[28] *= k_f;
  qr[28] *= k_f * (kc_fast ? (ge[4] * inv_ge[10] * inv_ge[3] * ge[9])
                           : exp(-(-g_RT[3] + g_RT[4] + g_RT[9] - g_RT[10])));
  // reaction 25:  CH4 + HO2 <=> CH3 + H2O2
  k_f = 1.13e-05 * exp((3.74) * logT - (10572.6423988091) * invT);
  qf[29] *= k_f;
  qr[29] *= k_f * (kc_fast ? (ge[6] * inv_ge[10] * inv_ge[5] * ge[9])
                           : exp(-(-g_RT[5] + g_RT[6] + g_RT[9] - g_RT[10])));
  // reaction 26:  CH3O2 + CH4 <=> CH3 + CH3O2H
  k_f = 9.6e-07 * exp((3.77) * logT - (8962.33989161302) * invT);
  qf[30] *= k_f;
  qr[30] *= k_f * (kc_fast ? (ge[12] * inv_ge[11] * ge[9] * inv_ge[10])
                           : exp(-(g_RT[9] - g_RT[10] - g_RT[11] + g_RT[12])));
  // reaction 27:  CH3 + HO2 <=> CH4 + O2
  k_f = 0.116 * exp((2.23) * logT - (-1520.72943023327) * invT);
  qf[31] *= k_f;
  qr[31] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[10] * inv_ge[9])
                           : exp(-(-g_RT[1] + g_RT[6] - g_RT[9] + g_RT[10])));
  // reaction 28:  CH3 + O2 (+M) <=> CH3O2 (+M)
  k_f = 7812.0 * exp((0.9) * logT);
  Corr = mixture;
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (20.59185347620611) + (-3.9) * logT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.4 * exp(-T * 0.001) + 0.6 * exp(-T * 0.0142857142857143) +
      exp(-1700.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[3] *= Corr * k_f;
  qr[3] *= Corr * k_f *
           (kc_fast ? (ge[1] * inv_ge[12] * ge[10])
                    : exp(-(g_RT[1] + g_RT[10] - g_RT[12]))) *
           (refC);
  // reaction 29:  CH3 + O2 <=> CH3O + O
  k_f = 7546000.0 * exp(-(14251.177188685) * invT);
  qf[32] *= k_f;
  qr[32] *= k_f * (kc_fast ? (ge[1] * inv_ge[13] * ge[10] * inv_ge[2])
                           : exp(-(g_RT[1] - g_RT[2] + g_RT[10] - g_RT[13])));
  // reaction 30:  CH3 + O2 <=> CH2O + OH
  k_f = 2.641e-06 * exp((3.283) * logT - (4078.5943190075) * invT);
  qf[33] *= k_f;
  qr[33] *= k_f * (kc_fast ? (inv_ge[4] * ge[1] * ge[10] * inv_ge[14])
                           : exp(-(g_RT[1] - g_RT[4] + g_RT[10] - g_RT[14])));
  // reaction 31:  CH3 + O <=> CH2O + H
  k_f = 55400000.0 * exp((0.05) * logT - (-68.4378565558322) * invT);
  qf[34] *= k_f;
  qr[34] *= k_f * (kc_fast ? (ge[10] * inv_ge[0] * inv_ge[14] * ge[2])
                           : exp(-(-g_RT[0] + g_RT[2] + g_RT[10] - g_RT[14])));
  // reaction 32:  CH3 + OH <=> CH3O + H
  k_f = 52420.0 * exp((0.551) * logT - (6577.07930282887) * invT);
  qf[35] *= k_f;
  qr[35] *= k_f * (kc_fast ? (ge[4] * inv_ge[13] * ge[10] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[4] + g_RT[10] - g_RT[13])));
  // reaction 33:  CH3 + HO2 <=> CH3O + OH
  k_f = 1000000.0 * exp((0.269) * logT - (-345.963429280401) * invT);
  qf[36] *= k_f;
  qr[36] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[13] * ge[10])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[10] - g_RT[13])));
  // reaction 34:  CH3O2 + O <=> CH3O + O2
  k_f = 36000000.0;
  qf[37] *= k_f;
  qr[37] *= k_f * (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[13] * ge[2])
                           : exp(-(-g_RT[1] + g_RT[2] + g_RT[12] - g_RT[13])));
  // reaction 35:  CH3O2 + H <=> CH3O + OH
  k_f = 96000000.0;
  qf[38] *= k_f;
  qr[38] *= k_f * (kc_fast ? (inv_ge[4] * ge[12] * inv_ge[13] * ge[0])
                           : exp(-(g_RT[0] - g_RT[4] + g_RT[12] - g_RT[13])));
  // reaction 36:  CH3O2 + HO2 <=> CH3O2H + O2
  k_f = 247000.0 * exp(-(-790.054667593062) * invT);
  qf[39] *= k_f;
  qr[39] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[12] * inv_ge[11])
                           : exp(-(-g_RT[1] + g_RT[6] - g_RT[11] + g_RT[12])));
  // reaction 37:  CH3O2 + H2O2 <=> CH3O2H + HO2
  k_f = 2410000.0 * exp(-(4999.98928484374) * invT);
  qf[40] *= k_f;
  qr[40] *= k_f * (kc_fast ? (inv_ge[6] * ge[12] * inv_ge[11] * ge[5])
                           : exp(-(g_RT[5] - g_RT[6] - g_RT[11] + g_RT[12])));
  // reaction 38:  CH3 + CH3O2 <=> 2 CH3O
  k_f = 5080000.0 * exp(-(-710.042761766759) * invT);
  qf[41] *= k_f;
  qr[41] *= k_f * (kc_fast ? (inv_ge[13] * ge[12] * inv_ge[13] * ge[10])
                           : exp(-(g_RT[10] + g_RT[12] - 2.000000 * g_RT[13])));
  // reaction 39:  2 CH3O2 => 2 CH3O + O2
  k_f = 14000000000.0 * exp((-1.61) * logT - (935.988332307704) * invT);
  qf[42] *= k_f;
  // reaction 40:  CH3O2H <=> CH3O + OH
  k_f = 631000000000000.0 * exp(-(21286.1862669978) * invT);
  qf[43] *= k_f;
  qr[43] *= k_f *
            (kc_fast ? (inv_ge[4] * inv_ge[13] * ge[11])
                     : exp(-(-g_RT[4] + g_RT[11] - g_RT[13]))) *
            (refCinv);
  // reaction 41:  CH3O + O2 <=> CH2O + HO2
  k_f = 4.38e-25 * exp((9.5) * logT - (-2768.21065377671) * invT);
  qf[44] *= k_f;
  qr[44] *= k_f * (kc_fast ? (ge[1] * inv_ge[6] * ge[13] * inv_ge[14])
                           : exp(-(g_RT[1] - g_RT[6] + g_RT[13] - g_RT[14])));
  // reaction 42:  CH3O + HO2 <=> CH2O + H2O2
  k_f = 301000.0;
  qf[45] *= k_f;
  qr[45] *= k_f * (kc_fast ? (ge[6] * inv_ge[14] * ge[13] * inv_ge[5])
                           : exp(-(-g_RT[5] + g_RT[6] + g_RT[13] - g_RT[14])));
  // reaction 43:  CH3 + CH3O <=> CH2O + CH4
  k_f = 12000000.0;
  qf[46] *= k_f;
  qr[46] *= k_f * (kc_fast ? (ge[13] * inv_ge[9] * ge[10] * inv_ge[14])
                           : exp(-(-g_RT[9] + g_RT[10] + g_RT[13] - g_RT[14])));
  // reaction 44:  H + HCO (+M) <=> CH2O (+M)
  k_f = 1090000.0 * exp((0.48) * logT - (-130.837078709679) * invT);
  {
    const amrex::Real lnPred = lntb0 + (14.029437454173559) + (-3.05) * logT -
                               (847.9249139454204) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.2176 * exp(-T * 0.003690036900369) +
      0.7824 * exp(-T * 0.000362976406533575) + exp(-6570.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[4] *= Corr * k_f;
  qr[4] *= Corr * k_f *
           (kc_fast ? (ge[15] * inv_ge[14] * ge[0])
                    : exp(-(g_RT[0] - g_RT[14] + g_RT[15]))) *
           (refC);
  // reaction 45:  CH2O + O2 <=> HCO + HO2
  k_f = 8070000000.0 * exp(-(26881.9874795041) * invT);
  qf[47] *= k_f;
  qr[47] *= k_f * (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[15] * ge[14])
                           : exp(-(g_RT[1] - g_RT[6] + g_RT[14] - g_RT[15])));
  // reaction 46:  CH2O + O <=> HCO + OH
  k_f = 6260.0 * exp((1.15) * logT - (1137.27614570721) * invT);
  qf[48] *= k_f;
  qr[48] *= k_f * (kc_fast ? (inv_ge[4] * inv_ge[15] * ge[14] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] + g_RT[14] - g_RT[15])));
  // reaction 47:  CH2O + OH <=> H2O + HCO
  k_f = 78.2 * exp((1.63) * logT - (-530.896607841198) * invT);
  qf[49] *= k_f;
  qr[49] *= k_f * (kc_fast ? (ge[4] * inv_ge[15] * ge[14] * inv_ge[3])
                           : exp(-(-g_RT[3] + g_RT[4] + g_RT[14] - g_RT[15])));
  // reaction 48:  CH2O + HO2 <=> H2O2 + HCO
  k_f = 0.0188 * exp((2.7) * logT - (5797.08902590578) * invT);
  qf[50] *= k_f;
  qr[50] *= k_f * (kc_fast ? (inv_ge[15] * ge[6] * inv_ge[5] * ge[14])
                           : exp(-(-g_RT[5] + g_RT[6] + g_RT[14] - g_RT[15])));
  // reaction 49:  CH2O + CH3 <=> CH4 + HCO
  k_f = 3.83e-05 * exp((3.36) * logT - (2169.88262844668) * invT);
  qf[51] *= k_f;
  qr[51] *= k_f * (kc_fast ? (inv_ge[15] * ge[10] * ge[14] * inv_ge[9])
                           : exp(-(-g_RT[9] + g_RT[10] + g_RT[14] - g_RT[15])));
  // reaction 50:  CH2O + CH3O2 <=> CH3O2H + HCO
  k_f = 1990000.0 * exp(-(5867.53976059561) * invT);
  qf[52] *= k_f;
  qr[52] *=
    k_f * (kc_fast ? (inv_ge[15] * ge[12] * inv_ge[11] * ge[14])
                   : exp(-(-g_RT[11] + g_RT[12] + g_RT[14] - g_RT[15])));
  // reaction 51:  HCO + M <=> CO + H + M
  k_f = 570000.0 * exp((0.66) * logT - (7482.87446312665) * invT);
  Corr = tb0;
  qf[10] *= Corr * k_f;
  qr[10] *= Corr * k_f *
            (kc_fast ? (ge[15] * inv_ge[7] * inv_ge[0])
                     : exp(-(-g_RT[0] - g_RT[7] + g_RT[15]))) *
            (refCinv);
  // reaction 52:  HCO + O2 <=> CO + HO2
  k_f = 7580000.0 * exp(-(206.320008734494) * invT);
  qf[53] *= k_f;
  qr[53] *= k_f * (kc_fast ? (ge[1] * inv_ge[6] * ge[15] * inv_ge[7])
                           : exp(-(g_RT[1] - g_RT[6] - g_RT[7] + g_RT[15])));
  // reaction 53:  HCO + O <=> CO + OH
  k_f = 30200000.0;
  qf[54] *= k_f;
  qr[54] *= k_f * (kc_fast ? (inv_ge[4] * ge[15] * inv_ge[7] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[7] + g_RT[15])));
  // reaction 54:  HCO + OH <=> CO + H2O
  k_f = 30110000.0;
  qf[55] *= k_f;
  qr[55] *= k_f * (kc_fast ? (ge[4] * ge[15] * inv_ge[7] * inv_ge[3])
                           : exp(-(-g_RT[3] + g_RT[4] - g_RT[7] + g_RT[15])));
  // reaction 55:  CH3 + HCO <=> CH4 + CO
  k_f = 26500000.0;
  qf[56] *= k_f;
  qr[56] *= k_f * (kc_fast ? (ge[15] * inv_ge[9] * ge[10] * inv_ge[7])
                           : exp(-(-g_RT[7] - g_RT[9] + g_RT[10] + g_RT[15])));
  // reaction 56:  2 HCO <=> CH2O + CO
  k_f = 18000000.0;
  qf[57] *= k_f;
  qr[57] *= k_f * (kc_fast ? (ge[15] * ge[15] * inv_ge[7] * inv_ge[14])
                           : exp(-(-g_RT[7] - g_RT[14] + 2.000000 * g_RT[15])));
  // reaction 57:  HCO + O <=> CO2 + H
  k_f = 30000000.0;
  qf[58] *= k_f;
  qr[58] *= k_f * (kc_fast ? (ge[15] * inv_ge[0] * ge[2] * inv_ge[8])
                           : exp(-(-g_RT[0] + g_RT[2] - g_RT[8] + g_RT[15])));
  // reaction 58:  HCO + HO2 => CO2 + H + OH
  k_f = 30000000.0;
  qf[59] *= k_f;
  // reaction 59:  CH3O (+M) <=> CH2O + H (+M)
  k_f = 68000000000000.0 * exp(-(13169.2551916627) * invT);
  {
    const amrex::Real lnPred = lntb0 + (12.522920810341798) + (-3.0) * logT -
                               (-937.4979909082012) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent =
      log(0.1 * exp(-T * 0.0004) + 0.9 * exp(-T * 0.000769230769230769));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (ge[13] * inv_ge[14] * inv_ge[0])
                    : exp(-(-g_RT[0] + g_RT[13] - g_RT[14]))) *
           (refCinv);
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

  for (int i = 0; i < 16; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 16; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[16];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[16] = {}, inv_ge[16] = {};
  if (kc_fast) {
    for (int i = 0; i < 16; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (5) * sc[3] + (0.5) * sc[7] + sc[8] + sc[9];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  {
    // reaction 5:  H2O2 (+M) <=> 2 OH (+M)
    const amrex::Real k_f =
      2000000000000.0 * exp((0.9) * logT - (24531.4490385313) * invT);
    amrex::Real Corr = mixture + (0.2) * sc[1] + (6.65) * sc[3] +
                       (6.7) * sc[5] + (1.8) * sc[7] + (0.6) * sc[8];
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
    const amrex::Real qf = Corr * k_f * (sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[5])
                                    : exp(-(-2.000000 * g_RT[4] + g_RT[5]))) *
                           (refCinv) * ((sc[4] * sc[4]));
    const amrex::Real qdot = qf - qr;
    wdot[4] += 2.000000 * qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 16:  H + O2 (+M) <=> HO2 (+M)
    const amrex::Real k_f = 4650000.0 * exp((0.44) * logT);
    amrex::Real Corr =
      mixture + (9) * sc[3] + (0.9) * sc[7] + (2.8) * sc[8] + sc[9];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (1.3178773606537486) + (-1.67) * logT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(0.67);
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[1]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[1] * inv_ge[6] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[1] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 22:  CH3 + H (+M) <=> CH4 (+M)
    const amrex::Real k_f =
      12700000000.0 * exp((-0.63) * logT - (192.733081330027) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb0 + (25.996467272971223) + (-4.13) * logT -
                                 (1035.1225804069613) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.217 * exp(-T * 0.0135135135135135) +
        0.783 * exp(-T * 0.000340020401224073) + exp(-6964.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[10]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[10] * inv_ge[9] * ge[0])
                                    : exp(-(g_RT[0] - g_RT[9] + g_RT[10]))) *
                           (refC) * (sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 28:  CH3 + O2 (+M) <=> CH3O2 (+M)
    const amrex::Real k_f = 7812.0 * exp((0.9) * logT);
    amrex::Real Corr = mixture;
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (20.59185347620611) + (-3.9) * logT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.4 * exp(-T * 0.001) + 0.6 * exp(-T * 0.0142857142857143) +
        exp(-1700.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[10]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[1] * inv_ge[12] * ge[10])
                                    : exp(-(g_RT[1] + g_RT[10] - g_RT[12]))) *
                           (refC) * (sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[10] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 44:  H + HCO (+M) <=> CH2O (+M)
    const amrex::Real k_f =
      1090000.0 * exp((0.48) * logT - (-130.837078709679) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb0 + (14.029437454173559) + (-3.05) * logT -
                                 (847.9249139454204) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.2176 * exp(-T * 0.003690036900369) +
        0.7824 * exp(-T * 0.000362976406533575) + exp(-6570.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[15]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[15] * inv_ge[14] * ge[0])
                                    : exp(-(g_RT[0] - g_RT[14] + g_RT[15]))) *
                           (refC) * (sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[14] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 59:  CH3O (+M) <=> CH2O + H (+M)
    const amrex::Real k_f = 68000000000000.0 * exp(-(13169.2551916627) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb0 + (12.522920810341798) + (-3.0) * logT -
                                 (-937.4979909082012) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent =
        log(0.1 * exp(-T * 0.0004) + 0.9 * exp(-T * 0.000769230769230769));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[13]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[13] * inv_ge[14] * inv_ge[0])
                                    : exp(-(-g_RT[0] + g_RT[13] - g_RT[14]))) *
                           (refCinv) * (sc[0] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[13] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 17:  CO + O (+M) <=> CO2 (+M)
    const amrex::Real k_f = 13620.0 * exp(-(1199.67536786106) * invT);
    amrex::Real Corr = mixture + (11) * sc[3] + (0.75) * sc[7] + (2.6) * sc[8];
    {
      const amrex::Real redP = Corr / k_f * 1173000000000.0 *
                               exp(-2.79 * logT - (2108.99306489333) * invT);
      Corr = redP / (1.0 + redP);
    }
    const amrex::Real qf = Corr * k_f * (sc[2] * sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[7] * ge[2] * inv_ge[8])
                                    : exp(-(g_RT[2] + g_RT[7] - g_RT[8]))) *
                           (refC) * (sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 0:  2 O + M <=> O2 + M
    const amrex::Real k_f = 6165.0 * exp((-0.5) * logT);
    const amrex::Real Corr =
      mixture + (11) * sc[3] + (0.9) * sc[7] + (2.8) * sc[8] + sc[9];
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
    // reaction 2:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 35000000000.0 * (invT * invT);
    const amrex::Real Corr = mixture + (2.65) * sc[3] + sc[9];
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[4]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[4] * ge[0] * inv_ge[3])
                                    : exp(-(g_RT[0] - g_RT[3] + g_RT[4]))) *
                           (refC) * (sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += qdot;
    wdot[4] -= qdot;
  }

  {
    // reaction 4:  H + O + M <=> OH + M
    const amrex::Real k_f = 4714000.0 * (invT);
    const amrex::Real Corr =
      mixture + (11) * sc[3] + (0.5) * sc[7] + sc[8] + sc[9];
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[2]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[4] * ge[0] * ge[2])
                                    : exp(-(g_RT[0] + g_RT[2] - g_RT[4]))) *
                           (refC) * (sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[2] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 51:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      570000.0 * exp((0.66) * logT - (7482.87446312665) * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[15]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[15] * inv_ge[7] * inv_ge[0])
                                    : exp(-(-g_RT[0] - g_RT[7] + g_RT[15]))) *
                           (refCinv) * (sc[0] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[7] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 1:  H + O2 <=> O + OH
    const amrex::Real k_f = 104000000.0 * exp(-(7692.21378906213) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[1] * ge[0] * inv_ge[2])
               : exp(-(g_RT[0] + g_RT[1] - g_RT[2] - g_RT[4]))) *
      (sc[2] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 3:  H2O + O <=> 2 OH
    const amrex::Real k_f =
      67.0 * exp((1.704) * logT - (7541.6505046393) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[2] * ge[3])
               : exp(-(g_RT[2] + g_RT[3] - 2.000000 * g_RT[4]))) *
      ((sc[4] * sc[4]));
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[3] -= qdot;
    wdot[4] += 2.000000 * qdot;
  }

  {
    // reaction 6:  H + H2O2 <=> H2O + OH
    const amrex::Real k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[5] * ge[0] * inv_ge[3])
               : exp(-(g_RT[0] - g_RT[3] - g_RT[4] + g_RT[5]))) *
      (sc[3] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += qdot;
    wdot[4] += qdot;
    wdot[5] -= qdot;
  }

  {
    // reaction 7:  H2O2 + O <=> HO2 + OH
    const amrex::Real k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge[6] * ge[5] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] + g_RT[5] - g_RT[6]))) *
      (sc[4] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 8:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 1740000.0 * exp(-(160.023811652608) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[6] * ge[5] * inv_ge[3])
               : exp(-(-g_RT[3] + g_RT[4] + g_RT[5] - g_RT[6]))) *
      (sc[3] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 9:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 75900000.0 * exp(-(3657.90278900253) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[6] * ge[5] * inv_ge[3])
               : exp(-(-g_RT[3] + g_RT[4] + g_RT[5] - g_RT[6]))) *
      (sc[3] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[5] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 10:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 70790000.0 * exp(-(148.449762382136) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[4] * ge[0])
               : exp(-(g_RT[0] - 2.000000 * g_RT[4] + g_RT[6]))) *
      ((sc[4] * sc[4]));
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[4] += 2.000000 * qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 11:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 32500000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[1] * ge[2])
               : exp(-(-g_RT[1] + g_RT[2] - g_RT[4] + g_RT[6]))) *
      (sc[1] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 12:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 7000000.0 * exp(-(-549.998821332811) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[1] * ge[6] * inv_ge[3])
               : exp(-(-g_RT[1] - g_RT[3] + g_RT[4] + g_RT[6]))) *
      (sc[1] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 13:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 450000000.0 * exp(-(5499.98821332811) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[1] * ge[6] * inv_ge[3])
               : exp(-(-g_RT[1] - g_RT[3] + g_RT[4] + g_RT[6]))) *
      (sc[1] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 14:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 100000000.0 * exp(-(5555.98799267445) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[5])
               : exp(-(-g_RT[1] - g_RT[5] + 2.000000 * g_RT[6]))) *
      (sc[1] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[5] += qdot;
    wdot[6] -= 2.000000 * qdot;
  }

  {
    // reaction 15:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 190000.0 * exp(-(-708.998480590842) * invT);
    const amrex::Real qf = k_f * ((sc[6] * sc[6]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[6] * inv_ge[5])
               : exp(-(-g_RT[1] - g_RT[5] + 2.000000 * g_RT[6]))) *
      (sc[1] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[5] += qdot;
    wdot[6] -= 2.000000 * qdot;
  }

  {
    // reaction 18:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      0.07015 * exp((2.053) * logT - (-178.995188065511) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[7] * inv_ge[8] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[4] + g_RT[7] - g_RT[8]))) *
      (sc[0] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[4] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 19:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      5757000.0 * exp((-0.664) * logT - (166.96824121489) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[7] * inv_ge[8] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[4] + g_RT[7] - g_RT[8]))) *
      (sc[0] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[4] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 20:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f =
      0.157 * exp((2.18) * logT - (9027.75843096786) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * ge[7] * inv_ge[8])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[8]))) *
      (sc[4] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 21:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 1119000.0 * exp(-(24003.5717478911) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * ge[7] * inv_ge[8] * inv_ge[2])
               : exp(-(g_RT[1] - g_RT[2] + g_RT[7] - g_RT[8]))) *
      (sc[2] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 23:  CH4 + O <=> CH3 + OH
    const amrex::Real k_f =
      1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[9] * ge[2] * inv_ge[10])
               : exp(-(g_RT[2] - g_RT[4] + g_RT[9] - g_RT[10]))) *
      (sc[4] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 24:  CH4 + OH <=> CH3 + H2O
    const amrex::Real k_f =
      0.0583 * exp((2.6) * logT - (1102.0507783623) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[10] * inv_ge[3] * ge[9])
               : exp(-(-g_RT[3] + g_RT[4] + g_RT[9] - g_RT[10]))) *
      (sc[3] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 25:  CH4 + HO2 <=> CH3 + H2O2
    const amrex::Real k_f =
      1.13e-05 * exp((3.74) * logT - (10572.6423988091) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * inv_ge[10] * inv_ge[5] * ge[9])
               : exp(-(-g_RT[5] + g_RT[6] + g_RT[9] - g_RT[10]))) *
      (sc[5] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[6] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 26:  CH3O2 + CH4 <=> CH3 + CH3O2H
    const amrex::Real k_f =
      9.6e-07 * exp((3.77) * logT - (8962.33989161302) * invT);
    const amrex::Real qf = k_f * (sc[9] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[12] * inv_ge[11] * ge[9] * inv_ge[10])
               : exp(-(g_RT[9] - g_RT[10] - g_RT[11] + g_RT[12]))) *
      (sc[10] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[9] -= qdot;
    wdot[10] += qdot;
    wdot[11] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 27:  CH3 + HO2 <=> CH4 + O2
    const amrex::Real k_f =
      0.116 * exp((2.23) * logT - (-1520.72943023327) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[10] * inv_ge[9])
               : exp(-(-g_RT[1] + g_RT[6] - g_RT[9] + g_RT[10]))) *
      (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[6] -= qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 29:  CH3 + O2 <=> CH3O + O
    const amrex::Real k_f = 7546000.0 * exp(-(14251.177188685) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[13] * ge[10] * inv_ge[2])
               : exp(-(g_RT[1] - g_RT[2] + g_RT[10] - g_RT[13]))) *
      (sc[2] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 30:  CH3 + O2 <=> CH2O + OH
    const amrex::Real k_f =
      2.641e-06 * exp((3.283) * logT - (4078.5943190075) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[1] * ge[10] * inv_ge[14])
               : exp(-(g_RT[1] - g_RT[4] + g_RT[10] - g_RT[14]))) *
      (sc[4] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[4] += qdot;
    wdot[10] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 31:  CH3 + O <=> CH2O + H
    const amrex::Real k_f =
      55400000.0 * exp((0.05) * logT - (-68.4378565558322) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[10] * inv_ge[0] * inv_ge[14] * ge[2])
               : exp(-(-g_RT[0] + g_RT[2] + g_RT[10] - g_RT[14]))) *
      (sc[0] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[10] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 32:  CH3 + OH <=> CH3O + H
    const amrex::Real k_f =
      52420.0 * exp((0.551) * logT - (6577.07930282887) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[13] * ge[10] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[4] + g_RT[10] - g_RT[13]))) *
      (sc[0] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[4] -= qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 33:  CH3 + HO2 <=> CH3O + OH
    const amrex::Real k_f =
      1000000.0 * exp((0.269) * logT - (-345.963429280401) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[13] * ge[10])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[10] - g_RT[13]))) *
      (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[10] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 34:  CH3O2 + O <=> CH3O + O2
    const amrex::Real k_f = 36000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[13] * ge[2])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT[12] - g_RT[13]))) *
      (sc[1] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[12] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 35:  CH3O2 + H <=> CH3O + OH
    const amrex::Real k_f = 96000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[12] * inv_ge[13] * ge[0])
               : exp(-(g_RT[0] - g_RT[4] + g_RT[12] - g_RT[13]))) *
      (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[4] += qdot;
    wdot[12] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 36:  CH3O2 + HO2 <=> CH3O2H + O2
    const amrex::Real k_f = 247000.0 * exp(-(-790.054667593062) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[12] * inv_ge[11])
               : exp(-(-g_RT[1] + g_RT[6] - g_RT[11] + g_RT[12]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[6] -= qdot;
    wdot[11] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 37:  CH3O2 + H2O2 <=> CH3O2H + HO2
    const amrex::Real k_f = 2410000.0 * exp(-(4999.98928484374) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[12] * inv_ge[11] * ge[5])
               : exp(-(g_RT[5] - g_RT[6] - g_RT[11] + g_RT[12]))) *
      (sc[6] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[6] += qdot;
    wdot[11] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 38:  CH3 + CH3O2 <=> 2 CH3O
    const amrex::Real k_f = 5080000.0 * exp(-(-710.042761766759) * invT);
    const amrex::Real qf = k_f * (sc[10] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * ge[12] * inv_ge[13] * ge[10])
               : exp(-(g_RT[10] + g_RT[12] - 2.000000 * g_RT[13]))) *
      ((sc[13] * sc[13]));
    const amrex::Real qdot = qf - qr;
    wdot[10] -= qdot;
    wdot[12] -= qdot;
    wdot[13] += 2.000000 * qdot;
  }

  {
    // reaction 39:  2 CH3O2 => 2 CH3O + O2
    const amrex::Real k_f =
      14000000000.0 * exp((-1.61) * logT - (935.988332307704) * invT);
    const amrex::Real qf = k_f * ((sc[12] * sc[12]));
    const amrex::Real qr = 0.0;
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[12] -= 2.000000 * qdot;
    wdot[13] += 2.000000 * qdot;
  }

  {
    // reaction 40:  CH3O2H <=> CH3O + OH
    const amrex::Real k_f = 631000000000000.0 * exp(-(21286.1862669978) * invT);
    const amrex::Real qf = k_f * (sc[11]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[4] * inv_ge[13] * ge[11])
                                    : exp(-(-g_RT[4] + g_RT[11] - g_RT[13]))) *
                           (refCinv) * (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[11] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 41:  CH3O + O2 <=> CH2O + HO2
    const amrex::Real k_f =
      4.38e-25 * exp((9.5) * logT - (-2768.21065377671) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[6] * ge[13] * inv_ge[14])
               : exp(-(g_RT[1] - g_RT[6] + g_RT[13] - g_RT[14]))) *
      (sc[6] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] += qdot;
    wdot[13] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 42:  CH3O + HO2 <=> CH2O + H2O2
    const amrex::Real k_f = 301000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * inv_ge[14] * ge[13] * inv_ge[5])
               : exp(-(-g_RT[5] + g_RT[6] + g_RT[13] - g_RT[14]))) *
      (sc[5] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[6] -= qdot;
    wdot[13] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 43:  CH3 + CH3O <=> CH2O + CH4
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[10] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * inv_ge[9] * ge[10] * inv_ge[14])
               : exp(-(-g_RT[9] + g_RT[10] + g_RT[13] - g_RT[14]))) *
      (sc[9] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[9] += qdot;
    wdot[10] -= qdot;
    wdot[13] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 45:  CH2O + O2 <=> HCO + HO2
    const amrex::Real k_f = 8070000000.0 * exp(-(26881.9874795041) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[15] * ge[14])
               : exp(-(g_RT[1] - g_RT[6] + g_RT[14] - g_RT[15]))) *
      (sc[6] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] += qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 46:  CH2O + O <=> HCO + OH
    const amrex::Real k_f =
      6260.0 * exp((1.15) * logT - (1137.27614570721) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge[15] * ge[14] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] + g_RT[14] - g_RT[15]))) *
      (sc[4] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 47:  CH2O + OH <=> H2O + HCO
    const amrex::Real k_f =
      78.2 * exp((1.63) * logT - (-530.896607841198) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[15] * ge[14] * inv_ge[3])
               : exp(-(-g_RT[3] + g_RT[4] + g_RT[14] - g_RT[15]))) *
      (sc[3] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 48:  CH2O + HO2 <=> H2O2 + HCO
    const amrex::Real k_f =
      0.0188 * exp((2.7) * logT - (5797.08902590578) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[15] * ge[6] * inv_ge[5] * ge[14])
               : exp(-(-g_RT[5] + g_RT[6] + g_RT[14] - g_RT[15]))) *
      (sc[5] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[6] -= qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 49:  CH2O + CH3 <=> CH4 + HCO
    const amrex::Real k_f =
      3.83e-05 * exp((3.36) * logT - (2169.88262844668) * invT);
    const amrex::Real qf = k_f * (sc[10] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[15] * ge[10] * ge[14] * inv_ge[9])
               : exp(-(-g_RT[9] + g_RT[10] + g_RT[14] - g_RT[15]))) *
      (sc[9] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[9] += qdot;
    wdot[10] -= qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 50:  CH2O + CH3O2 <=> CH3O2H + HCO
    const amrex::Real k_f = 1990000.0 * exp(-(5867.53976059561) * invT);
    const amrex::Real qf = k_f * (sc[12] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[15] * ge[12] * inv_ge[11] * ge[14])
               : exp(-(-g_RT[11] + g_RT[12] + g_RT[14] - g_RT[15]))) *
      (sc[11] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[11] += qdot;
    wdot[12] -= qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 52:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f = 7580000.0 * exp(-(206.320008734494) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[6] * ge[15] * inv_ge[7])
               : exp(-(g_RT[1] - g_RT[6] - g_RT[7] + g_RT[15]))) *
      (sc[6] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[6] += qdot;
    wdot[7] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 53:  HCO + O <=> CO + OH
    const amrex::Real k_f = 30200000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[15] * inv_ge[7] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[7] + g_RT[15]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 54:  HCO + OH <=> CO + H2O
    const amrex::Real k_f = 30110000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[15] * inv_ge[7] * inv_ge[3])
               : exp(-(-g_RT[3] + g_RT[4] - g_RT[7] + g_RT[15]))) *
      (sc[3] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[7] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 55:  CH3 + HCO <=> CH4 + CO
    const amrex::Real k_f = 26500000.0;
    const amrex::Real qf = k_f * (sc[10] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[15] * inv_ge[9] * ge[10] * inv_ge[7])
               : exp(-(-g_RT[7] - g_RT[9] + g_RT[10] + g_RT[15]))) *
      (sc[7] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 56:  2 HCO <=> CH2O + CO
    const amrex::Real k_f = 18000000.0;
    const amrex::Real qf = k_f * ((sc[15] * sc[15]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[15] * ge[15] * inv_ge[7] * inv_ge[14])
               : exp(-(-g_RT[7] - g_RT[14] + 2.000000 * g_RT[15]))) *
      (sc[7] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[14] += qdot;
    wdot[15] -= 2.000000 * qdot;
  }

  {
    // reaction 57:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[15] * inv_ge[0] * ge[2] * inv_ge[8])
               : exp(-(-g_RT[0] + g_RT[2] - g_RT[8] + g_RT[15]))) *
      (sc[0] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[8] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 58:  HCO + HO2 => CO2 + H + OH
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[15]);
    const amrex::Real qr = 0.0;
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[8] += qdot;
    wdot[15] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 16; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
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
  amrex::Real c[16]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 16; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 16; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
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
  amrex::Real c[16]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 16; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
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
  amrex::Real c[16]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 16; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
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
  amrex::Real c[16];  // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 1.0080000000000000e+00;  // H
  XW += x[1] * 3.1998000000000001e+01;  // O2
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 1.8015000000000001e+01;  // H2O
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 3.4014000000000003e+01;  // H2O2
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 2.8009999999999998e+01;  // CO
  XW += x[8] * 4.4009000000000000e+01;  // CO2
  XW += x[9] * 1.6042999999999999e+01;  // CH4
  XW += x[10] * 1.5035000000000000e+01; // CH3
  XW += x[11] * 4.8040999999999997e+01; // CH3O2H
  XW += x[12] * 4.7033000000000001e+01; // CH3O2
  XW += x[13] * 3.1033999999999999e+01; // CH3O
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 2.9018000000000001e+01; // HCO
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 16; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 16; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // H
  kcharge[1] = 0;  // O2
  kcharge[2] = 0;  // O
  kcharge[3] = 0;  // H2O
  kcharge[4] = 0;  // OH
  kcharge[5] = 0;  // H2O2
  kcharge[6] = 0;  // HO2
  kcharge[7] = 0;  // CO
  kcharge[8] = 0;  // CO2
  kcharge[9] = 0;  // CH4
  kcharge[10] = 0; // CH3
  kcharge[11] = 0; // CH3O2H
  kcharge[12] = 0; // CH3O2
  kcharge[13] = 0; // CH3O
  kcharge[14] = 0; // CH2O
  kcharge[15] = 0; // HCO
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[16];
  CKCHRG(kchrg);

  for (int id = 0; id < 16; ++id) {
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
  constexpr int n_entries = jacobian_entry<Precond, Csr>(289, 284, 264);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[16];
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
  for (int k = 0; k < 16; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[16];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[16] = {}, inv_ge[16] = {};
  if (kc_fast) {
    for (int i = 0; i < 16; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[16];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 = mixture + (5) * sc[3] + (0.5) * sc[7] + sc[8] + sc[9];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[16];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 5: H2O2 (+M) <=> 2 OH (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (0.2) * sc[1] + (6.65) * sc[3] + (6.7) * sc[5] +
          (1.8) * sc[7] + (0.6) * sc[8];
  // forward
  phi_f = sc[5];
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
  phi_r = (sc[4] * sc[4]);
  Kc = refC * (kc_fast ? (ge[4] * ge[4] * inv_ge[5])
                       : exp(-2.000000 * g_RT[4] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5]) + (2.000000 * h_RT[4]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[4] += 2 * q; // OH
  wdot[5] -= q;     // H2O2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = -k_r * 2.000000 * sc[4];
    J[jacobian_entry<Precond, Csr>(72, 72, 72)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(73, 89, 89)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(89, 73, 73)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci; // dwdot[H2O2]/d[H2O2]
  } else if (consP == 1) {
    dqdci = 0.2 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(21, 69, 69)] += 2 * dqdci; // dwdot[OH]/d[O2]
    J[jacobian_entry<Precond, Csr>(22, 86, 86)] -= dqdci; // dwdot[H2O2]/d[O2]
    dqdci = 6.65 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(55, 71, 71)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(56, 88, 88)] -= dqdci; // dwdot[H2O2]/d[H2O]
    dqdci = -k_r * 2.000000 * sc[4];
    J[jacobian_entry<Precond, Csr>(72, 72, 72)] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(73, 89, 89)] -= dqdci; // dwdot[H2O2]/d[OH]
    dqdci = 6.7 * dcdc_fac + k_f;
    J[jacobian_entry<Precond, Csr>(89, 73, 73)] +=
      2 * dqdci;                                          // dwdot[OH]/d[H2O2]
    J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci; // dwdot[H2O2]/d[H2O2]
    dqdci = 1.8 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(123, 75, 75)] +=
      2 * dqdci;                                           // dwdot[OH]/d[CO]
    J[jacobian_entry<Precond, Csr>(124, 92, 92)] -= dqdci; // dwdot[H2O2]/d[CO]
    dqdci = 0.6 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(140, 76, 76)] +=
      2 * dqdci;                                           // dwdot[OH]/d[CO2]
    J[jacobian_entry<Precond, Csr>(141, 93, 93)] -= dqdci; // dwdot[H2O2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = 1.2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = 7.65 * dcdc_fac;
    dqdc[4] = dcdc_fac - k_r * 2.000000 * sc[4];
    dqdc[5] = 7.7 * dcdc_fac + k_f;
    dqdc[6] = dcdc_fac;
    dqdc[7] = 2.8 * dcdc_fac;
    dqdc[8] = 1.6 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 4, 68 + k, 68 + k)] +=
        2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 5, 85 + k, 85 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] -= dqdT;    // dwdot[H2O2]/dT

  // reaction 16: H + O2 (+M) <=> HO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (9) * sc[3] + (0.9) * sc[7] + (2.8) * sc[8] + sc[9];
  // forward
  phi_f = sc[0] * sc[1];
  k_f = 4650000.0 * exp(0.44 * logT);
  dlnkfdT = 0.44 * invT;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (1.3178773606537486) +
         (-1.67) * logT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -1.23 * invT;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = 0.;
  Fcent2 = 0.67;
  Fcent3 = 0.;
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 1e-30 - Fcent2 / 1e+30 + Fcent3 * 1e+30 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[1] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[1]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[0] -= q; // H
  wdot[1] -= q; // O2
  wdot[6] += q; // HO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;     // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(1, 17, 17)] -= dqdci;   // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(6, 100, 100)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(17, 1, 1)] -= dqdci;     // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(23, 101, 101)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(102, 6, 6)] -= dqdci;   // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(103, 23, 23)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(108, 106, 106)] +=
      dqdci; // dwdot[HO2]/d[HO2]
  } else if (consP == 1) {
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;     // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(1, 17, 17)] -= dqdci;   // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(6, 102, 102)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(17, 1, 1)] -= dqdci;     // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(23, 103, 103)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = 9 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] -= dqdci;     // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(52, 20, 20)] -= dqdci;   // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(57, 105, 105)] += dqdci; // dwdot[HO2]/d[H2O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(102, 6, 6)] -= dqdci;   // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(103, 23, 23)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(108, 108, 108)] +=
      dqdci; // dwdot[HO2]/d[HO2]
    dqdci = 0.9 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(119, 7, 7)] -= dqdci;     // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(120, 24, 24)] -= dqdci;   // dwdot[O2]/d[CO]
    J[jacobian_entry<Precond, Csr>(125, 109, 109)] += dqdci; // dwdot[HO2]/d[CO]
    dqdci = 2.8 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(136, 8, 8)] -= dqdci;   // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(137, 25, 25)] -= dqdci; // dwdot[O2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(142, 110, 110)] +=
      dqdci; // dwdot[HO2]/d[CO2]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] -= dqdci;   // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(154, 26, 26)] -= dqdci; // dwdot[O2]/d[CH4]
    J[jacobian_entry<Precond, Csr>(159, 111, 111)] +=
      dqdci; // dwdot[HO2]/d[CH4]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[1];
    dqdc[1] = dcdc_fac + k_f * sc[0];
    dqdc[2] = dcdc_fac;
    dqdc[3] = 10 * dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac - k_r;
    dqdc[7] = 1.9 * dcdc_fac;
    dqdc[8] = 3.8 * dcdc_fac;
    dqdc[9] = 2 * dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 1, 17 + k, 17 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 6, 102 + k, 102 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT; // dwdot[HO2]/dT

  // reaction 22: CH3 + H (+M) <=> CH4 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[0] * sc[10];
  k_f = 12700000000.0 * exp(-0.63 * logT - (192.733081330027) * invT);
  dlnkfdT = -0.63 * invT + (192.733081330027) * invT2;
  // pressure-fall-off
  lnPr =
    lntb0 + (25.996467272971223) + (-4.13) * logT - (1035.1225804069613) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -4.76 * invT + (1227.85566173699) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.783) * exp(-T / 74.0);
  Fcent2 = 0.783 * exp(-T / 2941.0);
  Fcent3 = exp(-6964.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 74.0 - Fcent2 / 2941.0 + Fcent3 * 6964.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[9];
  Kc = refCinv * (kc_fast ? (inv_ge[10] * ge[9] * inv_ge[0])
                          : exp(g_RT[0] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[10]) + (h_RT[9]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[0] -= q;  // H
  wdot[9] += q;  // CH4
  wdot[10] -= q; // CH3
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[10];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(9, 143, 143)] += dqdci;  // dwdot[CH4]/d[H]
    J[jacobian_entry<Precond, Csr>(10, 159, 159)] -= dqdci; // dwdot[CH3]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(162, 151, 151)] +=
      dqdci; // dwdot[CH4]/d[CH4]
    J[jacobian_entry<Precond, Csr>(163, 167, 167)] -=
      dqdci; // dwdot[CH3]/d[CH4]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(170, 10, 10)] -= dqdci; // dwdot[H]/d[CH3]
    J[jacobian_entry<Precond, Csr>(179, 152, 152)] +=
      dqdci; // dwdot[CH4]/d[CH3]
    J[jacobian_entry<Precond, Csr>(180, 168, 168)] -=
      dqdci; // dwdot[CH3]/d[CH3]
  } else if (consP == 1) {
    dqdci = +k_f * sc[10];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(9, 153, 153)] += dqdci;  // dwdot[CH4]/d[H]
    J[jacobian_entry<Precond, Csr>(10, 170, 170)] -= dqdci; // dwdot[CH3]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] -= dqdci;     // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(60, 156, 156)] += dqdci; // dwdot[CH4]/d[H2O]
    J[jacobian_entry<Precond, Csr>(61, 173, 173)] -= dqdci; // dwdot[CH3]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(119, 7, 7)] -= dqdci;     // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(128, 160, 160)] += dqdci; // dwdot[CH4]/d[CO]
    J[jacobian_entry<Precond, Csr>(129, 177, 177)] -= dqdci; // dwdot[CH3]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(136, 8, 8)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(145, 161, 161)] +=
      dqdci; // dwdot[CH4]/d[CO2]
    J[jacobian_entry<Precond, Csr>(146, 178, 178)] -=
      dqdci; // dwdot[CH3]/d[CO2]
    dqdci = dcdc_fac - k_r;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(162, 162, 162)] +=
      dqdci; // dwdot[CH4]/d[CH4]
    J[jacobian_entry<Precond, Csr>(163, 179, 179)] -=
      dqdci; // dwdot[CH3]/d[CH4]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(170, 10, 10)] -= dqdci; // dwdot[H]/d[CH3]
    J[jacobian_entry<Precond, Csr>(179, 163, 163)] +=
      dqdci; // dwdot[CH4]/d[CH3]
    J[jacobian_entry<Precond, Csr>(180, 180, 180)] -=
      dqdci; // dwdot[CH3]/d[CH3]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[10];
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = 6 * dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = 1.5 * dcdc_fac;
    dqdc[8] = 2 * dcdc_fac;
    dqdc[9] = 2 * dcdc_fac - k_r;
    dqdc[10] = dcdc_fac + k_f * sc[0];
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 9, 153 + k, 153 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 10, 170 + k, 170 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] += dqdT; // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT

  // reaction 28: CH3 + O2 (+M) <=> CH3O2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture;
  // forward
  phi_f = sc[1] * sc[10];
  k_f = 7812.0 * exp(0.9 * logT);
  dlnkfdT = 0.9 * invT;
  // pressure-fall-off
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (20.59185347620611) +
         (-3.9) * logT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3 * invT;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.6) * exp(-T / 1000.0);
  Fcent2 = 0.6 * exp(-T / 70.0);
  Fcent3 = exp(-1700.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 1000.0 - Fcent2 / 70.0 + Fcent3 * 1700.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[12];
  Kc = refCinv * (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[10])
                          : exp(g_RT[1] + g_RT[10] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[10]) + (h_RT[12]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q;  // O2
  wdot[10] -= q; // CH3
  wdot[12] += q; // CH3O2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[10];
    J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(27, 160, 160)] -= dqdci; // dwdot[CH3]/d[O2]
    J[jacobian_entry<Precond, Csr>(29, 188, 188)] +=
      dqdci; // dwdot[CH3O2]/d[O2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(171, 27, 27)] -= dqdci; // dwdot[O2]/d[CH3]
    J[jacobian_entry<Precond, Csr>(180, 168, 168)] -=
      dqdci; // dwdot[CH3]/d[CH3]
    J[jacobian_entry<Precond, Csr>(182, 194, 194)] +=
      dqdci; // dwdot[CH3O2]/d[CH3]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(205, 29, 29)] -= dqdci; // dwdot[O2]/d[CH3O2]
    J[jacobian_entry<Precond, Csr>(214, 170, 170)] -=
      dqdci; // dwdot[CH3]/d[CH3O2]
    J[jacobian_entry<Precond, Csr>(216, 196, 196)] +=
      dqdci; // dwdot[CH3O2]/d[CH3O2]
  } else if (consP == 1) {
    dqdci = +k_f * sc[10];
    J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(27, 171, 171)] -= dqdci; // dwdot[CH3]/d[O2]
    J[jacobian_entry<Precond, Csr>(29, 200, 200)] +=
      dqdci; // dwdot[CH3O2]/d[O2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(171, 27, 27)] -= dqdci; // dwdot[O2]/d[CH3]
    J[jacobian_entry<Precond, Csr>(180, 180, 180)] -=
      dqdci; // dwdot[CH3]/d[CH3]
    J[jacobian_entry<Precond, Csr>(182, 209, 209)] +=
      dqdci; // dwdot[CH3O2]/d[CH3]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(205, 29, 29)] -= dqdci; // dwdot[O2]/d[CH3O2]
    J[jacobian_entry<Precond, Csr>(214, 182, 182)] -=
      dqdci; // dwdot[CH3]/d[CH3O2]
    J[jacobian_entry<Precond, Csr>(216, 211, 211)] +=
      dqdci; // dwdot[CH3O2]/d[CH3O2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = dcdc_fac + k_f * sc[10];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac + k_f * sc[1];
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac - k_r;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 1, 17 + k, 17 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 10, 170 + k, 170 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 12, 199 + k, 199 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] += dqdT; // dwdot[CH3O2]/dT

  // reaction 44: H + HCO (+M) <=> CH2O (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[0] * sc[15];
  k_f = 1090000.0 * exp(0.48 * logT - (-130.837078709679) * invT);
  dlnkfdT = 0.48 * invT + (-130.837078709679) * invT2;
  // pressure-fall-off
  lnPr =
    lntb0 + (14.029437454173559) + (-3.05) * logT - (847.9249139454204) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -2.57 * invT + (717.087835235741) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.7824) * exp(-T / 271.0);
  Fcent2 = 0.7824 * exp(-T / 2755.0);
  Fcent3 = exp(-6570.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 271.0 - Fcent2 / 2755.0 + Fcent3 * 6570.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[14];
  Kc = refCinv * (kc_fast ? (inv_ge[15] * ge[14] * inv_ge[0])
                          : exp(g_RT[0] - g_RT[14] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[15]) + (h_RT[14]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[0] -= q;  // H
  wdot[14] += q; // CH2O
  wdot[15] -= q; // HCO
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[15];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(14, 214, 214)] += dqdci; // dwdot[CH2O]/d[H]
    J[jacobian_entry<Precond, Csr>(15, 230, 230)] -= dqdci; // dwdot[HCO]/d[H]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(238, 14, 14)] -= dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(252, 227, 227)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(253, 244, 244)] -=
      dqdci; // dwdot[HCO]/d[CH2O]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(255, 15, 15)] -= dqdci; // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(269, 228, 228)] +=
      dqdci; // dwdot[CH2O]/d[HCO]
    J[jacobian_entry<Precond, Csr>(270, 245, 245)] -=
      dqdci; // dwdot[HCO]/d[HCO]
  } else if (consP == 1) {
    dqdci = +k_f * sc[15];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(14, 233, 233)] += dqdci; // dwdot[CH2O]/d[H]
    J[jacobian_entry<Precond, Csr>(15, 250, 250)] -= dqdci; // dwdot[HCO]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(65, 236, 236)] +=
      dqdci; // dwdot[CH2O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(66, 253, 253)] -= dqdci; // dwdot[HCO]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(119, 7, 7)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(133, 240, 240)] +=
      dqdci; // dwdot[CH2O]/d[CO]
    J[jacobian_entry<Precond, Csr>(134, 257, 257)] -= dqdci; // dwdot[HCO]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(136, 8, 8)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(150, 241, 241)] +=
      dqdci; // dwdot[CH2O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(151, 258, 258)] -=
      dqdci; // dwdot[HCO]/d[CO2]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(167, 242, 242)] +=
      dqdci; // dwdot[CH2O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(168, 259, 259)] -=
      dqdci; // dwdot[HCO]/d[CH4]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(238, 14, 14)] -= dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(252, 247, 247)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(253, 264, 264)] -=
      dqdci; // dwdot[HCO]/d[CH2O]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(255, 15, 15)] -= dqdci; // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(269, 248, 248)] +=
      dqdci; // dwdot[CH2O]/d[HCO]
    J[jacobian_entry<Precond, Csr>(270, 265, 265)] -=
      dqdci; // dwdot[HCO]/d[HCO]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[15];
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = 6 * dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = 1.5 * dcdc_fac;
    dqdc[8] = 2 * dcdc_fac;
    dqdc[9] = 2 * dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac - k_r;
    dqdc[15] = dcdc_fac + k_f * sc[0];
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 14, 233 + k, 233 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 15, 250 + k, 250 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT; // dwdot[HCO]/dT

  // reaction 59: CH3O (+M) <=> CH2O + H (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[13];
  k_f = 68000000000000.0 * exp(-(13169.2551916627) * invT);
  dlnkfdT = (13169.2551916627) * invT2;
  // pressure-fall-off
  lnPr =
    lntb0 + (12.522920810341798) + (-3.0) * logT - (-937.4979909082012) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3 * invT + (12231.7572007545) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.9) * exp(-T / 2500.0);
  Fcent2 = 0.9 * exp(-T / 1300.0);
  Fcent3 = 0.;
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 2500.0 - Fcent2 / 1300.0 + Fcent3 * 1e+99 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[0] * sc[14];
  Kc = refC * (kc_fast ? (inv_ge[13] * ge[14] * ge[0])
                       : exp(-g_RT[0] + g_RT[13] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[13]) + (h_RT[0] + h_RT[14]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[0] += q;  // H
  wdot[13] -= q; // CH3O
  wdot[14] += q; // CH2O
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = -k_r * sc[14];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(13, 201, 201)] -= dqdci; // dwdot[CH3O]/d[H]
    J[jacobian_entry<Precond, Csr>(14, 214, 214)] += dqdci; // dwdot[CH2O]/d[H]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(221, 13, 13)] += dqdci; // dwdot[H]/d[CH3O]
    J[jacobian_entry<Precond, Csr>(234, 211, 211)] -=
      dqdci; // dwdot[CH3O]/d[CH3O]
    J[jacobian_entry<Precond, Csr>(235, 226, 226)] +=
      dqdci; // dwdot[CH2O]/d[CH3O]
    dqdci = -k_r * sc[0];
    J[jacobian_entry<Precond, Csr>(238, 14, 14)] += dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(251, 212, 212)] -=
      dqdci; // dwdot[CH3O]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(252, 227, 227)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
  } else if (consP == 1) {
    dqdci = -k_r * sc[14];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(13, 216, 216)] -= dqdci; // dwdot[CH3O]/d[H]
    J[jacobian_entry<Precond, Csr>(14, 233, 233)] += dqdci; // dwdot[CH2O]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] += dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(64, 219, 219)] -=
      dqdci; // dwdot[CH3O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(65, 236, 236)] +=
      dqdci; // dwdot[CH2O]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(119, 7, 7)] += dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(132, 223, 223)] -=
      dqdci; // dwdot[CH3O]/d[CO]
    J[jacobian_entry<Precond, Csr>(133, 240, 240)] +=
      dqdci; // dwdot[CH2O]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(136, 8, 8)] += dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(149, 224, 224)] -=
      dqdci; // dwdot[CH3O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(150, 241, 241)] +=
      dqdci; // dwdot[CH2O]/d[CO2]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] += dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(166, 225, 225)] -=
      dqdci; // dwdot[CH3O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(167, 242, 242)] +=
      dqdci; // dwdot[CH2O]/d[CH4]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(221, 13, 13)] += dqdci; // dwdot[H]/d[CH3O]
    J[jacobian_entry<Precond, Csr>(234, 229, 229)] -=
      dqdci; // dwdot[CH3O]/d[CH3O]
    J[jacobian_entry<Precond, Csr>(235, 246, 246)] +=
      dqdci; // dwdot[CH2O]/d[CH3O]
    dqdci = -k_r * sc[0];
    J[jacobian_entry<Precond, Csr>(238, 14, 14)] += dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(251, 230, 230)] -=
      dqdci; // dwdot[CH3O]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(252, 247, 247)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
  } else {
    dqdc[0] = dcdc_fac - k_r * sc[14];
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = 6 * dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = 1.5 * dcdc_fac;
    dqdc[8] = 2 * dcdc_fac;
    dqdc[9] = 2 * dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac + k_f;
    dqdc[14] = dcdc_fac - k_r * sc[0];
    dqdc[15] = dcdc_fac;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 13, 216 + k, 216 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 14, 233 + k, 233 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] -= dqdT; // dwdot[CH3O]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT

  // reaction 17: CO + O (+M) <=> CO2 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (11) * sc[3] + (0.75) * sc[7] + (2.6) * sc[8];
  // forward
  phi_f = sc[2] * sc[7];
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
  phi_r = sc[8];
  Kc = refCinv * (kc_fast ? (inv_ge[7] * inv_ge[2] * ge[8])
                          : exp(g_RT[2] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[7]) + (h_RT[8]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[2] -= q; // O
  wdot[7] -= q; // CO
  wdot[8] += q; // CO2
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[7];
    J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(41, 119, 119)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(42, 136, 136)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = +k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(121, 41, 41)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(126, 124, 124)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(127, 139, 139)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(138, 42, 42)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(143, 125, 125)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(144, 140, 140)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else if (consP == 1) {
    dqdci = +k_f * sc[7];
    J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(41, 121, 121)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(42, 138, 138)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = 11 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(53, 37, 37)] -= dqdci;   // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(58, 122, 122)] -= dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(59, 139, 139)] += dqdci; // dwdot[CO2]/d[H2O]
    dqdci = 0.75 * dcdc_fac + k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(121, 41, 41)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(126, 126, 126)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(127, 143, 143)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = 2.6 * dcdc_fac - k_r;
    J[jacobian_entry<Precond, Csr>(138, 42, 42)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(143, 127, 127)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(144, 144, 144)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac + k_f * sc[7];
    dqdc[3] = 12 * dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = 1.75 * dcdc_fac + k_f * sc[2];
    dqdc[8] = 3.6 * dcdc_fac - k_r;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 2, 34 + k, 34 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 7, 119 + k, 119 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 8, 136 + k, 136 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] -= dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT; // dwdot[CO2]/dT

  // reaction 0: 2 O + M <=> O2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (11) * sc[3] + (0.9) * sc[7] + (2.8) * sc[8] + sc[9];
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
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci; // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(19, 35, 35)] += -2 * dqdci; // dwdot[O]/d[O2]
    dqdci = +k_f * 2.000000 * sc[2];
    J[jacobian_entry<Precond, Csr>(35, 19, 19)] += dqdci;      // dwdot[O2]/d[O]
    J[jacobian_entry<Precond, Csr>(36, 36, 36)] += -2 * dqdci; // dwdot[O]/d[O]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(52, 20, 20)] += dqdci; // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(53, 37, 37)] +=
      -2 * dqdci; // dwdot[O]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[jacobian_entry<Precond, Csr>(120, 24, 24)] += dqdci; // dwdot[O2]/d[CO]
    J[jacobian_entry<Precond, Csr>(121, 41, 41)] +=
      -2 * dqdci; // dwdot[O]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[jacobian_entry<Precond, Csr>(137, 25, 25)] += dqdci; // dwdot[O2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(138, 42, 42)] +=
      -2 * dqdci; // dwdot[O]/d[CO2]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(154, 26, 26)] += dqdci; // dwdot[O2]/d[CH4]
    J[jacobian_entry<Precond, Csr>(155, 43, 43)] +=
      -2 * dqdci; // dwdot[O]/d[CH4]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = q_nocor - k_r;
    dqdc[2] = q_nocor + k_f * 2.000000 * sc[2];
    dqdc[3] = 12 * q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = 1.9 * q_nocor;
    dqdc[8] = 3.8 * q_nocor;
    dqdc[9] = 2 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 1, 17 + k, 17 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 2, 34 + k, 34 + k)] +=
        -2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;      // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] += -2 * dqdT; // dwdot[O]/dT

  // reaction 2: H + OH + M <=> H2O + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (2.65) * sc[3] + sc[9];
  // forward
  phi_f = sc[0] * sc[4];
  k_f = 35000000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[3];
  Kc = refCinv * (kc_fast ? (inv_ge[4] * inv_ge[0] * ge[3])
                          : exp(g_RT[0] - g_RT[3] + g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[4]) + (h_RT[3]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[3] += q; // H2O
  wdot[4] -= q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[4];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(3, 51, 51)] += dqdci; // dwdot[H2O]/d[H]
    J[jacobian_entry<Precond, Csr>(4, 68, 68)] -= dqdci; // dwdot[OH]/d[H]
    dqdci = 2.65 * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci; // dwdot[H2O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci; // dwdot[OH]/d[H2O]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(68, 4, 4)] -= dqdci;   // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
    J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci; // dwdot[OH]/d[OH]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] -= dqdci;   // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(156, 60, 60)] += dqdci; // dwdot[H2O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(157, 77, 77)] -= dqdci; // dwdot[OH]/d[CH4]
  } else {
    dqdc[0] = q_nocor + k_f * sc[4];
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = 3.65 * q_nocor - k_r;
    dqdc[4] = q_nocor + k_f * sc[0];
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = 2 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 3, 51 + k, 51 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 4, 68 + k, 68 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT; // dwdot[OH]/dT

  // reaction 4: H + O + M <=> OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (11) * sc[3] + (0.5) * sc[7] + sc[8] + sc[9];
  // forward
  phi_f = sc[0] * sc[2];
  k_f = 4714000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[4];
  Kc = refCinv * (kc_fast ? (ge[4] * inv_ge[0] * inv_ge[2])
                          : exp(g_RT[0] + g_RT[2] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[2]) + (h_RT[4]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[2] -= q; // O
  wdot[4] += q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(2, 34, 34)] -= dqdci; // dwdot[O]/d[H]
    J[jacobian_entry<Precond, Csr>(4, 68, 68)] += dqdci; // dwdot[OH]/d[H]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(34, 2, 2)] -= dqdci;   // dwdot[H]/d[O]
    J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci; // dwdot[OH]/d[O]
    dqdci = 11 * q_nocor;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(53, 37, 37)] -= dqdci; // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(55, 71, 71)] += dqdci; // dwdot[OH]/d[H2O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(68, 4, 4)] -= dqdci;   // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci; // dwdot[O]/d[OH]
    J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci; // dwdot[OH]/d[OH]
    dqdci = 0.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(119, 7, 7)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(121, 41, 41)] -= dqdci; // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(123, 75, 75)] += dqdci; // dwdot[OH]/d[CO]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(136, 8, 8)] -= dqdci;   // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(138, 42, 42)] -= dqdci; // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(140, 76, 76)] += dqdci; // dwdot[OH]/d[CO2]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] -= dqdci;   // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(155, 43, 43)] -= dqdci; // dwdot[O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(157, 77, 77)] += dqdci; // dwdot[OH]/d[CH4]
  } else {
    dqdc[0] = q_nocor + k_f * sc[2];
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor + k_f * sc[0];
    dqdc[3] = 12 * q_nocor;
    dqdc[4] = q_nocor - k_r;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = 1.5 * q_nocor;
    dqdc[8] = 2 * q_nocor;
    dqdc[9] = 2 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 2, 34 + k, 34 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 4, 68 + k, 68 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT; // dwdot[OH]/dT

  // reaction 51: HCO + M <=> CO + H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[15];
  k_f = 570000.0 * exp(0.66 * logT - (7482.87446312665) * invT);
  dlnkfdT = 0.66 * invT + (7482.87446312665) * invT2;
  // reverse
  phi_r = sc[0] * sc[7];
  Kc = refC * (kc_fast ? (inv_ge[15] * ge[7] * ge[0])
                       : exp(-g_RT[0] - g_RT[7] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[15]) + (h_RT[0] + h_RT[7]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H
  wdot[7] += q;  // CO
  wdot[15] -= q; // HCO
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[7];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(7, 119, 119)] += dqdci;  // dwdot[CO]/d[H]
    J[jacobian_entry<Precond, Csr>(15, 250, 250)] -= dqdci; // dwdot[HCO]/d[H]
    dqdci = 5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(51, 3, 3)] += dqdci;     // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(58, 122, 122)] += dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(66, 253, 253)] -= dqdci; // dwdot[HCO]/d[H2O]
    dqdci = 0.5 * q_nocor - k_r * sc[0];
    J[jacobian_entry<Precond, Csr>(119, 7, 7)] += dqdci;     // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(126, 126, 126)] += dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(134, 257, 257)] -= dqdci; // dwdot[HCO]/d[CO]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(136, 8, 8)] += dqdci;     // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(143, 127, 127)] += dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(151, 258, 258)] -=
      dqdci; // dwdot[HCO]/d[CO2]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(153, 9, 9)] += dqdci;     // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(160, 128, 128)] += dqdci; // dwdot[CO]/d[CH4]
    J[jacobian_entry<Precond, Csr>(168, 259, 259)] -=
      dqdci; // dwdot[HCO]/d[CH4]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(255, 15, 15)] += dqdci;   // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(262, 134, 134)] += dqdci; // dwdot[CO]/d[HCO]
    J[jacobian_entry<Precond, Csr>(270, 265, 265)] -=
      dqdci; // dwdot[HCO]/d[HCO]
  } else {
    dqdc[0] = q_nocor - k_r * sc[7];
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = 6 * q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = 1.5 * q_nocor - k_r * sc[0];
    dqdc[8] = 2 * q_nocor;
    dqdc[9] = 2 * q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor + k_f;
    for (int k = 0; k < 16; k++) {
      J[jacobian_entry<Precond, Csr>(17 * k + 0, 0 + k, 0 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 7, 119 + k, 117 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(17 * k + 15, 250 + k, 230 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] += dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT; // dwdot[HCO]/dT

  // reaction 1: H + O2 <=> O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[1];
  k_f = 104000000.0 * exp(-(7692.21378906213) * invT);
  dlnkfdT = (7692.21378906213) * invT2;
  // reverse
  phi_r = sc[2] * sc[4];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[1] * inv_ge[0] * ge[2])
             : exp(g_RT[0] + g_RT[1] - g_RT[2] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[1]) + (h_RT[2] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[1] -= q; // O2
  wdot[2] += q; // O
  wdot[4] += q; // OH
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(1, 17, 17)] -= dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(2, 34, 34)] += dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(17, 1, 1)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 35, 35)] += dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 69, 69)] += dqdci; // dwdot[OH]/d[O2]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(34, 2, 2)] -= dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(35, 19, 19)] -= dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] += dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] -= dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(69, 21, 21)] -= dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] += dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] += dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT; // dwdot[OH]/dT

  // reaction 3: H2O + O <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[3];
  k_f = 67.0 * exp(1.704 * logT - (7541.6505046393) * invT);
  dlnkfdT = 1.704 * invT + (7541.6505046393) * invT2;
  // reverse
  phi_r = (sc[4] * sc[4]);
  Kc =
    (kc_fast ? (ge[4] * ge[4] * inv_ge[2] * inv_ge[3])
             : exp(g_RT[2] + g_RT[3] - 2.000000 * g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[3]) + (2.000000 * h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;     // O
  wdot[3] -= q;     // H2O
  wdot[4] += 2 * q; // OH
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;     // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(37, 53, 53)] -= dqdci;     // dwdot[H2O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += 2 * dqdci; // dwdot[OH]/d[O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(53, 37, 37)] -= dqdci;     // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] -= dqdci;     // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] += 2 * dqdci; // dwdot[OH]/d[H2O]
  dqdci = -k_r * 2.000000 * sc[4];
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci;     // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] -= dqdci;     // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;     // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] -= dqdT;     // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += 2 * dqdT; // dwdot[OH]/dT

  // reaction 6: H + H2O2 <=> H2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[5];
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  dlnkfdT = (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[3] * sc[4];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[5] * inv_ge[0] * ge[3])
             : exp(g_RT[0] - g_RT[3] - g_RT[4] + g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[5]) + (h_RT[3] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H
  wdot[3] += q; // H2O
  wdot[4] += q; // OH
  wdot[5] -= q; // H2O2
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(3, 51, 51)] += dqdci; // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] += dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(5, 85, 85)] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(51, 3, 3)] -= dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] += dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 88, 88)] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] -= dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci; // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(73, 89, 89)] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(85, 5, 5)] -= dqdci;    // dwdot[H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(88, 56, 56)] += dqdci;  // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(89, 73, 73)] += dqdci;  // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci;  // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT;  // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;  // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] -= dqdT; // dwdot[H2O2]/dT

  // reaction 7: H2O2 + O <=> HO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[5];
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  dlnkfdT = 2 * invT + (1997.7815479901) * invT2;
  // reverse
  phi_r = sc[4] * sc[6];
  Kc =
    (kc_fast ? (ge[4] * ge[6] * inv_ge[5] * inv_ge[2])
             : exp(g_RT[2] - g_RT[4] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[5]) + (h_RT[4] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q; // O
  wdot[4] += q; // OH
  wdot[5] -= q; // H2O2
  wdot[6] += q; // HO2
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(39, 87, 87)] -= dqdci;   // dwdot[H2O2]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 104, 102)] += dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(73, 89, 89)] -= dqdci;   // dwdot[H2O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] += dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(87, 39, 39)] -= dqdci;   // dwdot[O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(89, 73, 73)] += dqdci;   // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] += dqdci; // dwdot[HO2]/d[H2O2]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(104, 40, 40)] -= dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] -= dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] -= dqdT;   // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT;  // dwdot[HO2]/dT

  // reaction 8: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[5];
  k_f = 1740000.0 * exp(-(160.023811652608) * invT);
  dlnkfdT = (160.023811652608) * invT2;
  // reverse
  phi_r = sc[3] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[5] * ge[3])
             : exp(-g_RT[3] + g_RT[4] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[5]) + (h_RT[3] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q; // H2O
  wdot[4] -= q; // OH
  wdot[5] -= q; // H2O2
  wdot[6] += q; // HO2
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 88, 88)] -= dqdci;   // dwdot[H2O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 105, 103)] += dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(73, 89, 89)] -= dqdci;   // dwdot[H2O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] += dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(88, 56, 56)] += dqdci;   // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(89, 73, 73)] -= dqdci;   // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] += dqdci; // dwdot[HO2]/d[H2O2]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(105, 57, 57)] += dqdci;   // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] -= dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] -= dqdT;   // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT;  // dwdot[HO2]/dT

  // reaction 9: H2O2 + OH <=> H2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[5];
  k_f = 75900000.0 * exp(-(3657.90278900253) * invT);
  dlnkfdT = (3657.90278900253) * invT2;
  // reverse
  phi_r = sc[3] * sc[6];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[5] * ge[3])
             : exp(-g_RT[3] + g_RT[4] + g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[5]) + (h_RT[3] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q; // H2O
  wdot[4] -= q; // OH
  wdot[5] -= q; // H2O2
  wdot[6] += q; // HO2
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(56, 88, 88)] -= dqdci;   // dwdot[H2O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 105, 103)] += dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(73, 89, 89)] -= dqdci;   // dwdot[H2O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] += dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(88, 56, 56)] += dqdci;   // dwdot[H2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(89, 73, 73)] -= dqdci;   // dwdot[OH]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] += dqdci; // dwdot[HO2]/d[H2O2]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(105, 57, 57)] += dqdci;   // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] -= dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] -= dqdT;   // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT;  // dwdot[HO2]/dT

  // reaction 10: H + HO2 <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[6];
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  dlnkfdT = (148.449762382136) * invT2;
  // reverse
  phi_r = (sc[4] * sc[4]);
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * ge[4] * inv_ge[0])
             : exp(g_RT[0] - 2.000000 * g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[6]) + (2.000000 * h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;     // H
  wdot[4] += 2 * q; // OH
  wdot[6] -= q;     // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;       // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] += 2 * dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(6, 102, 100)] -= dqdci;   // dwdot[HO2]/d[H]
  dqdci = -k_r * 2.000000 * sc[4];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] -= dqdci;       // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] -= dqdci;   // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(102, 6, 6)] -= dqdci;       // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci;  // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT;     // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;   // dwdot[HO2]/dT

  // reaction 11: HO2 + O <=> O2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[6];
  k_f = 32500000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[4];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * ge[1] * inv_ge[2])
             : exp(-g_RT[1] + g_RT[2] - g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[6]) + (h_RT[1] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[2] -= q; // O
  wdot[4] += q; // OH
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 35, 35)] -= dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 69, 69)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(35, 19, 19)] += dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 104, 102)] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(69, 21, 21)] += dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(104, 40, 40)] -= dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 12: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[6];
  k_f = 7000000.0 * exp(-(-549.998821332811) * invT);
  dlnkfdT = (-549.998821332811) * invT2;
  // reverse
  phi_r = sc[1] * sc[3];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[1] * inv_ge[6] * ge[3])
             : exp(-g_RT[1] - g_RT[3] + g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[6]) + (h_RT[1] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[3] += q; // H2O
  wdot[4] -= q; // OH
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(20, 52, 52)] += dqdci;   // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 69, 69)] -= dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(52, 20, 20)] += dqdci;   // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 105, 103)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(69, 21, 21)] += dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(105, 57, 57)] += dqdci;   // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 13: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[6];
  k_f = 450000000.0 * exp(-(5499.98821332811) * invT);
  dlnkfdT = (5499.98821332811) * invT2;
  // reverse
  phi_r = sc[1] * sc[3];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[1] * inv_ge[6] * ge[3])
             : exp(-g_RT[1] - g_RT[3] + g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[6]) + (h_RT[1] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q; // O2
  wdot[3] += q; // H2O
  wdot[4] -= q; // OH
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(20, 52, 52)] += dqdci;   // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 69, 69)] -= dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(52, 20, 20)] += dqdci;   // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(57, 105, 103)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(69, 21, 21)] += dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(105, 57, 57)] += dqdci;   // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 14: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 100000000.0 * exp(-(5555.98799267445) * invT);
  dlnkfdT = (5555.98799267445) * invT2;
  // reverse
  phi_r = sc[1] * sc[5];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[6] * ge[5])
             : exp(-g_RT[1] - g_RT[5] + 2.000000 * g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[1] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;     // O2
  wdot[5] += q;     // H2O2
  wdot[6] -= 2 * q; // HO2
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(22, 86, 86)] += dqdci; // dwdot[H2O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] +=
    -2 * dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(86, 22, 22)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] +=
    -2 * dqdci; // dwdot[HO2]/d[H2O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] += dqdci; // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] +=
    -2 * dqdci;                                          // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] += dqdT; // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += -2 * dqdT; // dwdot[HO2]/dT

  // reaction 15: 2 HO2 <=> H2O2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[6] * sc[6]);
  k_f = 190000.0 * exp(-(-708.998480590842) * invT);
  dlnkfdT = (-708.998480590842) * invT2;
  // reverse
  phi_r = sc[1] * sc[5];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[6] * ge[5])
             : exp(-g_RT[1] - g_RT[5] + 2.000000 * g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[6]) + (h_RT[1] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;     // O2
  wdot[5] += q;     // H2O2
  wdot[6] -= 2 * q; // HO2
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(22, 86, 86)] += dqdci; // dwdot[H2O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] +=
    -2 * dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(86, 22, 22)] += dqdci; // dwdot[O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] +=
    -2 * dqdci; // dwdot[HO2]/d[H2O2]
  dqdci = +k_f * 2.000000 * sc[6];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci; // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] += dqdci; // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] +=
    -2 * dqdci;                                          // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;  // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] += dqdT; // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += -2 * dqdT; // dwdot[HO2]/dT

  // reaction 18: CO + OH <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[7];
  k_f = 0.07015 * exp(2.053 * logT - (-178.995188065511) * invT);
  dlnkfdT = 2.053 * invT + (-178.995188065511) * invT2;
  // reverse
  phi_r = sc[0] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[7] * ge[8] * ge[0])
             : exp(-g_RT[0] + g_RT[4] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[7]) + (h_RT[0] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[4] -= q; // OH
  wdot[7] -= q; // CO
  wdot[8] += q; // CO2
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;     // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(7, 119, 117)] -= dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(8, 136, 134)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] += dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 123, 121)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 140, 137)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(119, 7, 7)] += dqdci;     // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(123, 75, 75)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(127, 143, 139)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(136, 8, 8)] += dqdci;     // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(140, 76, 76)] -= dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(143, 127, 125)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(144, 144, 140)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT;  // dwdot[CO2]/dT

  // reaction 19: CO + OH <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[7];
  k_f = 5757000.0 * exp(-0.664 * logT - (166.96824121489) * invT);
  dlnkfdT = -0.664 * invT + (166.96824121489) * invT2;
  // reverse
  phi_r = sc[0] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[7] * ge[8] * ge[0])
             : exp(-g_RT[0] + g_RT[4] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[7]) + (h_RT[0] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H
  wdot[4] -= q; // OH
  wdot[7] -= q; // CO
  wdot[8] += q; // CO2
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;     // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(7, 119, 117)] -= dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(8, 136, 134)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] += dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 123, 121)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 140, 137)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(119, 7, 7)] += dqdci;     // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(123, 75, 75)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(127, 143, 139)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(136, 8, 8)] += dqdci;     // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(140, 76, 76)] -= dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(143, 127, 125)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(144, 144, 140)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT;  // dwdot[CO2]/dT

  // reaction 20: CO + HO2 <=> CO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[7];
  k_f = 0.157 * exp(2.18 * logT - (9027.75843096786) * invT);
  dlnkfdT = 2.18 * invT + (9027.75843096786) * invT2;
  // reverse
  phi_r = sc[4] * sc[8];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * inv_ge[7] * ge[8])
             : exp(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[7]) + (h_RT[4] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] += q; // OH
  wdot[6] -= q; // HO2
  wdot[7] -= q; // CO
  wdot[8] += q; // CO2
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] -= dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 123, 121)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 140, 137)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(109, 125, 123)] -= dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(110, 142, 138)] += dqdci; // dwdot[CO2]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(123, 75, 75)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(125, 109, 107)] -= dqdci; // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(127, 143, 139)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(140, 76, 76)] += dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(142, 110, 108)] -= dqdci; // dwdot[HO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(143, 127, 125)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(144, 144, 140)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT;  // dwdot[CO2]/dT

  // reaction 21: CO + O2 <=> CO2 + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[7];
  k_f = 1119000.0 * exp(-(24003.5717478911) * invT);
  dlnkfdT = (24003.5717478911) * invT2;
  // reverse
  phi_r = sc[2] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[1] * inv_ge[7] * ge[8] * ge[2])
             : exp(g_RT[1] - g_RT[2] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[7]) + (h_RT[2] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // O2
  wdot[2] += q; // O
  wdot[7] -= q; // CO
  wdot[8] += q; // CO2
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 35, 35)] += dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(24, 120, 118)] -= dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(25, 137, 135)] += dqdci; // dwdot[CO2]/d[O2]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(35, 19, 19)] -= dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(41, 121, 119)] -= dqdci; // dwdot[CO]/d[O]
  J[jacobian_entry<Precond, Csr>(42, 138, 136)] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(120, 24, 24)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(121, 41, 41)] += dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(127, 143, 139)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(137, 25, 25)] -= dqdci;   // dwdot[O2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(138, 42, 42)] += dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(143, 127, 125)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(144, 144, 140)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT;  // dwdot[CO2]/dT

  // reaction 23: CH4 + O <=> CH3 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[9];
  k_f = 1020.0 * exp(1.5 * logT - (4327.68798808939) * invT);
  dlnkfdT = 1.5 * invT + (4327.68798808939) * invT2;
  // reverse
  phi_r = sc[4] * sc[10];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[9] * inv_ge[2] * ge[10])
             : exp(g_RT[2] - g_RT[4] + g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[9]) + (h_RT[4] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[9] -= q;  // CH4
  wdot[10] += q; // CH3
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(43, 155, 145)] -= dqdci; // dwdot[CH4]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 172, 161)] += dqdci; // dwdot[CH3]/d[O]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 157, 147)] -= dqdci; // dwdot[CH4]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 174, 163)] += dqdci; // dwdot[CH3]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(155, 43, 43)] -= dqdci;   // dwdot[O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(157, 77, 77)] += dqdci;   // dwdot[OH]/d[CH4]
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] += dqdci; // dwdot[CH3]/d[CH4]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(172, 44, 44)] -= dqdci;   // dwdot[O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(174, 78, 78)] += dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] -= dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] -= dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] += dqdT;  // dwdot[CH3]/dT

  // reaction 24: CH4 + OH <=> CH3 + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[9];
  k_f = 0.0583 * exp(2.6 * logT - (1102.0507783623) * invT);
  dlnkfdT = 2.6 * invT + (1102.0507783623) * invT2;
  // reverse
  phi_r = sc[3] * sc[10];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[10] * ge[3] * inv_ge[9])
             : exp(-g_RT[3] + g_RT[4] + g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[9]) + (h_RT[3] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q;  // H2O
  wdot[4] -= q;  // OH
  wdot[9] -= q;  // CH4
  wdot[10] += q; // CH3
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(60, 156, 146)] -= dqdci; // dwdot[CH4]/d[H2O]
  J[jacobian_entry<Precond, Csr>(61, 173, 162)] += dqdci; // dwdot[CH3]/d[H2O]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 157, 147)] -= dqdci; // dwdot[CH4]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 174, 163)] += dqdci; // dwdot[CH3]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(156, 60, 60)] += dqdci;   // dwdot[H2O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(157, 77, 77)] -= dqdci;   // dwdot[OH]/d[CH4]
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] += dqdci; // dwdot[CH3]/d[CH4]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(173, 61, 61)] += dqdci;   // dwdot[H2O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(174, 78, 78)] -= dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] -= dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] -= dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] += dqdT;  // dwdot[CH3]/dT

  // reaction 25: CH4 + HO2 <=> CH3 + H2O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[9];
  k_f = 1.13e-05 * exp(3.74 * logT - (10572.6423988091) * invT);
  dlnkfdT = 3.74 * invT + (10572.6423988091) * invT2;
  // reverse
  phi_r = sc[5] * sc[10];
  Kc =
    (kc_fast ? (inv_ge[6] * ge[10] * ge[5] * inv_ge[9])
             : exp(-g_RT[5] + g_RT[6] + g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[9]) + (h_RT[5] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;  // H2O2
  wdot[6] -= q;  // HO2
  wdot[9] -= q;  // CH4
  wdot[10] += q; // CH3
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(94, 158, 148)] -= dqdci; // dwdot[CH4]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(95, 175, 164)] += dqdci; // dwdot[CH3]/d[H2O2]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] += dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 159, 149)] -= dqdci; // dwdot[CH4]/d[HO2]
  J[jacobian_entry<Precond, Csr>(112, 176, 165)] += dqdci; // dwdot[CH3]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(158, 94, 92)] += dqdci;   // dwdot[H2O2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(159, 111, 109)] -= dqdci; // dwdot[HO2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] += dqdci; // dwdot[CH3]/d[CH4]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(175, 95, 93)] += dqdci;   // dwdot[H2O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(176, 112, 110)] -= dqdci; // dwdot[HO2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] -= dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] += dqdT;   // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] -= dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] += dqdT;  // dwdot[CH3]/dT

  // reaction 26: CH3O2 + CH4 <=> CH3 + CH3O2H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[9] * sc[12];
  k_f = 9.6e-07 * exp(3.77 * logT - (8962.33989161302) * invT);
  dlnkfdT = 3.77 * invT + (8962.33989161302) * invT2;
  // reverse
  phi_r = sc[10] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[12] * ge[11] * inv_ge[9] * ge[10])
             : exp(g_RT[9] - g_RT[10] - g_RT[11] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[9] + h_RT[12]) + (h_RT[10] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[9] -= q;  // CH4
  wdot[10] += q; // CH3
  wdot[11] += q; // CH3O2H
  wdot[12] -= q; // CH3O2
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] += dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(164, 191, 179)] +=
    dqdci; // dwdot[CH3O2H]/d[CH4]
  J[jacobian_entry<Precond, Csr>(165, 208, 193)] -=
    dqdci; // dwdot[CH3O2]/d[CH4]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] -= dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(181, 192, 180)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(182, 209, 194)] -=
    dqdci; // dwdot[CH3O2]/d[CH3]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(196, 164, 153)] -=
    dqdci; // dwdot[CH4]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(197, 181, 169)] +=
    dqdci; // dwdot[CH3]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(198, 193, 181)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(199, 210, 195)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2H]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(213, 165, 154)] -=
    dqdci; // dwdot[CH4]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(214, 182, 170)] +=
    dqdci; // dwdot[CH3]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(215, 194, 182)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] -= dqdT; // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] += dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(283, 198, 186)] += dqdT; // dwdot[CH3O2H]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT; // dwdot[CH3O2]/dT

  // reaction 27: CH3 + HO2 <=> CH4 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[10];
  k_f = 0.116 * exp(2.23 * logT - (-1520.72943023327) * invT);
  dlnkfdT = 2.23 * invT + (-1520.72943023327) * invT2;
  // reverse
  phi_r = sc[1] * sc[9];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[10] * ge[9])
             : exp(-g_RT[1] + g_RT[6] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[10]) + (h_RT[1] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // O2
  wdot[6] -= q;  // HO2
  wdot[9] += q;  // CH4
  wdot[10] -= q; // CH3
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] -= dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(26, 154, 144)] += dqdci; // dwdot[CH4]/d[O2]
  J[jacobian_entry<Precond, Csr>(27, 171, 160)] -= dqdci; // dwdot[CH3]/d[O2]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 159, 149)] += dqdci; // dwdot[CH4]/d[HO2]
  J[jacobian_entry<Precond, Csr>(112, 176, 165)] -= dqdci; // dwdot[CH3]/d[HO2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(154, 26, 26)] += dqdci;   // dwdot[O2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(159, 111, 109)] -= dqdci; // dwdot[HO2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] -= dqdci; // dwdot[CH3]/d[CH4]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(171, 27, 27)] += dqdci;   // dwdot[O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(176, 112, 110)] -= dqdci; // dwdot[HO2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] += dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] += dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT;  // dwdot[CH3]/dT

  // reaction 29: CH3 + O2 <=> CH3O + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[10];
  k_f = 7546000.0 * exp(-(14251.177188685) * invT);
  dlnkfdT = (14251.177188685) * invT2;
  // reverse
  phi_r = sc[2] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[13] * inv_ge[10] * ge[2])
             : exp(g_RT[1] - g_RT[2] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[10]) + (h_RT[2] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // O2
  wdot[2] += q;  // O
  wdot[10] -= q; // CH3
  wdot[13] += q; // CH3O
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 35, 35)] += dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(27, 171, 160)] -= dqdci; // dwdot[CH3]/d[O2]
  J[jacobian_entry<Precond, Csr>(30, 217, 202)] += dqdci; // dwdot[CH3O]/d[O2]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(35, 19, 19)] -= dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 172, 161)] -= dqdci; // dwdot[CH3]/d[O]
  J[jacobian_entry<Precond, Csr>(47, 218, 203)] += dqdci; // dwdot[CH3O]/d[O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(171, 27, 27)] -= dqdci;   // dwdot[O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 44, 44)] += dqdci;   // dwdot[O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(183, 226, 208)] += dqdci; // dwdot[CH3O]/d[CH3]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(222, 30, 30)] -= dqdci;   // dwdot[O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(223, 47, 47)] += dqdci;   // dwdot[O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(231, 183, 171)] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    dqdci;                                                // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] += dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += dqdT; // dwdot[CH3O]/dT

  // reaction 30: CH3 + O2 <=> CH2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[10];
  k_f = 2.641e-06 * exp(3.283 * logT - (4078.5943190075) * invT);
  dlnkfdT = 3.283 * invT + (4078.5943190075) * invT2;
  // reverse
  phi_r = sc[4] * sc[14];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[1] * inv_ge[10] * ge[14])
             : exp(g_RT[1] - g_RT[4] + g_RT[10] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[10]) + (h_RT[4] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // O2
  wdot[4] += q;  // OH
  wdot[10] -= q; // CH3
  wdot[14] += q; // CH2O
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(21, 69, 69)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(27, 171, 160)] -= dqdci; // dwdot[CH3]/d[O2]
  J[jacobian_entry<Precond, Csr>(31, 234, 215)] += dqdci; // dwdot[CH2O]/d[O2]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(69, 21, 21)] -= dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 174, 163)] -= dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(82, 237, 218)] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(171, 27, 27)] -= dqdci;   // dwdot[O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(174, 78, 78)] += dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(184, 243, 223)] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(239, 31, 31)] -= dqdci;   // dwdot[O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(242, 82, 82)] += dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(248, 184, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT

  // reaction 31: CH3 + O <=> CH2O + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[10];
  k_f = 55400000.0 * exp(0.05 * logT - (-68.4378565558322) * invT);
  dlnkfdT = 0.05 * invT + (-68.4378565558322) * invT2;
  // reverse
  phi_r = sc[0] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[10] * ge[0] * ge[14] * inv_ge[2])
             : exp(-g_RT[0] + g_RT[2] + g_RT[10] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[10]) + (h_RT[0] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H
  wdot[2] -= q;  // O
  wdot[10] -= q; // CH3
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(2, 34, 34)] -= dqdci;    // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(10, 170, 159)] -= dqdci; // dwdot[CH3]/d[H]
  J[jacobian_entry<Precond, Csr>(14, 233, 214)] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(34, 2, 2)] += dqdci;     // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 172, 161)] -= dqdci; // dwdot[CH3]/d[O]
  J[jacobian_entry<Precond, Csr>(48, 235, 216)] += dqdci; // dwdot[CH2O]/d[O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(170, 10, 10)] += dqdci;   // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 44, 44)] -= dqdci;   // dwdot[O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(184, 243, 223)] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(238, 14, 14)] += dqdci;   // dwdot[H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(240, 48, 48)] -= dqdci;   // dwdot[O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(248, 184, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT

  // reaction 32: CH3 + OH <=> CH3O + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[10];
  k_f = 52420.0 * exp(0.551 * logT - (6577.07930282887) * invT);
  dlnkfdT = 0.551 * invT + (6577.07930282887) * invT2;
  // reverse
  phi_r = sc[0] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[13] * inv_ge[10] * ge[0])
             : exp(-g_RT[0] + g_RT[4] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[10]) + (h_RT[0] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H
  wdot[4] -= q;  // OH
  wdot[10] -= q; // CH3
  wdot[13] += q; // CH3O
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] -= dqdci;    // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(10, 170, 159)] -= dqdci; // dwdot[CH3]/d[H]
  J[jacobian_entry<Precond, Csr>(13, 216, 201)] += dqdci; // dwdot[CH3O]/d[H]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] += dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 174, 163)] -= dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 220, 204)] += dqdci; // dwdot[CH3O]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(170, 10, 10)] += dqdci;   // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(174, 78, 78)] -= dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(183, 226, 208)] += dqdci; // dwdot[CH3O]/d[CH3]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(221, 13, 13)] += dqdci;   // dwdot[H]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(225, 81, 81)] -= dqdci;   // dwdot[OH]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(231, 183, 171)] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    dqdci;                                                // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += dqdT; // dwdot[CH3O]/dT

  // reaction 33: CH3 + HO2 <=> CH3O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[10];
  k_f = 1000000.0 * exp(0.269 * logT - (-345.963429280401) * invT);
  dlnkfdT = 0.269 * invT + (-345.963429280401) * invT2;
  // reverse
  phi_r = sc[4] * sc[13];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * ge[13] * inv_ge[10])
             : exp(-g_RT[4] + g_RT[6] + g_RT[10] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[10]) + (h_RT[4] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] += q;  // OH
  wdot[6] -= q;  // HO2
  wdot[10] -= q; // CH3
  wdot[13] += q; // CH3O
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 106, 104)] -= dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 174, 163)] -= dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 220, 204)] += dqdci; // dwdot[CH3O]/d[OH]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(112, 176, 165)] -= dqdci; // dwdot[CH3]/d[HO2]
  J[jacobian_entry<Precond, Csr>(115, 222, 206)] += dqdci; // dwdot[CH3O]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(174, 78, 78)] += dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(176, 112, 110)] -= dqdci; // dwdot[HO2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(183, 226, 208)] += dqdci; // dwdot[CH3O]/d[CH3]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(225, 81, 81)] += dqdci;   // dwdot[OH]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(227, 115, 113)] -= dqdci; // dwdot[HO2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(231, 183, 171)] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    dqdci;                                                // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += dqdT; // dwdot[CH3O]/dT

  // reaction 34: CH3O2 + O <=> CH3O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[12];
  k_f = 36000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[13];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[12] * ge[13] * inv_ge[2])
             : exp(-g_RT[1] + g_RT[2] + g_RT[12] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[12]) + (h_RT[1] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // O2
  wdot[2] -= q;  // O
  wdot[12] -= q; // CH3O2
  wdot[13] += q; // CH3O
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(19, 35, 35)] -= dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(29, 200, 188)] -= dqdci; // dwdot[CH3O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(30, 217, 202)] += dqdci; // dwdot[CH3O]/d[O2]
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(35, 19, 19)] += dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(46, 201, 189)] -= dqdci; // dwdot[CH3O2]/d[O]
  J[jacobian_entry<Precond, Csr>(47, 218, 203)] += dqdci; // dwdot[CH3O]/d[O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(205, 29, 29)] += dqdci; // dwdot[O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(206, 46, 46)] -= dqdci; // dwdot[O]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(217, 228, 210)] +=
    dqdci; // dwdot[CH3O]/d[CH3O2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(222, 30, 30)] += dqdci; // dwdot[O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(223, 47, 47)] -= dqdci; // dwdot[O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(233, 212, 197)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    dqdci;                                                // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT; // dwdot[CH3O2]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += dqdT; // dwdot[CH3O]/dT

  // reaction 35: CH3O2 + H <=> CH3O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[12];
  k_f = 96000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[4] * sc[13];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[12] * ge[13] * inv_ge[0])
             : exp(g_RT[0] - g_RT[4] + g_RT[12] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[12]) + (h_RT[4] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;  // H
  wdot[4] += q;  // OH
  wdot[12] -= q; // CH3O2
  wdot[13] += q; // CH3O
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(4, 68, 68)] += dqdci;    // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(12, 199, 187)] -= dqdci; // dwdot[CH3O2]/d[H]
  J[jacobian_entry<Precond, Csr>(13, 216, 201)] += dqdci; // dwdot[CH3O]/d[H]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(68, 4, 4)] -= dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(80, 203, 190)] -= dqdci; // dwdot[CH3O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 220, 204)] += dqdci; // dwdot[CH3O]/d[OH]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(204, 12, 12)] -= dqdci; // dwdot[H]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(208, 80, 80)] += dqdci; // dwdot[OH]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(217, 228, 210)] +=
    dqdci; // dwdot[CH3O]/d[CH3O2]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(221, 13, 13)] -= dqdci; // dwdot[H]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(225, 81, 81)] += dqdci; // dwdot[OH]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(233, 212, 197)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    dqdci;                                                // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT; // dwdot[CH3O2]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += dqdT; // dwdot[CH3O]/dT

  // reaction 36: CH3O2 + HO2 <=> CH3O2H + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[12];
  k_f = 247000.0 * exp(-(-790.054667593062) * invT);
  dlnkfdT = (-790.054667593062) * invT2;
  // reverse
  phi_r = sc[1] * sc[11];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[12] * ge[11])
             : exp(-g_RT[1] + g_RT[6] - g_RT[11] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[12]) + (h_RT[1] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // O2
  wdot[6] -= q;  // HO2
  wdot[11] += q; // CH3O2H
  wdot[12] -= q; // CH3O2
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] -= dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(28, 187, 175)] += dqdci; // dwdot[CH3O2H]/d[O2]
  J[jacobian_entry<Precond, Csr>(29, 200, 188)] -= dqdci; // dwdot[CH3O2]/d[O2]
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(113, 190, 178)] +=
    dqdci; // dwdot[CH3O2H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 205, 192)] -=
    dqdci; // dwdot[CH3O2]/d[HO2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(188, 28, 28)] += dqdci; // dwdot[O2]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(193, 113, 111)] -=
    dqdci; // dwdot[HO2]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(198, 193, 181)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(199, 210, 195)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2H]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(205, 29, 29)] += dqdci; // dwdot[O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(210, 114, 112)] -=
    dqdci; // dwdot[HO2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(215, 194, 182)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci;                                              // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(283, 198, 186)] += dqdT; // dwdot[CH3O2H]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT; // dwdot[CH3O2]/dT

  // reaction 37: CH3O2 + H2O2 <=> CH3O2H + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[12];
  k_f = 2410000.0 * exp(-(4999.98928484374) * invT);
  dlnkfdT = (4999.98928484374) * invT2;
  // reverse
  phi_r = sc[6] * sc[11];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[12] * ge[11] * inv_ge[5])
             : exp(g_RT[5] - g_RT[6] - g_RT[11] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[12]) + (h_RT[6] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] -= q;  // H2O2
  wdot[6] += q;  // HO2
  wdot[11] += q; // CH3O2H
  wdot[12] -= q; // CH3O2
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] -= dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] += dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(96, 189, 177)] +=
    dqdci; // dwdot[CH3O2H]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(97, 204, 191)] -=
    dqdci; // dwdot[CH3O2]/d[H2O2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] -= dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(113, 190, 178)] +=
    dqdci; // dwdot[CH3O2H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 205, 192)] -=
    dqdci; // dwdot[CH3O2]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(192, 96, 94)] -=
    dqdci; // dwdot[H2O2]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(193, 113, 111)] +=
    dqdci; // dwdot[HO2]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(198, 193, 181)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(199, 210, 195)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2H]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(209, 97, 95)] -= dqdci; // dwdot[H2O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(210, 114, 112)] +=
    dqdci; // dwdot[HO2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(215, 194, 182)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] -= dqdT;  // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(283, 198, 186)] += dqdT; // dwdot[CH3O2H]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT; // dwdot[CH3O2]/dT

  // reaction 38: CH3 + CH3O2 <=> 2 CH3O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[10] * sc[12];
  k_f = 5080000.0 * exp(-(-710.042761766759) * invT);
  dlnkfdT = (-710.042761766759) * invT2;
  // reverse
  phi_r = (sc[13] * sc[13]);
  Kc =
    (kc_fast ? (ge[13] * inv_ge[12] * ge[13] * inv_ge[10])
             : exp(g_RT[10] + g_RT[12] - 2.000000 * g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[12]) + (2.000000 * h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[10] -= q;     // CH3
  wdot[12] -= q;     // CH3O2
  wdot[13] += 2 * q; // CH3O
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(182, 209, 194)] -=
    dqdci; // dwdot[CH3O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(183, 226, 208)] +=
    2 * dqdci; // dwdot[CH3O]/d[CH3]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(214, 182, 170)] -=
    dqdci; // dwdot[CH3]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(217, 228, 210)] +=
    2 * dqdci; // dwdot[CH3O]/d[CH3O2]
  dqdci = -k_r * 2.000000 * sc[13];
  J[jacobian_entry<Precond, Csr>(231, 183, 171)] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(233, 212, 197)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    2 * dqdci;                                            // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT; // dwdot[CH3O2]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += 2 * dqdT; // dwdot[CH3O]/dT

  // reaction 39: 2 CH3O2 => 2 CH3O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[12] * sc[12]);
  k_f = 14000000000.0 * exp(-1.61 * logT - (935.988332307704) * invT);
  dlnkfdT = -1.61 * invT + (935.988332307704) * invT2;
  // rate of progress
  q = k_f * phi_f;
  dqdT = dlnkfdT * k_f * phi_f;
  // update wdot
  wdot[1] += q;      // O2
  wdot[12] -= 2 * q; // CH3O2
  wdot[13] += 2 * q; // CH3O
  dqdci = +k_f * 2.000000 * sc[12];
  J[jacobian_entry<Precond, Csr>(205, 29, 29)] += dqdci; // dwdot[O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] +=
    -2 * dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(217, 228, 210)] +=
    2 * dqdci;                                          // dwdot[CH3O]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] += dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] +=
    -2 * dqdT;                                                // dwdot[CH3O2]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += 2 * dqdT; // dwdot[CH3O]/dT

  // reaction 40: CH3O2H <=> CH3O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[11];
  k_f = 631000000000000.0 * exp(-(21286.1862669978) * invT);
  dlnkfdT = (21286.1862669978) * invT2;
  // reverse
  phi_r = sc[4] * sc[13];
  Kc = refC * (kc_fast ? (ge[4] * ge[13] * inv_ge[11])
                       : exp(-g_RT[4] + g_RT[11] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[11]) + (h_RT[4] + h_RT[13]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] += q;  // OH
  wdot[11] -= q; // CH3O2H
  wdot[13] += q; // CH3O
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(79, 188, 176)] -= dqdci; // dwdot[CH3O2H]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 220, 204)] += dqdci; // dwdot[CH3O]/d[OH]
  dqdci = +k_f;
  J[jacobian_entry<Precond, Csr>(191, 79, 79)] += dqdci; // dwdot[OH]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(198, 193, 181)] -=
    dqdci; // dwdot[CH3O2H]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(200, 227, 209)] +=
    dqdci; // dwdot[CH3O]/d[CH3O2H]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(225, 81, 81)] += dqdci; // dwdot[OH]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(232, 195, 183)] -=
    dqdci; // dwdot[CH3O2H]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] +=
    dqdci;                                                // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(283, 198, 186)] -= dqdT; // dwdot[CH3O2H]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] += dqdT; // dwdot[CH3O]/dT

  // reaction 41: CH3O + O2 <=> CH2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[13];
  k_f = 4.38e-25 * exp(9.5 * logT - (-2768.21065377671) * invT);
  dlnkfdT = 9.5 * invT + (-2768.21065377671) * invT2;
  // reverse
  phi_r = sc[6] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[13] * ge[14])
             : exp(g_RT[1] - g_RT[6] + g_RT[13] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[13]) + (h_RT[6] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[13] -= q; // CH3O
  wdot[14] += q; // CH2O
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] += dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(30, 217, 202)] -= dqdci; // dwdot[CH3O]/d[O2]
  J[jacobian_entry<Precond, Csr>(31, 234, 215)] += dqdci; // dwdot[CH2O]/d[O2]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(115, 222, 206)] -= dqdci; // dwdot[CH3O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(116, 239, 220)] += dqdci; // dwdot[CH2O]/d[HO2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(222, 30, 30)] -= dqdci;   // dwdot[O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(227, 115, 113)] += dqdci; // dwdot[HO2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] -=
    dqdci; // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(235, 246, 226)] +=
    dqdci; // dwdot[CH2O]/d[CH3O]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(239, 31, 31)] -= dqdci;   // dwdot[O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(244, 116, 114)] += dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(251, 230, 212)] -=
    dqdci; // dwdot[CH3O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] -= dqdT; // dwdot[CH3O]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT

  // reaction 42: CH3O + HO2 <=> CH2O + H2O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[13];
  k_f = 301000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[6] * ge[14] * inv_ge[13] * ge[5])
             : exp(-g_RT[5] + g_RT[6] + g_RT[13] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[13]) + (h_RT[5] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;  // H2O2
  wdot[6] -= q;  // HO2
  wdot[13] -= q; // CH3O
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(98, 221, 205)] -= dqdci; // dwdot[CH3O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(99, 238, 219)] += dqdci; // dwdot[CH2O]/d[H2O2]
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] += dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(115, 222, 206)] -= dqdci; // dwdot[CH3O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(116, 239, 220)] += dqdci; // dwdot[CH2O]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(226, 98, 96)] += dqdci; // dwdot[H2O2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(227, 115, 113)] -= dqdci; // dwdot[HO2]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] -=
    dqdci; // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(235, 246, 226)] +=
    dqdci; // dwdot[CH2O]/d[CH3O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(243, 99, 97)] += dqdci; // dwdot[H2O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(244, 116, 114)] -= dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(251, 230, 212)] -=
    dqdci; // dwdot[CH3O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] += dqdT;  // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] -= dqdT; // dwdot[CH3O]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT

  // reaction 43: CH3 + CH3O <=> CH2O + CH4
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[10] * sc[13];
  k_f = 12000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[9] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[13] * ge[9] * inv_ge[10] * ge[14])
             : exp(-g_RT[9] + g_RT[10] + g_RT[13] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[13]) + (h_RT[9] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[9] += q;  // CH4
  wdot[10] -= q; // CH3
  wdot[13] -= q; // CH3O
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] -= dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(166, 225, 207)] -= dqdci; // dwdot[CH3O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(167, 242, 222)] += dqdci; // dwdot[CH2O]/d[CH4]
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] += dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(183, 226, 208)] -= dqdci; // dwdot[CH3O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(184, 243, 223)] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(230, 166, 155)] += dqdci; // dwdot[CH4]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(231, 183, 171)] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(234, 229, 211)] -=
    dqdci; // dwdot[CH3O]/d[CH3O]
  J[jacobian_entry<Precond, Csr>(235, 246, 226)] +=
    dqdci; // dwdot[CH2O]/d[CH3O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(247, 167, 156)] += dqdci; // dwdot[CH4]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(248, 184, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(251, 230, 212)] -=
    dqdci; // dwdot[CH3O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] += dqdT; // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(285, 232, 213)] -= dqdT; // dwdot[CH3O]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT

  // reaction 45: CH2O + O2 <=> HCO + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[14];
  k_f = 8070000000.0 * exp(-(26881.9874795041) * invT);
  dlnkfdT = (26881.9874795041) * invT2;
  // reverse
  phi_r = sc[6] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[6] * ge[15] * inv_ge[14])
             : exp(g_RT[1] - g_RT[6] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[14]) + (h_RT[6] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[14] -= q; // CH2O
  wdot[15] += q; // HCO
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] += dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(31, 234, 215)] -= dqdci; // dwdot[CH2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(32, 251, 231)] += dqdci; // dwdot[HCO]/d[O2]
  dqdci = -k_r * sc[15];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(116, 239, 220)] -= dqdci; // dwdot[CH2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(117, 256, 236)] += dqdci; // dwdot[HCO]/d[HO2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(239, 31, 31)] -= dqdci;   // dwdot[O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(244, 116, 114)] += dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] -=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] += dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(256, 32, 32)] -= dqdci;   // dwdot[O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(261, 117, 115)] += dqdci; // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] -= dqdT;  // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += dqdT;  // dwdot[HCO]/dT

  // reaction 46: CH2O + O <=> HCO + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[14];
  k_f = 6260.0 * exp(1.15 * logT - (1137.27614570721) * invT);
  dlnkfdT = 1.15 * invT + (1137.27614570721) * invT2;
  // reverse
  phi_r = sc[4] * sc[15];
  Kc =
    (kc_fast ? (ge[4] * ge[15] * inv_ge[14] * inv_ge[2])
             : exp(g_RT[2] - g_RT[4] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[14]) + (h_RT[4] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[14] -= q; // CH2O
  wdot[15] += q; // HCO
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(48, 235, 216)] -= dqdci; // dwdot[CH2O]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 252, 232)] += dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[15];
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(82, 237, 218)] -= dqdci; // dwdot[CH2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 254, 234)] += dqdci; // dwdot[HCO]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(240, 48, 48)] -= dqdci; // dwdot[O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(242, 82, 82)] += dqdci; // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] -=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] += dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(257, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(259, 83, 83)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] -= dqdT;  // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += dqdT;  // dwdot[HCO]/dT

  // reaction 47: CH2O + OH <=> H2O + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[14];
  k_f = 78.2 * exp(1.63 * logT - (-530.896607841198) * invT);
  dlnkfdT = 1.63 * invT + (-530.896607841198) * invT2;
  // reverse
  phi_r = sc[3] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[15] * inv_ge[14] * ge[3])
             : exp(-g_RT[3] + g_RT[4] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[14]) + (h_RT[3] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q;  // H2O
  wdot[4] -= q;  // OH
  wdot[14] -= q; // CH2O
  wdot[15] += q; // HCO
  dqdci = -k_r * sc[15];
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(65, 236, 217)] -= dqdci; // dwdot[CH2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(66, 253, 233)] += dqdci; // dwdot[HCO]/d[H2O]
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(82, 237, 218)] -= dqdci; // dwdot[CH2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 254, 234)] += dqdci; // dwdot[HCO]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(241, 65, 65)] += dqdci; // dwdot[H2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(242, 82, 82)] -= dqdci; // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] -=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] += dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(258, 66, 66)] += dqdci;   // dwdot[H2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(259, 83, 83)] -= dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] -= dqdT;  // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += dqdT;  // dwdot[HCO]/dT

  // reaction 48: CH2O + HO2 <=> H2O2 + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[14];
  k_f = 0.0188 * exp(2.7 * logT - (5797.08902590578) * invT);
  dlnkfdT = 2.7 * invT + (5797.08902590578) * invT2;
  // reverse
  phi_r = sc[5] * sc[15];
  Kc =
    (kc_fast ? (ge[15] * inv_ge[6] * ge[5] * inv_ge[14])
             : exp(-g_RT[5] + g_RT[6] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[14]) + (h_RT[5] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[5] += q;  // H2O2
  wdot[6] -= q;  // HO2
  wdot[14] -= q; // CH2O
  wdot[15] += q; // HCO
  dqdci = -k_r * sc[15];
  J[jacobian_entry<Precond, Csr>(90, 90, 90)] += dqdci;   // dwdot[H2O2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(91, 107, 105)] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(99, 238, 219)] -= dqdci; // dwdot[CH2O]/d[H2O2]
  J[jacobian_entry<Precond, Csr>(100, 255, 235)] += dqdci; // dwdot[HCO]/d[H2O2]
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(107, 91, 91)] += dqdci;   // dwdot[H2O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(116, 239, 220)] -= dqdci; // dwdot[CH2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(117, 256, 236)] += dqdci; // dwdot[HCO]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(243, 99, 97)] += dqdci; // dwdot[H2O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(244, 116, 114)] -= dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] -=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] += dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(260, 100, 98)] += dqdci;  // dwdot[H2O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(261, 117, 115)] -= dqdci; // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(277, 101, 99)] += dqdT;   // dwdot[H2O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] -= dqdT;  // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += dqdT;  // dwdot[HCO]/dT

  // reaction 49: CH2O + CH3 <=> CH4 + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[10] * sc[14];
  k_f = 3.83e-05 * exp(3.36 * logT - (2169.88262844668) * invT);
  dlnkfdT = 3.36 * invT + (2169.88262844668) * invT2;
  // reverse
  phi_r = sc[9] * sc[15];
  Kc =
    (kc_fast ? (ge[15] * inv_ge[10] * inv_ge[14] * ge[9])
             : exp(-g_RT[9] + g_RT[10] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[14]) + (h_RT[9] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[9] += q;  // CH4
  wdot[10] -= q; // CH3
  wdot[14] -= q; // CH2O
  wdot[15] += q; // HCO
  dqdci = -k_r * sc[15];
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] -= dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(167, 242, 222)] -= dqdci; // dwdot[CH2O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(168, 259, 239)] += dqdci; // dwdot[HCO]/d[CH4]
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] += dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(184, 243, 223)] -= dqdci; // dwdot[CH2O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(185, 260, 240)] += dqdci; // dwdot[HCO]/d[CH3]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(247, 167, 156)] += dqdci; // dwdot[CH4]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(248, 184, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] -=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] += dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(264, 168, 157)] += dqdci; // dwdot[CH4]/d[HCO]
  J[jacobian_entry<Precond, Csr>(265, 185, 173)] -= dqdci; // dwdot[CH3]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] += dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] -= dqdT;  // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += dqdT;  // dwdot[HCO]/dT

  // reaction 50: CH2O + CH3O2 <=> CH3O2H + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[12] * sc[14];
  k_f = 1990000.0 * exp(-(5867.53976059561) * invT);
  dlnkfdT = (5867.53976059561) * invT2;
  // reverse
  phi_r = sc[11] * sc[15];
  Kc =
    (kc_fast ? (ge[15] * inv_ge[12] * ge[11] * inv_ge[14])
             : exp(-g_RT[11] + g_RT[12] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[12] + h_RT[14]) + (h_RT[11] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[11] += q; // CH3O2H
  wdot[12] -= q; // CH3O2
  wdot[14] -= q; // CH2O
  wdot[15] += q; // HCO
  dqdci = -k_r * sc[15];
  J[jacobian_entry<Precond, Csr>(198, 193, 181)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(199, 210, 195)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(201, 244, 224)] -=
    dqdci; // dwdot[CH2O]/d[CH3O2H]
  J[jacobian_entry<Precond, Csr>(202, 261, 241)] +=
    dqdci; // dwdot[HCO]/d[CH3O2H]
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(215, 194, 182)] +=
    dqdci; // dwdot[CH3O2H]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(216, 211, 196)] -=
    dqdci; // dwdot[CH3O2]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(218, 245, 225)] -=
    dqdci; // dwdot[CH2O]/d[CH3O2]
  J[jacobian_entry<Precond, Csr>(219, 262, 242)] +=
    dqdci; // dwdot[HCO]/d[CH3O2]
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(249, 196, 184)] +=
    dqdci; // dwdot[CH3O2H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(250, 213, 198)] -=
    dqdci; // dwdot[CH3O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] -=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] += dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(266, 197, 185)] +=
    dqdci; // dwdot[CH3O2H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(267, 214, 199)] -=
    dqdci; // dwdot[CH3O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(283, 198, 186)] += dqdT;  // dwdot[CH3O2H]/dT
  J[jacobian_entry<Precond, Csr>(284, 215, 200)] -= dqdT;  // dwdot[CH3O2]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] -= dqdT;  // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += dqdT;  // dwdot[HCO]/dT

  // reaction 52: HCO + O2 <=> CO + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[15];
  k_f = 7580000.0 * exp(-(206.320008734494) * invT);
  dlnkfdT = (206.320008734494) * invT2;
  // reverse
  phi_r = sc[6] * sc[7];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[6] * inv_ge[15] * ge[7])
             : exp(g_RT[1] - g_RT[6] - g_RT[7] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[15]) + (h_RT[6] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[7] += q;  // CO
  wdot[15] -= q; // HCO
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(18, 18, 18)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(23, 103, 101)] += dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(24, 120, 118)] += dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(32, 251, 231)] -= dqdci; // dwdot[HCO]/d[O2]
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(103, 23, 23)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(109, 125, 123)] += dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(117, 256, 236)] -= dqdci; // dwdot[HCO]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(120, 24, 24)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(125, 109, 107)] += dqdci; // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(134, 257, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(256, 32, 32)] -= dqdci;   // dwdot[O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(261, 117, 115)] += dqdci; // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(262, 134, 132)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(273, 33, 33)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 53: HCO + O <=> CO + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[15];
  k_f = 30200000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[4] * sc[7];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[15] * ge[7] * inv_ge[2])
             : exp(g_RT[2] - g_RT[4] - g_RT[7] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[15]) + (h_RT[4] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[7] += q;  // CO
  wdot[15] -= q; // HCO
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 70, 70)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(41, 121, 119)] += dqdci; // dwdot[CO]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 252, 232)] -= dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(70, 38, 38)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 123, 121)] += dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 254, 234)] -= dqdci; // dwdot[HCO]/d[OH]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(121, 41, 41)] -= dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(123, 75, 75)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(134, 257, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(257, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(259, 83, 83)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(262, 134, 132)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 54: HCO + OH <=> CO + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[15];
  k_f = 30110000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[3] * sc[7];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[15] * ge[7] * ge[3])
             : exp(-g_RT[3] + g_RT[4] - g_RT[7] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[15]) + (h_RT[3] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q;  // H2O
  wdot[4] -= q;  // OH
  wdot[7] += q;  // CO
  wdot[15] -= q; // HCO
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(54, 54, 54)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(55, 71, 71)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(58, 122, 120)] += dqdci; // dwdot[CO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(66, 253, 233)] -= dqdci; // dwdot[HCO]/d[H2O]
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(71, 55, 55)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(72, 72, 72)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 123, 121)] += dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 254, 234)] -= dqdci; // dwdot[HCO]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(122, 58, 58)] += dqdci;   // dwdot[H2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(123, 75, 75)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(134, 257, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(258, 66, 66)] += dqdci;   // dwdot[H2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(259, 83, 83)] -= dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(262, 134, 132)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(275, 67, 67)] += dqdT;    // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 55: CH3 + HCO <=> CH4 + CO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[10] * sc[15];
  k_f = 26500000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[7] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[15] * ge[9] * inv_ge[10] * ge[7])
             : exp(-g_RT[7] - g_RT[9] + g_RT[10] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[15]) + (h_RT[7] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] += q;  // CO
  wdot[9] += q;  // CH4
  wdot[10] -= q; // CH3
  wdot[15] -= q; // HCO
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(128, 160, 150)] += dqdci; // dwdot[CH4]/d[CO]
  J[jacobian_entry<Precond, Csr>(129, 177, 166)] -= dqdci; // dwdot[CH3]/d[CO]
  J[jacobian_entry<Precond, Csr>(134, 257, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(160, 128, 126)] += dqdci; // dwdot[CO]/d[CH4]
  J[jacobian_entry<Precond, Csr>(162, 162, 151)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(163, 179, 167)] -= dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(168, 259, 239)] -= dqdci; // dwdot[HCO]/d[CH4]
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(177, 129, 127)] += dqdci; // dwdot[CO]/d[CH3]
  J[jacobian_entry<Precond, Csr>(179, 163, 152)] += dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(180, 180, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(185, 260, 240)] -= dqdci; // dwdot[HCO]/d[CH3]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(262, 134, 132)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(264, 168, 157)] += dqdci; // dwdot[CH4]/d[HCO]
  J[jacobian_entry<Precond, Csr>(265, 185, 173)] -= dqdci; // dwdot[CH3]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(281, 169, 158)] += dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(282, 186, 174)] -= dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 56: 2 HCO <=> CH2O + CO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[15] * sc[15]);
  k_f = 18000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[7] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[15] * inv_ge[15] * ge[7] * ge[14])
             : exp(-g_RT[7] - g_RT[14] + 2.000000 * g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[15]) + (h_RT[7] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] += q;      // CO
  wdot[14] += q;     // CH2O
  wdot[15] -= 2 * q; // HCO
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(126, 126, 124)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(133, 240, 221)] += dqdci; // dwdot[CH2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(134, 257, 237)] +=
    -2 * dqdci; // dwdot[HCO]/d[CO]
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(245, 133, 131)] += dqdci; // dwdot[CO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(252, 247, 227)] +=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 264, 244)] +=
    -2 * dqdci; // dwdot[HCO]/d[CH2O]
  dqdci = +k_f * 2.000000 * sc[15];
  J[jacobian_entry<Precond, Csr>(262, 134, 132)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(269, 248, 228)] += dqdci; // dwdot[CH2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] +=
    -2 * dqdci;                                           // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(279, 135, 133)] += dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(286, 249, 229)] += dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] += -2 * dqdT; // dwdot[HCO]/dT

  // reaction 57: HCO + O <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[15];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[0] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[15] * ge[0] * inv_ge[2] * ge[8])
             : exp(-g_RT[0] + g_RT[2] - g_RT[8] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[15]) + (h_RT[0] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H
  wdot[2] -= q;  // O
  wdot[8] += q;  // CO2
  wdot[15] -= q; // HCO
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(2, 34, 34)] -= dqdci;    // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(8, 136, 134)] += dqdci;  // dwdot[CO2]/d[H]
  J[jacobian_entry<Precond, Csr>(15, 250, 230)] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(34, 2, 2)] += dqdci;     // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(36, 36, 36)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(42, 138, 136)] += dqdci; // dwdot[CO2]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 252, 232)] -= dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(136, 8, 8)] += dqdci;     // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(138, 42, 42)] -= dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(144, 144, 140)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(151, 258, 238)] -= dqdci; // dwdot[HCO]/d[CO2]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(255, 15, 15)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(257, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(263, 151, 141)] += dqdci; // dwdot[CO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(274, 50, 50)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT;  // dwdot[CO2]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 58: HCO + HO2 => CO2 + H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[15];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // rate of progress
  q = k_f * phi_f;
  dqdT = dlnkfdT * k_f * phi_f;
  // update wdot
  wdot[0] += q;  // H
  wdot[4] += q;  // OH
  wdot[6] -= q;  // HO2
  wdot[8] += q;  // CO2
  wdot[15] -= q; // HCO
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(102, 6, 6)] += dqdci;     // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(106, 74, 74)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(108, 108, 106)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(110, 142, 138)] += dqdci; // dwdot[CO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(117, 256, 236)] -= dqdci; // dwdot[HCO]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(255, 15, 15)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(259, 83, 83)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(261, 117, 115)] -= dqdci; // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(263, 151, 141)] += dqdci; // dwdot[CO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(270, 265, 245)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(272, 16, 16)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(276, 84, 84)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(278, 118, 116)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(280, 152, 142)] += dqdT;  // dwdot[CO2]/dT
  J[jacobian_entry<Precond, Csr>(287, 266, 246)] -= dqdT;  // dwdot[HCO]/dT

  amrex::Real c_R[16], dcRdT[16], e_RT[16];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 16; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 16; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[16];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[33];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[50];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[67];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[84];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[99];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[116];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[133];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[142];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[158];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[174];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[186];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[200];
      dehmixdT += invT * (c_R[13] - eh_RT[13]) * wdot[13] + eh_RT[13] * J[213];
      dehmixdT += invT * (c_R[14] - eh_RT[14]) * wdot[14] + eh_RT[14] * J[229];
      dehmixdT += invT * (c_R[15] - eh_RT[15]) * wdot[15] + eh_RT[15] * J[246];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[16];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[33];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[50];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[67];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[84];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[101];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[118];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[135];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[152];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[169];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[186];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[198];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[215];
      dehmixdT += invT * (c_R[13] - eh_RT[13]) * wdot[13] + eh_RT[13] * J[232];
      dehmixdT += invT * (c_R[14] - eh_RT[14]) * wdot[14] + eh_RT[14] * J[249];
      dehmixdT += invT * (c_R[15] - eh_RT[15]) * wdot[15] + eh_RT[15] * J[266];
    }
  } else {
    for (int k = 0; k < 16; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[272 + k];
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
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[34];
      dehmixdc += eh_RT[3] * J[51];
      dehmixdc += eh_RT[4] * J[68];
      dehmixdc += eh_RT[5] * J[85];
      dehmixdc += eh_RT[6] * J[100];
      dehmixdc += eh_RT[7] * J[117];
      dehmixdc += eh_RT[8] * J[134];
      dehmixdc += eh_RT[9] * J[143];
      dehmixdc += eh_RT[10] * J[159];
      dehmixdc += eh_RT[12] * J[187];
      dehmixdc += eh_RT[13] * J[201];
      dehmixdc += eh_RT[14] * J[214];
      dehmixdc += eh_RT[15] * J[230];
      J[247] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[35];
      dehmixdc += eh_RT[3] * J[52];
      dehmixdc += eh_RT[4] * J[69];
      dehmixdc += eh_RT[5] * J[86];
      dehmixdc += eh_RT[6] * J[101];
      dehmixdc += eh_RT[7] * J[118];
      dehmixdc += eh_RT[8] * J[135];
      dehmixdc += eh_RT[9] * J[144];
      dehmixdc += eh_RT[10] * J[160];
      dehmixdc += eh_RT[11] * J[175];
      dehmixdc += eh_RT[12] * J[188];
      dehmixdc += eh_RT[13] * J[202];
      dehmixdc += eh_RT[14] * J[215];
      dehmixdc += eh_RT[15] * J[231];
      J[248] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[53];
      dehmixdc += eh_RT[4] * J[70];
      dehmixdc += eh_RT[5] * J[87];
      dehmixdc += eh_RT[6] * J[102];
      dehmixdc += eh_RT[7] * J[119];
      dehmixdc += eh_RT[8] * J[136];
      dehmixdc += eh_RT[9] * J[145];
      dehmixdc += eh_RT[10] * J[161];
      dehmixdc += eh_RT[12] * J[189];
      dehmixdc += eh_RT[13] * J[203];
      dehmixdc += eh_RT[14] * J[216];
      dehmixdc += eh_RT[15] * J[232];
      J[249] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[54];
      dehmixdc += eh_RT[4] * J[71];
      dehmixdc += eh_RT[5] * J[88];
      dehmixdc += eh_RT[6] * J[103];
      dehmixdc += eh_RT[7] * J[120];
      dehmixdc += eh_RT[9] * J[146];
      dehmixdc += eh_RT[10] * J[162];
      dehmixdc += eh_RT[14] * J[217];
      dehmixdc += eh_RT[15] * J[233];
      J[250] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[38];
      dehmixdc += eh_RT[3] * J[55];
      dehmixdc += eh_RT[4] * J[72];
      dehmixdc += eh_RT[5] * J[89];
      dehmixdc += eh_RT[6] * J[104];
      dehmixdc += eh_RT[7] * J[121];
      dehmixdc += eh_RT[8] * J[137];
      dehmixdc += eh_RT[9] * J[147];
      dehmixdc += eh_RT[10] * J[163];
      dehmixdc += eh_RT[11] * J[176];
      dehmixdc += eh_RT[12] * J[190];
      dehmixdc += eh_RT[13] * J[204];
      dehmixdc += eh_RT[14] * J[218];
      dehmixdc += eh_RT[15] * J[234];
      J[251] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[39];
      dehmixdc += eh_RT[3] * J[56];
      dehmixdc += eh_RT[4] * J[73];
      dehmixdc += eh_RT[5] * J[90];
      dehmixdc += eh_RT[6] * J[105];
      dehmixdc += eh_RT[7] * J[122];
      dehmixdc += eh_RT[9] * J[148];
      dehmixdc += eh_RT[10] * J[164];
      dehmixdc += eh_RT[11] * J[177];
      dehmixdc += eh_RT[12] * J[191];
      dehmixdc += eh_RT[13] * J[205];
      dehmixdc += eh_RT[14] * J[219];
      dehmixdc += eh_RT[15] * J[235];
      J[252] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[40];
      dehmixdc += eh_RT[3] * J[57];
      dehmixdc += eh_RT[4] * J[74];
      dehmixdc += eh_RT[5] * J[91];
      dehmixdc += eh_RT[6] * J[106];
      dehmixdc += eh_RT[7] * J[123];
      dehmixdc += eh_RT[8] * J[138];
      dehmixdc += eh_RT[9] * J[149];
      dehmixdc += eh_RT[10] * J[165];
      dehmixdc += eh_RT[11] * J[178];
      dehmixdc += eh_RT[12] * J[192];
      dehmixdc += eh_RT[13] * J[206];
      dehmixdc += eh_RT[14] * J[220];
      dehmixdc += eh_RT[15] * J[236];
      J[253] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[41];
      dehmixdc += eh_RT[3] * J[58];
      dehmixdc += eh_RT[4] * J[75];
      dehmixdc += eh_RT[6] * J[107];
      dehmixdc += eh_RT[7] * J[124];
      dehmixdc += eh_RT[8] * J[139];
      dehmixdc += eh_RT[9] * J[150];
      dehmixdc += eh_RT[10] * J[166];
      dehmixdc += eh_RT[14] * J[221];
      dehmixdc += eh_RT[15] * J[237];
      J[254] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[2] * J[42];
      dehmixdc += eh_RT[3] * J[59];
      dehmixdc += eh_RT[4] * J[76];
      dehmixdc += eh_RT[6] * J[108];
      dehmixdc += eh_RT[7] * J[125];
      dehmixdc += eh_RT[8] * J[140];
      dehmixdc += eh_RT[15] * J[238];
      J[255] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[2] * J[43];
      dehmixdc += eh_RT[3] * J[60];
      dehmixdc += eh_RT[4] * J[77];
      dehmixdc += eh_RT[5] * J[92];
      dehmixdc += eh_RT[6] * J[109];
      dehmixdc += eh_RT[7] * J[126];
      dehmixdc += eh_RT[9] * J[151];
      dehmixdc += eh_RT[10] * J[167];
      dehmixdc += eh_RT[11] * J[179];
      dehmixdc += eh_RT[12] * J[193];
      dehmixdc += eh_RT[13] * J[207];
      dehmixdc += eh_RT[14] * J[222];
      dehmixdc += eh_RT[15] * J[239];
      J[256] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[27];
      dehmixdc += eh_RT[2] * J[44];
      dehmixdc += eh_RT[3] * J[61];
      dehmixdc += eh_RT[4] * J[78];
      dehmixdc += eh_RT[5] * J[93];
      dehmixdc += eh_RT[6] * J[110];
      dehmixdc += eh_RT[7] * J[127];
      dehmixdc += eh_RT[9] * J[152];
      dehmixdc += eh_RT[10] * J[168];
      dehmixdc += eh_RT[11] * J[180];
      dehmixdc += eh_RT[12] * J[194];
      dehmixdc += eh_RT[13] * J[208];
      dehmixdc += eh_RT[14] * J[223];
      dehmixdc += eh_RT[15] * J[240];
      J[257] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[28];
      dehmixdc += eh_RT[2] * J[45];
      dehmixdc += eh_RT[3] * J[62];
      dehmixdc += eh_RT[4] * J[79];
      dehmixdc += eh_RT[5] * J[94];
      dehmixdc += eh_RT[6] * J[111];
      dehmixdc += eh_RT[7] * J[128];
      dehmixdc += eh_RT[9] * J[153];
      dehmixdc += eh_RT[10] * J[169];
      dehmixdc += eh_RT[11] * J[181];
      dehmixdc += eh_RT[12] * J[195];
      dehmixdc += eh_RT[13] * J[209];
      dehmixdc += eh_RT[14] * J[224];
      dehmixdc += eh_RT[15] * J[241];
      J[258] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[29];
      dehmixdc += eh_RT[2] * J[46];
      dehmixdc += eh_RT[3] * J[63];
      dehmixdc += eh_RT[4] * J[80];
      dehmixdc += eh_RT[5] * J[95];
      dehmixdc += eh_RT[6] * J[112];
      dehmixdc += eh_RT[7] * J[129];
      dehmixdc += eh_RT[9] * J[154];
      dehmixdc += eh_RT[10] * J[170];
      dehmixdc += eh_RT[11] * J[182];
      dehmixdc += eh_RT[12] * J[196];
      dehmixdc += eh_RT[13] * J[210];
      dehmixdc += eh_RT[14] * J[225];
      dehmixdc += eh_RT[15] * J[242];
      J[259] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[13];
      dehmixdc += eh_RT[1] * J[30];
      dehmixdc += eh_RT[2] * J[47];
      dehmixdc += eh_RT[3] * J[64];
      dehmixdc += eh_RT[4] * J[81];
      dehmixdc += eh_RT[5] * J[96];
      dehmixdc += eh_RT[6] * J[113];
      dehmixdc += eh_RT[7] * J[130];
      dehmixdc += eh_RT[9] * J[155];
      dehmixdc += eh_RT[10] * J[171];
      dehmixdc += eh_RT[11] * J[183];
      dehmixdc += eh_RT[12] * J[197];
      dehmixdc += eh_RT[13] * J[211];
      dehmixdc += eh_RT[14] * J[226];
      dehmixdc += eh_RT[15] * J[243];
      J[260] = tmp2 * c_R[13] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[14];
      dehmixdc += eh_RT[1] * J[31];
      dehmixdc += eh_RT[2] * J[48];
      dehmixdc += eh_RT[3] * J[65];
      dehmixdc += eh_RT[4] * J[82];
      dehmixdc += eh_RT[5] * J[97];
      dehmixdc += eh_RT[6] * J[114];
      dehmixdc += eh_RT[7] * J[131];
      dehmixdc += eh_RT[9] * J[156];
      dehmixdc += eh_RT[10] * J[172];
      dehmixdc += eh_RT[11] * J[184];
      dehmixdc += eh_RT[12] * J[198];
      dehmixdc += eh_RT[13] * J[212];
      dehmixdc += eh_RT[14] * J[227];
      dehmixdc += eh_RT[15] * J[244];
      J[261] = tmp2 * c_R[14] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[15];
      dehmixdc += eh_RT[1] * J[32];
      dehmixdc += eh_RT[2] * J[49];
      dehmixdc += eh_RT[3] * J[66];
      dehmixdc += eh_RT[4] * J[83];
      dehmixdc += eh_RT[5] * J[98];
      dehmixdc += eh_RT[6] * J[115];
      dehmixdc += eh_RT[7] * J[132];
      dehmixdc += eh_RT[8] * J[141];
      dehmixdc += eh_RT[9] * J[157];
      dehmixdc += eh_RT[10] * J[173];
      dehmixdc += eh_RT[11] * J[185];
      dehmixdc += eh_RT[12] * J[199];
      dehmixdc += eh_RT[14] * J[228];
      dehmixdc += eh_RT[15] * J[245];
      J[262] = tmp2 * c_R[15] - tmp3 * dehmixdc;
      // dTdot/dT
      J[263] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[17];
      dehmixdc += eh_RT[2] * J[34];
      dehmixdc += eh_RT[3] * J[51];
      dehmixdc += eh_RT[4] * J[68];
      dehmixdc += eh_RT[5] * J[85];
      dehmixdc += eh_RT[6] * J[102];
      dehmixdc += eh_RT[7] * J[119];
      dehmixdc += eh_RT[8] * J[136];
      dehmixdc += eh_RT[9] * J[153];
      dehmixdc += eh_RT[10] * J[170];
      dehmixdc += eh_RT[12] * J[199];
      dehmixdc += eh_RT[13] * J[216];
      dehmixdc += eh_RT[14] * J[233];
      dehmixdc += eh_RT[15] * J[250];
      J[267] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[35];
      dehmixdc += eh_RT[3] * J[52];
      dehmixdc += eh_RT[4] * J[69];
      dehmixdc += eh_RT[5] * J[86];
      dehmixdc += eh_RT[6] * J[103];
      dehmixdc += eh_RT[7] * J[120];
      dehmixdc += eh_RT[8] * J[137];
      dehmixdc += eh_RT[9] * J[154];
      dehmixdc += eh_RT[10] * J[171];
      dehmixdc += eh_RT[11] * J[187];
      dehmixdc += eh_RT[12] * J[200];
      dehmixdc += eh_RT[13] * J[217];
      dehmixdc += eh_RT[14] * J[234];
      dehmixdc += eh_RT[15] * J[251];
      J[268] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[53];
      dehmixdc += eh_RT[4] * J[70];
      dehmixdc += eh_RT[5] * J[87];
      dehmixdc += eh_RT[6] * J[104];
      dehmixdc += eh_RT[7] * J[121];
      dehmixdc += eh_RT[8] * J[138];
      dehmixdc += eh_RT[9] * J[155];
      dehmixdc += eh_RT[10] * J[172];
      dehmixdc += eh_RT[12] * J[201];
      dehmixdc += eh_RT[13] * J[218];
      dehmixdc += eh_RT[14] * J[235];
      dehmixdc += eh_RT[15] * J[252];
      J[269] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[54];
      dehmixdc += eh_RT[4] * J[71];
      dehmixdc += eh_RT[5] * J[88];
      dehmixdc += eh_RT[6] * J[105];
      dehmixdc += eh_RT[7] * J[122];
      dehmixdc += eh_RT[8] * J[139];
      dehmixdc += eh_RT[9] * J[156];
      dehmixdc += eh_RT[10] * J[173];
      dehmixdc += eh_RT[12] * J[202];
      dehmixdc += eh_RT[13] * J[219];
      dehmixdc += eh_RT[14] * J[236];
      dehmixdc += eh_RT[15] * J[253];
      J[270] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[38];
      dehmixdc += eh_RT[3] * J[55];
      dehmixdc += eh_RT[4] * J[72];
      dehmixdc += eh_RT[5] * J[89];
      dehmixdc += eh_RT[6] * J[106];
      dehmixdc += eh_RT[7] * J[123];
      dehmixdc += eh_RT[8] * J[140];
      dehmixdc += eh_RT[9] * J[157];
      dehmixdc += eh_RT[10] * J[174];
      dehmixdc += eh_RT[11] * J[188];
      dehmixdc += eh_RT[12] * J[203];
      dehmixdc += eh_RT[13] * J[220];
      dehmixdc += eh_RT[14] * J[237];
      dehmixdc += eh_RT[15] * J[254];
      J[271] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[39];
      dehmixdc += eh_RT[3] * J[56];
      dehmixdc += eh_RT[4] * J[73];
      dehmixdc += eh_RT[5] * J[90];
      dehmixdc += eh_RT[6] * J[107];
      dehmixdc += eh_RT[7] * J[124];
      dehmixdc += eh_RT[8] * J[141];
      dehmixdc += eh_RT[9] * J[158];
      dehmixdc += eh_RT[10] * J[175];
      dehmixdc += eh_RT[11] * J[189];
      dehmixdc += eh_RT[12] * J[204];
      dehmixdc += eh_RT[13] * J[221];
      dehmixdc += eh_RT[14] * J[238];
      dehmixdc += eh_RT[15] * J[255];
      J[272] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[40];
      dehmixdc += eh_RT[3] * J[57];
      dehmixdc += eh_RT[4] * J[74];
      dehmixdc += eh_RT[5] * J[91];
      dehmixdc += eh_RT[6] * J[108];
      dehmixdc += eh_RT[7] * J[125];
      dehmixdc += eh_RT[8] * J[142];
      dehmixdc += eh_RT[9] * J[159];
      dehmixdc += eh_RT[10] * J[176];
      dehmixdc += eh_RT[11] * J[190];
      dehmixdc += eh_RT[12] * J[205];
      dehmixdc += eh_RT[13] * J[222];
      dehmixdc += eh_RT[14] * J[239];
      dehmixdc += eh_RT[15] * J[256];
      J[273] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[41];
      dehmixdc += eh_RT[3] * J[58];
      dehmixdc += eh_RT[4] * J[75];
      dehmixdc += eh_RT[5] * J[92];
      dehmixdc += eh_RT[6] * J[109];
      dehmixdc += eh_RT[7] * J[126];
      dehmixdc += eh_RT[8] * J[143];
      dehmixdc += eh_RT[9] * J[160];
      dehmixdc += eh_RT[10] * J[177];
      dehmixdc += eh_RT[12] * J[206];
      dehmixdc += eh_RT[13] * J[223];
      dehmixdc += eh_RT[14] * J[240];
      dehmixdc += eh_RT[15] * J[257];
      J[274] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[2] * J[42];
      dehmixdc += eh_RT[3] * J[59];
      dehmixdc += eh_RT[4] * J[76];
      dehmixdc += eh_RT[5] * J[93];
      dehmixdc += eh_RT[6] * J[110];
      dehmixdc += eh_RT[7] * J[127];
      dehmixdc += eh_RT[8] * J[144];
      dehmixdc += eh_RT[9] * J[161];
      dehmixdc += eh_RT[10] * J[178];
      dehmixdc += eh_RT[12] * J[207];
      dehmixdc += eh_RT[13] * J[224];
      dehmixdc += eh_RT[14] * J[241];
      dehmixdc += eh_RT[15] * J[258];
      J[275] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[2] * J[43];
      dehmixdc += eh_RT[3] * J[60];
      dehmixdc += eh_RT[4] * J[77];
      dehmixdc += eh_RT[5] * J[94];
      dehmixdc += eh_RT[6] * J[111];
      dehmixdc += eh_RT[7] * J[128];
      dehmixdc += eh_RT[8] * J[145];
      dehmixdc += eh_RT[9] * J[162];
      dehmixdc += eh_RT[10] * J[179];
      dehmixdc += eh_RT[11] * J[191];
      dehmixdc += eh_RT[12] * J[208];
      dehmixdc += eh_RT[13] * J[225];
      dehmixdc += eh_RT[14] * J[242];
      dehmixdc += eh_RT[15] * J[259];
      J[276] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[27];
      dehmixdc += eh_RT[2] * J[44];
      dehmixdc += eh_RT[3] * J[61];
      dehmixdc += eh_RT[4] * J[78];
      dehmixdc += eh_RT[5] * J[95];
      dehmixdc += eh_RT[6] * J[112];
      dehmixdc += eh_RT[7] * J[129];
      dehmixdc += eh_RT[8] * J[146];
      dehmixdc += eh_RT[9] * J[163];
      dehmixdc += eh_RT[10] * J[180];
      dehmixdc += eh_RT[11] * J[192];
      dehmixdc += eh_RT[12] * J[209];
      dehmixdc += eh_RT[13] * J[226];
      dehmixdc += eh_RT[14] * J[243];
      dehmixdc += eh_RT[15] * J[260];
      J[277] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[28];
      dehmixdc += eh_RT[2] * J[45];
      dehmixdc += eh_RT[3] * J[62];
      dehmixdc += eh_RT[4] * J[79];
      dehmixdc += eh_RT[5] * J[96];
      dehmixdc += eh_RT[6] * J[113];
      dehmixdc += eh_RT[7] * J[130];
      dehmixdc += eh_RT[8] * J[147];
      dehmixdc += eh_RT[9] * J[164];
      dehmixdc += eh_RT[10] * J[181];
      dehmixdc += eh_RT[11] * J[193];
      dehmixdc += eh_RT[12] * J[210];
      dehmixdc += eh_RT[13] * J[227];
      dehmixdc += eh_RT[14] * J[244];
      dehmixdc += eh_RT[15] * J[261];
      J[278] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[29];
      dehmixdc += eh_RT[2] * J[46];
      dehmixdc += eh_RT[3] * J[63];
      dehmixdc += eh_RT[4] * J[80];
      dehmixdc += eh_RT[5] * J[97];
      dehmixdc += eh_RT[6] * J[114];
      dehmixdc += eh_RT[7] * J[131];
      dehmixdc += eh_RT[8] * J[148];
      dehmixdc += eh_RT[9] * J[165];
      dehmixdc += eh_RT[10] * J[182];
      dehmixdc += eh_RT[11] * J[194];
      dehmixdc += eh_RT[12] * J[211];
      dehmixdc += eh_RT[13] * J[228];
      dehmixdc += eh_RT[14] * J[245];
      dehmixdc += eh_RT[15] * J[262];
      J[279] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[13];
      dehmixdc += eh_RT[1] * J[30];
      dehmixdc += eh_RT[2] * J[47];
      dehmixdc += eh_RT[3] * J[64];
      dehmixdc += eh_RT[4] * J[81];
      dehmixdc += eh_RT[5] * J[98];
      dehmixdc += eh_RT[6] * J[115];
      dehmixdc += eh_RT[7] * J[132];
      dehmixdc += eh_RT[8] * J[149];
      dehmixdc += eh_RT[9] * J[166];
      dehmixdc += eh_RT[10] * J[183];
      dehmixdc += eh_RT[11] * J[195];
      dehmixdc += eh_RT[12] * J[212];
      dehmixdc += eh_RT[13] * J[229];
      dehmixdc += eh_RT[14] * J[246];
      dehmixdc += eh_RT[15] * J[263];
      J[280] = tmp2 * c_R[13] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[14];
      dehmixdc += eh_RT[1] * J[31];
      dehmixdc += eh_RT[2] * J[48];
      dehmixdc += eh_RT[3] * J[65];
      dehmixdc += eh_RT[4] * J[82];
      dehmixdc += eh_RT[5] * J[99];
      dehmixdc += eh_RT[6] * J[116];
      dehmixdc += eh_RT[7] * J[133];
      dehmixdc += eh_RT[8] * J[150];
      dehmixdc += eh_RT[9] * J[167];
      dehmixdc += eh_RT[10] * J[184];
      dehmixdc += eh_RT[11] * J[196];
      dehmixdc += eh_RT[12] * J[213];
      dehmixdc += eh_RT[13] * J[230];
      dehmixdc += eh_RT[14] * J[247];
      dehmixdc += eh_RT[15] * J[264];
      J[281] = tmp2 * c_R[14] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[15];
      dehmixdc += eh_RT[1] * J[32];
      dehmixdc += eh_RT[2] * J[49];
      dehmixdc += eh_RT[3] * J[66];
      dehmixdc += eh_RT[4] * J[83];
      dehmixdc += eh_RT[5] * J[100];
      dehmixdc += eh_RT[6] * J[117];
      dehmixdc += eh_RT[7] * J[134];
      dehmixdc += eh_RT[8] * J[151];
      dehmixdc += eh_RT[9] * J[168];
      dehmixdc += eh_RT[10] * J[185];
      dehmixdc += eh_RT[11] * J[197];
      dehmixdc += eh_RT[12] * J[214];
      dehmixdc += eh_RT[13] * J[231];
      dehmixdc += eh_RT[14] * J[248];
      dehmixdc += eh_RT[15] * J[265];
      J[282] = tmp2 * c_R[15] - tmp3 * dehmixdc;
      // dTdot/dT
      J[283] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 16; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 16; ++m) {
        dehmixdc += eh_RT[m] * J[k * 17 + m];
      }
      J[k * 17 + 16] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[288] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
constexpr int NUM_PRECOND_JAC_ENTRIES = 264;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[18] = {0,   17,  34,  51,  68,  85,  100, 117, 134,
                          143, 159, 175, 187, 201, 214, 230, 247, 264};
  constexpr int ci[264] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,
    8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  9,  10, 11,
    12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
    14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 0,  1,  2,  4,  6,  7,  8,  15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  9,
    10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  9,  10, 11, 12,
    13, 14, 15, 16, 1,  4,  5,  6,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,
    4,  5,  6,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  4,  5,  6,  9,  10,
    11, 12, 13, 14, 16, 0,  1,  2,  3,  4,  5,  6,  7,  9,  10, 11, 12, 13, 14,
    15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16};
  for (int i = 0; i < 18; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 264; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[16];

  for (int k = 0; k < 16; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 16; k++) {
    J[272 + k] *= 1.e-6;
    J[k * 17 + 16] *= 1.e6;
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
constexpr int NUM_JAC_ENTRIES = 284;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[18] = {0,   17,  34,  51,  68,  85,  102, 119, 136,
                          153, 170, 187, 199, 216, 233, 250, 267, 284};
  constexpr int ci[284] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,
    8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
    12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
    14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 1,  4,  5,
    6,  9,  10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
    12, 13, 14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13,
    14, 15, 16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16};
  for (int i = 0; i < 18; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 284; ++i) {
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
  amrex::Real c[16];

  for (int k = 0; k < 16; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 16; k++) {
    J[272 + k] *= 1.e-6;
    J[k * 17 + 16] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 65;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 5360;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 16;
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
  EPS[0] = 1.45000000E+02;
  EPS[1] = 1.07400000E+02;
  EPS[2] = 8.00000000E+01;
  EPS[3] = 5.72400000E+02;
  EPS[4] = 8.00000000E+01;
  EPS[5] = 1.07400000E+02;
  EPS[6] = 1.07400000E+02;
  EPS[7] = 9.81000000E+01;
  EPS[8] = 2.44000000E+02;
  EPS[9] = 1.41400000E+02;
  EPS[10] = 1.44000000E+02;
  EPS[11] = 4.81800000E+02;
  EPS[12] = 4.81800000E+02;
  EPS[13] = 4.17000000E+02;
  EPS[14] = 4.98000000E+02;
  EPS[15] = 4.98000000E+02;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.05000000E+00;
  SIG[1] = 3.45800000E+00;
  SIG[2] = 2.75000000E+00;
  SIG[3] = 2.60500000E+00;
  SIG[4] = 2.75000000E+00;
  SIG[5] = 3.45800000E+00;
  SIG[6] = 3.45800000E+00;
  SIG[7] = 3.65000000E+00;
  SIG[8] = 3.76300000E+00;
  SIG[9] = 3.74600000E+00;
  SIG[10] = 3.80000000E+00;
  SIG[11] = 3.62600000E+00;
  SIG[12] = 3.62600000E+00;
  SIG[13] = 3.69000000E+00;
  SIG[14] = 3.59000000E+00;
  SIG[15] = 3.59000000E+00;
}

// the dipole moment in Debye
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetDIP(amrex::Real* DIP)
{
  DIP[0] = 0.00000000E+00;
  DIP[1] = 0.00000000E+00;
  DIP[2] = 0.00000000E+00;
  DIP[3] = 1.84400000E+00;
  DIP[4] = 0.00000000E+00;
  DIP[5] = 0.00000000E+00;
  DIP[6] = 0.00000000E+00;
  DIP[7] = 0.00000000E+00;
  DIP[8] = 0.00000000E+00;
  DIP[9] = 0.00000000E+00;
  DIP[10] = 0.00000000E+00;
  DIP[11] = 0.00000000E+00;
  DIP[12] = 0.00000000E+00;
  DIP[13] = 1.70000000E+00;
  DIP[14] = 0.00000000E+00;
  DIP[15] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 0.00000000E+00;
  POL[1] = 1.60000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 0.00000000E+00;
  POL[4] = 0.00000000E+00;
  POL[5] = 0.00000000E+00;
  POL[6] = 0.00000000E+00;
  POL[7] = 1.95000000E+00;
  POL[8] = 2.65000000E+00;
  POL[9] = 2.60000000E+00;
  POL[10] = 0.00000000E+00;
  POL[11] = 0.00000000E+00;
  POL[12] = 0.00000000E+00;
  POL[13] = 0.00000000E+00;
  POL[14] = 0.00000000E+00;
  POL[15] = 0.00000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 0.00000000E+00;
  ZROT[1] = 3.80000000E+00;
  ZROT[2] = 0.00000000E+00;
  ZROT[3] = 4.00000000E+00;
  ZROT[4] = 0.00000000E+00;
  ZROT[5] = 3.80000000E+00;
  ZROT[6] = 1.00000000E+00;
  ZROT[7] = 1.80000000E+00;
  ZROT[8] = 2.10000000E+00;
  ZROT[9] = 1.30000000E+01;
  ZROT[10] = 0.00000000E+00;
  ZROT[11] = 1.00000000E+00;
  ZROT[12] = 1.00000000E+00;
  ZROT[13] = 2.00000000E+00;
  ZROT[14] = 2.00000000E+00;
  ZROT[15] = 0.00000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 0;
  NLIN[1] = 1;
  NLIN[2] = 0;
  NLIN[3] = 2;
  NLIN[4] = 1;
  NLIN[5] = 2;
  NLIN[6] = 2;
  NLIN[7] = 1;
  NLIN[8] = 1;
  NLIN[9] = 2;
  NLIN[10] = 1;
  NLIN[11] = 2;
  NLIN[12] = 2;
  NLIN[13] = 2;
  NLIN[14] = 2;
  NLIN[15] = 2;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -1.94742280E+01;
  COFETA[1] = 3.22679729E+00;
  COFETA[2] = -3.33577107E-01;
  COFETA[3] = 1.43443326E-02;
  COFETA[4] = -1.64307945E+01;
  COFETA[5] = 2.34681013E+00;
  COFETA[6] = -2.22189907E-01;
  COFETA[7] = 9.64675292E-03;
  COFETA[8] = -1.43774020E+01;
  COFETA[9] = 1.60124622E+00;
  COFETA[10] = -1.24655889E-01;
  COFETA[11] = 5.39612306E-03;
  COFETA[12] = -1.35987988E+01;
  COFETA[13] = 3.15641015E-03;
  COFETA[14] = 2.13964012E-01;
  COFETA[15] = -1.38371597E-02;
  COFETA[16] = -1.43468526E+01;
  COFETA[17] = 1.60124622E+00;
  COFETA[18] = -1.24655889E-01;
  COFETA[19] = 5.39612306E-03;
  COFETA[20] = -1.64002451E+01;
  COFETA[21] = 2.34681013E+00;
  COFETA[22] = -2.22189907E-01;
  COFETA[23] = 9.64675292E-03;
  COFETA[24] = -1.64152865E+01;
  COFETA[25] = 2.34681013E+00;
  COFETA[26] = -2.22189907E-01;
  COFETA[27] = 9.64675292E-03;
  COFETA[28] = -1.59445383E+01;
  COFETA[29] = 2.09465787E+00;
  COFETA[30] = -1.89493645E-01;
  COFETA[31] = 8.23501304E-03;
  COFETA[32] = -2.31254477E+01;
  COFETA[33] = 4.74718632E+00;
  COFETA[34] = -5.14919063E-01;
  COFETA[35] = 2.15536002E-02;
  COFETA[36] = -1.91379155E+01;
  COFETA[37] = 3.17187458E+00;
  COFETA[38] = -3.27118315E-01;
  COFETA[39] = 1.40928826E-02;
  COFETA[40] = -1.93164552E+01;
  COFETA[41] = 3.21285545E+00;
  COFETA[42] = -3.31967222E-01;
  COFETA[43] = 1.42829974E-02;
  COFETA[44] = -2.17532001E+01;
  COFETA[45] = 3.69324138E+00;
  COFETA[46] = -3.18517543E-01;
  COFETA[47] = 1.08209062E-02;
  COFETA[48] = -2.17638028E+01;
  COFETA[49] = 3.69324138E+00;
  COFETA[50] = -3.18517543E-01;
  COFETA[51] = 1.08209062E-02;
  COFETA[52] = -2.13840434E+01;
  COFETA[53] = 3.51256515E+00;
  COFETA[54] = -3.01818730E-01;
  COFETA[55] = 1.03753998E-02;
  COFETA[56] = -2.15656081E+01;
  COFETA[57] = 3.50147857E+00;
  COFETA[58] = -2.90064608E-01;
  COFETA[59] = 9.46341571E-03;
  COFETA[60] = -2.15826818E+01;
  COFETA[61] = 3.50147857E+00;
  COFETA[62] = -2.90064608E-01;
  COFETA[63] = 9.46341571E-03;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = 7.56527389E-02;
  COFLAM[1] = 3.22679729E+00;
  COFLAM[2] = -3.33577107E-01;
  COFLAM[3] = 1.43443326E-02;
  COFLAM[4] = -1.18161004E+00;
  COFLAM[5] = 2.59686040E+00;
  COFLAM[6] = -2.34022388E-01;
  COFLAM[7] = 1.00329321E-02;
  COFLAM[8] = 2.40792066E+00;
  COFLAM[9] = 1.60124622E+00;
  COFLAM[10] = -1.24655889E-01;
  COFLAM[11] = 5.39612306E-03;
  COFLAM[12] = 1.79865127E+01;
  COFLAM[13] = -6.57796113E+00;
  COFLAM[14] = 1.17805783E+00;
  COFLAM[15] = -5.88484142E-02;
  COFLAM[16] = 1.34607845E+01;
  COFLAM[17] = -2.98055234E+00;
  COFLAM[18] = 5.01968178E-01;
  COFLAM[19] = -2.20887039E-02;
  COFLAM[20] = -3.16018749E-01;
  COFLAM[21] = 1.85792431E+00;
  COFLAM[22] = -6.20132535E-02;
  COFLAM[23] = -3.96560509E-04;
  COFLAM[24] = 3.94275489E+00;
  COFLAM[25] = 6.86124366E-02;
  COFLAM[26] = 1.73513057E-01;
  COFLAM[27] = -1.07244150E-02;
  COFLAM[28] = 7.83977336E+00;
  COFLAM[29] = -1.32176605E+00;
  COFLAM[30] = 3.26617970E-01;
  COFLAM[31] = -1.66319993E-02;
  COFLAM[32] = -1.35685161E+01;
  COFLAM[33] = 6.88935220E+00;
  COFLAM[34] = -7.21133513E-01;
  COFLAM[35] = 2.79904624E-02;
  COFLAM[36] = 8.70760640E-01;
  COFLAM[37] = 7.41887432E-01;
  COFLAM[38] = 1.66763554E-01;
  COFLAM[39] = -1.27719718E-02;
  COFLAM[40] = 8.19555236E+00;
  COFLAM[41] = -2.03588120E+00;
  COFLAM[42] = 5.19764125E-01;
  COFLAM[43] = -2.86129915E-02;
  COFLAM[44] = -1.48668310E+01;
  COFLAM[45] = 6.86467209E+00;
  COFLAM[46] = -6.27386689E-01;
  COFLAM[47] = 2.06061933E-02;
  COFLAM[48] = -1.29234236E+01;
  COFLAM[49] = 5.64465828E+00;
  COFLAM[50] = -4.19648500E-01;
  COFLAM[51] = 9.65314074E-03;
  COFLAM[52] = -1.46111079E+01;
  COFLAM[53] = 6.42592415E+00;
  COFLAM[54] = -5.32780445E-01;
  COFLAM[55] = 1.49419171E-02;
  COFLAM[56] = -2.91241457E+00;
  COFLAM[57] = 1.44469322E+00;
  COFLAM[58] = 1.53002203E-01;
  COFLAM[59] = -1.61990188E-02;
  COFLAM[60] = 2.88047061E-01;
  COFLAM[61] = 7.05315922E-01;
  COFLAM[62] = 1.62693055E-01;
  COFLAM[63] = -1.26031390E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -1.40943767E+01;
  COFD[1] = 3.90859430E+00;
  COFD[2] = -2.87428961E-01;
  COFD[3] = 1.22116236E-02;
  COFD[4] = -1.40971944E+01;
  COFD[5] = 3.58073357E+00;
  COFD[6] = -2.47384481E-01;
  COFD[7] = 1.05802446E-02;
  COFD[8] = -1.50207272E+01;
  COFD[9] = 3.23888729E+00;
  COFD[10] = -2.04360339E-01;
  COFD[11] = 8.77381961E-03;
  COFD[12] = -1.28941755E+01;
  COFD[13] = 3.24502736E+00;
  COFD[14] = -2.05132791E-01;
  COFD[15] = 8.80623639E-03;
  COFD[16] = -1.37155535E+01;
  COFD[17] = 2.90520527E+00;
  COFD[18] = -1.61320619E-01;
  COFD[19] = 6.92131326E-03;
  COFD[20] = -1.25661940E+01;
  COFD[21] = 2.61707348E+00;
  COFD[22] = -1.23882320E-01;
  COFD[23] = 5.29699107E-03;
  COFD[24] = -1.89492155E+01;
  COFD[25] = 5.33142593E+00;
  COFD[26] = -4.48777940E-01;
  COFD[27] = 1.82977885E-02;
  COFD[28] = -2.05920986E+01;
  COFD[29] = 5.31312523E+00;
  COFD[30] = -4.49033976E-01;
  COFD[31] = 1.84078984E-02;
  COFD[32] = -1.86975982E+01;
  COFD[33] = 4.83565577E+00;
  COFD[34] = -3.97884540E-01;
  COFD[35] = 1.66048726E-02;
  COFD[36] = -1.45017201E+01;
  COFD[37] = 2.10444288E+00;
  COFD[38] = 6.52217112E-02;
  COFD[39] = -7.17288241E-03;
  COFD[40] = -1.28959351E+01;
  COFD[41] = 3.24502736E+00;
  COFD[42] = -2.05132791E-01;
  COFD[43] = 8.80623639E-03;
  COFD[44] = -1.37357110E+01;
  COFD[45] = 2.90520527E+00;
  COFD[46] = -1.61320619E-01;
  COFD[47] = 6.92131326E-03;
  COFD[48] = -1.25812354E+01;
  COFD[49] = 2.61707348E+00;
  COFD[50] = -1.23882320E-01;
  COFD[51] = 5.29699107E-03;
  COFD[52] = -1.87135455E+01;
  COFD[53] = 4.83565577E+00;
  COFD[54] = -3.97884540E-01;
  COFD[55] = 1.66048726E-02;
  COFD[56] = -1.25967434E+01;
  COFD[57] = 2.61707348E+00;
  COFD[58] = -1.23882320E-01;
  COFD[59] = 5.29699107E-03;
  COFD[60] = -1.40981003E+01;
  COFD[61] = 3.58073357E+00;
  COFD[62] = -2.47384481E-01;
  COFD[63] = 1.05802446E-02;
  COFD[64] = -1.50357686E+01;
  COFD[65] = 3.23888729E+00;
  COFD[66] = -2.04360339E-01;
  COFD[67] = 8.77381961E-03;
  COFD[68] = -1.37255306E+01;
  COFD[69] = 2.90520527E+00;
  COFD[70] = -1.61320619E-01;
  COFD[71] = 6.92131326E-03;
  COFD[72] = -2.00615459E+01;
  COFD[73] = 5.14847932E+00;
  COFD[74] = -4.33000144E-01;
  COFD[75] = 1.79178388E-02;
  COFD[76] = -1.37461029E+01;
  COFD[77] = 2.90520527E+00;
  COFD[78] = -1.61320619E-01;
  COFD[79] = 6.92131326E-03;
  COFD[80] = -1.50512766E+01;
  COFD[81] = 3.23888729E+00;
  COFD[82] = -2.04360339E-01;
  COFD[83] = 8.77381961E-03;
  COFD[84] = -1.40976610E+01;
  COFD[85] = 3.58073357E+00;
  COFD[86] = -2.47384481E-01;
  COFD[87] = 1.05802446E-02;
  COFD[88] = -1.50284211E+01;
  COFD[89] = 3.23888729E+00;
  COFD[90] = -2.04360339E-01;
  COFD[91] = 8.77381961E-03;
  COFD[92] = -1.37206695E+01;
  COFD[93] = 2.90520527E+00;
  COFD[94] = -1.61320619E-01;
  COFD[95] = 6.92131326E-03;
  COFD[96] = -2.00562865E+01;
  COFD[97] = 5.14847932E+00;
  COFD[98] = -4.33000144E-01;
  COFD[99] = 1.79178388E-02;
  COFD[100] = -1.37410386E+01;
  COFD[101] = 2.90520527E+00;
  COFD[102] = -1.61320619E-01;
  COFD[103] = 6.92131326E-03;
  COFD[104] = -1.50436994E+01;
  COFD[105] = 3.23888729E+00;
  COFD[106] = -2.04360339E-01;
  COFD[107] = 8.77381961E-03;
  COFD[108] = -1.50362352E+01;
  COFD[109] = 3.23888729E+00;
  COFD[110] = -2.04360339E-01;
  COFD[111] = 8.77381961E-03;
  COFD[112] = -1.38036377E+01;
  COFD[113] = 3.44481756E+00;
  COFD[114] = -2.29915883E-01;
  COFD[115] = 9.83156102E-03;
  COFD[116] = -1.47817104E+01;
  COFD[117] = 3.14340518E+00;
  COFD[118] = -1.92305216E-01;
  COFD[119] = 8.26605018E-03;
  COFD[120] = -1.35019447E+01;
  COFD[121] = 2.81023345E+00;
  COFD[122] = -1.48982474E-01;
  COFD[123] = 6.38570411E-03;
  COFD[124] = -2.04407127E+01;
  COFD[125] = 5.25928654E+00;
  COFD[126] = -4.43965665E-01;
  COFD[127] = 1.82614612E-02;
  COFD[128] = -1.35211711E+01;
  COFD[129] = 2.81023345E+00;
  COFD[130] = -1.48982474E-01;
  COFD[131] = 6.38570411E-03;
  COFD[132] = -1.47957380E+01;
  COFD[133] = 3.14340518E+00;
  COFD[134] = -1.92305216E-01;
  COFD[135] = 8.26605018E-03;
  COFD[136] = -1.47888892E+01;
  COFD[137] = 3.14340518E+00;
  COFD[138] = -1.92305216E-01;
  COFD[139] = 8.26605018E-03;
  COFD[140] = -1.45166577E+01;
  COFD[141] = 3.03496144E+00;
  COFD[142] = -1.78250501E-01;
  COFD[143] = 7.65863018E-03;
  COFD[144] = -1.68068840E+01;
  COFD[145] = 4.49459561E+00;
  COFD[146] = -3.57368372E-01;
  COFD[147] = 1.49973964E-02;
  COFD[148] = -1.77594665E+01;
  COFD[149] = 4.16974028E+00;
  COFD[150] = -3.19343721E-01;
  COFD[151] = 1.35141967E-02;
  COFD[152] = -1.64320318E+01;
  COFD[153] = 3.85630842E+00;
  COFD[154] = -2.81677882E-01;
  COFD[155] = 1.20048056E-02;
  COFD[156] = -2.11078916E+01;
  COFD[157] = 5.18901793E+00;
  COFD[158] = -4.06046002E-01;
  COFD[159] = 1.55545837E-02;
  COFD[160] = -1.64542521E+01;
  COFD[161] = 3.85630842E+00;
  COFD[162] = -2.81677882E-01;
  COFD[163] = 1.20048056E-02;
  COFD[164] = -1.77769268E+01;
  COFD[165] = 4.16974028E+00;
  COFD[166] = -3.19343721E-01;
  COFD[167] = 1.35141967E-02;
  COFD[168] = -1.77683871E+01;
  COFD[169] = 4.16974028E+00;
  COFD[170] = -3.19343721E-01;
  COFD[171] = 1.35141967E-02;
  COFD[172] = -1.74265355E+01;
  COFD[173] = 4.04323591E+00;
  COFD[174] = -3.03537064E-01;
  COFD[175] = 1.28536899E-02;
  COFD[176] = -2.07036644E+01;
  COFD[177] = 5.11474619E+00;
  COFD[178] = -4.29215099E-01;
  COFD[179] = 1.77761707E-02;
  COFD[180] = -1.50525894E+01;
  COFD[181] = 3.89298404E+00;
  COFD[182] = -2.85796056E-01;
  COFD[183] = 1.21569953E-02;
  COFD[184] = -1.57210089E+01;
  COFD[185] = 3.53927034E+00;
  COFD[186] = -2.42030429E-01;
  COFD[187] = 1.03498562E-02;
  COFD[188] = -1.44906799E+01;
  COFD[189] = 3.21722472E+00;
  COFD[190] = -2.01630410E-01;
  COFD[191] = 8.65907036E-03;
  COFD[192] = -2.09555340E+01;
  COFD[193] = 5.39128048E+00;
  COFD[194] = -4.50346006E-01;
  COFD[195] = 1.81344459E-02;
  COFD[196] = -1.45057423E+01;
  COFD[197] = 3.21722472E+00;
  COFD[198] = -2.01630410E-01;
  COFD[199] = 8.65907036E-03;
  COFD[200] = -1.57310045E+01;
  COFD[201] = 3.53927034E+00;
  COFD[202] = -2.42030429E-01;
  COFD[203] = 1.03498562E-02;
  COFD[204] = -1.57261343E+01;
  COFD[205] = 3.53927034E+00;
  COFD[206] = -2.42030429E-01;
  COFD[207] = 1.03498562E-02;
  COFD[208] = -1.54384686E+01;
  COFD[209] = 3.42332962E+00;
  COFD[210] = -2.27308586E-01;
  COFD[211] = 9.72599463E-03;
  COFD[212] = -1.84728625E+01;
  COFD[213] = 4.46488097E+00;
  COFD[214] = -3.53839280E-01;
  COFD[215] = 1.48572355E-02;
  COFD[216] = -1.65757445E+01;
  COFD[217] = 3.87411355E+00;
  COFD[218] = -2.83696660E-01;
  COFD[219] = 1.20804390E-02;
  COFD[220] = -1.51055302E+01;
  COFD[221] = 3.90427334E+00;
  COFD[222] = -2.86975741E-01;
  COFD[223] = 1.21963950E-02;
  COFD[224] = -1.57934068E+01;
  COFD[225] = 3.56944560E+00;
  COFD[226] = -2.45928537E-01;
  COFD[227] = 1.05176642E-02;
  COFD[228] = -1.45458253E+01;
  COFD[229] = 3.23748916E+00;
  COFD[230] = -2.04184373E-01;
  COFD[231] = 8.76643180E-03;
  COFD[232] = -2.06534263E+01;
  COFD[233] = 5.32985989E+00;
  COFD[234] = -4.48772093E-01;
  COFD[235] = 1.83048794E-02;
  COFD[236] = -1.45603926E+01;
  COFD[237] = 3.23748916E+00;
  COFD[238] = -2.04184373E-01;
  COFD[239] = 8.76643180E-03;
  COFD[240] = -1.58029711E+01;
  COFD[241] = 3.56944560E+00;
  COFD[242] = -2.45928537E-01;
  COFD[243] = 1.05176642E-02;
  COFD[244] = -1.57983121E+01;
  COFD[245] = 3.56944560E+00;
  COFD[246] = -2.45928537E-01;
  COFD[247] = 1.05176642E-02;
  COFD[248] = -1.54754035E+01;
  COFD[249] = 3.43848838E+00;
  COFD[250] = -2.29139571E-01;
  COFD[251] = 9.79975670E-03;
  COFD[252] = -1.85243373E+01;
  COFD[253] = 4.48602916E+00;
  COFD[254] = -3.56342670E-01;
  COFD[255] = 1.49563031E-02;
  COFD[256] = -1.66155224E+01;
  COFD[257] = 3.88783446E+00;
  COFD[258] = -2.85226681E-01;
  COFD[259] = 1.21364079E-02;
  COFD[260] = -1.66523542E+01;
  COFD[261] = 3.90004702E+00;
  COFD[262] = -2.86536162E-01;
  COFD[263] = 1.21818147E-02;
  COFD[264] = -1.90343096E+01;
  COFD[265] = 5.25125365E+00;
  COFD[266] = -4.43193853E-01;
  COFD[267] = 1.82384132E-02;
  COFD[268] = -2.00364622E+01;
  COFD[269] = 4.95562323E+00;
  COFD[270] = -4.11124731E-01;
  COFD[271] = 1.70893588E-02;
  COFD[272] = -1.86157595E+01;
  COFD[273] = 4.62931384E+00;
  COFD[274] = -3.73882868E-01;
  COFD[275] = 1.56740590E-02;
  COFD[276] = -1.95251722E+01;
  COFD[277] = 4.35574276E+00;
  COFD[278] = -2.75461127E-01;
  COFD[279] = 9.10400737E-03;
  COFD[280] = -1.86385002E+01;
  COFD[281] = 4.62931384E+00;
  COFD[282] = -3.73882868E-01;
  COFD[283] = 1.56740590E-02;
  COFD[284] = -2.00545737E+01;
  COFD[285] = 4.95562323E+00;
  COFD[286] = -4.11124731E-01;
  COFD[287] = 1.70893588E-02;
  COFD[288] = -2.00457126E+01;
  COFD[289] = 4.95562323E+00;
  COFD[290] = -4.11124731E-01;
  COFD[291] = 1.70893588E-02;
  COFD[292] = -1.97633276E+01;
  COFD[293] = 4.86225812E+00;
  COFD[294] = -4.00730398E-01;
  COFD[295] = 1.67050600E-02;
  COFD[296] = -2.18186213E+01;
  COFD[297] = 5.36079360E+00;
  COFD[298] = -4.41575403E-01;
  COFD[299] = 1.75760584E-02;
  COFD[300] = -2.07498117E+01;
  COFD[301] = 5.23566331E+00;
  COFD[302] = -4.41861706E-01;
  COFD[303] = 1.82074176E-02;
  COFD[304] = -2.07802282E+01;
  COFD[305] = 5.24640488E+00;
  COFD[306] = -4.42743660E-01;
  COFD[307] = 1.82257748E-02;
  COFD[308] = -2.06821453E+01;
  COFD[309] = 4.64461282E+00;
  COFD[310] = -3.20253518E-01;
  COFD[311] = 1.12959976E-02;
  COFD[312] = -1.90340895E+01;
  COFD[313] = 5.25125365E+00;
  COFD[314] = -4.43193853E-01;
  COFD[315] = 1.82384132E-02;
  COFD[316] = -2.00321965E+01;
  COFD[317] = 4.95562323E+00;
  COFD[318] = -4.11124731E-01;
  COFD[319] = 1.70893588E-02;
  COFD[320] = -1.86130896E+01;
  COFD[321] = 4.62931384E+00;
  COFD[322] = -3.73882868E-01;
  COFD[323] = 1.56740590E-02;
  COFD[324] = -1.95222583E+01;
  COFD[325] = 4.35574276E+00;
  COFD[326] = -2.75461127E-01;
  COFD[327] = 9.10400737E-03;
  COFD[328] = -1.86357063E+01;
  COFD[329] = 4.62931384E+00;
  COFD[330] = -3.73882868E-01;
  COFD[331] = 1.56740590E-02;
  COFD[332] = -2.00501513E+01;
  COFD[333] = 4.95562323E+00;
  COFD[334] = -4.11124731E-01;
  COFD[335] = 1.70893588E-02;
  COFD[336] = -2.00413675E+01;
  COFD[337] = 4.95562323E+00;
  COFD[338] = -4.11124731E-01;
  COFD[339] = 1.70893588E-02;
  COFD[340] = -1.97593964E+01;
  COFD[341] = 4.86225812E+00;
  COFD[342] = -4.00730398E-01;
  COFD[343] = 1.67050600E-02;
  COFD[344] = -2.18135241E+01;
  COFD[345] = 5.36079360E+00;
  COFD[346] = -4.41575403E-01;
  COFD[347] = 1.75760584E-02;
  COFD[348] = -2.07471363E+01;
  COFD[349] = 5.23566331E+00;
  COFD[350] = -4.41861706E-01;
  COFD[351] = 1.82074176E-02;
  COFD[352] = -2.07776805E+01;
  COFD[353] = 5.24640488E+00;
  COFD[354] = -4.42743660E-01;
  COFD[355] = 1.82257748E-02;
  COFD[356] = -2.06768158E+01;
  COFD[357] = 4.64461282E+00;
  COFD[358] = -3.20253518E-01;
  COFD[359] = 1.12959976E-02;
  COFD[360] = -2.06715426E+01;
  COFD[361] = 4.64461282E+00;
  COFD[362] = -3.20253518E-01;
  COFD[363] = 1.12959976E-02;
  COFD[364] = -1.86540537E+01;
  COFD[365] = 5.13113178E+00;
  COFD[366] = -4.31057255E-01;
  COFD[367] = 1.78452848E-02;
  COFD[368] = -1.97327322E+01;
  COFD[369] = 4.88516462E+00;
  COFD[370] = -4.03318350E-01;
  COFD[371] = 1.68025085E-02;
  COFD[372] = -1.80077223E+01;
  COFD[373] = 4.42955795E+00;
  COFD[374] = -3.49742599E-01;
  COFD[375] = 1.46988082E-02;
  COFD[376] = -1.81103916E+01;
  COFD[377] = 3.70499728E+00;
  COFD[378] = -1.78877958E-01;
  COFD[379] = 4.53208161E-03;
  COFD[380] = -1.80276690E+01;
  COFD[381] = 4.42955795E+00;
  COFD[382] = -3.49742599E-01;
  COFD[383] = 1.46988082E-02;
  COFD[384] = -1.95546863E+01;
  COFD[385] = 4.82291778E+00;
  COFD[386] = -3.96727217E-01;
  COFD[387] = 1.65739526E-02;
  COFD[388] = -1.95474537E+01;
  COFD[389] = 4.82291778E+00;
  COFD[390] = -3.96727217E-01;
  COFD[391] = 1.65739526E-02;
  COFD[392] = -1.95344000E+01;
  COFD[393] = 4.81796374E+00;
  COFD[394] = -3.96283532E-01;
  COFD[395] = 1.65624644E-02;
  COFD[396] = -2.16897126E+01;
  COFD[397] = 5.37865047E+00;
  COFD[398] = -4.46678375E-01;
  COFD[399] = 1.79000800E-02;
  COFD[400] = -2.05420119E+01;
  COFD[401] = 5.19144504E+00;
  COFD[402] = -4.37721654E-01;
  COFD[403] = 1.80898050E-02;
  COFD[404] = -2.03337186E+01;
  COFD[405] = 5.12383213E+00;
  COFD[406] = -4.30237449E-01;
  COFD[407] = 1.78145665E-02;
  COFD[408] = -2.11012040E+01;
  COFD[409] = 4.91560854E+00;
  COFD[410] = -3.62259152E-01;
  COFD[411] = 1.33581151E-02;
  COFD[412] = -2.10970160E+01;
  COFD[413] = 4.91560854E+00;
  COFD[414] = -3.62259152E-01;
  COFD[415] = 1.33581151E-02;
  COFD[416] = -2.04311678E+01;
  COFD[417] = 4.66804312E+00;
  COFD[418] = -3.28153767E-01;
  COFD[419] = 1.18264812E-02;
  COFD[420] = -1.91181533E+01;
  COFD[421] = 5.28322281E+00;
  COFD[422] = -4.46544282E-01;
  COFD[423] = 1.83529759E-02;
  COFD[424] = -2.00414892E+01;
  COFD[425] = 4.99703910E+00;
  COFD[426] = -4.15888209E-01;
  COFD[427] = 1.72721995E-02;
  COFD[428] = -1.86881533E+01;
  COFD[429] = 4.68500059E+00;
  COFD[430] = -3.80751335E-01;
  COFD[431] = 1.59572322E-02;
  COFD[432] = -1.92645869E+01;
  COFD[433] = 4.27154114E+00;
  COFD[434] = -2.62844766E-01;
  COFD[435] = 8.49821218E-03;
  COFD[436] = -1.87078703E+01;
  COFD[437] = 4.68500059E+00;
  COFD[438] = -3.80751335E-01;
  COFD[439] = 1.59572322E-02;
  COFD[440] = -2.00560453E+01;
  COFD[441] = 4.99703910E+00;
  COFD[442] = -4.15888209E-01;
  COFD[443] = 1.72721995E-02;
  COFD[444] = -2.00489366E+01;
  COFD[445] = 4.99703910E+00;
  COFD[446] = -4.15888209E-01;
  COFD[447] = 1.72721995E-02;
  COFD[448] = -1.97588577E+01;
  COFD[449] = 4.89700257E+00;
  COFD[450] = -4.04645232E-01;
  COFD[451] = 1.68520011E-02;
  COFD[452] = -2.16759946E+01;
  COFD[453] = 5.34584190E+00;
  COFD[454] = -4.38360916E-01;
  COFD[455] = 1.73893740E-02;
  COFD[456] = -2.07472359E+01;
  COFD[457] = 5.25696301E+00;
  COFD[458] = -4.43731891E-01;
  COFD[459] = 1.82539399E-02;
  COFD[460] = -2.08015506E+01;
  COFD[461] = 5.27639594E+00;
  COFD[462] = -4.45824041E-01;
  COFD[463] = 1.83280922E-02;
  COFD[464] = -2.04444976E+01;
  COFD[465] = 4.59328586E+00;
  COFD[466] = -3.12258486E-01;
  COFD[467] = 1.09040782E-02;
  COFD[468] = -2.04403930E+01;
  COFD[469] = 4.59328586E+00;
  COFD[470] = -3.12258486E-01;
  COFD[471] = 1.09040782E-02;
  COFD[472] = -2.08477134E+01;
  COFD[473] = 4.84553585E+00;
  COFD[474] = -3.51473548E-01;
  COFD[475] = 1.28299100E-02;
  COFD[476] = -2.02288604E+01;
  COFD[477] = 4.53974274E+00;
  COFD[478] = -3.03956159E-01;
  COFD[479] = 1.04980370E-02;
  COFD[480] = -1.91175895E+01;
  COFD[481] = 5.28322281E+00;
  COFD[482] = -4.46544282E-01;
  COFD[483] = 1.83529759E-02;
  COFD[484] = -2.00326081E+01;
  COFD[485] = 4.99703910E+00;
  COFD[486] = -4.15888209E-01;
  COFD[487] = 1.72721995E-02;
  COFD[488] = -1.86821519E+01;
  COFD[489] = 4.68500059E+00;
  COFD[490] = -3.80751335E-01;
  COFD[491] = 1.59572322E-02;
  COFD[492] = -1.92581159E+01;
  COFD[493] = 4.27154114E+00;
  COFD[494] = -2.62844766E-01;
  COFD[495] = 8.49821218E-03;
  COFD[496] = -1.87016290E+01;
  COFD[497] = 4.68500059E+00;
  COFD[498] = -3.80751335E-01;
  COFD[499] = 1.59572322E-02;
  COFD[500] = -2.00469043E+01;
  COFD[501] = 4.99703910E+00;
  COFD[502] = -4.15888209E-01;
  COFD[503] = 1.72721995E-02;
  COFD[504] = -2.00399235E+01;
  COFD[505] = 4.99703910E+00;
  COFD[506] = -4.15888209E-01;
  COFD[507] = 1.72721995E-02;
  COFD[508] = -1.97505446E+01;
  COFD[509] = 4.89700257E+00;
  COFD[510] = -4.04645232E-01;
  COFD[511] = 1.68520011E-02;
  COFD[512] = -2.16657753E+01;
  COFD[513] = 5.34584190E+00;
  COFD[514] = -4.38360916E-01;
  COFD[515] = 1.73893740E-02;
  COFD[516] = -2.07412238E+01;
  COFD[517] = 5.25696301E+00;
  COFD[518] = -4.43731891E-01;
  COFD[519] = 1.82539399E-02;
  COFD[520] = -2.07957888E+01;
  COFD[521] = 5.27639594E+00;
  COFD[522] = -4.45824041E-01;
  COFD[523] = 1.83280922E-02;
  COFD[524] = -2.04339220E+01;
  COFD[525] = 4.59328586E+00;
  COFD[526] = -3.12258486E-01;
  COFD[527] = 1.09040782E-02;
  COFD[528] = -2.04299029E+01;
  COFD[529] = 4.59328586E+00;
  COFD[530] = -3.12258486E-01;
  COFD[531] = 1.09040782E-02;
  COFD[532] = -2.08389628E+01;
  COFD[533] = 4.84553585E+00;
  COFD[534] = -3.51473548E-01;
  COFD[535] = 1.28299100E-02;
  COFD[536] = -2.02202507E+01;
  COFD[537] = 4.53974274E+00;
  COFD[538] = -3.03956159E-01;
  COFD[539] = 1.04980370E-02;
  COFD[540] = -2.02117867E+01;
  COFD[541] = 4.53974274E+00;
  COFD[542] = -3.03956159E-01;
  COFD[543] = 1.04980370E-02;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 0;
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  COFTD[0] = 0.00000000E+00;
  COFTD[1] = 0.00000000E+00;
  COFTD[2] = 0.00000000E+00;
  COFTD[3] = 0.00000000E+00;
  COFTD[4] = 2.59940609E-01;
  COFTD[5] = 3.24392748E-04;
  COFTD[6] = -1.17235739E-07;
  COFTD[7] = 1.27227394E-11;
  COFTD[8] = 3.00435587E-01;
  COFTD[9] = 2.36328275E-04;
  COFTD[10] = -8.65048792E-08;
  COFTD[11] = 9.54943163E-12;
  COFTD[12] = -9.11848421E-02;
  COFTD[13] = 5.96013078E-04;
  COFTD[14] = -1.87052120E-07;
  COFTD[15] = 1.83713624E-11;
  COFTD[16] = 3.02696259E-01;
  COFTD[17] = 2.38106562E-04;
  COFTD[18] = -8.71557980E-08;
  COFTD[19] = 9.62128774E-12;
  COFTD[20] = 2.60914012E-01;
  COFTD[21] = 3.25607506E-04;
  COFTD[22] = -1.17674753E-07;
  COFTD[23] = 1.27703824E-11;
  COFTD[24] = 2.60441733E-01;
  COFTD[25] = 3.25018127E-04;
  COFTD[26] = -1.17461751E-07;
  COFTD[27] = 1.27472669E-11;
  COFTD[28] = 2.76455605E-01;
  COFTD[29] = 2.99242011E-04;
  COFTD[30] = -1.08652672E-07;
  COFTD[31] = 1.18537377E-11;
  COFTD[32] = 7.83779335E-02;
  COFTD[33] = 5.21952927E-04;
  COFTD[34] = -1.77961532E-07;
  COFTD[35] = 1.84238753E-11;
  COFTD[36] = 1.87847325E-01;
  COFTD[37] = 3.67991333E-04;
  COFTD[38] = -1.30763873E-07;
  COFTD[39] = 1.39662877E-11;
  COFTD[40] = 1.82484967E-01;
  COFTD[41] = 3.68972321E-04;
  COFTD[42] = -1.30950888E-07;
  COFTD[43] = 1.39716000E-11;
  COFTD[44] = -6.63958600E-02;
  COFTD[45] = 6.26480361E-04;
  COFTD[46] = -2.00396346E-07;
  COFTD[47] = 1.99130430E-11;
  COFTD[48] = -6.63361459E-02;
  COFTD[49] = 6.25916926E-04;
  COFTD[50] = -2.00216116E-07;
  COFTD[51] = 1.98951339E-11;
  COFTD[52] = -3.71501155E-02;
  COFTD[53] = 5.97327338E-04;
  COFTD[54] = -1.93940607E-07;
  COFTD[55] = 1.94503299E-11;
  COFTD[56] = -7.08355783E-02;
  COFTD[57] = 6.13741753E-04;
  COFTD[58] = -1.95627357E-07;
  COFTD[59] = 1.93968542E-11;
  COFTD[60] = -7.06703678E-02;
  COFTD[61] = 6.12310318E-04;
  COFTD[62] = -1.95171093E-07;
  COFTD[63] = 1.93516147E-11;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[16];
  amrex::Real SIG[16];
  amrex::Real wt[16];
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

  // species 3: H2O
  // Imported from NIST
  Tci[3] = 647.096000;
  ai[3] = 1e6 * 0.42748 * Rcst * Rcst * Tci[3] * Tci[3] /
          (wt[3] * wt[3] * 220.640000);
  bi[3] = 0.08664 * Rcst * Tci[3] / (wt[3] * 220.640000);
  acentric_i[3] = 0.344300;

  // species 4: OH
  Tci[4] = 1.316 * EPS[4];
  ai[4] = (5.55 * avogadro * avogadro * EPS[4] * boltzmann * 1e-24 * SIG[4] *
           SIG[4] * SIG[4]) /
          (wt[4] * wt[4]);
  bi[4] = 0.855 * avogadro * 1e-24 * SIG[4] * SIG[4] * SIG[4] / (wt[4]);
  acentric_i[4] = 0.0;

  // species 5: H2O2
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

  // species 7: CO
  // Imported from NIST
  Tci[7] = 132.850000;
  ai[7] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[7] * Tci[7] / (wt[7] * wt[7] * 34.940000);
  bi[7] = 0.08664 * Rcst * Tci[7] / (wt[7] * 34.940000);
  acentric_i[7] = 0.045000;

  // species 8: CO2
  // Imported from NIST
  Tci[8] = 304.120000;
  ai[8] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[8] * Tci[8] / (wt[8] * wt[8] * 73.740000);
  bi[8] = 0.08664 * Rcst * Tci[8] / (wt[8] * 73.740000);
  acentric_i[8] = 0.225000;

  // species 9: CH4
  // Imported from NIST
  Tci[9] = 190.560000;
  ai[9] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[9] * Tci[9] / (wt[9] * wt[9] * 45.990000);
  bi[9] = 0.08664 * Rcst * Tci[9] / (wt[9] * 45.990000);
  acentric_i[9] = 0.011000;

  // species 10: CH3
  Tci[10] = 1.316 * EPS[10];
  ai[10] = (5.55 * avogadro * avogadro * EPS[10] * boltzmann * 1e-24 * SIG[10] *
            SIG[10] * SIG[10]) /
           (wt[10] * wt[10]);
  bi[10] = 0.855 * avogadro * 1e-24 * SIG[10] * SIG[10] * SIG[10] / (wt[10]);
  acentric_i[10] = 0.0;

  // species 11: CH3O2H
  Tci[11] = 1.316 * EPS[11];
  ai[11] = (5.55 * avogadro * avogadro * EPS[11] * boltzmann * 1e-24 * SIG[11] *
            SIG[11] * SIG[11]) /
           (wt[11] * wt[11]);
  bi[11] = 0.855 * avogadro * 1e-24 * SIG[11] * SIG[11] * SIG[11] / (wt[11]);
  acentric_i[11] = 0.0;

  // species 12: CH3O2
  Tci[12] = 1.316 * EPS[12];
  ai[12] = (5.55 * avogadro * avogadro * EPS[12] * boltzmann * 1e-24 * SIG[12] *
            SIG[12] * SIG[12]) /
           (wt[12] * wt[12]);
  bi[12] = 0.855 * avogadro * 1e-24 * SIG[12] * SIG[12] * SIG[12] / (wt[12]);
  acentric_i[12] = 0.0;

  // species 13: CH3O
  Tci[13] = 1.316 * EPS[13];
  ai[13] = (5.55 * avogadro * avogadro * EPS[13] * boltzmann * 1e-24 * SIG[13] *
            SIG[13] * SIG[13]) /
           (wt[13] * wt[13]);
  bi[13] = 0.855 * avogadro * 1e-24 * SIG[13] * SIG[13] * SIG[13] / (wt[13]);
  acentric_i[13] = 0.0;

  // species 14: CH2O
  Tci[14] = 1.316 * EPS[14];
  ai[14] = (5.55 * avogadro * avogadro * EPS[14] * boltzmann * 1e-24 * SIG[14] *
            SIG[14] * SIG[14]) /
           (wt[14] * wt[14]);
  bi[14] = 0.855 * avogadro * 1e-24 * SIG[14] * SIG[14] * SIG[14] / (wt[14]);
  acentric_i[14] = 0.0;

  // species 15: HCO
  Tci[15] = 1.316 * EPS[15];
  ai[15] = (5.55 * avogadro * avogadro * EPS[15] * boltzmann * 1e-24 * SIG[15] *
            SIG[15] * SIG[15]) /
           (wt[15] * wt[15]);
  bi[15] = 0.855 * avogadro * 1e-24 * SIG[15] * SIG[15] * SIG[15] / (wt[15]);
  acentric_i[15] = 0.0;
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

  // species 3: H2O
  // Imported from NIST
  sqrtOneOverTc[3] = 3.9311140369715e-02;
  sqrtAsti[3] = 1.3145716516138e+05;
  Bi[3] = 1.1727425465638e+00;
  Fomega[3] = 1.0013577274636e+00;

  // species 4: OH
  // Computed from Lennard-Jones
  sqrtOneOverTc[4] = 9.7460146948181e-02;
  sqrtAsti[4] = 3.9981183985545e+04;
  Bi[4] = 6.2963299076575e-01;
  Fomega[4] = 4.8508000000000e-01;

  // species 5: H2O2
  // Computed from Lennard-Jones
  sqrtOneOverTc[5] = 8.4114315417892e-02;
  sqrtAsti[5] = 3.2660380884830e+04;
  Bi[5] = 6.2594239211036e-01;
  Fomega[5] = 4.8508000000000e-01;

  // species 6: HO2
  // Computed from Lennard-Jones
  sqrtOneOverTc[6] = 8.4114315417892e-02;
  sqrtAsti[6] = 3.3657825710980e+04;
  Bi[6] = 6.4505861132042e-01;
  Fomega[6] = 4.8508000000000e-01;

  // species 7: CO
  // Imported from NIST
  sqrtOneOverTc[7] = 8.6759935530451e-02;
  sqrtAsti[7] = 4.3619324712923e+04;
  Bi[7] = 9.7786303823350e-01;
  Fomega[7] = 5.5459948367500e-01;

  // species 8: CO2
  // Imported from NIST
  sqrtOneOverTc[8] = 5.7342616962522e-02;
  sqrtAsti[8] = 4.3746554457255e+04;
  Bi[8] = 6.7507625063210e-01;
  Fomega[8] = 8.2653709187500e-01;

  // species 9: CH4
  // Imported from NIST
  sqrtOneOverTc[9] = 7.2440948474968e-02;
  sqrtAsti[9] = 9.5215224135411e+04;
  Bi[9] = 1.8605238111914e+00;
  Fomega[9] = 5.0213035482700e-01;

  // species 10: CH3
  // Computed from Lennard-Jones
  sqrtOneOverTc[10] = 7.2642504557751e-02;
  sqrtAsti[10] = 9.8558148656101e+04;
  Bi[10] = 1.8791630452967e+00;
  Fomega[10] = 4.8508000000000e-01;

  // species 11: CH3O2H
  // Computed from Lennard-Jones
  sqrtOneOverTc[11] = 3.9713545161155e-02;
  sqrtAsti[11] = 5.2589905087838e+04;
  Bi[11] = 5.1096183896493e-01;
  Fomega[11] = 4.8508000000000e-01;

  // species 12: CH3O2
  // Computed from Lennard-Jones
  sqrtOneOverTc[12] = 3.9713545161155e-02;
  sqrtAsti[12] = 5.3716999347795e+04;
  Bi[12] = 5.2191265081356e-01;
  Fomega[12] = 4.8508000000000e-01;

  // species 13: CH3O
  // Computed from Lennard-Jones
  sqrtOneOverTc[13] = 4.2687825036676e-02;
  sqrtAsti[13] = 7.7751566794340e+04;
  Bi[13] = 8.3360142526260e-01;
  Fomega[13] = 4.8508000000000e-01;

  // species 14: CH2O
  // Computed from Lennard-Jones
  sqrtOneOverTc[14] = 3.9062261583604e-02;
  sqrtAsti[14] = 8.4274889632487e+04;
  Bi[14] = 7.9341968505345e-01;
  Fomega[14] = 4.8508000000000e-01;

  // species 15: HCO
  // Computed from Lennard-Jones
  sqrtOneOverTc[15] = 3.9062261583604e-02;
  sqrtAsti[15] = 8.7202351509582e+04;
  Bi[15] = 8.2098075206475e-01;
  Fomega[15] = 4.8508000000000e-01;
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
