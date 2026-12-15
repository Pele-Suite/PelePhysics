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
#define H_ID 0
#define H2_ID 1
#define CH2_ID 2
#define CH2_S_ID 3
#define CH3_ID 4
#define O_ID 5
#define CH4_ID 6
#define OH_ID 7
#define H2O_ID 8
#define C2H2_ID 9
#define C2H3_ID 10
#define CO_ID 11
#define C2H4_ID 12
#define HCO_ID 13
#define C2H5_ID 14
#define CH2O_ID 15
#define C2H6_ID 16
#define CH2OH_ID 17
#define CH3O_ID 18
#define O2_ID 19
#define HO2_ID 20
#define H2O2_ID 21
#define CO2_ID 22
#define CH3HCO_ID 23
#define CH3OCH2_ID 24
#define HCOOH_ID 25
#define CH3OCH3_ID 26
#define HOCH2O_ID 27
#define CH3OCO_ID 28
#define CH3OCHO_ID 29
#define CH3OCH2O_ID 30
#define CH3OCH2OH_ID 31
#define OCH2OCHO_ID 32
#define HOCH2OCO_ID 33
#define CH3OCH2O2_ID 34
#define CH2OCH2O2H_ID 35
#define HO2CH2OCHO_ID 36
#define O2CH2OCH2O2H_ID 37
#define N2_ID 38

#define NUM_GAS_ELEMENTS 4    // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 39    // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 175 // Reactions in the homogeneous phase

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
  kk = 39;
  ii = 175;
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
  // columns: C, H, O, N
  static constexpr int table[156] = {
    0, 1, 0, 0, // H
    0, 2, 0, 0, // H2
    1, 2, 0, 0, // CH2
    1, 2, 0, 0, // CH2(S)
    1, 3, 0, 0, // CH3
    0, 0, 1, 0, // O
    1, 4, 0, 0, // CH4
    0, 1, 1, 0, // OH
    0, 2, 1, 0, // H2O
    2, 2, 0, 0, // C2H2
    2, 3, 0, 0, // C2H3
    1, 0, 1, 0, // CO
    2, 4, 0, 0, // C2H4
    1, 1, 1, 0, // HCO
    2, 5, 0, 0, // C2H5
    1, 2, 1, 0, // CH2O
    2, 6, 0, 0, // C2H6
    1, 3, 1, 0, // CH2OH
    1, 3, 1, 0, // CH3O
    0, 0, 2, 0, // O2
    0, 1, 2, 0, // HO2
    0, 2, 2, 0, // H2O2
    1, 0, 2, 0, // CO2
    2, 4, 1, 0, // CH3HCO
    2, 5, 1, 0, // CH3OCH2
    1, 2, 2, 0, // HCOOH
    2, 6, 1, 0, // CH3OCH3
    1, 3, 2, 0, // HOCH2O
    2, 3, 2, 0, // CH3OCO
    2, 4, 2, 0, // CH3OCHO
    2, 5, 2, 0, // CH3OCH2O
    2, 6, 2, 0, // CH3OCH2OH
    2, 3, 3, 0, // OCH2OCHO
    2, 3, 3, 0, // HOCH2OCO
    2, 5, 3, 0, // CH3OCH2O2
    2, 5, 3, 0, // CH2OCH2O2H
    2, 4, 4, 0, // HO2CH2OCHO
    2, 5, 5, 0, // O2CH2OCH2O2H
    0, 0, 0, 2, // N2
  };
  for (int i = 0; i < 156; ++i) {
    ncf[i] = table[i];
  }
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[39] = {
  9.9206349206349209e-01, // H
  4.9603174603174605e-01, // H2
  7.1291081485706148e-02, // CH2
  7.1291081485706148e-02, // CH2(S)
  6.6511473229132020e-02, // CH3
  6.2503906494155881e-02, // O
  6.2332481456086768e-02, // CH4
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.8405407481373381e-02, // C2H2
  3.6974044220956889e-02, // C2H3
  3.5701535166012141e-02, // CO
  3.5645540742853074e-02, // C2H4
  3.4461368805568958e-02, // HCO
  3.4409194136673323e-02, // C2H5
  3.3304469459801506e-02, // CH2O
  3.3255736614566010e-02, // C2H6
  3.2222723464587225e-02, // CH2OH
  3.2222723464587225e-02, // CH3O
  3.1251953247077940e-02, // O2
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  2.2722624917630486e-02, // CO2
  2.2699929630218149e-02, // CH3HCO
  2.2192139544173452e-02, // CH3OCH2
  2.1727322107550247e-02, // HCOOH
  2.1706570578914237e-02, // CH3OCH3
  2.1261667339952800e-02, // HOCH2O
  1.6936521915859360e-02, // CH3OCO
  1.6652234729900753e-02, // CH3OCHO
  1.6377333770062234e-02, // CH3OCH2O
  1.6111361732293612e-02, // CH3OCH2OH
  1.3325693269192329e-02, // OCH2OCHO
  1.3325693269192329e-02, // HOCH2OCO
  1.2977069518161409e-02, // CH3OCH2O2
  1.2977069518161409e-02, // CH2OCH2O2H
  1.0863661053775123e-02, // HO2CH2OCHO
  9.1695168581567444e-03, // O2CH2OCH2O2H
  3.5696437495537948e-02, // N2
};
#endif
const amrex::Real h_global_imw[39] = {
  9.9206349206349209e-01, // H
  4.9603174603174605e-01, // H2
  7.1291081485706148e-02, // CH2
  7.1291081485706148e-02, // CH2(S)
  6.6511473229132020e-02, // CH3
  6.2503906494155881e-02, // O
  6.2332481456086768e-02, // CH4
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.8405407481373381e-02, // C2H2
  3.6974044220956889e-02, // C2H3
  3.5701535166012141e-02, // CO
  3.5645540742853074e-02, // C2H4
  3.4461368805568958e-02, // HCO
  3.4409194136673323e-02, // C2H5
  3.3304469459801506e-02, // CH2O
  3.3255736614566010e-02, // C2H6
  3.2222723464587225e-02, // CH2OH
  3.2222723464587225e-02, // CH3O
  3.1251953247077940e-02, // O2
  3.0297521662727988e-02, // HO2
  2.9399658963956014e-02, // H2O2
  2.2722624917630486e-02, // CO2
  2.2699929630218149e-02, // CH3HCO
  2.2192139544173452e-02, // CH3OCH2
  2.1727322107550247e-02, // HCOOH
  2.1706570578914237e-02, // CH3OCH3
  2.1261667339952800e-02, // HOCH2O
  1.6936521915859360e-02, // CH3OCO
  1.6652234729900753e-02, // CH3OCHO
  1.6377333770062234e-02, // CH3OCH2O
  1.6111361732293612e-02, // CH3OCH2OH
  1.3325693269192329e-02, // OCH2OCHO
  1.3325693269192329e-02, // HOCH2OCO
  1.2977069518161409e-02, // CH3OCH2O2
  1.2977069518161409e-02, // CH2OCH2O2H
  1.0863661053775123e-02, // HO2CH2OCHO
  9.1695168581567444e-03, // O2CH2OCH2O2H
  3.5696437495537948e-02, // N2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[39] = {
  1.0080000000000000e+00, // H
  2.0160000000000000e+00, // H2
  1.4026999999999999e+01, // CH2
  1.4026999999999999e+01, // CH2(S)
  1.5035000000000000e+01, // CH3
  1.5999000000000001e+01, // O
  1.6042999999999999e+01, // CH4
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  2.6037999999999997e+01, // C2H2
  2.7045999999999999e+01, // C2H3
  2.8009999999999998e+01, // CO
  2.8053999999999998e+01, // C2H4
  2.9018000000000001e+01, // HCO
  2.9061999999999998e+01, // C2H5
  3.0026000000000000e+01, // CH2O
  3.0070000000000000e+01, // C2H6
  3.1033999999999999e+01, // CH2OH
  3.1033999999999999e+01, // CH3O
  3.1998000000000001e+01, // O2
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  4.4009000000000000e+01, // CO2
  4.4052999999999997e+01, // CH3HCO
  4.5061000000000000e+01, // CH3OCH2
  4.6024999999999999e+01, // HCOOH
  4.6069000000000003e+01, // CH3OCH3
  4.7033000000000001e+01, // HOCH2O
  5.9043999999999997e+01, // CH3OCO
  6.0052000000000000e+01, // CH3OCHO
  6.1060000000000002e+01, // CH3OCH2O
  6.2067999999999998e+01, // CH3OCH2OH
  7.5043000000000006e+01, // OCH2OCHO
  7.5043000000000006e+01, // HOCH2OCO
  7.7058999999999997e+01, // CH3OCH2O2
  7.7058999999999997e+01, // CH2OCH2O2H
  9.2049999999999997e+01, // HO2CH2OCHO
  1.0905700000000000e+02, // O2CH2OCH2O2H
  2.8013999999999999e+01, // N2
};
#endif
const amrex::Real h_global_mw[39] = {
  1.0080000000000000e+00, // H
  2.0160000000000000e+00, // H2
  1.4026999999999999e+01, // CH2
  1.4026999999999999e+01, // CH2(S)
  1.5035000000000000e+01, // CH3
  1.5999000000000001e+01, // O
  1.6042999999999999e+01, // CH4
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  2.6037999999999997e+01, // C2H2
  2.7045999999999999e+01, // C2H3
  2.8009999999999998e+01, // CO
  2.8053999999999998e+01, // C2H4
  2.9018000000000001e+01, // HCO
  2.9061999999999998e+01, // C2H5
  3.0026000000000000e+01, // CH2O
  3.0070000000000000e+01, // C2H6
  3.1033999999999999e+01, // CH2OH
  3.1033999999999999e+01, // CH3O
  3.1998000000000001e+01, // O2
  3.3006000000000000e+01, // HO2
  3.4014000000000003e+01, // H2O2
  4.4009000000000000e+01, // CO2
  4.4052999999999997e+01, // CH3HCO
  4.5061000000000000e+01, // CH3OCH2
  4.6024999999999999e+01, // HCOOH
  4.6069000000000003e+01, // CH3OCH3
  4.7033000000000001e+01, // HOCH2O
  5.9043999999999997e+01, // CH3OCO
  6.0052000000000000e+01, // CH3OCHO
  6.1060000000000002e+01, // CH3OCH2O
  6.2067999999999998e+01, // CH3OCH2OH
  7.5043000000000006e+01, // OCH2OCHO
  7.5043000000000006e+01, // HOCH2OCO
  7.7058999999999997e+01, // CH3OCH2O2
  7.7058999999999997e+01, // CH2OCH2O2H
  9.2049999999999997e+01, // HO2CH2OCHO
  1.0905700000000000e+02, // O2CH2OCH2O2H
  2.8013999999999999e+01, // N2
};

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

//  all the inverse molecular weights, from imw()
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  for (int i = 0; i < 39; ++i) {
    imw_new[i] = imw(i);
  }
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

//  all the molecular weights, from mw()
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_mw(amrex::Real* mw_new)
{
  for (int i = 0; i < 39; ++i) {
    mw_new[i] = mw(i);
  }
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
  species[0] = +(+2.500000000000000e+00 - Shift); // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    species[26] = +(+5.680974470000000e+00 - Shift) +
                  T * (-5.394347510000000e-03 +
                       T * (6.494727500000000e-05 +
                            T * (-8.050653180000000e-08 +
                                 T * (3.274740180000000e-11)))); // CH3OCH3
  } else {
    species[26] = +(+8.308155460000000e-01 - Shift) +
                  T * (2.691732630000000e-02 +
                       T * (-1.388747770000000e-05 +
                            T * (3.475150790000000e-09 +
                                 T * (-3.417067840000000e-13)))); // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    species[17] = +(+4.611979200000000e+00 - Shift) +
                  T * (-3.120376000000000e-03 +
                       T * (3.553168000000000e-05 +
                            T * (-4.937939800000000e-08 +
                                 T * (2.202724700000000e-11)))); // CH2OH
  } else {
    species[17] = +(+3.746910300000000e+00 - Shift) +
                  T * (8.864612100000000e-03 +
                       T * (-4.258072200000000e-06 +
                            T * (1.008804000000000e-09 +
                                 T * (-9.450156100000000e-14)))); // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    species[1] = +(+3.298124000000000e+00 - Shift) +
                 T * (8.249442000000000e-04 +
                      T * (-8.143015000000000e-07 +
                           T * (-9.475433999999999e-11 +
                                T * (4.134872000000000e-13)))); // H2
    species[2] = +(+3.762678670000000e+00 - Shift) +
                 T * (9.688721430000000e-04 +
                      T * (2.794898410000000e-06 +
                           T * (-3.850911530000000e-09 +
                                T * (1.687417190000000e-12)))); // CH2
    species[3] = +(+4.198604110000000e+00 - Shift) +
                 T * (-2.366614190000000e-03 +
                      T * (8.232962200000000e-06 +
                           T * (-6.688159810000000e-09 +
                                T * (1.943147370000000e-12)))); // CH2(S)
    species[4] = +(+3.657179700000000e+00 - Shift) +
                 T * (2.126597900000000e-03 +
                      T * (5.458388300000000e-06 +
                           T * (-6.618100300000000e-09 +
                                T * (2.465707400000000e-12)))); // CH3
    species[5] =
      +(+2.946429000000000e+00 - Shift) +
      T *
        (-1.638166000000000e-03 +
         T * (2.421032000000000e-06 +
              T * (-1.602843000000000e-09 + T * (3.890696000000000e-13)))); // O
    species[6] = +(+7.787415000000000e-01 - Shift) +
                 T * (1.747668000000000e-02 +
                      T * (-2.783409000000000e-05 +
                           T * (3.049708000000000e-08 +
                                T * (-1.223931000000000e-11)))); // CH4
    species[7] =
      +(+4.125305610000000e+00 - Shift) +
      T *
        (-3.225449390000000e-03 +
         T * (6.527646910000000e-06 + T * (-5.798536430000000e-09 +
                                           T * (2.062373790000000e-12)))); // OH
    species[8] = +(+3.386842000000000e+00 - Shift) +
                 T * (3.474982000000000e-03 +
                      T * (-6.354696000000000e-06 +
                           T * (6.968581000000000e-09 +
                                T * (-2.506588000000000e-12)))); // H2O
    species[9] = +(+8.086810940000000e-01 - Shift) +
                 T * (2.336156290000000e-02 +
                      T * (-3.551718150000000e-05 +
                           T * (2.801524370000000e-08 +
                                T * (-8.500729740000000e-12)))); // C2H2
    species[10] = +(+3.212466450000000e+00 - Shift) +
                  T * (1.514791620000000e-03 +
                       T * (2.592094120000000e-05 +
                            T * (-3.576578470000000e-08 +
                                 T * (1.471508730000000e-11)))); // C2H3
    species[11] = +(+3.262452000000000e+00 - Shift) +
                  T * (1.511941000000000e-03 +
                       T * (-3.881755000000000e-06 +
                            T * (5.581944000000000e-09 +
                                 T * (-2.474951000000000e-12)))); // CO
    species[12] = +(+3.959201480000000e+00 - Shift) +
                  T * (-7.570522470000000e-03 +
                       T * (5.709902920000000e-05 +
                            T * (-6.915887530000000e-08 +
                                 T * (2.698843730000000e-11)))); // C2H4
    species[13] = +(+2.898330000000000e+00 - Shift) +
                  T * (6.199147000000000e-03 +
                       T * (-9.623084000000001e-06 +
                            T * (1.089825000000000e-08 +
                                 T * (-4.574885000000000e-12)))); // HCO
    species[14] = +(+4.305858000000000e+00 - Shift) +
                  T * (-4.183363800000000e-03 +
                       T * (4.970727000000000e-05 +
                            T * (-5.990587400000000e-08 +
                                 T * (2.304847800000000e-11)))); // C2H5
    species[16] = +(+1.462539000000000e+00 - Shift) +
                  T * (1.549467000000000e-02 +
                       T * (5.780507000000000e-06 +
                            T * (-1.257832000000000e-08 +
                                 T * (4.586267000000000e-12)))); // C2H6
    species[18] = +(+2.106204000000000e+00 - Shift) +
                  T * (7.216595000000000e-03 +
                       T * (5.338472000000000e-06 +
                            T * (-7.377636000000000e-09 +
                                 T * (2.075611000000000e-12)))); // CH3O
    species[19] = +(+3.212936000000000e+00 - Shift) +
                  T * (1.127486000000000e-03 +
                       T * (-5.756150000000000e-07 +
                            T * (1.313877000000000e-09 +
                                 T * (-8.768554000000000e-13)))); // O2
    species[20] = +(+4.301798010000000e+00 - Shift) +
                  T * (-4.749120510000000e-03 +
                       T * (2.115828910000000e-05 +
                            T * (-2.427638940000000e-08 +
                                 T * (9.292251240000000e-12)))); // HO2
    species[21] = +(+3.388754000000000e+00 - Shift) +
                  T * (6.569226000000000e-03 +
                       T * (-1.485013000000000e-07 +
                            T * (-4.625806000000000e-09 +
                                 T * (2.471515000000000e-12)))); // H2O2
    species[22] = +(+2.275725000000000e+00 - Shift) +
                  T * (9.922072000000001e-03 +
                       T * (-1.040911000000000e-05 +
                            T * (6.866687000000000e-09 +
                                 T * (-2.117280000000000e-12)))); // CO2
    species[23] = +(+4.729459500000000e+00 - Shift) +
                  T * (-3.193285800000000e-03 +
                       T * (4.753492100000000e-05 +
                            T * (-5.745861100000000e-08 +
                                 T * (2.193111200000000e-11)))); // CH3HCO
    species[38] = +(+3.298677000000000e+00 - Shift) +
                  T * (1.408240000000000e-03 +
                       T * (-3.963222000000000e-06 +
                            T * (5.641515000000000e-09 +
                                 T * (-2.444855000000000e-12)))); // N2
  } else {
    species[1] = +(+2.991423000000000e+00 - Shift) +
                 T * (7.000644000000001e-04 +
                      T * (-5.633829000000000e-08 +
                           T * (-9.231578000000000e-12 +
                                T * (1.582752000000000e-15)))); // H2
    species[2] = +(+2.874101130000000e+00 - Shift) +
                 T * (3.656392920000000e-03 +
                      T * (-1.408945970000000e-06 +
                           T * (2.601795490000000e-10 +
                                T * (-1.877275670000000e-14)))); // CH2
    species[3] = +(+2.292038420000000e+00 - Shift) +
                 T * (4.655886370000000e-03 +
                      T * (-2.011919470000000e-06 +
                           T * (4.179060000000000e-10 +
                                T * (-3.397163650000000e-14)))); // CH2(S)
    species[4] = +(+2.978120600000000e+00 - Shift) +
                 T * (5.797852000000000e-03 +
                      T * (-1.975580000000000e-06 +
                           T * (3.072979000000000e-10 +
                                T * (-1.791741600000000e-14)))); // CH3
    species[5] =
      +(+2.542060000000000e+00 - Shift) +
      T *
        (-2.755062000000000e-05 +
         T * (-3.102803000000000e-09 +
              T * (4.551067000000000e-12 + T * (-4.368052000000000e-16)))); // O
    species[6] = +(+1.683479000000000e+00 - Shift) +
                 T * (1.023724000000000e-02 +
                      T * (-3.875129000000000e-06 +
                           T * (6.785585000000000e-10 +
                                T * (-4.503423000000000e-14)))); // CH4
    species[7] = +(+2.864728860000000e+00 - Shift) +
                 T * (1.056504480000000e-03 +
                      T * (-2.590827580000000e-07 +
                           T * (3.052186740000000e-11 +
                                T * (-1.331958760000000e-15)))); // OH
    species[8] = +(+2.672146000000000e+00 - Shift) +
                 T * (3.056293000000000e-03 +
                      T * (-8.730260000000000e-07 +
                           T * (1.200996000000000e-10 +
                                T * (-6.391618000000000e-15)))); // H2O
    species[9] = +(+4.147569640000000e+00 - Shift) +
                 T * (5.961666640000000e-03 +
                      T * (-2.372948520000000e-06 +
                           T * (4.674121710000000e-10 +
                                T * (-3.612352130000000e-14)))); // C2H2
    species[10] = +(+3.016724000000000e+00 - Shift) +
                  T * (1.033022920000000e-02 +
                       T * (-4.680823490000000e-06 +
                            T * (1.017632880000000e-09 +
                                 T * (-8.626070410000000e-14)))); // C2H3
    species[11] = +(+3.025078000000000e+00 - Shift) +
                  T * (1.442689000000000e-03 +
                       T * (-5.630828000000000e-07 +
                            T * (1.018581000000000e-10 +
                                 T * (-6.910952000000000e-15)))); // CO
    species[12] = +(+2.036111160000000e+00 - Shift) +
                  T * (1.464541510000000e-02 +
                       T * (-6.710779150000000e-06 +
                            T * (1.472229230000000e-09 +
                                 T * (-1.257060610000000e-13)))); // C2H4
    species[13] = +(+3.557271000000000e+00 - Shift) +
                  T * (3.345573000000000e-03 +
                       T * (-1.335006000000000e-06 +
                            T * (2.470573000000000e-10 +
                                 T * (-1.713851000000000e-14)))); // HCO
    species[14] = +(+4.287881400000000e+00 - Shift) +
                  T * (1.243389300000000e-02 +
                       T * (-4.413911900000000e-06 +
                            T * (7.065410200000000e-10 +
                                 T * (-4.203513600000000e-14)))); // C2H5
    species[16] = +(+4.825938000000000e+00 - Shift) +
                  T * (1.384043000000000e-02 +
                       T * (-4.557259000000000e-06 +
                            T * (6.724967000000000e-10 +
                                 T * (-3.598161000000000e-14)))); // C2H6
    species[18] = +(+3.770800000000000e+00 - Shift) +
                  T * (7.871497000000000e-03 +
                       T * (-2.656384000000000e-06 +
                            T * (3.944431000000000e-10 +
                                 T * (-2.112616000000000e-14)))); // CH3O
    species[19] = +(+3.697578000000000e+00 - Shift) +
                  T * (6.135197000000000e-04 +
                       T * (-1.258842000000000e-07 +
                            T * (1.775281000000000e-11 +
                                 T * (-1.136435000000000e-15)))); // O2
    species[20] = +(+4.017210900000000e+00 - Shift) +
                  T * (2.239820130000000e-03 +
                       T * (-6.336581500000000e-07 +
                            T * (1.142463700000000e-10 +
                                 T * (-1.079085350000000e-14)))); // HO2
    species[21] = +(+4.573167000000000e+00 - Shift) +
                  T * (4.336136000000000e-03 +
                       T * (-1.474689000000000e-06 +
                            T * (2.348904000000000e-10 +
                                 T * (-1.431654000000000e-14)))); // H2O2
    species[22] = +(+4.453623000000000e+00 - Shift) +
                  T * (3.140169000000000e-03 +
                       T * (-1.278411000000000e-06 +
                            T * (2.393997000000000e-10 +
                                 T * (-1.669033000000000e-14)))); // CO2
    species[23] = +(+5.404110800000000e+00 - Shift) +
                  T * (1.172305900000000e-02 +
                       T * (-4.226313700000000e-06 +
                            T * (6.837245100000000e-10 +
                                 T * (-4.098486300000000e-14)))); // CH3HCO
    species[38] = +(+2.926640000000000e+00 - Shift) +
                  T * (1.487977000000000e-03 +
                       T * (-5.684761000000000e-07 +
                            T * (1.009704000000000e-10 +
                                 T * (-6.753351000000000e-15)))); // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    species[15] = +(+2.696261200000000e+00 - Shift) +
                  T * (4.926142300000000e-03 +
                       T * (8.282649400000000e-07 +
                            T * (-5.503819600000000e-10 +
                                 T * (-3.961032600000000e-13)))); // CH2O
  } else {
    species[15] = +(+5.148190500000000e+00 - Shift) +
                  T * (2.867801600000000e-03 +
                       T * (-2.378263300000000e-07 +
                            T * (-1.611130300000000e-10 +
                                 T * (2.856673500000000e-14)))); // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    species[28] = +(+3.941991590000000e+00 - Shift) +
                  T * (2.434348840000000e-02 +
                       T * (-1.655955600000000e-05 +
                            T * (4.585374110000000e-09 +
                                 T * (-3.317957080000000e-13)))); // CH3OCO
  } else {
    species[28] = +(+1.308776000000000e+01 - Shift) +
                  T * (4.535449500000000e-03 +
                       T * (-1.650963640000000e-06 +
                            T * (2.671972770000000e-10 +
                                 T * (-1.595768630000000e-14)))); // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    species[24] = +(+2.913274150000000e+00 - Shift) +
                  T * (2.033646590000000e-02 +
                       T * (-9.597123420000001e-06 +
                            T * (2.074785250000000e-09 +
                                 T * (-1.713433620000000e-13)))); // CH3OCH2
    species[25] = +(+1.435481850000000e+00 - Shift) +
                  T * (1.633630160000000e-02 +
                       T * (-1.062574210000000e-05 +
                            T * (3.321329770000000e-09 +
                                 T * (-4.021761030000000e-13)))); // HCOOH
  } else {
    species[24] = +(+8.171378420000000e+00 - Shift) +
                  T * (1.100861810000000e-02 +
                       T * (-3.823522770000000e-06 +
                            T * (5.996372020000000e-10 +
                                 T * (-3.503175130000000e-14)))); // CH3OCH2
    species[25] = +(+6.687330130000000e+00 - Shift) +
                  T * (5.142893680000000e-03 +
                       T * (-1.822385130000000e-06 +
                            T * (2.897191630000000e-10 +
                                 T * (-1.708921990000000e-14)))); // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    species[36] = +(+3.479357030000000e+00 - Shift) +
                  T * (4.029523920000000e-02 +
                       T * (-3.301092960000000e-05 +
                            T * (1.343601170000000e-08 +
                                 T * (-2.186015800000000e-12)))); // HO2CH2OCHO
  } else {
    species[36] = +(+1.645842980000000e+01 - Shift) +
                  T * (8.526835110000000e-03 +
                       T * (-3.041135000000000e-06 +
                            T * (4.855969080000000e-10 +
                                 T * (-2.873163340000000e-14)))); // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    species[34] = +(+2.210296120000000e+00 - Shift) +
                  T * (3.688774540000000e-02 +
                       T * (-2.825615550000000e-05 +
                            T * (1.157305330000000e-08 +
                                 T * (-1.971304700000000e-12)))); // CH3OCH2O2
  } else {
    species[34] = +(+1.242497290000000e+01 - Shift) +
                  T * (1.187059860000000e-02 +
                       T * (-4.079065320000000e-06 +
                            T * (6.353108090000000e-10 +
                                 T * (-3.694278670000000e-14)))); // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    species[35] = +(+2.528955070000000e+00 - Shift) +
                  T * (4.241282900000000e-02 +
                       T * (-3.734063860000000e-05 +
                            T * (1.666393330000000e-08 +
                                 T * (-2.964433120000000e-12)))); // CH2OCH2O2H
  } else {
    species[35] = +(+1.511917830000000e+01 - Shift) +
                  T * (9.237188830000000e-03 +
                       T * (-3.191275050000000e-06 +
                            T * (4.991146780000000e-10 +
                                 T * (-2.911624880000000e-14)))); // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    species[37] =
      +(+1.996405510000000e+00 - Shift) +
      T * (5.832262320000000e-02 +
           T * (-5.532597780000000e-05 +
                T * (2.598105400000000e-08 +
                     T * (-4.771410050000000e-12)))); // O2CH2OCH2O2H
  } else {
    species[37] =
      +(+1.920380460000000e+01 - Shift) +
      T * (1.043948410000000e-02 +
           T * (-3.605829390000000e-06 +
                T * (5.637928430000000e-10 +
                     T * (-3.288072140000000e-14)))); // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    species[27] = +(+4.111831450000000e+00 - Shift) +
                  T * (7.538506970000000e-03 +
                       T * (3.773373700000000e-06 +
                            T * (-5.387460050000000e-09 +
                                 T * (1.456158870000000e-12)))); // HOCH2O
  } else {
    species[27] = +(+6.395215150000000e+00 - Shift) +
                  T * (7.436730430000000e-03 +
                       T * (-2.504223540000000e-06 +
                            T * (3.848797120000000e-10 +
                                 T * (-2.217786890000000e-14)))); // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    species[32] = +(+5.196908370000000e+00 - Shift) +
                  T * (1.588397230000000e-02 +
                       T * (3.535405470000000e-07 +
                            T * (-6.104569230000000e-09 +
                                 T * (1.946618010000000e-12)))); // OCH2OCHO
  } else {
    species[32] = +(+1.202339160000000e+01 - Shift) +
                  T * (8.112626590000000e-03 +
                       T * (-2.913564620000000e-06 +
                            T * (4.673403840000000e-10 +
                                 T * (-2.773755250000000e-14)))); // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    species[33] = +(+6.081808010000000e+00 - Shift) +
                  T * (1.287683590000000e-02 +
                       T * (2.044194180000000e-06 +
                            T * (-6.101549210000000e-09 +
                                 T * (1.798205590000000e-12)))); // HOCH2OCO
  } else {
    species[33] = +(+1.137373910000000e+01 - Shift) +
                  T * (8.176638980000000e-03 +
                       T * (-2.920340210000000e-06 +
                            T * (4.666956160000000e-10 +
                                 T * (-2.762768230000000e-14)))); // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    species[29] = +(+3.088397830000000e+00 - Shift) +
                  T * (2.037600480000000e-02 +
                       T * (-6.847770400000000e-06 +
                            T * (-7.281862030000000e-10 +
                                 T * (5.621302160000000e-13)))); // CH3OCHO
  } else {
    species[29] = +(+8.691235180000000e+00 - Shift) +
                  T * (1.155031220000000e-02 +
                       T * (-4.277824860000000e-06 +
                            T * (7.025330590000000e-10 +
                                 T * (-4.243335520000000e-14)))); // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    species[30] = +(+3.258893390000000e+00 - Shift) +
                  T * (2.221463590000000e-02 +
                       T * (-7.785563400000001e-06 +
                            T * (-2.414841580000000e-10 +
                                 T * (4.519144960000000e-13)))); // CH3OCH2O
  } else {
    species[30] = +(+8.602618450000000e+00 - Shift) +
                  T * (1.357721950000000e-02 +
                       T * (-4.846616020000000e-06 +
                            T * (7.777661930000000e-10 +
                                 T * (-4.626336240000000e-14)))); // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    species[31] = +(+3.158518760000000e+00 - Shift) +
                  T * (2.443257510000000e-02 +
                       T * (-8.669847840000000e-06 +
                            T * (-5.933193279999999e-11 +
                                 T * (4.364000030000000e-13)))); // CH3OCH2OH
  } else {
    species[31] = +(+8.709815700000000e+00 - Shift) +
                  T * (1.536023720000000e-02 +
                       T * (-5.410037880000000e-06 +
                            T * (8.605734460000000e-10 +
                                 T * (-5.088197520000000e-14)))); // CH3OCH2OH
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
  species[0] = +2.547163000000000e+04 * invT +
               (+2.960117600000000e+00 - Shift) -
               2.500000000000000e+00 * logT; // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    species[26] = -2.397554550000000e+04 * invT +
                  (+6.317929965999999e+00 - Shift) -
                  5.680974470000000e+00 * logT +
                  T * (2.697173755000000e-03 +
                       T * (-1.082454583333333e-05 +
                            T * (6.708877650000000e-09 +
                                 T * (-1.637370090000000e-12)))); // CH3OCH3
  } else {
    species[26] = -2.341209750000000e+04 * invT +
                  (-1.938662045400000e+01 - Shift) -
                  8.308155460000000e-01 * logT +
                  T * (-1.345866315000000e-02 +
                       T * (2.314579616666667e-06 +
                            T * (-2.895958991666667e-10 +
                                 T * (1.708533920000000e-14)))); // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    species[17] = -3.604073400000000e+03 * invT +
                  (+1.776839300000000e+00 - Shift) -
                  4.611979200000000e+00 * logT +
                  T * (1.560188000000000e-03 +
                       T * (-5.921946666666667e-06 +
                            T * (4.114949833333334e-09 +
                                 T * (-1.101362350000000e-12)))); // CH2OH
  } else {
    species[17] = -3.666482400000000e+03 * invT +
                  (-1.681199200000000e+00 - Shift) -
                  3.746910300000000e+00 * logT +
                  T * (-4.432306050000000e-03 +
                       T * (7.096787000000000e-07 +
                            T * (-8.406699999999999e-11 +
                                 T * (4.725078050000000e-15)))); // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    species[1] = -1.012521000000000e+03 * invT +
                 (+6.592218000000000e+00 - Shift) -
                 3.298124000000000e+00 * logT +
                 T * (-4.124721000000000e-04 +
                      T * (1.357169166666667e-07 +
                           T * (7.896194999999999e-12 +
                                T * (-2.067436000000000e-14)))); // H2
    species[2] = +4.600404010000000e+04 * invT +
                 (+2.200146820000000e+00 - Shift) -
                 3.762678670000000e+00 * logT +
                 T * (-4.844360715000000e-04 +
                      T * (-4.658164016666667e-07 +
                           T * (3.209092941666667e-10 +
                                T * (-8.437085950000000e-14)))); // CH2
    species[3] = +5.049681630000000e+04 * invT +
                 (+4.967723077000000e+00 - Shift) -
                 4.198604110000000e+00 * logT +
                 T * (1.183307095000000e-03 +
                      T * (-1.372160366666667e-06 +
                           T * (5.573466508333334e-10 +
                                T * (-9.715736850000000e-14)))); // CH2(S)
    species[4] = +1.642271600000000e+04 * invT +
                 (+1.983644300000000e+00 - Shift) -
                 3.657179700000000e+00 * logT +
                 T * (-1.063298950000000e-03 +
                      T * (-9.097313833333333e-07 +
                           T * (5.515083583333334e-10 +
                                T * (-1.232853700000000e-13)))); // CH3
    species[5] =
      +2.914764000000000e+04 * invT + (-1.756599999999997e-02 - Shift) -
      2.946429000000000e+00 * logT +
      T *
        (8.190830000000000e-04 +
         T * (-4.035053333333333e-07 +
              T * (1.335702500000000e-10 + T * (-1.945348000000000e-14)))); // O
    species[6] = -9.825228999999999e+03 * invT +
                 (-1.294344850000000e+01 - Shift) -
                 7.787415000000000e-01 * logT +
                 T * (-8.738340000000001e-03 +
                      T * (4.639015000000000e-06 +
                           T * (-2.541423333333333e-09 +
                                T * (6.119655000000000e-13)))); // CH4
    species[7] = +3.346309130000000e+03 * invT +
                 (+4.815738570000000e+00 - Shift) -
                 4.125305610000000e+00 * logT +
                 T * (1.612724695000000e-03 +
                      T * (-1.087941151666667e-06 +
                           T * (4.832113691666666e-10 +
                                T * (-1.031186895000000e-13)))); // OH
    species[8] = -3.020811000000000e+04 * invT +
                 (+7.966090000000001e-01 - Shift) -
                 3.386842000000000e+00 * logT +
                 T * (-1.737491000000000e-03 +
                      T * (1.059116000000000e-06 +
                           T * (-5.807150833333333e-10 +
                                T * (1.253294000000000e-13)))); // H2O
    species[9] = +2.642898070000000e+04 * invT +
                 (-1.313102400600000e+01 - Shift) -
                 8.086810940000000e-01 * logT +
                 T * (-1.168078145000000e-02 +
                      T * (5.919530250000000e-06 +
                           T * (-2.334603641666667e-09 +
                                T * (4.250364870000000e-13)))); // C2H2
    species[10] = +3.485984680000000e+04 * invT +
                  (-5.298073800000000e+00 - Shift) -
                  3.212466450000000e+00 * logT +
                  T * (-7.573958100000000e-04 +
                       T * (-4.320156866666666e-06 +
                            T * (2.980482058333333e-09 +
                                 T * (-7.357543650000000e-13)))); // C2H3
    species[11] =
      -1.431054000000000e+04 * invT + (-1.586445000000000e+00 - Shift) -
      3.262452000000000e+00 * logT +
      T *
        (-7.559705000000000e-04 +
         T * (6.469591666666667e-07 + T * (-4.651620000000000e-10 +
                                           T * (1.237475500000000e-13)))); // CO
    species[12] = +5.089775930000000e+03 * invT +
                  (-1.381294799999999e-01 - Shift) -
                  3.959201480000000e+00 * logT +
                  T * (3.785261235000000e-03 +
                       T * (-9.516504866666667e-06 +
                            T * (5.763239608333333e-09 +
                                 T * (-1.349421865000000e-12)))); // C2H4
    species[13] = +4.159922000000000e+03 * invT +
                  (-6.085284000000000e+00 - Shift) -
                  2.898330000000000e+00 * logT +
                  T * (-3.099573500000000e-03 +
                       T * (1.603847333333333e-06 +
                            T * (-9.081875000000000e-10 +
                                 T * (2.287442500000000e-13)))); // HCO
    species[14] = +1.284171400000000e+04 * invT +
                  (-4.041656000000007e-01 - Shift) -
                  4.305858000000000e+00 * logT +
                  T * (2.091681900000000e-03 +
                       T * (-8.284545000000000e-06 +
                            T * (4.992156166666666e-09 +
                                 T * (-1.152423900000000e-12)))); // C2H5
    species[16] = -1.123918000000000e+04 * invT +
                  (-1.296975100000000e+01 - Shift) -
                  1.462539000000000e+00 * logT +
                  T * (-7.747335000000000e-03 +
                       T * (-9.634178333333333e-07 +
                            T * (1.048193333333333e-09 +
                                 T * (-2.293133500000000e-13)))); // C2H6
    species[18] = +9.786011000000000e+02 * invT +
                  (-1.104597600000000e+01 - Shift) -
                  2.106204000000000e+00 * logT +
                  T * (-3.608297500000000e-03 +
                       T * (-8.897453333333333e-07 +
                            T * (6.148030000000000e-10 +
                                 T * (-1.037805500000000e-13)))); // CH3O
    species[19] =
      -1.005249000000000e+03 * invT + (-2.821802000000000e+00 - Shift) -
      3.212936000000000e+00 * logT +
      T *
        (-5.637430000000000e-04 +
         T * (9.593583333333333e-08 + T * (-1.094897500000000e-10 +
                                           T * (4.384277000000000e-14)))); // O2
    species[20] = +2.948080400000000e+02 * invT +
                  (+5.851355599999999e-01 - Shift) -
                  4.301798010000000e+00 * logT +
                  T * (2.374560255000000e-03 +
                       T * (-3.526381516666666e-06 +
                            T * (2.023032450000000e-09 +
                                 T * (-4.646125620000001e-13)))); // HO2
    species[21] = -1.766315000000000e+04 * invT +
                  (-3.396609000000000e+00 - Shift) -
                  3.388754000000000e+00 * logT +
                  T * (-3.284613000000000e-03 +
                       T * (2.475021666666666e-08 +
                            T * (3.854838333333333e-10 +
                                 T * (-1.235757500000000e-13)))); // H2O2
    species[22] = -4.837314000000000e+04 * invT +
                  (-7.912765000000000e+00 - Shift) -
                  2.275725000000000e+00 * logT +
                  T * (-4.961036000000000e-03 +
                       T * (1.734851666666667e-06 +
                            T * (-5.722239166666667e-10 +
                                 T * (1.058640000000000e-13)))); // CO2
    species[23] = -2.157287800000000e+04 * invT +
                  (+6.264436000000000e-01 - Shift) -
                  4.729459500000000e+00 * logT +
                  T * (1.596642900000000e-03 +
                       T * (-7.922486833333334e-06 +
                            T * (4.788217583333333e-09 +
                                 T * (-1.096555600000000e-12)))); // CH3HCO
    species[38] =
      -1.020900000000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T *
        (-7.041200000000000e-04 +
         T * (6.605369999999999e-07 + T * (-4.701262500000001e-10 +
                                           T * (1.222427500000000e-13)))); // N2
  } else {
    species[1] = -8.350340000000000e+02 * invT +
                 (+4.346533000000000e+00 - Shift) -
                 2.991423000000000e+00 * logT +
                 T * (-3.500322000000000e-04 +
                      T * (9.389715000000000e-09 +
                           T * (7.692981666666667e-13 +
                                T * (-7.913760000000000e-17)))); // H2
    species[2] = +4.626360400000000e+04 * invT +
                 (-3.297092110000000e+00 - Shift) -
                 2.874101130000000e+00 * logT +
                 T * (-1.828196460000000e-03 +
                      T * (2.348243283333333e-07 +
                           T * (-2.168162908333333e-11 +
                                T * (9.386378350000000e-16)))); // CH2
    species[3] = +5.092599970000000e+04 * invT +
                 (-6.334463270000000e+00 - Shift) -
                 2.292038420000000e+00 * logT +
                 T * (-2.327943185000000e-03 +
                      T * (3.353199116666667e-07 +
                           T * (-3.482550000000000e-11 +
                                T * (1.698581825000000e-15)))); // CH2(S)
    species[4] = +1.650951300000000e+04 * invT +
                 (-1.744359300000000e+00 - Shift) -
                 2.978120600000000e+00 * logT +
                 T * (-2.898926000000000e-03 +
                      T * (3.292633333333333e-07 +
                           T * (-2.560815833333334e-11 +
                                T * (8.958708000000000e-16)))); // CH3
    species[5] =
      +2.923080000000000e+04 * invT + (-2.378248000000000e+00 - Shift) -
      2.542060000000000e+00 * logT +
      T *
        (1.377531000000000e-05 +
         T * (5.171338333333333e-10 +
              T * (-3.792555833333334e-13 + T * (2.184026000000000e-17)))); // O
    species[6] = -1.008079000000000e+04 * invT +
                 (-7.939916000000000e+00 - Shift) -
                 1.683479000000000e+00 * logT +
                 T * (-5.118620000000000e-03 +
                      T * (6.458548333333333e-07 +
                           T * (-5.654654166666667e-11 +
                                T * (2.251711500000000e-15)))); // CH4
    species[7] =
      +3.683628750000000e+03 * invT + (-2.836911870000000e+00 - Shift) -
      2.864728860000000e+00 * logT +
      T *
        (-5.282522400000000e-04 +
         T * (4.318045966666667e-08 + T * (-2.543488950000000e-12 +
                                           T * (6.659793800000000e-17)))); // OH
    species[8] = -2.989921000000000e+04 * invT +
                 (-4.190671000000000e+00 - Shift) -
                 2.672146000000000e+00 * logT +
                 T * (-1.528146500000000e-03 +
                      T * (1.455043333333333e-07 +
                           T * (-1.000830000000000e-11 +
                                T * (3.195809000000000e-16)))); // H2O
    species[9] = +2.593599920000000e+04 * invT +
                 (+5.377850850000001e+00 - Shift) -
                 4.147569640000000e+00 * logT +
                 T * (-2.980833320000000e-03 +
                      T * (3.954914200000000e-07 +
                           T * (-3.895101425000000e-11 +
                                T * (1.806176065000000e-15)))); // C2H2
    species[10] = +3.461287390000000e+04 * invT +
                  (-4.770599780000000e+00 - Shift) -
                  3.016724000000000e+00 * logT +
                  T * (-5.165114600000000e-03 +
                       T * (7.801372483333333e-07 +
                            T * (-8.480274000000000e-11 +
                                 T * (4.313035205000000e-15)))); // C2H3
    species[11] =
      -1.426835000000000e+04 * invT + (-3.083140000000000e+00 - Shift) -
      3.025078000000000e+00 * logT +
      T *
        (-7.213445000000000e-04 +
         T * (9.384713333333334e-08 + T * (-8.488174999999999e-12 +
                                           T * (3.455476000000000e-16)))); // CO
    species[12] = +4.939886140000000e+03 * invT +
                  (-8.269258140000002e+00 - Shift) -
                  2.036111160000000e+00 * logT +
                  T * (-7.322707550000000e-03 +
                       T * (1.118463191666667e-06 +
                            T * (-1.226857691666667e-10 +
                                 T * (6.285303050000000e-15)))); // C2H4
    species[13] = +3.916324000000000e+03 * invT +
                  (-1.995028000000000e+00 - Shift) -
                  3.557271000000000e+00 * logT +
                  T * (-1.672786500000000e-03 +
                       T * (2.225010000000000e-07 +
                            T * (-2.058810833333333e-11 +
                                 T * (8.569255000000000e-16)))); // HCO
    species[14] = +1.205645500000000e+04 * invT +
                  (+3.441855570000000e+00 - Shift) -
                  4.287881400000000e+00 * logT +
                  T * (-6.216946500000000e-03 +
                       T * (7.356519833333333e-07 +
                            T * (-5.887841833333334e-11 +
                                 T * (2.101756800000000e-15)))); // C2H5
    species[16] = -1.271779000000000e+04 * invT +
                  (+1.006544500000000e+01 - Shift) -
                  4.825938000000000e+00 * logT +
                  T * (-6.920215000000000e-03 +
                       T * (7.595431666666667e-07 +
                            T * (-5.604139166666666e-11 +
                                 T * (1.799080500000000e-15)))); // C2H6
    species[18] = +1.278325000000000e+02 * invT +
                  (+8.412250000000001e-01 - Shift) -
                  3.770800000000000e+00 * logT +
                  T * (-3.935748500000000e-03 +
                       T * (4.427306666666667e-07 +
                            T * (-3.287025833333333e-11 +
                                 T * (1.056308000000000e-15)))); // CH3O
    species[19] =
      -1.233930000000000e+03 * invT + (+5.084119999999999e-01 - Shift) -
      3.697578000000000e+00 * logT +
      T *
        (-3.067598500000000e-04 +
         T * (2.098070000000000e-08 + T * (-1.479400833333333e-12 +
                                           T * (5.682175000000001e-17)))); // O2
    species[20] = +1.118567130000000e+02 * invT +
                  (+2.321087500000001e-01 - Shift) -
                  4.017210900000000e+00 * logT +
                  T * (-1.119910065000000e-03 +
                       T * (1.056096916666667e-07 +
                            T * (-9.520530833333334e-12 +
                                 T * (5.395426750000000e-16)))); // HO2
    species[21] = -1.800696000000000e+04 * invT +
                  (+4.072030000000000e+00 - Shift) -
                  4.573167000000000e+00 * logT +
                  T * (-2.168068000000000e-03 +
                       T * (2.457815000000000e-07 +
                            T * (-1.957420000000000e-11 +
                                 T * (7.158270000000000e-16)))); // H2O2
    species[22] = -4.896696000000000e+04 * invT +
                  (+5.409018900000000e+00 - Shift) -
                  4.453623000000000e+00 * logT +
                  T * (-1.570084500000000e-03 +
                       T * (2.130685000000000e-07 +
                            T * (-1.994997500000000e-11 +
                                 T * (8.345165000000000e-16)))); // CO2
    species[23] = -2.259312200000000e+04 * invT +
                  (+8.884902499999999e+00 - Shift) -
                  5.404110800000000e+00 * logT +
                  T * (-5.861529500000000e-03 +
                       T * (7.043856166666666e-07 +
                            T * (-5.697704250000000e-11 +
                                 T * (2.049243150000000e-15)))); // CH3HCO
    species[38] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T *
        (-7.439885000000000e-04 +
         T * (9.474601666666666e-08 + T * (-8.414199999999999e-12 +
                                           T * (3.376675500000000e-16)))); // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    species[15] = -1.497079300000000e+04 * invT +
                  (-6.773498699999999e+00 - Shift) -
                  2.696261200000000e+00 * logT +
                  T * (-2.463071150000000e-03 +
                       T * (-1.380441566666667e-07 +
                            T * (4.586516333333333e-11 +
                                 T * (1.980516300000000e-14)))); // CH2O
  } else {
    species[15] = -1.623017300000000e+04 * invT +
                  (+1.026957180000000e+01 - Shift) -
                  5.148190500000000e+00 * logT +
                  T * (-1.433900800000000e-03 +
                       T * (3.963772166666667e-08 +
                            T * (1.342608583333333e-11 +
                                 T * (-1.428336750000000e-15)))); // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    species[28] = -2.144048290000000e+04 * invT +
                  (-1.275344461000000e+01 - Shift) -
                  3.941991590000000e+00 * logT +
                  T * (-1.217174420000000e-02 +
                       T * (2.759926000000000e-06 +
                            T * (-3.821145091666667e-10 +
                                 T * (1.658978540000000e-14)))); // CH3OCO
  } else {
    species[28] = -2.466164000000000e+04 * invT +
                  (+4.587916509999999e+01 - Shift) -
                  1.308776000000000e+01 * logT +
                  T * (-2.267724750000000e-03 +
                       T * (2.751606066666667e-07 +
                            T * (-2.226643975000000e-11 +
                                 T * (7.978843150000000e-16)))); // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    species[24] = -1.188442400000000e+03 * invT +
                  (-8.693407550000000e+00 - Shift) -
                  2.913274150000000e+00 * logT +
                  T * (-1.016823295000000e-02 +
                       T * (1.599520570000000e-06 +
                            T * (-1.728987708333334e-10 +
                                 T * (8.567168100000000e-15)))); // CH3OCH2
    species[25] = -4.646165040000000e+04 * invT +
                  (-1.585309795000000e+01 - Shift) -
                  1.435481850000000e+00 * logT +
                  T * (-8.168150799999999e-03 +
                       T * (1.770957016666667e-06 +
                            T * (-2.767774808333333e-10 +
                                 T * (2.010880515000000e-14)))); // HCOOH
  } else {
    species[24] = -3.419416050000000e+03 * invT +
                  (+2.603646402000000e+01 - Shift) -
                  8.171378420000000e+00 * logT +
                  T * (-5.504309050000000e-03 +
                       T * (6.372537950000000e-07 +
                            T * (-4.996976683333333e-11 +
                                 T * (1.751587565000000e-15)))); // CH3OCH2
    species[25] = -4.839954000000000e+04 * invT +
                  (+1.799780993000000e+01 - Shift) -
                  6.687330130000000e+00 * logT +
                  T * (-2.571446840000000e-03 +
                       T * (3.037308550000000e-07 +
                            T * (-2.414326358333334e-11 +
                                 T * (8.544609950000001e-16)))); // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    species[36] = -5.806299340000000e+04 * invT +
                  (-1.177278217000000e+01 - Shift) -
                  3.479357030000000e+00 * logT +
                  T * (-2.014761960000000e-02 +
                       T * (5.501821600000000e-06 +
                            T * (-1.119667641666667e-09 +
                                 T * (1.093007900000000e-13)))); // HO2CH2OCHO
  } else {
    species[36] = -6.239596080000000e+04 * invT +
                  (+7.035084370000000e+01 - Shift) -
                  1.645842980000000e+01 * logT +
                  T * (-4.263417555000000e-03 +
                       T * (5.068558333333334e-07 +
                            T * (-4.046640900000000e-11 +
                                 T * (1.436581670000000e-15)))); // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    species[34] = -1.949409400000000e+04 * invT +
                  (-1.693606398000000e+01 - Shift) -
                  2.210296120000000e+00 * logT +
                  T * (-1.844387270000000e-02 +
                       T * (4.709359250000000e-06 +
                            T * (-9.644211083333333e-10 +
                                 T * (9.856523500000001e-14)))); // CH3OCH2O2
  } else {
    species[34] = -2.296792380000000e+04 * invT +
                  (+4.779898740000000e+01 - Shift) -
                  1.242497290000000e+01 * logT +
                  T * (-5.935299300000000e-03 +
                       T * (6.798442200000000e-07 +
                            T * (-5.294256741666666e-11 +
                                 T * (1.847139335000000e-15)))); // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    species[35] = -1.442933060000000e+04 * invT +
                  (-1.516097003000000e+01 - Shift) -
                  2.528955070000000e+00 * logT +
                  T * (-2.120641450000000e-02 +
                       T * (6.223439766666667e-06 +
                            T * (-1.388661108333333e-09 +
                                 T * (1.482216560000000e-13)))); // CH2OCH2O2H
  } else {
    species[35] = -1.841148670000000e+04 * invT +
                  (+6.368984010000000e+01 - Shift) -
                  1.511917830000000e+01 * logT +
                  T * (-4.618594415000000e-03 +
                       T * (5.318791750000000e-07 +
                            T * (-4.159288983333333e-11 +
                                 T * (1.455812440000000e-15)))); // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    species[37] = -3.276287420000000e+04 * invT +
                  (-2.242509499000000e+01 - Shift) -
                  1.996405510000000e+00 * logT +
                  T * (-2.916131160000000e-02 +
                       T * (9.220996300000001e-06 +
                            T * (-2.165087833333333e-09 +
                                 T * (2.385705025000000e-13)))); // O2CH2OCH2O2H
  } else {
    species[37] = -3.792070550000000e+04 * invT +
                  (+8.438853190000000e+01 - Shift) -
                  1.920380460000000e+01 * logT +
                  T * (-5.219742050000000e-03 +
                       T * (6.009715650000000e-07 +
                            T * (-4.698273691666667e-11 +
                                 T * (1.644036070000000e-15)))); // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    species[27] = -2.344145460000000e+04 * invT +
                  (-2.701988440000000e+00 - Shift) -
                  4.111831450000000e+00 * logT +
                  T * (-3.769253485000000e-03 +
                       T * (-6.288956166666667e-07 +
                            T * (4.489550041666667e-10 +
                                 T * (-7.280794350000000e-14)))); // HOCH2O
  } else {
    species[27] = -2.475003850000000e+04 * invT +
                  (+1.368812362000000e+01 - Shift) -
                  6.395215150000000e+00 * logT +
                  T * (-3.718365215000000e-03 +
                       T * (4.173705900000000e-07 +
                            T * (-3.207330933333334e-11 +
                                 T * (1.108893445000000e-15)))); // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    species[32] = -4.022427920000000e+04 * invT +
                  (-9.195499099999997e-01 - Shift) -
                  5.196908370000000e+00 * logT +
                  T * (-7.941986150000000e-03 +
                       T * (-5.892342450000000e-08 +
                            T * (5.087141025000000e-10 +
                                 T * (-9.733090050000001e-14)))); // OCH2OCHO
  } else {
    species[32] = -4.336472310000000e+04 * invT +
                  (+4.539257250000000e+01 - Shift) -
                  1.202339160000000e+01 * logT +
                  T * (-4.056313295000000e-03 +
                       T * (4.855941033333334e-07 +
                            T * (-3.894503200000000e-11 +
                                 T * (1.386877625000000e-15)))); // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    species[33] = -4.395261830000000e+04 * invT +
                  (+3.541263520000000e+00 - Shift) -
                  6.081808010000000e+00 * logT +
                  T * (-6.438417950000000e-03 +
                       T * (-3.406990300000000e-07 +
                            T * (5.084624341666666e-10 +
                                 T * (-8.991027950000001e-14)))); // HOCH2OCO
  } else {
    species[33] = -4.655757430000000e+04 * invT +
                  (+3.997726560000000e+01 - Shift) -
                  1.137373910000000e+01 * logT +
                  T * (-4.088319490000000e-03 +
                       T * (4.867233683333334e-07 +
                            T * (-3.889130133333334e-11 +
                                 T * (1.381384115000000e-15)))); // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    species[29] = -4.418551670000000e+04 * invT +
                  (-9.448074070000001e+00 - Shift) -
                  3.088397830000000e+00 * logT +
                  T * (-1.018800240000000e-02 +
                       T * (1.141295066666667e-06 +
                            T * (6.068218358333333e-11 +
                                 T * (-2.810651080000000e-14)))); // CH3OCHO
  } else {
    species[29] = -4.643647690000000e+04 * invT +
                  (+2.762138298000000e+01 - Shift) -
                  8.691235180000000e+00 * logT +
                  T * (-5.775156100000000e-03 +
                       T * (7.129708100000000e-07 +
                            T * (-5.854442158333334e-11 +
                                 T * (2.121667760000000e-15)))); // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    species[30] = -1.923772120000000e+04 * invT +
                  (-9.109113510000000e+00 - Shift) -
                  3.258893390000000e+00 * logT +
                  T * (-1.110731795000000e-02 +
                       T * (1.297593900000000e-06 +
                            T * (2.012367983333334e-11 +
                                 T * (-2.259572480000000e-14)))); // CH3OCH2O
  } else {
    species[30] = -2.137624440000000e+04 * invT +
                  (+2.618012075000000e+01 - Shift) -
                  8.602618450000000e+00 * logT +
                  T * (-6.788609750000000e-03 +
                       T * (8.077693366666668e-07 +
                            T * (-6.481384941666667e-11 +
                                 T * (2.313168120000000e-15)))); // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    species[31] = -4.544888990000000e+04 * invT +
                  (-9.892604739999999e+00 - Shift) -
                  3.158518760000000e+00 * logT +
                  T * (-1.221628755000000e-02 +
                       T * (1.444974640000000e-06 +
                            T * (4.944327733333333e-12 +
                                 T * (-2.182000015000000e-14)))); // CH3OCH2OH
  } else {
    species[31] = -4.766071150000000e+04 * invT +
                  (+2.673248590000000e+01 - Shift) -
                  8.709815700000000e+00 * logT +
                  T * (-7.680118600000000e-03 +
                       T * (9.016729800000000e-07 +
                            T * (-7.171445383333333e-11 +
                                 T * (2.544098760000000e-15)))); // CH3OCH2OH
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
  species[0] =
    +(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT; // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    species[26] = +(+5.680974470000000e+00 - Shift) -
                  2.397554550000000e+04 * invT +
                  T * (-2.697173755000000e-03 +
                       T * (2.164909166666667e-05 +
                            T * (-2.012663295000000e-08 +
                                 T * (6.549480360000000e-12)))); // CH3OCH3
  } else {
    species[26] = +(+8.308155460000000e-01 - Shift) -
                  2.341209750000000e+04 * invT +
                  T * (1.345866315000000e-02 +
                       T * (-4.629159233333333e-06 +
                            T * (8.687876975000000e-10 +
                                 T * (-6.834135680000000e-14)))); // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    species[17] = +(+4.611979200000000e+00 - Shift) -
                  3.604073400000000e+03 * invT +
                  T * (-1.560188000000000e-03 +
                       T * (1.184389333333333e-05 +
                            T * (-1.234484950000000e-08 +
                                 T * (4.405449400000000e-12)))); // CH2OH
  } else {
    species[17] = +(+3.746910300000000e+00 - Shift) -
                  3.666482400000000e+03 * invT +
                  T * (4.432306050000000e-03 +
                       T * (-1.419357400000000e-06 +
                            T * (2.522010000000000e-10 +
                                 T * (-1.890031220000000e-14)))); // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    species[1] =
      +(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
      T *
        (4.124721000000000e-04 + T * (-2.714338333333333e-07 +
                                      T * (-2.368858500000000e-11 +
                                           T * (8.269744000000000e-14)))); // H2
    species[2] = +(+3.762678670000000e+00 - Shift) +
                 4.600404010000000e+04 * invT +
                 T * (4.844360715000000e-04 +
                      T * (9.316328033333334e-07 +
                           T * (-9.627278825000001e-10 +
                                T * (3.374834380000000e-13)))); // CH2
    species[3] = +(+4.198604110000000e+00 - Shift) +
                 5.049681630000000e+04 * invT +
                 T * (-1.183307095000000e-03 +
                      T * (2.744320733333333e-06 +
                           T * (-1.672039952500000e-09 +
                                T * (3.886294740000000e-13)))); // CH2(S)
    species[4] = +(+3.657179700000000e+00 - Shift) +
                 1.642271600000000e+04 * invT +
                 T * (1.063298950000000e-03 +
                      T * (1.819462766666667e-06 +
                           T * (-1.654525075000000e-09 +
                                T * (4.931414800000000e-13)))); // CH3
    species[5] =
      +(+2.946429000000000e+00 - Shift) + 2.914764000000000e+04 * invT +
      T *
        (-8.190830000000000e-04 +
         T * (8.070106666666666e-07 +
              T * (-4.007107500000000e-10 + T * (7.781392000000000e-14)))); // O
    species[6] = +(+7.787415000000000e-01 - Shift) -
                 9.825228999999999e+03 * invT +
                 T * (8.738340000000001e-03 +
                      T * (-9.278030000000000e-06 +
                           T * (7.624269999999999e-09 +
                                T * (-2.447862000000000e-12)))); // CH4
    species[7] =
      +(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
      T *
        (-1.612724695000000e-03 +
         T * (2.175882303333333e-06 + T * (-1.449634107500000e-09 +
                                           T * (4.124747580000000e-13)))); // OH
    species[8] = +(+3.386842000000000e+00 - Shift) -
                 3.020811000000000e+04 * invT +
                 T * (1.737491000000000e-03 +
                      T * (-2.118232000000000e-06 +
                           T * (1.742145250000000e-09 +
                                T * (-5.013176000000001e-13)))); // H2O
    species[9] = +(+8.086810940000000e-01 - Shift) +
                 2.642898070000000e+04 * invT +
                 T * (1.168078145000000e-02 +
                      T * (-1.183906050000000e-05 +
                           T * (7.003810925000000e-09 +
                                T * (-1.700145948000000e-12)))); // C2H2
    species[10] = +(+3.212466450000000e+00 - Shift) +
                  3.485984680000000e+04 * invT +
                  T * (7.573958100000000e-04 +
                       T * (8.640313733333333e-06 +
                            T * (-8.941446175000000e-09 +
                                 T * (2.943017460000000e-12)))); // C2H3
    species[11] = +(+3.262452000000000e+00 - Shift) -
                  1.431054000000000e+04 * invT +
                  T * (7.559705000000000e-04 +
                       T * (-1.293918333333333e-06 +
                            T * (1.395486000000000e-09 +
                                 T * (-4.949902000000000e-13)))); // CO
    species[12] = +(+3.959201480000000e+00 - Shift) +
                  5.089775930000000e+03 * invT +
                  T * (-3.785261235000000e-03 +
                       T * (1.903300973333333e-05 +
                            T * (-1.728971882500000e-08 +
                                 T * (5.397687460000000e-12)))); // C2H4
    species[13] = +(+2.898330000000000e+00 - Shift) +
                  4.159922000000000e+03 * invT +
                  T * (3.099573500000000e-03 +
                       T * (-3.207694666666667e-06 +
                            T * (2.724562500000000e-09 +
                                 T * (-9.149770000000001e-13)))); // HCO
    species[14] = +(+4.305858000000000e+00 - Shift) +
                  1.284171400000000e+04 * invT +
                  T * (-2.091681900000000e-03 +
                       T * (1.656909000000000e-05 +
                            T * (-1.497646850000000e-08 +
                                 T * (4.609695600000000e-12)))); // C2H5
    species[16] = +(+1.462539000000000e+00 - Shift) -
                  1.123918000000000e+04 * invT +
                  T * (7.747335000000000e-03 +
                       T * (1.926835666666667e-06 +
                            T * (-3.144580000000000e-09 +
                                 T * (9.172533999999999e-13)))); // C2H6
    species[18] = +(+2.106204000000000e+00 - Shift) +
                  9.786011000000000e+02 * invT +
                  T * (3.608297500000000e-03 +
                       T * (1.779490666666667e-06 +
                            T * (-1.844409000000000e-09 +
                                 T * (4.151222000000000e-13)))); // CH3O
    species[19] = +(+3.212936000000000e+00 - Shift) -
                  1.005249000000000e+03 * invT +
                  T * (5.637430000000000e-04 +
                       T * (-1.918716666666667e-07 +
                            T * (3.284692500000000e-10 +
                                 T * (-1.753710800000000e-13)))); // O2
    species[20] = +(+4.301798010000000e+00 - Shift) +
                  2.948080400000000e+02 * invT +
                  T * (-2.374560255000000e-03 +
                       T * (7.052763033333333e-06 +
                            T * (-6.069097350000000e-09 +
                                 T * (1.858450248000000e-12)))); // HO2
    species[21] = +(+3.388754000000000e+00 - Shift) -
                  1.766315000000000e+04 * invT +
                  T * (3.284613000000000e-03 +
                       T * (-4.950043333333333e-08 +
                            T * (-1.156451500000000e-09 +
                                 T * (4.943029999999999e-13)))); // H2O2
    species[22] = +(+2.275725000000000e+00 - Shift) -
                  4.837314000000000e+04 * invT +
                  T * (4.961036000000000e-03 +
                       T * (-3.469703333333333e-06 +
                            T * (1.716671750000000e-09 +
                                 T * (-4.234560000000000e-13)))); // CO2
    species[23] = +(+4.729459500000000e+00 - Shift) -
                  2.157287800000000e+04 * invT +
                  T * (-1.596642900000000e-03 +
                       T * (1.584497366666667e-05 +
                            T * (-1.436465275000000e-08 +
                                 T * (4.386222400000000e-12)))); // CH3HCO
    species[38] = +(+3.298677000000000e+00 - Shift) -
                  1.020900000000000e+03 * invT +
                  T * (7.041200000000000e-04 +
                       T * (-1.321074000000000e-06 +
                            T * (1.410378750000000e-09 +
                                 T * (-4.889710000000001e-13)))); // N2
  } else {
    species[1] =
      +(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
      T *
        (3.500322000000000e-04 + T * (-1.877943000000000e-08 +
                                      T * (-2.307894500000000e-12 +
                                           T * (3.165504000000000e-16)))); // H2
    species[2] = +(+2.874101130000000e+00 - Shift) +
                 4.626360400000000e+04 * invT +
                 T * (1.828196460000000e-03 +
                      T * (-4.696486566666667e-07 +
                           T * (6.504488725000000e-11 +
                                T * (-3.754551340000000e-15)))); // CH2
    species[3] = +(+2.292038420000000e+00 - Shift) +
                 5.092599970000000e+04 * invT +
                 T * (2.327943185000000e-03 +
                      T * (-6.706398233333333e-07 +
                           T * (1.044765000000000e-10 +
                                T * (-6.794327300000000e-15)))); // CH2(S)
    species[4] = +(+2.978120600000000e+00 - Shift) +
                 1.650951300000000e+04 * invT +
                 T * (2.898926000000000e-03 +
                      T * (-6.585266666666667e-07 +
                           T * (7.682447500000000e-11 +
                                T * (-3.583483200000000e-15)))); // CH3
    species[5] =
      +(+2.542060000000000e+00 - Shift) + 2.923080000000000e+04 * invT +
      T *
        (-1.377531000000000e-05 +
         T * (-1.034267666666667e-09 +
              T * (1.137766750000000e-12 + T * (-8.736104000000000e-17)))); // O
    species[6] = +(+1.683479000000000e+00 - Shift) -
                 1.008079000000000e+04 * invT +
                 T * (5.118620000000000e-03 +
                      T * (-1.291709666666667e-06 +
                           T * (1.696396250000000e-10 +
                                T * (-9.006846000000001e-15)))); // CH4
    species[7] = +(+2.864728860000000e+00 - Shift) +
                 3.683628750000000e+03 * invT +
                 T * (5.282522400000000e-04 +
                      T * (-8.636091933333334e-08 +
                           T * (7.630466850000000e-12 +
                                T * (-2.663917520000000e-16)))); // OH
    species[8] = +(+2.672146000000000e+00 - Shift) -
                 2.989921000000000e+04 * invT +
                 T * (1.528146500000000e-03 +
                      T * (-2.910086666666667e-07 +
                           T * (3.002490000000000e-11 +
                                T * (-1.278323600000000e-15)))); // H2O
    species[9] = +(+4.147569640000000e+00 - Shift) +
                 2.593599920000000e+04 * invT +
                 T * (2.980833320000000e-03 +
                      T * (-7.909828400000000e-07 +
                           T * (1.168530427500000e-10 +
                                T * (-7.224704260000000e-15)))); // C2H2
    species[10] = +(+3.016724000000000e+00 - Shift) +
                  3.461287390000000e+04 * invT +
                  T * (5.165114600000000e-03 +
                       T * (-1.560274496666667e-06 +
                            T * (2.544082200000000e-10 +
                                 T * (-1.725214082000000e-14)))); // C2H3
    species[11] = +(+3.025078000000000e+00 - Shift) -
                  1.426835000000000e+04 * invT +
                  T * (7.213445000000000e-04 +
                       T * (-1.876942666666667e-07 +
                            T * (2.546452500000000e-11 +
                                 T * (-1.382190400000000e-15)))); // CO
    species[12] = +(+2.036111160000000e+00 - Shift) +
                  4.939886140000000e+03 * invT +
                  T * (7.322707550000000e-03 +
                       T * (-2.236926383333334e-06 +
                            T * (3.680573075000000e-10 +
                                 T * (-2.514121220000000e-14)))); // C2H4
    species[13] = +(+3.557271000000000e+00 - Shift) +
                  3.916324000000000e+03 * invT +
                  T * (1.672786500000000e-03 +
                       T * (-4.450020000000000e-07 +
                            T * (6.176432500000000e-11 +
                                 T * (-3.427702000000000e-15)))); // HCO
    species[14] = +(+4.287881400000000e+00 - Shift) +
                  1.205645500000000e+04 * invT +
                  T * (6.216946500000000e-03 +
                       T * (-1.471303966666667e-06 +
                            T * (1.766352550000000e-10 +
                                 T * (-8.407027200000001e-15)))); // C2H5
    species[16] = +(+4.825938000000000e+00 - Shift) -
                  1.271779000000000e+04 * invT +
                  T * (6.920215000000000e-03 +
                       T * (-1.519086333333333e-06 +
                            T * (1.681241750000000e-10 +
                                 T * (-7.196322000000000e-15)))); // C2H6
    species[18] = +(+3.770800000000000e+00 - Shift) +
                  1.278325000000000e+02 * invT +
                  T * (3.935748500000000e-03 +
                       T * (-8.854613333333334e-07 +
                            T * (9.861077500000000e-11 +
                                 T * (-4.225232000000000e-15)))); // CH3O
    species[19] = +(+3.697578000000000e+00 - Shift) -
                  1.233930000000000e+03 * invT +
                  T * (3.067598500000000e-04 +
                       T * (-4.196140000000000e-08 +
                            T * (4.438202500000000e-12 +
                                 T * (-2.272870000000000e-16)))); // O2
    species[20] = +(+4.017210900000000e+00 - Shift) +
                  1.118567130000000e+02 * invT +
                  T * (1.119910065000000e-03 +
                       T * (-2.112193833333333e-07 +
                            T * (2.856159250000000e-11 +
                                 T * (-2.158170700000000e-15)))); // HO2
    species[21] = +(+4.573167000000000e+00 - Shift) -
                  1.800696000000000e+04 * invT +
                  T * (2.168068000000000e-03 +
                       T * (-4.915630000000000e-07 +
                            T * (5.872259999999999e-11 +
                                 T * (-2.863308000000000e-15)))); // H2O2
    species[22] = +(+4.453623000000000e+00 - Shift) -
                  4.896696000000000e+04 * invT +
                  T * (1.570084500000000e-03 +
                       T * (-4.261370000000000e-07 +
                            T * (5.984992499999999e-11 +
                                 T * (-3.338066000000000e-15)))); // CO2
    species[23] = +(+5.404110800000000e+00 - Shift) -
                  2.259312200000000e+04 * invT +
                  T * (5.861529500000000e-03 +
                       T * (-1.408771233333333e-06 +
                            T * (1.709311275000000e-10 +
                                 T * (-8.196972600000000e-15)))); // CH3HCO
    species[38] = +(+2.926640000000000e+00 - Shift) -
                  9.227977000000000e+02 * invT +
                  T * (7.439885000000000e-04 +
                       T * (-1.894920333333333e-07 +
                            T * (2.524260000000000e-11 +
                                 T * (-1.350670200000000e-15)))); // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    species[15] = +(+2.696261200000000e+00 - Shift) -
                  1.497079300000000e+04 * invT +
                  T * (2.463071150000000e-03 +
                       T * (2.760883133333333e-07 +
                            T * (-1.375954900000000e-10 +
                                 T * (-7.922065200000000e-14)))); // CH2O
  } else {
    species[15] = +(+5.148190500000000e+00 - Shift) -
                  1.623017300000000e+04 * invT +
                  T * (1.433900800000000e-03 +
                       T * (-7.927544333333333e-08 +
                            T * (-4.027825750000000e-11 +
                                 T * (5.713347000000000e-15)))); // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    species[28] = +(+3.941991590000000e+00 - Shift) -
                  2.144048290000000e+04 * invT +
                  T * (1.217174420000000e-02 +
                       T * (-5.519852000000000e-06 +
                            T * (1.146343527500000e-09 +
                                 T * (-6.635914160000000e-14)))); // CH3OCO
  } else {
    species[28] = +(+1.308776000000000e+01 - Shift) -
                  2.466164000000000e+04 * invT +
                  T * (2.267724750000000e-03 +
                       T * (-5.503212133333333e-07 +
                            T * (6.679931925000000e-11 +
                                 T * (-3.191537260000000e-15)))); // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    species[24] = +(+2.913274150000000e+00 - Shift) -
                  1.188442400000000e+03 * invT +
                  T * (1.016823295000000e-02 +
                       T * (-3.199041140000000e-06 +
                            T * (5.186963125000000e-10 +
                                 T * (-3.426867240000000e-14)))); // CH3OCH2
    species[25] = +(+1.435481850000000e+00 - Shift) -
                  4.646165040000000e+04 * invT +
                  T * (8.168150799999999e-03 +
                       T * (-3.541914033333334e-06 +
                            T * (8.303324425000000e-10 +
                                 T * (-8.043522059999999e-14)))); // HCOOH
  } else {
    species[24] = +(+8.171378420000000e+00 - Shift) -
                  3.419416050000000e+03 * invT +
                  T * (5.504309050000000e-03 +
                       T * (-1.274507590000000e-06 +
                            T * (1.499093005000000e-10 +
                                 T * (-7.006350260000000e-15)))); // CH3OCH2
    species[25] = +(+6.687330130000000e+00 - Shift) -
                  4.839954000000000e+04 * invT +
                  T * (2.571446840000000e-03 +
                       T * (-6.074617100000000e-07 +
                            T * (7.242979075000001e-11 +
                                 T * (-3.417843980000000e-15)))); // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    species[36] = +(+3.479357030000000e+00 - Shift) -
                  5.806299340000000e+04 * invT +
                  T * (2.014761960000000e-02 +
                       T * (-1.100364320000000e-05 +
                            T * (3.359002925000000e-09 +
                                 T * (-4.372031600000000e-13)))); // HO2CH2OCHO
  } else {
    species[36] = +(+1.645842980000000e+01 - Shift) -
                  6.239596080000000e+04 * invT +
                  T * (4.263417555000000e-03 +
                       T * (-1.013711666666667e-06 +
                            T * (1.213992270000000e-10 +
                                 T * (-5.746326679999999e-15)))); // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    species[34] = +(+2.210296120000000e+00 - Shift) -
                  1.949409400000000e+04 * invT +
                  T * (1.844387270000000e-02 +
                       T * (-9.418718500000001e-06 +
                            T * (2.893263325000000e-09 +
                                 T * (-3.942609400000000e-13)))); // CH3OCH2O2
  } else {
    species[34] = +(+1.242497290000000e+01 - Shift) -
                  2.296792380000000e+04 * invT +
                  T * (5.935299300000000e-03 +
                       T * (-1.359688440000000e-06 +
                            T * (1.588277022500000e-10 +
                                 T * (-7.388557340000000e-15)))); // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    species[35] = +(+2.528955070000000e+00 - Shift) -
                  1.442933060000000e+04 * invT +
                  T * (2.120641450000000e-02 +
                       T * (-1.244687953333333e-05 +
                            T * (4.165983325000000e-09 +
                                 T * (-5.928866240000000e-13)))); // CH2OCH2O2H
  } else {
    species[35] = +(+1.511917830000000e+01 - Shift) -
                  1.841148670000000e+04 * invT +
                  T * (4.618594415000000e-03 +
                       T * (-1.063758350000000e-06 +
                            T * (1.247786695000000e-10 +
                                 T * (-5.823249760000000e-15)))); // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    species[37] =
      +(+1.996405510000000e+00 - Shift) - 3.276287420000000e+04 * invT +
      T * (2.916131160000000e-02 +
           T * (-1.844199260000000e-05 +
                T * (6.495263500000000e-09 +
                     T * (-9.542820099999999e-13)))); // O2CH2OCH2O2H
  } else {
    species[37] =
      +(+1.920380460000000e+01 - Shift) - 3.792070550000000e+04 * invT +
      T * (5.219742050000000e-03 +
           T * (-1.201943130000000e-06 +
                T * (1.409482107500000e-10 +
                     T * (-6.576144280000000e-15)))); // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    species[27] = +(+4.111831450000000e+00 - Shift) -
                  2.344145460000000e+04 * invT +
                  T * (3.769253485000000e-03 +
                       T * (1.257791233333333e-06 +
                            T * (-1.346865012500000e-09 +
                                 T * (2.912317740000000e-13)))); // HOCH2O
  } else {
    species[27] = +(+6.395215150000000e+00 - Shift) -
                  2.475003850000000e+04 * invT +
                  T * (3.718365215000000e-03 +
                       T * (-8.347411800000000e-07 +
                            T * (9.621992800000000e-11 +
                                 T * (-4.435573780000000e-15)))); // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    species[32] = +(+5.196908370000000e+00 - Shift) -
                  4.022427920000000e+04 * invT +
                  T * (7.941986150000000e-03 +
                       T * (1.178468490000000e-07 +
                            T * (-1.526142307500000e-09 +
                                 T * (3.893236020000000e-13)))); // OCH2OCHO
  } else {
    species[32] = +(+1.202339160000000e+01 - Shift) -
                  4.336472310000000e+04 * invT +
                  T * (4.056313295000000e-03 +
                       T * (-9.711882066666667e-07 +
                            T * (1.168350960000000e-10 +
                                 T * (-5.547510500000000e-15)))); // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    species[33] = +(+6.081808010000000e+00 - Shift) -
                  4.395261830000000e+04 * invT +
                  T * (6.438417950000000e-03 +
                       T * (6.813980600000000e-07 +
                            T * (-1.525387302500000e-09 +
                                 T * (3.596411180000000e-13)))); // HOCH2OCO
  } else {
    species[33] = +(+1.137373910000000e+01 - Shift) -
                  4.655757430000000e+04 * invT +
                  T * (4.088319490000000e-03 +
                       T * (-9.734467366666668e-07 +
                            T * (1.166739040000000e-10 +
                                 T * (-5.525536460000000e-15)))); // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    species[29] = +(+3.088397830000000e+00 - Shift) -
                  4.418551670000000e+04 * invT +
                  T * (1.018800240000000e-02 +
                       T * (-2.282590133333333e-06 +
                            T * (-1.820465507500000e-10 +
                                 T * (1.124260432000000e-13)))); // CH3OCHO
  } else {
    species[29] = +(+8.691235180000000e+00 - Shift) -
                  4.643647690000000e+04 * invT +
                  T * (5.775156100000000e-03 +
                       T * (-1.425941620000000e-06 +
                            T * (1.756332647500000e-10 +
                                 T * (-8.486671040000000e-15)))); // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    species[30] = +(+3.258893390000000e+00 - Shift) -
                  1.923772120000000e+04 * invT +
                  T * (1.110731795000000e-02 +
                       T * (-2.595187800000000e-06 +
                            T * (-6.037103950000000e-11 +
                                 T * (9.038289920000000e-14)))); // CH3OCH2O
  } else {
    species[30] = +(+8.602618450000000e+00 - Shift) -
                  2.137624440000000e+04 * invT +
                  T * (6.788609750000000e-03 +
                       T * (-1.615538673333334e-06 +
                            T * (1.944415482500000e-10 +
                                 T * (-9.252672480000000e-15)))); // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    species[31] = +(+3.158518760000000e+00 - Shift) -
                  4.544888990000000e+04 * invT +
                  T * (1.221628755000000e-02 +
                       T * (-2.889949280000000e-06 +
                            T * (-1.483298320000000e-11 +
                                 T * (8.728000060000000e-14)))); // CH3OCH2OH
  } else {
    species[31] = +(+8.709815700000000e+00 - Shift) -
                  4.766071150000000e+04 * invT +
                  T * (7.680118600000000e-03 +
                       T * (-1.803345960000000e-06 +
                            T * (2.151433615000000e-10 +
                                 T * (-1.017639504000000e-14)))); // CH3OCH2OH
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
  species[0] = +2.500000000000000e+00 * logT - 4.601176000000000e-01; // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    species[26] = +5.680974470000000e+00 * logT - 6.369554960000000e-01 +
                  T * (-5.394347510000000e-03 +
                       T * (3.247363750000000e-05 +
                            T * (-2.683551060000000e-08 +
                                 T * (8.186850450000001e-12)))); // CH3OCH3
  } else {
    species[26] = +8.308155460000000e-01 * logT + 2.021743600000000e+01 +
                  T * (2.691732630000000e-02 +
                       T * (-6.943738850000000e-06 +
                            T * (1.158383596666667e-09 +
                                 T * (-8.542669600000000e-14)))); // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    species[17] = +4.611979200000000e+00 * logT + 2.835139900000000e+00 +
                  T * (-3.120376000000000e-03 +
                       T * (1.776584000000000e-05 +
                            T * (-1.645979933333333e-08 +
                                 T * (5.506811750000000e-12)))); // CH2OH
  } else {
    species[17] = +3.746910300000000e+00 * logT + 5.428109500000000e+00 +
                  T * (8.864612100000000e-03 +
                       T * (-2.129036100000000e-06 +
                            T * (3.362679999999999e-10 +
                                 T * (-2.362539025000000e-14)))); // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    species[1] = +3.298124000000000e+00 * logT - 3.294094000000000e+00 +
                 T * (8.249442000000000e-04 +
                      T * (-4.071507500000000e-07 +
                           T * (-3.158478000000000e-11 +
                                T * (1.033718000000000e-13)))); // H2
    species[2] = +3.762678670000000e+00 * logT + 1.562531850000000e+00 +
                 T * (9.688721430000000e-04 +
                      T * (1.397449205000000e-06 +
                           T * (-1.283637176666667e-09 +
                                T * (4.218542975000000e-13)))); // CH2
    species[3] = +4.198604110000000e+00 * logT - 7.691189670000000e-01 +
                 T * (-2.366614190000000e-03 +
                      T * (4.116481100000000e-06 +
                           T * (-2.229386603333334e-09 +
                                T * (4.857868425000000e-13)))); // CH2(S)
    species[4] = +3.657179700000000e+00 * logT + 1.673535400000000e+00 +
                 T * (2.126597900000000e-03 +
                      T * (2.729194150000000e-06 +
                           T * (-2.206033433333333e-09 +
                                T * (6.164268500000000e-13)))); // CH3
    species[5] =
      +2.946429000000000e+00 * logT + 2.963995000000000e+00 +
      T *
        (-1.638166000000000e-03 +
         T * (1.210516000000000e-06 +
              T * (-5.342809999999999e-10 + T * (9.726740000000000e-14)))); // O
    species[6] = +7.787415000000000e-01 * logT + 1.372219000000000e+01 +
                 T * (1.747668000000000e-02 +
                      T * (-1.391704500000000e-05 +
                           T * (1.016569333333333e-08 +
                                T * (-3.059827500000000e-12)))); // CH4
    species[7] =
      +4.125305610000000e+00 * logT - 6.904329600000000e-01 +
      T *
        (-3.225449390000000e-03 +
         T * (3.263823455000000e-06 + T * (-1.932845476666667e-09 +
                                           T * (5.155934475000000e-13)))); // OH
    species[8] = +3.386842000000000e+00 * logT + 2.590233000000000e+00 +
                 T * (3.474982000000000e-03 +
                      T * (-3.177348000000000e-06 +
                           T * (2.322860333333333e-09 +
                                T * (-6.266470000000000e-13)))); // H2O
    species[9] = +8.086810940000000e-01 * logT + 1.393970510000000e+01 +
                 T * (2.336156290000000e-02 +
                      T * (-1.775859075000000e-05 +
                           T * (9.338414566666667e-09 +
                                T * (-2.125182435000000e-12)))); // C2H2
    species[10] = +3.212466450000000e+00 * logT + 8.510540250000000e+00 +
                  T * (1.514791620000000e-03 +
                       T * (1.296047060000000e-05 +
                            T * (-1.192192823333333e-08 +
                                 T * (3.678771825000000e-12)))); // C2H3
    species[11] = +3.262452000000000e+00 * logT + 4.848897000000000e+00 +
                  T * (1.511941000000000e-03 +
                       T * (-1.940877500000000e-06 +
                            T * (1.860648000000000e-09 +
                                 T * (-6.187377500000000e-13)))); // CO
    species[12] = +3.959201480000000e+00 * logT + 4.097330960000000e+00 +
                  T * (-7.570522470000000e-03 +
                       T * (2.854951460000000e-05 +
                            T * (-2.305295843333333e-08 +
                                 T * (6.747109325000000e-12)))); // C2H4
    species[13] = +2.898330000000000e+00 * logT + 8.983613999999999e+00 +
                  T * (6.199147000000000e-03 +
                       T * (-4.811542000000000e-06 +
                            T * (3.632750000000000e-09 +
                                 T * (-1.143721250000000e-12)))); // HCO
    species[14] = +4.305858000000000e+00 * logT + 4.710023600000000e+00 +
                  T * (-4.183363800000000e-03 +
                       T * (2.485363500000000e-05 +
                            T * (-1.996862466666667e-08 +
                                 T * (5.762119500000000e-12)))); // C2H5
    species[16] = +1.462539000000000e+00 * logT + 1.443229000000000e+01 +
                  T * (1.549467000000000e-02 +
                       T * (2.890253500000000e-06 +
                            T * (-4.192773333333333e-09 +
                                 T * (1.146566750000000e-12)))); // C2H6
    species[18] = +2.106204000000000e+00 * logT + 1.315218000000000e+01 +
                  T * (7.216595000000000e-03 +
                       T * (2.669236000000000e-06 +
                            T * (-2.459212000000000e-09 +
                                 T * (5.189027500000000e-13)))); // CH3O
    species[19] = +3.212936000000000e+00 * logT + 6.034738000000000e+00 +
                  T * (1.127486000000000e-03 +
                       T * (-2.878075000000000e-07 +
                            T * (4.379590000000000e-10 +
                                 T * (-2.192138500000000e-13)))); // O2
    species[20] = +4.301798010000000e+00 * logT + 3.716662450000000e+00 +
                  T * (-4.749120510000000e-03 +
                       T * (1.057914455000000e-05 +
                            T * (-8.092129800000001e-09 +
                                 T * (2.323062810000000e-12)))); // HO2
    species[21] = +3.388754000000000e+00 * logT + 6.785363000000000e+00 +
                  T * (6.569226000000000e-03 +
                       T * (-7.425065000000000e-08 +
                            T * (-1.541935333333333e-09 +
                                 T * (6.178787500000000e-13)))); // H2O2
    species[22] = +2.275725000000000e+00 * logT + 1.018849000000000e+01 +
                  T * (9.922072000000001e-03 +
                       T * (-5.204555000000000e-06 +
                            T * (2.288895666666667e-09 +
                                 T * (-5.293200000000000e-13)))); // CO2
    species[23] = +4.729459500000000e+00 * logT + 4.103015900000000e+00 +
                  T * (-3.193285800000000e-03 +
                       T * (2.376746050000000e-05 +
                            T * (-1.915287033333333e-08 +
                                 T * (5.482778000000000e-12)))); // CH3HCO
    species[38] = +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
                  T * (1.408240000000000e-03 +
                       T * (-1.981611000000000e-06 +
                            T * (1.880505000000000e-09 +
                                 T * (-6.112137500000000e-13)))); // N2
  } else {
    species[1] = +2.991423000000000e+00 * logT - 1.355110000000000e+00 +
                 T * (7.000644000000001e-04 +
                      T * (-2.816914500000000e-08 +
                           T * (-3.077192666666667e-12 +
                                T * (3.956880000000000e-16)))); // H2
    species[2] = +2.874101130000000e+00 * logT + 6.171193240000000e+00 +
                 T * (3.656392920000000e-03 +
                      T * (-7.044729850000000e-07 +
                           T * (8.672651633333333e-11 +
                                T * (-4.693189175000000e-15)))); // CH2
    species[3] = +2.292038420000000e+00 * logT + 8.626501690000000e+00 +
                 T * (4.655886370000000e-03 +
                      T * (-1.005959735000000e-06 +
                           T * (1.393020000000000e-10 +
                                T * (-8.492909125000000e-15)))); // CH2(S)
    species[4] = +2.978120600000000e+00 * logT + 4.722479900000000e+00 +
                 T * (5.797852000000000e-03 +
                      T * (-9.877900000000000e-07 +
                           T * (1.024326333333333e-10 +
                                T * (-4.479354000000000e-15)))); // CH3
    species[5] =
      +2.542060000000000e+00 * logT + 4.920308000000000e+00 +
      T *
        (-2.755062000000000e-05 +
         T * (-1.551401500000000e-09 +
              T * (1.517022333333333e-12 + T * (-1.092013000000000e-16)))); // O
    species[6] = +1.683479000000000e+00 * logT + 9.623395000000000e+00 +
                 T * (1.023724000000000e-02 +
                      T * (-1.937564500000000e-06 +
                           T * (2.261861666666667e-10 +
                                T * (-1.125855750000000e-14)))); // CH4
    species[7] = +2.864728860000000e+00 * logT + 5.701640730000000e+00 +
                 T * (1.056504480000000e-03 +
                      T * (-1.295413790000000e-07 +
                           T * (1.017395580000000e-11 +
                                T * (-3.329896900000000e-16)))); // OH
    species[8] = +2.672146000000000e+00 * logT + 6.862817000000000e+00 +
                 T * (3.056293000000000e-03 +
                      T * (-4.365130000000000e-07 +
                           T * (4.003320000000000e-11 +
                                T * (-1.597904500000000e-15)))); // H2O
    species[9] = +4.147569640000000e+00 * logT - 1.230281210000000e+00 +
                 T * (5.961666640000000e-03 +
                      T * (-1.186474260000000e-06 +
                           T * (1.558040570000000e-10 +
                                T * (-9.030880325000000e-15)))); // C2H2
    species[10] = +3.016724000000000e+00 * logT + 7.787323780000000e+00 +
                  T * (1.033022920000000e-02 +
                       T * (-2.340411745000000e-06 +
                            T * (3.392109600000000e-10 +
                                 T * (-2.156517602500000e-14)))); // C2H3
    species[11] = +3.025078000000000e+00 * logT + 6.108218000000000e+00 +
                  T * (1.442689000000000e-03 +
                       T * (-2.815414000000000e-07 +
                            T * (3.395270000000000e-11 +
                                 T * (-1.727738000000000e-15)))); // CO
    species[12] = +2.036111160000000e+00 * logT + 1.030536930000000e+01 +
                  T * (1.464541510000000e-02 +
                       T * (-3.355389575000000e-06 +
                            T * (4.907430766666667e-10 +
                                 T * (-3.142651525000000e-14)))); // C2H4
    species[13] = +3.557271000000000e+00 * logT + 5.552299000000000e+00 +
                  T * (3.345573000000000e-03 +
                       T * (-6.675030000000000e-07 +
                            T * (8.235243333333333e-11 +
                                 T * (-4.284627500000000e-15)))); // HCO
    species[14] = +4.287881400000000e+00 * logT + 8.460258300000000e-01 +
                  T * (1.243389300000000e-02 +
                       T * (-2.206955950000000e-06 +
                            T * (2.355136733333334e-10 +
                                 T * (-1.050878400000000e-14)))); // C2H5
    species[16] = +4.825938000000000e+00 * logT - 5.239507000000000e+00 +
                  T * (1.384043000000000e-02 +
                       T * (-2.278629500000000e-06 +
                            T * (2.241655666666667e-10 +
                                 T * (-8.995402500000001e-15)))); // C2H6
    species[18] = +3.770800000000000e+00 * logT + 2.929575000000000e+00 +
                  T * (7.871497000000000e-03 +
                       T * (-1.328192000000000e-06 +
                            T * (1.314810333333333e-10 +
                                 T * (-5.281540000000000e-15)))); // CH3O
    species[19] = +3.697578000000000e+00 * logT + 3.189166000000000e+00 +
                  T * (6.135197000000000e-04 +
                       T * (-6.294210000000000e-08 +
                            T * (5.917603333333333e-12 +
                                 T * (-2.841087500000000e-16)))); // O2
    species[20] = +4.017210900000000e+00 * logT + 3.785102150000000e+00 +
                  T * (2.239820130000000e-03 +
                       T * (-3.168290750000000e-07 +
                            T * (3.808212333333334e-11 +
                                 T * (-2.697713375000000e-15)))); // HO2
    species[21] = +4.573167000000000e+00 * logT + 5.011370000000001e-01 +
                  T * (4.336136000000000e-03 +
                       T * (-7.373445000000000e-07 +
                            T * (7.829679999999999e-11 +
                                 T * (-3.579135000000000e-15)))); // H2O2
    species[22] = +4.453623000000000e+00 * logT - 9.553959000000000e-01 +
                  T * (3.140169000000000e-03 +
                       T * (-6.392055000000000e-07 +
                            T * (7.979989999999999e-11 +
                                 T * (-4.172582500000000e-15)))); // CO2
    species[23] = +5.404110800000000e+00 * logT - 3.480791700000000e+00 +
                  T * (1.172305900000000e-02 +
                       T * (-2.113156850000000e-06 +
                            T * (2.279081700000000e-10 +
                                 T * (-1.024621575000000e-14)))); // CH3HCO
    species[38] = +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
                  T * (1.487977000000000e-03 +
                       T * (-2.842380500000000e-07 +
                            T * (3.365680000000000e-11 +
                                 T * (-1.688337750000000e-15)))); // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    species[15] = +2.696261200000000e+00 * logT + 9.469759900000000e+00 +
                  T * (4.926142300000000e-03 +
                       T * (4.141324700000000e-07 +
                            T * (-1.834606533333333e-10 +
                                 T * (-9.902581500000000e-14)))); // CH2O
  } else {
    species[15] = +5.148190500000000e+00 * logT - 5.121381300000000e+00 +
                  T * (2.867801600000000e-03 +
                       T * (-1.189131650000000e-07 +
                            T * (-5.370434333333333e-11 +
                                 T * (7.141683750000000e-15)))); // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    species[28] = +3.941991590000000e+00 * logT + 1.669543620000000e+01 +
                  T * (2.434348840000000e-02 +
                       T * (-8.279778000000000e-06 +
                            T * (1.528458036666667e-09 +
                                 T * (-8.294892700000000e-14)))); // CH3OCO
  } else {
    species[28] = +1.308776000000000e+01 * logT - 3.279140510000000e+01 +
                  T * (4.535449500000000e-03 +
                       T * (-8.254818200000000e-07 +
                            T * (8.906575900000001e-11 +
                                 T * (-3.989421575000000e-15)))); // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    species[24] = +2.913274150000000e+00 * logT + 1.160668170000000e+01 +
                  T * (2.033646590000000e-02 +
                       T * (-4.798561710000000e-06 +
                            T * (6.915950833333334e-10 +
                                 T * (-4.283584050000000e-14)))); // CH3OCH2
    species[25] = +1.435481850000000e+00 * logT + 1.728857980000000e+01 +
                  T * (1.633630160000000e-02 +
                       T * (-5.312871050000000e-06 +
                            T * (1.107109923333333e-09 +
                                 T * (-1.005440257500000e-13)))); // HCOOH
  } else {
    species[24] = +8.171378420000000e+00 * logT - 1.786508560000000e+01 +
                  T * (1.100861810000000e-02 +
                       T * (-1.911761385000000e-06 +
                            T * (1.998790673333333e-10 +
                                 T * (-8.757937825000000e-15)))); // CH3OCH2
    species[25] = +6.687330130000000e+00 * logT - 1.131047980000000e+01 +
                  T * (5.142893680000000e-03 +
                       T * (-9.111925650000000e-07 +
                            T * (9.657305433333334e-11 +
                                 T * (-4.272304975000000e-15)))); // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    species[36] = +3.479357030000000e+00 * logT + 1.525213920000000e+01 +
                  T * (4.029523920000000e-02 +
                       T * (-1.650546480000000e-05 +
                            T * (4.478670566666667e-09 +
                                 T * (-5.465039500000000e-13)))); // HO2CH2OCHO
  } else {
    species[36] = +1.645842980000000e+01 * logT - 5.389241390000000e+01 +
                  T * (8.526835110000000e-03 +
                       T * (-1.520567500000000e-06 +
                            T * (1.618656360000000e-10 +
                                 T * (-7.182908349999999e-15)))); // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    species[34] = +2.210296120000000e+00 * logT + 1.914636010000000e+01 +
                  T * (3.688774540000000e-02 +
                       T * (-1.412807775000000e-05 +
                            T * (3.857684433333333e-09 +
                                 T * (-4.928261750000000e-13)))); // CH3OCH2O2
  } else {
    species[34] = +1.242497290000000e+01 * logT - 3.537401450000000e+01 +
                  T * (1.187059860000000e-02 +
                       T * (-2.039532660000000e-06 +
                            T * (2.117702696666667e-10 +
                                 T * (-9.235696675000000e-15)))); // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    species[35] = +2.528955070000000e+00 * logT + 1.768992510000000e+01 +
                  T * (4.241282900000000e-02 +
                       T * (-1.867031930000000e-05 +
                            T * (5.554644433333333e-09 +
                                 T * (-7.411082800000000e-13)))); // CH2OCH2O2H
  } else {
    species[35] = +1.511917830000000e+01 * logT - 4.857066180000000e+01 +
                  T * (9.237188830000000e-03 +
                       T * (-1.595637525000000e-06 +
                            T * (1.663715593333333e-10 +
                                 T * (-7.279062200000000e-15)))); // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    species[37] =
      +1.996405510000000e+00 * logT + 2.442150050000000e+01 +
      T * (5.832262320000000e-02 +
           T * (-2.766298890000000e-05 +
                T * (8.660351333333333e-09 +
                     T * (-1.192852512500000e-12)))); // O2CH2OCH2O2H
  } else {
    species[37] =
      +1.920380460000000e+01 * logT - 6.518472730000001e+01 +
      T * (1.043948410000000e-02 +
           T * (-1.802914695000000e-06 +
                T * (1.879309476666667e-10 +
                     T * (-8.220180349999999e-15)))); // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    species[27] = +4.111831450000000e+00 * logT + 6.813819890000000e+00 +
                  T * (7.538506970000000e-03 +
                       T * (1.886686850000000e-06 +
                            T * (-1.795820016666667e-09 +
                                 T * (3.640397175000000e-13)))); // HOCH2O
  } else {
    species[27] = +6.395215150000000e+00 * logT - 7.292908470000000e+00 +
                  T * (7.436730430000000e-03 +
                       T * (-1.252111770000000e-06 +
                            T * (1.282932373333333e-10 +
                                 T * (-5.544467225000000e-15)))); // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    species[32] = +5.196908370000000e+00 * logT + 6.116458280000000e+00 +
                  T * (1.588397230000000e-02 +
                       T * (1.767702735000000e-07 +
                            T * (-2.034856410000000e-09 +
                                 T * (4.866545025000000e-13)))); // OCH2OCHO
  } else {
    species[32] = +1.202339160000000e+01 * logT - 3.336918090000000e+01 +
                  T * (8.112626590000000e-03 +
                       T * (-1.456782310000000e-06 +
                            T * (1.557801280000000e-10 +
                                 T * (-6.934388125000000e-15)))); // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    species[33] = +6.081808010000000e+00 * logT + 2.540544490000000e+00 +
                  T * (1.287683590000000e-02 +
                       T * (1.022097090000000e-06 +
                            T * (-2.033849736666666e-09 +
                                 T * (4.495513975000000e-13)))); // HOCH2OCO
  } else {
    species[33] = +1.137373910000000e+01 * logT - 2.860352650000000e+01 +
                  T * (8.176638980000000e-03 +
                       T * (-1.460170105000000e-06 +
                            T * (1.555652053333333e-10 +
                                 T * (-6.906920575000000e-15)))); // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    species[29] = +3.088397830000000e+00 * logT + 1.253647190000000e+01 +
                  T * (2.037600480000000e-02 +
                       T * (-3.423885200000000e-06 +
                            T * (-2.427287343333333e-10 +
                                 T * (1.405325540000000e-13)))); // CH3OCHO
  } else {
    species[29] = +8.691235180000000e+00 * logT - 1.893014780000000e+01 +
                  T * (1.155031220000000e-02 +
                       T * (-2.138912430000000e-06 +
                            T * (2.341776863333333e-10 +
                                 T * (-1.060833880000000e-14)))); // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    species[30] = +3.258893390000000e+00 * logT + 1.236800690000000e+01 +
                  T * (2.221463590000000e-02 +
                       T * (-3.892781700000000e-06 +
                            T * (-8.049471933333334e-11 +
                                 T * (1.129786240000000e-13)))); // CH3OCH2O
  } else {
    species[30] = +8.602618450000000e+00 * logT - 1.757750230000000e+01 +
                  T * (1.357721950000000e-02 +
                       T * (-2.423308010000000e-06 +
                            T * (2.592553976666667e-10 +
                                 T * (-1.156584060000000e-14)))); // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    species[31] = +3.158518760000000e+00 * logT + 1.305112350000000e+01 +
                  T * (2.443257510000000e-02 +
                       T * (-4.334923920000000e-06 +
                            T * (-1.977731093333333e-11 +
                                 T * (1.091000007500000e-13)))); // CH3OCH2OH
  } else {
    species[31] = +8.709815700000000e+00 * logT - 1.802267020000000e+01 +
                  T * (1.536023720000000e-02 +
                       T * (-2.705018940000000e-06 +
                            T * (2.868578153333333e-10 +
                                 T * (-1.272049380000000e-14)))); // CH3OCH2OH
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with no change across T
  species[0] = 0.0; // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    species[26] =
      -5.394347510000000e-03 +
      T *
        (1.298945500000000e-04 +
         T * (-2.415195954000000e-07 + T * (1.309896072000000e-10))); // CH3OCH3
  } else {
    species[26] =
      +2.691732630000000e-02 +
      T *
        (-2.777495540000000e-05 +
         T * (1.042545237000000e-08 + T * (-1.366827136000000e-12))); // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    species[17] =
      -3.120376000000000e-03 +
      T * (7.106336000000001e-05 +
           T * (-1.481381940000000e-07 + T * (8.810898800000000e-11))); // CH2OH
  } else {
    species[17] =
      +8.864612100000000e-03 +
      T * (-8.516144400000000e-06 +
           T * (3.026412000000000e-09 + T * (-3.780062440000000e-13))); // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    species[1] =
      +8.249442000000000e-04 +
      T * (-1.628603000000000e-06 +
           T * (-2.842630200000000e-10 + T * (1.653948800000000e-12))); // H2
    species[2] =
      +9.688721430000000e-04 +
      T * (5.589796820000000e-06 +
           T * (-1.155273459000000e-08 + T * (6.749668760000000e-12))); // CH2
    species[3] =
      -2.366614190000000e-03 +
      T * (1.646592440000000e-05 + T * (-2.006447943000000e-08 +
                                        T * (7.772589480000000e-12))); // CH2(S)
    species[4] =
      +2.126597900000000e-03 +
      T * (1.091677660000000e-05 +
           T * (-1.985430090000000e-08 + T * (9.862829600000000e-12))); // CH3
    species[5] =
      -1.638166000000000e-03 +
      T * (4.842064000000000e-06 +
           T * (-4.808529000000000e-09 + T * (1.556278400000000e-12))); // O
    species[6] =
      +1.747668000000000e-02 +
      T * (-5.566818000000000e-05 +
           T * (9.149123999999999e-08 + T * (-4.895724000000000e-11))); // CH4
    species[7] =
      -3.225449390000000e-03 +
      T * (1.305529382000000e-05 +
           T * (-1.739560929000000e-08 + T * (8.249495160000000e-12))); // OH
    species[8] =
      +3.474982000000000e-03 +
      T * (-1.270939200000000e-05 +
           T * (2.090574300000000e-08 + T * (-1.002635200000000e-11))); // H2O
    species[9] =
      +2.336156290000000e-02 +
      T * (-7.103436300000000e-05 +
           T * (8.404573110000000e-08 + T * (-3.400291896000000e-11))); // C2H2
    species[10] =
      +1.514791620000000e-03 +
      T * (5.184188240000000e-05 +
           T * (-1.072973541000000e-07 + T * (5.886034920000000e-11))); // C2H3
    species[11] =
      +1.511941000000000e-03 +
      T * (-7.763510000000000e-06 +
           T * (1.674583200000000e-08 + T * (-9.899803999999999e-12))); // CO
    species[12] =
      -7.570522470000000e-03 +
      T * (1.141980584000000e-04 +
           T * (-2.074766259000000e-07 + T * (1.079537492000000e-10))); // C2H4
    species[13] =
      +6.199147000000000e-03 +
      T * (-1.924616800000000e-05 +
           T * (3.269475000000000e-08 + T * (-1.829954000000000e-11))); // HCO
    species[14] =
      -4.183363800000000e-03 +
      T * (9.941454000000000e-05 +
           T * (-1.797176220000000e-07 + T * (9.219391200000000e-11))); // C2H5
    species[16] =
      +1.549467000000000e-02 +
      T * (1.156101400000000e-05 +
           T * (-3.773496000000000e-08 + T * (1.834506800000000e-11))); // C2H6
    species[18] =
      +7.216595000000000e-03 +
      T * (1.067694400000000e-05 +
           T * (-2.213290800000000e-08 + T * (8.302444000000000e-12))); // CH3O
    species[19] =
      +1.127486000000000e-03 +
      T * (-1.151230000000000e-06 +
           T * (3.941631000000000e-09 + T * (-3.507421600000000e-12))); // O2
    species[20] =
      -4.749120510000000e-03 +
      T * (4.231657820000000e-05 +
           T * (-7.282916820000000e-08 + T * (3.716900496000000e-11))); // HO2
    species[21] =
      +6.569226000000000e-03 +
      T * (-2.970026000000000e-07 +
           T * (-1.387741800000000e-08 + T * (9.886060000000000e-12))); // H2O2
    species[22] =
      +9.922072000000001e-03 +
      T * (-2.081822000000000e-05 +
           T * (2.060006100000000e-08 + T * (-8.469120000000000e-12))); // CO2
    species[23] =
      -3.193285800000000e-03 +
      T * (9.506984200000000e-05 + T * (-1.723758330000000e-07 +
                                        T * (8.772444800000000e-11))); // CH3HCO
    species[38] =
      +1.408240000000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779420000000000e-12))); // N2
  } else {
    species[1] =
      +7.000644000000001e-04 +
      T * (-1.126765800000000e-07 +
           T * (-2.769473400000000e-11 + T * (6.331008000000000e-15))); // H2
    species[2] =
      +3.656392920000000e-03 +
      T * (-2.817891940000000e-06 +
           T * (7.805386470000000e-10 + T * (-7.509102680000000e-14))); // CH2
    species[3] =
      +4.655886370000000e-03 +
      T *
        (-4.023838940000000e-06 +
         T * (1.253718000000000e-09 + T * (-1.358865460000000e-13))); // CH2(S)
    species[4] =
      +5.797852000000000e-03 +
      T * (-3.951160000000000e-06 +
           T * (9.218937000000001e-10 + T * (-7.166966400000000e-14))); // CH3
    species[5] =
      -2.755062000000000e-05 +
      T * (-6.205606000000000e-09 +
           T * (1.365320100000000e-11 + T * (-1.747220800000000e-15))); // O
    species[6] =
      +1.023724000000000e-02 +
      T * (-7.750257999999999e-06 +
           T * (2.035675500000000e-09 + T * (-1.801369200000000e-13))); // CH4
    species[7] =
      +1.056504480000000e-03 +
      T * (-5.181655160000000e-07 +
           T * (9.156560220000000e-11 + T * (-5.327835040000000e-15))); // OH
    species[8] =
      +3.056293000000000e-03 +
      T * (-1.746052000000000e-06 +
           T * (3.602988000000000e-10 + T * (-2.556647200000000e-14))); // H2O
    species[9] =
      +5.961666640000000e-03 +
      T * (-4.745897040000000e-06 +
           T * (1.402236513000000e-09 + T * (-1.444940852000000e-13))); // C2H2
    species[10] =
      +1.033022920000000e-02 +
      T * (-9.361646979999999e-06 +
           T * (3.052898640000000e-09 + T * (-3.450428164000000e-13))); // C2H3
    species[11] =
      +1.442689000000000e-03 +
      T * (-1.126165600000000e-06 +
           T * (3.055743000000000e-10 + T * (-2.764380800000000e-14))); // CO
    species[12] =
      +1.464541510000000e-02 +
      T * (-1.342155830000000e-05 +
           T * (4.416687690000001e-09 + T * (-5.028242440000000e-13))); // C2H4
    species[13] =
      +3.345573000000000e-03 +
      T * (-2.670012000000000e-06 +
           T * (7.411719000000000e-10 + T * (-6.855404000000000e-14))); // HCO
    species[14] =
      +1.243389300000000e-02 +
      T * (-8.827823800000000e-06 +
           T * (2.119623060000000e-09 + T * (-1.681405440000000e-13))); // C2H5
    species[16] =
      +1.384043000000000e-02 +
      T * (-9.114518000000000e-06 +
           T * (2.017490100000000e-09 + T * (-1.439264400000000e-13))); // C2H6
    species[18] =
      +7.871497000000000e-03 +
      T * (-5.312768000000000e-06 +
           T * (1.183329300000000e-09 + T * (-8.450464000000000e-14))); // CH3O
    species[19] =
      +6.135197000000000e-04 +
      T * (-2.517684000000000e-07 +
           T * (5.325843000000000e-11 + T * (-4.545740000000000e-15))); // O2
    species[20] =
      +2.239820130000000e-03 +
      T * (-1.267316300000000e-06 +
           T * (3.427391100000000e-10 + T * (-4.316341400000000e-14))); // HO2
    species[21] =
      +4.336136000000000e-03 +
      T * (-2.949378000000000e-06 +
           T * (7.046712000000000e-10 + T * (-5.726616000000000e-14))); // H2O2
    species[22] =
      +3.140169000000000e-03 +
      T * (-2.556822000000000e-06 +
           T * (7.181991000000000e-10 + T * (-6.676132000000000e-14))); // CO2
    species[23] =
      +1.172305900000000e-02 +
      T *
        (-8.452627400000000e-06 +
         T * (2.051173530000000e-09 + T * (-1.639394520000000e-13))); // CH3HCO
    species[38] =
      +1.487977000000000e-03 +
      T * (-1.136952200000000e-06 +
           T * (3.029112000000000e-10 + T * (-2.701340400000000e-14))); // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    species[15] =
      +4.926142300000000e-03 +
      T * (1.656529880000000e-06 +
           T * (-1.651145880000000e-09 + T * (-1.584413040000000e-12))); // CH2O
  } else {
    species[15] =
      +2.867801600000000e-03 +
      T * (-4.756526600000000e-07 +
           T * (-4.833390900000000e-10 + T * (1.142669400000000e-13))); // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    species[28] =
      +2.434348840000000e-02 +
      T *
        (-3.311911200000000e-05 +
         T * (1.375612233000000e-08 + T * (-1.327182832000000e-12))); // CH3OCO
  } else {
    species[28] =
      +4.535449500000000e-03 +
      T *
        (-3.301927280000000e-06 +
         T * (8.015918310000001e-10 + T * (-6.383074520000000e-14))); // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    species[24] =
      +2.033646590000000e-02 +
      T *
        (-1.919424684000000e-05 +
         T * (6.224355750000000e-09 + T * (-6.853734480000000e-13))); // CH3OCH2
    species[25] =
      +1.633630160000000e-02 +
      T * (-2.125148420000000e-05 +
           T * (9.963989310000000e-09 + T * (-1.608704412000000e-12))); // HCOOH
  } else {
    species[24] =
      +1.100861810000000e-02 +
      T *
        (-7.647045540000000e-06 +
         T * (1.798911606000000e-09 + T * (-1.401270052000000e-13))); // CH3OCH2
    species[25] =
      +5.142893680000000e-03 +
      T * (-3.644770260000000e-06 +
           T * (8.691574890000001e-10 + T * (-6.835687960000000e-14))); // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    species[36] = +4.029523920000000e-02 +
                  T * (-6.602185920000000e-05 +
                       T * (4.030803510000000e-08 +
                            T * (-8.744063200000000e-12))); // HO2CH2OCHO
  } else {
    species[36] = +8.526835110000000e-03 +
                  T * (-6.082270000000000e-06 +
                       T * (1.456790724000000e-09 +
                            T * (-1.149265336000000e-13))); // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    species[34] = +3.688774540000000e-02 +
                  T * (-5.651231100000000e-05 +
                       T * (3.471915990000000e-08 +
                            T * (-7.885218800000001e-12))); // CH3OCH2O2
  } else {
    species[34] = +1.187059860000000e-02 +
                  T * (-8.158130640000000e-06 +
                       T * (1.905932427000000e-09 +
                            T * (-1.477711468000000e-13))); // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    species[35] = +4.241282900000000e-02 +
                  T * (-7.468127720000000e-05 +
                       T * (4.999179990000000e-08 +
                            T * (-1.185773248000000e-11))); // CH2OCH2O2H
  } else {
    species[35] = +9.237188830000000e-03 +
                  T * (-6.382550100000000e-06 +
                       T * (1.497344034000000e-09 +
                            T * (-1.164649952000000e-13))); // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    species[37] = +5.832262320000000e-02 +
                  T * (-1.106519556000000e-04 +
                       T * (7.794316200000000e-08 +
                            T * (-1.908564020000000e-11))); // O2CH2OCH2O2H
  } else {
    species[37] = +1.043948410000000e-02 +
                  T * (-7.211658780000000e-06 +
                       T * (1.691378529000000e-09 +
                            T * (-1.315228856000000e-13))); // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    species[27] =
      +7.538506970000000e-03 +
      T * (7.546747400000000e-06 + T * (-1.616238015000000e-08 +
                                        T * (5.824635480000000e-12))); // HOCH2O
  } else {
    species[27] =
      +7.436730430000000e-03 +
      T *
        (-5.008447080000000e-06 +
         T * (1.154639136000000e-09 + T * (-8.871147559999999e-14))); // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    species[32] = +1.588397230000000e-02 +
                  T * (7.070810940000000e-07 +
                       T * (-1.831370769000000e-08 +
                            T * (7.786472040000001e-12))); // OCH2OCHO
  } else {
    species[32] = +8.112626590000000e-03 +
                  T * (-5.827129240000000e-06 +
                       T * (1.402021152000000e-09 +
                            T * (-1.109502100000000e-13))); // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    species[33] = +1.287683590000000e-02 +
                  T * (4.088388360000000e-06 +
                       T * (-1.830464763000000e-08 +
                            T * (7.192822360000000e-12))); // HOCH2OCO
  } else {
    species[33] = +8.176638980000000e-03 +
                  T * (-5.840680420000000e-06 +
                       T * (1.400086848000000e-09 +
                            T * (-1.105107292000000e-13))); // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    species[29] =
      +2.037600480000000e-02 +
      T *
        (-1.369554080000000e-05 +
         T * (-2.184558609000000e-09 + T * (2.248520864000000e-12))); // CH3OCHO
  } else {
    species[29] =
      +1.155031220000000e-02 +
      T *
        (-8.555649720000000e-06 +
         T * (2.107599177000000e-09 + T * (-1.697334208000000e-13))); // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    species[30] = +2.221463590000000e-02 +
                  T * (-1.557112680000000e-05 +
                       T * (-7.244524740000000e-10 +
                            T * (1.807657984000000e-12))); // CH3OCH2O
  } else {
    species[30] = +1.357721950000000e-02 +
                  T * (-9.693232040000001e-06 +
                       T * (2.333298579000000e-09 +
                            T * (-1.850534496000000e-13))); // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    species[31] = +2.443257510000000e-02 +
                  T * (-1.733969568000000e-05 +
                       T * (-1.779957984000000e-10 +
                            T * (1.745600012000000e-12))); // CH3OCH2OH
  } else {
    species[31] = +1.536023720000000e-02 +
                  T * (-1.082007576000000e-05 +
                       T * (2.581720338000000e-09 +
                            T * (-2.035279008000000e-13))); // CH3OCH2OH
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[39]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 39; ++id) {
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
  result +=
    y[0] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921; // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    result +=
      y[26] *
      (+(+5.680974470000000e+00 - Shift) +
       T * (-5.394347510000000e-03 +
            T * (6.494727500000000e-05 +
                 T * (-8.050653180000000e-08 + T * (3.274740180000000e-11))))) *
      0.0217065705789142; // CH3OCH3
  } else {
    result +=
      y[26] *
      (+(+8.308155460000000e-01 - Shift) +
       T * (2.691732630000000e-02 +
            T * (-1.388747770000000e-05 +
                 T * (3.475150790000000e-09 + T * (-3.417067840000000e-13))))) *
      0.0217065705789142; // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    result +=
      y[17] *
      (+(+4.611979200000000e+00 - Shift) +
       T * (-3.120376000000000e-03 +
            T * (3.553168000000000e-05 +
                 T * (-4.937939800000000e-08 + T * (2.202724700000000e-11))))) *
      0.0322227234645872; // CH2OH
  } else {
    result +=
      y[17] *
      (+(+3.746910300000000e+00 - Shift) +
       T * (8.864612100000000e-03 +
            T * (-4.258072200000000e-06 +
                 T * (1.008804000000000e-09 + T * (-9.450156100000000e-14))))) *
      0.0322227234645872; // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    result +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) +
       T * (8.249442000000000e-04 +
            T * (-8.143015000000000e-07 +
                 T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))))) *
      0.4960317460317460; // H2
    result +=
      y[2] *
      (+(+3.762678670000000e+00 - Shift) +
       T * (9.688721430000000e-04 +
            T * (2.794898410000000e-06 +
                 T * (-3.850911530000000e-09 + T * (1.687417190000000e-12))))) *
      0.0712910814857061; // CH2
    result +=
      y[3] *
      (+(+4.198604110000000e+00 - Shift) +
       T * (-2.366614190000000e-03 +
            T * (8.232962200000000e-06 +
                 T * (-6.688159810000000e-09 + T * (1.943147370000000e-12))))) *
      0.0712910814857061; // CH2(S)
    result +=
      y[4] *
      (+(+3.657179700000000e+00 - Shift) +
       T * (2.126597900000000e-03 +
            T * (5.458388300000000e-06 +
                 T * (-6.618100300000000e-09 + T * (2.465707400000000e-12))))) *
      0.0665114732291320; // CH3
    result +=
      y[5] *
      (+(+2.946429000000000e+00 - Shift) +
       T * (-1.638166000000000e-03 +
            T * (2.421032000000000e-06 +
                 T * (-1.602843000000000e-09 + T * (3.890696000000000e-13))))) *
      0.0625039064941559; // O
    result +=
      y[6] *
      (+(+7.787415000000000e-01 - Shift) +
       T * (1.747668000000000e-02 +
            T * (-2.783409000000000e-05 +
                 T * (3.049708000000000e-08 + T * (-1.223931000000000e-11))))) *
      0.0623324814560868; // CH4
    result +=
      y[7] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120; // OH
    result +=
      y[8] *
      (+(+3.386842000000000e+00 - Shift) +
       T * (3.474982000000000e-03 +
            T * (-6.354696000000000e-06 +
                 T * (6.968581000000000e-09 + T * (-2.506588000000000e-12))))) *
      0.0555092978073827; // H2O
    result +=
      y[9] *
      (+(+8.086810940000000e-01 - Shift) +
       T * (2.336156290000000e-02 +
            T * (-3.551718150000000e-05 +
                 T * (2.801524370000000e-08 + T * (-8.500729740000000e-12))))) *
      0.0384054074813734; // C2H2
    result +=
      y[10] *
      (+(+3.212466450000000e+00 - Shift) +
       T * (1.514791620000000e-03 +
            T * (2.592094120000000e-05 +
                 T * (-3.576578470000000e-08 + T * (1.471508730000000e-11))))) *
      0.0369740442209569; // C2H3
    result +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) +
       T * (1.511941000000000e-03 +
            T * (-3.881755000000000e-06 +
                 T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))))) *
      0.0357015351660121; // CO
    result +=
      y[12] *
      (+(+3.959201480000000e+00 - Shift) +
       T * (-7.570522470000000e-03 +
            T * (5.709902920000000e-05 +
                 T * (-6.915887530000000e-08 + T * (2.698843730000000e-11))))) *
      0.0356455407428531; // C2H4
    result +=
      y[13] *
      (+(+2.898330000000000e+00 - Shift) +
       T * (6.199147000000000e-03 +
            T * (-9.623084000000001e-06 +
                 T * (1.089825000000000e-08 + T * (-4.574885000000000e-12))))) *
      0.0344613688055690; // HCO
    result +=
      y[14] *
      (+(+4.305858000000000e+00 - Shift) +
       T * (-4.183363800000000e-03 +
            T * (4.970727000000000e-05 +
                 T * (-5.990587400000000e-08 + T * (2.304847800000000e-11))))) *
      0.0344091941366733; // C2H5
    result +=
      y[16] *
      (+(+1.462539000000000e+00 - Shift) +
       T * (1.549467000000000e-02 +
            T * (5.780507000000000e-06 +
                 T * (-1.257832000000000e-08 + T * (4.586267000000000e-12))))) *
      0.0332557366145660; // C2H6
    result +=
      y[18] *
      (+(+2.106204000000000e+00 - Shift) +
       T * (7.216595000000000e-03 +
            T * (5.338472000000000e-06 +
                 T * (-7.377636000000000e-09 + T * (2.075611000000000e-12))))) *
      0.0322227234645872; // CH3O
    result +=
      y[19] *
      (+(+3.212936000000000e+00 - Shift) +
       T * (1.127486000000000e-03 +
            T * (-5.756150000000000e-07 +
                 T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))))) *
      0.0312519532470779; // O2
    result +=
      y[20] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280; // HO2
    result +=
      y[21] *
      (+(+3.388754000000000e+00 - Shift) +
       T * (6.569226000000000e-03 +
            T * (-1.485013000000000e-07 +
                 T * (-4.625806000000000e-09 + T * (2.471515000000000e-12))))) *
      0.0293996589639560; // H2O2
    result +=
      y[22] *
      (+(+2.275725000000000e+00 - Shift) +
       T * (9.922072000000001e-03 +
            T * (-1.040911000000000e-05 +
                 T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))))) *
      0.0227226249176305; // CO2
    result +=
      y[23] *
      (+(+4.729459500000000e+00 - Shift) +
       T * (-3.193285800000000e-03 +
            T * (4.753492100000000e-05 +
                 T * (-5.745861100000000e-08 + T * (2.193111200000000e-11))))) *
      0.0226999296302181; // CH3HCO
    result +=
      y[38] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379; // N2
  } else {
    result +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) +
       T * (7.000644000000001e-04 +
            T * (-5.633829000000000e-08 +
                 T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))))) *
      0.4960317460317460; // H2
    result +=
      y[2] *
      (+(+2.874101130000000e+00 - Shift) +
       T * (3.656392920000000e-03 +
            T * (-1.408945970000000e-06 +
                 T * (2.601795490000000e-10 + T * (-1.877275670000000e-14))))) *
      0.0712910814857061; // CH2
    result +=
      y[3] *
      (+(+2.292038420000000e+00 - Shift) +
       T * (4.655886370000000e-03 +
            T * (-2.011919470000000e-06 +
                 T * (4.179060000000000e-10 + T * (-3.397163650000000e-14))))) *
      0.0712910814857061; // CH2(S)
    result +=
      y[4] *
      (+(+2.978120600000000e+00 - Shift) +
       T * (5.797852000000000e-03 +
            T * (-1.975580000000000e-06 +
                 T * (3.072979000000000e-10 + T * (-1.791741600000000e-14))))) *
      0.0665114732291320; // CH3
    result +=
      y[5] *
      (+(+2.542060000000000e+00 - Shift) +
       T * (-2.755062000000000e-05 +
            T * (-3.102803000000000e-09 +
                 T * (4.551067000000000e-12 + T * (-4.368052000000000e-16))))) *
      0.0625039064941559; // O
    result +=
      y[6] *
      (+(+1.683479000000000e+00 - Shift) +
       T * (1.023724000000000e-02 +
            T * (-3.875129000000000e-06 +
                 T * (6.785585000000000e-10 + T * (-4.503423000000000e-14))))) *
      0.0623324814560868; // CH4
    result +=
      y[7] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120; // OH
    result +=
      y[8] *
      (+(+2.672146000000000e+00 - Shift) +
       T * (3.056293000000000e-03 +
            T * (-8.730260000000000e-07 +
                 T * (1.200996000000000e-10 + T * (-6.391618000000000e-15))))) *
      0.0555092978073827; // H2O
    result +=
      y[9] *
      (+(+4.147569640000000e+00 - Shift) +
       T * (5.961666640000000e-03 +
            T * (-2.372948520000000e-06 +
                 T * (4.674121710000000e-10 + T * (-3.612352130000000e-14))))) *
      0.0384054074813734; // C2H2
    result +=
      y[10] *
      (+(+3.016724000000000e+00 - Shift) +
       T * (1.033022920000000e-02 +
            T * (-4.680823490000000e-06 +
                 T * (1.017632880000000e-09 + T * (-8.626070410000000e-14))))) *
      0.0369740442209569; // C2H3
    result +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) +
       T * (1.442689000000000e-03 +
            T * (-5.630828000000000e-07 +
                 T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))))) *
      0.0357015351660121; // CO
    result +=
      y[12] *
      (+(+2.036111160000000e+00 - Shift) +
       T * (1.464541510000000e-02 +
            T * (-6.710779150000000e-06 +
                 T * (1.472229230000000e-09 + T * (-1.257060610000000e-13))))) *
      0.0356455407428531; // C2H4
    result +=
      y[13] *
      (+(+3.557271000000000e+00 - Shift) +
       T * (3.345573000000000e-03 +
            T * (-1.335006000000000e-06 +
                 T * (2.470573000000000e-10 + T * (-1.713851000000000e-14))))) *
      0.0344613688055690; // HCO
    result +=
      y[14] *
      (+(+4.287881400000000e+00 - Shift) +
       T * (1.243389300000000e-02 +
            T * (-4.413911900000000e-06 +
                 T * (7.065410200000000e-10 + T * (-4.203513600000000e-14))))) *
      0.0344091941366733; // C2H5
    result +=
      y[16] *
      (+(+4.825938000000000e+00 - Shift) +
       T * (1.384043000000000e-02 +
            T * (-4.557259000000000e-06 +
                 T * (6.724967000000000e-10 + T * (-3.598161000000000e-14))))) *
      0.0332557366145660; // C2H6
    result +=
      y[18] *
      (+(+3.770800000000000e+00 - Shift) +
       T * (7.871497000000000e-03 +
            T * (-2.656384000000000e-06 +
                 T * (3.944431000000000e-10 + T * (-2.112616000000000e-14))))) *
      0.0322227234645872; // CH3O
    result +=
      y[19] *
      (+(+3.697578000000000e+00 - Shift) +
       T * (6.135197000000000e-04 +
            T * (-1.258842000000000e-07 +
                 T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))))) *
      0.0312519532470779; // O2
    result +=
      y[20] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280; // HO2
    result +=
      y[21] *
      (+(+4.573167000000000e+00 - Shift) +
       T * (4.336136000000000e-03 +
            T * (-1.474689000000000e-06 +
                 T * (2.348904000000000e-10 + T * (-1.431654000000000e-14))))) *
      0.0293996589639560; // H2O2
    result +=
      y[22] *
      (+(+4.453623000000000e+00 - Shift) +
       T * (3.140169000000000e-03 +
            T * (-1.278411000000000e-06 +
                 T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))))) *
      0.0227226249176305; // CO2
    result +=
      y[23] *
      (+(+5.404110800000000e+00 - Shift) +
       T * (1.172305900000000e-02 +
            T * (-4.226313700000000e-06 +
                 T * (6.837245100000000e-10 + T * (-4.098486300000000e-14))))) *
      0.0226999296302181; // CH3HCO
    result +=
      y[38] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379; // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    result +=
      y[15] *
      (+(+2.696261200000000e+00 - Shift) +
       T * (4.926142300000000e-03 +
            T * (8.282649400000000e-07 + T * (-5.503819600000000e-10 +
                                              T * (-3.961032600000000e-13))))) *
      0.0333044694598015; // CH2O
  } else {
    result +=
      y[15] *
      (+(+5.148190500000000e+00 - Shift) +
       T * (2.867801600000000e-03 +
            T * (-2.378263300000000e-07 +
                 T * (-1.611130300000000e-10 + T * (2.856673500000000e-14))))) *
      0.0333044694598015; // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    result +=
      y[28] *
      (+(+3.941991590000000e+00 - Shift) +
       T * (2.434348840000000e-02 +
            T * (-1.655955600000000e-05 +
                 T * (4.585374110000000e-09 + T * (-3.317957080000000e-13))))) *
      0.0169365219158594; // CH3OCO
  } else {
    result +=
      y[28] *
      (+(+1.308776000000000e+01 - Shift) +
       T * (4.535449500000000e-03 +
            T * (-1.650963640000000e-06 +
                 T * (2.671972770000000e-10 + T * (-1.595768630000000e-14))))) *
      0.0169365219158594; // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    result +=
      y[24] *
      (+(+2.913274150000000e+00 - Shift) +
       T * (2.033646590000000e-02 +
            T * (-9.597123420000001e-06 +
                 T * (2.074785250000000e-09 + T * (-1.713433620000000e-13))))) *
      0.0221921395441735; // CH3OCH2
    result +=
      y[25] *
      (+(+1.435481850000000e+00 - Shift) +
       T * (1.633630160000000e-02 +
            T * (-1.062574210000000e-05 +
                 T * (3.321329770000000e-09 + T * (-4.021761030000000e-13))))) *
      0.0217273221075502; // HCOOH
  } else {
    result +=
      y[24] *
      (+(+8.171378420000000e+00 - Shift) +
       T * (1.100861810000000e-02 +
            T * (-3.823522770000000e-06 +
                 T * (5.996372020000000e-10 + T * (-3.503175130000000e-14))))) *
      0.0221921395441735; // CH3OCH2
    result +=
      y[25] *
      (+(+6.687330130000000e+00 - Shift) +
       T * (5.142893680000000e-03 +
            T * (-1.822385130000000e-06 +
                 T * (2.897191630000000e-10 + T * (-1.708921990000000e-14))))) *
      0.0217273221075502; // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    result +=
      y[36] *
      (+(+3.479357030000000e+00 - Shift) +
       T * (4.029523920000000e-02 +
            T * (-3.301092960000000e-05 +
                 T * (1.343601170000000e-08 + T * (-2.186015800000000e-12))))) *
      0.0108636610537751; // HO2CH2OCHO
  } else {
    result +=
      y[36] *
      (+(+1.645842980000000e+01 - Shift) +
       T * (8.526835110000000e-03 +
            T * (-3.041135000000000e-06 +
                 T * (4.855969080000000e-10 + T * (-2.873163340000000e-14))))) *
      0.0108636610537751; // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    result +=
      y[34] *
      (+(+2.210296120000000e+00 - Shift) +
       T * (3.688774540000000e-02 +
            T * (-2.825615550000000e-05 +
                 T * (1.157305330000000e-08 + T * (-1.971304700000000e-12))))) *
      0.0129770695181614; // CH3OCH2O2
  } else {
    result +=
      y[34] *
      (+(+1.242497290000000e+01 - Shift) +
       T * (1.187059860000000e-02 +
            T * (-4.079065320000000e-06 +
                 T * (6.353108090000000e-10 + T * (-3.694278670000000e-14))))) *
      0.0129770695181614; // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    result +=
      y[35] *
      (+(+2.528955070000000e+00 - Shift) +
       T * (4.241282900000000e-02 +
            T * (-3.734063860000000e-05 +
                 T * (1.666393330000000e-08 + T * (-2.964433120000000e-12))))) *
      0.0129770695181614; // CH2OCH2O2H
  } else {
    result +=
      y[35] *
      (+(+1.511917830000000e+01 - Shift) +
       T * (9.237188830000000e-03 +
            T * (-3.191275050000000e-06 +
                 T * (4.991146780000000e-10 + T * (-2.911624880000000e-14))))) *
      0.0129770695181614; // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    result +=
      y[37] *
      (+(+1.996405510000000e+00 - Shift) +
       T * (5.832262320000000e-02 +
            T * (-5.532597780000000e-05 +
                 T * (2.598105400000000e-08 + T * (-4.771410050000000e-12))))) *
      0.0091695168581567; // O2CH2OCH2O2H
  } else {
    result +=
      y[37] *
      (+(+1.920380460000000e+01 - Shift) +
       T * (1.043948410000000e-02 +
            T * (-3.605829390000000e-06 +
                 T * (5.637928430000000e-10 + T * (-3.288072140000000e-14))))) *
      0.0091695168581567; // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    result +=
      y[27] *
      (+(+4.111831450000000e+00 - Shift) +
       T * (7.538506970000000e-03 +
            T * (3.773373700000000e-06 +
                 T * (-5.387460050000000e-09 + T * (1.456158870000000e-12))))) *
      0.0212616673399528; // HOCH2O
  } else {
    result +=
      y[27] *
      (+(+6.395215150000000e+00 - Shift) +
       T * (7.436730430000000e-03 +
            T * (-2.504223540000000e-06 +
                 T * (3.848797120000000e-10 + T * (-2.217786890000000e-14))))) *
      0.0212616673399528; // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    result +=
      y[32] *
      (+(+5.196908370000000e+00 - Shift) +
       T * (1.588397230000000e-02 +
            T * (3.535405470000000e-07 +
                 T * (-6.104569230000000e-09 + T * (1.946618010000000e-12))))) *
      0.0133256932691923; // OCH2OCHO
  } else {
    result +=
      y[32] *
      (+(+1.202339160000000e+01 - Shift) +
       T * (8.112626590000000e-03 +
            T * (-2.913564620000000e-06 +
                 T * (4.673403840000000e-10 + T * (-2.773755250000000e-14))))) *
      0.0133256932691923; // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    result +=
      y[33] *
      (+(+6.081808010000000e+00 - Shift) +
       T * (1.287683590000000e-02 +
            T * (2.044194180000000e-06 +
                 T * (-6.101549210000000e-09 + T * (1.798205590000000e-12))))) *
      0.0133256932691923; // HOCH2OCO
  } else {
    result +=
      y[33] *
      (+(+1.137373910000000e+01 - Shift) +
       T * (8.176638980000000e-03 +
            T * (-2.920340210000000e-06 +
                 T * (4.666956160000000e-10 + T * (-2.762768230000000e-14))))) *
      0.0133256932691923; // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    result +=
      y[29] *
      (+(+3.088397830000000e+00 - Shift) +
       T * (2.037600480000000e-02 +
            T * (-6.847770400000000e-06 +
                 T * (-7.281862030000000e-10 + T * (5.621302160000000e-13))))) *
      0.0166522347299008; // CH3OCHO
  } else {
    result +=
      y[29] *
      (+(+8.691235180000000e+00 - Shift) +
       T * (1.155031220000000e-02 +
            T * (-4.277824860000000e-06 +
                 T * (7.025330590000000e-10 + T * (-4.243335520000000e-14))))) *
      0.0166522347299008; // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    result +=
      y[30] *
      (+(+3.258893390000000e+00 - Shift) +
       T * (2.221463590000000e-02 +
            T * (-7.785563400000001e-06 +
                 T * (-2.414841580000000e-10 + T * (4.519144960000000e-13))))) *
      0.0163773337700622; // CH3OCH2O
  } else {
    result +=
      y[30] *
      (+(+8.602618450000000e+00 - Shift) +
       T * (1.357721950000000e-02 +
            T * (-4.846616020000000e-06 +
                 T * (7.777661930000000e-10 + T * (-4.626336240000000e-14))))) *
      0.0163773337700622; // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    result +=
      y[31] *
      (+(+3.158518760000000e+00 - Shift) +
       T * (2.443257510000000e-02 +
            T * (-8.669847840000000e-06 +
                 T * (-5.933193279999999e-11 + T * (4.364000030000000e-13))))) *
      0.0161113617322936; // CH3OCH2OH
  } else {
    result +=
      y[31] *
      (+(+8.709815700000000e+00 - Shift) +
       T * (1.536023720000000e-02 +
            T * (-5.410037880000000e-06 +
                 T * (8.605734460000000e-10 + T * (-5.088197520000000e-14))))) *
      0.0161113617322936; // CH3OCH2OH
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
  amrex::Real cvor[39]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 39; ++id) {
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
  amrex::Real hml[39];                       //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 39; ++id) {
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
  result += y[0] *
            (+(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT) *
            0.9920634920634921; // H

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    result +=
      y[26] *
      (+(+5.680974470000000e+00 - Shift) - 2.397554550000000e+04 * invT +
       T * (-2.697173755000000e-03 +
            T * (2.164909166666667e-05 +
                 T * (-2.012663295000000e-08 + T * (6.549480360000000e-12))))) *
      0.0217065705789142; // CH3OCH3
  } else {
    result +=
      y[26] *
      (+(+8.308155460000000e-01 - Shift) - 2.341209750000000e+04 * invT +
       T * (1.345866315000000e-02 +
            T * (-4.629159233333333e-06 +
                 T * (8.687876975000000e-10 + T * (-6.834135680000000e-14))))) *
      0.0217065705789142; // CH3OCH3
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    result +=
      y[17] *
      (+(+4.611979200000000e+00 - Shift) - 3.604073400000000e+03 * invT +
       T * (-1.560188000000000e-03 +
            T * (1.184389333333333e-05 +
                 T * (-1.234484950000000e-08 + T * (4.405449400000000e-12))))) *
      0.0322227234645872; // CH2OH
  } else {
    result +=
      y[17] *
      (+(+3.746910300000000e+00 - Shift) - 3.666482400000000e+03 * invT +
       T * (4.432306050000000e-03 +
            T * (-1.419357400000000e-06 +
                 T * (2.522010000000000e-10 + T * (-1.890031220000000e-14))))) *
      0.0322227234645872; // CH2OH
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    result +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
       T * (4.124721000000000e-04 +
            T * (-2.714338333333333e-07 +
                 T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))))) *
      0.4960317460317460; // H2
    result +=
      y[2] *
      (+(+3.762678670000000e+00 - Shift) + 4.600404010000000e+04 * invT +
       T * (4.844360715000000e-04 +
            T * (9.316328033333334e-07 +
                 T * (-9.627278825000001e-10 + T * (3.374834380000000e-13))))) *
      0.0712910814857061; // CH2
    result +=
      y[3] *
      (+(+4.198604110000000e+00 - Shift) + 5.049681630000000e+04 * invT +
       T * (-1.183307095000000e-03 +
            T * (2.744320733333333e-06 +
                 T * (-1.672039952500000e-09 + T * (3.886294740000000e-13))))) *
      0.0712910814857061; // CH2(S)
    result +=
      y[4] *
      (+(+3.657179700000000e+00 - Shift) + 1.642271600000000e+04 * invT +
       T * (1.063298950000000e-03 +
            T * (1.819462766666667e-06 +
                 T * (-1.654525075000000e-09 + T * (4.931414800000000e-13))))) *
      0.0665114732291320; // CH3
    result +=
      y[5] *
      (+(+2.946429000000000e+00 - Shift) + 2.914764000000000e+04 * invT +
       T * (-8.190830000000000e-04 +
            T * (8.070106666666666e-07 +
                 T * (-4.007107500000000e-10 + T * (7.781392000000000e-14))))) *
      0.0625039064941559; // O
    result +=
      y[6] *
      (+(+7.787415000000000e-01 - Shift) - 9.825228999999999e+03 * invT +
       T * (8.738340000000001e-03 +
            T * (-9.278030000000000e-06 +
                 T * (7.624269999999999e-09 + T * (-2.447862000000000e-12))))) *
      0.0623324814560868; // CH4
    result +=
      y[7] *
      (+(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120; // OH
    result +=
      y[8] *
      (+(+3.386842000000000e+00 - Shift) - 3.020811000000000e+04 * invT +
       T * (1.737491000000000e-03 +
            T * (-2.118232000000000e-06 +
                 T * (1.742145250000000e-09 + T * (-5.013176000000001e-13))))) *
      0.0555092978073827; // H2O
    result +=
      y[9] *
      (+(+8.086810940000000e-01 - Shift) + 2.642898070000000e+04 * invT +
       T * (1.168078145000000e-02 +
            T * (-1.183906050000000e-05 +
                 T * (7.003810925000000e-09 + T * (-1.700145948000000e-12))))) *
      0.0384054074813734; // C2H2
    result +=
      y[10] *
      (+(+3.212466450000000e+00 - Shift) + 3.485984680000000e+04 * invT +
       T * (7.573958100000000e-04 +
            T * (8.640313733333333e-06 +
                 T * (-8.941446175000000e-09 + T * (2.943017460000000e-12))))) *
      0.0369740442209569; // C2H3
    result +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
       T * (7.559705000000000e-04 +
            T * (-1.293918333333333e-06 +
                 T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))))) *
      0.0357015351660121; // CO
    result +=
      y[12] *
      (+(+3.959201480000000e+00 - Shift) + 5.089775930000000e+03 * invT +
       T * (-3.785261235000000e-03 +
            T * (1.903300973333333e-05 +
                 T * (-1.728971882500000e-08 + T * (5.397687460000000e-12))))) *
      0.0356455407428531; // C2H4
    result +=
      y[13] *
      (+(+2.898330000000000e+00 - Shift) + 4.159922000000000e+03 * invT +
       T * (3.099573500000000e-03 +
            T * (-3.207694666666667e-06 +
                 T * (2.724562500000000e-09 + T * (-9.149770000000001e-13))))) *
      0.0344613688055690; // HCO
    result +=
      y[14] *
      (+(+4.305858000000000e+00 - Shift) + 1.284171400000000e+04 * invT +
       T * (-2.091681900000000e-03 +
            T * (1.656909000000000e-05 +
                 T * (-1.497646850000000e-08 + T * (4.609695600000000e-12))))) *
      0.0344091941366733; // C2H5
    result +=
      y[16] *
      (+(+1.462539000000000e+00 - Shift) - 1.123918000000000e+04 * invT +
       T * (7.747335000000000e-03 +
            T * (1.926835666666667e-06 +
                 T * (-3.144580000000000e-09 + T * (9.172533999999999e-13))))) *
      0.0332557366145660; // C2H6
    result +=
      y[18] *
      (+(+2.106204000000000e+00 - Shift) + 9.786011000000000e+02 * invT +
       T * (3.608297500000000e-03 +
            T * (1.779490666666667e-06 +
                 T * (-1.844409000000000e-09 + T * (4.151222000000000e-13))))) *
      0.0322227234645872; // CH3O
    result +=
      y[19] *
      (+(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
       T * (5.637430000000000e-04 +
            T * (-1.918716666666667e-07 +
                 T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))))) *
      0.0312519532470779; // O2
    result +=
      y[20] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280; // HO2
    result +=
      y[21] *
      (+(+3.388754000000000e+00 - Shift) - 1.766315000000000e+04 * invT +
       T * (3.284613000000000e-03 +
            T * (-4.950043333333333e-08 +
                 T * (-1.156451500000000e-09 + T * (4.943029999999999e-13))))) *
      0.0293996589639560; // H2O2
    result +=
      y[22] *
      (+(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
       T * (4.961036000000000e-03 +
            T * (-3.469703333333333e-06 +
                 T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))))) *
      0.0227226249176305; // CO2
    result +=
      y[23] *
      (+(+4.729459500000000e+00 - Shift) - 2.157287800000000e+04 * invT +
       T * (-1.596642900000000e-03 +
            T * (1.584497366666667e-05 +
                 T * (-1.436465275000000e-08 + T * (4.386222400000000e-12))))) *
      0.0226999296302181; // CH3HCO
    result +=
      y[38] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379; // N2
  } else {
    result +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
       T * (3.500322000000000e-04 +
            T * (-1.877943000000000e-08 +
                 T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))))) *
      0.4960317460317460; // H2
    result +=
      y[2] *
      (+(+2.874101130000000e+00 - Shift) + 4.626360400000000e+04 * invT +
       T * (1.828196460000000e-03 +
            T * (-4.696486566666667e-07 +
                 T * (6.504488725000000e-11 + T * (-3.754551340000000e-15))))) *
      0.0712910814857061; // CH2
    result +=
      y[3] *
      (+(+2.292038420000000e+00 - Shift) + 5.092599970000000e+04 * invT +
       T * (2.327943185000000e-03 +
            T * (-6.706398233333333e-07 +
                 T * (1.044765000000000e-10 + T * (-6.794327300000000e-15))))) *
      0.0712910814857061; // CH2(S)
    result +=
      y[4] *
      (+(+2.978120600000000e+00 - Shift) + 1.650951300000000e+04 * invT +
       T * (2.898926000000000e-03 +
            T * (-6.585266666666667e-07 +
                 T * (7.682447500000000e-11 + T * (-3.583483200000000e-15))))) *
      0.0665114732291320; // CH3
    result +=
      y[5] *
      (+(+2.542060000000000e+00 - Shift) + 2.923080000000000e+04 * invT +
       T * (-1.377531000000000e-05 +
            T * (-1.034267666666667e-09 +
                 T * (1.137766750000000e-12 + T * (-8.736104000000000e-17))))) *
      0.0625039064941559; // O
    result +=
      y[6] *
      (+(+1.683479000000000e+00 - Shift) - 1.008079000000000e+04 * invT +
       T * (5.118620000000000e-03 +
            T * (-1.291709666666667e-06 +
                 T * (1.696396250000000e-10 + T * (-9.006846000000001e-15))))) *
      0.0623324814560868; // CH4
    result +=
      y[7] *
      (+(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120; // OH
    result +=
      y[8] *
      (+(+2.672146000000000e+00 - Shift) - 2.989921000000000e+04 * invT +
       T * (1.528146500000000e-03 +
            T * (-2.910086666666667e-07 +
                 T * (3.002490000000000e-11 + T * (-1.278323600000000e-15))))) *
      0.0555092978073827; // H2O
    result +=
      y[9] *
      (+(+4.147569640000000e+00 - Shift) + 2.593599920000000e+04 * invT +
       T * (2.980833320000000e-03 +
            T * (-7.909828400000000e-07 +
                 T * (1.168530427500000e-10 + T * (-7.224704260000000e-15))))) *
      0.0384054074813734; // C2H2
    result +=
      y[10] *
      (+(+3.016724000000000e+00 - Shift) + 3.461287390000000e+04 * invT +
       T * (5.165114600000000e-03 +
            T * (-1.560274496666667e-06 +
                 T * (2.544082200000000e-10 + T * (-1.725214082000000e-14))))) *
      0.0369740442209569; // C2H3
    result +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
       T * (7.213445000000000e-04 +
            T * (-1.876942666666667e-07 +
                 T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))))) *
      0.0357015351660121; // CO
    result +=
      y[12] *
      (+(+2.036111160000000e+00 - Shift) + 4.939886140000000e+03 * invT +
       T * (7.322707550000000e-03 +
            T * (-2.236926383333334e-06 +
                 T * (3.680573075000000e-10 + T * (-2.514121220000000e-14))))) *
      0.0356455407428531; // C2H4
    result +=
      y[13] *
      (+(+3.557271000000000e+00 - Shift) + 3.916324000000000e+03 * invT +
       T * (1.672786500000000e-03 +
            T * (-4.450020000000000e-07 +
                 T * (6.176432500000000e-11 + T * (-3.427702000000000e-15))))) *
      0.0344613688055690; // HCO
    result +=
      y[14] *
      (+(+4.287881400000000e+00 - Shift) + 1.205645500000000e+04 * invT +
       T * (6.216946500000000e-03 +
            T * (-1.471303966666667e-06 +
                 T * (1.766352550000000e-10 + T * (-8.407027200000001e-15))))) *
      0.0344091941366733; // C2H5
    result +=
      y[16] *
      (+(+4.825938000000000e+00 - Shift) - 1.271779000000000e+04 * invT +
       T * (6.920215000000000e-03 +
            T * (-1.519086333333333e-06 +
                 T * (1.681241750000000e-10 + T * (-7.196322000000000e-15))))) *
      0.0332557366145660; // C2H6
    result +=
      y[18] *
      (+(+3.770800000000000e+00 - Shift) + 1.278325000000000e+02 * invT +
       T * (3.935748500000000e-03 +
            T * (-8.854613333333334e-07 +
                 T * (9.861077500000000e-11 + T * (-4.225232000000000e-15))))) *
      0.0322227234645872; // CH3O
    result +=
      y[19] *
      (+(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
       T * (3.067598500000000e-04 +
            T * (-4.196140000000000e-08 +
                 T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))))) *
      0.0312519532470779; // O2
    result +=
      y[20] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280; // HO2
    result +=
      y[21] *
      (+(+4.573167000000000e+00 - Shift) - 1.800696000000000e+04 * invT +
       T * (2.168068000000000e-03 +
            T * (-4.915630000000000e-07 +
                 T * (5.872259999999999e-11 + T * (-2.863308000000000e-15))))) *
      0.0293996589639560; // H2O2
    result +=
      y[22] *
      (+(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
       T * (1.570084500000000e-03 +
            T * (-4.261370000000000e-07 +
                 T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))))) *
      0.0227226249176305; // CO2
    result +=
      y[23] *
      (+(+5.404110800000000e+00 - Shift) - 2.259312200000000e+04 * invT +
       T * (5.861529500000000e-03 +
            T * (-1.408771233333333e-06 +
                 T * (1.709311275000000e-10 + T * (-8.196972600000000e-15))))) *
      0.0226999296302181; // CH3HCO
    result +=
      y[38] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379; // N2
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    result +=
      y[15] *
      (+(+2.696261200000000e+00 - Shift) - 1.497079300000000e+04 * invT +
       T * (2.463071150000000e-03 +
            T * (2.760883133333333e-07 + T * (-1.375954900000000e-10 +
                                              T * (-7.922065200000000e-14))))) *
      0.0333044694598015; // CH2O
  } else {
    result +=
      y[15] *
      (+(+5.148190500000000e+00 - Shift) - 1.623017300000000e+04 * invT +
       T * (1.433900800000000e-03 +
            T * (-7.927544333333333e-08 +
                 T * (-4.027825750000000e-11 + T * (5.713347000000000e-15))))) *
      0.0333044694598015; // CH2O
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    result +=
      y[28] *
      (+(+3.941991590000000e+00 - Shift) - 2.144048290000000e+04 * invT +
       T * (1.217174420000000e-02 +
            T * (-5.519852000000000e-06 +
                 T * (1.146343527500000e-09 + T * (-6.635914160000000e-14))))) *
      0.0169365219158594; // CH3OCO
  } else {
    result +=
      y[28] *
      (+(+1.308776000000000e+01 - Shift) - 2.466164000000000e+04 * invT +
       T * (2.267724750000000e-03 +
            T * (-5.503212133333333e-07 +
                 T * (6.679931925000000e-11 + T * (-3.191537260000000e-15))))) *
      0.0169365219158594; // CH3OCO
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    result +=
      y[24] *
      (+(+2.913274150000000e+00 - Shift) - 1.188442400000000e+03 * invT +
       T * (1.016823295000000e-02 +
            T * (-3.199041140000000e-06 +
                 T * (5.186963125000000e-10 + T * (-3.426867240000000e-14))))) *
      0.0221921395441735; // CH3OCH2
    result +=
      y[25] *
      (+(+1.435481850000000e+00 - Shift) - 4.646165040000000e+04 * invT +
       T * (8.168150799999999e-03 +
            T * (-3.541914033333334e-06 +
                 T * (8.303324425000000e-10 + T * (-8.043522059999999e-14))))) *
      0.0217273221075502; // HCOOH
  } else {
    result +=
      y[24] *
      (+(+8.171378420000000e+00 - Shift) - 3.419416050000000e+03 * invT +
       T * (5.504309050000000e-03 +
            T * (-1.274507590000000e-06 +
                 T * (1.499093005000000e-10 + T * (-7.006350260000000e-15))))) *
      0.0221921395441735; // CH3OCH2
    result +=
      y[25] *
      (+(+6.687330130000000e+00 - Shift) - 4.839954000000000e+04 * invT +
       T * (2.571446840000000e-03 +
            T * (-6.074617100000000e-07 +
                 T * (7.242979075000001e-11 + T * (-3.417843980000000e-15))))) *
      0.0217273221075502; // HCOOH
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    result +=
      y[36] *
      (+(+3.479357030000000e+00 - Shift) - 5.806299340000000e+04 * invT +
       T * (2.014761960000000e-02 +
            T * (-1.100364320000000e-05 +
                 T * (3.359002925000000e-09 + T * (-4.372031600000000e-13))))) *
      0.0108636610537751; // HO2CH2OCHO
  } else {
    result +=
      y[36] *
      (+(+1.645842980000000e+01 - Shift) - 6.239596080000000e+04 * invT +
       T * (4.263417555000000e-03 +
            T * (-1.013711666666667e-06 +
                 T * (1.213992270000000e-10 + T * (-5.746326679999999e-15))))) *
      0.0108636610537751; // HO2CH2OCHO
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    result +=
      y[34] *
      (+(+2.210296120000000e+00 - Shift) - 1.949409400000000e+04 * invT +
       T * (1.844387270000000e-02 +
            T * (-9.418718500000001e-06 +
                 T * (2.893263325000000e-09 + T * (-3.942609400000000e-13))))) *
      0.0129770695181614; // CH3OCH2O2
  } else {
    result +=
      y[34] *
      (+(+1.242497290000000e+01 - Shift) - 2.296792380000000e+04 * invT +
       T * (5.935299300000000e-03 +
            T * (-1.359688440000000e-06 +
                 T * (1.588277022500000e-10 + T * (-7.388557340000000e-15))))) *
      0.0129770695181614; // CH3OCH2O2
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    result +=
      y[35] *
      (+(+2.528955070000000e+00 - Shift) - 1.442933060000000e+04 * invT +
       T * (2.120641450000000e-02 +
            T * (-1.244687953333333e-05 +
                 T * (4.165983325000000e-09 + T * (-5.928866240000000e-13))))) *
      0.0129770695181614; // CH2OCH2O2H
  } else {
    result +=
      y[35] *
      (+(+1.511917830000000e+01 - Shift) - 1.841148670000000e+04 * invT +
       T * (4.618594415000000e-03 +
            T * (-1.063758350000000e-06 +
                 T * (1.247786695000000e-10 + T * (-5.823249760000000e-15))))) *
      0.0129770695181614; // CH2OCH2O2H
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    result +=
      y[37] *
      (+(+1.996405510000000e+00 - Shift) - 3.276287420000000e+04 * invT +
       T * (2.916131160000000e-02 +
            T * (-1.844199260000000e-05 +
                 T * (6.495263500000000e-09 + T * (-9.542820099999999e-13))))) *
      0.0091695168581567; // O2CH2OCH2O2H
  } else {
    result +=
      y[37] *
      (+(+1.920380460000000e+01 - Shift) - 3.792070550000000e+04 * invT +
       T * (5.219742050000000e-03 +
            T * (-1.201943130000000e-06 +
                 T * (1.409482107500000e-10 + T * (-6.576144280000000e-15))))) *
      0.0091695168581567; // O2CH2OCH2O2H
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    result +=
      y[27] *
      (+(+4.111831450000000e+00 - Shift) - 2.344145460000000e+04 * invT +
       T * (3.769253485000000e-03 +
            T * (1.257791233333333e-06 +
                 T * (-1.346865012500000e-09 + T * (2.912317740000000e-13))))) *
      0.0212616673399528; // HOCH2O
  } else {
    result +=
      y[27] *
      (+(+6.395215150000000e+00 - Shift) - 2.475003850000000e+04 * invT +
       T * (3.718365215000000e-03 +
            T * (-8.347411800000000e-07 +
                 T * (9.621992800000000e-11 + T * (-4.435573780000000e-15))))) *
      0.0212616673399528; // HOCH2O
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    result +=
      y[32] *
      (+(+5.196908370000000e+00 - Shift) - 4.022427920000000e+04 * invT +
       T * (7.941986150000000e-03 +
            T * (1.178468490000000e-07 +
                 T * (-1.526142307500000e-09 + T * (3.893236020000000e-13))))) *
      0.0133256932691923; // OCH2OCHO
  } else {
    result +=
      y[32] *
      (+(+1.202339160000000e+01 - Shift) - 4.336472310000000e+04 * invT +
       T * (4.056313295000000e-03 +
            T * (-9.711882066666667e-07 +
                 T * (1.168350960000000e-10 + T * (-5.547510500000000e-15))))) *
      0.0133256932691923; // OCH2OCHO
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    result +=
      y[33] *
      (+(+6.081808010000000e+00 - Shift) - 4.395261830000000e+04 * invT +
       T * (6.438417950000000e-03 +
            T * (6.813980600000000e-07 +
                 T * (-1.525387302500000e-09 + T * (3.596411180000000e-13))))) *
      0.0133256932691923; // HOCH2OCO
  } else {
    result +=
      y[33] *
      (+(+1.137373910000000e+01 - Shift) - 4.655757430000000e+04 * invT +
       T * (4.088319490000000e-03 +
            T * (-9.734467366666668e-07 +
                 T * (1.166739040000000e-10 + T * (-5.525536460000000e-15))))) *
      0.0133256932691923; // HOCH2OCO
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    result +=
      y[29] *
      (+(+3.088397830000000e+00 - Shift) - 4.418551670000000e+04 * invT +
       T * (1.018800240000000e-02 +
            T * (-2.282590133333333e-06 +
                 T * (-1.820465507500000e-10 + T * (1.124260432000000e-13))))) *
      0.0166522347299008; // CH3OCHO
  } else {
    result +=
      y[29] *
      (+(+8.691235180000000e+00 - Shift) - 4.643647690000000e+04 * invT +
       T * (5.775156100000000e-03 +
            T * (-1.425941620000000e-06 +
                 T * (1.756332647500000e-10 + T * (-8.486671040000000e-15))))) *
      0.0166522347299008; // CH3OCHO
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    result +=
      y[30] *
      (+(+3.258893390000000e+00 - Shift) - 1.923772120000000e+04 * invT +
       T * (1.110731795000000e-02 +
            T * (-2.595187800000000e-06 +
                 T * (-6.037103950000000e-11 + T * (9.038289920000000e-14))))) *
      0.0163773337700622; // CH3OCH2O
  } else {
    result +=
      y[30] *
      (+(+8.602618450000000e+00 - Shift) - 2.137624440000000e+04 * invT +
       T * (6.788609750000000e-03 +
            T * (-1.615538673333334e-06 +
                 T * (1.944415482500000e-10 + T * (-9.252672480000000e-15))))) *
      0.0163773337700622; // CH3OCH2O
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    result +=
      y[31] *
      (+(+3.158518760000000e+00 - Shift) - 4.544888990000000e+04 * invT +
       T * (1.221628755000000e-02 +
            T * (-2.889949280000000e-06 +
                 T * (-1.483298320000000e-11 + T * (8.728000060000000e-14))))) *
      0.0161113617322936; // CH3OCH2OH
  } else {
    result +=
      y[31] *
      (+(+8.709815700000000e+00 - Shift) - 4.766071150000000e+04 * invT +
       T * (7.680118600000000e-03 +
            T * (-1.803345960000000e-06 +
                 T * (2.151433615000000e-10 + T * (-1.017639504000000e-14))))) *
      0.0161113617322936; // CH3OCH2OH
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
  amrex::Real uml[39];                       //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 39; ++id) {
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
  result_mean +=
    y[0] * (+(+2.500000000000000e+00 - Shift) + 2.547163000000000e+04 * invT) *
    0.9920634920634921; // H
  result_cap += y[0] * (+(+2.500000000000000e+00 - Shift)) * 0.9920634920634921;

  // species with midpoint at T=710 kelvin
  if (T < 710) {
    result_mean +=
      y[26] *
      (+(+5.680974470000000e+00 - Shift) - 2.397554550000000e+04 * invT +
       T * (-2.697173755000000e-03 +
            T * (2.164909166666667e-05 +
                 T * (-2.012663295000000e-08 + T * (6.549480360000000e-12))))) *
      0.0217065705789142; // CH3OCH3
    result_cap +=
      y[26] *
      (+(+5.680974470000000e+00 - Shift) +
       T * (-5.394347510000000e-03 +
            T * (6.494727500000000e-05 +
                 T * (-8.050653180000000e-08 + T * (3.274740180000000e-11))))) *
      0.0217065705789142;
  } else {
    result_mean +=
      y[26] *
      (+(+8.308155460000000e-01 - Shift) - 2.341209750000000e+04 * invT +
       T * (1.345866315000000e-02 +
            T * (-4.629159233333333e-06 +
                 T * (8.687876975000000e-10 + T * (-6.834135680000000e-14))))) *
      0.0217065705789142; // CH3OCH3
    result_cap +=
      y[26] *
      (+(+8.308155460000000e-01 - Shift) +
       T * (2.691732630000000e-02 +
            T * (-1.388747770000000e-05 +
                 T * (3.475150790000000e-09 + T * (-3.417067840000000e-13))))) *
      0.0217065705789142;
  }

  // species with midpoint at T=750 kelvin
  if (T < 750) {
    result_mean +=
      y[17] *
      (+(+4.611979200000000e+00 - Shift) - 3.604073400000000e+03 * invT +
       T * (-1.560188000000000e-03 +
            T * (1.184389333333333e-05 +
                 T * (-1.234484950000000e-08 + T * (4.405449400000000e-12))))) *
      0.0322227234645872; // CH2OH
    result_cap +=
      y[17] *
      (+(+4.611979200000000e+00 - Shift) +
       T * (-3.120376000000000e-03 +
            T * (3.553168000000000e-05 +
                 T * (-4.937939800000000e-08 + T * (2.202724700000000e-11))))) *
      0.0322227234645872;
  } else {
    result_mean +=
      y[17] *
      (+(+3.746910300000000e+00 - Shift) - 3.666482400000000e+03 * invT +
       T * (4.432306050000000e-03 +
            T * (-1.419357400000000e-06 +
                 T * (2.522010000000000e-10 + T * (-1.890031220000000e-14))))) *
      0.0322227234645872; // CH2OH
    result_cap +=
      y[17] *
      (+(+3.746910300000000e+00 - Shift) +
       T * (8.864612100000000e-03 +
            T * (-4.258072200000000e-06 +
                 T * (1.008804000000000e-09 + T * (-9.450156100000000e-14))))) *
      0.0322227234645872;
  }

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    result_mean +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) - 1.012521000000000e+03 * invT +
       T * (4.124721000000000e-04 +
            T * (-2.714338333333333e-07 +
                 T * (-2.368858500000000e-11 + T * (8.269744000000000e-14))))) *
      0.4960317460317460; // H2
    result_cap +=
      y[1] *
      (+(+3.298124000000000e+00 - Shift) +
       T * (8.249442000000000e-04 +
            T * (-8.143015000000000e-07 +
                 T * (-9.475433999999999e-11 + T * (4.134872000000000e-13))))) *
      0.4960317460317460;
    result_mean +=
      y[2] *
      (+(+3.762678670000000e+00 - Shift) + 4.600404010000000e+04 * invT +
       T * (4.844360715000000e-04 +
            T * (9.316328033333334e-07 +
                 T * (-9.627278825000001e-10 + T * (3.374834380000000e-13))))) *
      0.0712910814857061; // CH2
    result_cap +=
      y[2] *
      (+(+3.762678670000000e+00 - Shift) +
       T * (9.688721430000000e-04 +
            T * (2.794898410000000e-06 +
                 T * (-3.850911530000000e-09 + T * (1.687417190000000e-12))))) *
      0.0712910814857061;
    result_mean +=
      y[3] *
      (+(+4.198604110000000e+00 - Shift) + 5.049681630000000e+04 * invT +
       T * (-1.183307095000000e-03 +
            T * (2.744320733333333e-06 +
                 T * (-1.672039952500000e-09 + T * (3.886294740000000e-13))))) *
      0.0712910814857061; // CH2(S)
    result_cap +=
      y[3] *
      (+(+4.198604110000000e+00 - Shift) +
       T * (-2.366614190000000e-03 +
            T * (8.232962200000000e-06 +
                 T * (-6.688159810000000e-09 + T * (1.943147370000000e-12))))) *
      0.0712910814857061;
    result_mean +=
      y[4] *
      (+(+3.657179700000000e+00 - Shift) + 1.642271600000000e+04 * invT +
       T * (1.063298950000000e-03 +
            T * (1.819462766666667e-06 +
                 T * (-1.654525075000000e-09 + T * (4.931414800000000e-13))))) *
      0.0665114732291320; // CH3
    result_cap +=
      y[4] *
      (+(+3.657179700000000e+00 - Shift) +
       T * (2.126597900000000e-03 +
            T * (5.458388300000000e-06 +
                 T * (-6.618100300000000e-09 + T * (2.465707400000000e-12))))) *
      0.0665114732291320;
    result_mean +=
      y[5] *
      (+(+2.946429000000000e+00 - Shift) + 2.914764000000000e+04 * invT +
       T * (-8.190830000000000e-04 +
            T * (8.070106666666666e-07 +
                 T * (-4.007107500000000e-10 + T * (7.781392000000000e-14))))) *
      0.0625039064941559; // O
    result_cap +=
      y[5] *
      (+(+2.946429000000000e+00 - Shift) +
       T * (-1.638166000000000e-03 +
            T * (2.421032000000000e-06 +
                 T * (-1.602843000000000e-09 + T * (3.890696000000000e-13))))) *
      0.0625039064941559;
    result_mean +=
      y[6] *
      (+(+7.787415000000000e-01 - Shift) - 9.825228999999999e+03 * invT +
       T * (8.738340000000001e-03 +
            T * (-9.278030000000000e-06 +
                 T * (7.624269999999999e-09 + T * (-2.447862000000000e-12))))) *
      0.0623324814560868; // CH4
    result_cap +=
      y[6] *
      (+(+7.787415000000000e-01 - Shift) +
       T * (1.747668000000000e-02 +
            T * (-2.783409000000000e-05 +
                 T * (3.049708000000000e-08 + T * (-1.223931000000000e-11))))) *
      0.0623324814560868;
    result_mean +=
      y[7] *
      (+(+4.125305610000000e+00 - Shift) + 3.346309130000000e+03 * invT +
       T * (-1.612724695000000e-03 +
            T * (2.175882303333333e-06 +
                 T * (-1.449634107500000e-09 + T * (4.124747580000000e-13))))) *
      0.0587993179279120; // OH
    result_cap +=
      y[7] *
      (+(+4.125305610000000e+00 - Shift) +
       T * (-3.225449390000000e-03 +
            T * (6.527646910000000e-06 +
                 T * (-5.798536430000000e-09 + T * (2.062373790000000e-12))))) *
      0.0587993179279120;
    result_mean +=
      y[8] *
      (+(+3.386842000000000e+00 - Shift) - 3.020811000000000e+04 * invT +
       T * (1.737491000000000e-03 +
            T * (-2.118232000000000e-06 +
                 T * (1.742145250000000e-09 + T * (-5.013176000000001e-13))))) *
      0.0555092978073827; // H2O
    result_cap +=
      y[8] *
      (+(+3.386842000000000e+00 - Shift) +
       T * (3.474982000000000e-03 +
            T * (-6.354696000000000e-06 +
                 T * (6.968581000000000e-09 + T * (-2.506588000000000e-12))))) *
      0.0555092978073827;
    result_mean +=
      y[9] *
      (+(+8.086810940000000e-01 - Shift) + 2.642898070000000e+04 * invT +
       T * (1.168078145000000e-02 +
            T * (-1.183906050000000e-05 +
                 T * (7.003810925000000e-09 + T * (-1.700145948000000e-12))))) *
      0.0384054074813734; // C2H2
    result_cap +=
      y[9] *
      (+(+8.086810940000000e-01 - Shift) +
       T * (2.336156290000000e-02 +
            T * (-3.551718150000000e-05 +
                 T * (2.801524370000000e-08 + T * (-8.500729740000000e-12))))) *
      0.0384054074813734;
    result_mean +=
      y[10] *
      (+(+3.212466450000000e+00 - Shift) + 3.485984680000000e+04 * invT +
       T * (7.573958100000000e-04 +
            T * (8.640313733333333e-06 +
                 T * (-8.941446175000000e-09 + T * (2.943017460000000e-12))))) *
      0.0369740442209569; // C2H3
    result_cap +=
      y[10] *
      (+(+3.212466450000000e+00 - Shift) +
       T * (1.514791620000000e-03 +
            T * (2.592094120000000e-05 +
                 T * (-3.576578470000000e-08 + T * (1.471508730000000e-11))))) *
      0.0369740442209569;
    result_mean +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) - 1.431054000000000e+04 * invT +
       T * (7.559705000000000e-04 +
            T * (-1.293918333333333e-06 +
                 T * (1.395486000000000e-09 + T * (-4.949902000000000e-13))))) *
      0.0357015351660121; // CO
    result_cap +=
      y[11] *
      (+(+3.262452000000000e+00 - Shift) +
       T * (1.511941000000000e-03 +
            T * (-3.881755000000000e-06 +
                 T * (5.581944000000000e-09 + T * (-2.474951000000000e-12))))) *
      0.0357015351660121;
    result_mean +=
      y[12] *
      (+(+3.959201480000000e+00 - Shift) + 5.089775930000000e+03 * invT +
       T * (-3.785261235000000e-03 +
            T * (1.903300973333333e-05 +
                 T * (-1.728971882500000e-08 + T * (5.397687460000000e-12))))) *
      0.0356455407428531; // C2H4
    result_cap +=
      y[12] *
      (+(+3.959201480000000e+00 - Shift) +
       T * (-7.570522470000000e-03 +
            T * (5.709902920000000e-05 +
                 T * (-6.915887530000000e-08 + T * (2.698843730000000e-11))))) *
      0.0356455407428531;
    result_mean +=
      y[13] *
      (+(+2.898330000000000e+00 - Shift) + 4.159922000000000e+03 * invT +
       T * (3.099573500000000e-03 +
            T * (-3.207694666666667e-06 +
                 T * (2.724562500000000e-09 + T * (-9.149770000000001e-13))))) *
      0.0344613688055690; // HCO
    result_cap +=
      y[13] *
      (+(+2.898330000000000e+00 - Shift) +
       T * (6.199147000000000e-03 +
            T * (-9.623084000000001e-06 +
                 T * (1.089825000000000e-08 + T * (-4.574885000000000e-12))))) *
      0.0344613688055690;
    result_mean +=
      y[14] *
      (+(+4.305858000000000e+00 - Shift) + 1.284171400000000e+04 * invT +
       T * (-2.091681900000000e-03 +
            T * (1.656909000000000e-05 +
                 T * (-1.497646850000000e-08 + T * (4.609695600000000e-12))))) *
      0.0344091941366733; // C2H5
    result_cap +=
      y[14] *
      (+(+4.305858000000000e+00 - Shift) +
       T * (-4.183363800000000e-03 +
            T * (4.970727000000000e-05 +
                 T * (-5.990587400000000e-08 + T * (2.304847800000000e-11))))) *
      0.0344091941366733;
    result_mean +=
      y[16] *
      (+(+1.462539000000000e+00 - Shift) - 1.123918000000000e+04 * invT +
       T * (7.747335000000000e-03 +
            T * (1.926835666666667e-06 +
                 T * (-3.144580000000000e-09 + T * (9.172533999999999e-13))))) *
      0.0332557366145660; // C2H6
    result_cap +=
      y[16] *
      (+(+1.462539000000000e+00 - Shift) +
       T * (1.549467000000000e-02 +
            T * (5.780507000000000e-06 +
                 T * (-1.257832000000000e-08 + T * (4.586267000000000e-12))))) *
      0.0332557366145660;
    result_mean +=
      y[18] *
      (+(+2.106204000000000e+00 - Shift) + 9.786011000000000e+02 * invT +
       T * (3.608297500000000e-03 +
            T * (1.779490666666667e-06 +
                 T * (-1.844409000000000e-09 + T * (4.151222000000000e-13))))) *
      0.0322227234645872; // CH3O
    result_cap +=
      y[18] *
      (+(+2.106204000000000e+00 - Shift) +
       T * (7.216595000000000e-03 +
            T * (5.338472000000000e-06 +
                 T * (-7.377636000000000e-09 + T * (2.075611000000000e-12))))) *
      0.0322227234645872;
    result_mean +=
      y[19] *
      (+(+3.212936000000000e+00 - Shift) - 1.005249000000000e+03 * invT +
       T * (5.637430000000000e-04 +
            T * (-1.918716666666667e-07 +
                 T * (3.284692500000000e-10 + T * (-1.753710800000000e-13))))) *
      0.0312519532470779; // O2
    result_cap +=
      y[19] *
      (+(+3.212936000000000e+00 - Shift) +
       T * (1.127486000000000e-03 +
            T * (-5.756150000000000e-07 +
                 T * (1.313877000000000e-09 + T * (-8.768554000000000e-13))))) *
      0.0312519532470779;
    result_mean +=
      y[20] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280; // HO2
    result_cap +=
      y[20] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280;
    result_mean +=
      y[21] *
      (+(+3.388754000000000e+00 - Shift) - 1.766315000000000e+04 * invT +
       T * (3.284613000000000e-03 +
            T * (-4.950043333333333e-08 +
                 T * (-1.156451500000000e-09 + T * (4.943029999999999e-13))))) *
      0.0293996589639560; // H2O2
    result_cap +=
      y[21] *
      (+(+3.388754000000000e+00 - Shift) +
       T * (6.569226000000000e-03 +
            T * (-1.485013000000000e-07 +
                 T * (-4.625806000000000e-09 + T * (2.471515000000000e-12))))) *
      0.0293996589639560;
    result_mean +=
      y[22] *
      (+(+2.275725000000000e+00 - Shift) - 4.837314000000000e+04 * invT +
       T * (4.961036000000000e-03 +
            T * (-3.469703333333333e-06 +
                 T * (1.716671750000000e-09 + T * (-4.234560000000000e-13))))) *
      0.0227226249176305; // CO2
    result_cap +=
      y[22] *
      (+(+2.275725000000000e+00 - Shift) +
       T * (9.922072000000001e-03 +
            T * (-1.040911000000000e-05 +
                 T * (6.866687000000000e-09 + T * (-2.117280000000000e-12))))) *
      0.0227226249176305;
    result_mean +=
      y[23] *
      (+(+4.729459500000000e+00 - Shift) - 2.157287800000000e+04 * invT +
       T * (-1.596642900000000e-03 +
            T * (1.584497366666667e-05 +
                 T * (-1.436465275000000e-08 + T * (4.386222400000000e-12))))) *
      0.0226999296302181; // CH3HCO
    result_cap +=
      y[23] *
      (+(+4.729459500000000e+00 - Shift) +
       T * (-3.193285800000000e-03 +
            T * (4.753492100000000e-05 +
                 T * (-5.745861100000000e-08 + T * (2.193111200000000e-11))))) *
      0.0226999296302181;
    result_mean +=
      y[38] *
      (+(+3.298677000000000e+00 - Shift) - 1.020900000000000e+03 * invT +
       T * (7.041200000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889710000000001e-13))))) *
      0.0356964374955379; // N2
    result_cap +=
      y[38] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240000000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444855000000000e-12))))) *
      0.0356964374955379;
  } else {
    result_mean +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) - 8.350340000000000e+02 * invT +
       T * (3.500322000000000e-04 +
            T * (-1.877943000000000e-08 +
                 T * (-2.307894500000000e-12 + T * (3.165504000000000e-16))))) *
      0.4960317460317460; // H2
    result_cap +=
      y[1] *
      (+(+2.991423000000000e+00 - Shift) +
       T * (7.000644000000001e-04 +
            T * (-5.633829000000000e-08 +
                 T * (-9.231578000000000e-12 + T * (1.582752000000000e-15))))) *
      0.4960317460317460;
    result_mean +=
      y[2] *
      (+(+2.874101130000000e+00 - Shift) + 4.626360400000000e+04 * invT +
       T * (1.828196460000000e-03 +
            T * (-4.696486566666667e-07 +
                 T * (6.504488725000000e-11 + T * (-3.754551340000000e-15))))) *
      0.0712910814857061; // CH2
    result_cap +=
      y[2] *
      (+(+2.874101130000000e+00 - Shift) +
       T * (3.656392920000000e-03 +
            T * (-1.408945970000000e-06 +
                 T * (2.601795490000000e-10 + T * (-1.877275670000000e-14))))) *
      0.0712910814857061;
    result_mean +=
      y[3] *
      (+(+2.292038420000000e+00 - Shift) + 5.092599970000000e+04 * invT +
       T * (2.327943185000000e-03 +
            T * (-6.706398233333333e-07 +
                 T * (1.044765000000000e-10 + T * (-6.794327300000000e-15))))) *
      0.0712910814857061; // CH2(S)
    result_cap +=
      y[3] *
      (+(+2.292038420000000e+00 - Shift) +
       T * (4.655886370000000e-03 +
            T * (-2.011919470000000e-06 +
                 T * (4.179060000000000e-10 + T * (-3.397163650000000e-14))))) *
      0.0712910814857061;
    result_mean +=
      y[4] *
      (+(+2.978120600000000e+00 - Shift) + 1.650951300000000e+04 * invT +
       T * (2.898926000000000e-03 +
            T * (-6.585266666666667e-07 +
                 T * (7.682447500000000e-11 + T * (-3.583483200000000e-15))))) *
      0.0665114732291320; // CH3
    result_cap +=
      y[4] *
      (+(+2.978120600000000e+00 - Shift) +
       T * (5.797852000000000e-03 +
            T * (-1.975580000000000e-06 +
                 T * (3.072979000000000e-10 + T * (-1.791741600000000e-14))))) *
      0.0665114732291320;
    result_mean +=
      y[5] *
      (+(+2.542060000000000e+00 - Shift) + 2.923080000000000e+04 * invT +
       T * (-1.377531000000000e-05 +
            T * (-1.034267666666667e-09 +
                 T * (1.137766750000000e-12 + T * (-8.736104000000000e-17))))) *
      0.0625039064941559; // O
    result_cap +=
      y[5] *
      (+(+2.542060000000000e+00 - Shift) +
       T * (-2.755062000000000e-05 +
            T * (-3.102803000000000e-09 +
                 T * (4.551067000000000e-12 + T * (-4.368052000000000e-16))))) *
      0.0625039064941559;
    result_mean +=
      y[6] *
      (+(+1.683479000000000e+00 - Shift) - 1.008079000000000e+04 * invT +
       T * (5.118620000000000e-03 +
            T * (-1.291709666666667e-06 +
                 T * (1.696396250000000e-10 + T * (-9.006846000000001e-15))))) *
      0.0623324814560868; // CH4
    result_cap +=
      y[6] *
      (+(+1.683479000000000e+00 - Shift) +
       T * (1.023724000000000e-02 +
            T * (-3.875129000000000e-06 +
                 T * (6.785585000000000e-10 + T * (-4.503423000000000e-14))))) *
      0.0623324814560868;
    result_mean +=
      y[7] *
      (+(+2.864728860000000e+00 - Shift) + 3.683628750000000e+03 * invT +
       T * (5.282522400000000e-04 +
            T * (-8.636091933333334e-08 +
                 T * (7.630466850000000e-12 + T * (-2.663917520000000e-16))))) *
      0.0587993179279120; // OH
    result_cap +=
      y[7] *
      (+(+2.864728860000000e+00 - Shift) +
       T * (1.056504480000000e-03 +
            T * (-2.590827580000000e-07 +
                 T * (3.052186740000000e-11 + T * (-1.331958760000000e-15))))) *
      0.0587993179279120;
    result_mean +=
      y[8] *
      (+(+2.672146000000000e+00 - Shift) - 2.989921000000000e+04 * invT +
       T * (1.528146500000000e-03 +
            T * (-2.910086666666667e-07 +
                 T * (3.002490000000000e-11 + T * (-1.278323600000000e-15))))) *
      0.0555092978073827; // H2O
    result_cap +=
      y[8] *
      (+(+2.672146000000000e+00 - Shift) +
       T * (3.056293000000000e-03 +
            T * (-8.730260000000000e-07 +
                 T * (1.200996000000000e-10 + T * (-6.391618000000000e-15))))) *
      0.0555092978073827;
    result_mean +=
      y[9] *
      (+(+4.147569640000000e+00 - Shift) + 2.593599920000000e+04 * invT +
       T * (2.980833320000000e-03 +
            T * (-7.909828400000000e-07 +
                 T * (1.168530427500000e-10 + T * (-7.224704260000000e-15))))) *
      0.0384054074813734; // C2H2
    result_cap +=
      y[9] *
      (+(+4.147569640000000e+00 - Shift) +
       T * (5.961666640000000e-03 +
            T * (-2.372948520000000e-06 +
                 T * (4.674121710000000e-10 + T * (-3.612352130000000e-14))))) *
      0.0384054074813734;
    result_mean +=
      y[10] *
      (+(+3.016724000000000e+00 - Shift) + 3.461287390000000e+04 * invT +
       T * (5.165114600000000e-03 +
            T * (-1.560274496666667e-06 +
                 T * (2.544082200000000e-10 + T * (-1.725214082000000e-14))))) *
      0.0369740442209569; // C2H3
    result_cap +=
      y[10] *
      (+(+3.016724000000000e+00 - Shift) +
       T * (1.033022920000000e-02 +
            T * (-4.680823490000000e-06 +
                 T * (1.017632880000000e-09 + T * (-8.626070410000000e-14))))) *
      0.0369740442209569;
    result_mean +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) - 1.426835000000000e+04 * invT +
       T * (7.213445000000000e-04 +
            T * (-1.876942666666667e-07 +
                 T * (2.546452500000000e-11 + T * (-1.382190400000000e-15))))) *
      0.0357015351660121; // CO
    result_cap +=
      y[11] *
      (+(+3.025078000000000e+00 - Shift) +
       T * (1.442689000000000e-03 +
            T * (-5.630828000000000e-07 +
                 T * (1.018581000000000e-10 + T * (-6.910952000000000e-15))))) *
      0.0357015351660121;
    result_mean +=
      y[12] *
      (+(+2.036111160000000e+00 - Shift) + 4.939886140000000e+03 * invT +
       T * (7.322707550000000e-03 +
            T * (-2.236926383333334e-06 +
                 T * (3.680573075000000e-10 + T * (-2.514121220000000e-14))))) *
      0.0356455407428531; // C2H4
    result_cap +=
      y[12] *
      (+(+2.036111160000000e+00 - Shift) +
       T * (1.464541510000000e-02 +
            T * (-6.710779150000000e-06 +
                 T * (1.472229230000000e-09 + T * (-1.257060610000000e-13))))) *
      0.0356455407428531;
    result_mean +=
      y[13] *
      (+(+3.557271000000000e+00 - Shift) + 3.916324000000000e+03 * invT +
       T * (1.672786500000000e-03 +
            T * (-4.450020000000000e-07 +
                 T * (6.176432500000000e-11 + T * (-3.427702000000000e-15))))) *
      0.0344613688055690; // HCO
    result_cap +=
      y[13] *
      (+(+3.557271000000000e+00 - Shift) +
       T * (3.345573000000000e-03 +
            T * (-1.335006000000000e-06 +
                 T * (2.470573000000000e-10 + T * (-1.713851000000000e-14))))) *
      0.0344613688055690;
    result_mean +=
      y[14] *
      (+(+4.287881400000000e+00 - Shift) + 1.205645500000000e+04 * invT +
       T * (6.216946500000000e-03 +
            T * (-1.471303966666667e-06 +
                 T * (1.766352550000000e-10 + T * (-8.407027200000001e-15))))) *
      0.0344091941366733; // C2H5
    result_cap +=
      y[14] *
      (+(+4.287881400000000e+00 - Shift) +
       T * (1.243389300000000e-02 +
            T * (-4.413911900000000e-06 +
                 T * (7.065410200000000e-10 + T * (-4.203513600000000e-14))))) *
      0.0344091941366733;
    result_mean +=
      y[16] *
      (+(+4.825938000000000e+00 - Shift) - 1.271779000000000e+04 * invT +
       T * (6.920215000000000e-03 +
            T * (-1.519086333333333e-06 +
                 T * (1.681241750000000e-10 + T * (-7.196322000000000e-15))))) *
      0.0332557366145660; // C2H6
    result_cap +=
      y[16] *
      (+(+4.825938000000000e+00 - Shift) +
       T * (1.384043000000000e-02 +
            T * (-4.557259000000000e-06 +
                 T * (6.724967000000000e-10 + T * (-3.598161000000000e-14))))) *
      0.0332557366145660;
    result_mean +=
      y[18] *
      (+(+3.770800000000000e+00 - Shift) + 1.278325000000000e+02 * invT +
       T * (3.935748500000000e-03 +
            T * (-8.854613333333334e-07 +
                 T * (9.861077500000000e-11 + T * (-4.225232000000000e-15))))) *
      0.0322227234645872; // CH3O
    result_cap +=
      y[18] *
      (+(+3.770800000000000e+00 - Shift) +
       T * (7.871497000000000e-03 +
            T * (-2.656384000000000e-06 +
                 T * (3.944431000000000e-10 + T * (-2.112616000000000e-14))))) *
      0.0322227234645872;
    result_mean +=
      y[19] *
      (+(+3.697578000000000e+00 - Shift) - 1.233930000000000e+03 * invT +
       T * (3.067598500000000e-04 +
            T * (-4.196140000000000e-08 +
                 T * (4.438202500000000e-12 + T * (-2.272870000000000e-16))))) *
      0.0312519532470779; // O2
    result_cap +=
      y[19] *
      (+(+3.697578000000000e+00 - Shift) +
       T * (6.135197000000000e-04 +
            T * (-1.258842000000000e-07 +
                 T * (1.775281000000000e-11 + T * (-1.136435000000000e-15))))) *
      0.0312519532470779;
    result_mean +=
      y[20] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280; // HO2
    result_cap +=
      y[20] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280;
    result_mean +=
      y[21] *
      (+(+4.573167000000000e+00 - Shift) - 1.800696000000000e+04 * invT +
       T * (2.168068000000000e-03 +
            T * (-4.915630000000000e-07 +
                 T * (5.872259999999999e-11 + T * (-2.863308000000000e-15))))) *
      0.0293996589639560; // H2O2
    result_cap +=
      y[21] *
      (+(+4.573167000000000e+00 - Shift) +
       T * (4.336136000000000e-03 +
            T * (-1.474689000000000e-06 +
                 T * (2.348904000000000e-10 + T * (-1.431654000000000e-14))))) *
      0.0293996589639560;
    result_mean +=
      y[22] *
      (+(+4.453623000000000e+00 - Shift) - 4.896696000000000e+04 * invT +
       T * (1.570084500000000e-03 +
            T * (-4.261370000000000e-07 +
                 T * (5.984992499999999e-11 + T * (-3.338066000000000e-15))))) *
      0.0227226249176305; // CO2
    result_cap +=
      y[22] *
      (+(+4.453623000000000e+00 - Shift) +
       T * (3.140169000000000e-03 +
            T * (-1.278411000000000e-06 +
                 T * (2.393997000000000e-10 + T * (-1.669033000000000e-14))))) *
      0.0227226249176305;
    result_mean +=
      y[23] *
      (+(+5.404110800000000e+00 - Shift) - 2.259312200000000e+04 * invT +
       T * (5.861529500000000e-03 +
            T * (-1.408771233333333e-06 +
                 T * (1.709311275000000e-10 + T * (-8.196972600000000e-15))))) *
      0.0226999296302181; // CH3HCO
    result_cap +=
      y[23] *
      (+(+5.404110800000000e+00 - Shift) +
       T * (1.172305900000000e-02 +
            T * (-4.226313700000000e-06 +
                 T * (6.837245100000000e-10 + T * (-4.098486300000000e-14))))) *
      0.0226999296302181;
    result_mean +=
      y[38] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439885000000000e-04 +
            T * (-1.894920333333333e-07 +
                 T * (2.524260000000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379; // N2
    result_cap +=
      y[38] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487977000000000e-03 +
            T * (-5.684761000000000e-07 +
                 T * (1.009704000000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
  }

  // species with midpoint at T=1200 kelvin
  if (T < 1200) {
    result_mean +=
      y[15] *
      (+(+2.696261200000000e+00 - Shift) - 1.497079300000000e+04 * invT +
       T * (2.463071150000000e-03 +
            T * (2.760883133333333e-07 + T * (-1.375954900000000e-10 +
                                              T * (-7.922065200000000e-14))))) *
      0.0333044694598015; // CH2O
    result_cap +=
      y[15] *
      (+(+2.696261200000000e+00 - Shift) +
       T * (4.926142300000000e-03 +
            T * (8.282649400000000e-07 + T * (-5.503819600000000e-10 +
                                              T * (-3.961032600000000e-13))))) *
      0.0333044694598015;
  } else {
    result_mean +=
      y[15] *
      (+(+5.148190500000000e+00 - Shift) - 1.623017300000000e+04 * invT +
       T * (1.433900800000000e-03 +
            T * (-7.927544333333333e-08 +
                 T * (-4.027825750000000e-11 + T * (5.713347000000000e-15))))) *
      0.0333044694598015; // CH2O
    result_cap +=
      y[15] *
      (+(+5.148190500000000e+00 - Shift) +
       T * (2.867801600000000e-03 +
            T * (-2.378263300000000e-07 +
                 T * (-1.611130300000000e-10 + T * (2.856673500000000e-14))))) *
      0.0333044694598015;
  }

  // species with midpoint at T=1362 kelvin
  if (T < 1362) {
    result_mean +=
      y[28] *
      (+(+3.941991590000000e+00 - Shift) - 2.144048290000000e+04 * invT +
       T * (1.217174420000000e-02 +
            T * (-5.519852000000000e-06 +
                 T * (1.146343527500000e-09 + T * (-6.635914160000000e-14))))) *
      0.0169365219158594; // CH3OCO
    result_cap +=
      y[28] *
      (+(+3.941991590000000e+00 - Shift) +
       T * (2.434348840000000e-02 +
            T * (-1.655955600000000e-05 +
                 T * (4.585374110000000e-09 + T * (-3.317957080000000e-13))))) *
      0.0169365219158594;
  } else {
    result_mean +=
      y[28] *
      (+(+1.308776000000000e+01 - Shift) - 2.466164000000000e+04 * invT +
       T * (2.267724750000000e-03 +
            T * (-5.503212133333333e-07 +
                 T * (6.679931925000000e-11 + T * (-3.191537260000000e-15))))) *
      0.0169365219158594; // CH3OCO
    result_cap +=
      y[28] *
      (+(+1.308776000000000e+01 - Shift) +
       T * (4.535449500000000e-03 +
            T * (-1.650963640000000e-06 +
                 T * (2.671972770000000e-10 + T * (-1.595768630000000e-14))))) *
      0.0169365219158594;
  }

  // species with midpoint at T=1376 kelvin
  if (T < 1376) {
    result_mean +=
      y[24] *
      (+(+2.913274150000000e+00 - Shift) - 1.188442400000000e+03 * invT +
       T * (1.016823295000000e-02 +
            T * (-3.199041140000000e-06 +
                 T * (5.186963125000000e-10 + T * (-3.426867240000000e-14))))) *
      0.0221921395441735; // CH3OCH2
    result_cap +=
      y[24] *
      (+(+2.913274150000000e+00 - Shift) +
       T * (2.033646590000000e-02 +
            T * (-9.597123420000001e-06 +
                 T * (2.074785250000000e-09 + T * (-1.713433620000000e-13))))) *
      0.0221921395441735;
    result_mean +=
      y[25] *
      (+(+1.435481850000000e+00 - Shift) - 4.646165040000000e+04 * invT +
       T * (8.168150799999999e-03 +
            T * (-3.541914033333334e-06 +
                 T * (8.303324425000000e-10 + T * (-8.043522059999999e-14))))) *
      0.0217273221075502; // HCOOH
    result_cap +=
      y[25] *
      (+(+1.435481850000000e+00 - Shift) +
       T * (1.633630160000000e-02 +
            T * (-1.062574210000000e-05 +
                 T * (3.321329770000000e-09 + T * (-4.021761030000000e-13))))) *
      0.0217273221075502;
  } else {
    result_mean +=
      y[24] *
      (+(+8.171378420000000e+00 - Shift) - 3.419416050000000e+03 * invT +
       T * (5.504309050000000e-03 +
            T * (-1.274507590000000e-06 +
                 T * (1.499093005000000e-10 + T * (-7.006350260000000e-15))))) *
      0.0221921395441735; // CH3OCH2
    result_cap +=
      y[24] *
      (+(+8.171378420000000e+00 - Shift) +
       T * (1.100861810000000e-02 +
            T * (-3.823522770000000e-06 +
                 T * (5.996372020000000e-10 + T * (-3.503175130000000e-14))))) *
      0.0221921395441735;
    result_mean +=
      y[25] *
      (+(+6.687330130000000e+00 - Shift) - 4.839954000000000e+04 * invT +
       T * (2.571446840000000e-03 +
            T * (-6.074617100000000e-07 +
                 T * (7.242979075000001e-11 + T * (-3.417843980000000e-15))))) *
      0.0217273221075502; // HCOOH
    result_cap +=
      y[25] *
      (+(+6.687330130000000e+00 - Shift) +
       T * (5.142893680000000e-03 +
            T * (-1.822385130000000e-06 +
                 T * (2.897191630000000e-10 + T * (-1.708921990000000e-14))))) *
      0.0217273221075502;
  }

  // species with midpoint at T=1387 kelvin
  if (T < 1387) {
    result_mean +=
      y[36] *
      (+(+3.479357030000000e+00 - Shift) - 5.806299340000000e+04 * invT +
       T * (2.014761960000000e-02 +
            T * (-1.100364320000000e-05 +
                 T * (3.359002925000000e-09 + T * (-4.372031600000000e-13))))) *
      0.0108636610537751; // HO2CH2OCHO
    result_cap +=
      y[36] *
      (+(+3.479357030000000e+00 - Shift) +
       T * (4.029523920000000e-02 +
            T * (-3.301092960000000e-05 +
                 T * (1.343601170000000e-08 + T * (-2.186015800000000e-12))))) *
      0.0108636610537751;
  } else {
    result_mean +=
      y[36] *
      (+(+1.645842980000000e+01 - Shift) - 6.239596080000000e+04 * invT +
       T * (4.263417555000000e-03 +
            T * (-1.013711666666667e-06 +
                 T * (1.213992270000000e-10 + T * (-5.746326679999999e-15))))) *
      0.0108636610537751; // HO2CH2OCHO
    result_cap +=
      y[36] *
      (+(+1.645842980000000e+01 - Shift) +
       T * (8.526835110000000e-03 +
            T * (-3.041135000000000e-06 +
                 T * (4.855969080000000e-10 + T * (-2.873163340000000e-14))))) *
      0.0108636610537751;
  }

  // species with midpoint at T=1389 kelvin
  if (T < 1389) {
    result_mean +=
      y[34] *
      (+(+2.210296120000000e+00 - Shift) - 1.949409400000000e+04 * invT +
       T * (1.844387270000000e-02 +
            T * (-9.418718500000001e-06 +
                 T * (2.893263325000000e-09 + T * (-3.942609400000000e-13))))) *
      0.0129770695181614; // CH3OCH2O2
    result_cap +=
      y[34] *
      (+(+2.210296120000000e+00 - Shift) +
       T * (3.688774540000000e-02 +
            T * (-2.825615550000000e-05 +
                 T * (1.157305330000000e-08 + T * (-1.971304700000000e-12))))) *
      0.0129770695181614;
  } else {
    result_mean +=
      y[34] *
      (+(+1.242497290000000e+01 - Shift) - 2.296792380000000e+04 * invT +
       T * (5.935299300000000e-03 +
            T * (-1.359688440000000e-06 +
                 T * (1.588277022500000e-10 + T * (-7.388557340000000e-15))))) *
      0.0129770695181614; // CH3OCH2O2
    result_cap +=
      y[34] *
      (+(+1.242497290000000e+01 - Shift) +
       T * (1.187059860000000e-02 +
            T * (-4.079065320000000e-06 +
                 T * (6.353108090000000e-10 + T * (-3.694278670000000e-14))))) *
      0.0129770695181614;
  }

  // species with midpoint at T=1393 kelvin
  if (T < 1393) {
    result_mean +=
      y[35] *
      (+(+2.528955070000000e+00 - Shift) - 1.442933060000000e+04 * invT +
       T * (2.120641450000000e-02 +
            T * (-1.244687953333333e-05 +
                 T * (4.165983325000000e-09 + T * (-5.928866240000000e-13))))) *
      0.0129770695181614; // CH2OCH2O2H
    result_cap +=
      y[35] *
      (+(+2.528955070000000e+00 - Shift) +
       T * (4.241282900000000e-02 +
            T * (-3.734063860000000e-05 +
                 T * (1.666393330000000e-08 + T * (-2.964433120000000e-12))))) *
      0.0129770695181614;
  } else {
    result_mean +=
      y[35] *
      (+(+1.511917830000000e+01 - Shift) - 1.841148670000000e+04 * invT +
       T * (4.618594415000000e-03 +
            T * (-1.063758350000000e-06 +
                 T * (1.247786695000000e-10 + T * (-5.823249760000000e-15))))) *
      0.0129770695181614; // CH2OCH2O2H
    result_cap +=
      y[35] *
      (+(+1.511917830000000e+01 - Shift) +
       T * (9.237188830000000e-03 +
            T * (-3.191275050000000e-06 +
                 T * (4.991146780000000e-10 + T * (-2.911624880000000e-14))))) *
      0.0129770695181614;
  }

  // species with midpoint at T=1402 kelvin
  if (T < 1402) {
    result_mean +=
      y[37] *
      (+(+1.996405510000000e+00 - Shift) - 3.276287420000000e+04 * invT +
       T * (2.916131160000000e-02 +
            T * (-1.844199260000000e-05 +
                 T * (6.495263500000000e-09 + T * (-9.542820099999999e-13))))) *
      0.0091695168581567; // O2CH2OCH2O2H
    result_cap +=
      y[37] *
      (+(+1.996405510000000e+00 - Shift) +
       T * (5.832262320000000e-02 +
            T * (-5.532597780000000e-05 +
                 T * (2.598105400000000e-08 + T * (-4.771410050000000e-12))))) *
      0.0091695168581567;
  } else {
    result_mean +=
      y[37] *
      (+(+1.920380460000000e+01 - Shift) - 3.792070550000000e+04 * invT +
       T * (5.219742050000000e-03 +
            T * (-1.201943130000000e-06 +
                 T * (1.409482107500000e-10 + T * (-6.576144280000000e-15))))) *
      0.0091695168581567; // O2CH2OCH2O2H
    result_cap +=
      y[37] *
      (+(+1.920380460000000e+01 - Shift) +
       T * (1.043948410000000e-02 +
            T * (-3.605829390000000e-06 +
                 T * (5.637928430000000e-10 + T * (-3.288072140000000e-14))))) *
      0.0091695168581567;
  }

  // species with midpoint at T=1452 kelvin
  if (T < 1452) {
    result_mean +=
      y[27] *
      (+(+4.111831450000000e+00 - Shift) - 2.344145460000000e+04 * invT +
       T * (3.769253485000000e-03 +
            T * (1.257791233333333e-06 +
                 T * (-1.346865012500000e-09 + T * (2.912317740000000e-13))))) *
      0.0212616673399528; // HOCH2O
    result_cap +=
      y[27] *
      (+(+4.111831450000000e+00 - Shift) +
       T * (7.538506970000000e-03 +
            T * (3.773373700000000e-06 +
                 T * (-5.387460050000000e-09 + T * (1.456158870000000e-12))))) *
      0.0212616673399528;
  } else {
    result_mean +=
      y[27] *
      (+(+6.395215150000000e+00 - Shift) - 2.475003850000000e+04 * invT +
       T * (3.718365215000000e-03 +
            T * (-8.347411800000000e-07 +
                 T * (9.621992800000000e-11 + T * (-4.435573780000000e-15))))) *
      0.0212616673399528; // HOCH2O
    result_cap +=
      y[27] *
      (+(+6.395215150000000e+00 - Shift) +
       T * (7.436730430000000e-03 +
            T * (-2.504223540000000e-06 +
                 T * (3.848797120000000e-10 + T * (-2.217786890000000e-14))))) *
      0.0212616673399528;
  }

  // species with midpoint at T=1475 kelvin
  if (T < 1475) {
    result_mean +=
      y[32] *
      (+(+5.196908370000000e+00 - Shift) - 4.022427920000000e+04 * invT +
       T * (7.941986150000000e-03 +
            T * (1.178468490000000e-07 +
                 T * (-1.526142307500000e-09 + T * (3.893236020000000e-13))))) *
      0.0133256932691923; // OCH2OCHO
    result_cap +=
      y[32] *
      (+(+5.196908370000000e+00 - Shift) +
       T * (1.588397230000000e-02 +
            T * (3.535405470000000e-07 +
                 T * (-6.104569230000000e-09 + T * (1.946618010000000e-12))))) *
      0.0133256932691923;
  } else {
    result_mean +=
      y[32] *
      (+(+1.202339160000000e+01 - Shift) - 4.336472310000000e+04 * invT +
       T * (4.056313295000000e-03 +
            T * (-9.711882066666667e-07 +
                 T * (1.168350960000000e-10 + T * (-5.547510500000000e-15))))) *
      0.0133256932691923; // OCH2OCHO
    result_cap +=
      y[32] *
      (+(+1.202339160000000e+01 - Shift) +
       T * (8.112626590000000e-03 +
            T * (-2.913564620000000e-06 +
                 T * (4.673403840000000e-10 + T * (-2.773755250000000e-14))))) *
      0.0133256932691923;
  }

  // species with midpoint at T=1603 kelvin
  if (T < 1603) {
    result_mean +=
      y[33] *
      (+(+6.081808010000000e+00 - Shift) - 4.395261830000000e+04 * invT +
       T * (6.438417950000000e-03 +
            T * (6.813980600000000e-07 +
                 T * (-1.525387302500000e-09 + T * (3.596411180000000e-13))))) *
      0.0133256932691923; // HOCH2OCO
    result_cap +=
      y[33] *
      (+(+6.081808010000000e+00 - Shift) +
       T * (1.287683590000000e-02 +
            T * (2.044194180000000e-06 +
                 T * (-6.101549210000000e-09 + T * (1.798205590000000e-12))))) *
      0.0133256932691923;
  } else {
    result_mean +=
      y[33] *
      (+(+1.137373910000000e+01 - Shift) - 4.655757430000000e+04 * invT +
       T * (4.088319490000000e-03 +
            T * (-9.734467366666668e-07 +
                 T * (1.166739040000000e-10 + T * (-5.525536460000000e-15))))) *
      0.0133256932691923; // HOCH2OCO
    result_cap +=
      y[33] *
      (+(+1.137373910000000e+01 - Shift) +
       T * (8.176638980000000e-03 +
            T * (-2.920340210000000e-06 +
                 T * (4.666956160000000e-10 + T * (-2.762768230000000e-14))))) *
      0.0133256932691923;
  }

  // species with midpoint at T=1686 kelvin
  if (T < 1686) {
    result_mean +=
      y[29] *
      (+(+3.088397830000000e+00 - Shift) - 4.418551670000000e+04 * invT +
       T * (1.018800240000000e-02 +
            T * (-2.282590133333333e-06 +
                 T * (-1.820465507500000e-10 + T * (1.124260432000000e-13))))) *
      0.0166522347299008; // CH3OCHO
    result_cap +=
      y[29] *
      (+(+3.088397830000000e+00 - Shift) +
       T * (2.037600480000000e-02 +
            T * (-6.847770400000000e-06 +
                 T * (-7.281862030000000e-10 + T * (5.621302160000000e-13))))) *
      0.0166522347299008;
  } else {
    result_mean +=
      y[29] *
      (+(+8.691235180000000e+00 - Shift) - 4.643647690000000e+04 * invT +
       T * (5.775156100000000e-03 +
            T * (-1.425941620000000e-06 +
                 T * (1.756332647500000e-10 + T * (-8.486671040000000e-15))))) *
      0.0166522347299008; // CH3OCHO
    result_cap +=
      y[29] *
      (+(+8.691235180000000e+00 - Shift) +
       T * (1.155031220000000e-02 +
            T * (-4.277824860000000e-06 +
                 T * (7.025330590000000e-10 + T * (-4.243335520000000e-14))))) *
      0.0166522347299008;
  }

  // species with midpoint at T=2012 kelvin
  if (T < 2012) {
    result_mean +=
      y[30] *
      (+(+3.258893390000000e+00 - Shift) - 1.923772120000000e+04 * invT +
       T * (1.110731795000000e-02 +
            T * (-2.595187800000000e-06 +
                 T * (-6.037103950000000e-11 + T * (9.038289920000000e-14))))) *
      0.0163773337700622; // CH3OCH2O
    result_cap +=
      y[30] *
      (+(+3.258893390000000e+00 - Shift) +
       T * (2.221463590000000e-02 +
            T * (-7.785563400000001e-06 +
                 T * (-2.414841580000000e-10 + T * (4.519144960000000e-13))))) *
      0.0163773337700622;
  } else {
    result_mean +=
      y[30] *
      (+(+8.602618450000000e+00 - Shift) - 2.137624440000000e+04 * invT +
       T * (6.788609750000000e-03 +
            T * (-1.615538673333334e-06 +
                 T * (1.944415482500000e-10 + T * (-9.252672480000000e-15))))) *
      0.0163773337700622; // CH3OCH2O
    result_cap +=
      y[30] *
      (+(+8.602618450000000e+00 - Shift) +
       T * (1.357721950000000e-02 +
            T * (-4.846616020000000e-06 +
                 T * (7.777661930000000e-10 + T * (-4.626336240000000e-14))))) *
      0.0163773337700622;
  }

  // species with midpoint at T=2014 kelvin
  if (T < 2014) {
    result_mean +=
      y[31] *
      (+(+3.158518760000000e+00 - Shift) - 4.544888990000000e+04 * invT +
       T * (1.221628755000000e-02 +
            T * (-2.889949280000000e-06 +
                 T * (-1.483298320000000e-11 + T * (8.728000060000000e-14))))) *
      0.0161113617322936; // CH3OCH2OH
    result_cap +=
      y[31] *
      (+(+3.158518760000000e+00 - Shift) +
       T * (2.443257510000000e-02 +
            T * (-8.669847840000000e-06 +
                 T * (-5.933193279999999e-11 + T * (4.364000030000000e-13))))) *
      0.0161113617322936;
  } else {
    result_mean +=
      y[31] *
      (+(+8.709815700000000e+00 - Shift) - 4.766071150000000e+04 * invT +
       T * (7.680118600000000e-03 +
            T * (-1.803345960000000e-06 +
                 T * (2.151433615000000e-10 + T * (-1.017639504000000e-14))))) *
      0.0161113617322936; // CH3OCH2OH
    result_cap +=
      y[31] *
      (+(+8.709815700000000e+00 - Shift) +
       T * (1.536023720000000e-02 +
            T * (-5.410037880000000e-06 +
                 T * (8.605734460000000e-10 + T * (-5.088197520000000e-14))))) *
      0.0161113617322936;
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
  amrex::Real sor[39]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 39; ++id) {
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
  amrex::Real sor[39]; //  temporary storage
  amrex::Real x[39];   //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 39; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (1.0080000000000000e+00 * YOW);
  x[1] = y[1] / (2.0160000000000000e+00 * YOW);
  x[2] = y[2] / (1.4026999999999999e+01 * YOW);
  x[3] = y[3] / (1.4026999999999999e+01 * YOW);
  x[4] = y[4] / (1.5035000000000000e+01 * YOW);
  x[5] = y[5] / (1.5999000000000001e+01 * YOW);
  x[6] = y[6] / (1.6042999999999999e+01 * YOW);
  x[7] = y[7] / (1.7007000000000001e+01 * YOW);
  x[8] = y[8] / (1.8015000000000001e+01 * YOW);
  x[9] = y[9] / (2.6037999999999997e+01 * YOW);
  x[10] = y[10] / (2.7045999999999999e+01 * YOW);
  x[11] = y[11] / (2.8009999999999998e+01 * YOW);
  x[12] = y[12] / (2.8053999999999998e+01 * YOW);
  x[13] = y[13] / (2.9018000000000001e+01 * YOW);
  x[14] = y[14] / (2.9061999999999998e+01 * YOW);
  x[15] = y[15] / (3.0026000000000000e+01 * YOW);
  x[16] = y[16] / (3.0070000000000000e+01 * YOW);
  x[17] = y[17] / (3.1033999999999999e+01 * YOW);
  x[18] = y[18] / (3.1033999999999999e+01 * YOW);
  x[19] = y[19] / (3.1998000000000001e+01 * YOW);
  x[20] = y[20] / (3.3006000000000000e+01 * YOW);
  x[21] = y[21] / (3.4014000000000003e+01 * YOW);
  x[22] = y[22] / (4.4009000000000000e+01 * YOW);
  x[23] = y[23] / (4.4052999999999997e+01 * YOW);
  x[24] = y[24] / (4.5061000000000000e+01 * YOW);
  x[25] = y[25] / (4.6024999999999999e+01 * YOW);
  x[26] = y[26] / (4.6069000000000003e+01 * YOW);
  x[27] = y[27] / (4.7033000000000001e+01 * YOW);
  x[28] = y[28] / (5.9043999999999997e+01 * YOW);
  x[29] = y[29] / (6.0052000000000000e+01 * YOW);
  x[30] = y[30] / (6.1060000000000002e+01 * YOW);
  x[31] = y[31] / (6.2067999999999998e+01 * YOW);
  x[32] = y[32] / (7.5043000000000006e+01 * YOW);
  x[33] = y[33] / (7.5043000000000006e+01 * YOW);
  x[34] = y[34] / (7.7058999999999997e+01 * YOW);
  x[35] = y[35] / (7.7058999999999997e+01 * YOW);
  x[36] = y[36] / (9.2049999999999997e+01 * YOW);
  x[37] = y[37] / (1.0905700000000000e+02 * YOW);
  x[38] = y[38] / (2.8013999999999999e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 39; i++) {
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
  const amrex::Real tmax = 3000.0; // min upper bound for thermo def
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
  const amrex::Real tmax = 3000.0; // min upper bound for thermo def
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
  XW += x[2] * 1.4026999999999999e+01;     // CH2
  XW += x[3] * 1.4026999999999999e+01;     // CH2(S)
  XW += x[4] * 1.5035000000000000e+01;     // CH3
  XW += x[5] * 1.5999000000000001e+01;     // O
  XW += x[6] * 1.6042999999999999e+01;     // CH4
  XW += x[7] * 1.7007000000000001e+01;     // OH
  XW += x[8] * 1.8015000000000001e+01;     // H2O
  XW += x[9] * 2.6037999999999997e+01;     // C2H2
  XW += x[10] * 2.7045999999999999e+01;    // C2H3
  XW += x[11] * 2.8009999999999998e+01;    // CO
  XW += x[12] * 2.8053999999999998e+01;    // C2H4
  XW += x[13] * 2.9018000000000001e+01;    // HCO
  XW += x[14] * 2.9061999999999998e+01;    // C2H5
  XW += x[15] * 3.0026000000000000e+01;    // CH2O
  XW += x[16] * 3.0070000000000000e+01;    // C2H6
  XW += x[17] * 3.1033999999999999e+01;    // CH2OH
  XW += x[18] * 3.1033999999999999e+01;    // CH3O
  XW += x[19] * 3.1998000000000001e+01;    // O2
  XW += x[20] * 3.3006000000000000e+01;    // HO2
  XW += x[21] * 3.4014000000000003e+01;    // H2O2
  XW += x[22] * 4.4009000000000000e+01;    // CO2
  XW += x[23] * 4.4052999999999997e+01;    // CH3HCO
  XW += x[24] * 4.5061000000000000e+01;    // CH3OCH2
  XW += x[25] * 4.6024999999999999e+01;    // HCOOH
  XW += x[26] * 4.6069000000000003e+01;    // CH3OCH3
  XW += x[27] * 4.7033000000000001e+01;    // HOCH2O
  XW += x[28] * 5.9043999999999997e+01;    // CH3OCO
  XW += x[29] * 6.0052000000000000e+01;    // CH3OCHO
  XW += x[30] * 6.1060000000000002e+01;    // CH3OCH2O
  XW += x[31] * 6.2067999999999998e+01;    // CH3OCH2OH
  XW += x[32] * 7.5043000000000006e+01;    // OCH2OCHO
  XW += x[33] * 7.5043000000000006e+01;    // HOCH2OCO
  XW += x[34] * 7.7058999999999997e+01;    // CH3OCH2O2
  XW += x[35] * 7.7058999999999997e+01;    // CH2OCH2O2H
  XW += x[36] * 9.2049999999999997e+01;    // HO2CH2OCHO
  XW += x[37] * 1.0905700000000000e+02;    // O2CH2OCH2O2H
  XW += x[38] * 2.8013999999999999e+01;    // N2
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

  for (int i = 0; i < 39; i++) {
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
  W += c[2] * 1.4026999999999999e+01;  // CH2
  W += c[3] * 1.4026999999999999e+01;  // CH2(S)
  W += c[4] * 1.5035000000000000e+01;  // CH3
  W += c[5] * 1.5999000000000001e+01;  // O
  W += c[6] * 1.6042999999999999e+01;  // CH4
  W += c[7] * 1.7007000000000001e+01;  // OH
  W += c[8] * 1.8015000000000001e+01;  // H2O
  W += c[9] * 2.6037999999999997e+01;  // C2H2
  W += c[10] * 2.7045999999999999e+01; // C2H3
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 2.8053999999999998e+01; // C2H4
  W += c[13] * 2.9018000000000001e+01; // HCO
  W += c[14] * 2.9061999999999998e+01; // C2H5
  W += c[15] * 3.0026000000000000e+01; // CH2O
  W += c[16] * 3.0070000000000000e+01; // C2H6
  W += c[17] * 3.1033999999999999e+01; // CH2OH
  W += c[18] * 3.1033999999999999e+01; // CH3O
  W += c[19] * 3.1998000000000001e+01; // O2
  W += c[20] * 3.3006000000000000e+01; // HO2
  W += c[21] * 3.4014000000000003e+01; // H2O2
  W += c[22] * 4.4009000000000000e+01; // CO2
  W += c[23] * 4.4052999999999997e+01; // CH3HCO
  W += c[24] * 4.5061000000000000e+01; // CH3OCH2
  W += c[25] * 4.6024999999999999e+01; // HCOOH
  W += c[26] * 4.6069000000000003e+01; // CH3OCH3
  W += c[27] * 4.7033000000000001e+01; // HOCH2O
  W += c[28] * 5.9043999999999997e+01; // CH3OCO
  W += c[29] * 6.0052000000000000e+01; // CH3OCHO
  W += c[30] * 6.1060000000000002e+01; // CH3OCH2O
  W += c[31] * 6.2067999999999998e+01; // CH3OCH2OH
  W += c[32] * 7.5043000000000006e+01; // OCH2OCHO
  W += c[33] * 7.5043000000000006e+01; // HOCH2OCO
  W += c[34] * 7.7058999999999997e+01; // CH3OCH2O2
  W += c[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  W += c[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  W += c[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  W += c[38] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 39; ++id) {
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
  XW += x[2] * 1.4026999999999999e+01;       // CH2
  XW += x[3] * 1.4026999999999999e+01;       // CH2(S)
  XW += x[4] * 1.5035000000000000e+01;       // CH3
  XW += x[5] * 1.5999000000000001e+01;       // O
  XW += x[6] * 1.6042999999999999e+01;       // CH4
  XW += x[7] * 1.7007000000000001e+01;       // OH
  XW += x[8] * 1.8015000000000001e+01;       // H2O
  XW += x[9] * 2.6037999999999997e+01;       // C2H2
  XW += x[10] * 2.7045999999999999e+01;      // C2H3
  XW += x[11] * 2.8009999999999998e+01;      // CO
  XW += x[12] * 2.8053999999999998e+01;      // C2H4
  XW += x[13] * 2.9018000000000001e+01;      // HCO
  XW += x[14] * 2.9061999999999998e+01;      // C2H5
  XW += x[15] * 3.0026000000000000e+01;      // CH2O
  XW += x[16] * 3.0070000000000000e+01;      // C2H6
  XW += x[17] * 3.1033999999999999e+01;      // CH2OH
  XW += x[18] * 3.1033999999999999e+01;      // CH3O
  XW += x[19] * 3.1998000000000001e+01;      // O2
  XW += x[20] * 3.3006000000000000e+01;      // HO2
  XW += x[21] * 3.4014000000000003e+01;      // H2O2
  XW += x[22] * 4.4009000000000000e+01;      // CO2
  XW += x[23] * 4.4052999999999997e+01;      // CH3HCO
  XW += x[24] * 4.5061000000000000e+01;      // CH3OCH2
  XW += x[25] * 4.6024999999999999e+01;      // HCOOH
  XW += x[26] * 4.6069000000000003e+01;      // CH3OCH3
  XW += x[27] * 4.7033000000000001e+01;      // HOCH2O
  XW += x[28] * 5.9043999999999997e+01;      // CH3OCO
  XW += x[29] * 6.0052000000000000e+01;      // CH3OCHO
  XW += x[30] * 6.1060000000000002e+01;      // CH3OCH2O
  XW += x[31] * 6.2067999999999998e+01;      // CH3OCH2OH
  XW += x[32] * 7.5043000000000006e+01;      // OCH2OCHO
  XW += x[33] * 7.5043000000000006e+01;      // HOCH2OCO
  XW += x[34] * 7.7058999999999997e+01;      // CH3OCH2O2
  XW += x[35] * 7.7058999999999997e+01;      // CH2OCH2O2H
  XW += x[36] * 9.2049999999999997e+01;      // HO2CH2OCHO
  XW += x[37] * 1.0905700000000000e+02;      // O2CH2OCH2O2H
  XW += x[38] * 2.8013999999999999e+01;      // N2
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

  for (int i = 0; i < 39; i++) {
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
  W += c[2] * 1.4026999999999999e+01;  // CH2
  W += c[3] * 1.4026999999999999e+01;  // CH2(S)
  W += c[4] * 1.5035000000000000e+01;  // CH3
  W += c[5] * 1.5999000000000001e+01;  // O
  W += c[6] * 1.6042999999999999e+01;  // CH4
  W += c[7] * 1.7007000000000001e+01;  // OH
  W += c[8] * 1.8015000000000001e+01;  // H2O
  W += c[9] * 2.6037999999999997e+01;  // C2H2
  W += c[10] * 2.7045999999999999e+01; // C2H3
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 2.8053999999999998e+01; // C2H4
  W += c[13] * 2.9018000000000001e+01; // HCO
  W += c[14] * 2.9061999999999998e+01; // C2H5
  W += c[15] * 3.0026000000000000e+01; // CH2O
  W += c[16] * 3.0070000000000000e+01; // C2H6
  W += c[17] * 3.1033999999999999e+01; // CH2OH
  W += c[18] * 3.1033999999999999e+01; // CH3O
  W += c[19] * 3.1998000000000001e+01; // O2
  W += c[20] * 3.3006000000000000e+01; // HO2
  W += c[21] * 3.4014000000000003e+01; // H2O2
  W += c[22] * 4.4009000000000000e+01; // CO2
  W += c[23] * 4.4052999999999997e+01; // CH3HCO
  W += c[24] * 4.5061000000000000e+01; // CH3OCH2
  W += c[25] * 4.6024999999999999e+01; // HCOOH
  W += c[26] * 4.6069000000000003e+01; // CH3OCH3
  W += c[27] * 4.7033000000000001e+01; // HOCH2O
  W += c[28] * 5.9043999999999997e+01; // CH3OCO
  W += c[29] * 6.0052000000000000e+01; // CH3OCHO
  W += c[30] * 6.1060000000000002e+01; // CH3OCH2O
  W += c[31] * 6.2067999999999998e+01; // CH3OCH2OH
  W += c[32] * 7.5043000000000006e+01; // OCH2OCHO
  W += c[33] * 7.5043000000000006e+01; // HOCH2OCO
  W += c[34] * 7.7058999999999997e+01; // CH3OCH2O2
  W += c[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  W += c[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  W += c[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  W += c[38] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 39; ++id) {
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

  for (int i = 0; i < 39; i++) {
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
  XW += x[2] * 1.4026999999999999e+01;  // CH2
  XW += x[3] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[4] * 1.5035000000000000e+01;  // CH3
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.6042999999999999e+01;  // CH4
  XW += x[7] * 1.7007000000000001e+01;  // OH
  XW += x[8] * 1.8015000000000001e+01;  // H2O
  XW += x[9] * 2.6037999999999997e+01;  // C2H2
  XW += x[10] * 2.7045999999999999e+01; // C2H3
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 2.8053999999999998e+01; // C2H4
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 2.9061999999999998e+01; // C2H5
  XW += x[15] * 3.0026000000000000e+01; // CH2O
  XW += x[16] * 3.0070000000000000e+01; // C2H6
  XW += x[17] * 3.1033999999999999e+01; // CH2OH
  XW += x[18] * 3.1033999999999999e+01; // CH3O
  XW += x[19] * 3.1998000000000001e+01; // O2
  XW += x[20] * 3.3006000000000000e+01; // HO2
  XW += x[21] * 3.4014000000000003e+01; // H2O2
  XW += x[22] * 4.4009000000000000e+01; // CO2
  XW += x[23] * 4.4052999999999997e+01; // CH3HCO
  XW += x[24] * 4.5061000000000000e+01; // CH3OCH2
  XW += x[25] * 4.6024999999999999e+01; // HCOOH
  XW += x[26] * 4.6069000000000003e+01; // CH3OCH3
  XW += x[27] * 4.7033000000000001e+01; // HOCH2O
  XW += x[28] * 5.9043999999999997e+01; // CH3OCO
  XW += x[29] * 6.0052000000000000e+01; // CH3OCHO
  XW += x[30] * 6.1060000000000002e+01; // CH3OCH2O
  XW += x[31] * 6.2067999999999998e+01; // CH3OCH2OH
  XW += x[32] * 7.5043000000000006e+01; // OCH2OCHO
  XW += x[33] * 7.5043000000000006e+01; // HOCH2OCO
  XW += x[34] * 7.7058999999999997e+01; // CH3OCH2O2
  XW += x[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  XW += x[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  XW += x[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  XW += x[38] * 2.8013999999999999e+01; // N2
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
  W += c[2] * 1.4026999999999999e+01;  // CH2
  W += c[3] * 1.4026999999999999e+01;  // CH2(S)
  W += c[4] * 1.5035000000000000e+01;  // CH3
  W += c[5] * 1.5999000000000001e+01;  // O
  W += c[6] * 1.6042999999999999e+01;  // CH4
  W += c[7] * 1.7007000000000001e+01;  // OH
  W += c[8] * 1.8015000000000001e+01;  // H2O
  W += c[9] * 2.6037999999999997e+01;  // C2H2
  W += c[10] * 2.7045999999999999e+01; // C2H3
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 2.8053999999999998e+01; // C2H4
  W += c[13] * 2.9018000000000001e+01; // HCO
  W += c[14] * 2.9061999999999998e+01; // C2H5
  W += c[15] * 3.0026000000000000e+01; // CH2O
  W += c[16] * 3.0070000000000000e+01; // C2H6
  W += c[17] * 3.1033999999999999e+01; // CH2OH
  W += c[18] * 3.1033999999999999e+01; // CH3O
  W += c[19] * 3.1998000000000001e+01; // O2
  W += c[20] * 3.3006000000000000e+01; // HO2
  W += c[21] * 3.4014000000000003e+01; // H2O2
  W += c[22] * 4.4009000000000000e+01; // CO2
  W += c[23] * 4.4052999999999997e+01; // CH3HCO
  W += c[24] * 4.5061000000000000e+01; // CH3OCH2
  W += c[25] * 4.6024999999999999e+01; // HCOOH
  W += c[26] * 4.6069000000000003e+01; // CH3OCH3
  W += c[27] * 4.7033000000000001e+01; // HOCH2O
  W += c[28] * 5.9043999999999997e+01; // CH3OCO
  W += c[29] * 6.0052000000000000e+01; // CH3OCHO
  W += c[30] * 6.1060000000000002e+01; // CH3OCH2O
  W += c[31] * 6.2067999999999998e+01; // CH3OCH2OH
  W += c[32] * 7.5043000000000006e+01; // OCH2OCHO
  W += c[33] * 7.5043000000000006e+01; // HOCH2OCO
  W += c[34] * 7.7058999999999997e+01; // CH3OCH2O2
  W += c[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  W += c[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  W += c[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  W += c[38] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 39; ++id) {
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

  for (int i = 0; i < 39; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 39; i++) {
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
  for (int i = 0; i < 39; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 39; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 39; i++) {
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

  for (int i = 0; i < 39; i++) {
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
  XW += x[2] * 1.4026999999999999e+01;  // CH2
  XW += x[3] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[4] * 1.5035000000000000e+01;  // CH3
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.6042999999999999e+01;  // CH4
  XW += x[7] * 1.7007000000000001e+01;  // OH
  XW += x[8] * 1.8015000000000001e+01;  // H2O
  XW += x[9] * 2.6037999999999997e+01;  // C2H2
  XW += x[10] * 2.7045999999999999e+01; // C2H3
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 2.8053999999999998e+01; // C2H4
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 2.9061999999999998e+01; // C2H5
  XW += x[15] * 3.0026000000000000e+01; // CH2O
  XW += x[16] * 3.0070000000000000e+01; // C2H6
  XW += x[17] * 3.1033999999999999e+01; // CH2OH
  XW += x[18] * 3.1033999999999999e+01; // CH3O
  XW += x[19] * 3.1998000000000001e+01; // O2
  XW += x[20] * 3.3006000000000000e+01; // HO2
  XW += x[21] * 3.4014000000000003e+01; // H2O2
  XW += x[22] * 4.4009000000000000e+01; // CO2
  XW += x[23] * 4.4052999999999997e+01; // CH3HCO
  XW += x[24] * 4.5061000000000000e+01; // CH3OCH2
  XW += x[25] * 4.6024999999999999e+01; // HCOOH
  XW += x[26] * 4.6069000000000003e+01; // CH3OCH3
  XW += x[27] * 4.7033000000000001e+01; // HOCH2O
  XW += x[28] * 5.9043999999999997e+01; // CH3OCO
  XW += x[29] * 6.0052000000000000e+01; // CH3OCHO
  XW += x[30] * 6.1060000000000002e+01; // CH3OCH2O
  XW += x[31] * 6.2067999999999998e+01; // CH3OCH2OH
  XW += x[32] * 7.5043000000000006e+01; // OCH2OCHO
  XW += x[33] * 7.5043000000000006e+01; // HOCH2OCO
  XW += x[34] * 7.7058999999999997e+01; // CH3OCH2O2
  XW += x[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  XW += x[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  XW += x[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  XW += x[38] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 1.0080000000000000e+00 * XWinv;
  y[1] = x[1] * 2.0160000000000000e+00 * XWinv;
  y[2] = x[2] * 1.4026999999999999e+01 * XWinv;
  y[3] = x[3] * 1.4026999999999999e+01 * XWinv;
  y[4] = x[4] * 1.5035000000000000e+01 * XWinv;
  y[5] = x[5] * 1.5999000000000001e+01 * XWinv;
  y[6] = x[6] * 1.6042999999999999e+01 * XWinv;
  y[7] = x[7] * 1.7007000000000001e+01 * XWinv;
  y[8] = x[8] * 1.8015000000000001e+01 * XWinv;
  y[9] = x[9] * 2.6037999999999997e+01 * XWinv;
  y[10] = x[10] * 2.7045999999999999e+01 * XWinv;
  y[11] = x[11] * 2.8009999999999998e+01 * XWinv;
  y[12] = x[12] * 2.8053999999999998e+01 * XWinv;
  y[13] = x[13] * 2.9018000000000001e+01 * XWinv;
  y[14] = x[14] * 2.9061999999999998e+01 * XWinv;
  y[15] = x[15] * 3.0026000000000000e+01 * XWinv;
  y[16] = x[16] * 3.0070000000000000e+01 * XWinv;
  y[17] = x[17] * 3.1033999999999999e+01 * XWinv;
  y[18] = x[18] * 3.1033999999999999e+01 * XWinv;
  y[19] = x[19] * 3.1998000000000001e+01 * XWinv;
  y[20] = x[20] * 3.3006000000000000e+01 * XWinv;
  y[21] = x[21] * 3.4014000000000003e+01 * XWinv;
  y[22] = x[22] * 4.4009000000000000e+01 * XWinv;
  y[23] = x[23] * 4.4052999999999997e+01 * XWinv;
  y[24] = x[24] * 4.5061000000000000e+01 * XWinv;
  y[25] = x[25] * 4.6024999999999999e+01 * XWinv;
  y[26] = x[26] * 4.6069000000000003e+01 * XWinv;
  y[27] = x[27] * 4.7033000000000001e+01 * XWinv;
  y[28] = x[28] * 5.9043999999999997e+01 * XWinv;
  y[29] = x[29] * 6.0052000000000000e+01 * XWinv;
  y[30] = x[30] * 6.1060000000000002e+01 * XWinv;
  y[31] = x[31] * 6.2067999999999998e+01 * XWinv;
  y[32] = x[32] * 7.5043000000000006e+01 * XWinv;
  y[33] = x[33] * 7.5043000000000006e+01 * XWinv;
  y[34] = x[34] * 7.7058999999999997e+01 * XWinv;
  y[35] = x[35] * 7.7058999999999997e+01 * XWinv;
  y[36] = x[36] * 9.2049999999999997e+01 * XWinv;
  y[37] = x[37] * 1.0905700000000000e+02 * XWinv;
  y[38] = x[38] * 2.8013999999999999e+01 * XWinv;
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
  for (int id = 0; id < 39; ++id) {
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
  XW += x[2] * 1.4026999999999999e+01;  // CH2
  XW += x[3] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[4] * 1.5035000000000000e+01;  // CH3
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.6042999999999999e+01;  // CH4
  XW += x[7] * 1.7007000000000001e+01;  // OH
  XW += x[8] * 1.8015000000000001e+01;  // H2O
  XW += x[9] * 2.6037999999999997e+01;  // C2H2
  XW += x[10] * 2.7045999999999999e+01; // C2H3
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 2.8053999999999998e+01; // C2H4
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 2.9061999999999998e+01; // C2H5
  XW += x[15] * 3.0026000000000000e+01; // CH2O
  XW += x[16] * 3.0070000000000000e+01; // C2H6
  XW += x[17] * 3.1033999999999999e+01; // CH2OH
  XW += x[18] * 3.1033999999999999e+01; // CH3O
  XW += x[19] * 3.1998000000000001e+01; // O2
  XW += x[20] * 3.3006000000000000e+01; // HO2
  XW += x[21] * 3.4014000000000003e+01; // H2O2
  XW += x[22] * 4.4009000000000000e+01; // CO2
  XW += x[23] * 4.4052999999999997e+01; // CH3HCO
  XW += x[24] * 4.5061000000000000e+01; // CH3OCH2
  XW += x[25] * 4.6024999999999999e+01; // HCOOH
  XW += x[26] * 4.6069000000000003e+01; // CH3OCH3
  XW += x[27] * 4.7033000000000001e+01; // HOCH2O
  XW += x[28] * 5.9043999999999997e+01; // CH3OCO
  XW += x[29] * 6.0052000000000000e+01; // CH3OCHO
  XW += x[30] * 6.1060000000000002e+01; // CH3OCH2O
  XW += x[31] * 6.2067999999999998e+01; // CH3OCH2OH
  XW += x[32] * 7.5043000000000006e+01; // OCH2OCHO
  XW += x[33] * 7.5043000000000006e+01; // HOCH2OCO
  XW += x[34] * 7.7058999999999997e+01; // CH3OCH2O2
  XW += x[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  XW += x[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  XW += x[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  XW += x[38] * 2.8013999999999999e+01; // N2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 39; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 39; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 39; ++id) {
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
  CW += c[2] * 1.4026999999999999e+01;  // CH2
  CW += c[3] * 1.4026999999999999e+01;  // CH2(S)
  CW += c[4] * 1.5035000000000000e+01;  // CH3
  CW += c[5] * 1.5999000000000001e+01;  // O
  CW += c[6] * 1.6042999999999999e+01;  // CH4
  CW += c[7] * 1.7007000000000001e+01;  // OH
  CW += c[8] * 1.8015000000000001e+01;  // H2O
  CW += c[9] * 2.6037999999999997e+01;  // C2H2
  CW += c[10] * 2.7045999999999999e+01; // C2H3
  CW += c[11] * 2.8009999999999998e+01; // CO
  CW += c[12] * 2.8053999999999998e+01; // C2H4
  CW += c[13] * 2.9018000000000001e+01; // HCO
  CW += c[14] * 2.9061999999999998e+01; // C2H5
  CW += c[15] * 3.0026000000000000e+01; // CH2O
  CW += c[16] * 3.0070000000000000e+01; // C2H6
  CW += c[17] * 3.1033999999999999e+01; // CH2OH
  CW += c[18] * 3.1033999999999999e+01; // CH3O
  CW += c[19] * 3.1998000000000001e+01; // O2
  CW += c[20] * 3.3006000000000000e+01; // HO2
  CW += c[21] * 3.4014000000000003e+01; // H2O2
  CW += c[22] * 4.4009000000000000e+01; // CO2
  CW += c[23] * 4.4052999999999997e+01; // CH3HCO
  CW += c[24] * 4.5061000000000000e+01; // CH3OCH2
  CW += c[25] * 4.6024999999999999e+01; // HCOOH
  CW += c[26] * 4.6069000000000003e+01; // CH3OCH3
  CW += c[27] * 4.7033000000000001e+01; // HOCH2O
  CW += c[28] * 5.9043999999999997e+01; // CH3OCO
  CW += c[29] * 6.0052000000000000e+01; // CH3OCHO
  CW += c[30] * 6.1060000000000002e+01; // CH3OCH2O
  CW += c[31] * 6.2067999999999998e+01; // CH3OCH2OH
  CW += c[32] * 7.5043000000000006e+01; // OCH2OCHO
  CW += c[33] * 7.5043000000000006e+01; // HOCH2OCO
  CW += c[34] * 7.7058999999999997e+01; // CH3OCH2O2
  CW += c[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  CW += c[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  CW += c[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  CW += c[38] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 1.0080000000000000e+00 * CWinv;
  y[1] = c[1] * 2.0160000000000000e+00 * CWinv;
  y[2] = c[2] * 1.4026999999999999e+01 * CWinv;
  y[3] = c[3] * 1.4026999999999999e+01 * CWinv;
  y[4] = c[4] * 1.5035000000000000e+01 * CWinv;
  y[5] = c[5] * 1.5999000000000001e+01 * CWinv;
  y[6] = c[6] * 1.6042999999999999e+01 * CWinv;
  y[7] = c[7] * 1.7007000000000001e+01 * CWinv;
  y[8] = c[8] * 1.8015000000000001e+01 * CWinv;
  y[9] = c[9] * 2.6037999999999997e+01 * CWinv;
  y[10] = c[10] * 2.7045999999999999e+01 * CWinv;
  y[11] = c[11] * 2.8009999999999998e+01 * CWinv;
  y[12] = c[12] * 2.8053999999999998e+01 * CWinv;
  y[13] = c[13] * 2.9018000000000001e+01 * CWinv;
  y[14] = c[14] * 2.9061999999999998e+01 * CWinv;
  y[15] = c[15] * 3.0026000000000000e+01 * CWinv;
  y[16] = c[16] * 3.0070000000000000e+01 * CWinv;
  y[17] = c[17] * 3.1033999999999999e+01 * CWinv;
  y[18] = c[18] * 3.1033999999999999e+01 * CWinv;
  y[19] = c[19] * 3.1998000000000001e+01 * CWinv;
  y[20] = c[20] * 3.3006000000000000e+01 * CWinv;
  y[21] = c[21] * 3.4014000000000003e+01 * CWinv;
  y[22] = c[22] * 4.4009000000000000e+01 * CWinv;
  y[23] = c[23] * 4.4052999999999997e+01 * CWinv;
  y[24] = c[24] * 4.5061000000000000e+01 * CWinv;
  y[25] = c[25] * 4.6024999999999999e+01 * CWinv;
  y[26] = c[26] * 4.6069000000000003e+01 * CWinv;
  y[27] = c[27] * 4.7033000000000001e+01 * CWinv;
  y[28] = c[28] * 5.9043999999999997e+01 * CWinv;
  y[29] = c[29] * 6.0052000000000000e+01 * CWinv;
  y[30] = c[30] * 6.1060000000000002e+01 * CWinv;
  y[31] = c[31] * 6.2067999999999998e+01 * CWinv;
  y[32] = c[32] * 7.5043000000000006e+01 * CWinv;
  y[33] = c[33] * 7.5043000000000006e+01 * CWinv;
  y[34] = c[34] * 7.7058999999999997e+01 * CWinv;
  y[35] = c[35] * 7.7058999999999997e+01 * CWinv;
  y[36] = c[36] * 9.2049999999999997e+01 * CWinv;
  y[37] = c[37] * 1.0905700000000000e+02 * CWinv;
  y[38] = c[38] * 2.8013999999999999e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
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
  for (int id = 0; id < 39; ++id) {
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
  for (int id = 0; id < 39; ++id) {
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
  for (int id = 0; id < 39; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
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
  cvms[2] *= 5.927470320206203e+06;  // CH2
  cvms[3] *= 5.927470320206203e+06;  // CH2(S)
  cvms[4] *= 5.530071578419182e+06;  // CH3
  cvms[5] *= 5.196863940342046e+06;  // O
  cvms[6] *= 5.182610869633635e+06;  // CH4
  cvms[7] *= 4.888847308845322e+06;  // OH
  cvms[8] *= 4.615299815794193e+06;  // H2O
  cvms[9] *= 3.193203248388218e+06;  // C2H2
  cvms[10] *= 3.074193085170909e+06; // C2H3
  cvms[11] *= 2.968390795484913e+06; // CO
  cvms[12] *= 2.963735160103101e+06; // C2H4
  cvms[13] *= 2.865277627042952e+06; // HCO
  cvms[14] *= 2.860939583701480e+06; // C2H5
  cvms[15] *= 2.769087663409458e+06; // CH2O
  cvms[16] *= 2.765035789209591e+06; // C2H6
  cvms[17] *= 2.679146297013998e+06; // CH2OH
  cvms[18] *= 2.679146297013998e+06; // CH3O
  cvms[19] *= 2.598431970171023e+06; // O2
  cvms[20] *= 2.519076112874398e+06; // HO2
  cvms[21] *= 2.444423654422661e+06; // H2O2
  cvms[22] *= 1.889264154639560e+06; // CO2
  cvms[23] *= 1.887377163451579e+06; // CH3HCO
  cvms[24] *= 1.845157146568705e+06; // CH3OCH2
  cvms[25] *= 1.806510074558010e+06; // HCOOH
  cvms[26] *= 1.804784696466873e+06; // CH3OCH3
  cvms[27] *= 1.767793382976472e+06; // HOCH2O
  cvms[28] *= 1.408180783509457e+06; // CH3OCO
  cvms[29] *= 1.384543831704729e+06; // CH3OCHO
  cvms[30] *= 1.361687294162011e+06; // CH3OCH2O
  cvms[31] *= 1.339573148506999e+06; // CH3OCH2OH
  cvms[32] *= 1.107959785476759e+06; // OCH2OCHO
  cvms[33] *= 1.107959785476759e+06; // HOCH2OCO
  cvms[34] *= 1.078973594019289e+06; // CH3OCH2O2
  cvms[35] *= 1.078973594019289e+06; // CH2OCH2O2H
  cvms[36] *= 9.032550372790049e+05; // HO2CH2OCHO
  cvms[37] *= 7.623960514367019e+05; // O2CH2OCH2O2H
  cvms[38] *= 2.967966951578939e+06; // N2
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
  cpms[2] *= 5.927470320206203e+06;  // CH2
  cpms[3] *= 5.927470320206203e+06;  // CH2(S)
  cpms[4] *= 5.530071578419182e+06;  // CH3
  cpms[5] *= 5.196863940342046e+06;  // O
  cpms[6] *= 5.182610869633635e+06;  // CH4
  cpms[7] *= 4.888847308845322e+06;  // OH
  cpms[8] *= 4.615299815794193e+06;  // H2O
  cpms[9] *= 3.193203248388218e+06;  // C2H2
  cpms[10] *= 3.074193085170909e+06; // C2H3
  cpms[11] *= 2.968390795484913e+06; // CO
  cpms[12] *= 2.963735160103101e+06; // C2H4
  cpms[13] *= 2.865277627042952e+06; // HCO
  cpms[14] *= 2.860939583701480e+06; // C2H5
  cpms[15] *= 2.769087663409458e+06; // CH2O
  cpms[16] *= 2.765035789209591e+06; // C2H6
  cpms[17] *= 2.679146297013998e+06; // CH2OH
  cpms[18] *= 2.679146297013998e+06; // CH3O
  cpms[19] *= 2.598431970171023e+06; // O2
  cpms[20] *= 2.519076112874398e+06; // HO2
  cpms[21] *= 2.444423654422661e+06; // H2O2
  cpms[22] *= 1.889264154639560e+06; // CO2
  cpms[23] *= 1.887377163451579e+06; // CH3HCO
  cpms[24] *= 1.845157146568705e+06; // CH3OCH2
  cpms[25] *= 1.806510074558010e+06; // HCOOH
  cpms[26] *= 1.804784696466873e+06; // CH3OCH3
  cpms[27] *= 1.767793382976472e+06; // HOCH2O
  cpms[28] *= 1.408180783509457e+06; // CH3OCO
  cpms[29] *= 1.384543831704729e+06; // CH3OCHO
  cpms[30] *= 1.361687294162011e+06; // CH3OCH2O
  cpms[31] *= 1.339573148506999e+06; // CH3OCH2OH
  cpms[32] *= 1.107959785476759e+06; // OCH2OCHO
  cpms[33] *= 1.107959785476759e+06; // HOCH2OCO
  cpms[34] *= 1.078973594019289e+06; // CH3OCH2O2
  cpms[35] *= 1.078973594019289e+06; // CH2OCH2O2H
  cpms[36] *= 9.032550372790049e+05; // HO2CH2OCHO
  cpms[37] *= 7.623960514367019e+05; // O2CH2OCH2O2H
  cpms[38] *= 2.967966951578939e+06; // N2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 39; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 39; i++) {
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
  sms[2] *= 5.927470320206203e+06;  // CH2
  sms[3] *= 5.927470320206203e+06;  // CH2(S)
  sms[4] *= 5.530071578419182e+06;  // CH3
  sms[5] *= 5.196863940342046e+06;  // O
  sms[6] *= 5.182610869633635e+06;  // CH4
  sms[7] *= 4.888847308845322e+06;  // OH
  sms[8] *= 4.615299815794193e+06;  // H2O
  sms[9] *= 3.193203248388218e+06;  // C2H2
  sms[10] *= 3.074193085170909e+06; // C2H3
  sms[11] *= 2.968390795484913e+06; // CO
  sms[12] *= 2.963735160103101e+06; // C2H4
  sms[13] *= 2.865277627042952e+06; // HCO
  sms[14] *= 2.860939583701480e+06; // C2H5
  sms[15] *= 2.769087663409458e+06; // CH2O
  sms[16] *= 2.765035789209591e+06; // C2H6
  sms[17] *= 2.679146297013998e+06; // CH2OH
  sms[18] *= 2.679146297013998e+06; // CH3O
  sms[19] *= 2.598431970171023e+06; // O2
  sms[20] *= 2.519076112874398e+06; // HO2
  sms[21] *= 2.444423654422661e+06; // H2O2
  sms[22] *= 1.889264154639560e+06; // CO2
  sms[23] *= 1.887377163451579e+06; // CH3HCO
  sms[24] *= 1.845157146568705e+06; // CH3OCH2
  sms[25] *= 1.806510074558010e+06; // HCOOH
  sms[26] *= 1.804784696466873e+06; // CH3OCH3
  sms[27] *= 1.767793382976472e+06; // HOCH2O
  sms[28] *= 1.408180783509457e+06; // CH3OCO
  sms[29] *= 1.384543831704729e+06; // CH3OCHO
  sms[30] *= 1.361687294162011e+06; // CH3OCH2O
  sms[31] *= 1.339573148506999e+06; // CH3OCH2OH
  sms[32] *= 1.107959785476759e+06; // OCH2OCHO
  sms[33] *= 1.107959785476759e+06; // HOCH2OCO
  sms[34] *= 1.078973594019289e+06; // CH3OCH2O2
  sms[35] *= 1.078973594019289e+06; // CH2OCH2O2H
  sms[36] *= 9.032550372790049e+05; // HO2CH2OCHO
  sms[37] *= 7.623960514367019e+05; // O2CH2OCH2O2H
  sms[38] *= 2.967966951578939e+06; // N2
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
  qf[0] = sc[0] * sc[19];
  qr[0] = sc[20];

  // reaction 15: H2O2 (+M) <=> 2 OH (+M)
  qf[1] = sc[21];
  qr[1] = (sc[7] * sc[7]);

  // reaction 47: 2 CH3 (+M) <=> C2H6 (+M)
  qf[2] = (sc[4] * sc[4]);
  qr[2] = sc[16];

  // reaction 48: CH3 + H (+M) <=> CH4 (+M)
  qf[3] = sc[0] * sc[4];
  qr[3] = sc[6];

  // reaction 85: C2H5 + H (+M) <=> C2H6 (+M)
  qf[4] = sc[0] * sc[14];
  qr[4] = sc[16];

  // reaction 92: C2H4 (+M) <=> C2H2 + H2 (+M)
  qf[5] = sc[12];
  qr[5] = sc[1] * sc[9];

  // reaction 93: C2H4 + H (+M) <=> C2H5 (+M)
  qf[6] = sc[0] * sc[12];
  qr[6] = sc[14];

  // reaction 94: C2H3 + H (+M) <=> C2H4 (+M)
  qf[7] = sc[0] * sc[10];
  qr[7] = sc[12];

  // reaction 108: C2H2 + H (+M) <=> C2H3 (+M)
  qf[8] = sc[0] * sc[9];
  qr[8] = sc[10];

  // reaction 111: CH2 + H (+M) <=> CH3 (+M)
  qf[9] = sc[0] * sc[2];
  qr[9] = sc[4];

  // reaction 21: CO + O (+M) <=> CO2 (+M)
  qf[10] = sc[5] * sc[11];
  qr[10] = sc[22];

  // reaction 4: H2 + M <=> 2 H + M
  qf[11] = sc[1];
  qr[11] = (sc[0] * sc[0]);

  // reaction 5: 2 O + M <=> O2 + M
  qf[12] = (sc[5] * sc[5]);
  qr[12] = sc[19];

  // reaction 6: H + O + M <=> OH + M
  qf[13] = sc[0] * sc[5];
  qr[13] = sc[7];

  // reaction 7: H + OH + M <=> H2O + M
  qf[14] = sc[0] * sc[7];
  qr[14] = sc[8];

  // reaction 25: HCO + M <=> CO + H + M
  qf[15] = sc[13];
  qr[15] = sc[0] * sc[11];

  // reaction 35: CH2O + M <=> H + HCO + M
  qf[16] = sc[15];
  qr[16] = sc[0] * sc[13];

  // reaction 36: CH2O + M <=> CO + H2 + M
  qf[17] = sc[15];
  qr[17] = sc[1] * sc[11];

  // reaction 54: CH2OH + M <=> CH2O + H + M
  qf[18] = sc[17];
  qr[18] = sc[0] * sc[15];

  // reaction 63: CH3O + M <=> CH2O + H + M
  qf[19] = sc[18];
  qr[19] = sc[0] * sc[15];

  // reaction 118: CH2(S) + M <=> CH2 + M
  qf[20] = sc[3];
  qr[20] = sc[2];

  // reaction 165: HCOOH + M <=> CO + H2O + M
  qf[21] = sc[25];
  qr[21] = sc[8] * sc[11];

  // reaction 166: HCOOH + M <=> CO2 + H2 + M
  qf[22] = sc[25];
  qr[22] = sc[1] * sc[22];

  // reaction 169: HCOOH + OH <=> CO + H2O + OH
  qf[23] = sc[7] * sc[25];
  qr[23] = sc[7] * sc[8] * sc[11];

  // reaction 170: HCOOH + H <=> CO2 + H2 + H
  qf[24] = sc[0] * sc[25];
  qr[24] = sc[0] * sc[1] * sc[22];

  // reaction 0: H + O2 <=> O + OH
  qf[25] = sc[0] * sc[19];
  qr[25] = sc[5] * sc[7];

  // reaction 1: H2 + O <=> H + OH
  qf[26] = sc[1] * sc[5];
  qr[26] = sc[0] * sc[7];

  // reaction 2: H2 + OH <=> H + H2O
  qf[27] = sc[1] * sc[7];
  qr[27] = sc[0] * sc[8];

  // reaction 3: H2O + O <=> 2 OH
  qf[28] = sc[5] * sc[8];
  qr[28] = (sc[7] * sc[7]);

  // reaction 9: H + HO2 <=> H2 + O2
  qf[29] = sc[0] * sc[20];
  qr[29] = sc[1] * sc[19];

  // reaction 10: H + HO2 <=> 2 OH
  qf[30] = sc[0] * sc[20];
  qr[30] = (sc[7] * sc[7]);

  // reaction 11: HO2 + O <=> O2 + OH
  qf[31] = sc[5] * sc[20];
  qr[31] = sc[7] * sc[19];

  // reaction 12: HO2 + OH <=> H2O + O2
  qf[32] = sc[7] * sc[20];
  qr[32] = sc[8] * sc[19];

  // reaction 13: 2 HO2 <=> H2O2 + O2
  qf[33] = (sc[20] * sc[20]);
  qr[33] = sc[19] * sc[21];

  // reaction 14: 2 HO2 <=> H2O2 + O2
  qf[34] = (sc[20] * sc[20]);
  qr[34] = sc[19] * sc[21];

  // reaction 16: H + H2O2 <=> H2O + OH
  qf[35] = sc[0] * sc[21];
  qr[35] = sc[7] * sc[8];

  // reaction 17: H + H2O2 <=> H2 + HO2
  qf[36] = sc[0] * sc[21];
  qr[36] = sc[1] * sc[20];

  // reaction 18: H2O2 + O <=> HO2 + OH
  qf[37] = sc[5] * sc[21];
  qr[37] = sc[7] * sc[20];

  // reaction 19: H2O2 + OH <=> H2O + HO2
  qf[38] = sc[7] * sc[21];
  qr[38] = sc[8] * sc[20];

  // reaction 20: H2O2 + OH <=> H2O + HO2
  qf[39] = sc[7] * sc[21];
  qr[39] = sc[8] * sc[20];

  // reaction 22: CO + O2 <=> CO2 + O
  qf[40] = sc[11] * sc[19];
  qr[40] = sc[5] * sc[22];

  // reaction 23: CO + HO2 <=> CO2 + OH
  qf[41] = sc[11] * sc[20];
  qr[41] = sc[7] * sc[22];

  // reaction 24: CO + OH <=> CO2 + H
  qf[42] = sc[7] * sc[11];
  qr[42] = sc[0] * sc[22];

  // reaction 26: HCO + O2 <=> CO + HO2
  qf[43] = sc[13] * sc[19];
  qr[43] = sc[11] * sc[20];

  // reaction 27: H + HCO <=> CO + H2
  qf[44] = sc[0] * sc[13];
  qr[44] = sc[1] * sc[11];

  // reaction 28: HCO + O <=> CO + OH
  qf[45] = sc[5] * sc[13];
  qr[45] = sc[7] * sc[11];

  // reaction 29: HCO + OH <=> CO + H2O
  qf[46] = sc[7] * sc[13];
  qr[46] = sc[8] * sc[11];

  // reaction 30: HCO + O <=> CO2 + H
  qf[47] = sc[5] * sc[13];
  qr[47] = sc[0] * sc[22];

  // reaction 31: HCO + HO2 <=> CO2 + H + OH
  qf[48] = sc[13] * sc[20];
  qr[48] = sc[0] * sc[7] * sc[22];

  // reaction 32: 2 HCO <=> 2 CO + H2
  qf[49] = (sc[13] * sc[13]);
  qr[49] = sc[1] * (sc[11] * sc[11]);

  // reaction 33: CH3 + HCO <=> CH4 + CO
  qf[50] = sc[4] * sc[13];
  qr[50] = sc[6] * sc[11];

  // reaction 34: 2 HCO <=> CH2O + CO
  qf[51] = (sc[13] * sc[13]);
  qr[51] = sc[11] * sc[15];

  // reaction 37: CH2O + H <=> H2 + HCO
  qf[52] = sc[0] * sc[15];
  qr[52] = sc[1] * sc[13];

  // reaction 38: CH2O + O <=> HCO + OH
  qf[53] = sc[5] * sc[15];
  qr[53] = sc[7] * sc[13];

  // reaction 39: CH2O + OH <=> H2O + HCO
  qf[54] = sc[7] * sc[15];
  qr[54] = sc[8] * sc[13];

  // reaction 40: CH2O + O2 <=> HCO + HO2
  qf[55] = sc[15] * sc[19];
  qr[55] = sc[13] * sc[20];

  // reaction 41: CH2O + HO2 <=> H2O2 + HCO
  qf[56] = sc[15] * sc[20];
  qr[56] = sc[13] * sc[21];

  // reaction 42: CH2O + CH3 <=> CH4 + HCO
  qf[57] = sc[4] * sc[15];
  qr[57] = sc[6] * sc[13];

  // reaction 43: CH3 + O <=> CH2O + H
  qf[58] = sc[4] * sc[5];
  qr[58] = sc[0] * sc[15];

  // reaction 44: CH3 + O2 <=> CH3O + O
  qf[59] = sc[4] * sc[19];
  qr[59] = sc[5] * sc[18];

  // reaction 45: CH3 + O2 <=> CH2O + OH
  qf[60] = sc[4] * sc[19];
  qr[60] = sc[7] * sc[15];

  // reaction 46: CH3 + HO2 <=> CH3O + OH
  qf[61] = sc[4] * sc[20];
  qr[61] = sc[7] * sc[18];

  // reaction 49: CH4 + H <=> CH3 + H2
  qf[62] = sc[0] * sc[6];
  qr[62] = sc[1] * sc[4];

  // reaction 50: CH4 + O <=> CH3 + OH
  qf[63] = sc[5] * sc[6];
  qr[63] = sc[4] * sc[7];

  // reaction 51: CH4 + OH <=> CH3 + H2O
  qf[64] = sc[6] * sc[7];
  qr[64] = sc[4] * sc[8];

  // reaction 52: CH3 + HO2 <=> CH4 + O2
  qf[65] = sc[4] * sc[20];
  qr[65] = sc[6] * sc[19];

  // reaction 53: CH4 + HO2 <=> CH3 + H2O2
  qf[66] = sc[6] * sc[20];
  qr[66] = sc[4] * sc[21];

  // reaction 55: CH2OH + H <=> CH2O + H2
  qf[67] = sc[0] * sc[17];
  qr[67] = sc[1] * sc[15];

  // reaction 56: CH2OH + H <=> CH3 + OH
  qf[68] = sc[0] * sc[17];
  qr[68] = sc[4] * sc[7];

  // reaction 57: CH2OH + O <=> CH2O + OH
  qf[69] = sc[5] * sc[17];
  qr[69] = sc[7] * sc[15];

  // reaction 58: CH2OH + OH <=> CH2O + H2O
  qf[70] = sc[7] * sc[17];
  qr[70] = sc[8] * sc[15];

  // reaction 59: CH2OH + O2 <=> CH2O + HO2
  qf[71] = sc[17] * sc[19];
  qr[71] = sc[15] * sc[20];

  // reaction 60: CH2OH + O2 <=> CH2O + HO2
  qf[72] = sc[17] * sc[19];
  qr[72] = sc[15] * sc[20];

  // reaction 61: CH2OH + HO2 <=> CH2O + H2O2
  qf[73] = sc[17] * sc[20];
  qr[73] = sc[15] * sc[21];

  // reaction 62: CH2OH + HCO <=> 2 CH2O
  qf[74] = sc[13] * sc[17];
  qr[74] = (sc[15] * sc[15]);

  // reaction 64: CH3O + H <=> CH3 + OH
  qf[75] = sc[0] * sc[18];
  qr[75] = sc[4] * sc[7];

  // reaction 65: CH3O + O <=> CH2O + OH
  qf[76] = sc[5] * sc[18];
  qr[76] = sc[7] * sc[15];

  // reaction 66: CH3O + OH <=> CH2O + H2O
  qf[77] = sc[7] * sc[18];
  qr[77] = sc[8] * sc[15];

  // reaction 67: CH3O + O2 <=> CH2O + HO2
  qf[78] = sc[18] * sc[19];
  qr[78] = sc[15] * sc[20];

  // reaction 68: CH3O + O2 <=> CH2O + HO2
  qf[79] = sc[18] * sc[19];
  qr[79] = sc[15] * sc[20];

  // reaction 69: CH3O + HO2 <=> CH2O + H2O2
  qf[80] = sc[18] * sc[20];
  qr[80] = sc[15] * sc[21];

  // reaction 70: CH3O + CO <=> CH3 + CO2
  qf[81] = sc[11] * sc[18];
  qr[81] = sc[4] * sc[22];

  // reaction 71: 2 CH3 <=> C2H5 + H
  qf[82] = (sc[4] * sc[4]);
  qr[82] = sc[0] * sc[14];

  // reaction 72: CH2 + CH4 <=> 2 CH3
  qf[83] = sc[2] * sc[6];
  qr[83] = (sc[4] * sc[4]);

  // reaction 73: CH2(S) + CH4 <=> 2 CH3
  qf[84] = sc[3] * sc[6];
  qr[84] = (sc[4] * sc[4]);

  // reaction 74: CH3 + OH <=> CH2 + H2O
  qf[85] = sc[4] * sc[7];
  qr[85] = sc[2] * sc[8];

  // reaction 75: CH3 + OH <=> CH2(S) + H2O
  qf[86] = sc[4] * sc[7];
  qr[86] = sc[3] * sc[8];

  // reaction 76: CH2 + CH3 <=> C2H4 + H
  qf[87] = sc[2] * sc[4];
  qr[87] = sc[0] * sc[12];

  // reaction 77: CH2(S) + CH3 <=> C2H4 + H
  qf[88] = sc[3] * sc[4];
  qr[88] = sc[0] * sc[12];

  // reaction 78: CH3O + H <=> CH2(S) + H2O
  qf[89] = sc[0] * sc[18];
  qr[89] = sc[3] * sc[8];

  // reaction 79: C2H6 + H <=> C2H5 + H2
  qf[90] = sc[0] * sc[16];
  qr[90] = sc[1] * sc[14];

  // reaction 80: C2H6 + O <=> C2H5 + OH
  qf[91] = sc[5] * sc[16];
  qr[91] = sc[7] * sc[14];

  // reaction 81: C2H6 + OH <=> C2H5 + H2O
  qf[92] = sc[7] * sc[16];
  qr[92] = sc[8] * sc[14];

  // reaction 82: C2H6 + O2 <=> C2H5 + HO2
  qf[93] = sc[16] * sc[19];
  qr[93] = sc[14] * sc[20];

  // reaction 83: C2H6 + HO2 <=> C2H5 + H2O2
  qf[94] = sc[16] * sc[20];
  qr[94] = sc[14] * sc[21];

  // reaction 84: C2H6 + CH3 <=> C2H5 + CH4
  qf[95] = sc[4] * sc[16];
  qr[95] = sc[6] * sc[14];

  // reaction 86: C2H5 + H <=> C2H4 + H2
  qf[96] = sc[0] * sc[14];
  qr[96] = sc[1] * sc[12];

  // reaction 87: C2H5 + O <=> CH2O + CH3
  qf[97] = sc[5] * sc[14];
  qr[97] = sc[4] * sc[15];

  // reaction 88: C2H5 + O2 <=> C2H4 + HO2
  qf[98] = sc[14] * sc[19];
  qr[98] = sc[12] * sc[20];

  // reaction 89: 2 C2H5 <=> C2H4 + C2H6
  qf[99] = (sc[14] * sc[14]);
  qr[99] = sc[12] * sc[16];

  // reaction 90: C2H5 + HCO <=> C2H6 + CO
  qf[100] = sc[13] * sc[14];
  qr[100] = sc[11] * sc[16];

  // reaction 91: C2H5 + O <=> CH3HCO + H
  qf[101] = sc[5] * sc[14];
  qr[101] = sc[0] * sc[23];

  // reaction 95: C2H4 + H <=> C2H3 + H2
  qf[102] = sc[0] * sc[12];
  qr[102] = sc[1] * sc[10];

  // reaction 96: C2H4 + OH <=> C2H3 + H2O
  qf[103] = sc[7] * sc[12];
  qr[103] = sc[8] * sc[10];

  // reaction 97: C2H4 + CH3 <=> C2H3 + CH4
  qf[104] = sc[4] * sc[12];
  qr[104] = sc[6] * sc[10];

  // reaction 98: C2H4 + O <=> CH3 + HCO
  qf[105] = sc[5] * sc[12];
  qr[105] = sc[4] * sc[13];

  // reaction 99: C2H3 + OH <=> C2H2 + H2O
  qf[106] = sc[7] * sc[10];
  qr[106] = sc[8] * sc[9];

  // reaction 100: C2H4 + O <=> C2H3 + OH
  qf[107] = sc[5] * sc[12];
  qr[107] = sc[7] * sc[10];

  // reaction 101: C2H4 + O2 <=> C2H3 + HO2
  qf[108] = sc[12] * sc[19];
  qr[108] = sc[10] * sc[20];

  // reaction 102: C2H3 + H <=> C2H2 + H2
  qf[109] = sc[0] * sc[10];
  qr[109] = sc[1] * sc[9];

  // reaction 103: C2H3 + H2O2 <=> C2H4 + HO2
  qf[110] = sc[10] * sc[21];
  qr[110] = sc[12] * sc[20];

  // reaction 104: C2H3 + CH3 <=> C2H2 + CH4
  qf[111] = sc[4] * sc[10];
  qr[111] = sc[6] * sc[9];

  // reaction 105: 2 C2H3 <=> C2H2 + C2H4
  qf[112] = (sc[10] * sc[10]);
  qr[112] = sc[9] * sc[12];

  // reaction 106: C2H3 + O2 <=> CH2O + HCO
  qf[113] = sc[10] * sc[19];
  qr[113] = sc[13] * sc[15];

  // reaction 107: C2H3 + O2 <=> C2H2 + HO2
  qf[114] = sc[10] * sc[19];
  qr[114] = sc[9] * sc[20];

  // reaction 109: C2H2 + O <=> CH2 + CO
  qf[115] = sc[5] * sc[9];
  qr[115] = sc[2] * sc[11];

  // reaction 110: C2H2 + OH <=> CH3 + CO
  qf[116] = sc[7] * sc[9];
  qr[116] = sc[4] * sc[11];

  // reaction 112: CH2 + O <=> H + HCO
  qf[117] = sc[2] * sc[5];
  qr[117] = sc[0] * sc[13];

  // reaction 113: CH2 + OH <=> CH2O + H
  qf[118] = sc[2] * sc[7];
  qr[118] = sc[0] * sc[15];

  // reaction 114: CH2 + H2 <=> CH3 + H
  qf[119] = sc[1] * sc[2];
  qr[119] = sc[0] * sc[4];

  // reaction 115: CH2 + O2 <=> HCO + OH
  qf[120] = sc[2] * sc[19];
  qr[120] = sc[7] * sc[13];

  // reaction 116: CH2 + HO2 <=> CH2O + OH
  qf[121] = sc[2] * sc[20];
  qr[121] = sc[7] * sc[15];

  // reaction 117: 2 CH2 <=> C2H2 + H2
  qf[122] = (sc[2] * sc[2]);
  qr[122] = sc[1] * sc[9];

  // reaction 119: CH2(S) + H2O <=> CH2 + H2O
  qf[123] = sc[3] * sc[8];
  qr[123] = sc[2] * sc[8];

  // reaction 120: CH2(S) + CO <=> CH2 + CO
  qf[124] = sc[3] * sc[11];
  qr[124] = sc[2] * sc[11];

  // reaction 121: CH2(S) + CO2 <=> CH2 + CO2
  qf[125] = sc[3] * sc[22];
  qr[125] = sc[2] * sc[22];

  // reaction 122: CH2(S) + O <=> CO + H2
  qf[126] = sc[3] * sc[5];
  qr[126] = sc[1] * sc[11];

  // reaction 123: CH2(S) + O <=> H + HCO
  qf[127] = sc[3] * sc[5];
  qr[127] = sc[0] * sc[13];

  // reaction 124: CH2(S) + OH <=> CH2O + H
  qf[128] = sc[3] * sc[7];
  qr[128] = sc[0] * sc[15];

  // reaction 125: CH2(S) + H2 <=> CH3 + H
  qf[129] = sc[1] * sc[3];
  qr[129] = sc[0] * sc[4];

  // reaction 126: CH2(S) + O2 <=> CO + H + OH
  qf[130] = sc[3] * sc[19];
  qr[130] = sc[0] * sc[7] * sc[11];

  // reaction 127: CH2(S) + O2 <=> CO + H2O
  qf[131] = sc[3] * sc[19];
  qr[131] = sc[8] * sc[11];

  // reaction 128: CH2(S) + CO2 <=> CH2O + CO
  qf[132] = sc[3] * sc[22];
  qr[132] = sc[11] * sc[15];

  // reaction 129: CH3HCO <=> CH3 + HCO
  qf[133] = sc[23];
  qr[133] = sc[4] * sc[13];

  // reaction 130: CH3OCH3 <=> CH3 + CH3O
  qf[134] = sc[26];
  qr[134] = sc[4] * sc[18];

  // reaction 131: CH3OCH3 + OH <=> CH3OCH2 + H2O
  qf[135] = sc[7] * sc[26];
  qr[135] = sc[8] * sc[24];

  // reaction 132: CH3OCH3 + H <=> CH3OCH2 + H2
  qf[136] = sc[0] * sc[26];
  qr[136] = sc[1] * sc[24];

  // reaction 133: CH3 + CH3OCH3 <=> CH3OCH2 + CH4
  qf[137] = sc[4] * sc[26];
  qr[137] = sc[6] * sc[24];

  // reaction 134: CH3OCH3 + O <=> CH3OCH2 + OH
  qf[138] = sc[5] * sc[26];
  qr[138] = sc[7] * sc[24];

  // reaction 135: CH3OCH3 + HO2 <=> CH3OCH2 + H2O2
  qf[139] = sc[20] * sc[26];
  qr[139] = sc[21] * sc[24];

  // reaction 136: CH3OCH3 + O2 <=> CH3OCH2 + HO2
  qf[140] = sc[19] * sc[26];
  qr[140] = sc[20] * sc[24];

  // reaction 137: CH3OCH2 <=> CH2O + CH3
  qf[141] = sc[24];
  qr[141] = sc[4] * sc[15];

  // reaction 138: CH3O + CH3OCH2 <=> CH2O + CH3OCH3
  qf[142] = sc[18] * sc[24];
  qr[142] = sc[15] * sc[26];

  // reaction 139: CH2O + CH3OCH2 <=> CH3OCH3 + HCO
  qf[143] = sc[15] * sc[24];
  qr[143] = sc[13] * sc[26];

  // reaction 140: CH3OCH2 + HO2 <=> CH3OCH2O + OH
  qf[144] = sc[20] * sc[24];
  qr[144] = sc[7] * sc[30];

  // reaction 141: CH3OCH2O <=> CH3OCHO + H
  qf[145] = sc[30];
  qr[145] = sc[0] * sc[29];

  // reaction 142: CH3OCHO + O2 <=> CH3OCO + HO2
  qf[146] = sc[19] * sc[29];
  qr[146] = sc[20] * sc[28];

  // reaction 143: CH3OCHO + OH <=> CH3OCO + H2O
  qf[147] = sc[7] * sc[29];
  qr[147] = sc[8] * sc[28];

  // reaction 144: CH3OCHO + HO2 <=> CH3OCO + H2O2
  qf[148] = sc[20] * sc[29];
  qr[148] = sc[21] * sc[28];

  // reaction 145: CH3OCHO + O <=> CH3OCO + OH
  qf[149] = sc[5] * sc[29];
  qr[149] = sc[7] * sc[28];

  // reaction 146: CH3OCHO + H <=> CH3OCO + H2
  qf[150] = sc[0] * sc[29];
  qr[150] = sc[1] * sc[28];

  // reaction 147: CH3 + CH3OCHO <=> CH3OCO + CH4
  qf[151] = sc[4] * sc[29];
  qr[151] = sc[6] * sc[28];

  // reaction 148: CH3OCO <=> CH3O + CO
  qf[152] = sc[28];
  qr[152] = sc[11] * sc[18];

  // reaction 149: CH3OCO <=> CH3 + CO2
  qf[153] = sc[28];
  qr[153] = sc[4] * sc[22];

  // reaction 150: CH3OCH2 + O2 <=> CH3OCH2O2
  qf[154] = sc[19] * sc[24];
  qr[154] = sc[34];

  // reaction 151: 2 CH3OCH2O2 <=> 2 CH3OCH2O + O2
  qf[155] = (sc[34] * sc[34]);
  qr[155] = sc[19] * (sc[30] * sc[30]);

  // reaction 152: 2 CH3OCH2O2 <=> CH3OCH2OH + CH3OCHO + O2
  qf[156] = (sc[34] * sc[34]);
  qr[156] = sc[19] * sc[29] * sc[31];

  // reaction 153: CH3OCH2O <=> CH2O + CH3O
  qf[157] = sc[30];
  qr[157] = sc[15] * sc[18];

  // reaction 154: CH3OCH2O + O2 <=> CH3OCHO + HO2
  qf[158] = sc[19] * sc[30];
  qr[158] = sc[20] * sc[29];

  // reaction 155: CH3OCH2O2 <=> CH2OCH2O2H
  qf[159] = sc[34];
  qr[159] = sc[35];

  // reaction 156: CH2OCH2O2H <=> 2 CH2O + OH
  qf[160] = sc[35];
  qr[160] = sc[7] * (sc[15] * sc[15]);

  // reaction 157: CH2OCH2O2H + O2 <=> O2CH2OCH2O2H
  qf[161] = sc[19] * sc[35];
  qr[161] = sc[37];

  // reaction 158: O2CH2OCH2O2H <=> HO2CH2OCHO + OH
  qf[162] = sc[37];
  qr[162] = sc[7] * sc[36];

  // reaction 159: HO2CH2OCHO <=> OCH2OCHO + OH
  qf[163] = sc[36];
  qr[163] = sc[7] * sc[32];

  // reaction 160: OCH2OCHO <=> HOCH2OCO
  qf[164] = sc[32];
  qr[164] = sc[33];

  // reaction 161: HOCH2OCO <=> CO + HOCH2O
  qf[165] = sc[33];
  qr[165] = sc[11] * sc[27];

  // reaction 162: HOCH2OCO <=> CH2OH + CO2
  qf[166] = sc[33];
  qr[166] = sc[17] * sc[22];

  // reaction 163: HOCH2O <=> H + HCOOH
  qf[167] = sc[27];
  qr[167] = sc[0] * sc[25];

  // reaction 164: CH2O + OH <=> HOCH2O
  qf[168] = sc[7] * sc[15];
  qr[168] = sc[27];

  // reaction 167: HCOOH <=> HCO + OH
  qf[169] = sc[25];
  qr[169] = sc[7] * sc[13];

  // reaction 168: HCOOH + OH <=> CO2 + H + H2O
  qf[170] = sc[7] * sc[25];
  qr[170] = sc[0] * sc[8] * sc[22];

  // reaction 171: H + HCOOH <=> CO + H2 + OH
  qf[171] = sc[0] * sc[25];
  qr[171] = sc[1] * sc[7] * sc[11];

  // reaction 172: CH3 + HCOOH <=> CH4 + CO + OH
  qf[172] = sc[4] * sc[25];
  qr[172] = sc[6] * sc[7] * sc[11];

  // reaction 173: HCOOH + HO2 <=> CO + H2O2 + OH
  qf[173] = sc[20] * sc[25];
  qr[173] = sc[7] * sc[11] * sc[21];

  // reaction 174: HCOOH + O <=> CO + 2 OH
  qf[174] = sc[5] * sc[25];
  qr[174] = (sc[7] * sc[7]) * sc[11];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 39; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + (1.5) * sc[1] + (11) * sc[8] + (0.9) * sc[11] + (2.8) * sc[22];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));
  const amrex::Real tb1 = mixture + sc[1] + sc[6] + (5) * sc[8] +
                          (0.5) * sc[11] + (2) * sc[16] + sc[22];
  const amrex::Real lntb1 = log(amrex::max(tb1, amrex::Real(1e-20)));
  const amrex::Real tb2 = mixture;

  // compute the Gibbs free energy
  amrex::Real g_RT[39];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[39] = {}, inv_ge[39] = {};
  if (kc_fast) {
    for (int i = 0; i < 39; ++i) {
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
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (inv_ge[7] * ge[19] * ge[0] * inv_ge[5])
                           : exp(-(g_RT[0] - g_RT[5] - g_RT[7] + g_RT[19])));
  // reaction 1:  H2 + O <=> H + OH
  k_f = 0.0508 * exp((2.67) * logT - (3165.25086570724) * invT);
  qf[26] *= k_f;
  qr[26] *= k_f * (kc_fast ? (ge[1] * inv_ge[7] * ge[5] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[1] + g_RT[5] - g_RT[7])));
  // reaction 2:  H2 + OH <=> H + H2O
  k_f = 216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[27] *= k_f;
  qr[27] *= k_f * (kc_fast ? (ge[1] * ge[7] * inv_ge[0] * inv_ge[8])
                           : exp(-(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT[8])));
  // reaction 3:  H2O + O <=> 2 OH
  k_f = 2.97 * exp((2.02) * logT - (6743.14174888346) * invT);
  qf[28] *= k_f;
  qr[28] *= k_f * (kc_fast ? (inv_ge[7] * inv_ge[7] * ge[5] * ge[8])
                           : exp(-(g_RT[5] - 2.000000 * g_RT[7] + g_RT[8])));
  // reaction 4:  H2 + M <=> 2 H + M
  k_f = 45770000000000.0 * exp((-1.4) * logT - (52526.0549066012) * invT);
  Corr = tb0;
  qf[11] *= Corr * k_f;
  qr[11] *= Corr * k_f *
            (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[0])
                     : exp(-(-2.000000 * g_RT[0] + g_RT[1]))) *
            (refCinv);
  // reaction 5:  2 O + M <=> O2 + M
  k_f = 6165.0 * exp((-0.5) * logT);
  Corr = tb0;
  qf[12] *= Corr * k_f;
  qr[12] *= Corr * k_f *
            (kc_fast ? (inv_ge[19] * ge[5] * ge[5])
                     : exp(-(2.000000 * g_RT[5] - g_RT[19]))) *
            (refC);
  // reaction 6:  H + O + M <=> OH + M
  k_f = 4714000.0 * (invT);
  Corr = tb0;
  qf[13] *= Corr * k_f;
  qr[13] *= Corr * k_f *
            (kc_fast ? (inv_ge[7] * ge[0] * ge[5])
                     : exp(-(g_RT[0] + g_RT[5] - g_RT[7]))) *
            (refC);
  // reaction 7:  H + OH + M <=> H2O + M
  k_f = 38000000000.0 * (invT * invT);
  Corr = tb0;
  qf[14] *= Corr * k_f;
  qr[14] *= Corr * k_f *
            (kc_fast ? (ge[7] * ge[0] * inv_ge[8])
                     : exp(-(g_RT[0] + g_RT[7] - g_RT[8]))) *
            (refC);
  // reaction 8:  H + O2 (+M) <=> HO2 (+M)
  k_f = 1475000.0 * exp((0.6) * logT);
  Corr = mixture + sc[1] + (10) * sc[8] + (0.9) * sc[11] + (-0.22) * sc[19] +
         (2.8) * sc[22];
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
           (kc_fast ? (ge[19] * inv_ge[20] * ge[0])
                    : exp(-(g_RT[0] + g_RT[19] - g_RT[20]))) *
           (refC);
  // reaction 9:  H + HO2 <=> H2 + O2
  k_f = 16600000.0 * exp(-(414.149676069484) * invT);
  qf[29] *= k_f;
  qr[29] *= k_f * (kc_fast ? (inv_ge[1] * ge[20] * inv_ge[19] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[19] + g_RT[20])));
  // reaction 10:  H + HO2 <=> 2 OH
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  qf[30] *= k_f;
  qr[30] *= k_f * (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[7] * ge[0])
                           : exp(-(g_RT[0] - 2.000000 * g_RT[7] + g_RT[20])));
  // reaction 11:  HO2 + O <=> O2 + OH
  k_f = 32500000.0;
  qf[31] *= k_f;
  qr[31] *= k_f * (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[19] * ge[5])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[19] + g_RT[20])));
  // reaction 12:  HO2 + OH <=> H2O + O2
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  qf[32] *= k_f;
  qr[32] *= k_f * (kc_fast ? (ge[7] * inv_ge[19] * ge[20] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[19] + g_RT[20])));
  // reaction 13:  2 HO2 <=> H2O2 + O2
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  qf[33] *= k_f;
  qr[33] *=
    k_f * (kc_fast ? (inv_ge[19] * ge[20] * ge[20] * inv_ge[21])
                   : exp(-(-g_RT[19] + 2.000000 * g_RT[20] - g_RT[21])));
  // reaction 14:  2 HO2 <=> H2O2 + O2
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  qf[34] *= k_f;
  qr[34] *=
    k_f * (kc_fast ? (inv_ge[19] * ge[20] * ge[20] * inv_ge[21])
                   : exp(-(-g_RT[19] + 2.000000 * g_RT[20] - g_RT[21])));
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
           (kc_fast ? (inv_ge[7] * inv_ge[7] * ge[21])
                    : exp(-(-2.000000 * g_RT[7] + g_RT[21]))) *
           (refCinv);
  // reaction 16:  H + H2O2 <=> H2O + OH
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  qf[35] *= k_f;
  qr[35] *= k_f * (kc_fast ? (inv_ge[7] * ge[21] * ge[0] * inv_ge[8])
                           : exp(-(g_RT[0] - g_RT[7] - g_RT[8] + g_RT[21])));
  // reaction 17:  H + H2O2 <=> H2 + HO2
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  qf[36] *= k_f;
  qr[36] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[20] * ge[21] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[20] + g_RT[21])));
  // reaction 18:  H2O2 + O <=> HO2 + OH
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  qf[37] *= k_f;
  qr[37] *= k_f * (kc_fast ? (inv_ge[7] * inv_ge[20] * ge[21] * ge[5])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[20] + g_RT[21])));
  // reaction 19:  H2O2 + OH <=> H2O + HO2
  k_f = 1000000.0;
  qf[38] *= k_f;
  qr[38] *= k_f * (kc_fast ? (ge[7] * inv_ge[20] * ge[21] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[20] + g_RT[21])));
  // reaction 20:  H2O2 + OH <=> H2O + HO2
  k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
  qf[39] *= k_f;
  qr[39] *= k_f * (kc_fast ? (ge[7] * inv_ge[20] * ge[21] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[20] + g_RT[21])));
  // reaction 21:  CO + O (+M) <=> CO2 (+M)
  k_f = 18000.0 * exp(-(1199.67536786106) * invT);
  Corr = tb0;
  {
    const amrex::Real redP = Corr / k_f * 1550000000000.0 *
                             exp(-2.79 * logT - (2108.99306489333) * invT);
    Corr = redP / (1.0 + redP);
  }
  qf[10] *= Corr * k_f;
  qr[10] *= Corr * k_f *
            (kc_fast ? (ge[11] * ge[5] * inv_ge[22])
                     : exp(-(g_RT[5] + g_RT[11] - g_RT[22]))) *
            (refC);
  // reaction 22:  CO + O2 <=> CO2 + O
  k_f = 2530000.0 * exp(-(24003.5717478911) * invT);
  qf[40] *= k_f;
  qr[40] *= k_f * (kc_fast ? (ge[19] * ge[11] * inv_ge[22] * inv_ge[5])
                           : exp(-(-g_RT[5] + g_RT[11] + g_RT[19] - g_RT[22])));
  // reaction 23:  CO + HO2 <=> CO2 + OH
  k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
  qf[41] *= k_f;
  qr[41] *= k_f * (kc_fast ? (inv_ge[7] * ge[20] * ge[11] * inv_ge[22])
                           : exp(-(-g_RT[7] + g_RT[11] + g_RT[20] - g_RT[22])));
  // reaction 24:  CO + OH <=> CO2 + H
  k_f = 0.2229 * exp((1.89) * logT - (-583.08047346502) * invT);
  qf[42] *= k_f;
  qr[42] *= k_f * (kc_fast ? (ge[7] * ge[11] * inv_ge[22] * inv_ge[0])
                           : exp(-(-g_RT[0] + g_RT[7] + g_RT[11] - g_RT[22])));
  // reaction 25:  HCO + M <=> CO + H + M
  k_f = 474850.0 * exp((0.659) * logT - (7484.88734126064) * invT);
  Corr =
    mixture + (1.5) * sc[1] + (5) * sc[8] + (0.9) * sc[11] + (2.8) * sc[22];
  qf[15] *= Corr * k_f;
  qr[15] *= Corr * k_f *
            (kc_fast ? (ge[13] * inv_ge[11] * inv_ge[0])
                     : exp(-(-g_RT[0] - g_RT[11] + g_RT[13]))) *
            (refCinv);
  // reaction 26:  HCO + O2 <=> CO + HO2
  k_f = 7580000.0 * exp(-(206.320008734494) * invT);
  qf[43] *= k_f;
  qr[43] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[13] * inv_ge[11])
                   : exp(-(-g_RT[11] + g_RT[13] + g_RT[19] - g_RT[20])));
  // reaction 27:  H + HCO <=> CO + H2
  k_f = 72300000.0;
  qf[44] *= k_f;
  qr[44] *= k_f * (kc_fast ? (inv_ge[1] * ge[13] * inv_ge[11] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[11] + g_RT[13])));
  // reaction 28:  HCO + O <=> CO + OH
  k_f = 30200000.0;
  qf[45] *= k_f;
  qr[45] *= k_f * (kc_fast ? (inv_ge[7] * ge[13] * inv_ge[11] * ge[5])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[11] + g_RT[13])));
  // reaction 29:  HCO + OH <=> CO + H2O
  k_f = 30200000.0;
  qf[46] *= k_f;
  qr[46] *= k_f * (kc_fast ? (ge[7] * ge[13] * inv_ge[11] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[11] + g_RT[13])));
  // reaction 30:  HCO + O <=> CO2 + H
  k_f = 30000000.0;
  qf[47] *= k_f;
  qr[47] *= k_f * (kc_fast ? (ge[13] * inv_ge[0] * ge[5] * inv_ge[22])
                           : exp(-(-g_RT[0] + g_RT[5] + g_RT[13] - g_RT[22])));
  // reaction 31:  HCO + HO2 <=> CO2 + H + OH
  k_f = 30000000.0;
  qf[48] *= k_f;
  qr[48] *=
    k_f *
    (kc_fast ? (inv_ge[7] * ge[13] * ge[20] * inv_ge[0] * inv_ge[22])
             : exp(-(-g_RT[0] - g_RT[7] + g_RT[13] + g_RT[20] - g_RT[22]))) *
    (refCinv);
  // reaction 32:  2 HCO <=> 2 CO + H2
  k_f = 3000000.0;
  qf[49] *= k_f;
  qr[49] *=
    k_f *
    (kc_fast ? (inv_ge[1] * ge[13] * ge[13] * inv_ge[11] * inv_ge[11])
             : exp(-(-g_RT[1] - 2.000000 * g_RT[11] + 2.000000 * g_RT[13]))) *
    (refCinv);
  // reaction 33:  CH3 + HCO <=> CH4 + CO
  k_f = 26500000.0;
  qf[50] *= k_f;
  qr[50] *= k_f * (kc_fast ? (ge[13] * inv_ge[6] * ge[4] * inv_ge[11])
                           : exp(-(g_RT[4] - g_RT[6] - g_RT[11] + g_RT[13])));
  // reaction 34:  2 HCO <=> CH2O + CO
  k_f = 30000000.0;
  qf[51] *= k_f;
  qr[51] *=
    k_f * (kc_fast ? (ge[13] * ge[13] * inv_ge[11] * inv_ge[15])
                   : exp(-(-g_RT[11] + 2.000000 * g_RT[13] - g_RT[15])));
  // reaction 35:  CH2O + M <=> H + HCO + M
  k_f = 3.3e+33 * exp((-6.3) * logT - (50271.6313965267) * invT);
  Corr = tb0;
  qf[16] *= Corr * k_f;
  qr[16] *= Corr * k_f *
            (kc_fast ? (inv_ge[13] * ge[15] * inv_ge[0])
                     : exp(-(-g_RT[0] - g_RT[13] + g_RT[15]))) *
            (refCinv);
  // reaction 36:  CH2O + M <=> CO + H2 + M
  k_f = 3.1e+39 * exp((-8) * logT - (49068.9367114647) * invT);
  Corr = tb0;
  qf[17] *= Corr * k_f;
  qr[17] *= Corr * k_f *
            (kc_fast ? (inv_ge[1] * ge[15] * inv_ge[11])
                     : exp(-(-g_RT[1] - g_RT[11] + g_RT[15]))) *
            (refCinv);
  // reaction 37:  CH2O + H <=> H2 + HCO
  k_f = 57.4 * exp((1.9) * logT - (1383.14920977471) * invT);
  qf[52] *= k_f;
  qr[52] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[13] * ge[15] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[13] + g_RT[15])));
  // reaction 38:  CH2O + O <=> HCO + OH
  k_f = 18100000.0 * exp(-(1549.9161631762) * invT);
  qf[53] *= k_f;
  qr[53] *= k_f * (kc_fast ? (inv_ge[7] * inv_ge[13] * ge[15] * ge[5])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[13] + g_RT[15])));
  // reaction 39:  CH2O + OH <=> H2O + HCO
  k_f = 3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
  qf[54] *= k_f;
  qr[54] *= k_f * (kc_fast ? (ge[7] * inv_ge[13] * ge[15] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[13] + g_RT[15])));
  // reaction 40:  CH2O + O2 <=> HCO + HO2
  k_f = 1.23 * (T * T * T) * exp(-(26167.4157419358) * invT);
  qf[55] *= k_f;
  qr[55] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[13] * ge[15])
                   : exp(-(-g_RT[13] + g_RT[15] + g_RT[19] - g_RT[20])));
  // reaction 41:  CH2O + HO2 <=> H2O2 + HCO
  k_f = 0.0411 * exp((2.5) * logT - (5137.8714370224) * invT);
  qf[56] *= k_f;
  qr[56] *=
    k_f * (kc_fast ? (inv_ge[13] * ge[20] * inv_ge[21] * ge[15])
                   : exp(-(-g_RT[13] + g_RT[15] + g_RT[20] - g_RT[21])));
  // reaction 42:  CH2O + CH3 <=> CH4 + HCO
  k_f = 3.636e-12 * exp((5.42) * logT - (502.213094431768) * invT);
  qf[57] *= k_f;
  qr[57] *= k_f * (kc_fast ? (inv_ge[13] * ge[4] * ge[15] * inv_ge[6])
                           : exp(-(g_RT[4] - g_RT[6] - g_RT[13] + g_RT[15])));
  // reaction 43:  CH3 + O <=> CH2O + H
  k_f = 84300000.0;
  qf[58] *= k_f;
  qr[58] *= k_f * (kc_fast ? (ge[4] * inv_ge[0] * inv_ge[15] * ge[5])
                           : exp(-(-g_RT[0] + g_RT[4] + g_RT[5] - g_RT[15])));
  // reaction 44:  CH3 + O2 <=> CH3O + O
  k_f = 1990000000000.0 * exp((-1.57) * logT - (14709.1069641689) * invT);
  qf[59] *= k_f;
  qr[59] *= k_f * (kc_fast ? (ge[19] * inv_ge[18] * ge[4] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[18] + g_RT[19])));
  // reaction 45:  CH3 + O2 <=> CH2O + OH
  k_f = 374000.0 * exp(-(7367.13397042193) * invT);
  qf[60] *= k_f;
  qr[60] *= k_f * (kc_fast ? (inv_ge[7] * ge[19] * ge[4] * inv_ge[15])
                           : exp(-(g_RT[4] - g_RT[7] - g_RT[15] + g_RT[19])));
  // reaction 46:  CH3 + HO2 <=> CH3O + OH
  k_f = 24100.0 * exp((0.76) * logT - (-1169.98541538463) * invT);
  qf[61] *= k_f;
  qr[61] *= k_f * (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[18] * ge[4])
                           : exp(-(g_RT[4] - g_RT[7] - g_RT[18] + g_RT[20])));
  // reaction 47:  2 CH3 (+M) <=> C2H6 (+M)
  k_f = 2277000000.0 * exp((-0.69) * logT - (87.9929676275942) * invT);
  Corr = mixture + (4) * sc[8] + sc[11] + (2) * sc[22];
  {
    const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                               (24.28916100528812) + (-3.06) * logT -
                               (405.96732645479426) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(1 * exp(-T * 0.00175438596491228));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[4] * ge[4] * inv_ge[16])
                    : exp(-(2.000000 * g_RT[4] - g_RT[16]))) *
           (refC);
  // reaction 48:  CH3 + H (+M) <=> CH4 (+M)
  k_f = 12700000000.0 * exp((-0.63) * logT - (192.733081330027) * invT);
  {
    const amrex::Real lnPred = lntb1 + (25.996467272971223) + (-4.13) * logT -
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
  qf[3] *= Corr * k_f;
  qr[3] *= Corr * k_f *
           (kc_fast ? (ge[4] * inv_ge[6] * ge[0])
                    : exp(-(g_RT[0] + g_RT[4] - g_RT[6]))) *
           (refC);
  // reaction 49:  CH4 + H <=> CH3 + H2
  k_f = 54.7 * exp((1.97) * logT - (5641.09097052116) * invT);
  qf[62] *= k_f;
  qr[62] *= k_f * (kc_fast ? (inv_ge[1] * ge[6] * ge[0] * inv_ge[4])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[4] + g_RT[6])));
  // reaction 50:  CH4 + O <=> CH3 + OH
  k_f = 3150000.0 * exp((0.5) * logT - (5178.1289997023) * invT);
  qf[63] *= k_f;
  qr[63] *= k_f * (kc_fast ? (inv_ge[7] * ge[6] * ge[5] * inv_ge[4])
                           : exp(-(-g_RT[4] + g_RT[5] + g_RT[6] - g_RT[7])));
  // reaction 51:  CH4 + OH <=> CH3 + H2O
  k_f = 5.72 * exp((1.96) * logT - (1327.99634890324) * invT);
  qf[64] *= k_f;
  qr[64] *= k_f * (kc_fast ? (ge[7] * inv_ge[4] * inv_ge[8] * ge[6])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[8])));
  // reaction 52:  CH3 + HO2 <=> CH4 + O2
  k_f = 3160000.0;
  qf[65] *= k_f;
  qr[65] *= k_f * (kc_fast ? (inv_ge[19] * ge[20] * ge[4] * inv_ge[6])
                           : exp(-(g_RT[4] - g_RT[6] - g_RT[19] + g_RT[20])));
  // reaction 53:  CH4 + HO2 <=> CH3 + H2O2
  k_f = 181000.0 * exp(-(9349.81893240707) * invT);
  qf[66] *= k_f;
  qr[66] *= k_f * (kc_fast ? (ge[20] * inv_ge[4] * inv_ge[21] * ge[6])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[20] - g_RT[21])));
  // reaction 54:  CH2OH + M <=> CH2O + H + M
  k_f = 100000000.0 * exp(-(12630.810290819) * invT);
  Corr = tb2;
  qf[18] *= Corr * k_f;
  qr[18] *= Corr * k_f *
            (kc_fast ? (ge[17] * inv_ge[15] * inv_ge[0])
                     : exp(-(-g_RT[0] - g_RT[15] + g_RT[17]))) *
            (refCinv);
  // reaction 55:  CH2OH + H <=> CH2O + H2
  k_f = 6000000.0;
  qf[67] *= k_f;
  qr[67] *= k_f * (kc_fast ? (inv_ge[1] * ge[17] * inv_ge[15] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[15] + g_RT[17])));
  // reaction 56:  CH2OH + H <=> CH3 + OH
  k_f = 96350000.0;
  qf[68] *= k_f;
  qr[68] *= k_f * (kc_fast ? (inv_ge[7] * ge[17] * ge[0] * inv_ge[4])
                           : exp(-(g_RT[0] - g_RT[4] - g_RT[7] + g_RT[17])));
  // reaction 57:  CH2OH + O <=> CH2O + OH
  k_f = 42000000.0;
  qf[69] *= k_f;
  qr[69] *= k_f * (kc_fast ? (inv_ge[7] * ge[17] * inv_ge[15] * ge[5])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[15] + g_RT[17])));
  // reaction 58:  CH2OH + OH <=> CH2O + H2O
  k_f = 24000000.0;
  qf[70] *= k_f;
  qr[70] *= k_f * (kc_fast ? (ge[7] * ge[17] * inv_ge[15] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[15] + g_RT[17])));
  // reaction 59:  CH2OH + O2 <=> CH2O + HO2
  k_f = 241000000.0 * exp(-(2524.65239956331) * invT);
  qf[71] *= k_f;
  qr[71] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[17] * inv_ge[15])
                   : exp(-(-g_RT[15] + g_RT[17] + g_RT[19] - g_RT[20])));
  // reaction 60:  CH2OH + O2 <=> CH2O + HO2
  k_f = 1510000000.0 * (invT);
  qf[72] *= k_f;
  qr[72] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[17] * inv_ge[15])
                   : exp(-(-g_RT[15] + g_RT[17] + g_RT[19] - g_RT[20])));
  // reaction 61:  CH2OH + HO2 <=> CH2O + H2O2
  k_f = 12000000.0;
  qf[73] *= k_f;
  qr[73] *=
    k_f * (kc_fast ? (ge[20] * inv_ge[15] * ge[17] * inv_ge[21])
                   : exp(-(-g_RT[15] + g_RT[17] + g_RT[20] - g_RT[21])));
  // reaction 62:  CH2OH + HCO <=> 2 CH2O
  k_f = 15000000.0;
  qf[74] *= k_f;
  qr[74] *= k_f * (kc_fast ? (ge[13] * ge[17] * inv_ge[15] * inv_ge[15])
                           : exp(-(g_RT[13] - 2.000000 * g_RT[15] + g_RT[17])));
  // reaction 63:  CH3O + M <=> CH2O + H + M
  k_f = 830000000000.0 * exp((-1.2) * logT - (7799.90276923087) * invT);
  Corr = tb2;
  qf[19] *= Corr * k_f;
  qr[19] *= Corr * k_f *
            (kc_fast ? (ge[18] * inv_ge[15] * inv_ge[0])
                     : exp(-(-g_RT[0] - g_RT[15] + g_RT[18]))) *
            (refCinv);
  // reaction 64:  CH3O + H <=> CH3 + OH
  k_f = 32000000.0;
  qf[75] *= k_f;
  qr[75] *= k_f * (kc_fast ? (inv_ge[7] * ge[18] * inv_ge[4] * ge[0])
                           : exp(-(g_RT[0] - g_RT[4] - g_RT[7] + g_RT[18])));
  // reaction 65:  CH3O + O <=> CH2O + OH
  k_f = 6000000.0;
  qf[76] *= k_f;
  qr[76] *= k_f * (kc_fast ? (inv_ge[7] * ge[18] * inv_ge[15] * ge[5])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[15] + g_RT[18])));
  // reaction 66:  CH3O + OH <=> CH2O + H2O
  k_f = 18000000.0;
  qf[77] *= k_f;
  qr[77] *= k_f * (kc_fast ? (ge[7] * ge[18] * inv_ge[15] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[15] + g_RT[18])));
  // reaction 67:  CH3O + O2 <=> CH2O + HO2
  k_f = 90330000.0 * exp(-(6028.57001131521) * invT);
  qf[78] *= k_f;
  qr[78] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[18] * inv_ge[15])
                   : exp(-(-g_RT[15] + g_RT[18] + g_RT[19] - g_RT[20])));
  // reaction 68:  CH3O + O2 <=> CH2O + HO2
  k_f = 22000.0 * exp(-(879.627744555843) * invT);
  qf[79] *= k_f;
  qr[79] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[18] * inv_ge[15])
                   : exp(-(-g_RT[15] + g_RT[18] + g_RT[19] - g_RT[20])));
  // reaction 69:  CH3O + HO2 <=> CH2O + H2O2
  k_f = 300000.0;
  qf[80] *= k_f;
  qr[80] *=
    k_f * (kc_fast ? (ge[20] * inv_ge[15] * ge[18] * inv_ge[21])
                   : exp(-(-g_RT[15] + g_RT[18] + g_RT[20] - g_RT[21])));
  // reaction 70:  CH3O + CO <=> CH3 + CO2
  k_f = 16000000.0 * exp(-(5937.99049528544) * invT);
  qf[81] *= k_f;
  qr[81] *= k_f * (kc_fast ? (ge[18] * inv_ge[4] * ge[11] * inv_ge[22])
                           : exp(-(-g_RT[4] + g_RT[11] + g_RT[18] - g_RT[22])));
  // reaction 71:  2 CH3 <=> C2H5 + H
  k_f = 4990000.0 * exp((0.1) * logT - (5334.12705508692) * invT);
  qf[82] *= k_f;
  qr[82] *= k_f * (kc_fast ? (inv_ge[14] * ge[4] * ge[4] * inv_ge[0])
                           : exp(-(-g_RT[0] + 2.000000 * g_RT[4] - g_RT[14])));
  // reaction 72:  CH2 + CH4 <=> 2 CH3
  k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
  qf[83] *= k_f;
  qr[83] *= k_f * (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[2] * ge[6])
                           : exp(-(g_RT[2] - 2.000000 * g_RT[4] + g_RT[6])));
  // reaction 73:  CH2(S) + CH4 <=> 2 CH3
  k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
  qf[84] *= k_f;
  qr[84] *= k_f * (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[3] * ge[6])
                           : exp(-(g_RT[3] - 2.000000 * g_RT[4] + g_RT[6])));
  // reaction 74:  CH3 + OH <=> CH2 + H2O
  k_f = 56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
  qf[85] *= k_f;
  qr[85] *= k_f * (kc_fast ? (ge[7] * ge[4] * inv_ge[2] * inv_ge[8])
                           : exp(-(-g_RT[2] + g_RT[4] + g_RT[7] - g_RT[8])));
  // reaction 75:  CH3 + OH <=> CH2(S) + H2O
  k_f = 25010000.0;
  qf[86] *= k_f;
  qr[86] *= k_f * (kc_fast ? (ge[7] * ge[4] * inv_ge[3] * inv_ge[8])
                           : exp(-(-g_RT[3] + g_RT[4] + g_RT[7] - g_RT[8])));
  // reaction 76:  CH2 + CH3 <=> C2H4 + H
  k_f = 40000000.0;
  qf[87] *= k_f;
  qr[87] *= k_f * (kc_fast ? (inv_ge[12] * ge[4] * inv_ge[0] * ge[2])
                           : exp(-(-g_RT[0] + g_RT[2] + g_RT[4] - g_RT[12])));
  // reaction 77:  CH2(S) + CH3 <=> C2H4 + H
  k_f = 12000000.0 * exp(-(-286.835134094297) * invT);
  qf[88] *= k_f;
  qr[88] *= k_f * (kc_fast ? (inv_ge[12] * ge[4] * inv_ge[0] * ge[3])
                           : exp(-(-g_RT[0] + g_RT[3] + g_RT[4] - g_RT[12])));
  // reaction 78:  CH3O + H <=> CH2(S) + H2O
  k_f = 16000000.0;
  qf[89] *= k_f;
  qr[89] *= k_f * (kc_fast ? (ge[18] * ge[0] * inv_ge[3] * inv_ge[8])
                           : exp(-(g_RT[0] - g_RT[3] - g_RT[8] + g_RT[18])));
  // reaction 79:  C2H6 + H <=> C2H5 + H2
  k_f = 115.0 * exp((1.9) * logT - (3789.24308724571) * invT);
  qf[90] *= k_f;
  qr[90] *= k_f * (kc_fast ? (inv_ge[1] * ge[16] * ge[0] * inv_ge[14])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[14] + g_RT[16])));
  // reaction 80:  C2H6 + O <=> C2H5 + OH
  k_f = 89.8 * exp((1.92) * logT - (2863.31914560798) * invT);
  qf[91] *= k_f;
  qr[91] *= k_f * (kc_fast ? (inv_ge[7] * ge[16] * ge[5] * inv_ge[14])
                           : exp(-(g_RT[5] - g_RT[7] - g_RT[14] + g_RT[16])));
  // reaction 81:  C2H6 + OH <=> C2H5 + H2O
  k_f = 3.54 * exp((2.12) * logT - (437.800994143926) * invT);
  qf[92] *= k_f;
  qr[92] *= k_f * (kc_fast ? (ge[7] * inv_ge[14] * ge[16] * inv_ge[8])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[14] + g_RT[16])));
  // reaction 82:  C2H6 + O2 <=> C2H5 + HO2
  k_f = 40000000.0 * exp(-(25613.8742550872) * invT);
  qf[93] *= k_f;
  qr[93] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[14] * ge[16])
                   : exp(-(-g_RT[14] + g_RT[16] + g_RT[19] - g_RT[20])));
  // reaction 83:  C2H6 + HO2 <=> C2H5 + H2O2
  k_f = 294000.0 * exp(-(7518.09983047156) * invT);
  qf[94] *= k_f;
  qr[94] *=
    k_f * (kc_fast ? (ge[20] * inv_ge[14] * inv_ge[21] * ge[16])
                   : exp(-(-g_RT[14] + g_RT[16] + g_RT[20] - g_RT[21])));
  // reaction 84:  C2H6 + CH3 <=> C2H5 + CH4
  k_f = 6.14 * exp((1.74) * logT - (5258.6441250621) * invT);
  qf[95] *= k_f;
  qr[95] *= k_f * (kc_fast ? (inv_ge[14] * ge[4] * ge[16] * inv_ge[6])
                           : exp(-(g_RT[4] - g_RT[6] - g_RT[14] + g_RT[16])));
  // reaction 85:  C2H5 + H (+M) <=> C2H6 (+M)
  k_f = 521000000000.0 * exp((-0.99) * logT - (795.08686292805) * invT);
  {
    const amrex::Real lnPred = lntb1 + (40.48408645686395) + (-6.09) * logT -
                               (2568.9357185111994) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.1578 * exp(-T * 0.008) + 0.8422 * exp(-T * 0.000450653447498873) +
      exp(-6882.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[4] *= Corr * k_f;
  qr[4] *= Corr * k_f *
           (kc_fast ? (ge[14] * inv_ge[16] * ge[0])
                    : exp(-(g_RT[0] + g_RT[14] - g_RT[16]))) *
           (refC);
  // reaction 86:  C2H5 + H <=> C2H4 + H2
  k_f = 2000000.0;
  qf[96] *= k_f;
  qr[96] *= k_f * (kc_fast ? (inv_ge[1] * ge[14] * inv_ge[12] * ge[0])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[12] + g_RT[14])));
  // reaction 87:  C2H5 + O <=> CH2O + CH3
  k_f = 132000000.0;
  qf[97] *= k_f;
  qr[97] *= k_f * (kc_fast ? (ge[14] * inv_ge[4] * inv_ge[15] * ge[5])
                           : exp(-(-g_RT[4] + g_RT[5] + g_RT[14] - g_RT[15])));
  // reaction 88:  C2H5 + O2 <=> C2H4 + HO2
  k_f = 20000.0;
  qf[98] *= k_f;
  qr[98] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[14] * inv_ge[12])
                   : exp(-(-g_RT[12] + g_RT[14] + g_RT[19] - g_RT[20])));
  // reaction 89:  2 C2H5 <=> C2H4 + C2H6
  k_f = 1400000.0;
  qf[99] *= k_f;
  qr[99] *=
    k_f * (kc_fast ? (inv_ge[12] * ge[14] * ge[14] * inv_ge[16])
                   : exp(-(-g_RT[12] + 2.000000 * g_RT[14] - g_RT[16])));
  // reaction 90:  C2H5 + HCO <=> C2H6 + CO
  k_f = 120000000.0;
  qf[100] *= k_f;
  qr[100] *=
    k_f * (kc_fast ? (ge[13] * inv_ge[16] * ge[14] * inv_ge[11])
                   : exp(-(-g_RT[11] + g_RT[13] + g_RT[14] - g_RT[16])));
  // reaction 91:  C2H5 + O <=> CH3HCO + H
  k_f = 80200000.0;
  qf[101] *= k_f;
  qr[101] *= k_f * (kc_fast ? (ge[14] * inv_ge[0] * inv_ge[23] * ge[5])
                            : exp(-(-g_RT[0] + g_RT[5] + g_RT[14] - g_RT[23])));
  // reaction 92:  C2H4 (+M) <=> C2H2 + H2 (+M)
  k_f = 8000000000000.0 * exp((0.44) * logT - (44670.7979886854) * invT);
  {
    const amrex::Real lnPred =
      lntb1 + (73.54919158318494) + (-9.75) * logT - (5580.704626501312) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.2655 * exp(-T * 0.00555555555555556) +
      0.7345 * exp(-T * 0.000966183574879227) + exp(-5417.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[9])
                    : exp(-(-g_RT[1] - g_RT[9] + g_RT[12]))) *
           (refCinv);
  // reaction 93:  C2H4 + H (+M) <=> C2H5 (+M)
  k_f = 1080000.0 * exp((0.454) * logT - (915.859550967754) * invT);
  {
    const amrex::Real lnPred = lntb1 + (55.36740274751492) + (-8.074) * logT -
                               (2591.5805975186436) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.0247000000000001 * exp(-T * 0.00476190476190476) +
      0.9753 * exp(-T * 0.00101626016260163) + exp(-4374.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[6] *= Corr * k_f;
  qr[6] *= Corr * k_f *
           (kc_fast ? (ge[12] * inv_ge[14] * ge[0])
                    : exp(-(g_RT[0] + g_RT[12] - g_RT[14]))) *
           (refC);
  // reaction 94:  C2H3 + H (+M) <=> C2H4 (+M)
  k_f = 6080000.0 * exp((0.27) * logT - (140.901469379654) * invT);
  {
    const amrex::Real lnPred = lntb1 + (26.162488656571686) + (-4.13) * logT -
                               (1529.7873818362482) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.218 * exp(-T * 0.00481927710843374) +
      0.782 * exp(-T * 0.000375516334960571) + exp(-6095.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[7] *= Corr * k_f;
  qr[7] *= Corr * k_f *
           (kc_fast ? (inv_ge[12] * ge[0] * ge[10])
                    : exp(-(g_RT[0] + g_RT[10] - g_RT[12]))) *
           (refC);
  // reaction 95:  C2H4 + H <=> C2H3 + H2
  k_f = 1.325 * exp((2.53) * logT - (6159.40709002489) * invT);
  qf[102] *= k_f;
  qr[102] *= k_f * (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[10] * ge[0])
                            : exp(-(g_RT[0] - g_RT[1] - g_RT[10] + g_RT[12])));
  // reaction 96:  C2H4 + OH <=> C2H3 + H2O
  k_f = 1.8 * (T * T) * exp(-(1258.04883374691) * invT);
  qf[103] *= k_f;
  qr[103] *= k_f * (kc_fast ? (ge[7] * ge[12] * inv_ge[10] * inv_ge[8])
                            : exp(-(g_RT[7] - g_RT[8] - g_RT[10] + g_RT[12])));
  // reaction 97:  C2H4 + CH3 <=> C2H3 + CH4
  k_f = 0.227 * (T * T) * exp(-(4629.61970818865) * invT);
  qf[104] *= k_f;
  qr[104] *= k_f * (kc_fast ? (ge[12] * inv_ge[6] * inv_ge[10] * ge[4])
                            : exp(-(g_RT[4] - g_RT[6] - g_RT[10] + g_RT[12])));
  // reaction 98:  C2H4 + O <=> CH3 + HCO
  k_f = 19.2 * exp((1.83) * logT - (110.708297369728) * invT);
  qf[105] *= k_f;
  qr[105] *= k_f * (kc_fast ? (inv_ge[13] * ge[12] * inv_ge[4] * ge[5])
                            : exp(-(-g_RT[4] + g_RT[5] + g_RT[12] - g_RT[13])));
  // reaction 99:  C2H3 + OH <=> C2H2 + H2O
  k_f = 5000000.0;
  qf[106] *= k_f;
  qr[106] *= k_f * (kc_fast ? (ge[7] * inv_ge[9] * ge[10] * inv_ge[8])
                            : exp(-(g_RT[7] - g_RT[8] - g_RT[9] + g_RT[10])));
  // reaction 100:  C2H4 + O <=> C2H3 + OH
  k_f = 15.1 * exp((1.91) * logT - (1882.04105528538) * invT);
  qf[107] *= k_f;
  qr[107] *= k_f * (kc_fast ? (inv_ge[7] * ge[12] * ge[5] * inv_ge[10])
                            : exp(-(g_RT[5] - g_RT[7] - g_RT[10] + g_RT[12])));
  // reaction 101:  C2H4 + O2 <=> C2H3 + HO2
  k_f = 42150000.0 * exp(-(28985.4451295289) * invT);
  qf[108] *= k_f;
  qr[108] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[12] * inv_ge[10])
                   : exp(-(-g_RT[10] + g_RT[12] + g_RT[19] - g_RT[20])));
  // reaction 102:  C2H3 + H <=> C2H2 + H2
  k_f = 96400000.0;
  qf[109] *= k_f;
  qr[109] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[9] * ge[0] * ge[10])
                            : exp(-(g_RT[0] - g_RT[1] - g_RT[9] + g_RT[10])));
  // reaction 103:  C2H3 + H2O2 <=> C2H4 + HO2
  k_f = 12100.0 * exp(-(-299.918841965264) * invT);
  qf[110] *= k_f;
  qr[110] *=
    k_f * (kc_fast ? (inv_ge[20] * ge[21] * ge[10] * inv_ge[12])
                   : exp(-(g_RT[10] - g_RT[12] - g_RT[20] + g_RT[21])));
  // reaction 104:  C2H3 + CH3 <=> C2H2 + CH4
  k_f = 390000.0;
  qf[111] *= k_f;
  qr[111] *= k_f * (kc_fast ? (ge[4] * inv_ge[9] * inv_ge[6] * ge[10])
                            : exp(-(g_RT[4] - g_RT[6] - g_RT[9] + g_RT[10])));
  // reaction 105:  2 C2H3 <=> C2H2 + C2H4
  k_f = 960000.0;
  qf[112] *= k_f;
  qr[112] *=
    k_f * (kc_fast ? (inv_ge[12] * inv_ge[9] * ge[10] * ge[10])
                   : exp(-(-g_RT[9] + 2.000000 * g_RT[10] - g_RT[12])));
  // reaction 106:  C2H3 + O2 <=> CH2O + HCO
  k_f = 45800000000.0 * exp((-1.39) * logT - (510.767826501247) * invT);
  qf[113] *= k_f;
  qr[113] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[13] * inv_ge[15] * ge[10])
                   : exp(-(g_RT[10] - g_RT[13] - g_RT[15] + g_RT[19])));
  // reaction 107:  C2H3 + O2 <=> C2H2 + HO2
  k_f = 1.337 * exp((1.61) * logT - (-193.236300863526) * invT);
  qf[114] *= k_f;
  qr[114] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[9] * ge[10])
                   : exp(-(-g_RT[9] + g_RT[10] + g_RT[19] - g_RT[20])));
  // reaction 108:  C2H2 + H (+M) <=> C2H3 (+M)
  k_f = 5600000.0 * exp(-(1207.72688039704) * invT);
  {
    const amrex::Real lnPred =
      lntb1 + (50.26910651486024) + (-7.27) * logT - (2425.518151464051) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.2493 * exp(-T * 0.0101522842639594) +
      0.7507 * exp(-T * 0.000768049155145929) + exp(-4167.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[8] *= Corr * k_f;
  qr[8] *= Corr * k_f *
           (kc_fast ? (ge[9] * inv_ge[10] * ge[0])
                    : exp(-(g_RT[0] + g_RT[9] - g_RT[10]))) *
           (refC);
  // reaction 109:  C2H2 + O <=> CH2 + CO
  k_f = 4.08 * (T * T) * exp(-(956.117113647655) * invT);
  qf[115] *= k_f;
  qr[115] *= k_f * (kc_fast ? (inv_ge[11] * inv_ge[2] * ge[9] * ge[5])
                            : exp(-(-g_RT[2] + g_RT[5] + g_RT[9] - g_RT[11])));
  // reaction 110:  C2H2 + OH <=> CH3 + CO
  k_f = 4.83e-10 * exp((4) * logT - (-1006.43906699753) * invT);
  qf[116] *= k_f;
  qr[116] *= k_f * (kc_fast ? (ge[7] * inv_ge[4] * inv_ge[11] * ge[9])
                            : exp(-(-g_RT[4] + g_RT[7] + g_RT[9] - g_RT[11])));
  // reaction 111:  CH2 + H (+M) <=> CH3 (+M)
  k_f = 25000000000.0 * exp((-0.8) * logT);
  {
    const amrex::Real lnPred = lntb1 + (11.759785542901755) + (-2.34) * logT -
                               (618.9600262034819) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.32 * exp(-T * 0.0128205128205128) +
      0.68 * exp(-T * 0.00050125313283208) + exp(-5590.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[9] *= Corr * k_f;
  qr[9] *= Corr * k_f *
           (kc_fast ? (inv_ge[4] * ge[0] * ge[2])
                    : exp(-(g_RT[0] + g_RT[2] - g_RT[4]))) *
           (refC);
  // reaction 112:  CH2 + O <=> H + HCO
  k_f = 80000000.0;
  qf[117] *= k_f;
  qr[117] *= k_f * (kc_fast ? (inv_ge[13] * inv_ge[0] * ge[5] * ge[2])
                            : exp(-(-g_RT[0] + g_RT[2] + g_RT[5] - g_RT[13])));
  // reaction 113:  CH2 + OH <=> CH2O + H
  k_f = 20000000.0;
  qf[118] *= k_f;
  qr[118] *= k_f * (kc_fast ? (ge[7] * inv_ge[15] * inv_ge[0] * ge[2])
                            : exp(-(-g_RT[0] + g_RT[2] + g_RT[7] - g_RT[15])));
  // reaction 114:  CH2 + H2 <=> CH3 + H
  k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
  qf[119] *= k_f;
  qr[119] *= k_f * (kc_fast ? (ge[1] * inv_ge[4] * ge[2] * inv_ge[0])
                            : exp(-(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[4])));
  // reaction 115:  CH2 + O2 <=> HCO + OH
  k_f = 13200000.0 * exp(-(754.829300248149) * invT);
  qf[120] *= k_f;
  qr[120] *= k_f * (kc_fast ? (inv_ge[7] * ge[19] * inv_ge[13] * ge[2])
                            : exp(-(g_RT[2] - g_RT[7] - g_RT[13] + g_RT[19])));
  // reaction 116:  CH2 + HO2 <=> CH2O + OH
  k_f = 20000000.0;
  qf[121] *= k_f;
  qr[121] *= k_f * (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[15] * ge[2])
                            : exp(-(g_RT[2] - g_RT[7] - g_RT[15] + g_RT[20])));
  // reaction 117:  2 CH2 <=> C2H2 + H2
  k_f = 32000000.0;
  qf[122] *= k_f;
  qr[122] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[9] * ge[2] * ge[2])
                            : exp(-(-g_RT[1] + 2.000000 * g_RT[2] - g_RT[9])));
  // reaction 118:  CH2(S) + M <=> CH2 + M
  k_f = 9000000.0 * exp(-(301.93172009926) * invT);
  Corr = mixture + (-1) * sc[8] + (-1) * sc[11] + (-1) * sc[22];
  qf[20] *= Corr * k_f;
  qr[20] *=
    Corr * k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3])));
  // reaction 119:  CH2(S) + H2O <=> CH2 + H2O
  k_f = 30000000.0;
  qf[123] *= k_f;
  qr[123] *= k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3])));
  // reaction 120:  CH2(S) + CO <=> CH2 + CO
  k_f = 9000000.0;
  qf[124] *= k_f;
  qr[124] *= k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3])));
  // reaction 121:  CH2(S) + CO2 <=> CH2 + CO2
  k_f = 7000000.0;
  qf[125] *= k_f;
  qr[125] *= k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3])));
  // reaction 122:  CH2(S) + O <=> CO + H2
  k_f = 15000000.0;
  qf[126] *= k_f;
  qr[126] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[11] * ge[5] * ge[3])
                            : exp(-(-g_RT[1] + g_RT[3] + g_RT[5] - g_RT[11])));
  // reaction 123:  CH2(S) + O <=> H + HCO
  k_f = 15000000.0;
  qf[127] *= k_f;
  qr[127] *= k_f * (kc_fast ? (inv_ge[13] * inv_ge[0] * ge[5] * ge[3])
                            : exp(-(-g_RT[0] + g_RT[3] + g_RT[5] - g_RT[13])));
  // reaction 124:  CH2(S) + OH <=> CH2O + H
  k_f = 30000000.0;
  qf[128] *= k_f;
  qr[128] *= k_f * (kc_fast ? (ge[7] * inv_ge[15] * inv_ge[0] * ge[3])
                            : exp(-(-g_RT[0] + g_RT[3] + g_RT[7] - g_RT[15])));
  // reaction 125:  CH2(S) + H2 <=> CH3 + H
  k_f = 70000000.0;
  qf[129] *= k_f;
  qr[129] *= k_f * (kc_fast ? (ge[1] * inv_ge[4] * ge[3] * inv_ge[0])
                            : exp(-(-g_RT[0] + g_RT[1] + g_RT[3] - g_RT[4])));
  // reaction 126:  CH2(S) + O2 <=> CO + H + OH
  k_f = 28000000.0;
  qf[130] *= k_f;
  qr[130] *=
    k_f *
    (kc_fast ? (inv_ge[7] * ge[19] * inv_ge[11] * inv_ge[0] * ge[3])
             : exp(-(-g_RT[0] + g_RT[3] - g_RT[7] - g_RT[11] + g_RT[19]))) *
    (refCinv);
  // reaction 127:  CH2(S) + O2 <=> CO + H2O
  k_f = 12000000.0;
  qf[131] *= k_f;
  qr[131] *= k_f * (kc_fast ? (ge[19] * inv_ge[11] * inv_ge[8] * ge[3])
                            : exp(-(g_RT[3] - g_RT[8] - g_RT[11] + g_RT[19])));
  // reaction 128:  CH2(S) + CO2 <=> CH2O + CO
  k_f = 14000000.0;
  qf[132] *= k_f;
  qr[132] *= k_f * (kc_fast ? (inv_ge[11] * ge[22] * ge[3] * inv_ge[15])
                            : exp(-(g_RT[3] - g_RT[11] - g_RT[15] + g_RT[22])));
  // reaction 129:  CH3HCO <=> CH3 + HCO
  k_f = 7e+15 * exp(-(41099.9521789782) * invT);
  qf[133] *= k_f;
  qr[133] *= k_f *
             (kc_fast ? (inv_ge[13] * inv_ge[4] * ge[23])
                      : exp(-(-g_RT[4] - g_RT[13] + g_RT[23]))) *
             (refCinv);
  // reaction 130:  CH3OCH3 <=> CH3 + CH3O
  k_f = 1.69897e+42 * exp((-7.95359) * logT - (46198.8744241078) * invT);
  qf[134] *= k_f;
  qr[134] *= k_f *
             (kc_fast ? (inv_ge[18] * inv_ge[4] * ge[26])
                      : exp(-(-g_RT[4] - g_RT[18] + g_RT[26]))) *
             (refCinv);
  // reaction 131:  CH3OCH3 + OH <=> CH3OCH2 + H2O
  k_f = 6.71 * (T * T) * exp(-(-316.967919760203) * invT);
  qf[135] *= k_f;
  qr[135] *= k_f * (kc_fast ? (ge[7] * inv_ge[24] * ge[26] * inv_ge[8])
                            : exp(-(g_RT[7] - g_RT[8] - g_RT[24] + g_RT[26])));
  // reaction 132:  CH3OCH3 + H <=> CH3OCH2 + H2
  k_f = 29.7 * (T * T) * exp(-(2029.79134251596) * invT);
  qf[136] *= k_f;
  qr[136] *= k_f * (kc_fast ? (inv_ge[1] * inv_ge[24] * ge[26] * ge[0])
                            : exp(-(g_RT[0] - g_RT[1] - g_RT[24] + g_RT[26])));
  // reaction 133:  CH3 + CH3OCH3 <=> CH3OCH2 + CH4
  k_f = 2.68e-05 * exp((3.7779) * logT - (4846.65829298666) * invT);
  qf[137] *= k_f;
  qr[137] *= k_f * (kc_fast ? (ge[4] * inv_ge[24] * ge[26] * inv_ge[6])
                            : exp(-(g_RT[4] - g_RT[6] - g_RT[24] + g_RT[26])));
  // reaction 134:  CH3OCH3 + O <=> CH3OCH2 + OH
  k_f = 1.855e-09 * exp((5.29) * logT - (-54.8509291513655) * invT);
  qf[138] *= k_f;
  qr[138] *= k_f * (kc_fast ? (inv_ge[7] * inv_ge[24] * ge[26] * ge[5])
                            : exp(-(g_RT[5] - g_RT[7] - g_RT[24] + g_RT[26])));
  // reaction 135:  CH3OCH3 + HO2 <=> CH3OCH2 + H2O2
  k_f = 20000000.0 * exp(-(8303.12230272964) * invT);
  qf[139] *= k_f;
  qr[139] *=
    k_f * (kc_fast ? (ge[20] * inv_ge[24] * inv_ge[21] * ge[26])
                   : exp(-(g_RT[20] - g_RT[21] - g_RT[24] + g_RT[26])));
  // reaction 136:  CH3OCH3 + O2 <=> CH3OCH2 + HO2
  k_f = 41000000.0 * exp(-(22599.5892494296) * invT);
  qf[140] *= k_f;
  qr[140] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[24] * ge[26])
                   : exp(-(g_RT[19] - g_RT[20] - g_RT[24] + g_RT[26])));
  // reaction 137:  CH3OCH2 <=> CH2O + CH3
  k_f = 12000000000000.0 * exp(-(12957.9029875932) * invT);
  qf[141] *= k_f;
  qr[141] *= k_f *
             (kc_fast ? (inv_ge[4] * inv_ge[15] * ge[24])
                      : exp(-(-g_RT[4] - g_RT[15] + g_RT[24]))) *
             (refCinv);
  // reaction 138:  CH3O + CH3OCH2 <=> CH2O + CH3OCH3
  k_f = 24100000.0;
  qf[142] *= k_f;
  qr[142] *=
    k_f * (kc_fast ? (ge[18] * inv_ge[15] * ge[24] * inv_ge[26])
                   : exp(-(-g_RT[15] + g_RT[18] + g_RT[24] - g_RT[26])));
  // reaction 139:  CH2O + CH3OCH2 <=> CH3OCH3 + HCO
  k_f = 0.00549 * exp((2.8) * logT - (2949.87290536977) * invT);
  qf[143] *= k_f;
  qr[143] *=
    k_f * (kc_fast ? (inv_ge[13] * ge[24] * inv_ge[26] * ge[15])
                   : exp(-(-g_RT[13] + g_RT[15] + g_RT[24] - g_RT[26])));
  // reaction 140:  CH3OCH2 + HO2 <=> CH3OCH2O + OH
  k_f = 9000000.0;
  qf[144] *= k_f;
  qr[144] *=
    k_f * (kc_fast ? (inv_ge[7] * ge[20] * ge[24] * inv_ge[30])
                   : exp(-(-g_RT[7] + g_RT[20] + g_RT[24] - g_RT[30])));
  // reaction 141:  CH3OCH2O <=> CH3OCHO + H
  k_f = 1.745e+16 * exp((-0.66) * logT - (5897.73293260554) * invT);
  qf[145] *= k_f;
  qr[145] *= k_f *
             (kc_fast ? (inv_ge[0] * inv_ge[29] * ge[30])
                      : exp(-(-g_RT[0] - g_RT[29] + g_RT[30]))) *
             (refCinv);
  // reaction 142:  CH3OCHO + O2 <=> CH3OCO + HO2
  k_f = 10000000.0 * exp(-(25010.0108148887) * invT);
  qf[146] *= k_f;
  qr[146] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[28] * ge[29])
                   : exp(-(g_RT[19] - g_RT[20] - g_RT[28] + g_RT[29])));
  // reaction 143:  CH3OCHO + OH <=> CH3OCO + H2O
  k_f = 23.4 * exp((1.61) * logT - (-17.6126836724568) * invT);
  qf[147] *= k_f;
  qr[147] *= k_f * (kc_fast ? (ge[7] * inv_ge[28] * ge[29] * inv_ge[8])
                            : exp(-(g_RT[7] - g_RT[8] - g_RT[28] + g_RT[29])));
  // reaction 144:  CH3OCHO + HO2 <=> CH3OCO + H2O2
  k_f = 1220000.0 * exp(-(8554.73206947902) * invT);
  qf[148] *= k_f;
  qr[148] *=
    k_f * (kc_fast ? (ge[20] * inv_ge[21] * ge[29] * inv_ge[28])
                   : exp(-(g_RT[20] - g_RT[21] - g_RT[28] + g_RT[29])));
  // reaction 145:  CH3OCHO + O <=> CH3OCO + OH
  k_f = 0.235 * exp((2.5) * logT - (1122.17955970225) * invT);
  qf[149] *= k_f;
  qr[149] *= k_f * (kc_fast ? (inv_ge[7] * ge[5] * ge[29] * inv_ge[28])
                            : exp(-(g_RT[5] - g_RT[7] - g_RT[28] + g_RT[29])));
  // reaction 146:  CH3OCHO + H <=> CH3OCO + H2
  k_f = 4.55 * (T * T) * exp(-(2516.09766749383) * invT);
  qf[150] *= k_f;
  qr[150] *= k_f * (kc_fast ? (inv_ge[1] * ge[0] * ge[29] * inv_ge[28])
                            : exp(-(g_RT[0] - g_RT[1] - g_RT[28] + g_RT[29])));
  // reaction 147:  CH3 + CH3OCHO <=> CH3OCO + CH4
  k_f = 7.55e-07 * exp((3.46) * logT - (2758.14626310674) * invT);
  qf[151] *= k_f;
  qr[151] *= k_f * (kc_fast ? (ge[4] * inv_ge[6] * ge[29] * inv_ge[28])
                            : exp(-(g_RT[4] - g_RT[6] - g_RT[28] + g_RT[29])));
  // reaction 148:  CH3OCO <=> CH3O + CO
  k_f = 7451000000000.0 * exp((-1.76) * logT - (8630.21499950383) * invT);
  qf[152] *= k_f;
  qr[152] *= k_f *
             (kc_fast ? (inv_ge[18] * inv_ge[11] * ge[28])
                      : exp(-(-g_RT[11] - g_RT[18] + g_RT[28]))) *
             (refCinv);
  // reaction 149:  CH3OCO <=> CH3 + CO2
  k_f = 1514000000000.0 * exp((-1.78) * logT - (6954.49395295294) * invT);
  qf[153] *= k_f;
  qr[153] *= k_f *
             (kc_fast ? (inv_ge[4] * inv_ge[22] * ge[28])
                      : exp(-(-g_RT[4] - g_RT[22] + g_RT[28]))) *
             (refCinv);
  // reaction 150:  CH3OCH2 + O2 <=> CH3OCH2O2
  k_f = 2000000.0;
  qf[154] *= k_f;
  qr[154] *= k_f *
             (kc_fast ? (ge[19] * inv_ge[34] * ge[24])
                      : exp(-(g_RT[19] + g_RT[24] - g_RT[34]))) *
             (refC);
  // reaction 151:  2 CH3OCH2O2 <=> 2 CH3OCH2O + O2
  k_f = 1.597e+17 * exp((-4.5) * logT);
  qf[155] *= k_f;
  qr[155] *=
    k_f *
    (kc_fast ? (inv_ge[19] * ge[34] * inv_ge[30] * ge[34] * inv_ge[30])
             : exp(-(-g_RT[19] - 2.000000 * g_RT[30] + 2.000000 * g_RT[34]))) *
    (refCinv);
  // reaction 152:  2 CH3OCH2O2 <=> CH3OCH2OH + CH3OCHO + O2
  k_f = 6.844e+16 * exp((-4.5) * logT);
  qf[156] *= k_f;
  qr[156] *=
    k_f *
    (kc_fast ? (inv_ge[19] * ge[34] * inv_ge[29] * ge[34] * inv_ge[31])
             : exp(-(-g_RT[19] - g_RT[29] - g_RT[31] + 2.000000 * g_RT[34]))) *
    (refCinv);
  // reaction 153:  CH3OCH2O <=> CH2O + CH3O
  k_f = 9.722e+15 * exp((-1.1) * logT - (10386.4511714145) * invT);
  qf[157] *= k_f;
  qr[157] *= k_f *
             (kc_fast ? (inv_ge[18] * ge[30] * inv_ge[15])
                      : exp(-(-g_RT[15] - g_RT[18] + g_RT[30]))) *
             (refCinv);
  // reaction 154:  CH3OCH2O + O2 <=> CH3OCHO + HO2
  k_f = 50000.0 * exp(-(251.609766749383) * invT);
  qf[158] *= k_f;
  qr[158] *=
    k_f * (kc_fast ? (ge[19] * inv_ge[20] * ge[30] * inv_ge[29])
                   : exp(-(g_RT[19] - g_RT[20] - g_RT[29] + g_RT[30])));
  // reaction 155:  CH3OCH2O2 <=> CH2OCH2O2H
  k_f = 60000000000.0 * exp(-(10819.2199702235) * invT);
  qf[159] *= k_f;
  qr[159] *=
    k_f * (kc_fast ? (inv_ge[35] * ge[34]) : exp(-(g_RT[34] - g_RT[35])));
  // reaction 156:  CH2OCH2O2H <=> 2 CH2O + OH
  k_f = 15000000000000.0 * exp(-(10316.0004367247) * invT);
  qf[160] *= k_f;
  qr[160] *= k_f *
             (kc_fast ? (inv_ge[7] * inv_ge[15] * ge[35] * inv_ge[15])
                      : exp(-(-g_RT[7] - 2.000000 * g_RT[15] + g_RT[35]))) *
             ((refCinv * refCinv));
  // reaction 157:  CH2OCH2O2H + O2 <=> O2CH2OCH2O2H
  k_f = 700000.0;
  qf[161] *= k_f;
  qr[161] *= k_f *
             (kc_fast ? (ge[19] * ge[35] * inv_ge[37])
                      : exp(-(g_RT[19] + g_RT[35] - g_RT[37]))) *
             (refC);
  // reaction 158:  O2CH2OCH2O2H <=> HO2CH2OCHO + OH
  k_f = 40000000000.0 * exp(-(9309.56136972717) * invT);
  qf[162] *= k_f;
  qr[162] *= k_f *
             (kc_fast ? (inv_ge[7] * ge[37] * inv_ge[36])
                      : exp(-(-g_RT[7] - g_RT[36] + g_RT[37]))) *
             (refCinv);
  // reaction 159:  HO2CH2OCHO <=> OCH2OCHO + OH
  k_f = 3e+16 * exp(-(20128.7813399506) * invT);
  qf[163] *= k_f;
  qr[163] *= k_f *
             (kc_fast ? (inv_ge[7] * inv_ge[32] * ge[36])
                      : exp(-(-g_RT[7] - g_RT[32] + g_RT[36]))) *
             (refCinv);
  // reaction 160:  OCH2OCHO <=> HOCH2OCO
  k_f = 100000000000.0 * exp(-(7045.07346898272) * invT);
  qf[164] *= k_f;
  qr[164] *=
    k_f * (kc_fast ? (ge[32] * inv_ge[33]) : exp(-(g_RT[32] - g_RT[33])));
  // reaction 161:  HOCH2OCO <=> CO + HOCH2O
  k_f = 2.177e+16 * exp((-2.69) * logT - (8655.37597617877) * invT);
  qf[165] *= k_f;
  qr[165] *= k_f *
             (kc_fast ? (inv_ge[11] * ge[33] * inv_ge[27])
                      : exp(-(-g_RT[11] - g_RT[27] + g_RT[33]))) *
             (refCinv);
  // reaction 162:  HOCH2OCO <=> CH2OH + CO2
  k_f = 5.311e+15 * exp((-2.61) * logT - (10471.9984921093) * invT);
  qf[166] *= k_f;
  qr[166] *= k_f *
             (kc_fast ? (inv_ge[17] * ge[33] * inv_ge[22])
                      : exp(-(-g_RT[17] - g_RT[22] + g_RT[33]))) *
             (refCinv);
  // reaction 163:  HOCH2O <=> H + HCOOH
  k_f = 100000000000000.0 * exp(-(7497.97104913161) * invT);
  qf[167] *= k_f;
  qr[167] *= k_f *
             (kc_fast ? (inv_ge[0] * inv_ge[25] * ge[27])
                      : exp(-(-g_RT[0] - g_RT[25] + g_RT[27]))) *
             (refCinv);
  // reaction 164:  CH2O + OH <=> HOCH2O
  k_f = 4500000000.0 * exp((-1.11) * logT);
  qf[168] *= k_f;
  qr[168] *= k_f *
             (kc_fast ? (ge[7] * ge[15] * inv_ge[27])
                      : exp(-(g_RT[7] + g_RT[15] - g_RT[27]))) *
             (refC);
  // reaction 165:  HCOOH + M <=> CO + H2O + M
  k_f = 23000000.0 * exp(-(25160.9766749383) * invT);
  Corr = tb2;
  qf[21] *= Corr * k_f;
  qr[21] *= Corr * k_f *
            (kc_fast ? (inv_ge[11] * ge[25] * inv_ge[8])
                     : exp(-(-g_RT[8] - g_RT[11] + g_RT[25]))) *
            (refCinv);
  // reaction 166:  HCOOH + M <=> CO2 + H2 + M
  k_f = 15000000000.0 * exp(-(28683.5134094297) * invT);
  Corr = tb2;
  qf[22] *= Corr * k_f;
  qr[22] *= Corr * k_f *
            (kc_fast ? (inv_ge[1] * ge[25] * inv_ge[22])
                     : exp(-(-g_RT[1] - g_RT[22] + g_RT[25]))) *
            (refCinv);
  // reaction 167:  HCOOH <=> HCO + OH
  k_f = 4.593e+18 * exp((-0.46) * logT - (54498.6754779163) * invT);
  qf[169] *= k_f;
  qr[169] *= k_f *
             (kc_fast ? (inv_ge[7] * inv_ge[13] * ge[25])
                      : exp(-(-g_RT[7] - g_RT[13] + g_RT[25]))) *
             (refCinv);
  // reaction 168:  HCOOH + OH <=> CO2 + H + H2O
  k_f = 2.62 * exp((2.06) * logT - (460.949092684869) * invT);
  qf[170] *= k_f;
  qr[170] *=
    k_f *
    (kc_fast ? (ge[7] * inv_ge[0] * inv_ge[8] * ge[25] * inv_ge[22])
             : exp(-(-g_RT[0] + g_RT[7] - g_RT[8] - g_RT[22] + g_RT[25]))) *
    (refCinv);
  // reaction 169:  HCOOH + OH <=> CO + H2O + OH
  k_f = 18.5 * exp((1.51) * logT - (-484.097191225813) * invT);
  qf[23] *= k_f;
  qr[23] *= k_f *
            (kc_fast ? (inv_ge[11] * ge[25] * inv_ge[8])
                     : exp(-(-g_RT[8] - g_RT[11] + g_RT[25]))) *
            (refCinv);
  // reaction 170:  HCOOH + H <=> CO2 + H2 + H
  k_f = 4.24 * exp((2.1) * logT - (2449.67268907199) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f *
            (kc_fast ? (inv_ge[1] * ge[25] * inv_ge[22])
                     : exp(-(-g_RT[1] - g_RT[22] + g_RT[25]))) *
            (refCinv);
  // reaction 171:  H + HCOOH <=> CO + H2 + OH
  k_f = 60300000.0 * exp((-0.35) * logT - (1503.61996609431) * invT);
  qf[171] *= k_f;
  qr[171] *=
    k_f *
    (kc_fast ? (inv_ge[1] * inv_ge[7] * inv_ge[11] * ge[25] * ge[0])
             : exp(-(g_RT[0] - g_RT[1] - g_RT[7] - g_RT[11] + g_RT[25]))) *
    (refCinv);
  // reaction 172:  CH3 + HCOOH <=> CH4 + CO + OH
  k_f = 3.9e-13 * exp((5.8) * logT - (1107.08297369728) * invT);
  qf[172] *= k_f;
  qr[172] *=
    k_f *
    (kc_fast ? (inv_ge[7] * ge[4] * inv_ge[6] * ge[25] * inv_ge[11])
             : exp(-(g_RT[4] - g_RT[6] - g_RT[7] - g_RT[11] + g_RT[25]))) *
    (refCinv);
  // reaction 173:  HCOOH + HO2 <=> CO + H2O2 + OH
  k_f = 1000000.0 * exp(-(5998.37683930529) * invT);
  qf[173] *= k_f;
  qr[173] *=
    k_f *
    (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[11] * inv_ge[21] * ge[25])
             : exp(-(-g_RT[7] - g_RT[11] + g_RT[20] - g_RT[21] + g_RT[25]))) *
    (refCinv);
  // reaction 174:  HCOOH + O <=> CO + 2 OH
  k_f = 1770000000000.0 * exp((-1.9) * logT - (1497.07811215883) * invT);
  qf[174] *= k_f;
  qr[174] *=
    k_f *
    (kc_fast ? (inv_ge[7] * inv_ge[7] * inv_ge[11] * ge[25] * ge[5])
             : exp(-(g_RT[5] - 2.000000 * g_RT[7] - g_RT[11] + g_RT[25]))) *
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

  for (int i = 0; i < 39; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 39; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[39];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[39] = {}, inv_ge[39] = {};
  if (kc_fast) {
    for (int i = 0; i < 39; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + (1.5) * sc[1] + (11) * sc[8] + (0.9) * sc[11] + (2.8) * sc[22];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));
  const amrex::Real tb1 = mixture + sc[1] + sc[6] + (5) * sc[8] +
                          (0.5) * sc[11] + (2) * sc[16] + sc[22];
  const amrex::Real lntb1 = log(amrex::max(tb1, amrex::Real(1e-20)));
  const amrex::Real tb2 = mixture;

  {
    // reaction 8:  H + O2 (+M) <=> HO2 (+M)
    const amrex::Real k_f = 1475000.0 * exp((0.6) * logT);
    amrex::Real Corr = mixture + sc[1] + (10) * sc[8] + (0.9) * sc[11] +
                       (-0.22) * sc[19] + (2.8) * sc[22];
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
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[19]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[19] * inv_ge[20] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[19] - g_RT[20]))) *
                           (refC) * (sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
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
    const amrex::Real qf = Corr * k_f * (sc[21]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[7] * inv_ge[7] * ge[21])
                                    : exp(-(-2.000000 * g_RT[7] + g_RT[21]))) *
                           (refCinv) * ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[7] += 2.000000 * qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 47:  2 CH3 (+M) <=> C2H6 (+M)
    const amrex::Real k_f =
      2277000000.0 * exp((-0.69) * logT - (87.9929676275942) * invT);
    amrex::Real Corr = mixture + (4) * sc[8] + sc[11] + (2) * sc[22];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (24.28916100528812) + (-3.06) * logT -
                                 (405.96732645479426) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(1 * exp(-T * 0.00175438596491228));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * ((sc[4] * sc[4]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[4] * ge[4] * inv_ge[16])
                                    : exp(-(2.000000 * g_RT[4] - g_RT[16]))) *
                           (refC) * (sc[16]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= 2.000000 * qdot;
    wdot[16] += qdot;
  }

  {
    // reaction 48:  CH3 + H (+M) <=> CH4 (+M)
    const amrex::Real k_f =
      12700000000.0 * exp((-0.63) * logT - (192.733081330027) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (25.996467272971223) + (-4.13) * logT -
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
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[4]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[4] * inv_ge[6] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[4] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[4] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 85:  C2H5 + H (+M) <=> C2H6 (+M)
    const amrex::Real k_f =
      521000000000.0 * exp((-0.99) * logT - (795.08686292805) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (40.48408645686395) + (-6.09) * logT -
                                 (2568.9357185111994) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.1578 * exp(-T * 0.008) + 0.8422 * exp(-T * 0.000450653447498873) +
        exp(-6882.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[14]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[14] * inv_ge[16] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[14] - g_RT[16]))) *
                           (refC) * (sc[16]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[14] -= qdot;
    wdot[16] += qdot;
  }

  {
    // reaction 92:  C2H4 (+M) <=> C2H2 + H2 (+M)
    const amrex::Real k_f =
      8000000000000.0 * exp((0.44) * logT - (44670.7979886854) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (73.54919158318494) + (-9.75) * logT -
                                 (5580.704626501312) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.2655 * exp(-T * 0.00555555555555556) +
        0.7345 * exp(-T * 0.000966183574879227) + exp(-5417.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[12]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[9])
                                    : exp(-(-g_RT[1] - g_RT[9] + g_RT[12]))) *
                           (refCinv) * (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[9] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 93:  C2H4 + H (+M) <=> C2H5 (+M)
    const amrex::Real k_f =
      1080000.0 * exp((0.454) * logT - (915.859550967754) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (55.36740274751492) + (-8.074) * logT -
                                 (2591.5805975186436) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.0247000000000001 * exp(-T * 0.00476190476190476) +
        0.9753 * exp(-T * 0.00101626016260163) + exp(-4374.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[12]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[12] * inv_ge[14] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[12] - g_RT[14]))) *
                           (refC) * (sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[12] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 94:  C2H3 + H (+M) <=> C2H4 (+M)
    const amrex::Real k_f =
      6080000.0 * exp((0.27) * logT - (140.901469379654) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (26.162488656571686) + (-4.13) * logT -
                                 (1529.7873818362482) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.218 * exp(-T * 0.00481927710843374) +
        0.782 * exp(-T * 0.000375516334960571) + exp(-6095.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[10]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[12] * ge[0] * ge[10])
                                    : exp(-(g_RT[0] + g_RT[10] - g_RT[12]))) *
                           (refC) * (sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[10] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 108:  C2H2 + H (+M) <=> C2H3 (+M)
    const amrex::Real k_f = 5600000.0 * exp(-(1207.72688039704) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (50.26910651486024) + (-7.27) * logT -
                                 (2425.518151464051) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.2493 * exp(-T * 0.0101522842639594) +
        0.7507 * exp(-T * 0.000768049155145929) + exp(-4167.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[9]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[9] * inv_ge[10] * ge[0])
                                    : exp(-(g_RT[0] + g_RT[9] - g_RT[10]))) *
                           (refC) * (sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 111:  CH2 + H (+M) <=> CH3 (+M)
    const amrex::Real k_f = 25000000000.0 * exp((-0.8) * logT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb1 + (11.759785542901755) + (-2.34) * logT -
                                 (618.9600262034819) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.32 * exp(-T * 0.0128205128205128) +
        0.68 * exp(-T * 0.00050125313283208) + exp(-5590.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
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
    // reaction 21:  CO + O (+M) <=> CO2 (+M)
    const amrex::Real k_f = 18000.0 * exp(-(1199.67536786106) * invT);
    amrex::Real Corr = tb0;
    {
      const amrex::Real redP = Corr / k_f * 1550000000000.0 *
                               exp(-2.79 * logT - (2108.99306489333) * invT);
      Corr = redP / (1.0 + redP);
    }
    const amrex::Real qf = Corr * k_f * (sc[5] * sc[11]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[11] * ge[5] * inv_ge[22])
                                    : exp(-(g_RT[5] + g_RT[11] - g_RT[22]))) *
                           (refC) * (sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[11] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 4:  H2 + M <=> 2 H + M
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
    // reaction 5:  2 O + M <=> O2 + M
    const amrex::Real k_f = 6165.0 * exp((-0.5) * logT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * ((sc[5] * sc[5]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[19] * ge[5] * ge[5])
                                    : exp(-(2.000000 * g_RT[5] - g_RT[19]))) *
                           (refC) * (sc[19]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= 2.000000 * qdot;
    wdot[19] += qdot;
  }

  {
    // reaction 6:  H + O + M <=> OH + M
    const amrex::Real k_f = 4714000.0 * (invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[5]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[7] * ge[0] * ge[5])
                                    : exp(-(g_RT[0] + g_RT[5] - g_RT[7]))) *
                           (refC) * (sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[5] -= qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 7:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 38000000000.0 * (invT * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[7] * ge[0] * inv_ge[8])
                                    : exp(-(g_RT[0] + g_RT[7] - g_RT[8]))) *
                           (refC) * (sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 25:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      474850.0 * exp((0.659) * logT - (7484.88734126064) * invT);
    const amrex::Real Corr =
      mixture + (1.5) * sc[1] + (5) * sc[8] + (0.9) * sc[11] + (2.8) * sc[22];
    const amrex::Real qf = Corr * k_f * (sc[13]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[13] * inv_ge[11] * inv_ge[0])
                                    : exp(-(-g_RT[0] - g_RT[11] + g_RT[13]))) *
                           (refCinv) * (sc[0] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 35:  CH2O + M <=> H + HCO + M
    const amrex::Real k_f =
      3.3e+33 * exp((-6.3) * logT - (50271.6313965267) * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[15]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[13] * ge[15] * inv_ge[0])
                                    : exp(-(-g_RT[0] - g_RT[13] + g_RT[15]))) *
                           (refCinv) * (sc[0] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[13] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 36:  CH2O + M <=> CO + H2 + M
    const amrex::Real k_f =
      3.1e+39 * exp((-8) * logT - (49068.9367114647) * invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[15]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[1] * ge[15] * inv_ge[11])
                                    : exp(-(-g_RT[1] - g_RT[11] + g_RT[15]))) *
                           (refCinv) * (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[11] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 54:  CH2OH + M <=> CH2O + H + M
    const amrex::Real k_f = 100000000.0 * exp(-(12630.810290819) * invT);
    const amrex::Real Corr = tb2;
    const amrex::Real qf = Corr * k_f * (sc[17]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[17] * inv_ge[15] * inv_ge[0])
                                    : exp(-(-g_RT[0] - g_RT[15] + g_RT[17]))) *
                           (refCinv) * (sc[0] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[15] += qdot;
    wdot[17] -= qdot;
  }

  {
    // reaction 63:  CH3O + M <=> CH2O + H + M
    const amrex::Real k_f =
      830000000000.0 * exp((-1.2) * logT - (7799.90276923087) * invT);
    const amrex::Real Corr = tb2;
    const amrex::Real qf = Corr * k_f * (sc[18]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[18] * inv_ge[15] * inv_ge[0])
                                    : exp(-(-g_RT[0] - g_RT[15] + g_RT[18]))) *
                           (refCinv) * (sc[0] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[15] += qdot;
    wdot[18] -= qdot;
  }

  {
    // reaction 118:  CH2(S) + M <=> CH2 + M
    const amrex::Real k_f = 9000000.0 * exp(-(301.93172009926) * invT);
    const amrex::Real Corr =
      mixture + (-1) * sc[8] + (-1) * sc[11] + (-1) * sc[22];
    const amrex::Real qf = Corr * k_f * (sc[3]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3]))) * (sc[2]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
  }

  {
    // reaction 165:  HCOOH + M <=> CO + H2O + M
    const amrex::Real k_f = 23000000.0 * exp(-(25160.9766749383) * invT);
    const amrex::Real Corr = tb2;
    const amrex::Real qf = Corr * k_f * (sc[25]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[11] * ge[25] * inv_ge[8])
                                    : exp(-(-g_RT[8] - g_RT[11] + g_RT[25]))) *
                           (refCinv) * (sc[8] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[8] += qdot;
    wdot[11] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 166:  HCOOH + M <=> CO2 + H2 + M
    const amrex::Real k_f = 15000000000.0 * exp(-(28683.5134094297) * invT);
    const amrex::Real Corr = tb2;
    const amrex::Real qf = Corr * k_f * (sc[25]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[1] * ge[25] * inv_ge[22])
                                    : exp(-(-g_RT[1] - g_RT[22] + g_RT[25]))) *
                           (refCinv) * (sc[1] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[22] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 169:  HCOOH + OH <=> CO + H2O + OH
    const amrex::Real k_f =
      18.5 * exp((1.51) * logT - (-484.097191225813) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[25]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[11] * ge[25] * inv_ge[8])
                                    : exp(-(-g_RT[8] - g_RT[11] + g_RT[25]))) *
                           (refCinv) * (sc[7] * sc[8] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[8] += qdot;
    wdot[11] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 170:  HCOOH + H <=> CO2 + H2 + H
    const amrex::Real k_f =
      4.24 * exp((2.1) * logT - (2449.67268907199) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[25]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[1] * ge[25] * inv_ge[22])
                                    : exp(-(-g_RT[1] - g_RT[22] + g_RT[25]))) *
                           (refCinv) * (sc[0] * sc[1] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[22] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 0:  H + O2 <=> O + OH
    const amrex::Real k_f =
      3547000000.0 * exp((-0.406) * logT - (8352.94103654601) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[19] * ge[0] * inv_ge[5])
               : exp(-(g_RT[0] - g_RT[5] - g_RT[7] + g_RT[19]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[5] += qdot;
    wdot[7] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 1:  H2 + O <=> H + OH
    const amrex::Real k_f =
      0.0508 * exp((2.67) * logT - (3165.25086570724) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[7] * ge[5] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[5] - g_RT[7]))) *
      (sc[0] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[5] -= qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 2:  H2 + OH <=> H + H2O
    const amrex::Real k_f =
      216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * ge[7] * inv_ge[0] * inv_ge[8])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT[8]))) *
      (sc[0] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 3:  H2O + O <=> 2 OH
    const amrex::Real k_f =
      2.97 * exp((2.02) * logT - (6743.14174888346) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[7] * ge[5] * ge[8])
               : exp(-(g_RT[5] - 2.000000 * g_RT[7] + g_RT[8]))) *
      ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += 2.000000 * qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 9:  H + HO2 <=> H2 + O2
    const amrex::Real k_f = 16600000.0 * exp(-(414.149676069484) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[20] * inv_ge[19] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[19] + g_RT[20]))) *
      (sc[1] * sc[19]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[19] += qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 10:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 70790000.0 * exp(-(148.449762382136) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[7] * ge[0])
               : exp(-(g_RT[0] - 2.000000 * g_RT[7] + g_RT[20]))) *
      ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[7] += 2.000000 * qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 11:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 32500000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[19] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[19] + g_RT[20]))) *
      (sc[7] * sc[19]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[19] += qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 12:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[19] * ge[20] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[19] + g_RT[20]))) *
      (sc[8] * sc[19]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[19] += qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 13:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
    const amrex::Real qf = k_f * ((sc[20] * sc[20]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[19] * ge[20] * ge[20] * inv_ge[21])
               : exp(-(-g_RT[19] + 2.000000 * g_RT[20] - g_RT[21]))) *
      (sc[19] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[19] += qdot;
    wdot[20] -= 2.000000 * qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 14:  2 HO2 <=> H2O2 + O2
    const amrex::Real k_f = 130000.0 * exp(-(-819.895585929539) * invT);
    const amrex::Real qf = k_f * ((sc[20] * sc[20]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[19] * ge[20] * ge[20] * inv_ge[21])
               : exp(-(-g_RT[19] + 2.000000 * g_RT[20] - g_RT[21]))) *
      (sc[19] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[19] += qdot;
    wdot[20] -= 2.000000 * qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 16:  H + H2O2 <=> H2O + OH
    const amrex::Real k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[21]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[21] * ge[0] * inv_ge[8])
               : exp(-(g_RT[0] - g_RT[7] - g_RT[8] + g_RT[21]))) *
      (sc[7] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[7] += qdot;
    wdot[8] += qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 17:  H + H2O2 <=> H2 + HO2
    const amrex::Real k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[21]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[20] * ge[21] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[20] + g_RT[21]))) *
      (sc[1] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[20] += qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 18:  H2O2 + O <=> HO2 + OH
    const amrex::Real k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[21]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[20] * ge[21] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[20] + g_RT[21]))) *
      (sc[7] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[20] += qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 19:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 1000000.0;
    const amrex::Real qf = k_f * (sc[7] * sc[21]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[20] * ge[21] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[20] + g_RT[21]))) *
      (sc[8] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[20] += qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 20:  H2O2 + OH <=> H2O + HO2
    const amrex::Real k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[21]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[20] * ge[21] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[20] + g_RT[21]))) *
      (sc[8] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[20] += qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 22:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 2530000.0 * exp(-(24003.5717478911) * invT);
    const amrex::Real qf = k_f * (sc[11] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * ge[11] * inv_ge[22] * inv_ge[5])
               : exp(-(-g_RT[5] + g_RT[11] + g_RT[19] - g_RT[22]))) *
      (sc[5] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[5] += qdot;
    wdot[11] -= qdot;
    wdot[19] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 23:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
    const amrex::Real qf = k_f * (sc[11] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * ge[11] * inv_ge[22])
               : exp(-(-g_RT[7] + g_RT[11] + g_RT[20] - g_RT[22]))) *
      (sc[7] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[11] -= qdot;
    wdot[20] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 24:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      0.2229 * exp((1.89) * logT - (-583.08047346502) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[11] * inv_ge[22] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[7] + g_RT[11] - g_RT[22]))) *
      (sc[0] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[7] -= qdot;
    wdot[11] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 26:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f = 7580000.0 * exp(-(206.320008734494) * invT);
    const amrex::Real qf = k_f * (sc[13] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[13] * inv_ge[11])
               : exp(-(-g_RT[11] + g_RT[13] + g_RT[19] - g_RT[20]))) *
      (sc[11] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[11] += qdot;
    wdot[13] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 27:  H + HCO <=> CO + H2
    const amrex::Real k_f = 72300000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[13] * inv_ge[11] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[11] + g_RT[13]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 28:  HCO + O <=> CO + OH
    const amrex::Real k_f = 30200000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[13] * inv_ge[11] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[11] + g_RT[13]))) *
      (sc[7] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 29:  HCO + OH <=> CO + H2O
    const amrex::Real k_f = 30200000.0;
    const amrex::Real qf = k_f * (sc[7] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[13] * inv_ge[11] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[11] + g_RT[13]))) *
      (sc[8] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 30:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * inv_ge[0] * ge[5] * inv_ge[22])
               : exp(-(-g_RT[0] + g_RT[5] + g_RT[13] - g_RT[22]))) *
      (sc[0] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[5] -= qdot;
    wdot[13] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 31:  HCO + HO2 <=> CO2 + H + OH
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[13] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[13] * ge[20] * inv_ge[0] * inv_ge[22])
               : exp(-(-g_RT[0] - g_RT[7] + g_RT[13] + g_RT[20] - g_RT[22]))) *
      (refCinv) * (sc[0] * sc[7] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[7] += qdot;
    wdot[13] -= qdot;
    wdot[20] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 32:  2 HCO <=> 2 CO + H2
    const amrex::Real k_f = 3000000.0;
    const amrex::Real qf = k_f * ((sc[13] * sc[13]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[13] * ge[13] * inv_ge[11] * inv_ge[11])
               : exp(-(-g_RT[1] - 2.000000 * g_RT[11] + 2.000000 * g_RT[13]))) *
      (refCinv) * (sc[1] * (sc[11] * sc[11]));
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[11] += 2.000000 * qdot;
    wdot[13] -= 2.000000 * qdot;
  }

  {
    // reaction 33:  CH3 + HCO <=> CH4 + CO
    const amrex::Real k_f = 26500000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * inv_ge[6] * ge[4] * inv_ge[11])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[11] + g_RT[13]))) *
      (sc[6] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 34:  2 HCO <=> CH2O + CO
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * ((sc[13] * sc[13]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * ge[13] * inv_ge[11] * inv_ge[15])
               : exp(-(-g_RT[11] + 2.000000 * g_RT[13] - g_RT[15]))) *
      (sc[11] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[11] += qdot;
    wdot[13] -= 2.000000 * qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 37:  CH2O + H <=> H2 + HCO
    const amrex::Real k_f =
      57.4 * exp((1.9) * logT - (1383.14920977471) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[13] * ge[15] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[13] + g_RT[15]))) *
      (sc[1] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[13] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 38:  CH2O + O <=> HCO + OH
    const amrex::Real k_f = 18100000.0 * exp(-(1549.9161631762) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[13] * ge[15] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[13] + g_RT[15]))) *
      (sc[7] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[13] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 39:  CH2O + OH <=> H2O + HCO
    const amrex::Real k_f =
      3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[13] * ge[15] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[13] + g_RT[15]))) *
      (sc[8] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[13] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 40:  CH2O + O2 <=> HCO + HO2
    const amrex::Real k_f =
      1.23 * (T * T * T) * exp(-(26167.4157419358) * invT);
    const amrex::Real qf = k_f * (sc[15] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[13] * ge[15])
               : exp(-(-g_RT[13] + g_RT[15] + g_RT[19] - g_RT[20]))) *
      (sc[13] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[13] += qdot;
    wdot[15] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 41:  CH2O + HO2 <=> H2O2 + HCO
    const amrex::Real k_f =
      0.0411 * exp((2.5) * logT - (5137.8714370224) * invT);
    const amrex::Real qf = k_f * (sc[15] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * ge[20] * inv_ge[21] * ge[15])
               : exp(-(-g_RT[13] + g_RT[15] + g_RT[20] - g_RT[21]))) *
      (sc[13] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[13] += qdot;
    wdot[15] -= qdot;
    wdot[20] -= qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 42:  CH2O + CH3 <=> CH4 + HCO
    const amrex::Real k_f =
      3.636e-12 * exp((5.42) * logT - (502.213094431768) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * ge[4] * ge[15] * inv_ge[6])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[13] + g_RT[15]))) *
      (sc[6] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[13] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 43:  CH3 + O <=> CH2O + H
    const amrex::Real k_f = 84300000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[0] * inv_ge[15] * ge[5])
               : exp(-(-g_RT[0] + g_RT[4] + g_RT[5] - g_RT[15]))) *
      (sc[0] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[4] -= qdot;
    wdot[5] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 44:  CH3 + O2 <=> CH3O + O
    const amrex::Real k_f =
      1990000000000.0 * exp((-1.57) * logT - (14709.1069641689) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[18] * ge[4] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[18] + g_RT[19]))) *
      (sc[5] * sc[18]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[18] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 45:  CH3 + O2 <=> CH2O + OH
    const amrex::Real k_f = 374000.0 * exp(-(7367.13397042193) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[19] * ge[4] * inv_ge[15])
               : exp(-(g_RT[4] - g_RT[7] - g_RT[15] + g_RT[19]))) *
      (sc[7] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[7] += qdot;
    wdot[15] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 46:  CH3 + HO2 <=> CH3O + OH
    const amrex::Real k_f =
      24100.0 * exp((0.76) * logT - (-1169.98541538463) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[18] * ge[4])
               : exp(-(g_RT[4] - g_RT[7] - g_RT[18] + g_RT[20]))) *
      (sc[7] * sc[18]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[7] += qdot;
    wdot[18] += qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 49:  CH4 + H <=> CH3 + H2
    const amrex::Real k_f =
      54.7 * exp((1.97) * logT - (5641.09097052116) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[6] * ge[0] * inv_ge[4])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[4] + g_RT[6]))) *
      (sc[1] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[4] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 50:  CH4 + O <=> CH3 + OH
    const amrex::Real k_f =
      3150000.0 * exp((0.5) * logT - (5178.1289997023) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[6] * ge[5] * inv_ge[4])
               : exp(-(-g_RT[4] + g_RT[5] + g_RT[6] - g_RT[7]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[5] -= qdot;
    wdot[6] -= qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 51:  CH4 + OH <=> CH3 + H2O
    const amrex::Real k_f =
      5.72 * exp((1.96) * logT - (1327.99634890324) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[4] * inv_ge[8] * ge[6])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[8]))) *
      (sc[4] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 52:  CH3 + HO2 <=> CH4 + O2
    const amrex::Real k_f = 3160000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[19] * ge[20] * ge[4] * inv_ge[6])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[19] + g_RT[20]))) *
      (sc[6] * sc[19]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[19] += qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 53:  CH4 + HO2 <=> CH3 + H2O2
    const amrex::Real k_f = 181000.0 * exp(-(9349.81893240707) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[20] * inv_ge[4] * inv_ge[21] * ge[6])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[20] - g_RT[21]))) *
      (sc[4] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[20] -= qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 55:  CH2OH + H <=> CH2O + H2
    const amrex::Real k_f = 6000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[17]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[17] * inv_ge[15] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[15] + g_RT[17]))) *
      (sc[1] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[15] += qdot;
    wdot[17] -= qdot;
  }

  {
    // reaction 56:  CH2OH + H <=> CH3 + OH
    const amrex::Real k_f = 96350000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[17]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[17] * ge[0] * inv_ge[4])
               : exp(-(g_RT[0] - g_RT[4] - g_RT[7] + g_RT[17]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
    wdot[17] -= qdot;
  }

  {
    // reaction 57:  CH2OH + O <=> CH2O + OH
    const amrex::Real k_f = 42000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[17]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[17] * inv_ge[15] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[15] + g_RT[17]))) *
      (sc[7] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[15] += qdot;
    wdot[17] -= qdot;
  }

  {
    // reaction 58:  CH2OH + OH <=> CH2O + H2O
    const amrex::Real k_f = 24000000.0;
    const amrex::Real qf = k_f * (sc[7] * sc[17]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[17] * inv_ge[15] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[15] + g_RT[17]))) *
      (sc[8] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[15] += qdot;
    wdot[17] -= qdot;
  }

  {
    // reaction 59:  CH2OH + O2 <=> CH2O + HO2
    const amrex::Real k_f = 241000000.0 * exp(-(2524.65239956331) * invT);
    const amrex::Real qf = k_f * (sc[17] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[17] * inv_ge[15])
               : exp(-(-g_RT[15] + g_RT[17] + g_RT[19] - g_RT[20]))) *
      (sc[15] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[17] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 60:  CH2OH + O2 <=> CH2O + HO2
    const amrex::Real k_f = 1510000000.0 * (invT);
    const amrex::Real qf = k_f * (sc[17] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[17] * inv_ge[15])
               : exp(-(-g_RT[15] + g_RT[17] + g_RT[19] - g_RT[20]))) *
      (sc[15] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[17] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 61:  CH2OH + HO2 <=> CH2O + H2O2
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[17] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[20] * inv_ge[15] * ge[17] * inv_ge[21])
               : exp(-(-g_RT[15] + g_RT[17] + g_RT[20] - g_RT[21]))) *
      (sc[15] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[17] -= qdot;
    wdot[20] -= qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 62:  CH2OH + HCO <=> 2 CH2O
    const amrex::Real k_f = 15000000.0;
    const amrex::Real qf = k_f * (sc[13] * sc[17]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * ge[17] * inv_ge[15] * inv_ge[15])
               : exp(-(g_RT[13] - 2.000000 * g_RT[15] + g_RT[17]))) *
      ((sc[15] * sc[15]));
    const amrex::Real qdot = qf - qr;
    wdot[13] -= qdot;
    wdot[15] += 2.000000 * qdot;
    wdot[17] -= qdot;
  }

  {
    // reaction 64:  CH3O + H <=> CH3 + OH
    const amrex::Real k_f = 32000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[18]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[18] * inv_ge[4] * ge[0])
               : exp(-(g_RT[0] - g_RT[4] - g_RT[7] + g_RT[18]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
    wdot[18] -= qdot;
  }

  {
    // reaction 65:  CH3O + O <=> CH2O + OH
    const amrex::Real k_f = 6000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[18]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[18] * inv_ge[15] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[15] + g_RT[18]))) *
      (sc[7] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[15] += qdot;
    wdot[18] -= qdot;
  }

  {
    // reaction 66:  CH3O + OH <=> CH2O + H2O
    const amrex::Real k_f = 18000000.0;
    const amrex::Real qf = k_f * (sc[7] * sc[18]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[18] * inv_ge[15] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[15] + g_RT[18]))) *
      (sc[8] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[15] += qdot;
    wdot[18] -= qdot;
  }

  {
    // reaction 67:  CH3O + O2 <=> CH2O + HO2
    const amrex::Real k_f = 90330000.0 * exp(-(6028.57001131521) * invT);
    const amrex::Real qf = k_f * (sc[18] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[18] * inv_ge[15])
               : exp(-(-g_RT[15] + g_RT[18] + g_RT[19] - g_RT[20]))) *
      (sc[15] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[18] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 68:  CH3O + O2 <=> CH2O + HO2
    const amrex::Real k_f = 22000.0 * exp(-(879.627744555843) * invT);
    const amrex::Real qf = k_f * (sc[18] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[18] * inv_ge[15])
               : exp(-(-g_RT[15] + g_RT[18] + g_RT[19] - g_RT[20]))) *
      (sc[15] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[18] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 69:  CH3O + HO2 <=> CH2O + H2O2
    const amrex::Real k_f = 300000.0;
    const amrex::Real qf = k_f * (sc[18] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[20] * inv_ge[15] * ge[18] * inv_ge[21])
               : exp(-(-g_RT[15] + g_RT[18] + g_RT[20] - g_RT[21]))) *
      (sc[15] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[18] -= qdot;
    wdot[20] -= qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 70:  CH3O + CO <=> CH3 + CO2
    const amrex::Real k_f = 16000000.0 * exp(-(5937.99049528544) * invT);
    const amrex::Real qf = k_f * (sc[11] * sc[18]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[18] * inv_ge[4] * ge[11] * inv_ge[22])
               : exp(-(-g_RT[4] + g_RT[11] + g_RT[18] - g_RT[22]))) *
      (sc[4] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[11] -= qdot;
    wdot[18] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 71:  2 CH3 <=> C2H5 + H
    const amrex::Real k_f =
      4990000.0 * exp((0.1) * logT - (5334.12705508692) * invT);
    const amrex::Real qf = k_f * ((sc[4] * sc[4]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[14] * ge[4] * ge[4] * inv_ge[0])
               : exp(-(-g_RT[0] + 2.000000 * g_RT[4] - g_RT[14]))) *
      (sc[0] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[4] -= 2.000000 * qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 72:  CH2 + CH4 <=> 2 CH3
    const amrex::Real k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[2] * ge[6])
               : exp(-(g_RT[2] - 2.000000 * g_RT[4] + g_RT[6]))) *
      ((sc[4] * sc[4]));
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += 2.000000 * qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 73:  CH2(S) + CH4 <=> 2 CH3
    const amrex::Real k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[3] * ge[6])
               : exp(-(g_RT[3] - 2.000000 * g_RT[4] + g_RT[6]))) *
      ((sc[4] * sc[4]));
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += 2.000000 * qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 74:  CH3 + OH <=> CH2 + H2O
    const amrex::Real k_f =
      56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[4] * inv_ge[2] * inv_ge[8])
               : exp(-(-g_RT[2] + g_RT[4] + g_RT[7] - g_RT[8]))) *
      (sc[2] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[4] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 75:  CH3 + OH <=> CH2(S) + H2O
    const amrex::Real k_f = 25010000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[4] * inv_ge[3] * inv_ge[8])
               : exp(-(-g_RT[3] + g_RT[4] + g_RT[7] - g_RT[8]))) *
      (sc[3] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 76:  CH2 + CH3 <=> C2H4 + H
    const amrex::Real k_f = 40000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[12] * ge[4] * inv_ge[0] * ge[2])
               : exp(-(-g_RT[0] + g_RT[2] + g_RT[4] - g_RT[12]))) *
      (sc[0] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[4] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 77:  CH2(S) + CH3 <=> C2H4 + H
    const amrex::Real k_f = 12000000.0 * exp(-(-286.835134094297) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[12] * ge[4] * inv_ge[0] * ge[3])
               : exp(-(-g_RT[0] + g_RT[3] + g_RT[4] - g_RT[12]))) *
      (sc[0] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] -= qdot;
    wdot[4] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 78:  CH3O + H <=> CH2(S) + H2O
    const amrex::Real k_f = 16000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[18]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[18] * ge[0] * inv_ge[3] * inv_ge[8])
               : exp(-(g_RT[0] - g_RT[3] - g_RT[8] + g_RT[18]))) *
      (sc[3] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[3] += qdot;
    wdot[8] += qdot;
    wdot[18] -= qdot;
  }

  {
    // reaction 79:  C2H6 + H <=> C2H5 + H2
    const amrex::Real k_f =
      115.0 * exp((1.9) * logT - (3789.24308724571) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[16]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[16] * ge[0] * inv_ge[14])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[14] + g_RT[16]))) *
      (sc[1] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[14] += qdot;
    wdot[16] -= qdot;
  }

  {
    // reaction 80:  C2H6 + O <=> C2H5 + OH
    const amrex::Real k_f =
      89.8 * exp((1.92) * logT - (2863.31914560798) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[16]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[16] * ge[5] * inv_ge[14])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[14] + g_RT[16]))) *
      (sc[7] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[14] += qdot;
    wdot[16] -= qdot;
  }

  {
    // reaction 81:  C2H6 + OH <=> C2H5 + H2O
    const amrex::Real k_f =
      3.54 * exp((2.12) * logT - (437.800994143926) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[16]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[14] * ge[16] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[14] + g_RT[16]))) *
      (sc[8] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[14] += qdot;
    wdot[16] -= qdot;
  }

  {
    // reaction 82:  C2H6 + O2 <=> C2H5 + HO2
    const amrex::Real k_f = 40000000.0 * exp(-(25613.8742550872) * invT);
    const amrex::Real qf = k_f * (sc[16] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[14] * ge[16])
               : exp(-(-g_RT[14] + g_RT[16] + g_RT[19] - g_RT[20]))) *
      (sc[14] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[14] += qdot;
    wdot[16] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 83:  C2H6 + HO2 <=> C2H5 + H2O2
    const amrex::Real k_f = 294000.0 * exp(-(7518.09983047156) * invT);
    const amrex::Real qf = k_f * (sc[16] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[20] * inv_ge[14] * inv_ge[21] * ge[16])
               : exp(-(-g_RT[14] + g_RT[16] + g_RT[20] - g_RT[21]))) *
      (sc[14] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[14] += qdot;
    wdot[16] -= qdot;
    wdot[20] -= qdot;
    wdot[21] += qdot;
  }

  {
    // reaction 84:  C2H6 + CH3 <=> C2H5 + CH4
    const amrex::Real k_f =
      6.14 * exp((1.74) * logT - (5258.6441250621) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[16]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[14] * ge[4] * ge[16] * inv_ge[6])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[14] + g_RT[16]))) *
      (sc[6] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[14] += qdot;
    wdot[16] -= qdot;
  }

  {
    // reaction 86:  C2H5 + H <=> C2H4 + H2
    const amrex::Real k_f = 2000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[14] * inv_ge[12] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[12] + g_RT[14]))) *
      (sc[1] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[12] += qdot;
    wdot[14] -= qdot;
  }

  {
    // reaction 87:  C2H5 + O <=> CH2O + CH3
    const amrex::Real k_f = 132000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[14] * inv_ge[4] * inv_ge[15] * ge[5])
               : exp(-(-g_RT[4] + g_RT[5] + g_RT[14] - g_RT[15]))) *
      (sc[4] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[5] -= qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 88:  C2H5 + O2 <=> C2H4 + HO2
    const amrex::Real k_f = 20000.0;
    const amrex::Real qf = k_f * (sc[14] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[14] * inv_ge[12])
               : exp(-(-g_RT[12] + g_RT[14] + g_RT[19] - g_RT[20]))) *
      (sc[12] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[12] += qdot;
    wdot[14] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 89:  2 C2H5 <=> C2H4 + C2H6
    const amrex::Real k_f = 1400000.0;
    const amrex::Real qf = k_f * ((sc[14] * sc[14]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[12] * ge[14] * ge[14] * inv_ge[16])
               : exp(-(-g_RT[12] + 2.000000 * g_RT[14] - g_RT[16]))) *
      (sc[12] * sc[16]);
    const amrex::Real qdot = qf - qr;
    wdot[12] += qdot;
    wdot[14] -= 2.000000 * qdot;
    wdot[16] += qdot;
  }

  {
    // reaction 90:  C2H5 + HCO <=> C2H6 + CO
    const amrex::Real k_f = 120000000.0;
    const amrex::Real qf = k_f * (sc[13] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * inv_ge[16] * ge[14] * inv_ge[11])
               : exp(-(-g_RT[11] + g_RT[13] + g_RT[14] - g_RT[16]))) *
      (sc[11] * sc[16]);
    const amrex::Real qdot = qf - qr;
    wdot[11] += qdot;
    wdot[13] -= qdot;
    wdot[14] -= qdot;
    wdot[16] += qdot;
  }

  {
    // reaction 91:  C2H5 + O <=> CH3HCO + H
    const amrex::Real k_f = 80200000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[14] * inv_ge[0] * inv_ge[23] * ge[5])
               : exp(-(-g_RT[0] + g_RT[5] + g_RT[14] - g_RT[23]))) *
      (sc[0] * sc[23]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[5] -= qdot;
    wdot[14] -= qdot;
    wdot[23] += qdot;
  }

  {
    // reaction 95:  C2H4 + H <=> C2H3 + H2
    const amrex::Real k_f =
      1.325 * exp((2.53) * logT - (6159.40709002489) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[12] * inv_ge[10] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[10] + g_RT[12]))) *
      (sc[1] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[10] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 96:  C2H4 + OH <=> C2H3 + H2O
    const amrex::Real k_f = 1.8 * (T * T) * exp(-(1258.04883374691) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * ge[12] * inv_ge[10] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[10] + g_RT[12]))) *
      (sc[8] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[10] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 97:  C2H4 + CH3 <=> C2H3 + CH4
    const amrex::Real k_f = 0.227 * (T * T) * exp(-(4629.61970818865) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[12] * inv_ge[6] * inv_ge[10] * ge[4])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[10] + g_RT[12]))) *
      (sc[6] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[10] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 98:  C2H4 + O <=> CH3 + HCO
    const amrex::Real k_f =
      19.2 * exp((1.83) * logT - (110.708297369728) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * ge[12] * inv_ge[4] * ge[5])
               : exp(-(-g_RT[4] + g_RT[5] + g_RT[12] - g_RT[13]))) *
      (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[5] -= qdot;
    wdot[12] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 99:  C2H3 + OH <=> C2H2 + H2O
    const amrex::Real k_f = 5000000.0;
    const amrex::Real qf = k_f * (sc[7] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[9] * ge[10] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[9] + g_RT[10]))) *
      (sc[8] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 100:  C2H4 + O <=> C2H3 + OH
    const amrex::Real k_f =
      15.1 * exp((1.91) * logT - (1882.04105528538) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[12] * ge[5] * inv_ge[10])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[10] + g_RT[12]))) *
      (sc[7] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[10] += qdot;
    wdot[12] -= qdot;
  }

  {
    // reaction 101:  C2H4 + O2 <=> C2H3 + HO2
    const amrex::Real k_f = 42150000.0 * exp(-(28985.4451295289) * invT);
    const amrex::Real qf = k_f * (sc[12] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[12] * inv_ge[10])
               : exp(-(-g_RT[10] + g_RT[12] + g_RT[19] - g_RT[20]))) *
      (sc[10] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[10] += qdot;
    wdot[12] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 102:  C2H3 + H <=> C2H2 + H2
    const amrex::Real k_f = 96400000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[9] * ge[0] * ge[10])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[9] + g_RT[10]))) *
      (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 103:  C2H3 + H2O2 <=> C2H4 + HO2
    const amrex::Real k_f = 12100.0 * exp(-(-299.918841965264) * invT);
    const amrex::Real qf = k_f * (sc[10] * sc[21]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[20] * ge[21] * ge[10] * inv_ge[12])
               : exp(-(g_RT[10] - g_RT[12] - g_RT[20] + g_RT[21]))) *
      (sc[12] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[10] -= qdot;
    wdot[12] += qdot;
    wdot[20] += qdot;
    wdot[21] -= qdot;
  }

  {
    // reaction 104:  C2H3 + CH3 <=> C2H2 + CH4
    const amrex::Real k_f = 390000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[9] * inv_ge[6] * ge[10])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[9] + g_RT[10]))) *
      (sc[6] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 105:  2 C2H3 <=> C2H2 + C2H4
    const amrex::Real k_f = 960000.0;
    const amrex::Real qf = k_f * ((sc[10] * sc[10]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[12] * inv_ge[9] * ge[10] * ge[10])
               : exp(-(-g_RT[9] + 2.000000 * g_RT[10] - g_RT[12]))) *
      (sc[9] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[9] += qdot;
    wdot[10] -= 2.000000 * qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 106:  C2H3 + O2 <=> CH2O + HCO
    const amrex::Real k_f =
      45800000000.0 * exp((-1.39) * logT - (510.767826501247) * invT);
    const amrex::Real qf = k_f * (sc[10] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[13] * inv_ge[15] * ge[10])
               : exp(-(g_RT[10] - g_RT[13] - g_RT[15] + g_RT[19]))) *
      (sc[13] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[10] -= qdot;
    wdot[13] += qdot;
    wdot[15] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 107:  C2H3 + O2 <=> C2H2 + HO2
    const amrex::Real k_f =
      1.337 * exp((1.61) * logT - (-193.236300863526) * invT);
    const amrex::Real qf = k_f * (sc[10] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[9] * ge[10])
               : exp(-(-g_RT[9] + g_RT[10] + g_RT[19] - g_RT[20]))) *
      (sc[9] * sc[20]);
    const amrex::Real qdot = qf - qr;
    wdot[9] += qdot;
    wdot[10] -= qdot;
    wdot[19] -= qdot;
    wdot[20] += qdot;
  }

  {
    // reaction 109:  C2H2 + O <=> CH2 + CO
    const amrex::Real k_f = 4.08 * (T * T) * exp(-(956.117113647655) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[11] * inv_ge[2] * ge[9] * ge[5])
               : exp(-(-g_RT[2] + g_RT[5] + g_RT[9] - g_RT[11]))) *
      (sc[2] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[5] -= qdot;
    wdot[9] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 110:  C2H2 + OH <=> CH3 + CO
    const amrex::Real k_f =
      4.83e-10 * exp((4) * logT - (-1006.43906699753) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[4] * inv_ge[11] * ge[9])
               : exp(-(-g_RT[4] + g_RT[7] + g_RT[9] - g_RT[11]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[7] -= qdot;
    wdot[9] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 112:  CH2 + O <=> H + HCO
    const amrex::Real k_f = 80000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * inv_ge[0] * ge[5] * ge[2])
               : exp(-(-g_RT[0] + g_RT[2] + g_RT[5] - g_RT[13]))) *
      (sc[0] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[5] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 113:  CH2 + OH <=> CH2O + H
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[15] * inv_ge[0] * ge[2])
               : exp(-(-g_RT[0] + g_RT[2] + g_RT[7] - g_RT[15]))) *
      (sc[0] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[7] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 114:  CH2 + H2 <=> CH3 + H
    const amrex::Real k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[4] * ge[2] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[4]))) *
      (sc[0] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[2] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 115:  CH2 + O2 <=> HCO + OH
    const amrex::Real k_f = 13200000.0 * exp(-(754.829300248149) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[19] * inv_ge[13] * ge[2])
               : exp(-(g_RT[2] - g_RT[7] - g_RT[13] + g_RT[19]))) *
      (sc[7] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[7] += qdot;
    wdot[13] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 116:  CH2 + HO2 <=> CH2O + OH
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[20]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[15] * ge[2])
               : exp(-(g_RT[2] - g_RT[7] - g_RT[15] + g_RT[20]))) *
      (sc[7] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[7] += qdot;
    wdot[15] += qdot;
    wdot[20] -= qdot;
  }

  {
    // reaction 117:  2 CH2 <=> C2H2 + H2
    const amrex::Real k_f = 32000000.0;
    const amrex::Real qf = k_f * ((sc[2] * sc[2]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[9] * ge[2] * ge[2])
               : exp(-(-g_RT[1] + 2.000000 * g_RT[2] - g_RT[9]))) *
      (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= 2.000000 * qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 119:  CH2(S) + H2O <=> CH2 + H2O
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[8]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3]))) *
      (sc[2] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[8] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 120:  CH2(S) + CO <=> CH2 + CO
    const amrex::Real k_f = 9000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[11]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3]))) *
      (sc[2] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[11] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 121:  CH2(S) + CO2 <=> CH2 + CO2
    const amrex::Real k_f = 7000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[22]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[2] * ge[3]) : exp(-(-g_RT[2] + g_RT[3]))) *
      (sc[2] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[22] -= qdot;
    wdot[22] += qdot;
  }

  {
    // reaction 122:  CH2(S) + O <=> CO + H2
    const amrex::Real k_f = 15000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[11] * ge[5] * ge[3])
               : exp(-(-g_RT[1] + g_RT[3] + g_RT[5] - g_RT[11]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] -= qdot;
    wdot[5] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 123:  CH2(S) + O <=> H + HCO
    const amrex::Real k_f = 15000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[5]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * inv_ge[0] * ge[5] * ge[3])
               : exp(-(-g_RT[0] + g_RT[3] + g_RT[5] - g_RT[13]))) *
      (sc[0] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] -= qdot;
    wdot[5] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 124:  CH2(S) + OH <=> CH2O + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[15] * inv_ge[0] * ge[3])
               : exp(-(-g_RT[0] + g_RT[3] + g_RT[7] - g_RT[15]))) *
      (sc[0] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] -= qdot;
    wdot[7] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 125:  CH2(S) + H2 <=> CH3 + H
    const amrex::Real k_f = 70000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[1] * inv_ge[4] * ge[3] * inv_ge[0])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[3] - g_RT[4]))) *
      (sc[0] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 126:  CH2(S) + O2 <=> CO + H + OH
    const amrex::Real k_f = 28000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[19] * inv_ge[11] * inv_ge[0] * ge[3])
               : exp(-(-g_RT[0] + g_RT[3] - g_RT[7] - g_RT[11] + g_RT[19]))) *
      (refCinv) * (sc[0] * sc[7] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[3] -= qdot;
    wdot[7] += qdot;
    wdot[11] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 127:  CH2(S) + O2 <=> CO + H2O
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[19]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[11] * inv_ge[8] * ge[3])
               : exp(-(g_RT[3] - g_RT[8] - g_RT[11] + g_RT[19]))) *
      (sc[8] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[8] += qdot;
    wdot[11] += qdot;
    wdot[19] -= qdot;
  }

  {
    // reaction 128:  CH2(S) + CO2 <=> CH2O + CO
    const amrex::Real k_f = 14000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[22]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[11] * ge[22] * ge[3] * inv_ge[15])
               : exp(-(g_RT[3] - g_RT[11] - g_RT[15] + g_RT[22]))) *
      (sc[11] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[11] += qdot;
    wdot[15] += qdot;
    wdot[22] -= qdot;
  }

  {
    // reaction 129:  CH3HCO <=> CH3 + HCO
    const amrex::Real k_f = 7e+15 * exp(-(41099.9521789782) * invT);
    const amrex::Real qf = k_f * (sc[23]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[13] * inv_ge[4] * ge[23])
                                    : exp(-(-g_RT[4] - g_RT[13] + g_RT[23]))) *
                           (refCinv) * (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[13] += qdot;
    wdot[23] -= qdot;
  }

  {
    // reaction 130:  CH3OCH3 <=> CH3 + CH3O
    const amrex::Real k_f =
      1.69897e+42 * exp((-7.95359) * logT - (46198.8744241078) * invT);
    const amrex::Real qf = k_f * (sc[26]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[18] * inv_ge[4] * ge[26])
                                    : exp(-(-g_RT[4] - g_RT[18] + g_RT[26]))) *
                           (refCinv) * (sc[4] * sc[18]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[18] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 131:  CH3OCH3 + OH <=> CH3OCH2 + H2O
    const amrex::Real k_f = 6.71 * (T * T) * exp(-(-316.967919760203) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[26]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[24] * ge[26] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[24] + g_RT[26]))) *
      (sc[8] * sc[24]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[24] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 132:  CH3OCH3 + H <=> CH3OCH2 + H2
    const amrex::Real k_f = 29.7 * (T * T) * exp(-(2029.79134251596) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[26]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[24] * ge[26] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[24] + g_RT[26]))) *
      (sc[1] * sc[24]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[24] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 133:  CH3 + CH3OCH3 <=> CH3OCH2 + CH4
    const amrex::Real k_f =
      2.68e-05 * exp((3.7779) * logT - (4846.65829298666) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[26]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[24] * ge[26] * inv_ge[6])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[24] + g_RT[26]))) *
      (sc[6] * sc[24]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[24] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 134:  CH3OCH3 + O <=> CH3OCH2 + OH
    const amrex::Real k_f =
      1.855e-09 * exp((5.29) * logT - (-54.8509291513655) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[26]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[24] * ge[26] * ge[5])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[24] + g_RT[26]))) *
      (sc[7] * sc[24]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[24] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 135:  CH3OCH3 + HO2 <=> CH3OCH2 + H2O2
    const amrex::Real k_f = 20000000.0 * exp(-(8303.12230272964) * invT);
    const amrex::Real qf = k_f * (sc[20] * sc[26]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[20] * inv_ge[24] * inv_ge[21] * ge[26])
               : exp(-(g_RT[20] - g_RT[21] - g_RT[24] + g_RT[26]))) *
      (sc[21] * sc[24]);
    const amrex::Real qdot = qf - qr;
    wdot[20] -= qdot;
    wdot[21] += qdot;
    wdot[24] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 136:  CH3OCH3 + O2 <=> CH3OCH2 + HO2
    const amrex::Real k_f = 41000000.0 * exp(-(22599.5892494296) * invT);
    const amrex::Real qf = k_f * (sc[19] * sc[26]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[24] * ge[26])
               : exp(-(g_RT[19] - g_RT[20] - g_RT[24] + g_RT[26]))) *
      (sc[20] * sc[24]);
    const amrex::Real qdot = qf - qr;
    wdot[19] -= qdot;
    wdot[20] += qdot;
    wdot[24] += qdot;
    wdot[26] -= qdot;
  }

  {
    // reaction 137:  CH3OCH2 <=> CH2O + CH3
    const amrex::Real k_f = 12000000000000.0 * exp(-(12957.9029875932) * invT);
    const amrex::Real qf = k_f * (sc[24]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[4] * inv_ge[15] * ge[24])
                                    : exp(-(-g_RT[4] - g_RT[15] + g_RT[24]))) *
                           (refCinv) * (sc[4] * sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[15] += qdot;
    wdot[24] -= qdot;
  }

  {
    // reaction 138:  CH3O + CH3OCH2 <=> CH2O + CH3OCH3
    const amrex::Real k_f = 24100000.0;
    const amrex::Real qf = k_f * (sc[18] * sc[24]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[18] * inv_ge[15] * ge[24] * inv_ge[26])
               : exp(-(-g_RT[15] + g_RT[18] + g_RT[24] - g_RT[26]))) *
      (sc[15] * sc[26]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[18] -= qdot;
    wdot[24] -= qdot;
    wdot[26] += qdot;
  }

  {
    // reaction 139:  CH2O + CH3OCH2 <=> CH3OCH3 + HCO
    const amrex::Real k_f =
      0.00549 * exp((2.8) * logT - (2949.87290536977) * invT);
    const amrex::Real qf = k_f * (sc[15] * sc[24]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * ge[24] * inv_ge[26] * ge[15])
               : exp(-(-g_RT[13] + g_RT[15] + g_RT[24] - g_RT[26]))) *
      (sc[13] * sc[26]);
    const amrex::Real qdot = qf - qr;
    wdot[13] += qdot;
    wdot[15] -= qdot;
    wdot[24] -= qdot;
    wdot[26] += qdot;
  }

  {
    // reaction 140:  CH3OCH2 + HO2 <=> CH3OCH2O + OH
    const amrex::Real k_f = 9000000.0;
    const amrex::Real qf = k_f * (sc[20] * sc[24]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * ge[24] * inv_ge[30])
               : exp(-(-g_RT[7] + g_RT[20] + g_RT[24] - g_RT[30]))) *
      (sc[7] * sc[30]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[20] -= qdot;
    wdot[24] -= qdot;
    wdot[30] += qdot;
  }

  {
    // reaction 141:  CH3OCH2O <=> CH3OCHO + H
    const amrex::Real k_f =
      1.745e+16 * exp((-0.66) * logT - (5897.73293260554) * invT);
    const amrex::Real qf = k_f * (sc[30]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * inv_ge[29] * ge[30])
                                    : exp(-(-g_RT[0] - g_RT[29] + g_RT[30]))) *
                           (refCinv) * (sc[0] * sc[29]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[29] += qdot;
    wdot[30] -= qdot;
  }

  {
    // reaction 142:  CH3OCHO + O2 <=> CH3OCO + HO2
    const amrex::Real k_f = 10000000.0 * exp(-(25010.0108148887) * invT);
    const amrex::Real qf = k_f * (sc[19] * sc[29]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[28] * ge[29])
               : exp(-(g_RT[19] - g_RT[20] - g_RT[28] + g_RT[29]))) *
      (sc[20] * sc[28]);
    const amrex::Real qdot = qf - qr;
    wdot[19] -= qdot;
    wdot[20] += qdot;
    wdot[28] += qdot;
    wdot[29] -= qdot;
  }

  {
    // reaction 143:  CH3OCHO + OH <=> CH3OCO + H2O
    const amrex::Real k_f =
      23.4 * exp((1.61) * logT - (-17.6126836724568) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[29]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[28] * ge[29] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[28] + g_RT[29]))) *
      (sc[8] * sc[28]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[28] += qdot;
    wdot[29] -= qdot;
  }

  {
    // reaction 144:  CH3OCHO + HO2 <=> CH3OCO + H2O2
    const amrex::Real k_f = 1220000.0 * exp(-(8554.73206947902) * invT);
    const amrex::Real qf = k_f * (sc[20] * sc[29]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[20] * inv_ge[21] * ge[29] * inv_ge[28])
               : exp(-(g_RT[20] - g_RT[21] - g_RT[28] + g_RT[29]))) *
      (sc[21] * sc[28]);
    const amrex::Real qdot = qf - qr;
    wdot[20] -= qdot;
    wdot[21] += qdot;
    wdot[28] += qdot;
    wdot[29] -= qdot;
  }

  {
    // reaction 145:  CH3OCHO + O <=> CH3OCO + OH
    const amrex::Real k_f =
      0.235 * exp((2.5) * logT - (1122.17955970225) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[29]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[5] * ge[29] * inv_ge[28])
               : exp(-(g_RT[5] - g_RT[7] - g_RT[28] + g_RT[29]))) *
      (sc[7] * sc[28]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += qdot;
    wdot[28] += qdot;
    wdot[29] -= qdot;
  }

  {
    // reaction 146:  CH3OCHO + H <=> CH3OCO + H2
    const amrex::Real k_f = 4.55 * (T * T) * exp(-(2516.09766749383) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[29]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * ge[0] * ge[29] * inv_ge[28])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[28] + g_RT[29]))) *
      (sc[1] * sc[28]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[28] += qdot;
    wdot[29] -= qdot;
  }

  {
    // reaction 147:  CH3 + CH3OCHO <=> CH3OCO + CH4
    const amrex::Real k_f =
      7.55e-07 * exp((3.46) * logT - (2758.14626310674) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[29]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[6] * ge[29] * inv_ge[28])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[28] + g_RT[29]))) *
      (sc[6] * sc[28]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[28] += qdot;
    wdot[29] -= qdot;
  }

  {
    // reaction 148:  CH3OCO <=> CH3O + CO
    const amrex::Real k_f =
      7451000000000.0 * exp((-1.76) * logT - (8630.21499950383) * invT);
    const amrex::Real qf = k_f * (sc[28]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[18] * inv_ge[11] * ge[28])
                                    : exp(-(-g_RT[11] - g_RT[18] + g_RT[28]))) *
                           (refCinv) * (sc[11] * sc[18]);
    const amrex::Real qdot = qf - qr;
    wdot[11] += qdot;
    wdot[18] += qdot;
    wdot[28] -= qdot;
  }

  {
    // reaction 149:  CH3OCO <=> CH3 + CO2
    const amrex::Real k_f =
      1514000000000.0 * exp((-1.78) * logT - (6954.49395295294) * invT);
    const amrex::Real qf = k_f * (sc[28]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[4] * inv_ge[22] * ge[28])
                                    : exp(-(-g_RT[4] - g_RT[22] + g_RT[28]))) *
                           (refCinv) * (sc[4] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[22] += qdot;
    wdot[28] -= qdot;
  }

  {
    // reaction 150:  CH3OCH2 + O2 <=> CH3OCH2O2
    const amrex::Real k_f = 2000000.0;
    const amrex::Real qf = k_f * (sc[19] * sc[24]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[19] * inv_ge[34] * ge[24])
                                    : exp(-(g_RT[19] + g_RT[24] - g_RT[34]))) *
                           (refC) * (sc[34]);
    const amrex::Real qdot = qf - qr;
    wdot[19] -= qdot;
    wdot[24] -= qdot;
    wdot[34] += qdot;
  }

  {
    // reaction 151:  2 CH3OCH2O2 <=> 2 CH3OCH2O + O2
    const amrex::Real k_f = 1.597e+17 * exp((-4.5) * logT);
    const amrex::Real qf = k_f * ((sc[34] * sc[34]));
    const amrex::Real qr =
      k_f *
      (kc_fast
         ? (inv_ge[19] * ge[34] * inv_ge[30] * ge[34] * inv_ge[30])
         : exp(-(-g_RT[19] - 2.000000 * g_RT[30] + 2.000000 * g_RT[34]))) *
      (refCinv) * (sc[19] * (sc[30] * sc[30]));
    const amrex::Real qdot = qf - qr;
    wdot[19] += qdot;
    wdot[30] += 2.000000 * qdot;
    wdot[34] -= 2.000000 * qdot;
  }

  {
    // reaction 152:  2 CH3OCH2O2 <=> CH3OCH2OH + CH3OCHO + O2
    const amrex::Real k_f = 6.844e+16 * exp((-4.5) * logT);
    const amrex::Real qf = k_f * ((sc[34] * sc[34]));
    const amrex::Real qr =
      k_f *
      (kc_fast
         ? (inv_ge[19] * ge[34] * inv_ge[29] * ge[34] * inv_ge[31])
         : exp(-(-g_RT[19] - g_RT[29] - g_RT[31] + 2.000000 * g_RT[34]))) *
      (refCinv) * (sc[19] * sc[29] * sc[31]);
    const amrex::Real qdot = qf - qr;
    wdot[19] += qdot;
    wdot[29] += qdot;
    wdot[31] += qdot;
    wdot[34] -= 2.000000 * qdot;
  }

  {
    // reaction 153:  CH3OCH2O <=> CH2O + CH3O
    const amrex::Real k_f =
      9.722e+15 * exp((-1.1) * logT - (10386.4511714145) * invT);
    const amrex::Real qf = k_f * (sc[30]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[18] * ge[30] * inv_ge[15])
                                    : exp(-(-g_RT[15] - g_RT[18] + g_RT[30]))) *
                           (refCinv) * (sc[15] * sc[18]);
    const amrex::Real qdot = qf - qr;
    wdot[15] += qdot;
    wdot[18] += qdot;
    wdot[30] -= qdot;
  }

  {
    // reaction 154:  CH3OCH2O + O2 <=> CH3OCHO + HO2
    const amrex::Real k_f = 50000.0 * exp(-(251.609766749383) * invT);
    const amrex::Real qf = k_f * (sc[19] * sc[30]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[19] * inv_ge[20] * ge[30] * inv_ge[29])
               : exp(-(g_RT[19] - g_RT[20] - g_RT[29] + g_RT[30]))) *
      (sc[20] * sc[29]);
    const amrex::Real qdot = qf - qr;
    wdot[19] -= qdot;
    wdot[20] += qdot;
    wdot[29] += qdot;
    wdot[30] -= qdot;
  }

  {
    // reaction 155:  CH3OCH2O2 <=> CH2OCH2O2H
    const amrex::Real k_f = 60000000000.0 * exp(-(10819.2199702235) * invT);
    const amrex::Real qf = k_f * (sc[34]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[35] * ge[34]) : exp(-(g_RT[34] - g_RT[35]))) *
      (sc[35]);
    const amrex::Real qdot = qf - qr;
    wdot[34] -= qdot;
    wdot[35] += qdot;
  }

  {
    // reaction 156:  CH2OCH2O2H <=> 2 CH2O + OH
    const amrex::Real k_f = 15000000000000.0 * exp(-(10316.0004367247) * invT);
    const amrex::Real qf = k_f * (sc[35]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[15] * ge[35] * inv_ge[15])
               : exp(-(-g_RT[7] - 2.000000 * g_RT[15] + g_RT[35]))) *
      ((refCinv * refCinv)) * (sc[7] * (sc[15] * sc[15]));
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[15] += 2.000000 * qdot;
    wdot[35] -= qdot;
  }

  {
    // reaction 157:  CH2OCH2O2H + O2 <=> O2CH2OCH2O2H
    const amrex::Real k_f = 700000.0;
    const amrex::Real qf = k_f * (sc[19] * sc[35]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[19] * ge[35] * inv_ge[37])
                                    : exp(-(g_RT[19] + g_RT[35] - g_RT[37]))) *
                           (refC) * (sc[37]);
    const amrex::Real qdot = qf - qr;
    wdot[19] -= qdot;
    wdot[35] -= qdot;
    wdot[37] += qdot;
  }

  {
    // reaction 158:  O2CH2OCH2O2H <=> HO2CH2OCHO + OH
    const amrex::Real k_f = 40000000000.0 * exp(-(9309.56136972717) * invT);
    const amrex::Real qf = k_f * (sc[37]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[7] * ge[37] * inv_ge[36])
                                    : exp(-(-g_RT[7] - g_RT[36] + g_RT[37]))) *
                           (refCinv) * (sc[7] * sc[36]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[36] += qdot;
    wdot[37] -= qdot;
  }

  {
    // reaction 159:  HO2CH2OCHO <=> OCH2OCHO + OH
    const amrex::Real k_f = 3e+16 * exp(-(20128.7813399506) * invT);
    const amrex::Real qf = k_f * (sc[36]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[7] * inv_ge[32] * ge[36])
                                    : exp(-(-g_RT[7] - g_RT[32] + g_RT[36]))) *
                           (refCinv) * (sc[7] * sc[32]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[32] += qdot;
    wdot[36] -= qdot;
  }

  {
    // reaction 160:  OCH2OCHO <=> HOCH2OCO
    const amrex::Real k_f = 100000000000.0 * exp(-(7045.07346898272) * invT);
    const amrex::Real qf = k_f * (sc[32]);
    const amrex::Real qr =
      k_f * (kc_fast ? (ge[32] * inv_ge[33]) : exp(-(g_RT[32] - g_RT[33]))) *
      (sc[33]);
    const amrex::Real qdot = qf - qr;
    wdot[32] -= qdot;
    wdot[33] += qdot;
  }

  {
    // reaction 161:  HOCH2OCO <=> CO + HOCH2O
    const amrex::Real k_f =
      2.177e+16 * exp((-2.69) * logT - (8655.37597617877) * invT);
    const amrex::Real qf = k_f * (sc[33]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[11] * ge[33] * inv_ge[27])
                                    : exp(-(-g_RT[11] - g_RT[27] + g_RT[33]))) *
                           (refCinv) * (sc[11] * sc[27]);
    const amrex::Real qdot = qf - qr;
    wdot[11] += qdot;
    wdot[27] += qdot;
    wdot[33] -= qdot;
  }

  {
    // reaction 162:  HOCH2OCO <=> CH2OH + CO2
    const amrex::Real k_f =
      5.311e+15 * exp((-2.61) * logT - (10471.9984921093) * invT);
    const amrex::Real qf = k_f * (sc[33]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[17] * ge[33] * inv_ge[22])
                                    : exp(-(-g_RT[17] - g_RT[22] + g_RT[33]))) *
                           (refCinv) * (sc[17] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[17] += qdot;
    wdot[22] += qdot;
    wdot[33] -= qdot;
  }

  {
    // reaction 163:  HOCH2O <=> H + HCOOH
    const amrex::Real k_f = 100000000000000.0 * exp(-(7497.97104913161) * invT);
    const amrex::Real qf = k_f * (sc[27]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * inv_ge[25] * ge[27])
                                    : exp(-(-g_RT[0] - g_RT[25] + g_RT[27]))) *
                           (refCinv) * (sc[0] * sc[25]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[25] += qdot;
    wdot[27] -= qdot;
  }

  {
    // reaction 164:  CH2O + OH <=> HOCH2O
    const amrex::Real k_f = 4500000000.0 * exp((-1.11) * logT);
    const amrex::Real qf = k_f * (sc[7] * sc[15]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[7] * ge[15] * inv_ge[27])
                                    : exp(-(g_RT[7] + g_RT[15] - g_RT[27]))) *
                           (refC) * (sc[27]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[15] -= qdot;
    wdot[27] += qdot;
  }

  {
    // reaction 167:  HCOOH <=> HCO + OH
    const amrex::Real k_f =
      4.593e+18 * exp((-0.46) * logT - (54498.6754779163) * invT);
    const amrex::Real qf = k_f * (sc[25]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[7] * inv_ge[13] * ge[25])
                                    : exp(-(-g_RT[7] - g_RT[13] + g_RT[25]))) *
                           (refCinv) * (sc[7] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[13] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 168:  HCOOH + OH <=> CO2 + H + H2O
    const amrex::Real k_f =
      2.62 * exp((2.06) * logT - (460.949092684869) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[25]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[0] * inv_ge[8] * ge[25] * inv_ge[22])
               : exp(-(-g_RT[0] + g_RT[7] - g_RT[8] - g_RT[22] + g_RT[25]))) *
      (refCinv) * (sc[0] * sc[8] * sc[22]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[22] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 171:  H + HCOOH <=> CO + H2 + OH
    const amrex::Real k_f =
      60300000.0 * exp((-0.35) * logT - (1503.61996609431) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[25]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[1] * inv_ge[7] * inv_ge[11] * ge[25] * ge[0])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[7] - g_RT[11] + g_RT[25]))) *
      (refCinv) * (sc[1] * sc[7] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[7] += qdot;
    wdot[11] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 172:  CH3 + HCOOH <=> CH4 + CO + OH
    const amrex::Real k_f =
      3.9e-13 * exp((5.8) * logT - (1107.08297369728) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[25]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[4] * inv_ge[6] * ge[25] * inv_ge[11])
               : exp(-(g_RT[4] - g_RT[6] - g_RT[7] - g_RT[11] + g_RT[25]))) *
      (refCinv) * (sc[6] * sc[7] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[6] += qdot;
    wdot[7] += qdot;
    wdot[11] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 173:  HCOOH + HO2 <=> CO + H2O2 + OH
    const amrex::Real k_f = 1000000.0 * exp(-(5998.37683930529) * invT);
    const amrex::Real qf = k_f * (sc[20] * sc[25]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[11] * inv_ge[21] * ge[25])
               : exp(-(-g_RT[7] - g_RT[11] + g_RT[20] - g_RT[21] + g_RT[25]))) *
      (refCinv) * (sc[7] * sc[11] * sc[21]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[11] += qdot;
    wdot[20] -= qdot;
    wdot[21] += qdot;
    wdot[25] -= qdot;
  }

  {
    // reaction 174:  HCOOH + O <=> CO + 2 OH
    const amrex::Real k_f =
      1770000000000.0 * exp((-1.9) * logT - (1497.07811215883) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[25]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[7] * inv_ge[11] * ge[25] * ge[5])
               : exp(-(g_RT[5] - 2.000000 * g_RT[7] - g_RT[11] + g_RT[25]))) *
      (refCinv) * ((sc[7] * sc[7]) * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[7] += 2.000000 * qdot;
    wdot[11] += qdot;
    wdot[25] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 39; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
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
  amrex::Real c[39]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 39; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 39; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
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
  amrex::Real c[39]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 39; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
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
  amrex::Real c[39]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 39; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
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
  amrex::Real c[39];  // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 1.0080000000000000e+00;  // H
  XW += x[1] * 2.0160000000000000e+00;  // H2
  XW += x[2] * 1.4026999999999999e+01;  // CH2
  XW += x[3] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[4] * 1.5035000000000000e+01;  // CH3
  XW += x[5] * 1.5999000000000001e+01;  // O
  XW += x[6] * 1.6042999999999999e+01;  // CH4
  XW += x[7] * 1.7007000000000001e+01;  // OH
  XW += x[8] * 1.8015000000000001e+01;  // H2O
  XW += x[9] * 2.6037999999999997e+01;  // C2H2
  XW += x[10] * 2.7045999999999999e+01; // C2H3
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 2.8053999999999998e+01; // C2H4
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 2.9061999999999998e+01; // C2H5
  XW += x[15] * 3.0026000000000000e+01; // CH2O
  XW += x[16] * 3.0070000000000000e+01; // C2H6
  XW += x[17] * 3.1033999999999999e+01; // CH2OH
  XW += x[18] * 3.1033999999999999e+01; // CH3O
  XW += x[19] * 3.1998000000000001e+01; // O2
  XW += x[20] * 3.3006000000000000e+01; // HO2
  XW += x[21] * 3.4014000000000003e+01; // H2O2
  XW += x[22] * 4.4009000000000000e+01; // CO2
  XW += x[23] * 4.4052999999999997e+01; // CH3HCO
  XW += x[24] * 4.5061000000000000e+01; // CH3OCH2
  XW += x[25] * 4.6024999999999999e+01; // HCOOH
  XW += x[26] * 4.6069000000000003e+01; // CH3OCH3
  XW += x[27] * 4.7033000000000001e+01; // HOCH2O
  XW += x[28] * 5.9043999999999997e+01; // CH3OCO
  XW += x[29] * 6.0052000000000000e+01; // CH3OCHO
  XW += x[30] * 6.1060000000000002e+01; // CH3OCH2O
  XW += x[31] * 6.2067999999999998e+01; // CH3OCH2OH
  XW += x[32] * 7.5043000000000006e+01; // OCH2OCHO
  XW += x[33] * 7.5043000000000006e+01; // HOCH2OCO
  XW += x[34] * 7.7058999999999997e+01; // CH3OCH2O2
  XW += x[35] * 7.7058999999999997e+01; // CH2OCH2O2H
  XW += x[36] * 9.2049999999999997e+01; // HO2CH2OCHO
  XW += x[37] * 1.0905700000000000e+02; // O2CH2OCH2O2H
  XW += x[38] * 2.8013999999999999e+01; // N2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 39; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 39; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // H
  kcharge[1] = 0;  // H2
  kcharge[2] = 0;  // CH2
  kcharge[3] = 0;  // CH2(S)
  kcharge[4] = 0;  // CH3
  kcharge[5] = 0;  // O
  kcharge[6] = 0;  // CH4
  kcharge[7] = 0;  // OH
  kcharge[8] = 0;  // H2O
  kcharge[9] = 0;  // C2H2
  kcharge[10] = 0; // C2H3
  kcharge[11] = 0; // CO
  kcharge[12] = 0; // C2H4
  kcharge[13] = 0; // HCO
  kcharge[14] = 0; // C2H5
  kcharge[15] = 0; // CH2O
  kcharge[16] = 0; // C2H6
  kcharge[17] = 0; // CH2OH
  kcharge[18] = 0; // CH3O
  kcharge[19] = 0; // O2
  kcharge[20] = 0; // HO2
  kcharge[21] = 0; // H2O2
  kcharge[22] = 0; // CO2
  kcharge[23] = 0; // CH3HCO
  kcharge[24] = 0; // CH3OCH2
  kcharge[25] = 0; // HCOOH
  kcharge[26] = 0; // CH3OCH3
  kcharge[27] = 0; // HOCH2O
  kcharge[28] = 0; // CH3OCO
  kcharge[29] = 0; // CH3OCHO
  kcharge[30] = 0; // CH3OCH2O
  kcharge[31] = 0; // CH3OCH2OH
  kcharge[32] = 0; // OCH2OCHO
  kcharge[33] = 0; // HOCH2OCO
  kcharge[34] = 0; // CH3OCH2O2
  kcharge[35] = 0; // CH2OCH2O2H
  kcharge[36] = 0; // HO2CH2OCHO
  kcharge[37] = 0; // O2CH2OCH2O2H
  kcharge[38] = 0; // N2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[39];
  CKCHRG(kchrg);

  for (int id = 0; id < 39; ++id) {
    zk[id] = 6.02214076e+23 * 1.60217663e-19 * kchrg[id] * imw(id);
  }
}

// the reaction Jacobian, or with Precond an approx to it: aJacobian and
// aJacobian_precond
template <bool Precond>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_impl(
  amrex::Real* AMREX_RESTRICT J,
  const amrex::Real* AMREX_RESTRICT sc,
  const amrex::Real T,
  const int consP)
{

#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  for (int i = 0; i < 1600; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[39];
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
  for (int k = 0; k < 39; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[39];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[39] = {}, inv_ge[39] = {};
  if (kc_fast) {
    for (int i = 0; i < 39; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[39];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + (1.5) * sc[1] + (11) * sc[8] + (0.9) * sc[11] + (2.8) * sc[22];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));
  const amrex::Real tb1 = mixture + sc[1] + sc[6] + (5) * sc[8] +
                          (0.5) * sc[11] + (2) * sc[16] + sc[22];
  const amrex::Real lntb1 = log(amrex::max(tb1, amrex::Real(1e-20)));
  const amrex::Real tb2 = mixture;

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[39];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 8 (Troe falloff): H + O2 (+M) <=> HO2 (+M)
  alpha = mixture + sc[1] + (10) * sc[8] + (0.9) * sc[11] + (-0.22) * sc[19] +
          (2.8) * sc[22];
  phi_f = sc[0] * sc[19];
  k_f = 1475000.0 * exp(0.6 * logT);
  dlnkfdT = 0.6 * invT;
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (6.067483525056209) +
         (-2.32) * logT - (264.08961118015225) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -1.72 * invT + (264.089611180152) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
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
  phi_r = sc[20];
  Kc = refCinv * (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[19]) + (h_RT[20]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q;  // H
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[19];
    J[0] -= dqdci;  // dwdot[H]/d[H]
    J[19] -= dqdci; // dwdot[O2]/d[H]
    J[20] += dqdci; // dwdot[HO2]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[59] -= dqdci; // dwdot[O2]/d[H2]
    J[60] += dqdci; // dwdot[HO2]/d[H2]
    dqdci = 10 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[339] -= dqdci; // dwdot[O2]/d[H2O]
    J[340] += dqdci; // dwdot[HO2]/d[H2O]
    dqdci = 0.9 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[459] -= dqdci; // dwdot[O2]/d[CO]
    J[460] += dqdci; // dwdot[HO2]/d[CO]
    dqdci = (-0.22) * dcdc_fac + k_f * sc[0];
    J[760] -= dqdci; // dwdot[H]/d[O2]
    J[779] -= dqdci; // dwdot[O2]/d[O2]
    J[780] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = -k_r;
    J[800] -= dqdci; // dwdot[H]/d[HO2]
    J[819] -= dqdci; // dwdot[O2]/d[HO2]
    J[820] += dqdci; // dwdot[HO2]/d[HO2]
    dqdci = 2.8 * dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[899] -= dqdci; // dwdot[O2]/d[CO2]
    J[900] += dqdci; // dwdot[HO2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[19];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 11 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.9 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = 0.78 * dcdc_fac + k_f * sc[0];
    dqdc[20] = dcdc_fac - k_r;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 3.8 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 19] -= dqdc[k];
      J[40 * k + 20] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 15 (Troe falloff): H2O2 (+M) <=> 2 OH (+M)
  alpha = tb0;
  phi_f = sc[21];
  k_f = 295100000000000.0 * exp(-(24370.9220073452) * invT);
  dlnkfdT = (24370.9220073452) * invT2;
  lnPr = lntb0 + (-7.805912538829923) - (-1474.4332331513833) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = (22896.4887741938) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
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
  phi_r = (sc[7] * sc[7]);
  Kc = refC * (kc_fast ? (ge[7] * ge[7] * inv_ge[21])
                       : exp(-2.000000 * g_RT[7] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[21]) + (2.000000 * h_RT[7]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[7] += 2 * q; // OH
  wdot[21] -= q;    // H2O2
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = 1.5 * dcdc_fac;
    J[47] += 2 * dqdci; // dwdot[OH]/d[H2]
    J[61] -= dqdci;     // dwdot[H2O2]/d[H2]
    dqdci = -k_r * 2.000000 * sc[7];
    J[287] += 2 * dqdci; // dwdot[OH]/d[OH]
    J[301] -= dqdci;     // dwdot[H2O2]/d[OH]
    dqdci = 11 * dcdc_fac;
    J[327] += 2 * dqdci; // dwdot[OH]/d[H2O]
    J[341] -= dqdci;     // dwdot[H2O2]/d[H2O]
    dqdci = 0.9 * dcdc_fac;
    J[447] += 2 * dqdci; // dwdot[OH]/d[CO]
    J[461] -= dqdci;     // dwdot[H2O2]/d[CO]
    dqdci = +k_f;
    J[847] += 2 * dqdci; // dwdot[OH]/d[H2O2]
    J[861] -= dqdci;     // dwdot[H2O2]/d[H2O2]
    dqdci = 2.8 * dcdc_fac;
    J[887] += 2 * dqdci; // dwdot[OH]/d[CO2]
    J[901] -= dqdci;     // dwdot[H2O2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = 2.5 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac - k_r * 2.000000 * sc[7];
    dqdc[8] = 12 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.9 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac + k_f;
    dqdc[22] = 3.8 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 7] += 2 * dqdc[k];
      J[40 * k + 21] -= dqdc[k];
    }
  }
  J[1567] += 2 * dqdT; // dwdot[OH]/dT
  J[1581] -= dqdT;     // dwdot[H2O2]/dT

  // reaction 47 (Troe falloff): 2 CH3 (+M) <=> C2H6 (+M)
  alpha = mixture + (4) * sc[8] + sc[11] + (2) * sc[22];
  phi_f = (sc[4] * sc[4]);
  k_f = 2277000000.0 * exp(-0.69 * logT - (87.9929676275942) * invT);
  dlnkfdT = -0.69 * invT + (87.9929676275942) * invT2;
  lnPr = log(amrex::max(alpha, amrex::Real(1e-20))) + (24.28916100528812) +
         (-3.06) * logT - (405.96732645479426) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3.75 * invT + (493.960294082388) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0) * exp(-T / 570.0);
  Fcent2 = 0.;
  Fcent3 = 0.;
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT = 1.0 / Fcent * (-Fcent1 / 570.0 + Fcent3 * 1e+30 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[16];
  Kc = refCinv * (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[16])
                          : exp(2.000000 * g_RT[4] - g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[4]) + (h_RT[16]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[4] -= 2 * q; // CH3
  wdot[16] += q;    // C2H6
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * 2.000000 * sc[4];
    J[164] += -2 * dqdci; // dwdot[CH3]/d[CH3]
    J[176] += dqdci;      // dwdot[C2H6]/d[CH3]
    dqdci = 4 * dcdc_fac;
    J[324] += -2 * dqdci; // dwdot[CH3]/d[H2O]
    J[336] += dqdci;      // dwdot[C2H6]/d[H2O]
    dqdci = dcdc_fac;
    J[444] += -2 * dqdci; // dwdot[CH3]/d[CO]
    J[456] += dqdci;      // dwdot[C2H6]/d[CO]
    dqdci = -k_r;
    J[644] += -2 * dqdci; // dwdot[CH3]/d[C2H6]
    J[656] += dqdci;      // dwdot[C2H6]/d[C2H6]
    dqdci = 2 * dcdc_fac;
    J[884] += -2 * dqdci; // dwdot[CH3]/d[CO2]
    J[896] += dqdci;      // dwdot[C2H6]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac + k_f * 2.000000 * sc[4];
    dqdc[5] = dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 5 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 2 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac - k_r;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 3 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 4] += -2 * dqdc[k];
      J[40 * k + 16] += dqdc[k];
    }
  }
  J[1564] += -2 * dqdT; // dwdot[CH3]/dT
  J[1576] += dqdT;      // dwdot[C2H6]/dT

  // reaction 48 (Troe falloff): CH3 + H (+M) <=> CH4 (+M)
  alpha = tb1;
  phi_f = sc[0] * sc[4];
  k_f = 12700000000.0 * exp(-0.63 * logT - (192.733081330027) * invT);
  dlnkfdT = -0.63 * invT + (192.733081330027) * invT2;
  lnPr =
    lntb1 + (25.996467272971223) + (-4.13) * logT - (1035.1225804069613) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -4.76 * invT + (1227.85566173699) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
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
  phi_r = sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[4] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[4]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q; // H
  wdot[4] -= q; // CH3
  wdot[6] += q; // CH4
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[4];
    J[0] -= dqdci; // dwdot[H]/d[H]
    J[4] -= dqdci; // dwdot[CH3]/d[H]
    J[6] += dqdci; // dwdot[CH4]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[44] -= dqdci; // dwdot[CH3]/d[H2]
    J[46] += dqdci; // dwdot[CH4]/d[H2]
    dqdci = +k_f * sc[0];
    J[160] -= dqdci; // dwdot[H]/d[CH3]
    J[164] -= dqdci; // dwdot[CH3]/d[CH3]
    J[166] += dqdci; // dwdot[CH4]/d[CH3]
    dqdci = dcdc_fac - k_r;
    J[240] -= dqdci; // dwdot[H]/d[CH4]
    J[244] -= dqdci; // dwdot[CH3]/d[CH4]
    J[246] += dqdci; // dwdot[CH4]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[324] -= dqdci; // dwdot[CH3]/d[H2O]
    J[326] += dqdci; // dwdot[CH4]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[444] -= dqdci; // dwdot[CH3]/d[CO]
    J[446] += dqdci; // dwdot[CH4]/d[CO]
    dqdci = 2 * dcdc_fac;
    J[640] -= dqdci; // dwdot[H]/d[C2H6]
    J[644] -= dqdci; // dwdot[CH3]/d[C2H6]
    J[646] += dqdci; // dwdot[CH4]/d[C2H6]
    dqdci = dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[884] -= dqdci; // dwdot[CH3]/d[CO2]
    J[886] += dqdci; // dwdot[CH4]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[4];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac + k_f * sc[0];
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac - k_r;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 4] -= dqdc[k];
      J[40 * k + 6] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT

  // reaction 85 (Troe falloff): C2H5 + H (+M) <=> C2H6 (+M)
  alpha = tb1;
  phi_f = sc[0] * sc[14];
  k_f = 521000000000.0 * exp(-0.99 * logT - (795.08686292805) * invT);
  dlnkfdT = -0.99 * invT + (795.08686292805) * invT2;
  lnPr =
    lntb1 + (40.48408645686395) + (-6.09) * logT - (2568.9357185111994) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -7.08 * invT + (3364.02258143925) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0.8422) * exp(-T / 125.0);
  Fcent2 = 0.8422 * exp(-T / 2219.0);
  Fcent3 = exp(-6882.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 125.0 - Fcent2 / 2219.0 + Fcent3 * 6882.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[16];
  Kc = refCinv * (kc_fast ? (inv_ge[14] * ge[16] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[14] - g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[14]) + (h_RT[16]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q;  // H
  wdot[14] -= q; // C2H5
  wdot[16] += q; // C2H6
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[14];
    J[0] -= dqdci;  // dwdot[H]/d[H]
    J[14] -= dqdci; // dwdot[C2H5]/d[H]
    J[16] += dqdci; // dwdot[C2H6]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[54] -= dqdci; // dwdot[C2H5]/d[H2]
    J[56] += dqdci; // dwdot[C2H6]/d[H2]
    dqdci = dcdc_fac;
    J[240] -= dqdci; // dwdot[H]/d[CH4]
    J[254] -= dqdci; // dwdot[C2H5]/d[CH4]
    J[256] += dqdci; // dwdot[C2H6]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[334] -= dqdci; // dwdot[C2H5]/d[H2O]
    J[336] += dqdci; // dwdot[C2H6]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[454] -= dqdci; // dwdot[C2H5]/d[CO]
    J[456] += dqdci; // dwdot[C2H6]/d[CO]
    dqdci = +k_f * sc[0];
    J[560] -= dqdci; // dwdot[H]/d[C2H5]
    J[574] -= dqdci; // dwdot[C2H5]/d[C2H5]
    J[576] += dqdci; // dwdot[C2H6]/d[C2H5]
    dqdci = 2 * dcdc_fac - k_r;
    J[640] -= dqdci; // dwdot[H]/d[C2H6]
    J[654] -= dqdci; // dwdot[C2H5]/d[C2H6]
    J[656] += dqdci; // dwdot[C2H6]/d[C2H6]
    dqdci = dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[894] -= dqdci; // dwdot[C2H5]/d[CO2]
    J[896] += dqdci; // dwdot[C2H6]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[14];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac + k_f * sc[0];
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac - k_r;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 14] -= dqdc[k];
      J[40 * k + 16] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1574] -= dqdT; // dwdot[C2H5]/dT
  J[1576] += dqdT; // dwdot[C2H6]/dT

  // reaction 92 (Troe falloff): C2H4 (+M) <=> C2H2 + H2 (+M)
  alpha = tb1;
  phi_f = sc[12];
  k_f = 8000000000000.0 * exp(0.44 * logT - (44670.7979886854) * invT);
  dlnkfdT = 0.44 * invT + (44670.7979886854) * invT2;
  lnPr =
    lntb1 + (73.54919158318494) + (-9.75) * logT - (5580.704626501312) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -9.31 * invT + (50251.5026151867) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0.7345) * exp(-T / 180.0);
  Fcent2 = 0.7345 * exp(-T / 1035.0);
  Fcent3 = exp(-5417.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 180.0 - Fcent2 / 1035.0 + Fcent3 * 5417.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[1] * sc[9];
  Kc = refC * (kc_fast ? (ge[1] * inv_ge[12] * ge[9])
                       : exp(-g_RT[1] - g_RT[9] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[12]) + (h_RT[1] + h_RT[9]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[1] += q;  // H2
  wdot[9] += q;  // C2H2
  wdot[12] -= q; // C2H4
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = dcdc_fac - k_r * sc[9];
    J[41] += dqdci; // dwdot[H2]/d[H2]
    J[49] += dqdci; // dwdot[C2H2]/d[H2]
    J[52] -= dqdci; // dwdot[C2H4]/d[H2]
    dqdci = dcdc_fac;
    J[241] += dqdci; // dwdot[H2]/d[CH4]
    J[249] += dqdci; // dwdot[C2H2]/d[CH4]
    J[252] -= dqdci; // dwdot[C2H4]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[321] += dqdci; // dwdot[H2]/d[H2O]
    J[329] += dqdci; // dwdot[C2H2]/d[H2O]
    J[332] -= dqdci; // dwdot[C2H4]/d[H2O]
    dqdci = -k_r * sc[1];
    J[361] += dqdci; // dwdot[H2]/d[C2H2]
    J[369] += dqdci; // dwdot[C2H2]/d[C2H2]
    J[372] -= dqdci; // dwdot[C2H4]/d[C2H2]
    dqdci = 0.5 * dcdc_fac;
    J[441] += dqdci; // dwdot[H2]/d[CO]
    J[449] += dqdci; // dwdot[C2H2]/d[CO]
    J[452] -= dqdci; // dwdot[C2H4]/d[CO]
    dqdci = +k_f;
    J[481] += dqdci; // dwdot[H2]/d[C2H4]
    J[489] += dqdci; // dwdot[C2H2]/d[C2H4]
    J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
    dqdci = 2 * dcdc_fac;
    J[641] += dqdci; // dwdot[H2]/d[C2H6]
    J[649] += dqdci; // dwdot[C2H2]/d[C2H6]
    J[652] -= dqdci; // dwdot[C2H4]/d[C2H6]
    dqdci = dcdc_fac;
    J[881] += dqdci; // dwdot[H2]/d[CO2]
    J[889] += dqdci; // dwdot[C2H2]/d[CO2]
    J[892] -= dqdci; // dwdot[C2H4]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = 2 * dcdc_fac - k_r * sc[9];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac - k_r * sc[1];
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac + k_f;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 1] += dqdc[k];
      J[40 * k + 9] += dqdc[k];
      J[40 * k + 12] -= dqdc[k];
    }
  }
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1569] += dqdT; // dwdot[C2H2]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT

  // reaction 93 (Troe falloff): C2H4 + H (+M) <=> C2H5 (+M)
  alpha = tb1;
  phi_f = sc[0] * sc[12];
  k_f = 1080000.0 * exp(0.454 * logT - (915.859550967754) * invT);
  dlnkfdT = 0.454 * invT + (915.859550967754) * invT2;
  lnPr =
    lntb1 + (55.36740274751492) + (-8.074) * logT - (2591.5805975186436) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -7.62 * invT + (3507.4401484864) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0.9753) * exp(-T / 210.0);
  Fcent2 = 0.9753 * exp(-T / 984.0);
  Fcent3 = exp(-4374.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 210.0 - Fcent2 / 984.0 + Fcent3 * 4374.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[14];
  Kc = refCinv * (kc_fast ? (inv_ge[12] * ge[14] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[12] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[12]) + (h_RT[14]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q;  // H
  wdot[12] -= q; // C2H4
  wdot[14] += q; // C2H5
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[12];
    J[0] -= dqdci;  // dwdot[H]/d[H]
    J[12] -= dqdci; // dwdot[C2H4]/d[H]
    J[14] += dqdci; // dwdot[C2H5]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[52] -= dqdci; // dwdot[C2H4]/d[H2]
    J[54] += dqdci; // dwdot[C2H5]/d[H2]
    dqdci = dcdc_fac;
    J[240] -= dqdci; // dwdot[H]/d[CH4]
    J[252] -= dqdci; // dwdot[C2H4]/d[CH4]
    J[254] += dqdci; // dwdot[C2H5]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[332] -= dqdci; // dwdot[C2H4]/d[H2O]
    J[334] += dqdci; // dwdot[C2H5]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[452] -= dqdci; // dwdot[C2H4]/d[CO]
    J[454] += dqdci; // dwdot[C2H5]/d[CO]
    dqdci = +k_f * sc[0];
    J[480] -= dqdci; // dwdot[H]/d[C2H4]
    J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
    J[494] += dqdci; // dwdot[C2H5]/d[C2H4]
    dqdci = -k_r;
    J[560] -= dqdci; // dwdot[H]/d[C2H5]
    J[572] -= dqdci; // dwdot[C2H4]/d[C2H5]
    J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
    dqdci = 2 * dcdc_fac;
    J[640] -= dqdci; // dwdot[H]/d[C2H6]
    J[652] -= dqdci; // dwdot[C2H4]/d[C2H6]
    J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
    dqdci = dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[892] -= dqdci; // dwdot[C2H4]/d[CO2]
    J[894] += dqdci; // dwdot[C2H5]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[12];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac + k_f * sc[0];
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac - k_r;
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 12] -= dqdc[k];
      J[40 * k + 14] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT
  J[1574] += dqdT; // dwdot[C2H5]/dT

  // reaction 94 (Troe falloff): C2H3 + H (+M) <=> C2H4 (+M)
  alpha = tb1;
  phi_f = sc[0] * sc[10];
  k_f = 6080000.0 * exp(0.27 * logT - (140.901469379654) * invT);
  dlnkfdT = 0.27 * invT + (140.901469379654) * invT2;
  lnPr =
    lntb1 + (26.162488656571686) + (-4.13) * logT - (1529.7873818362482) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3.86 * invT + (1670.6888512159) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0.782) * exp(-T / 207.5);
  Fcent2 = 0.782 * exp(-T / 2663.0);
  Fcent3 = exp(-6095.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 207.5 - Fcent2 / 2663.0 + Fcent3 * 6095.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[12];
  Kc = refCinv * (kc_fast ? (ge[12] * inv_ge[0] * inv_ge[10])
                          : exp(g_RT[0] + g_RT[10] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[10]) + (h_RT[12]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q;  // H
  wdot[10] -= q; // C2H3
  wdot[12] += q; // C2H4
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[10];
    J[0] -= dqdci;  // dwdot[H]/d[H]
    J[10] -= dqdci; // dwdot[C2H3]/d[H]
    J[12] += dqdci; // dwdot[C2H4]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[50] -= dqdci; // dwdot[C2H3]/d[H2]
    J[52] += dqdci; // dwdot[C2H4]/d[H2]
    dqdci = dcdc_fac;
    J[240] -= dqdci; // dwdot[H]/d[CH4]
    J[250] -= dqdci; // dwdot[C2H3]/d[CH4]
    J[252] += dqdci; // dwdot[C2H4]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[330] -= dqdci; // dwdot[C2H3]/d[H2O]
    J[332] += dqdci; // dwdot[C2H4]/d[H2O]
    dqdci = +k_f * sc[0];
    J[400] -= dqdci; // dwdot[H]/d[C2H3]
    J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
    J[412] += dqdci; // dwdot[C2H4]/d[C2H3]
    dqdci = 0.5 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[450] -= dqdci; // dwdot[C2H3]/d[CO]
    J[452] += dqdci; // dwdot[C2H4]/d[CO]
    dqdci = -k_r;
    J[480] -= dqdci; // dwdot[H]/d[C2H4]
    J[490] -= dqdci; // dwdot[C2H3]/d[C2H4]
    J[492] += dqdci; // dwdot[C2H4]/d[C2H4]
    dqdci = 2 * dcdc_fac;
    J[640] -= dqdci; // dwdot[H]/d[C2H6]
    J[650] -= dqdci; // dwdot[C2H3]/d[C2H6]
    J[652] += dqdci; // dwdot[C2H4]/d[C2H6]
    dqdci = dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[890] -= dqdci; // dwdot[C2H3]/d[CO2]
    J[892] += dqdci; // dwdot[C2H4]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[10];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac + k_f * sc[0];
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac - k_r;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 10] -= dqdc[k];
      J[40 * k + 12] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1570] -= dqdT; // dwdot[C2H3]/dT
  J[1572] += dqdT; // dwdot[C2H4]/dT

  // reaction 108 (Troe falloff): C2H2 + H (+M) <=> C2H3 (+M)
  alpha = tb1;
  phi_f = sc[0] * sc[9];
  k_f = 5600000.0 * exp(-(1207.72688039704) * invT);
  dlnkfdT = (1207.72688039704) * invT2;
  lnPr =
    lntb1 + (50.26910651486024) + (-7.27) * logT - (2425.518151464051) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -7.27 * invT + (3633.24503186109) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0.7507) * exp(-T / 98.5);
  Fcent2 = 0.7507 * exp(-T / 1302.0);
  Fcent3 = exp(-4167.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 98.5 - Fcent2 / 1302.0 + Fcent3 * 4167.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[10];
  Kc = refCinv * (kc_fast ? (inv_ge[9] * ge[10] * inv_ge[0])
                          : exp(g_RT[0] + g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[9]) + (h_RT[10]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q;  // H
  wdot[9] -= q;  // C2H2
  wdot[10] += q; // C2H3
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[9];
    J[0] -= dqdci;  // dwdot[H]/d[H]
    J[9] -= dqdci;  // dwdot[C2H2]/d[H]
    J[10] += dqdci; // dwdot[C2H3]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[49] -= dqdci; // dwdot[C2H2]/d[H2]
    J[50] += dqdci; // dwdot[C2H3]/d[H2]
    dqdci = dcdc_fac;
    J[240] -= dqdci; // dwdot[H]/d[CH4]
    J[249] -= dqdci; // dwdot[C2H2]/d[CH4]
    J[250] += dqdci; // dwdot[C2H3]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[329] -= dqdci; // dwdot[C2H2]/d[H2O]
    J[330] += dqdci; // dwdot[C2H3]/d[H2O]
    dqdci = +k_f * sc[0];
    J[360] -= dqdci; // dwdot[H]/d[C2H2]
    J[369] -= dqdci; // dwdot[C2H2]/d[C2H2]
    J[370] += dqdci; // dwdot[C2H3]/d[C2H2]
    dqdci = -k_r;
    J[400] -= dqdci; // dwdot[H]/d[C2H3]
    J[409] -= dqdci; // dwdot[C2H2]/d[C2H3]
    J[410] += dqdci; // dwdot[C2H3]/d[C2H3]
    dqdci = 0.5 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[449] -= dqdci; // dwdot[C2H2]/d[CO]
    J[450] += dqdci; // dwdot[C2H3]/d[CO]
    dqdci = 2 * dcdc_fac;
    J[640] -= dqdci; // dwdot[H]/d[C2H6]
    J[649] -= dqdci; // dwdot[C2H2]/d[C2H6]
    J[650] += dqdci; // dwdot[C2H3]/d[C2H6]
    dqdci = dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[889] -= dqdci; // dwdot[C2H2]/d[CO2]
    J[890] += dqdci; // dwdot[C2H3]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[9];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac + k_f * sc[0];
    dqdc[10] = dcdc_fac - k_r;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 9] -= dqdc[k];
      J[40 * k + 10] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1569] -= dqdT; // dwdot[C2H2]/dT
  J[1570] += dqdT; // dwdot[C2H3]/dT

  // reaction 111 (Troe falloff): CH2 + H (+M) <=> CH3 (+M)
  alpha = tb1;
  phi_f = sc[0] * sc[2];
  k_f = 25000000000.0 * exp(-0.8 * logT);
  dlnkfdT = -0.8 * invT;
  lnPr =
    lntb1 + (11.759785542901755) + (-2.34) * logT - (618.9600262034819) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3.14 * invT + (618.960026203482) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  Fcent1 = (1. - 0.68) * exp(-T / 78.0);
  Fcent2 = 0.68 * exp(-T / 1995.0);
  Fcent3 = exp(-5590.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 78.0 - Fcent2 / 1995.0 + Fcent3 * 5590.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  phi_r = sc[4];
  Kc = refCinv * (kc_fast ? (ge[4] * inv_ge[0] * inv_ge[2])
                          : exp(g_RT[0] + g_RT[2] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[2]) + (h_RT[4]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[0] -= q; // H
  wdot[2] -= q; // CH2
  wdot[4] += q; // CH3
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[2];
    J[0] -= dqdci; // dwdot[H]/d[H]
    J[2] -= dqdci; // dwdot[CH2]/d[H]
    J[4] += dqdci; // dwdot[CH3]/d[H]
    dqdci = dcdc_fac;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[42] -= dqdci; // dwdot[CH2]/d[H2]
    J[44] += dqdci; // dwdot[CH3]/d[H2]
    dqdci = +k_f * sc[0];
    J[80] -= dqdci; // dwdot[H]/d[CH2]
    J[82] -= dqdci; // dwdot[CH2]/d[CH2]
    J[84] += dqdci; // dwdot[CH3]/d[CH2]
    dqdci = -k_r;
    J[160] -= dqdci; // dwdot[H]/d[CH3]
    J[162] -= dqdci; // dwdot[CH2]/d[CH3]
    J[164] += dqdci; // dwdot[CH3]/d[CH3]
    dqdci = dcdc_fac;
    J[240] -= dqdci; // dwdot[H]/d[CH4]
    J[242] -= dqdci; // dwdot[CH2]/d[CH4]
    J[244] += dqdci; // dwdot[CH3]/d[CH4]
    dqdci = 5 * dcdc_fac;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[322] -= dqdci; // dwdot[CH2]/d[H2O]
    J[324] += dqdci; // dwdot[CH3]/d[H2O]
    dqdci = 0.5 * dcdc_fac;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[442] -= dqdci; // dwdot[CH2]/d[CO]
    J[444] += dqdci; // dwdot[CH3]/d[CO]
    dqdci = 2 * dcdc_fac;
    J[640] -= dqdci; // dwdot[H]/d[C2H6]
    J[642] -= dqdci; // dwdot[CH2]/d[C2H6]
    J[644] += dqdci; // dwdot[CH3]/d[C2H6]
    dqdci = dcdc_fac;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[882] -= dqdci; // dwdot[CH2]/d[CO2]
    J[884] += dqdci; // dwdot[CH3]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac + k_f * sc[2];
    dqdc[1] = 2 * dcdc_fac;
    dqdc[2] = dcdc_fac + k_f * sc[0];
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac - k_r;
    dqdc[5] = dcdc_fac;
    dqdc[6] = 2 * dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 6 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = 3 * dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 2 * dcdc_fac;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 2] -= dqdc[k];
      J[40 * k + 4] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1564] += dqdT; // dwdot[CH3]/dT

  // reaction 21 (Lindemann falloff): CO + O (+M) <=> CO2 (+M)
  alpha = tb0;
  phi_f = sc[5] * sc[11];
  k_f = 18000.0 * exp(-(1199.67536786106) * invT);
  dlnkfdT = (1199.67536786106) * invT2;
  k_0 = 1550000000000.0 * exp(-2.79 * logT - (2108.99306489333) * invT);
  Pr = alpha / k_f * k_0;
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -2.79 * invT + (2108.99306489333) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  F = 1.0;
  dlnFdlnPr = 0.0;
  dlnFdT = 0.0;
  phi_r = sc[22];
  Kc = refCinv * (kc_fast ? (inv_ge[11] * inv_ge[5] * ge[22])
                          : exp(g_RT[5] + g_RT[11] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[11]) + (h_RT[22]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  wdot[5] -= q;  // O
  wdot[11] -= q; // CO
  wdot[22] += q; // CO2
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = Precond ? 0.0 : q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if (!Precond && consP == 1) {
    dqdci = 1.5 * dcdc_fac;
    J[45] -= dqdci; // dwdot[O]/d[H2]
    J[51] -= dqdci; // dwdot[CO]/d[H2]
    J[62] += dqdci; // dwdot[CO2]/d[H2]
    dqdci = +k_f * sc[11];
    J[205] -= dqdci; // dwdot[O]/d[O]
    J[211] -= dqdci; // dwdot[CO]/d[O]
    J[222] += dqdci; // dwdot[CO2]/d[O]
    dqdci = 11 * dcdc_fac;
    J[325] -= dqdci; // dwdot[O]/d[H2O]
    J[331] -= dqdci; // dwdot[CO]/d[H2O]
    J[342] += dqdci; // dwdot[CO2]/d[H2O]
    dqdci = 0.9 * dcdc_fac + k_f * sc[5];
    J[445] -= dqdci; // dwdot[O]/d[CO]
    J[451] -= dqdci; // dwdot[CO]/d[CO]
    J[462] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = 2.8 * dcdc_fac - k_r;
    J[885] -= dqdci; // dwdot[O]/d[CO2]
    J[891] -= dqdci; // dwdot[CO]/d[CO2]
    J[902] += dqdci; // dwdot[CO2]/d[CO2]
  } else {
    dqdc[0] = dcdc_fac;
    dqdc[1] = 2.5 * dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = dcdc_fac + k_f * sc[11];
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = 12 * dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = dcdc_fac;
    dqdc[11] = 1.9 * dcdc_fac + k_f * sc[5];
    dqdc[12] = dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    dqdc[17] = dcdc_fac;
    dqdc[18] = dcdc_fac;
    dqdc[19] = dcdc_fac;
    dqdc[20] = dcdc_fac;
    dqdc[21] = dcdc_fac;
    dqdc[22] = 3.8 * dcdc_fac - k_r;
    dqdc[23] = dcdc_fac;
    dqdc[24] = dcdc_fac;
    dqdc[25] = dcdc_fac;
    dqdc[26] = dcdc_fac;
    dqdc[27] = dcdc_fac;
    dqdc[28] = dcdc_fac;
    dqdc[29] = dcdc_fac;
    dqdc[30] = dcdc_fac;
    dqdc[31] = dcdc_fac;
    dqdc[32] = dcdc_fac;
    dqdc[33] = dcdc_fac;
    dqdc[34] = dcdc_fac;
    dqdc[35] = dcdc_fac;
    dqdc[36] = dcdc_fac;
    dqdc[37] = dcdc_fac;
    dqdc[38] = dcdc_fac;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 5] -= dqdc[k];
      J[40 * k + 11] -= dqdc[k];
      J[40 * k + 22] += dqdc[k];
    }
  }
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1571] -= dqdT; // dwdot[CO]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 4 (third-body): H2 + M <=> 2 H + M
  alpha = tb0;
  phi_f = sc[1];
  k_f = 45770000000000.0 * exp(-1.4 * logT - (52526.0549066012) * invT);
  dlnkfdT = -1.4 * invT + (52526.0549066012) * invT2;
  phi_r = (sc[0] * sc[0]);
  Kc = refC * (kc_fast ? (inv_ge[1] * ge[0] * ge[0])
                       : exp(-2.000000 * g_RT[0] + g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1]) + (2.000000 * h_RT[0]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += 2 * q; // H
  wdot[1] -= q;     // H2
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * 2.000000 * sc[0];
    J[0] += 2 * dqdci; // dwdot[H]/d[H]
    J[1] -= dqdci;     // dwdot[H2]/d[H]
    dqdci = 1.5 * q_nocor + k_f;
    J[40] += 2 * dqdci; // dwdot[H]/d[H2]
    J[41] -= dqdci;     // dwdot[H2]/d[H2]
    dqdci = 11 * q_nocor;
    J[320] += 2 * dqdci; // dwdot[H]/d[H2O]
    J[321] -= dqdci;     // dwdot[H2]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[440] += 2 * dqdci; // dwdot[H]/d[CO]
    J[441] -= dqdci;     // dwdot[H2]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[880] += 2 * dqdci; // dwdot[H]/d[CO2]
    J[881] -= dqdci;     // dwdot[H2]/d[CO2]
  } else {
    dqdc[0] = q_nocor - k_r * 2.000000 * sc[0];
    dqdc[1] = 2.5 * q_nocor + k_f;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 12 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] += 2 * dqdc[k];
      J[40 * k + 1] -= dqdc[k];
    }
  }
  J[1560] += 2 * dqdT; // dwdot[H]/dT
  J[1561] -= dqdT;     // dwdot[H2]/dT

  // reaction 5 (third-body): 2 O + M <=> O2 + M
  alpha = tb0;
  phi_f = (sc[5] * sc[5]);
  k_f = 6165.0 * exp(-0.5 * logT);
  dlnkfdT = -0.5 * invT;
  phi_r = sc[19];
  Kc = refCinv * (kc_fast ? (ge[19] * inv_ge[5] * inv_ge[5])
                          : exp(2.000000 * g_RT[5] - g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[5]) + (h_RT[19]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= 2 * q; // O
  wdot[19] += q;    // O2
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor;
    J[45] += -2 * dqdci; // dwdot[O]/d[H2]
    J[59] += dqdci;      // dwdot[O2]/d[H2]
    dqdci = +k_f * 2.000000 * sc[5];
    J[205] += -2 * dqdci; // dwdot[O]/d[O]
    J[219] += dqdci;      // dwdot[O2]/d[O]
    dqdci = 11 * q_nocor;
    J[325] += -2 * dqdci; // dwdot[O]/d[H2O]
    J[339] += dqdci;      // dwdot[O2]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[445] += -2 * dqdci; // dwdot[O]/d[CO]
    J[459] += dqdci;      // dwdot[O2]/d[CO]
    dqdci = -k_r;
    J[765] += -2 * dqdci; // dwdot[O]/d[O2]
    J[779] += dqdci;      // dwdot[O2]/d[O2]
    dqdci = 2.8 * q_nocor;
    J[885] += -2 * dqdci; // dwdot[O]/d[CO2]
    J[899] += dqdci;      // dwdot[O2]/d[CO2]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor + k_f * 2.000000 * sc[5];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 12 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor - k_r;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 5] += -2 * dqdc[k];
      J[40 * k + 19] += dqdc[k];
    }
  }
  J[1565] += -2 * dqdT; // dwdot[O]/dT
  J[1579] += dqdT;      // dwdot[O2]/dT

  // reaction 6 (third-body): H + O + M <=> OH + M
  alpha = tb0;
  phi_f = sc[0] * sc[5];
  k_f = 4714000.0 * (invT);
  dlnkfdT = -1 * invT;
  phi_r = sc[7];
  Kc = refCinv * (kc_fast ? (ge[7] * inv_ge[0] * inv_ge[5])
                          : exp(g_RT[0] + g_RT[5] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[5]) + (h_RT[7]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q; // H
  wdot[5] -= q; // O
  wdot[7] += q; // OH
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[5];
    J[0] -= dqdci; // dwdot[H]/d[H]
    J[5] -= dqdci; // dwdot[O]/d[H]
    J[7] += dqdci; // dwdot[OH]/d[H]
    dqdci = 1.5 * q_nocor;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[45] -= dqdci; // dwdot[O]/d[H2]
    J[47] += dqdci; // dwdot[OH]/d[H2]
    dqdci = +k_f * sc[0];
    J[200] -= dqdci; // dwdot[H]/d[O]
    J[205] -= dqdci; // dwdot[O]/d[O]
    J[207] += dqdci; // dwdot[OH]/d[O]
    dqdci = -k_r;
    J[280] -= dqdci; // dwdot[H]/d[OH]
    J[285] -= dqdci; // dwdot[O]/d[OH]
    J[287] += dqdci; // dwdot[OH]/d[OH]
    dqdci = 11 * q_nocor;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[325] -= dqdci; // dwdot[O]/d[H2O]
    J[327] += dqdci; // dwdot[OH]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[445] -= dqdci; // dwdot[O]/d[CO]
    J[447] += dqdci; // dwdot[OH]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[885] -= dqdci; // dwdot[O]/d[CO2]
    J[887] += dqdci; // dwdot[OH]/d[CO2]
  } else {
    dqdc[0] = q_nocor + k_f * sc[5];
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor + k_f * sc[0];
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor - k_r;
    dqdc[8] = 12 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 5] -= dqdc[k];
      J[40 * k + 7] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT

  // reaction 7 (third-body): H + OH + M <=> H2O + M
  alpha = tb0;
  phi_f = sc[0] * sc[7];
  k_f = 38000000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  phi_r = sc[8];
  Kc = refCinv * (kc_fast ? (inv_ge[7] * inv_ge[0] * ge[8])
                          : exp(g_RT[0] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[7]) + (h_RT[8]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q; // H
  wdot[7] -= q; // OH
  wdot[8] += q; // H2O
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[7];
    J[0] -= dqdci; // dwdot[H]/d[H]
    J[7] -= dqdci; // dwdot[OH]/d[H]
    J[8] += dqdci; // dwdot[H2O]/d[H]
    dqdci = 1.5 * q_nocor;
    J[40] -= dqdci; // dwdot[H]/d[H2]
    J[47] -= dqdci; // dwdot[OH]/d[H2]
    J[48] += dqdci; // dwdot[H2O]/d[H2]
    dqdci = +k_f * sc[0];
    J[280] -= dqdci; // dwdot[H]/d[OH]
    J[287] -= dqdci; // dwdot[OH]/d[OH]
    J[288] += dqdci; // dwdot[H2O]/d[OH]
    dqdci = 11 * q_nocor - k_r;
    J[320] -= dqdci; // dwdot[H]/d[H2O]
    J[327] -= dqdci; // dwdot[OH]/d[H2O]
    J[328] += dqdci; // dwdot[H2O]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[440] -= dqdci; // dwdot[H]/d[CO]
    J[447] -= dqdci; // dwdot[OH]/d[CO]
    J[448] += dqdci; // dwdot[H2O]/d[CO]
    dqdci = 2.8 * q_nocor;
    J[880] -= dqdci; // dwdot[H]/d[CO2]
    J[887] -= dqdci; // dwdot[OH]/d[CO2]
    J[888] += dqdci; // dwdot[H2O]/d[CO2]
  } else {
    dqdc[0] = q_nocor + k_f * sc[7];
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor + k_f * sc[0];
    dqdc[8] = 12 * q_nocor - k_r;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] -= dqdc[k];
      J[40 * k + 7] -= dqdc[k];
      J[40 * k + 8] += dqdc[k];
    }
  }
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT

  // reaction 25 (third-body): HCO + M <=> CO + H + M
  alpha =
    mixture + (1.5) * sc[1] + (5) * sc[8] + (0.9) * sc[11] + (2.8) * sc[22];
  phi_f = sc[13];
  k_f = 474850.0 * exp(0.659 * logT - (7484.88734126064) * invT);
  dlnkfdT = 0.659 * invT + (7484.88734126064) * invT2;
  phi_r = sc[0] * sc[11];
  Kc = refC * (kc_fast ? (inv_ge[13] * ge[11] * ge[0])
                       : exp(-g_RT[0] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[13]) + (h_RT[0] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[11];
    J[0] += dqdci;  // dwdot[H]/d[H]
    J[11] += dqdci; // dwdot[CO]/d[H]
    J[13] -= dqdci; // dwdot[HCO]/d[H]
    dqdci = 1.5 * q_nocor;
    J[40] += dqdci; // dwdot[H]/d[H2]
    J[51] += dqdci; // dwdot[CO]/d[H2]
    J[53] -= dqdci; // dwdot[HCO]/d[H2]
    dqdci = 5 * q_nocor;
    J[320] += dqdci; // dwdot[H]/d[H2O]
    J[331] += dqdci; // dwdot[CO]/d[H2O]
    J[333] -= dqdci; // dwdot[HCO]/d[H2O]
    dqdci = 0.9 * q_nocor - k_r * sc[0];
    J[440] += dqdci; // dwdot[H]/d[CO]
    J[451] += dqdci; // dwdot[CO]/d[CO]
    J[453] -= dqdci; // dwdot[HCO]/d[CO]
    dqdci = +k_f;
    J[520] += dqdci; // dwdot[H]/d[HCO]
    J[531] += dqdci; // dwdot[CO]/d[HCO]
    J[533] -= dqdci; // dwdot[HCO]/d[HCO]
    dqdci = 2.8 * q_nocor;
    J[880] += dqdci; // dwdot[H]/d[CO2]
    J[891] += dqdci; // dwdot[CO]/d[CO2]
    J[893] -= dqdci; // dwdot[HCO]/d[CO2]
  } else {
    dqdc[0] = q_nocor - k_r * sc[11];
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 6 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor - k_r * sc[0];
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor + k_f;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] += dqdc[k];
      J[40 * k + 11] += dqdc[k];
      J[40 * k + 13] -= dqdc[k];
    }
  }
  J[1560] += dqdT; // dwdot[H]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT

  // reaction 35 (third-body): CH2O + M <=> H + HCO + M
  alpha = tb0;
  phi_f = sc[15];
  k_f = 3.3e+33 * exp(-6.3 * logT - (50271.6313965267) * invT);
  dlnkfdT = -6.3 * invT + (50271.6313965267) * invT2;
  phi_r = sc[0] * sc[13];
  Kc = refC * (kc_fast ? (ge[13] * inv_ge[15] * ge[0])
                       : exp(-g_RT[0] - g_RT[13] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[15]) + (h_RT[0] + h_RT[13]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[13];
    J[0] += dqdci;  // dwdot[H]/d[H]
    J[13] += dqdci; // dwdot[HCO]/d[H]
    J[15] -= dqdci; // dwdot[CH2O]/d[H]
    dqdci = 1.5 * q_nocor;
    J[40] += dqdci; // dwdot[H]/d[H2]
    J[53] += dqdci; // dwdot[HCO]/d[H2]
    J[55] -= dqdci; // dwdot[CH2O]/d[H2]
    dqdci = 11 * q_nocor;
    J[320] += dqdci; // dwdot[H]/d[H2O]
    J[333] += dqdci; // dwdot[HCO]/d[H2O]
    J[335] -= dqdci; // dwdot[CH2O]/d[H2O]
    dqdci = 0.9 * q_nocor;
    J[440] += dqdci; // dwdot[H]/d[CO]
    J[453] += dqdci; // dwdot[HCO]/d[CO]
    J[455] -= dqdci; // dwdot[CH2O]/d[CO]
    dqdci = -k_r * sc[0];
    J[520] += dqdci; // dwdot[H]/d[HCO]
    J[533] += dqdci; // dwdot[HCO]/d[HCO]
    J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
    dqdci = +k_f;
    J[600] += dqdci; // dwdot[H]/d[CH2O]
    J[613] += dqdci; // dwdot[HCO]/d[CH2O]
    J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
    dqdci = 2.8 * q_nocor;
    J[880] += dqdci; // dwdot[H]/d[CO2]
    J[893] += dqdci; // dwdot[HCO]/d[CO2]
    J[895] -= dqdci; // dwdot[CH2O]/d[CO2]
  } else {
    dqdc[0] = q_nocor - k_r * sc[13];
    dqdc[1] = 2.5 * q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 12 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor - k_r * sc[0];
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor + k_f;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] += dqdc[k];
      J[40 * k + 13] += dqdc[k];
      J[40 * k + 15] -= dqdc[k];
    }
  }
  J[1560] += dqdT; // dwdot[H]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT

  // reaction 36 (third-body): CH2O + M <=> CO + H2 + M
  alpha = tb0;
  phi_f = sc[15];
  k_f = 3.1e+39 * exp(-8 * logT - (49068.9367114647) * invT);
  dlnkfdT = -8 * invT + (49068.9367114647) * invT2;
  phi_r = sc[1] * sc[11];
  Kc = refC * (kc_fast ? (ge[1] * inv_ge[15] * ge[11])
                       : exp(-g_RT[1] - g_RT[11] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[15]) + (h_RT[1] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[1] += q;  // H2
  wdot[11] += q; // CO
  wdot[15] -= q; // CH2O
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.5 * q_nocor - k_r * sc[11];
    J[41] += dqdci; // dwdot[H2]/d[H2]
    J[51] += dqdci; // dwdot[CO]/d[H2]
    J[55] -= dqdci; // dwdot[CH2O]/d[H2]
    dqdci = 11 * q_nocor;
    J[321] += dqdci; // dwdot[H2]/d[H2O]
    J[331] += dqdci; // dwdot[CO]/d[H2O]
    J[335] -= dqdci; // dwdot[CH2O]/d[H2O]
    dqdci = 0.9 * q_nocor - k_r * sc[1];
    J[441] += dqdci; // dwdot[H2]/d[CO]
    J[451] += dqdci; // dwdot[CO]/d[CO]
    J[455] -= dqdci; // dwdot[CH2O]/d[CO]
    dqdci = +k_f;
    J[601] += dqdci; // dwdot[H2]/d[CH2O]
    J[611] += dqdci; // dwdot[CO]/d[CH2O]
    J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
    dqdci = 2.8 * q_nocor;
    J[881] += dqdci; // dwdot[H2]/d[CO2]
    J[891] += dqdci; // dwdot[CO]/d[CO2]
    J[895] -= dqdci; // dwdot[CH2O]/d[CO2]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = 2.5 * q_nocor - k_r * sc[11];
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 12 * q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 1.9 * q_nocor - k_r * sc[1];
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor + k_f;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 3.8 * q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 1] += dqdc[k];
      J[40 * k + 11] += dqdc[k];
      J[40 * k + 15] -= dqdc[k];
    }
  }
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT

  // reaction 54 (third-body): CH2OH + M <=> CH2O + H + M
  alpha = tb2;
  phi_f = sc[17];
  k_f = 100000000.0 * exp(-(12630.810290819) * invT);
  dlnkfdT = (12630.810290819) * invT2;
  phi_r = sc[0] * sc[15];
  Kc = refC * (kc_fast ? (inv_ge[17] * ge[15] * ge[0])
                       : exp(-g_RT[0] - g_RT[15] + g_RT[17]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[17]) + (h_RT[0] + h_RT[15]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[15];
    J[0] += dqdci;  // dwdot[H]/d[H]
    J[15] += dqdci; // dwdot[CH2O]/d[H]
    J[17] -= dqdci; // dwdot[CH2OH]/d[H]
    dqdci = -k_r * sc[0];
    J[600] += dqdci; // dwdot[H]/d[CH2O]
    J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
    J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
    dqdci = +k_f;
    J[680] += dqdci; // dwdot[H]/d[CH2OH]
    J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
    J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  } else {
    dqdc[0] = q_nocor - k_r * sc[15];
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor - k_r * sc[0];
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor + k_f;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] += dqdc[k];
      J[40 * k + 15] += dqdc[k];
      J[40 * k + 17] -= dqdc[k];
    }
  }
  J[1560] += dqdT; // dwdot[H]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 63 (third-body): CH3O + M <=> CH2O + H + M
  alpha = tb2;
  phi_f = sc[18];
  k_f = 830000000000.0 * exp(-1.2 * logT - (7799.90276923087) * invT);
  dlnkfdT = -1.2 * invT + (7799.90276923087) * invT2;
  phi_r = sc[0] * sc[15];
  Kc = refC * (kc_fast ? (inv_ge[18] * ge[15] * ge[0])
                       : exp(-g_RT[0] - g_RT[15] + g_RT[18]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[18]) + (h_RT[0] + h_RT[15]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[15];
    J[0] += dqdci;  // dwdot[H]/d[H]
    J[15] += dqdci; // dwdot[CH2O]/d[H]
    J[18] -= dqdci; // dwdot[CH3O]/d[H]
    dqdci = -k_r * sc[0];
    J[600] += dqdci; // dwdot[H]/d[CH2O]
    J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
    J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
    dqdci = +k_f;
    J[720] += dqdci; // dwdot[H]/d[CH3O]
    J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
    J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  } else {
    dqdc[0] = q_nocor - k_r * sc[15];
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor - k_r * sc[0];
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor + k_f;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 0] += dqdc[k];
      J[40 * k + 15] += dqdc[k];
      J[40 * k + 18] -= dqdc[k];
    }
  }
  J[1560] += dqdT; // dwdot[H]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT

  // reaction 118 (third-body): CH2(S) + M <=> CH2 + M
  alpha = mixture + (-1) * sc[8] + (-1) * sc[11] + (-1) * sc[22];
  phi_f = sc[3];
  k_f = 9000000.0 * exp(-(301.93172009926) * invT);
  dlnkfdT = (301.93172009926) * invT2;
  phi_r = sc[2];
  Kc = (kc_fast ? (ge[2] * inv_ge[3]) : exp(-g_RT[2] + g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3]) + (h_RT[2]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] += q; // CH2
  wdot[3] -= q; // CH2(S)
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r;
    J[82] += dqdci; // dwdot[CH2]/d[CH2]
    J[83] -= dqdci; // dwdot[CH2(S)]/d[CH2]
    dqdci = +k_f;
    J[122] += dqdci; // dwdot[CH2]/d[CH2(S)]
    J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
    dqdci = (-1) * q_nocor;
    J[322] += dqdci; // dwdot[CH2]/d[H2O]
    J[323] -= dqdci; // dwdot[CH2(S)]/d[H2O]
    dqdci = (-1) * q_nocor;
    J[442] += dqdci; // dwdot[CH2]/d[CO]
    J[443] -= dqdci; // dwdot[CH2(S)]/d[CO]
    dqdci = (-1) * q_nocor;
    J[882] += dqdci; // dwdot[CH2]/d[CO2]
    J[883] -= dqdci; // dwdot[CH2(S)]/d[CO2]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor - k_r;
    dqdc[3] = q_nocor + k_f;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = 0.0;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 0.0;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = 0.0;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 2] += dqdc[k];
      J[40 * k + 3] -= dqdc[k];
    }
  }
  J[1562] += dqdT; // dwdot[CH2]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 165 (third-body): HCOOH + M <=> CO + H2O + M
  alpha = tb2;
  phi_f = sc[25];
  k_f = 23000000.0 * exp(-(25160.9766749383) * invT);
  dlnkfdT = (25160.9766749383) * invT2;
  phi_r = sc[8] * sc[11];
  Kc = refC * (kc_fast ? (ge[11] * inv_ge[25] * ge[8])
                       : exp(-g_RT[8] - g_RT[11] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[25]) + (h_RT[8] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[8] += q;  // H2O
  wdot[11] += q; // CO
  wdot[25] -= q; // HCOOH
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[11];
    J[328] += dqdci; // dwdot[H2O]/d[H2O]
    J[331] += dqdci; // dwdot[CO]/d[H2O]
    J[345] -= dqdci; // dwdot[HCOOH]/d[H2O]
    dqdci = -k_r * sc[8];
    J[448] += dqdci; // dwdot[H2O]/d[CO]
    J[451] += dqdci; // dwdot[CO]/d[CO]
    J[465] -= dqdci; // dwdot[HCOOH]/d[CO]
    dqdci = +k_f;
    J[1008] += dqdci; // dwdot[H2O]/d[HCOOH]
    J[1011] += dqdci; // dwdot[CO]/d[HCOOH]
    J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor - k_r * sc[11];
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor - k_r * sc[8];
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = q_nocor;
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor + k_f;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 8] += dqdc[k];
      J[40 * k + 11] += dqdc[k];
      J[40 * k + 25] -= dqdc[k];
    }
  }
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1585] -= dqdT; // dwdot[HCOOH]/dT

  // reaction 166 (third-body): HCOOH + M <=> CO2 + H2 + M
  alpha = tb2;
  phi_f = sc[25];
  k_f = 15000000000.0 * exp(-(28683.5134094297) * invT);
  dlnkfdT = (28683.5134094297) * invT2;
  phi_r = sc[1] * sc[22];
  Kc = refC * (kc_fast ? (ge[1] * inv_ge[25] * ge[22])
                       : exp(-g_RT[1] - g_RT[22] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[25]) + (h_RT[1] + h_RT[22]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[1] += q;  // H2
  wdot[22] += q; // CO2
  wdot[25] -= q; // HCOOH
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = -k_r * sc[22];
    J[41] += dqdci; // dwdot[H2]/d[H2]
    J[62] += dqdci; // dwdot[CO2]/d[H2]
    J[65] -= dqdci; // dwdot[HCOOH]/d[H2]
    dqdci = -k_r * sc[1];
    J[881] += dqdci; // dwdot[H2]/d[CO2]
    J[902] += dqdci; // dwdot[CO2]/d[CO2]
    J[905] -= dqdci; // dwdot[HCOOH]/d[CO2]
    dqdci = +k_f;
    J[1001] += dqdci; // dwdot[H2]/d[HCOOH]
    J[1022] += dqdci; // dwdot[CO2]/d[HCOOH]
    J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = q_nocor - k_r * sc[22];
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    dqdc[17] = q_nocor;
    dqdc[18] = q_nocor;
    dqdc[19] = q_nocor;
    dqdc[20] = q_nocor;
    dqdc[21] = q_nocor;
    dqdc[22] = q_nocor - k_r * sc[1];
    dqdc[23] = q_nocor;
    dqdc[24] = q_nocor;
    dqdc[25] = q_nocor + k_f;
    dqdc[26] = q_nocor;
    dqdc[27] = q_nocor;
    dqdc[28] = q_nocor;
    dqdc[29] = q_nocor;
    dqdc[30] = q_nocor;
    dqdc[31] = q_nocor;
    dqdc[32] = q_nocor;
    dqdc[33] = q_nocor;
    dqdc[34] = q_nocor;
    dqdc[35] = q_nocor;
    dqdc[36] = q_nocor;
    dqdc[37] = q_nocor;
    dqdc[38] = q_nocor;
    for (int k = 0; k < 39; k++) {
      J[40 * k + 1] += dqdc[k];
      J[40 * k + 22] += dqdc[k];
      J[40 * k + 25] -= dqdc[k];
    }
  }
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT
  J[1585] -= dqdT; // dwdot[HCOOH]/dT

  // reaction 169 (third-body): HCOOH + OH <=> CO + H2O + OH
  phi_f = sc[7] * sc[25];
  k_f = 18.5 * exp(1.51 * logT - (-484.097191225813) * invT);
  dlnkfdT = 1.51 * invT + (-484.097191225813) * invT2;
  phi_r = sc[7] * sc[8] * sc[11];
  Kc = refC * (kc_fast ? (ge[11] * inv_ge[25] * ge[8])
                       : exp(-g_RT[8] - g_RT[11] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[7] + h_RT[25]) + (h_RT[7] + h_RT[8] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[8] += q;  // H2O
  wdot[11] += q; // CO
  wdot[25] -= q; // HCOOH
  dqdci = +k_f * sc[25] - k_r * sc[8] * sc[11];
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[305] -= dqdci; // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[7] * sc[11];
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[331] += dqdci; // dwdot[CO]/d[H2O]
  J[345] -= dqdci; // dwdot[HCOOH]/d[H2O]
  dqdci = -k_r * sc[7] * sc[8];
  J[448] += dqdci; // dwdot[H2O]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[465] -= dqdci; // dwdot[HCOOH]/d[CO]
  dqdci = +k_f * sc[7];
  J[1008] += dqdci; // dwdot[H2O]/d[HCOOH]
  J[1011] += dqdci; // dwdot[CO]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1568] += dqdT;  // dwdot[H2O]/dT
  J[1571] += dqdT;  // dwdot[CO]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 170 (third-body): HCOOH + H <=> CO2 + H2 + H
  phi_f = sc[0] * sc[25];
  k_f = 4.24 * exp(2.1 * logT - (2449.67268907199) * invT);
  dlnkfdT = 2.1 * invT + (2449.67268907199) * invT2;
  phi_r = sc[0] * sc[1] * sc[22];
  Kc = refC * (kc_fast ? (ge[1] * inv_ge[25] * ge[22])
                       : exp(-g_RT[1] - g_RT[22] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[0] + h_RT[25]) + (h_RT[0] + h_RT[1] + h_RT[22]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[1] += q;  // H2
  wdot[22] += q; // CO2
  wdot[25] -= q; // HCOOH
  dqdci = +k_f * sc[25] - k_r * sc[1] * sc[22];
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[22] += dqdci; // dwdot[CO2]/d[H]
  J[25] -= dqdci; // dwdot[HCOOH]/d[H]
  dqdci = -k_r * sc[0] * sc[22];
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[62] += dqdci; // dwdot[CO2]/d[H2]
  J[65] -= dqdci; // dwdot[HCOOH]/d[H2]
  dqdci = -k_r * sc[0] * sc[1];
  J[881] += dqdci; // dwdot[H2]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[905] -= dqdci; // dwdot[HCOOH]/d[CO2]
  dqdci = +k_f * sc[0];
  J[1001] += dqdci; // dwdot[H2]/d[HCOOH]
  J[1022] += dqdci; // dwdot[CO2]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1561] += dqdT;  // dwdot[H2]/dT
  J[1582] += dqdT;  // dwdot[CO2]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 0 (elementary): H + O2 <=> O + OH
  phi_f = sc[0] * sc[19];
  k_f = 3547000000.0 * exp(-0.406 * logT - (8352.94103654601) * invT);
  dlnkfdT = -0.406 * invT + (8352.94103654601) * invT2;
  phi_r = sc[5] * sc[7];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[19] * inv_ge[0] * ge[5])
             : exp(g_RT[0] - g_RT[5] - g_RT[7] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[19]) + (h_RT[5] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[5] += q;  // O
  wdot[7] += q;  // OH
  wdot[19] -= q; // O2
  dqdci = +k_f * sc[19];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[5] += dqdci;  // dwdot[O]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[19] -= dqdci; // dwdot[O2]/d[H]
  dqdci = -k_r * sc[7];
  J[200] -= dqdci; // dwdot[H]/d[O]
  J[205] += dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[219] -= dqdci; // dwdot[O2]/d[O]
  dqdci = -k_r * sc[5];
  J[280] -= dqdci; // dwdot[H]/d[OH]
  J[285] += dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[299] -= dqdci; // dwdot[O2]/d[OH]
  dqdci = +k_f * sc[0];
  J[760] -= dqdci; // dwdot[H]/d[O2]
  J[765] += dqdci; // dwdot[O]/d[O2]
  J[767] += dqdci; // dwdot[OH]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1565] += dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 1 (elementary): H2 + O <=> H + OH
  phi_f = sc[1] * sc[5];
  k_f = 0.0508 * exp(2.67 * logT - (3165.25086570724) * invT);
  dlnkfdT = 2.67 * invT + (3165.25086570724) * invT2;
  phi_r = sc[0] * sc[7];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[7] * inv_ge[5] * ge[0])
             : exp(-g_RT[0] + g_RT[1] + g_RT[5] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[5]) + (h_RT[0] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[5] -= q; // O
  wdot[7] += q; // OH
  dqdci = -k_r * sc[7];
  J[0] += dqdci; // dwdot[H]/d[H]
  J[1] -= dqdci; // dwdot[H2]/d[H]
  J[5] -= dqdci; // dwdot[O]/d[H]
  J[7] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[5];
  J[40] += dqdci; // dwdot[H]/d[H2]
  J[41] -= dqdci; // dwdot[H2]/d[H2]
  J[45] -= dqdci; // dwdot[O]/d[H2]
  J[47] += dqdci; // dwdot[OH]/d[H2]
  dqdci = +k_f * sc[1];
  J[200] += dqdci; // dwdot[H]/d[O]
  J[201] -= dqdci; // dwdot[H2]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[0];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[281] -= dqdci; // dwdot[H2]/d[OH]
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1561] -= dqdT; // dwdot[H2]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT

  // reaction 2 (elementary): H2 + OH <=> H + H2O
  phi_f = sc[1] * sc[7];
  k_f = 216.0 * exp(1.51 * logT - (1726.04299990077) * invT);
  dlnkfdT = 1.51 * invT + (1726.04299990077) * invT2;
  phi_r = sc[0] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[1] * inv_ge[7] * ge[0] * ge[8])
             : exp(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[7]) + (h_RT[0] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[7] -= q; // OH
  wdot[8] += q; // H2O
  dqdci = -k_r * sc[8];
  J[0] += dqdci; // dwdot[H]/d[H]
  J[1] -= dqdci; // dwdot[H2]/d[H]
  J[7] -= dqdci; // dwdot[OH]/d[H]
  J[8] += dqdci; // dwdot[H2O]/d[H]
  dqdci = +k_f * sc[7];
  J[40] += dqdci; // dwdot[H]/d[H2]
  J[41] -= dqdci; // dwdot[H2]/d[H2]
  J[47] -= dqdci; // dwdot[OH]/d[H2]
  J[48] += dqdci; // dwdot[H2O]/d[H2]
  dqdci = +k_f * sc[1];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[281] -= dqdci; // dwdot[H2]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[0];
  J[320] += dqdci; // dwdot[H]/d[H2O]
  J[321] -= dqdci; // dwdot[H2]/d[H2O]
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1561] -= dqdT; // dwdot[H2]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT

  // reaction 3 (elementary): H2O + O <=> 2 OH
  phi_f = sc[5] * sc[8];
  k_f = 2.97 * exp(2.02 * logT - (6743.14174888346) * invT);
  dlnkfdT = 2.02 * invT + (6743.14174888346) * invT2;
  phi_r = (sc[7] * sc[7]);
  Kc =
    (kc_fast ? (ge[7] * ge[7] * inv_ge[5] * inv_ge[8])
             : exp(g_RT[5] - 2.000000 * g_RT[7] + g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[8]) + (2.000000 * h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;     // O
  wdot[7] += 2 * q; // OH
  wdot[8] -= q;     // H2O
  dqdci = +k_f * sc[8];
  J[205] -= dqdci;     // dwdot[O]/d[O]
  J[207] += 2 * dqdci; // dwdot[OH]/d[O]
  J[208] -= dqdci;     // dwdot[H2O]/d[O]
  dqdci = -k_r * 2.000000 * sc[7];
  J[285] -= dqdci;     // dwdot[O]/d[OH]
  J[287] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[288] -= dqdci;     // dwdot[H2O]/d[OH]
  dqdci = +k_f * sc[5];
  J[325] -= dqdci;     // dwdot[O]/d[H2O]
  J[327] += 2 * dqdci; // dwdot[OH]/d[H2O]
  J[328] -= dqdci;     // dwdot[H2O]/d[H2O]
  J[1565] -= dqdT;     // dwdot[O]/dT
  J[1567] += 2 * dqdT; // dwdot[OH]/dT
  J[1568] -= dqdT;     // dwdot[H2O]/dT

  // reaction 9 (elementary): H + HO2 <=> H2 + O2
  phi_f = sc[0] * sc[20];
  k_f = 16600000.0 * exp(-(414.149676069484) * invT);
  dlnkfdT = (414.149676069484) * invT2;
  phi_r = sc[1] * sc[19];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[20] * ge[19] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[19] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[20]) + (h_RT[1] + h_RT[19]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[19] += q; // O2
  wdot[20] -= q; // HO2
  dqdci = +k_f * sc[20];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[19] += dqdci; // dwdot[O2]/d[H]
  J[20] -= dqdci; // dwdot[HO2]/d[H]
  dqdci = -k_r * sc[19];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[59] += dqdci; // dwdot[O2]/d[H2]
  J[60] -= dqdci; // dwdot[HO2]/d[H2]
  dqdci = -k_r * sc[1];
  J[760] -= dqdci; // dwdot[H]/d[O2]
  J[761] += dqdci; // dwdot[H2]/d[O2]
  J[779] += dqdci; // dwdot[O2]/d[O2]
  J[780] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[0];
  J[800] -= dqdci; // dwdot[H]/d[HO2]
  J[801] += dqdci; // dwdot[H2]/d[HO2]
  J[819] += dqdci; // dwdot[O2]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1579] += dqdT; // dwdot[O2]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT

  // reaction 10 (elementary): H + HO2 <=> 2 OH
  phi_f = sc[0] * sc[20];
  k_f = 70790000.0 * exp(-(148.449762382136) * invT);
  dlnkfdT = (148.449762382136) * invT2;
  phi_r = (sc[7] * sc[7]);
  Kc =
    (kc_fast ? (ge[7] * inv_ge[20] * ge[7] * inv_ge[0])
             : exp(g_RT[0] - 2.000000 * g_RT[7] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[20]) + (2.000000 * h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;     // H
  wdot[7] += 2 * q; // OH
  wdot[20] -= q;    // HO2
  dqdci = +k_f * sc[20];
  J[0] -= dqdci;     // dwdot[H]/d[H]
  J[7] += 2 * dqdci; // dwdot[OH]/d[H]
  J[20] -= dqdci;    // dwdot[HO2]/d[H]
  dqdci = -k_r * 2.000000 * sc[7];
  J[280] -= dqdci;     // dwdot[H]/d[OH]
  J[287] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[300] -= dqdci;     // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[0];
  J[800] -= dqdci;     // dwdot[H]/d[HO2]
  J[807] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[820] -= dqdci;     // dwdot[HO2]/d[HO2]
  J[1560] -= dqdT;     // dwdot[H]/dT
  J[1567] += 2 * dqdT; // dwdot[OH]/dT
  J[1580] -= dqdT;     // dwdot[HO2]/dT

  // reaction 11 (elementary): HO2 + O <=> O2 + OH
  phi_f = sc[5] * sc[20];
  k_f = 32500000.0;
  dlnkfdT = 0.0;
  phi_r = sc[7] * sc[19];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[20] * ge[19] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[19] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[20]) + (h_RT[7] + h_RT[19]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[19] += q; // O2
  wdot[20] -= q; // HO2
  dqdci = +k_f * sc[20];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[219] += dqdci; // dwdot[O2]/d[O]
  J[220] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[19];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[299] += dqdci; // dwdot[O2]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[7];
  J[765] -= dqdci; // dwdot[O]/d[O2]
  J[767] += dqdci; // dwdot[OH]/d[O2]
  J[779] += dqdci; // dwdot[O2]/d[O2]
  J[780] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[5];
  J[805] -= dqdci; // dwdot[O]/d[HO2]
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[819] += dqdci; // dwdot[O2]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1579] += dqdT; // dwdot[O2]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT

  // reaction 12 (elementary): HO2 + OH <=> H2O + O2
  phi_f = sc[7] * sc[20];
  k_f = 28900000.0 * exp(-(-250.100108148887) * invT);
  dlnkfdT = (-250.100108148887) * invT2;
  phi_r = sc[8] * sc[19];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[19] * inv_ge[20] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[19] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[20]) + (h_RT[8] + h_RT[19]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[19] += q; // O2
  wdot[20] -= q; // HO2
  dqdci = +k_f * sc[20];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[299] += dqdci; // dwdot[O2]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[19];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[339] += dqdci; // dwdot[O2]/d[H2O]
  J[340] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = -k_r * sc[8];
  J[767] -= dqdci; // dwdot[OH]/d[O2]
  J[768] += dqdci; // dwdot[H2O]/d[O2]
  J[779] += dqdci; // dwdot[O2]/d[O2]
  J[780] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[7];
  J[807] -= dqdci; // dwdot[OH]/d[HO2]
  J[808] += dqdci; // dwdot[H2O]/d[HO2]
  J[819] += dqdci; // dwdot[O2]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1579] += dqdT; // dwdot[O2]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT

  // reaction 13 (elementary): 2 HO2 <=> H2O2 + O2
  phi_f = (sc[20] * sc[20]);
  k_f = 420000000.0 * exp(-(6029.57645038221) * invT);
  dlnkfdT = (6029.57645038221) * invT2;
  phi_r = sc[19] * sc[21];
  Kc =
    (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[20] * ge[21])
             : exp(-g_RT[19] + 2.000000 * g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[20]) + (h_RT[19] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] += q;     // O2
  wdot[20] -= 2 * q; // HO2
  wdot[21] += q;     // H2O2
  dqdci = -k_r * sc[21];
  J[779] += dqdci;      // dwdot[O2]/d[O2]
  J[780] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[781] += dqdci;      // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[20];
  J[819] += dqdci;      // dwdot[O2]/d[HO2]
  J[820] += -2 * dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci;      // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[19];
  J[859] += dqdci;      // dwdot[O2]/d[H2O2]
  J[860] += -2 * dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci;      // dwdot[H2O2]/d[H2O2]
  J[1579] += dqdT;      // dwdot[O2]/dT
  J[1580] += -2 * dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT;      // dwdot[H2O2]/dT

  // reaction 14 (elementary): 2 HO2 <=> H2O2 + O2
  phi_f = (sc[20] * sc[20]);
  k_f = 130000.0 * exp(-(-819.895585929539) * invT);
  dlnkfdT = (-819.895585929539) * invT2;
  phi_r = sc[19] * sc[21];
  Kc =
    (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[20] * ge[21])
             : exp(-g_RT[19] + 2.000000 * g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[20]) + (h_RT[19] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] += q;     // O2
  wdot[20] -= 2 * q; // HO2
  wdot[21] += q;     // H2O2
  dqdci = -k_r * sc[21];
  J[779] += dqdci;      // dwdot[O2]/d[O2]
  J[780] += -2 * dqdci; // dwdot[HO2]/d[O2]
  J[781] += dqdci;      // dwdot[H2O2]/d[O2]
  dqdci = +k_f * 2.000000 * sc[20];
  J[819] += dqdci;      // dwdot[O2]/d[HO2]
  J[820] += -2 * dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci;      // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[19];
  J[859] += dqdci;      // dwdot[O2]/d[H2O2]
  J[860] += -2 * dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci;      // dwdot[H2O2]/d[H2O2]
  J[1579] += dqdT;      // dwdot[O2]/dT
  J[1580] += -2 * dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT;      // dwdot[H2O2]/dT

  // reaction 16 (elementary): H + H2O2 <=> H2O + OH
  phi_f = sc[0] * sc[21];
  k_f = 24100000.0 * exp(-(1997.7815479901) * invT);
  dlnkfdT = (1997.7815479901) * invT2;
  phi_r = sc[7] * sc[8];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[21] * inv_ge[0] * ge[8])
             : exp(g_RT[0] - g_RT[7] - g_RT[8] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[21]) + (h_RT[7] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[7] += q;  // OH
  wdot[8] += q;  // H2O
  wdot[21] -= q; // H2O2
  dqdci = +k_f * sc[21];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[8] += dqdci;  // dwdot[H2O]/d[H]
  J[21] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[8];
  J[280] -= dqdci; // dwdot[H]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[301] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[7];
  J[320] -= dqdci; // dwdot[H]/d[H2O]
  J[327] += dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[341] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = +k_f * sc[0];
  J[840] -= dqdci; // dwdot[H]/d[H2O2]
  J[847] += dqdci; // dwdot[OH]/d[H2O2]
  J[848] += dqdci; // dwdot[H2O]/d[H2O2]
  J[861] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1581] -= dqdT; // dwdot[H2O2]/dT

  // reaction 17 (elementary): H + H2O2 <=> H2 + HO2
  phi_f = sc[0] * sc[21];
  k_f = 48200000.0 * exp(-(4000.59529131519) * invT);
  dlnkfdT = (4000.59529131519) * invT2;
  phi_r = sc[1] * sc[20];
  Kc =
    (kc_fast ? (ge[1] * ge[20] * inv_ge[21] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[20] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[21]) + (h_RT[1] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[20] += q; // HO2
  wdot[21] -= q; // H2O2
  dqdci = +k_f * sc[21];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[20] += dqdci; // dwdot[HO2]/d[H]
  J[21] -= dqdci; // dwdot[H2O2]/d[H]
  dqdci = -k_r * sc[20];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[60] += dqdci; // dwdot[HO2]/d[H2]
  J[61] -= dqdci; // dwdot[H2O2]/d[H2]
  dqdci = -k_r * sc[1];
  J[800] -= dqdci; // dwdot[H]/d[HO2]
  J[801] += dqdci; // dwdot[H2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[821] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[0];
  J[840] -= dqdci; // dwdot[H]/d[H2O2]
  J[841] += dqdci; // dwdot[H2]/d[H2O2]
  J[860] += dqdci; // dwdot[HO2]/d[H2O2]
  J[861] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT
  J[1581] -= dqdT; // dwdot[H2O2]/dT

  // reaction 18 (elementary): H2O2 + O <=> HO2 + OH
  phi_f = sc[5] * sc[21];
  k_f = 9.55 * (T * T) * exp(-(1997.7815479901) * invT);
  dlnkfdT = 2 * invT + (1997.7815479901) * invT2;
  phi_r = sc[7] * sc[20];
  Kc =
    (kc_fast ? (ge[7] * ge[20] * inv_ge[21] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[20] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[21]) + (h_RT[7] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[20] += q; // HO2
  wdot[21] -= q; // H2O2
  dqdci = +k_f * sc[21];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[220] += dqdci; // dwdot[HO2]/d[O]
  J[221] -= dqdci; // dwdot[H2O2]/d[O]
  dqdci = -k_r * sc[20];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[300] += dqdci; // dwdot[HO2]/d[OH]
  J[301] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[7];
  J[805] -= dqdci; // dwdot[O]/d[HO2]
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[821] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[5];
  J[845] -= dqdci; // dwdot[O]/d[H2O2]
  J[847] += dqdci; // dwdot[OH]/d[H2O2]
  J[860] += dqdci; // dwdot[HO2]/d[H2O2]
  J[861] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT
  J[1581] -= dqdT; // dwdot[H2O2]/dT

  // reaction 19 (elementary): H2O2 + OH <=> H2O + HO2
  phi_f = sc[7] * sc[21];
  k_f = 1000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[8] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[21] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[20] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[21]) + (h_RT[8] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[20] += q; // HO2
  wdot[21] -= q; // H2O2
  dqdci = +k_f * sc[21];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[300] += dqdci; // dwdot[HO2]/d[OH]
  J[301] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[20];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[340] += dqdci; // dwdot[HO2]/d[H2O]
  J[341] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[8];
  J[807] -= dqdci; // dwdot[OH]/d[HO2]
  J[808] += dqdci; // dwdot[H2O]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[821] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[7];
  J[847] -= dqdci; // dwdot[OH]/d[H2O2]
  J[848] += dqdci; // dwdot[H2O]/d[H2O2]
  J[860] += dqdci; // dwdot[HO2]/d[H2O2]
  J[861] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT
  J[1581] -= dqdT; // dwdot[H2O2]/dT

  // reaction 20 (elementary): H2O2 + OH <=> H2O + HO2
  phi_f = sc[7] * sc[21];
  k_f = 580000000.0 * exp(-(4809.26908164771) * invT);
  dlnkfdT = (4809.26908164771) * invT2;
  phi_r = sc[8] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[20] * inv_ge[21] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[20] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[21]) + (h_RT[8] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[20] += q; // HO2
  wdot[21] -= q; // H2O2
  dqdci = +k_f * sc[21];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[300] += dqdci; // dwdot[HO2]/d[OH]
  J[301] -= dqdci; // dwdot[H2O2]/d[OH]
  dqdci = -k_r * sc[20];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[340] += dqdci; // dwdot[HO2]/d[H2O]
  J[341] -= dqdci; // dwdot[H2O2]/d[H2O]
  dqdci = -k_r * sc[8];
  J[807] -= dqdci; // dwdot[OH]/d[HO2]
  J[808] += dqdci; // dwdot[H2O]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[821] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[7];
  J[847] -= dqdci; // dwdot[OH]/d[H2O2]
  J[848] += dqdci; // dwdot[H2O]/d[H2O2]
  J[860] += dqdci; // dwdot[HO2]/d[H2O2]
  J[861] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT
  J[1581] -= dqdT; // dwdot[H2O2]/dT

  // reaction 22 (elementary): CO + O2 <=> CO2 + O
  phi_f = sc[11] * sc[19];
  k_f = 2530000.0 * exp(-(24003.5717478911) * invT);
  dlnkfdT = (24003.5717478911) * invT2;
  phi_r = sc[5] * sc[22];
  Kc =
    (kc_fast ? (inv_ge[19] * inv_ge[11] * ge[22] * ge[5])
             : exp(-g_RT[5] + g_RT[11] + g_RT[19] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[11] + h_RT[19]) + (h_RT[5] + h_RT[22]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] += q;  // O
  wdot[11] -= q; // CO
  wdot[19] -= q; // O2
  wdot[22] += q; // CO2
  dqdci = -k_r * sc[22];
  J[205] += dqdci; // dwdot[O]/d[O]
  J[211] -= dqdci; // dwdot[CO]/d[O]
  J[219] -= dqdci; // dwdot[O2]/d[O]
  J[222] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[19];
  J[445] += dqdci; // dwdot[O]/d[CO]
  J[451] -= dqdci; // dwdot[CO]/d[CO]
  J[459] -= dqdci; // dwdot[O2]/d[CO]
  J[462] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = +k_f * sc[11];
  J[765] += dqdci; // dwdot[O]/d[O2]
  J[771] -= dqdci; // dwdot[CO]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[782] += dqdci; // dwdot[CO2]/d[O2]
  dqdci = -k_r * sc[5];
  J[885] += dqdci; // dwdot[O]/d[CO2]
  J[891] -= dqdci; // dwdot[CO]/d[CO2]
  J[899] -= dqdci; // dwdot[O2]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[1565] += dqdT; // dwdot[O]/dT
  J[1571] -= dqdT; // dwdot[CO]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 23 (elementary): CO + HO2 <=> CO2 + OH
  phi_f = sc[11] * sc[20];
  k_f = 30100000.0 * exp(-(11574.0492704716) * invT);
  dlnkfdT = (11574.0492704716) * invT2;
  phi_r = sc[7] * sc[22];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[20] * inv_ge[11] * ge[22])
             : exp(-g_RT[7] + g_RT[11] + g_RT[20] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[11] + h_RT[20]) + (h_RT[7] + h_RT[22]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;  // OH
  wdot[11] -= q; // CO
  wdot[20] -= q; // HO2
  wdot[22] += q; // CO2
  dqdci = -k_r * sc[22];
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[291] -= dqdci; // dwdot[CO]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  J[302] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[20];
  J[447] += dqdci; // dwdot[OH]/d[CO]
  J[451] -= dqdci; // dwdot[CO]/d[CO]
  J[460] -= dqdci; // dwdot[HO2]/d[CO]
  J[462] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = +k_f * sc[11];
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[811] -= dqdci; // dwdot[CO]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[822] += dqdci; // dwdot[CO2]/d[HO2]
  dqdci = -k_r * sc[7];
  J[887] += dqdci; // dwdot[OH]/d[CO2]
  J[891] -= dqdci; // dwdot[CO]/d[CO2]
  J[900] -= dqdci; // dwdot[HO2]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1571] -= dqdT; // dwdot[CO]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 24 (elementary): CO + OH <=> CO2 + H
  phi_f = sc[7] * sc[11];
  k_f = 0.2229 * exp(1.89 * logT - (-583.08047346502) * invT);
  dlnkfdT = 1.89 * invT + (-583.08047346502) * invT2;
  phi_r = sc[0] * sc[22];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[11] * ge[22] * ge[0])
             : exp(-g_RT[0] + g_RT[7] + g_RT[11] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[11]) + (h_RT[0] + h_RT[22]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[7] -= q;  // OH
  wdot[11] -= q; // CO
  wdot[22] += q; // CO2
  dqdci = -k_r * sc[22];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[7] -= dqdci;  // dwdot[OH]/d[H]
  J[11] -= dqdci; // dwdot[CO]/d[H]
  J[22] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[11];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[291] -= dqdci; // dwdot[CO]/d[OH]
  J[302] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[7];
  J[440] += dqdci; // dwdot[H]/d[CO]
  J[447] -= dqdci; // dwdot[OH]/d[CO]
  J[451] -= dqdci; // dwdot[CO]/d[CO]
  J[462] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[0];
  J[880] += dqdci; // dwdot[H]/d[CO2]
  J[887] -= dqdci; // dwdot[OH]/d[CO2]
  J[891] -= dqdci; // dwdot[CO]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1571] -= dqdT; // dwdot[CO]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 26 (elementary): HCO + O2 <=> CO + HO2
  phi_f = sc[13] * sc[19];
  k_f = 7580000.0 * exp(-(206.320008734494) * invT);
  dlnkfdT = (206.320008734494) * invT2;
  phi_r = sc[11] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[13] * ge[11])
             : exp(-g_RT[11] + g_RT[13] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[13] + h_RT[19]) + (h_RT[11] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[453] -= dqdci; // dwdot[HCO]/d[CO]
  J[459] -= dqdci; // dwdot[O2]/d[CO]
  J[460] += dqdci; // dwdot[HO2]/d[CO]
  dqdci = +k_f * sc[19];
  J[531] += dqdci; // dwdot[CO]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[539] -= dqdci; // dwdot[O2]/d[HCO]
  J[540] += dqdci; // dwdot[HO2]/d[HCO]
  dqdci = +k_f * sc[13];
  J[771] += dqdci; // dwdot[CO]/d[O2]
  J[773] -= dqdci; // dwdot[HCO]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[11];
  J[811] += dqdci; // dwdot[CO]/d[HO2]
  J[813] -= dqdci; // dwdot[HCO]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 27 (elementary): H + HCO <=> CO + H2
  phi_f = sc[0] * sc[13];
  k_f = 72300000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * sc[11];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[13] * ge[11] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[13]) + (h_RT[1] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[11] += dqdci; // dwdot[CO]/d[H]
  J[13] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = -k_r * sc[11];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[51] += dqdci; // dwdot[CO]/d[H2]
  J[53] -= dqdci; // dwdot[HCO]/d[H2]
  dqdci = -k_r * sc[1];
  J[440] -= dqdci; // dwdot[H]/d[CO]
  J[441] += dqdci; // dwdot[H2]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[453] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[0];
  J[520] -= dqdci; // dwdot[H]/d[HCO]
  J[521] += dqdci; // dwdot[H2]/d[HCO]
  J[531] += dqdci; // dwdot[CO]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT

  // reaction 28 (elementary): HCO + O <=> CO + OH
  phi_f = sc[5] * sc[13];
  k_f = 30200000.0;
  dlnkfdT = 0.0;
  phi_r = sc[7] * sc[11];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[13] * ge[11] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[13]) + (h_RT[7] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[211] += dqdci; // dwdot[CO]/d[O]
  J[213] -= dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[11];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[293] -= dqdci; // dwdot[HCO]/d[OH]
  dqdci = -k_r * sc[7];
  J[445] -= dqdci; // dwdot[O]/d[CO]
  J[447] += dqdci; // dwdot[OH]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[453] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[5];
  J[525] -= dqdci; // dwdot[O]/d[HCO]
  J[527] += dqdci; // dwdot[OH]/d[HCO]
  J[531] += dqdci; // dwdot[CO]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT

  // reaction 29 (elementary): HCO + OH <=> CO + H2O
  phi_f = sc[7] * sc[13];
  k_f = 30200000.0;
  dlnkfdT = 0.0;
  phi_r = sc[8] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[13] * ge[11] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[13]) + (h_RT[8] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[293] -= dqdci; // dwdot[HCO]/d[OH]
  dqdci = -k_r * sc[11];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[331] += dqdci; // dwdot[CO]/d[H2O]
  J[333] -= dqdci; // dwdot[HCO]/d[H2O]
  dqdci = -k_r * sc[8];
  J[447] -= dqdci; // dwdot[OH]/d[CO]
  J[448] += dqdci; // dwdot[H2O]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[453] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[7];
  J[527] -= dqdci; // dwdot[OH]/d[HCO]
  J[528] += dqdci; // dwdot[H2O]/d[HCO]
  J[531] += dqdci; // dwdot[CO]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT

  // reaction 30 (elementary): HCO + O <=> CO2 + H
  phi_f = sc[5] * sc[13];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[22];
  Kc =
    (kc_fast ? (inv_ge[13] * ge[0] * inv_ge[5] * ge[22])
             : exp(-g_RT[0] + g_RT[5] + g_RT[13] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[13]) + (h_RT[0] + h_RT[22]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[5] -= q;  // O
  wdot[13] -= q; // HCO
  wdot[22] += q; // CO2
  dqdci = -k_r * sc[22];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[5] -= dqdci;  // dwdot[O]/d[H]
  J[13] -= dqdci; // dwdot[HCO]/d[H]
  J[22] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[13];
  J[200] += dqdci; // dwdot[H]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[213] -= dqdci; // dwdot[HCO]/d[O]
  J[222] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[5];
  J[520] += dqdci; // dwdot[H]/d[HCO]
  J[525] -= dqdci; // dwdot[O]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[542] += dqdci; // dwdot[CO2]/d[HCO]
  dqdci = -k_r * sc[0];
  J[880] += dqdci; // dwdot[H]/d[CO2]
  J[885] -= dqdci; // dwdot[O]/d[CO2]
  J[893] -= dqdci; // dwdot[HCO]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 31 (elementary): HCO + HO2 <=> CO2 + H + OH
  phi_f = sc[13] * sc[20];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[7] * sc[22];
  Kc =
    refC * (kc_fast ? (ge[7] * inv_ge[13] * inv_ge[20] * ge[0] * ge[22])
                    : exp(-g_RT[0] - g_RT[7] + g_RT[13] + g_RT[20] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[13] + h_RT[20]) + (h_RT[0] + h_RT[7] + h_RT[22]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[7] += q;  // OH
  wdot[13] -= q; // HCO
  wdot[20] -= q; // HO2
  wdot[22] += q; // CO2
  dqdci = -k_r * sc[7] * sc[22];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[13] -= dqdci; // dwdot[HCO]/d[H]
  J[20] -= dqdci; // dwdot[HO2]/d[H]
  J[22] += dqdci; // dwdot[CO2]/d[H]
  dqdci = -k_r * sc[0] * sc[22];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[293] -= dqdci; // dwdot[HCO]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  J[302] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[20];
  J[520] += dqdci; // dwdot[H]/d[HCO]
  J[527] += dqdci; // dwdot[OH]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[540] -= dqdci; // dwdot[HO2]/d[HCO]
  J[542] += dqdci; // dwdot[CO2]/d[HCO]
  dqdci = +k_f * sc[13];
  J[800] += dqdci; // dwdot[H]/d[HO2]
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[813] -= dqdci; // dwdot[HCO]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[822] += dqdci; // dwdot[CO2]/d[HO2]
  dqdci = -k_r * sc[0] * sc[7];
  J[880] += dqdci; // dwdot[H]/d[CO2]
  J[887] += dqdci; // dwdot[OH]/d[CO2]
  J[893] -= dqdci; // dwdot[HCO]/d[CO2]
  J[900] -= dqdci; // dwdot[HO2]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 32 (elementary): 2 HCO <=> 2 CO + H2
  phi_f = (sc[13] * sc[13]);
  k_f = 3000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * (sc[11] * sc[11]);
  Kc = refC * (kc_fast
                 ? (ge[1] * inv_ge[13] * inv_ge[13] * ge[11] * ge[11])
                 : exp(-g_RT[1] - 2.000000 * g_RT[11] + 2.000000 * g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[13]) + (h_RT[1] + 2.000000 * h_RT[11]) -
                    1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[1] += q;      // H2
  wdot[11] += 2 * q; // CO
  wdot[13] -= 2 * q; // HCO
  dqdci = -k_r * sc[11] * sc[11];
  J[41] += dqdci;      // dwdot[H2]/d[H2]
  J[51] += 2 * dqdci;  // dwdot[CO]/d[H2]
  J[53] += -2 * dqdci; // dwdot[HCO]/d[H2]
  dqdci = -k_r * sc[1] * 2.000000 * sc[11];
  J[441] += dqdci;      // dwdot[H2]/d[CO]
  J[451] += 2 * dqdci;  // dwdot[CO]/d[CO]
  J[453] += -2 * dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * 2.000000 * sc[13];
  J[521] += dqdci;      // dwdot[H2]/d[HCO]
  J[531] += 2 * dqdci;  // dwdot[CO]/d[HCO]
  J[533] += -2 * dqdci; // dwdot[HCO]/d[HCO]
  J[1561] += dqdT;      // dwdot[H2]/dT
  J[1571] += 2 * dqdT;  // dwdot[CO]/dT
  J[1573] += -2 * dqdT; // dwdot[HCO]/dT

  // reaction 33 (elementary): CH3 + HCO <=> CH4 + CO
  phi_f = sc[4] * sc[13];
  k_f = 26500000.0;
  dlnkfdT = 0.0;
  phi_r = sc[6] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[13] * ge[6] * inv_ge[4] * ge[11])
             : exp(g_RT[4] - g_RT[6] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[13]) + (h_RT[6] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[171] += dqdci; // dwdot[CO]/d[CH3]
  J[173] -= dqdci; // dwdot[HCO]/d[CH3]
  dqdci = -k_r * sc[11];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[251] += dqdci; // dwdot[CO]/d[CH4]
  J[253] -= dqdci; // dwdot[HCO]/d[CH4]
  dqdci = -k_r * sc[6];
  J[444] -= dqdci; // dwdot[CH3]/d[CO]
  J[446] += dqdci; // dwdot[CH4]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[453] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[4];
  J[524] -= dqdci; // dwdot[CH3]/d[HCO]
  J[526] += dqdci; // dwdot[CH4]/d[HCO]
  J[531] += dqdci; // dwdot[CO]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT

  // reaction 34 (elementary): 2 HCO <=> CH2O + CO
  phi_f = (sc[13] * sc[13]);
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[11] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[13] * inv_ge[13] * ge[11] * ge[15])
             : exp(-g_RT[11] + 2.000000 * g_RT[13] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[13]) + (h_RT[11] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[11] += q;     // CO
  wdot[13] -= 2 * q; // HCO
  wdot[15] += q;     // CH2O
  dqdci = -k_r * sc[15];
  J[451] += dqdci;      // dwdot[CO]/d[CO]
  J[453] += -2 * dqdci; // dwdot[HCO]/d[CO]
  J[455] += dqdci;      // dwdot[CH2O]/d[CO]
  dqdci = +k_f * 2.000000 * sc[13];
  J[531] += dqdci;      // dwdot[CO]/d[HCO]
  J[533] += -2 * dqdci; // dwdot[HCO]/d[HCO]
  J[535] += dqdci;      // dwdot[CH2O]/d[HCO]
  dqdci = -k_r * sc[11];
  J[611] += dqdci;      // dwdot[CO]/d[CH2O]
  J[613] += -2 * dqdci; // dwdot[HCO]/d[CH2O]
  J[615] += dqdci;      // dwdot[CH2O]/d[CH2O]
  J[1571] += dqdT;      // dwdot[CO]/dT
  J[1573] += -2 * dqdT; // dwdot[HCO]/dT
  J[1575] += dqdT;      // dwdot[CH2O]/dT

  // reaction 37 (elementary): CH2O + H <=> H2 + HCO
  phi_f = sc[0] * sc[15];
  k_f = 57.4 * exp(1.9 * logT - (1383.14920977471) * invT);
  dlnkfdT = 1.9 * invT + (1383.14920977471) * invT2;
  phi_r = sc[1] * sc[13];
  Kc =
    (kc_fast ? (ge[1] * ge[13] * inv_ge[15] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[13] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[15]) + (h_RT[1] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  dqdci = +k_f * sc[15];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[13] += dqdci; // dwdot[HCO]/d[H]
  J[15] -= dqdci; // dwdot[CH2O]/d[H]
  dqdci = -k_r * sc[13];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[53] += dqdci; // dwdot[HCO]/d[H2]
  J[55] -= dqdci; // dwdot[CH2O]/d[H2]
  dqdci = -k_r * sc[1];
  J[520] -= dqdci; // dwdot[H]/d[HCO]
  J[521] += dqdci; // dwdot[H2]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[0];
  J[600] -= dqdci; // dwdot[H]/d[CH2O]
  J[601] += dqdci; // dwdot[H2]/d[CH2O]
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT

  // reaction 38 (elementary): CH2O + O <=> HCO + OH
  phi_f = sc[5] * sc[15];
  k_f = 18100000.0 * exp(-(1549.9161631762) * invT);
  dlnkfdT = (1549.9161631762) * invT2;
  phi_r = sc[7] * sc[13];
  Kc =
    (kc_fast ? (ge[7] * ge[13] * inv_ge[15] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[13] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[15]) + (h_RT[7] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  dqdci = +k_f * sc[15];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[213] += dqdci; // dwdot[HCO]/d[O]
  J[215] -= dqdci; // dwdot[CH2O]/d[O]
  dqdci = -k_r * sc[13];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[293] += dqdci; // dwdot[HCO]/d[OH]
  J[295] -= dqdci; // dwdot[CH2O]/d[OH]
  dqdci = -k_r * sc[7];
  J[525] -= dqdci; // dwdot[O]/d[HCO]
  J[527] += dqdci; // dwdot[OH]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[5];
  J[605] -= dqdci; // dwdot[O]/d[CH2O]
  J[607] += dqdci; // dwdot[OH]/d[CH2O]
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT

  // reaction 39 (elementary): CH2O + OH <=> H2O + HCO
  phi_f = sc[7] * sc[15];
  k_f = 3430.0 * exp(1.18 * logT - (-224.939131473948) * invT);
  dlnkfdT = 1.18 * invT + (-224.939131473948) * invT2;
  phi_r = sc[8] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[13] * inv_ge[15] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[13] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[15]) + (h_RT[8] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  dqdci = +k_f * sc[15];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[293] += dqdci; // dwdot[HCO]/d[OH]
  J[295] -= dqdci; // dwdot[CH2O]/d[OH]
  dqdci = -k_r * sc[13];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[333] += dqdci; // dwdot[HCO]/d[H2O]
  J[335] -= dqdci; // dwdot[CH2O]/d[H2O]
  dqdci = -k_r * sc[8];
  J[527] -= dqdci; // dwdot[OH]/d[HCO]
  J[528] += dqdci; // dwdot[H2O]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[7];
  J[607] -= dqdci; // dwdot[OH]/d[CH2O]
  J[608] += dqdci; // dwdot[H2O]/d[CH2O]
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT

  // reaction 40 (elementary): CH2O + O2 <=> HCO + HO2
  phi_f = sc[15] * sc[19];
  k_f = 1.23 * (T * T * T) * exp(-(26167.4157419358) * invT);
  dlnkfdT = 3 * invT + (26167.4157419358) * invT2;
  phi_r = sc[13] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * ge[13] * inv_ge[15])
             : exp(-g_RT[13] + g_RT[15] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[15] + h_RT[19]) + (h_RT[13] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[539] -= dqdci; // dwdot[O2]/d[HCO]
  J[540] += dqdci; // dwdot[HO2]/d[HCO]
  dqdci = +k_f * sc[19];
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  J[620] += dqdci; // dwdot[HO2]/d[CH2O]
  dqdci = +k_f * sc[15];
  J[773] += dqdci; // dwdot[HCO]/d[O2]
  J[775] -= dqdci; // dwdot[CH2O]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[13];
  J[813] += dqdci; // dwdot[HCO]/d[HO2]
  J[815] -= dqdci; // dwdot[CH2O]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 41 (elementary): CH2O + HO2 <=> H2O2 + HCO
  phi_f = sc[15] * sc[20];
  k_f = 0.0411 * exp(2.5 * logT - (5137.8714370224) * invT);
  dlnkfdT = 2.5 * invT + (5137.8714370224) * invT2;
  phi_r = sc[13] * sc[21];
  Kc =
    (kc_fast ? (ge[13] * inv_ge[20] * ge[21] * inv_ge[15])
             : exp(-g_RT[13] + g_RT[15] + g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[15] + h_RT[20]) + (h_RT[13] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  dqdci = -k_r * sc[21];
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[540] -= dqdci; // dwdot[HO2]/d[HCO]
  J[541] += dqdci; // dwdot[H2O2]/d[HCO]
  dqdci = +k_f * sc[20];
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[620] -= dqdci; // dwdot[HO2]/d[CH2O]
  J[621] += dqdci; // dwdot[H2O2]/d[CH2O]
  dqdci = +k_f * sc[15];
  J[813] += dqdci; // dwdot[HCO]/d[HO2]
  J[815] -= dqdci; // dwdot[CH2O]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[13];
  J[853] += dqdci; // dwdot[HCO]/d[H2O2]
  J[855] -= dqdci; // dwdot[CH2O]/d[H2O2]
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT; // dwdot[H2O2]/dT

  // reaction 42 (elementary): CH2O + CH3 <=> CH4 + HCO
  phi_f = sc[4] * sc[15];
  k_f = 3.636e-12 * exp(5.42 * logT - (502.213094431768) * invT);
  dlnkfdT = 5.42 * invT + (502.213094431768) * invT2;
  phi_r = sc[6] * sc[13];
  Kc =
    (kc_fast ? (ge[13] * inv_ge[4] * inv_ge[15] * ge[6])
             : exp(g_RT[4] - g_RT[6] - g_RT[13] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[15]) + (h_RT[6] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  dqdci = +k_f * sc[15];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[173] += dqdci; // dwdot[HCO]/d[CH3]
  J[175] -= dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = -k_r * sc[13];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[253] += dqdci; // dwdot[HCO]/d[CH4]
  J[255] -= dqdci; // dwdot[CH2O]/d[CH4]
  dqdci = -k_r * sc[6];
  J[524] -= dqdci; // dwdot[CH3]/d[HCO]
  J[526] += dqdci; // dwdot[CH4]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[4];
  J[604] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[606] += dqdci; // dwdot[CH4]/d[CH2O]
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] -= dqdT; // dwdot[CH2O]/dT

  // reaction 43 (elementary): CH3 + O <=> CH2O + H
  phi_f = sc[4] * sc[5];
  k_f = 84300000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[0] * ge[15] * inv_ge[5])
             : exp(-g_RT[0] + g_RT[4] + g_RT[5] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[5]) + (h_RT[0] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[4] -= q;  // CH3
  wdot[5] -= q;  // O
  wdot[15] += q; // CH2O
  dqdci = -k_r * sc[15];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[4] -= dqdci;  // dwdot[CH3]/d[H]
  J[5] -= dqdci;  // dwdot[O]/d[H]
  J[15] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[5];
  J[160] += dqdci; // dwdot[H]/d[CH3]
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[165] -= dqdci; // dwdot[O]/d[CH3]
  J[175] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = +k_f * sc[4];
  J[200] += dqdci; // dwdot[H]/d[O]
  J[204] -= dqdci; // dwdot[CH3]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[215] += dqdci; // dwdot[CH2O]/d[O]
  dqdci = -k_r * sc[0];
  J[600] += dqdci; // dwdot[H]/d[CH2O]
  J[604] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[605] -= dqdci; // dwdot[O]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT

  // reaction 44 (elementary): CH3 + O2 <=> CH3O + O
  phi_f = sc[4] * sc[19];
  k_f = 1990000000000.0 * exp(-1.57 * logT - (14709.1069641689) * invT);
  dlnkfdT = -1.57 * invT + (14709.1069641689) * invT2;
  phi_r = sc[5] * sc[18];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[18] * inv_ge[4] * ge[5])
             : exp(g_RT[4] - g_RT[5] - g_RT[18] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[19]) + (h_RT[5] + h_RT[18]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[5] += q;  // O
  wdot[18] += q; // CH3O
  wdot[19] -= q; // O2
  dqdci = +k_f * sc[19];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[165] += dqdci; // dwdot[O]/d[CH3]
  J[178] += dqdci; // dwdot[CH3O]/d[CH3]
  J[179] -= dqdci; // dwdot[O2]/d[CH3]
  dqdci = -k_r * sc[18];
  J[204] -= dqdci; // dwdot[CH3]/d[O]
  J[205] += dqdci; // dwdot[O]/d[O]
  J[218] += dqdci; // dwdot[CH3O]/d[O]
  J[219] -= dqdci; // dwdot[O2]/d[O]
  dqdci = -k_r * sc[5];
  J[724] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[725] += dqdci; // dwdot[O]/d[CH3O]
  J[738] += dqdci; // dwdot[CH3O]/d[CH3O]
  J[739] -= dqdci; // dwdot[O2]/d[CH3O]
  dqdci = +k_f * sc[4];
  J[764] -= dqdci; // dwdot[CH3]/d[O2]
  J[765] += dqdci; // dwdot[O]/d[O2]
  J[778] += dqdci; // dwdot[CH3O]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1565] += dqdT; // dwdot[O]/dT
  J[1578] += dqdT; // dwdot[CH3O]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 45 (elementary): CH3 + O2 <=> CH2O + OH
  phi_f = sc[4] * sc[19];
  k_f = 374000.0 * exp(-(7367.13397042193) * invT);
  dlnkfdT = (7367.13397042193) * invT2;
  phi_r = sc[7] * sc[15];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[19] * inv_ge[4] * ge[15])
             : exp(g_RT[4] - g_RT[7] - g_RT[15] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[19]) + (h_RT[7] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[7] += q;  // OH
  wdot[15] += q; // CH2O
  wdot[19] -= q; // O2
  dqdci = +k_f * sc[19];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[167] += dqdci; // dwdot[OH]/d[CH3]
  J[175] += dqdci; // dwdot[CH2O]/d[CH3]
  J[179] -= dqdci; // dwdot[O2]/d[CH3]
  dqdci = -k_r * sc[15];
  J[284] -= dqdci; // dwdot[CH3]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  J[299] -= dqdci; // dwdot[O2]/d[OH]
  dqdci = -k_r * sc[7];
  J[604] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[607] += dqdci; // dwdot[OH]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  dqdci = +k_f * sc[4];
  J[764] -= dqdci; // dwdot[CH3]/d[O2]
  J[767] += dqdci; // dwdot[OH]/d[O2]
  J[775] += dqdci; // dwdot[CH2O]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 46 (elementary): CH3 + HO2 <=> CH3O + OH
  phi_f = sc[4] * sc[20];
  k_f = 24100.0 * exp(0.76 * logT - (-1169.98541538463) * invT);
  dlnkfdT = 0.76 * invT + (-1169.98541538463) * invT2;
  phi_r = sc[7] * sc[18];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[20] * ge[18] * inv_ge[4])
             : exp(g_RT[4] - g_RT[7] - g_RT[18] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[20]) + (h_RT[7] + h_RT[18]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[7] += q;  // OH
  wdot[18] += q; // CH3O
  wdot[20] -= q; // HO2
  dqdci = +k_f * sc[20];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[167] += dqdci; // dwdot[OH]/d[CH3]
  J[178] += dqdci; // dwdot[CH3O]/d[CH3]
  J[180] -= dqdci; // dwdot[HO2]/d[CH3]
  dqdci = -k_r * sc[18];
  J[284] -= dqdci; // dwdot[CH3]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[298] += dqdci; // dwdot[CH3O]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[7];
  J[724] -= dqdci; // dwdot[CH3]/d[CH3O]
  J[727] += dqdci; // dwdot[OH]/d[CH3O]
  J[738] += dqdci; // dwdot[CH3O]/d[CH3O]
  J[740] -= dqdci; // dwdot[HO2]/d[CH3O]
  dqdci = +k_f * sc[4];
  J[804] -= dqdci; // dwdot[CH3]/d[HO2]
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[818] += dqdci; // dwdot[CH3O]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1578] += dqdT; // dwdot[CH3O]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT

  // reaction 49 (elementary): CH4 + H <=> CH3 + H2
  phi_f = sc[0] * sc[6];
  k_f = 54.7 * exp(1.97 * logT - (5641.09097052116) * invT);
  dlnkfdT = 1.97 * invT + (5641.09097052116) * invT2;
  phi_r = sc[1] * sc[4];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[6] * inv_ge[0] * ge[4])
             : exp(g_RT[0] - g_RT[1] - g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[6]) + (h_RT[1] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q; // H
  wdot[1] += q; // H2
  wdot[4] += q; // CH3
  wdot[6] -= q; // CH4
  dqdci = +k_f * sc[6];
  J[0] -= dqdci; // dwdot[H]/d[H]
  J[1] += dqdci; // dwdot[H2]/d[H]
  J[4] += dqdci; // dwdot[CH3]/d[H]
  J[6] -= dqdci; // dwdot[CH4]/d[H]
  dqdci = -k_r * sc[4];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[44] += dqdci; // dwdot[CH3]/d[H2]
  J[46] -= dqdci; // dwdot[CH4]/d[H2]
  dqdci = -k_r * sc[1];
  J[160] -= dqdci; // dwdot[H]/d[CH3]
  J[161] += dqdci; // dwdot[H2]/d[CH3]
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[166] -= dqdci; // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[0];
  J[240] -= dqdci; // dwdot[H]/d[CH4]
  J[241] += dqdci; // dwdot[H2]/d[CH4]
  J[244] += dqdci; // dwdot[CH3]/d[CH4]
  J[246] -= dqdci; // dwdot[CH4]/d[CH4]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1566] -= dqdT; // dwdot[CH4]/dT

  // reaction 50 (elementary): CH4 + O <=> CH3 + OH
  phi_f = sc[5] * sc[6];
  k_f = 3150000.0 * exp(0.5 * logT - (5178.1289997023) * invT);
  dlnkfdT = 0.5 * invT + (5178.1289997023) * invT2;
  phi_r = sc[4] * sc[7];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[6] * inv_ge[5] * ge[4])
             : exp(-g_RT[4] + g_RT[5] + g_RT[6] - g_RT[7]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[6]) + (h_RT[4] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q; // CH3
  wdot[5] -= q; // O
  wdot[6] -= q; // CH4
  wdot[7] += q; // OH
  dqdci = -k_r * sc[7];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[165] -= dqdci; // dwdot[O]/d[CH3]
  J[166] -= dqdci; // dwdot[CH4]/d[CH3]
  J[167] += dqdci; // dwdot[OH]/d[CH3]
  dqdci = +k_f * sc[6];
  J[204] += dqdci; // dwdot[CH3]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[206] -= dqdci; // dwdot[CH4]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  dqdci = +k_f * sc[5];
  J[244] += dqdci; // dwdot[CH3]/d[CH4]
  J[245] -= dqdci; // dwdot[O]/d[CH4]
  J[246] -= dqdci; // dwdot[CH4]/d[CH4]
  J[247] += dqdci; // dwdot[OH]/d[CH4]
  dqdci = -k_r * sc[4];
  J[284] += dqdci; // dwdot[CH3]/d[OH]
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[286] -= dqdci; // dwdot[CH4]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1566] -= dqdT; // dwdot[CH4]/dT
  J[1567] += dqdT; // dwdot[OH]/dT

  // reaction 51 (elementary): CH4 + OH <=> CH3 + H2O
  phi_f = sc[6] * sc[7];
  k_f = 5.72 * exp(1.96 * logT - (1327.99634890324) * invT);
  dlnkfdT = 1.96 * invT + (1327.99634890324) * invT2;
  phi_r = sc[4] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[4] * ge[8] * inv_ge[6])
             : exp(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[7]) + (h_RT[4] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q; // CH3
  wdot[6] -= q; // CH4
  wdot[7] -= q; // OH
  wdot[8] += q; // H2O
  dqdci = -k_r * sc[8];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[166] -= dqdci; // dwdot[CH4]/d[CH3]
  J[167] -= dqdci; // dwdot[OH]/d[CH3]
  J[168] += dqdci; // dwdot[H2O]/d[CH3]
  dqdci = +k_f * sc[7];
  J[244] += dqdci; // dwdot[CH3]/d[CH4]
  J[246] -= dqdci; // dwdot[CH4]/d[CH4]
  J[247] -= dqdci; // dwdot[OH]/d[CH4]
  J[248] += dqdci; // dwdot[H2O]/d[CH4]
  dqdci = +k_f * sc[6];
  J[284] += dqdci; // dwdot[CH3]/d[OH]
  J[286] -= dqdci; // dwdot[CH4]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[4];
  J[324] += dqdci; // dwdot[CH3]/d[H2O]
  J[326] -= dqdci; // dwdot[CH4]/d[H2O]
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1566] -= dqdT; // dwdot[CH4]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT

  // reaction 52 (elementary): CH3 + HO2 <=> CH4 + O2
  phi_f = sc[4] * sc[20];
  k_f = 3160000.0;
  dlnkfdT = 0.0;
  phi_r = sc[6] * sc[19];
  Kc =
    (kc_fast ? (ge[19] * inv_ge[20] * inv_ge[4] * ge[6])
             : exp(g_RT[4] - g_RT[6] - g_RT[19] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[20]) + (h_RT[6] + h_RT[19]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[19] += q; // O2
  wdot[20] -= q; // HO2
  dqdci = +k_f * sc[20];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[179] += dqdci; // dwdot[O2]/d[CH3]
  J[180] -= dqdci; // dwdot[HO2]/d[CH3]
  dqdci = -k_r * sc[19];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[259] += dqdci; // dwdot[O2]/d[CH4]
  J[260] -= dqdci; // dwdot[HO2]/d[CH4]
  dqdci = -k_r * sc[6];
  J[764] -= dqdci; // dwdot[CH3]/d[O2]
  J[766] += dqdci; // dwdot[CH4]/d[O2]
  J[779] += dqdci; // dwdot[O2]/d[O2]
  J[780] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[4];
  J[804] -= dqdci; // dwdot[CH3]/d[HO2]
  J[806] += dqdci; // dwdot[CH4]/d[HO2]
  J[819] += dqdci; // dwdot[O2]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT
  J[1579] += dqdT; // dwdot[O2]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT

  // reaction 53 (elementary): CH4 + HO2 <=> CH3 + H2O2
  phi_f = sc[6] * sc[20];
  k_f = 181000.0 * exp(-(9349.81893240707) * invT);
  dlnkfdT = (9349.81893240707) * invT2;
  phi_r = sc[4] * sc[21];
  Kc =
    (kc_fast ? (inv_ge[20] * ge[4] * ge[21] * inv_ge[6])
             : exp(-g_RT[4] + g_RT[6] + g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[20]) + (h_RT[4] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[6] -= q;  // CH4
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  dqdci = -k_r * sc[21];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[166] -= dqdci; // dwdot[CH4]/d[CH3]
  J[180] -= dqdci; // dwdot[HO2]/d[CH3]
  J[181] += dqdci; // dwdot[H2O2]/d[CH3]
  dqdci = +k_f * sc[20];
  J[244] += dqdci; // dwdot[CH3]/d[CH4]
  J[246] -= dqdci; // dwdot[CH4]/d[CH4]
  J[260] -= dqdci; // dwdot[HO2]/d[CH4]
  J[261] += dqdci; // dwdot[H2O2]/d[CH4]
  dqdci = +k_f * sc[6];
  J[804] += dqdci; // dwdot[CH3]/d[HO2]
  J[806] -= dqdci; // dwdot[CH4]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[4];
  J[844] += dqdci; // dwdot[CH3]/d[H2O2]
  J[846] -= dqdci; // dwdot[CH4]/d[H2O2]
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1566] -= dqdT; // dwdot[CH4]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT; // dwdot[H2O2]/dT

  // reaction 55 (elementary): CH2OH + H <=> CH2O + H2
  phi_f = sc[0] * sc[17];
  k_f = 6000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * sc[15];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[17] * ge[15] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[15] + g_RT[17]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[17]) + (h_RT[1] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  dqdci = +k_f * sc[17];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[15] += dqdci; // dwdot[CH2O]/d[H]
  J[17] -= dqdci; // dwdot[CH2OH]/d[H]
  dqdci = -k_r * sc[15];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[55] += dqdci; // dwdot[CH2O]/d[H2]
  J[57] -= dqdci; // dwdot[CH2OH]/d[H2]
  dqdci = -k_r * sc[1];
  J[600] -= dqdci; // dwdot[H]/d[CH2O]
  J[601] += dqdci; // dwdot[H2]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[0];
  J[680] -= dqdci; // dwdot[H]/d[CH2OH]
  J[681] += dqdci; // dwdot[H2]/d[CH2OH]
  J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 56 (elementary): CH2OH + H <=> CH3 + OH
  phi_f = sc[0] * sc[17];
  k_f = 96350000.0;
  dlnkfdT = 0.0;
  phi_r = sc[4] * sc[7];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[17] * inv_ge[0] * ge[4])
             : exp(g_RT[0] - g_RT[4] - g_RT[7] + g_RT[17]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[17]) + (h_RT[4] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[4] += q;  // CH3
  wdot[7] += q;  // OH
  wdot[17] -= q; // CH2OH
  dqdci = +k_f * sc[17];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[4] += dqdci;  // dwdot[CH3]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[17] -= dqdci; // dwdot[CH2OH]/d[H]
  dqdci = -k_r * sc[7];
  J[160] -= dqdci; // dwdot[H]/d[CH3]
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[167] += dqdci; // dwdot[OH]/d[CH3]
  J[177] -= dqdci; // dwdot[CH2OH]/d[CH3]
  dqdci = -k_r * sc[4];
  J[280] -= dqdci; // dwdot[H]/d[OH]
  J[284] += dqdci; // dwdot[CH3]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[297] -= dqdci; // dwdot[CH2OH]/d[OH]
  dqdci = +k_f * sc[0];
  J[680] -= dqdci; // dwdot[H]/d[CH2OH]
  J[684] += dqdci; // dwdot[CH3]/d[CH2OH]
  J[687] += dqdci; // dwdot[OH]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 57 (elementary): CH2OH + O <=> CH2O + OH
  phi_f = sc[5] * sc[17];
  k_f = 42000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[7] * sc[15];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[17] * ge[15] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[15] + g_RT[17]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[17]) + (h_RT[7] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  dqdci = +k_f * sc[17];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[215] += dqdci; // dwdot[CH2O]/d[O]
  J[217] -= dqdci; // dwdot[CH2OH]/d[O]
  dqdci = -k_r * sc[15];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  J[297] -= dqdci; // dwdot[CH2OH]/d[OH]
  dqdci = -k_r * sc[7];
  J[605] -= dqdci; // dwdot[O]/d[CH2O]
  J[607] += dqdci; // dwdot[OH]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[5];
  J[685] -= dqdci; // dwdot[O]/d[CH2OH]
  J[687] += dqdci; // dwdot[OH]/d[CH2OH]
  J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 58 (elementary): CH2OH + OH <=> CH2O + H2O
  phi_f = sc[7] * sc[17];
  k_f = 24000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[8] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[17] * ge[15] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[15] + g_RT[17]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[17]) + (h_RT[8] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  dqdci = +k_f * sc[17];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  J[297] -= dqdci; // dwdot[CH2OH]/d[OH]
  dqdci = -k_r * sc[15];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[335] += dqdci; // dwdot[CH2O]/d[H2O]
  J[337] -= dqdci; // dwdot[CH2OH]/d[H2O]
  dqdci = -k_r * sc[8];
  J[607] -= dqdci; // dwdot[OH]/d[CH2O]
  J[608] += dqdci; // dwdot[H2O]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[7];
  J[687] -= dqdci; // dwdot[OH]/d[CH2OH]
  J[688] += dqdci; // dwdot[H2O]/d[CH2OH]
  J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 59 (elementary): CH2OH + O2 <=> CH2O + HO2
  phi_f = sc[17] * sc[19];
  k_f = 241000000.0 * exp(-(2524.65239956331) * invT);
  dlnkfdT = (2524.65239956331) * invT2;
  phi_r = sc[15] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[17] * ge[15])
             : exp(-g_RT[15] + g_RT[17] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[17] + h_RT[19]) + (h_RT[15] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  J[620] += dqdci; // dwdot[HO2]/d[CH2O]
  dqdci = +k_f * sc[19];
  J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[699] -= dqdci; // dwdot[O2]/d[CH2OH]
  J[700] += dqdci; // dwdot[HO2]/d[CH2OH]
  dqdci = +k_f * sc[17];
  J[775] += dqdci; // dwdot[CH2O]/d[O2]
  J[777] -= dqdci; // dwdot[CH2OH]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[15];
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[817] -= dqdci; // dwdot[CH2OH]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 60 (elementary): CH2OH + O2 <=> CH2O + HO2
  phi_f = sc[17] * sc[19];
  k_f = 1510000000.0 * (invT);
  dlnkfdT = -1 * invT;
  phi_r = sc[15] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[17] * ge[15])
             : exp(-g_RT[15] + g_RT[17] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[17] + h_RT[19]) + (h_RT[15] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  J[620] += dqdci; // dwdot[HO2]/d[CH2O]
  dqdci = +k_f * sc[19];
  J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[699] -= dqdci; // dwdot[O2]/d[CH2OH]
  J[700] += dqdci; // dwdot[HO2]/d[CH2OH]
  dqdci = +k_f * sc[17];
  J[775] += dqdci; // dwdot[CH2O]/d[O2]
  J[777] -= dqdci; // dwdot[CH2OH]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[15];
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[817] -= dqdci; // dwdot[CH2OH]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 61 (elementary): CH2OH + HO2 <=> CH2O + H2O2
  phi_f = sc[17] * sc[20];
  k_f = 12000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[15] * sc[21];
  Kc =
    (kc_fast ? (inv_ge[20] * ge[15] * inv_ge[17] * ge[21])
             : exp(-g_RT[15] + g_RT[17] + g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[17] + h_RT[20]) + (h_RT[15] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[17] -= q; // CH2OH
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  dqdci = -k_r * sc[21];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci; // dwdot[CH2OH]/d[CH2O]
  J[620] -= dqdci; // dwdot[HO2]/d[CH2O]
  J[621] += dqdci; // dwdot[H2O2]/d[CH2O]
  dqdci = +k_f * sc[20];
  J[695] += dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[700] -= dqdci; // dwdot[HO2]/d[CH2OH]
  J[701] += dqdci; // dwdot[H2O2]/d[CH2OH]
  dqdci = +k_f * sc[17];
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[817] -= dqdci; // dwdot[CH2OH]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[15];
  J[855] += dqdci; // dwdot[CH2O]/d[H2O2]
  J[857] -= dqdci; // dwdot[CH2OH]/d[H2O2]
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT; // dwdot[CH2OH]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT; // dwdot[H2O2]/dT

  // reaction 62 (elementary): CH2OH + HCO <=> 2 CH2O
  phi_f = sc[13] * sc[17];
  k_f = 15000000.0;
  dlnkfdT = 0.0;
  phi_r = (sc[15] * sc[15]);
  Kc =
    (kc_fast ? (inv_ge[13] * inv_ge[17] * ge[15] * ge[15])
             : exp(g_RT[13] - 2.000000 * g_RT[15] + g_RT[17]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[13] + h_RT[17]) + (2.000000 * h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[13] -= q;     // HCO
  wdot[15] += 2 * q; // CH2O
  wdot[17] -= q;     // CH2OH
  dqdci = +k_f * sc[17];
  J[533] -= dqdci;     // dwdot[HCO]/d[HCO]
  J[535] += 2 * dqdci; // dwdot[CH2O]/d[HCO]
  J[537] -= dqdci;     // dwdot[CH2OH]/d[HCO]
  dqdci = -k_r * 2.000000 * sc[15];
  J[613] -= dqdci;     // dwdot[HCO]/d[CH2O]
  J[615] += 2 * dqdci; // dwdot[CH2O]/d[CH2O]
  J[617] -= dqdci;     // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[13];
  J[693] -= dqdci;     // dwdot[HCO]/d[CH2OH]
  J[695] += 2 * dqdci; // dwdot[CH2O]/d[CH2OH]
  J[697] -= dqdci;     // dwdot[CH2OH]/d[CH2OH]
  J[1573] -= dqdT;     // dwdot[HCO]/dT
  J[1575] += 2 * dqdT; // dwdot[CH2O]/dT
  J[1577] -= dqdT;     // dwdot[CH2OH]/dT

  // reaction 64 (elementary): CH3O + H <=> CH3 + OH
  phi_f = sc[0] * sc[18];
  k_f = 32000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[4] * sc[7];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[18] * ge[4] * inv_ge[0])
             : exp(g_RT[0] - g_RT[4] - g_RT[7] + g_RT[18]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[18]) + (h_RT[4] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[4] += q;  // CH3
  wdot[7] += q;  // OH
  wdot[18] -= q; // CH3O
  dqdci = +k_f * sc[18];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[4] += dqdci;  // dwdot[CH3]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[18] -= dqdci; // dwdot[CH3O]/d[H]
  dqdci = -k_r * sc[7];
  J[160] -= dqdci; // dwdot[H]/d[CH3]
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[167] += dqdci; // dwdot[OH]/d[CH3]
  J[178] -= dqdci; // dwdot[CH3O]/d[CH3]
  dqdci = -k_r * sc[4];
  J[280] -= dqdci; // dwdot[H]/d[OH]
  J[284] += dqdci; // dwdot[CH3]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[298] -= dqdci; // dwdot[CH3O]/d[OH]
  dqdci = +k_f * sc[0];
  J[720] -= dqdci; // dwdot[H]/d[CH3O]
  J[724] += dqdci; // dwdot[CH3]/d[CH3O]
  J[727] += dqdci; // dwdot[OH]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT

  // reaction 65 (elementary): CH3O + O <=> CH2O + OH
  phi_f = sc[5] * sc[18];
  k_f = 6000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[7] * sc[15];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[18] * ge[15] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[15] + g_RT[18]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[18]) + (h_RT[7] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  dqdci = +k_f * sc[18];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[215] += dqdci; // dwdot[CH2O]/d[O]
  J[218] -= dqdci; // dwdot[CH3O]/d[O]
  dqdci = -k_r * sc[15];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  J[298] -= dqdci; // dwdot[CH3O]/d[OH]
  dqdci = -k_r * sc[7];
  J[605] -= dqdci; // dwdot[O]/d[CH2O]
  J[607] += dqdci; // dwdot[OH]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
  dqdci = +k_f * sc[5];
  J[725] -= dqdci; // dwdot[O]/d[CH3O]
  J[727] += dqdci; // dwdot[OH]/d[CH3O]
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT

  // reaction 66 (elementary): CH3O + OH <=> CH2O + H2O
  phi_f = sc[7] * sc[18];
  k_f = 18000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[8] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[18] * ge[15] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[15] + g_RT[18]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[18]) + (h_RT[8] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  dqdci = +k_f * sc[18];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  J[298] -= dqdci; // dwdot[CH3O]/d[OH]
  dqdci = -k_r * sc[15];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[335] += dqdci; // dwdot[CH2O]/d[H2O]
  J[338] -= dqdci; // dwdot[CH3O]/d[H2O]
  dqdci = -k_r * sc[8];
  J[607] -= dqdci; // dwdot[OH]/d[CH2O]
  J[608] += dqdci; // dwdot[H2O]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
  dqdci = +k_f * sc[7];
  J[727] -= dqdci; // dwdot[OH]/d[CH3O]
  J[728] += dqdci; // dwdot[H2O]/d[CH3O]
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT

  // reaction 67 (elementary): CH3O + O2 <=> CH2O + HO2
  phi_f = sc[18] * sc[19];
  k_f = 90330000.0 * exp(-(6028.57001131521) * invT);
  dlnkfdT = (6028.57001131521) * invT2;
  phi_r = sc[15] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[18] * ge[15])
             : exp(-g_RT[15] + g_RT[18] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[18] + h_RT[19]) + (h_RT[15] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  J[620] += dqdci; // dwdot[HO2]/d[CH2O]
  dqdci = +k_f * sc[19];
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[739] -= dqdci; // dwdot[O2]/d[CH3O]
  J[740] += dqdci; // dwdot[HO2]/d[CH3O]
  dqdci = +k_f * sc[18];
  J[775] += dqdci; // dwdot[CH2O]/d[O2]
  J[778] -= dqdci; // dwdot[CH3O]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[15];
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[818] -= dqdci; // dwdot[CH3O]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 68 (elementary): CH3O + O2 <=> CH2O + HO2
  phi_f = sc[18] * sc[19];
  k_f = 22000.0 * exp(-(879.627744555843) * invT);
  dlnkfdT = (879.627744555843) * invT2;
  phi_r = sc[15] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[18] * ge[15])
             : exp(-g_RT[15] + g_RT[18] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[18] + h_RT[19]) + (h_RT[15] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  J[620] += dqdci; // dwdot[HO2]/d[CH2O]
  dqdci = +k_f * sc[19];
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[739] -= dqdci; // dwdot[O2]/d[CH3O]
  J[740] += dqdci; // dwdot[HO2]/d[CH3O]
  dqdci = +k_f * sc[18];
  J[775] += dqdci; // dwdot[CH2O]/d[O2]
  J[778] -= dqdci; // dwdot[CH3O]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[15];
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[818] -= dqdci; // dwdot[CH3O]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 69 (elementary): CH3O + HO2 <=> CH2O + H2O2
  phi_f = sc[18] * sc[20];
  k_f = 300000.0;
  dlnkfdT = 0.0;
  phi_r = sc[15] * sc[21];
  Kc =
    (kc_fast ? (inv_ge[20] * ge[15] * inv_ge[18] * ge[21])
             : exp(-g_RT[15] + g_RT[18] + g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[18] + h_RT[20]) + (h_RT[15] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  dqdci = -k_r * sc[21];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
  J[620] -= dqdci; // dwdot[HO2]/d[CH2O]
  J[621] += dqdci; // dwdot[H2O2]/d[CH2O]
  dqdci = +k_f * sc[20];
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[740] -= dqdci; // dwdot[HO2]/d[CH3O]
  J[741] += dqdci; // dwdot[H2O2]/d[CH3O]
  dqdci = +k_f * sc[18];
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[818] -= dqdci; // dwdot[CH3O]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[15];
  J[855] += dqdci; // dwdot[CH2O]/d[H2O2]
  J[858] -= dqdci; // dwdot[CH3O]/d[H2O2]
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT; // dwdot[H2O2]/dT

  // reaction 70 (elementary): CH3O + CO <=> CH3 + CO2
  phi_f = sc[11] * sc[18];
  k_f = 16000000.0 * exp(-(5937.99049528544) * invT);
  dlnkfdT = (5937.99049528544) * invT2;
  phi_r = sc[4] * sc[22];
  Kc =
    (kc_fast ? (inv_ge[18] * ge[4] * inv_ge[11] * ge[22])
             : exp(-g_RT[4] + g_RT[11] + g_RT[18] - g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[11] + h_RT[18]) + (h_RT[4] + h_RT[22]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[11] -= q; // CO
  wdot[18] -= q; // CH3O
  wdot[22] += q; // CO2
  dqdci = -k_r * sc[22];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[171] -= dqdci; // dwdot[CO]/d[CH3]
  J[178] -= dqdci; // dwdot[CH3O]/d[CH3]
  J[182] += dqdci; // dwdot[CO2]/d[CH3]
  dqdci = +k_f * sc[18];
  J[444] += dqdci; // dwdot[CH3]/d[CO]
  J[451] -= dqdci; // dwdot[CO]/d[CO]
  J[458] -= dqdci; // dwdot[CH3O]/d[CO]
  J[462] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = +k_f * sc[11];
  J[724] += dqdci; // dwdot[CH3]/d[CH3O]
  J[731] -= dqdci; // dwdot[CO]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[742] += dqdci; // dwdot[CO2]/d[CH3O]
  dqdci = -k_r * sc[4];
  J[884] += dqdci; // dwdot[CH3]/d[CO2]
  J[891] -= dqdci; // dwdot[CO]/d[CO2]
  J[898] -= dqdci; // dwdot[CH3O]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1571] -= dqdT; // dwdot[CO]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT
  J[1582] += dqdT; // dwdot[CO2]/dT

  // reaction 71 (elementary): 2 CH3 <=> C2H5 + H
  phi_f = (sc[4] * sc[4]);
  k_f = 4990000.0 * exp(0.1 * logT - (5334.12705508692) * invT);
  dlnkfdT = 0.1 * invT + (5334.12705508692) * invT2;
  phi_r = sc[0] * sc[14];
  Kc =
    (kc_fast ? (ge[14] * inv_ge[4] * inv_ge[4] * ge[0])
             : exp(-g_RT[0] + 2.000000 * g_RT[4] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[4]) + (h_RT[0] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;     // H
  wdot[4] -= 2 * q; // CH3
  wdot[14] += q;    // C2H5
  dqdci = -k_r * sc[14];
  J[0] += dqdci;      // dwdot[H]/d[H]
  J[4] += -2 * dqdci; // dwdot[CH3]/d[H]
  J[14] += dqdci;     // dwdot[C2H5]/d[H]
  dqdci = +k_f * 2.000000 * sc[4];
  J[160] += dqdci;      // dwdot[H]/d[CH3]
  J[164] += -2 * dqdci; // dwdot[CH3]/d[CH3]
  J[174] += dqdci;      // dwdot[C2H5]/d[CH3]
  dqdci = -k_r * sc[0];
  J[560] += dqdci;      // dwdot[H]/d[C2H5]
  J[564] += -2 * dqdci; // dwdot[CH3]/d[C2H5]
  J[574] += dqdci;      // dwdot[C2H5]/d[C2H5]
  J[1560] += dqdT;      // dwdot[H]/dT
  J[1564] += -2 * dqdT; // dwdot[CH3]/dT
  J[1574] += dqdT;      // dwdot[C2H5]/dT

  // reaction 72 (elementary): CH2 + CH4 <=> 2 CH3
  phi_f = sc[2] * sc[6];
  k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
  dlnkfdT = 2 * invT + (4161.62554203479) * invT2;
  phi_r = (sc[4] * sc[4]);
  Kc =
    (kc_fast ? (ge[4] * ge[4] * inv_ge[2] * inv_ge[6])
             : exp(g_RT[2] - 2.000000 * g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[6]) + (2.000000 * h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] -= q;     // CH2
  wdot[4] += 2 * q; // CH3
  wdot[6] -= q;     // CH4
  dqdci = +k_f * sc[6];
  J[82] -= dqdci;     // dwdot[CH2]/d[CH2]
  J[84] += 2 * dqdci; // dwdot[CH3]/d[CH2]
  J[86] -= dqdci;     // dwdot[CH4]/d[CH2]
  dqdci = -k_r * 2.000000 * sc[4];
  J[162] -= dqdci;     // dwdot[CH2]/d[CH3]
  J[164] += 2 * dqdci; // dwdot[CH3]/d[CH3]
  J[166] -= dqdci;     // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[2];
  J[242] -= dqdci;     // dwdot[CH2]/d[CH4]
  J[244] += 2 * dqdci; // dwdot[CH3]/d[CH4]
  J[246] -= dqdci;     // dwdot[CH4]/d[CH4]
  J[1562] -= dqdT;     // dwdot[CH2]/dT
  J[1564] += 2 * dqdT; // dwdot[CH3]/dT
  J[1566] -= dqdT;     // dwdot[CH4]/dT

  // reaction 73 (elementary): CH2(S) + CH4 <=> 2 CH3
  phi_f = sc[3] * sc[6];
  k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
  dlnkfdT = (-286.835134094297) * invT2;
  phi_r = (sc[4] * sc[4]);
  Kc =
    (kc_fast ? (ge[4] * ge[4] * inv_ge[3] * inv_ge[6])
             : exp(g_RT[3] - 2.000000 * g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[6]) + (2.000000 * h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[3] -= q;     // CH2(S)
  wdot[4] += 2 * q; // CH3
  wdot[6] -= q;     // CH4
  dqdci = +k_f * sc[6];
  J[123] -= dqdci;     // dwdot[CH2(S)]/d[CH2(S)]
  J[124] += 2 * dqdci; // dwdot[CH3]/d[CH2(S)]
  J[126] -= dqdci;     // dwdot[CH4]/d[CH2(S)]
  dqdci = -k_r * 2.000000 * sc[4];
  J[163] -= dqdci;     // dwdot[CH2(S)]/d[CH3]
  J[164] += 2 * dqdci; // dwdot[CH3]/d[CH3]
  J[166] -= dqdci;     // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[3];
  J[243] -= dqdci;     // dwdot[CH2(S)]/d[CH4]
  J[244] += 2 * dqdci; // dwdot[CH3]/d[CH4]
  J[246] -= dqdci;     // dwdot[CH4]/d[CH4]
  J[1563] -= dqdT;     // dwdot[CH2(S)]/dT
  J[1564] += 2 * dqdT; // dwdot[CH3]/dT
  J[1566] -= dqdT;     // dwdot[CH4]/dT

  // reaction 74 (elementary): CH3 + OH <=> CH2 + H2O
  phi_f = sc[4] * sc[7];
  k_f = 56.0 * exp(1.6 * logT - (2727.44987156331) * invT);
  dlnkfdT = 1.6 * invT + (2727.44987156331) * invT2;
  phi_r = sc[2] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[4] * ge[2] * ge[8])
             : exp(-g_RT[2] + g_RT[4] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[7]) + (h_RT[2] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] += q; // CH2
  wdot[4] -= q; // CH3
  wdot[7] -= q; // OH
  wdot[8] += q; // H2O
  dqdci = -k_r * sc[8];
  J[82] += dqdci; // dwdot[CH2]/d[CH2]
  J[84] -= dqdci; // dwdot[CH3]/d[CH2]
  J[87] -= dqdci; // dwdot[OH]/d[CH2]
  J[88] += dqdci; // dwdot[H2O]/d[CH2]
  dqdci = +k_f * sc[7];
  J[162] += dqdci; // dwdot[CH2]/d[CH3]
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[167] -= dqdci; // dwdot[OH]/d[CH3]
  J[168] += dqdci; // dwdot[H2O]/d[CH3]
  dqdci = +k_f * sc[4];
  J[282] += dqdci; // dwdot[CH2]/d[OH]
  J[284] -= dqdci; // dwdot[CH3]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[2];
  J[322] += dqdci; // dwdot[CH2]/d[H2O]
  J[324] -= dqdci; // dwdot[CH3]/d[H2O]
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[1562] += dqdT; // dwdot[CH2]/dT
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT

  // reaction 75 (elementary): CH3 + OH <=> CH2(S) + H2O
  phi_f = sc[4] * sc[7];
  k_f = 25010000.0;
  dlnkfdT = 0.0;
  phi_r = sc[3] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[4] * ge[3] * ge[8])
             : exp(-g_RT[3] + g_RT[4] + g_RT[7] - g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[7]) + (h_RT[3] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[3] += q; // CH2(S)
  wdot[4] -= q; // CH3
  wdot[7] -= q; // OH
  wdot[8] += q; // H2O
  dqdci = -k_r * sc[8];
  J[123] += dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[124] -= dqdci; // dwdot[CH3]/d[CH2(S)]
  J[127] -= dqdci; // dwdot[OH]/d[CH2(S)]
  J[128] += dqdci; // dwdot[H2O]/d[CH2(S)]
  dqdci = +k_f * sc[7];
  J[163] += dqdci; // dwdot[CH2(S)]/d[CH3]
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[167] -= dqdci; // dwdot[OH]/d[CH3]
  J[168] += dqdci; // dwdot[H2O]/d[CH3]
  dqdci = +k_f * sc[4];
  J[283] += dqdci; // dwdot[CH2(S)]/d[OH]
  J[284] -= dqdci; // dwdot[CH3]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[3];
  J[323] += dqdci; // dwdot[CH2(S)]/d[H2O]
  J[324] -= dqdci; // dwdot[CH3]/d[H2O]
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[1563] += dqdT; // dwdot[CH2(S)]/dT
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT

  // reaction 76 (elementary): CH2 + CH3 <=> C2H4 + H
  phi_f = sc[2] * sc[4];
  k_f = 40000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[12];
  Kc =
    (kc_fast ? (ge[12] * inv_ge[4] * ge[0] * inv_ge[2])
             : exp(-g_RT[0] + g_RT[2] + g_RT[4] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[4]) + (h_RT[0] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[2] -= q;  // CH2
  wdot[4] -= q;  // CH3
  wdot[12] += q; // C2H4
  dqdci = -k_r * sc[12];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[2] -= dqdci;  // dwdot[CH2]/d[H]
  J[4] -= dqdci;  // dwdot[CH3]/d[H]
  J[12] += dqdci; // dwdot[C2H4]/d[H]
  dqdci = +k_f * sc[4];
  J[80] += dqdci; // dwdot[H]/d[CH2]
  J[82] -= dqdci; // dwdot[CH2]/d[CH2]
  J[84] -= dqdci; // dwdot[CH3]/d[CH2]
  J[92] += dqdci; // dwdot[C2H4]/d[CH2]
  dqdci = +k_f * sc[2];
  J[160] += dqdci; // dwdot[H]/d[CH3]
  J[162] -= dqdci; // dwdot[CH2]/d[CH3]
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[172] += dqdci; // dwdot[C2H4]/d[CH3]
  dqdci = -k_r * sc[0];
  J[480] += dqdci; // dwdot[H]/d[C2H4]
  J[482] -= dqdci; // dwdot[CH2]/d[C2H4]
  J[484] -= dqdci; // dwdot[CH3]/d[C2H4]
  J[492] += dqdci; // dwdot[C2H4]/d[C2H4]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1572] += dqdT; // dwdot[C2H4]/dT

  // reaction 77 (elementary): CH2(S) + CH3 <=> C2H4 + H
  phi_f = sc[3] * sc[4];
  k_f = 12000000.0 * exp(-(-286.835134094297) * invT);
  dlnkfdT = (-286.835134094297) * invT2;
  phi_r = sc[0] * sc[12];
  Kc =
    (kc_fast ? (ge[12] * inv_ge[4] * ge[0] * inv_ge[3])
             : exp(-g_RT[0] + g_RT[3] + g_RT[4] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[4]) + (h_RT[0] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[3] -= q;  // CH2(S)
  wdot[4] -= q;  // CH3
  wdot[12] += q; // C2H4
  dqdci = -k_r * sc[12];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[3] -= dqdci;  // dwdot[CH2(S)]/d[H]
  J[4] -= dqdci;  // dwdot[CH3]/d[H]
  J[12] += dqdci; // dwdot[C2H4]/d[H]
  dqdci = +k_f * sc[4];
  J[120] += dqdci; // dwdot[H]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[124] -= dqdci; // dwdot[CH3]/d[CH2(S)]
  J[132] += dqdci; // dwdot[C2H4]/d[CH2(S)]
  dqdci = +k_f * sc[3];
  J[160] += dqdci; // dwdot[H]/d[CH3]
  J[163] -= dqdci; // dwdot[CH2(S)]/d[CH3]
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[172] += dqdci; // dwdot[C2H4]/d[CH3]
  dqdci = -k_r * sc[0];
  J[480] += dqdci; // dwdot[H]/d[C2H4]
  J[483] -= dqdci; // dwdot[CH2(S)]/d[C2H4]
  J[484] -= dqdci; // dwdot[CH3]/d[C2H4]
  J[492] += dqdci; // dwdot[C2H4]/d[C2H4]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1572] += dqdT; // dwdot[C2H4]/dT

  // reaction 78 (elementary): CH3O + H <=> CH2(S) + H2O
  phi_f = sc[0] * sc[18];
  k_f = 16000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[3] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[18] * inv_ge[0] * ge[3] * ge[8])
             : exp(g_RT[0] - g_RT[3] - g_RT[8] + g_RT[18]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[18]) + (h_RT[3] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[3] += q;  // CH2(S)
  wdot[8] += q;  // H2O
  wdot[18] -= q; // CH3O
  dqdci = +k_f * sc[18];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[3] += dqdci;  // dwdot[CH2(S)]/d[H]
  J[8] += dqdci;  // dwdot[H2O]/d[H]
  J[18] -= dqdci; // dwdot[CH3O]/d[H]
  dqdci = -k_r * sc[8];
  J[120] -= dqdci; // dwdot[H]/d[CH2(S)]
  J[123] += dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[128] += dqdci; // dwdot[H2O]/d[CH2(S)]
  J[138] -= dqdci; // dwdot[CH3O]/d[CH2(S)]
  dqdci = -k_r * sc[3];
  J[320] -= dqdci; // dwdot[H]/d[H2O]
  J[323] += dqdci; // dwdot[CH2(S)]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[338] -= dqdci; // dwdot[CH3O]/d[H2O]
  dqdci = +k_f * sc[0];
  J[720] -= dqdci; // dwdot[H]/d[CH3O]
  J[723] += dqdci; // dwdot[CH2(S)]/d[CH3O]
  J[728] += dqdci; // dwdot[H2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1563] += dqdT; // dwdot[CH2(S)]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1578] -= dqdT; // dwdot[CH3O]/dT

  // reaction 79 (elementary): C2H6 + H <=> C2H5 + H2
  phi_f = sc[0] * sc[16];
  k_f = 115.0 * exp(1.9 * logT - (3789.24308724571) * invT);
  dlnkfdT = 1.9 * invT + (3789.24308724571) * invT2;
  phi_r = sc[1] * sc[14];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[16] * inv_ge[0] * ge[14])
             : exp(g_RT[0] - g_RT[1] - g_RT[14] + g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[16]) + (h_RT[1] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[14] += q; // C2H5
  wdot[16] -= q; // C2H6
  dqdci = +k_f * sc[16];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[14] += dqdci; // dwdot[C2H5]/d[H]
  J[16] -= dqdci; // dwdot[C2H6]/d[H]
  dqdci = -k_r * sc[14];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[54] += dqdci; // dwdot[C2H5]/d[H2]
  J[56] -= dqdci; // dwdot[C2H6]/d[H2]
  dqdci = -k_r * sc[1];
  J[560] -= dqdci; // dwdot[H]/d[C2H5]
  J[561] += dqdci; // dwdot[H2]/d[C2H5]
  J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] -= dqdci; // dwdot[C2H6]/d[C2H5]
  dqdci = +k_f * sc[0];
  J[640] -= dqdci; // dwdot[H]/d[C2H6]
  J[641] += dqdci; // dwdot[H2]/d[C2H6]
  J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] -= dqdci; // dwdot[C2H6]/d[C2H6]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1574] += dqdT; // dwdot[C2H5]/dT
  J[1576] -= dqdT; // dwdot[C2H6]/dT

  // reaction 80 (elementary): C2H6 + O <=> C2H5 + OH
  phi_f = sc[5] * sc[16];
  k_f = 89.8 * exp(1.92 * logT - (2863.31914560798) * invT);
  dlnkfdT = 1.92 * invT + (2863.31914560798) * invT2;
  phi_r = sc[7] * sc[14];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[16] * inv_ge[5] * ge[14])
             : exp(g_RT[5] - g_RT[7] - g_RT[14] + g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[16]) + (h_RT[7] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[14] += q; // C2H5
  wdot[16] -= q; // C2H6
  dqdci = +k_f * sc[16];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[214] += dqdci; // dwdot[C2H5]/d[O]
  J[216] -= dqdci; // dwdot[C2H6]/d[O]
  dqdci = -k_r * sc[14];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[294] += dqdci; // dwdot[C2H5]/d[OH]
  J[296] -= dqdci; // dwdot[C2H6]/d[OH]
  dqdci = -k_r * sc[7];
  J[565] -= dqdci; // dwdot[O]/d[C2H5]
  J[567] += dqdci; // dwdot[OH]/d[C2H5]
  J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] -= dqdci; // dwdot[C2H6]/d[C2H5]
  dqdci = +k_f * sc[5];
  J[645] -= dqdci; // dwdot[O]/d[C2H6]
  J[647] += dqdci; // dwdot[OH]/d[C2H6]
  J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] -= dqdci; // dwdot[C2H6]/d[C2H6]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1574] += dqdT; // dwdot[C2H5]/dT
  J[1576] -= dqdT; // dwdot[C2H6]/dT

  // reaction 81 (elementary): C2H6 + OH <=> C2H5 + H2O
  phi_f = sc[7] * sc[16];
  k_f = 3.54 * exp(2.12 * logT - (437.800994143926) * invT);
  dlnkfdT = 2.12 * invT + (437.800994143926) * invT2;
  phi_r = sc[8] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[14] * inv_ge[16] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[14] + g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[16]) + (h_RT[8] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[14] += q; // C2H5
  wdot[16] -= q; // C2H6
  dqdci = +k_f * sc[16];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[294] += dqdci; // dwdot[C2H5]/d[OH]
  J[296] -= dqdci; // dwdot[C2H6]/d[OH]
  dqdci = -k_r * sc[14];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[334] += dqdci; // dwdot[C2H5]/d[H2O]
  J[336] -= dqdci; // dwdot[C2H6]/d[H2O]
  dqdci = -k_r * sc[8];
  J[567] -= dqdci; // dwdot[OH]/d[C2H5]
  J[568] += dqdci; // dwdot[H2O]/d[C2H5]
  J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] -= dqdci; // dwdot[C2H6]/d[C2H5]
  dqdci = +k_f * sc[7];
  J[647] -= dqdci; // dwdot[OH]/d[C2H6]
  J[648] += dqdci; // dwdot[H2O]/d[C2H6]
  J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] -= dqdci; // dwdot[C2H6]/d[C2H6]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1574] += dqdT; // dwdot[C2H5]/dT
  J[1576] -= dqdT; // dwdot[C2H6]/dT

  // reaction 82 (elementary): C2H6 + O2 <=> C2H5 + HO2
  phi_f = sc[16] * sc[19];
  k_f = 40000000.0 * exp(-(25613.8742550872) * invT);
  dlnkfdT = (25613.8742550872) * invT2;
  phi_r = sc[14] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * ge[14] * inv_ge[16])
             : exp(-g_RT[14] + g_RT[16] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[16] + h_RT[19]) + (h_RT[14] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[14] += q; // C2H5
  wdot[16] -= q; // C2H6
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] -= dqdci; // dwdot[C2H6]/d[C2H5]
  J[579] -= dqdci; // dwdot[O2]/d[C2H5]
  J[580] += dqdci; // dwdot[HO2]/d[C2H5]
  dqdci = +k_f * sc[19];
  J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] -= dqdci; // dwdot[C2H6]/d[C2H6]
  J[659] -= dqdci; // dwdot[O2]/d[C2H6]
  J[660] += dqdci; // dwdot[HO2]/d[C2H6]
  dqdci = +k_f * sc[16];
  J[774] += dqdci; // dwdot[C2H5]/d[O2]
  J[776] -= dqdci; // dwdot[C2H6]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[14];
  J[814] += dqdci; // dwdot[C2H5]/d[HO2]
  J[816] -= dqdci; // dwdot[C2H6]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1574] += dqdT; // dwdot[C2H5]/dT
  J[1576] -= dqdT; // dwdot[C2H6]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 83 (elementary): C2H6 + HO2 <=> C2H5 + H2O2
  phi_f = sc[16] * sc[20];
  k_f = 294000.0 * exp(-(7518.09983047156) * invT);
  dlnkfdT = (7518.09983047156) * invT2;
  phi_r = sc[14] * sc[21];
  Kc =
    (kc_fast ? (inv_ge[20] * ge[14] * ge[21] * inv_ge[16])
             : exp(-g_RT[14] + g_RT[16] + g_RT[20] - g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[16] + h_RT[20]) + (h_RT[14] + h_RT[21]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[14] += q; // C2H5
  wdot[16] -= q; // C2H6
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  dqdci = -k_r * sc[21];
  J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] -= dqdci; // dwdot[C2H6]/d[C2H5]
  J[580] -= dqdci; // dwdot[HO2]/d[C2H5]
  J[581] += dqdci; // dwdot[H2O2]/d[C2H5]
  dqdci = +k_f * sc[20];
  J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] -= dqdci; // dwdot[C2H6]/d[C2H6]
  J[660] -= dqdci; // dwdot[HO2]/d[C2H6]
  J[661] += dqdci; // dwdot[H2O2]/d[C2H6]
  dqdci = +k_f * sc[16];
  J[814] += dqdci; // dwdot[C2H5]/d[HO2]
  J[816] -= dqdci; // dwdot[C2H6]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = -k_r * sc[14];
  J[854] += dqdci; // dwdot[C2H5]/d[H2O2]
  J[856] -= dqdci; // dwdot[C2H6]/d[H2O2]
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[1574] += dqdT; // dwdot[C2H5]/dT
  J[1576] -= dqdT; // dwdot[C2H6]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT
  J[1581] += dqdT; // dwdot[H2O2]/dT

  // reaction 84 (elementary): C2H6 + CH3 <=> C2H5 + CH4
  phi_f = sc[4] * sc[16];
  k_f = 6.14 * exp(1.74 * logT - (5258.6441250621) * invT);
  dlnkfdT = 1.74 * invT + (5258.6441250621) * invT2;
  phi_r = sc[6] * sc[14];
  Kc =
    (kc_fast ? (ge[14] * inv_ge[4] * inv_ge[16] * ge[6])
             : exp(g_RT[4] - g_RT[6] - g_RT[14] + g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[16]) + (h_RT[6] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[14] += q; // C2H5
  wdot[16] -= q; // C2H6
  dqdci = +k_f * sc[16];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[174] += dqdci; // dwdot[C2H5]/d[CH3]
  J[176] -= dqdci; // dwdot[C2H6]/d[CH3]
  dqdci = -k_r * sc[14];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[254] += dqdci; // dwdot[C2H5]/d[CH4]
  J[256] -= dqdci; // dwdot[C2H6]/d[CH4]
  dqdci = -k_r * sc[6];
  J[564] -= dqdci; // dwdot[CH3]/d[C2H5]
  J[566] += dqdci; // dwdot[CH4]/d[C2H5]
  J[574] += dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] -= dqdci; // dwdot[C2H6]/d[C2H5]
  dqdci = +k_f * sc[4];
  J[644] -= dqdci; // dwdot[CH3]/d[C2H6]
  J[646] += dqdci; // dwdot[CH4]/d[C2H6]
  J[654] += dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] -= dqdci; // dwdot[C2H6]/d[C2H6]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT
  J[1574] += dqdT; // dwdot[C2H5]/dT
  J[1576] -= dqdT; // dwdot[C2H6]/dT

  // reaction 86 (elementary): C2H5 + H <=> C2H4 + H2
  phi_f = sc[0] * sc[14];
  k_f = 2000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * sc[12];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[14] * ge[12] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[12] + g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[14]) + (h_RT[1] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[12] += q; // C2H4
  wdot[14] -= q; // C2H5
  dqdci = +k_f * sc[14];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[12] += dqdci; // dwdot[C2H4]/d[H]
  J[14] -= dqdci; // dwdot[C2H5]/d[H]
  dqdci = -k_r * sc[12];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[52] += dqdci; // dwdot[C2H4]/d[H2]
  J[54] -= dqdci; // dwdot[C2H5]/d[H2]
  dqdci = -k_r * sc[1];
  J[480] -= dqdci; // dwdot[H]/d[C2H4]
  J[481] += dqdci; // dwdot[H2]/d[C2H4]
  J[492] += dqdci; // dwdot[C2H4]/d[C2H4]
  J[494] -= dqdci; // dwdot[C2H5]/d[C2H4]
  dqdci = +k_f * sc[0];
  J[560] -= dqdci; // dwdot[H]/d[C2H5]
  J[561] += dqdci; // dwdot[H2]/d[C2H5]
  J[572] += dqdci; // dwdot[C2H4]/d[C2H5]
  J[574] -= dqdci; // dwdot[C2H5]/d[C2H5]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1572] += dqdT; // dwdot[C2H4]/dT
  J[1574] -= dqdT; // dwdot[C2H5]/dT

  // reaction 87 (elementary): C2H5 + O <=> CH2O + CH3
  phi_f = sc[5] * sc[14];
  k_f = 132000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[4] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[14] * ge[4] * ge[15] * inv_ge[5])
             : exp(-g_RT[4] + g_RT[5] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[14]) + (h_RT[4] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[5] -= q;  // O
  wdot[14] -= q; // C2H5
  wdot[15] += q; // CH2O
  dqdci = -k_r * sc[15];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[165] -= dqdci; // dwdot[O]/d[CH3]
  J[174] -= dqdci; // dwdot[C2H5]/d[CH3]
  J[175] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = +k_f * sc[14];
  J[204] += dqdci; // dwdot[CH3]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[214] -= dqdci; // dwdot[C2H5]/d[O]
  J[215] += dqdci; // dwdot[CH2O]/d[O]
  dqdci = +k_f * sc[5];
  J[564] += dqdci; // dwdot[CH3]/d[C2H5]
  J[565] -= dqdci; // dwdot[O]/d[C2H5]
  J[574] -= dqdci; // dwdot[C2H5]/d[C2H5]
  J[575] += dqdci; // dwdot[CH2O]/d[C2H5]
  dqdci = -k_r * sc[4];
  J[604] += dqdci; // dwdot[CH3]/d[CH2O]
  J[605] -= dqdci; // dwdot[O]/d[CH2O]
  J[614] -= dqdci; // dwdot[C2H5]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1574] -= dqdT; // dwdot[C2H5]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT

  // reaction 88 (elementary): C2H5 + O2 <=> C2H4 + HO2
  phi_f = sc[14] * sc[19];
  k_f = 20000.0;
  dlnkfdT = 0.0;
  phi_r = sc[12] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[14] * ge[12])
             : exp(-g_RT[12] + g_RT[14] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[14] + h_RT[19]) + (h_RT[12] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[12] += q; // C2H4
  wdot[14] -= q; // C2H5
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[492] += dqdci; // dwdot[C2H4]/d[C2H4]
  J[494] -= dqdci; // dwdot[C2H5]/d[C2H4]
  J[499] -= dqdci; // dwdot[O2]/d[C2H4]
  J[500] += dqdci; // dwdot[HO2]/d[C2H4]
  dqdci = +k_f * sc[19];
  J[572] += dqdci; // dwdot[C2H4]/d[C2H5]
  J[574] -= dqdci; // dwdot[C2H5]/d[C2H5]
  J[579] -= dqdci; // dwdot[O2]/d[C2H5]
  J[580] += dqdci; // dwdot[HO2]/d[C2H5]
  dqdci = +k_f * sc[14];
  J[772] += dqdci; // dwdot[C2H4]/d[O2]
  J[774] -= dqdci; // dwdot[C2H5]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[12];
  J[812] += dqdci; // dwdot[C2H4]/d[HO2]
  J[814] -= dqdci; // dwdot[C2H5]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1572] += dqdT; // dwdot[C2H4]/dT
  J[1574] -= dqdT; // dwdot[C2H5]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 89 (elementary): 2 C2H5 <=> C2H4 + C2H6
  phi_f = (sc[14] * sc[14]);
  k_f = 1400000.0;
  dlnkfdT = 0.0;
  phi_r = sc[12] * sc[16];
  Kc =
    (kc_fast ? (ge[12] * inv_ge[14] * inv_ge[14] * ge[16])
             : exp(-g_RT[12] + 2.000000 * g_RT[14] - g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[14]) + (h_RT[12] + h_RT[16]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[12] += q;     // C2H4
  wdot[14] -= 2 * q; // C2H5
  wdot[16] += q;     // C2H6
  dqdci = -k_r * sc[16];
  J[492] += dqdci;      // dwdot[C2H4]/d[C2H4]
  J[494] += -2 * dqdci; // dwdot[C2H5]/d[C2H4]
  J[496] += dqdci;      // dwdot[C2H6]/d[C2H4]
  dqdci = +k_f * 2.000000 * sc[14];
  J[572] += dqdci;      // dwdot[C2H4]/d[C2H5]
  J[574] += -2 * dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] += dqdci;      // dwdot[C2H6]/d[C2H5]
  dqdci = -k_r * sc[12];
  J[652] += dqdci;      // dwdot[C2H4]/d[C2H6]
  J[654] += -2 * dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] += dqdci;      // dwdot[C2H6]/d[C2H6]
  J[1572] += dqdT;      // dwdot[C2H4]/dT
  J[1574] += -2 * dqdT; // dwdot[C2H5]/dT
  J[1576] += dqdT;      // dwdot[C2H6]/dT

  // reaction 90 (elementary): C2H5 + HCO <=> C2H6 + CO
  phi_f = sc[13] * sc[14];
  k_f = 120000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[11] * sc[16];
  Kc =
    (kc_fast ? (inv_ge[13] * ge[16] * inv_ge[14] * ge[11])
             : exp(-g_RT[11] + g_RT[13] + g_RT[14] - g_RT[16]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[13] + h_RT[14]) + (h_RT[11] + h_RT[16]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  wdot[14] -= q; // C2H5
  wdot[16] += q; // C2H6
  dqdci = -k_r * sc[16];
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[453] -= dqdci; // dwdot[HCO]/d[CO]
  J[454] -= dqdci; // dwdot[C2H5]/d[CO]
  J[456] += dqdci; // dwdot[C2H6]/d[CO]
  dqdci = +k_f * sc[14];
  J[531] += dqdci; // dwdot[CO]/d[HCO]
  J[533] -= dqdci; // dwdot[HCO]/d[HCO]
  J[534] -= dqdci; // dwdot[C2H5]/d[HCO]
  J[536] += dqdci; // dwdot[C2H6]/d[HCO]
  dqdci = +k_f * sc[13];
  J[571] += dqdci; // dwdot[CO]/d[C2H5]
  J[573] -= dqdci; // dwdot[HCO]/d[C2H5]
  J[574] -= dqdci; // dwdot[C2H5]/d[C2H5]
  J[576] += dqdci; // dwdot[C2H6]/d[C2H5]
  dqdci = -k_r * sc[11];
  J[651] += dqdci; // dwdot[CO]/d[C2H6]
  J[653] -= dqdci; // dwdot[HCO]/d[C2H6]
  J[654] -= dqdci; // dwdot[C2H5]/d[C2H6]
  J[656] += dqdci; // dwdot[C2H6]/d[C2H6]
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1573] -= dqdT; // dwdot[HCO]/dT
  J[1574] -= dqdT; // dwdot[C2H5]/dT
  J[1576] += dqdT; // dwdot[C2H6]/dT

  // reaction 91 (elementary): C2H5 + O <=> CH3HCO + H
  phi_f = sc[5] * sc[14];
  k_f = 80200000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[23];
  Kc =
    (kc_fast ? (inv_ge[14] * ge[0] * ge[23] * inv_ge[5])
             : exp(-g_RT[0] + g_RT[5] + g_RT[14] - g_RT[23]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[14]) + (h_RT[0] + h_RT[23]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[5] -= q;  // O
  wdot[14] -= q; // C2H5
  wdot[23] += q; // CH3HCO
  dqdci = -k_r * sc[23];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[5] -= dqdci;  // dwdot[O]/d[H]
  J[14] -= dqdci; // dwdot[C2H5]/d[H]
  J[23] += dqdci; // dwdot[CH3HCO]/d[H]
  dqdci = +k_f * sc[14];
  J[200] += dqdci; // dwdot[H]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[214] -= dqdci; // dwdot[C2H5]/d[O]
  J[223] += dqdci; // dwdot[CH3HCO]/d[O]
  dqdci = +k_f * sc[5];
  J[560] += dqdci; // dwdot[H]/d[C2H5]
  J[565] -= dqdci; // dwdot[O]/d[C2H5]
  J[574] -= dqdci; // dwdot[C2H5]/d[C2H5]
  J[583] += dqdci; // dwdot[CH3HCO]/d[C2H5]
  dqdci = -k_r * sc[0];
  J[920] += dqdci; // dwdot[H]/d[CH3HCO]
  J[925] -= dqdci; // dwdot[O]/d[CH3HCO]
  J[934] -= dqdci; // dwdot[C2H5]/d[CH3HCO]
  J[943] += dqdci; // dwdot[CH3HCO]/d[CH3HCO]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1574] -= dqdT; // dwdot[C2H5]/dT
  J[1583] += dqdT; // dwdot[CH3HCO]/dT

  // reaction 95 (elementary): C2H4 + H <=> C2H3 + H2
  phi_f = sc[0] * sc[12];
  k_f = 1.325 * exp(2.53 * logT - (6159.40709002489) * invT);
  dlnkfdT = 2.53 * invT + (6159.40709002489) * invT2;
  phi_r = sc[1] * sc[10];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[12] * ge[10] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[10] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[12]) + (h_RT[1] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[10] += q; // C2H3
  wdot[12] -= q; // C2H4
  dqdci = +k_f * sc[12];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[10] += dqdci; // dwdot[C2H3]/d[H]
  J[12] -= dqdci; // dwdot[C2H4]/d[H]
  dqdci = -k_r * sc[10];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[50] += dqdci; // dwdot[C2H3]/d[H2]
  J[52] -= dqdci; // dwdot[C2H4]/d[H2]
  dqdci = -k_r * sc[1];
  J[400] -= dqdci; // dwdot[H]/d[C2H3]
  J[401] += dqdci; // dwdot[H2]/d[C2H3]
  J[410] += dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] -= dqdci; // dwdot[C2H4]/d[C2H3]
  dqdci = +k_f * sc[0];
  J[480] -= dqdci; // dwdot[H]/d[C2H4]
  J[481] += dqdci; // dwdot[H2]/d[C2H4]
  J[490] += dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1570] += dqdT; // dwdot[C2H3]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT

  // reaction 96 (elementary): C2H4 + OH <=> C2H3 + H2O
  phi_f = sc[7] * sc[12];
  k_f = 1.8 * (T * T) * exp(-(1258.04883374691) * invT);
  dlnkfdT = 2 * invT + (1258.04883374691) * invT2;
  phi_r = sc[8] * sc[10];
  Kc =
    (kc_fast ? (inv_ge[7] * inv_ge[12] * ge[10] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[10] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[12]) + (h_RT[8] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[10] += q; // C2H3
  wdot[12] -= q; // C2H4
  dqdci = +k_f * sc[12];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[290] += dqdci; // dwdot[C2H3]/d[OH]
  J[292] -= dqdci; // dwdot[C2H4]/d[OH]
  dqdci = -k_r * sc[10];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[330] += dqdci; // dwdot[C2H3]/d[H2O]
  J[332] -= dqdci; // dwdot[C2H4]/d[H2O]
  dqdci = -k_r * sc[8];
  J[407] -= dqdci; // dwdot[OH]/d[C2H3]
  J[408] += dqdci; // dwdot[H2O]/d[C2H3]
  J[410] += dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] -= dqdci; // dwdot[C2H4]/d[C2H3]
  dqdci = +k_f * sc[7];
  J[487] -= dqdci; // dwdot[OH]/d[C2H4]
  J[488] += dqdci; // dwdot[H2O]/d[C2H4]
  J[490] += dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1570] += dqdT; // dwdot[C2H3]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT

  // reaction 97 (elementary): C2H4 + CH3 <=> C2H3 + CH4
  phi_f = sc[4] * sc[12];
  k_f = 0.227 * (T * T) * exp(-(4629.61970818865) * invT);
  dlnkfdT = 2 * invT + (4629.61970818865) * invT2;
  phi_r = sc[6] * sc[10];
  Kc =
    (kc_fast ? (inv_ge[12] * ge[6] * ge[10] * inv_ge[4])
             : exp(g_RT[4] - g_RT[6] - g_RT[10] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[12]) + (h_RT[6] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[10] += q; // C2H3
  wdot[12] -= q; // C2H4
  dqdci = +k_f * sc[12];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[170] += dqdci; // dwdot[C2H3]/d[CH3]
  J[172] -= dqdci; // dwdot[C2H4]/d[CH3]
  dqdci = -k_r * sc[10];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[250] += dqdci; // dwdot[C2H3]/d[CH4]
  J[252] -= dqdci; // dwdot[C2H4]/d[CH4]
  dqdci = -k_r * sc[6];
  J[404] -= dqdci; // dwdot[CH3]/d[C2H3]
  J[406] += dqdci; // dwdot[CH4]/d[C2H3]
  J[410] += dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] -= dqdci; // dwdot[C2H4]/d[C2H3]
  dqdci = +k_f * sc[4];
  J[484] -= dqdci; // dwdot[CH3]/d[C2H4]
  J[486] += dqdci; // dwdot[CH4]/d[C2H4]
  J[490] += dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT
  J[1570] += dqdT; // dwdot[C2H3]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT

  // reaction 98 (elementary): C2H4 + O <=> CH3 + HCO
  phi_f = sc[5] * sc[12];
  k_f = 19.2 * exp(1.83 * logT - (110.708297369728) * invT);
  dlnkfdT = 1.83 * invT + (110.708297369728) * invT2;
  phi_r = sc[4] * sc[13];
  Kc =
    (kc_fast ? (ge[13] * inv_ge[12] * ge[4] * inv_ge[5])
             : exp(-g_RT[4] + g_RT[5] + g_RT[12] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[12]) + (h_RT[4] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[5] -= q;  // O
  wdot[12] -= q; // C2H4
  wdot[13] += q; // HCO
  dqdci = -k_r * sc[13];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[165] -= dqdci; // dwdot[O]/d[CH3]
  J[172] -= dqdci; // dwdot[C2H4]/d[CH3]
  J[173] += dqdci; // dwdot[HCO]/d[CH3]
  dqdci = +k_f * sc[12];
  J[204] += dqdci; // dwdot[CH3]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[212] -= dqdci; // dwdot[C2H4]/d[O]
  J[213] += dqdci; // dwdot[HCO]/d[O]
  dqdci = +k_f * sc[5];
  J[484] += dqdci; // dwdot[CH3]/d[C2H4]
  J[485] -= dqdci; // dwdot[O]/d[C2H4]
  J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
  J[493] += dqdci; // dwdot[HCO]/d[C2H4]
  dqdci = -k_r * sc[4];
  J[524] += dqdci; // dwdot[CH3]/d[HCO]
  J[525] -= dqdci; // dwdot[O]/d[HCO]
  J[532] -= dqdci; // dwdot[C2H4]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT

  // reaction 99 (elementary): C2H3 + OH <=> C2H2 + H2O
  phi_f = sc[7] * sc[10];
  k_f = 5000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[8] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[9] * inv_ge[10] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[10]) + (h_RT[8] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[9] += q;  // C2H2
  wdot[10] -= q; // C2H3
  dqdci = +k_f * sc[10];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[289] += dqdci; // dwdot[C2H2]/d[OH]
  J[290] -= dqdci; // dwdot[C2H3]/d[OH]
  dqdci = -k_r * sc[9];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[329] += dqdci; // dwdot[C2H2]/d[H2O]
  J[330] -= dqdci; // dwdot[C2H3]/d[H2O]
  dqdci = -k_r * sc[8];
  J[367] -= dqdci; // dwdot[OH]/d[C2H2]
  J[368] += dqdci; // dwdot[H2O]/d[C2H2]
  J[369] += dqdci; // dwdot[C2H2]/d[C2H2]
  J[370] -= dqdci; // dwdot[C2H3]/d[C2H2]
  dqdci = +k_f * sc[7];
  J[407] -= dqdci; // dwdot[OH]/d[C2H3]
  J[408] += dqdci; // dwdot[H2O]/d[C2H3]
  J[409] += dqdci; // dwdot[C2H2]/d[C2H3]
  J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1569] += dqdT; // dwdot[C2H2]/dT
  J[1570] -= dqdT; // dwdot[C2H3]/dT

  // reaction 100 (elementary): C2H4 + O <=> C2H3 + OH
  phi_f = sc[5] * sc[12];
  k_f = 15.1 * exp(1.91 * logT - (1882.04105528538) * invT);
  dlnkfdT = 1.91 * invT + (1882.04105528538) * invT2;
  phi_r = sc[7] * sc[10];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[12] * inv_ge[5] * ge[10])
             : exp(g_RT[5] - g_RT[7] - g_RT[10] + g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[12]) + (h_RT[7] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[10] += q; // C2H3
  wdot[12] -= q; // C2H4
  dqdci = +k_f * sc[12];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[210] += dqdci; // dwdot[C2H3]/d[O]
  J[212] -= dqdci; // dwdot[C2H4]/d[O]
  dqdci = -k_r * sc[10];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[290] += dqdci; // dwdot[C2H3]/d[OH]
  J[292] -= dqdci; // dwdot[C2H4]/d[OH]
  dqdci = -k_r * sc[7];
  J[405] -= dqdci; // dwdot[O]/d[C2H3]
  J[407] += dqdci; // dwdot[OH]/d[C2H3]
  J[410] += dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] -= dqdci; // dwdot[C2H4]/d[C2H3]
  dqdci = +k_f * sc[5];
  J[485] -= dqdci; // dwdot[O]/d[C2H4]
  J[487] += dqdci; // dwdot[OH]/d[C2H4]
  J[490] += dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1570] += dqdT; // dwdot[C2H3]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT

  // reaction 101 (elementary): C2H4 + O2 <=> C2H3 + HO2
  phi_f = sc[12] * sc[19];
  k_f = 42150000.0 * exp(-(28985.4451295289) * invT);
  dlnkfdT = (28985.4451295289) * invT2;
  phi_r = sc[10] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[12] * ge[10])
             : exp(-g_RT[10] + g_RT[12] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[12] + h_RT[19]) + (h_RT[10] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[10] += q; // C2H3
  wdot[12] -= q; // C2H4
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[410] += dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] -= dqdci; // dwdot[C2H4]/d[C2H3]
  J[419] -= dqdci; // dwdot[O2]/d[C2H3]
  J[420] += dqdci; // dwdot[HO2]/d[C2H3]
  dqdci = +k_f * sc[19];
  J[490] += dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] -= dqdci; // dwdot[C2H4]/d[C2H4]
  J[499] -= dqdci; // dwdot[O2]/d[C2H4]
  J[500] += dqdci; // dwdot[HO2]/d[C2H4]
  dqdci = +k_f * sc[12];
  J[770] += dqdci; // dwdot[C2H3]/d[O2]
  J[772] -= dqdci; // dwdot[C2H4]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[10];
  J[810] += dqdci; // dwdot[C2H3]/d[HO2]
  J[812] -= dqdci; // dwdot[C2H4]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1570] += dqdT; // dwdot[C2H3]/dT
  J[1572] -= dqdT; // dwdot[C2H4]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 102 (elementary): C2H3 + H <=> C2H2 + H2
  phi_f = sc[0] * sc[10];
  k_f = 96400000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * sc[9];
  Kc =
    (kc_fast ? (ge[1] * ge[9] * inv_ge[0] * inv_ge[10])
             : exp(g_RT[0] - g_RT[1] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[10]) + (h_RT[1] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[9] += q;  // C2H2
  wdot[10] -= q; // C2H3
  dqdci = +k_f * sc[10];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[9] += dqdci;  // dwdot[C2H2]/d[H]
  J[10] -= dqdci; // dwdot[C2H3]/d[H]
  dqdci = -k_r * sc[9];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[49] += dqdci; // dwdot[C2H2]/d[H2]
  J[50] -= dqdci; // dwdot[C2H3]/d[H2]
  dqdci = -k_r * sc[1];
  J[360] -= dqdci; // dwdot[H]/d[C2H2]
  J[361] += dqdci; // dwdot[H2]/d[C2H2]
  J[369] += dqdci; // dwdot[C2H2]/d[C2H2]
  J[370] -= dqdci; // dwdot[C2H3]/d[C2H2]
  dqdci = +k_f * sc[0];
  J[400] -= dqdci; // dwdot[H]/d[C2H3]
  J[401] += dqdci; // dwdot[H2]/d[C2H3]
  J[409] += dqdci; // dwdot[C2H2]/d[C2H3]
  J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
  J[1560] -= dqdT; // dwdot[H]/dT
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1569] += dqdT; // dwdot[C2H2]/dT
  J[1570] -= dqdT; // dwdot[C2H3]/dT

  // reaction 103 (elementary): C2H3 + H2O2 <=> C2H4 + HO2
  phi_f = sc[10] * sc[21];
  k_f = 12100.0 * exp(-(-299.918841965264) * invT);
  dlnkfdT = (-299.918841965264) * invT2;
  phi_r = sc[12] * sc[20];
  Kc =
    (kc_fast ? (ge[20] * inv_ge[21] * inv_ge[10] * ge[12])
             : exp(g_RT[10] - g_RT[12] - g_RT[20] + g_RT[21]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[21]) + (h_RT[12] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[10] -= q; // C2H3
  wdot[12] += q; // C2H4
  wdot[20] += q; // HO2
  wdot[21] -= q; // H2O2
  dqdci = +k_f * sc[21];
  J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] += dqdci; // dwdot[C2H4]/d[C2H3]
  J[420] += dqdci; // dwdot[HO2]/d[C2H3]
  J[421] -= dqdci; // dwdot[H2O2]/d[C2H3]
  dqdci = -k_r * sc[20];
  J[490] -= dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] += dqdci; // dwdot[C2H4]/d[C2H4]
  J[500] += dqdci; // dwdot[HO2]/d[C2H4]
  J[501] -= dqdci; // dwdot[H2O2]/d[C2H4]
  dqdci = -k_r * sc[12];
  J[810] -= dqdci; // dwdot[C2H3]/d[HO2]
  J[812] += dqdci; // dwdot[C2H4]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[821] -= dqdci; // dwdot[H2O2]/d[HO2]
  dqdci = +k_f * sc[10];
  J[850] -= dqdci; // dwdot[C2H3]/d[H2O2]
  J[852] += dqdci; // dwdot[C2H4]/d[H2O2]
  J[860] += dqdci; // dwdot[HO2]/d[H2O2]
  J[861] -= dqdci; // dwdot[H2O2]/d[H2O2]
  J[1570] -= dqdT; // dwdot[C2H3]/dT
  J[1572] += dqdT; // dwdot[C2H4]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT
  J[1581] -= dqdT; // dwdot[H2O2]/dT

  // reaction 104 (elementary): C2H3 + CH3 <=> C2H2 + CH4
  phi_f = sc[4] * sc[10];
  k_f = 390000.0;
  dlnkfdT = 0.0;
  phi_r = sc[6] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[9] * ge[6] * inv_ge[10])
             : exp(g_RT[4] - g_RT[6] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[10]) + (h_RT[6] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[9] += q;  // C2H2
  wdot[10] -= q; // C2H3
  dqdci = +k_f * sc[10];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[169] += dqdci; // dwdot[C2H2]/d[CH3]
  J[170] -= dqdci; // dwdot[C2H3]/d[CH3]
  dqdci = -k_r * sc[9];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[249] += dqdci; // dwdot[C2H2]/d[CH4]
  J[250] -= dqdci; // dwdot[C2H3]/d[CH4]
  dqdci = -k_r * sc[6];
  J[364] -= dqdci; // dwdot[CH3]/d[C2H2]
  J[366] += dqdci; // dwdot[CH4]/d[C2H2]
  J[369] += dqdci; // dwdot[C2H2]/d[C2H2]
  J[370] -= dqdci; // dwdot[C2H3]/d[C2H2]
  dqdci = +k_f * sc[4];
  J[404] -= dqdci; // dwdot[CH3]/d[C2H3]
  J[406] += dqdci; // dwdot[CH4]/d[C2H3]
  J[409] += dqdci; // dwdot[C2H2]/d[C2H3]
  J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
  J[1564] -= dqdT; // dwdot[CH3]/dT
  J[1566] += dqdT; // dwdot[CH4]/dT
  J[1569] += dqdT; // dwdot[C2H2]/dT
  J[1570] -= dqdT; // dwdot[C2H3]/dT

  // reaction 105 (elementary): 2 C2H3 <=> C2H2 + C2H4
  phi_f = (sc[10] * sc[10]);
  k_f = 960000.0;
  dlnkfdT = 0.0;
  phi_r = sc[9] * sc[12];
  Kc =
    (kc_fast ? (ge[12] * ge[9] * inv_ge[10] * inv_ge[10])
             : exp(-g_RT[9] + 2.000000 * g_RT[10] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[10]) + (h_RT[9] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[9] += q;      // C2H2
  wdot[10] -= 2 * q; // C2H3
  wdot[12] += q;     // C2H4
  dqdci = -k_r * sc[12];
  J[369] += dqdci;      // dwdot[C2H2]/d[C2H2]
  J[370] += -2 * dqdci; // dwdot[C2H3]/d[C2H2]
  J[372] += dqdci;      // dwdot[C2H4]/d[C2H2]
  dqdci = +k_f * 2.000000 * sc[10];
  J[409] += dqdci;      // dwdot[C2H2]/d[C2H3]
  J[410] += -2 * dqdci; // dwdot[C2H3]/d[C2H3]
  J[412] += dqdci;      // dwdot[C2H4]/d[C2H3]
  dqdci = -k_r * sc[9];
  J[489] += dqdci;      // dwdot[C2H2]/d[C2H4]
  J[490] += -2 * dqdci; // dwdot[C2H3]/d[C2H4]
  J[492] += dqdci;      // dwdot[C2H4]/d[C2H4]
  J[1569] += dqdT;      // dwdot[C2H2]/dT
  J[1570] += -2 * dqdT; // dwdot[C2H3]/dT
  J[1572] += dqdT;      // dwdot[C2H4]/dT

  // reaction 106 (elementary): C2H3 + O2 <=> CH2O + HCO
  phi_f = sc[10] * sc[19];
  k_f = 45800000000.0 * exp(-1.39 * logT - (510.767826501247) * invT);
  dlnkfdT = -1.39 * invT + (510.767826501247) * invT2;
  phi_r = sc[13] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[13] * ge[15] * inv_ge[10])
             : exp(g_RT[10] - g_RT[13] - g_RT[15] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[19]) + (h_RT[13] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[10] -= q; // C2H3
  wdot[13] += q; // HCO
  wdot[15] += q; // CH2O
  wdot[19] -= q; // O2
  dqdci = +k_f * sc[19];
  J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
  J[413] += dqdci; // dwdot[HCO]/d[C2H3]
  J[415] += dqdci; // dwdot[CH2O]/d[C2H3]
  J[419] -= dqdci; // dwdot[O2]/d[C2H3]
  dqdci = -k_r * sc[15];
  J[530] -= dqdci; // dwdot[C2H3]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] += dqdci; // dwdot[CH2O]/d[HCO]
  J[539] -= dqdci; // dwdot[O2]/d[HCO]
  dqdci = -k_r * sc[13];
  J[610] -= dqdci; // dwdot[C2H3]/d[CH2O]
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[619] -= dqdci; // dwdot[O2]/d[CH2O]
  dqdci = +k_f * sc[10];
  J[770] -= dqdci; // dwdot[C2H3]/d[O2]
  J[773] += dqdci; // dwdot[HCO]/d[O2]
  J[775] += dqdci; // dwdot[CH2O]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1570] -= dqdT; // dwdot[C2H3]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 107 (elementary): C2H3 + O2 <=> C2H2 + HO2
  phi_f = sc[10] * sc[19];
  k_f = 1.337 * exp(1.61 * logT - (-193.236300863526) * invT);
  dlnkfdT = 1.61 * invT + (-193.236300863526) * invT2;
  phi_r = sc[9] * sc[20];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * ge[9] * inv_ge[10])
             : exp(-g_RT[9] + g_RT[10] + g_RT[19] - g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[10] + h_RT[19]) + (h_RT[9] + h_RT[20]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[9] += q;  // C2H2
  wdot[10] -= q; // C2H3
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  dqdci = -k_r * sc[20];
  J[369] += dqdci; // dwdot[C2H2]/d[C2H2]
  J[370] -= dqdci; // dwdot[C2H3]/d[C2H2]
  J[379] -= dqdci; // dwdot[O2]/d[C2H2]
  J[380] += dqdci; // dwdot[HO2]/d[C2H2]
  dqdci = +k_f * sc[19];
  J[409] += dqdci; // dwdot[C2H2]/d[C2H3]
  J[410] -= dqdci; // dwdot[C2H3]/d[C2H3]
  J[419] -= dqdci; // dwdot[O2]/d[C2H3]
  J[420] += dqdci; // dwdot[HO2]/d[C2H3]
  dqdci = +k_f * sc[10];
  J[769] += dqdci; // dwdot[C2H2]/d[O2]
  J[770] -= dqdci; // dwdot[C2H3]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[9];
  J[809] += dqdci; // dwdot[C2H2]/d[HO2]
  J[810] -= dqdci; // dwdot[C2H3]/d[HO2]
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[1569] += dqdT; // dwdot[C2H2]/dT
  J[1570] -= dqdT; // dwdot[C2H3]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT
  J[1580] += dqdT; // dwdot[HO2]/dT

  // reaction 109 (elementary): C2H2 + O <=> CH2 + CO
  phi_f = sc[5] * sc[9];
  k_f = 4.08 * (T * T) * exp(-(956.117113647655) * invT);
  dlnkfdT = 2 * invT + (956.117113647655) * invT2;
  phi_r = sc[2] * sc[11];
  Kc =
    (kc_fast ? (ge[11] * ge[2] * inv_ge[9] * inv_ge[5])
             : exp(-g_RT[2] + g_RT[5] + g_RT[9] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[9]) + (h_RT[2] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] += q;  // CH2
  wdot[5] -= q;  // O
  wdot[9] -= q;  // C2H2
  wdot[11] += q; // CO
  dqdci = -k_r * sc[11];
  J[82] += dqdci; // dwdot[CH2]/d[CH2]
  J[85] -= dqdci; // dwdot[O]/d[CH2]
  J[89] -= dqdci; // dwdot[C2H2]/d[CH2]
  J[91] += dqdci; // dwdot[CO]/d[CH2]
  dqdci = +k_f * sc[9];
  J[202] += dqdci; // dwdot[CH2]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[209] -= dqdci; // dwdot[C2H2]/d[O]
  J[211] += dqdci; // dwdot[CO]/d[O]
  dqdci = +k_f * sc[5];
  J[362] += dqdci; // dwdot[CH2]/d[C2H2]
  J[365] -= dqdci; // dwdot[O]/d[C2H2]
  J[369] -= dqdci; // dwdot[C2H2]/d[C2H2]
  J[371] += dqdci; // dwdot[CO]/d[C2H2]
  dqdci = -k_r * sc[2];
  J[442] += dqdci; // dwdot[CH2]/d[CO]
  J[445] -= dqdci; // dwdot[O]/d[CO]
  J[449] -= dqdci; // dwdot[C2H2]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[1562] += dqdT; // dwdot[CH2]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1569] -= dqdT; // dwdot[C2H2]/dT
  J[1571] += dqdT; // dwdot[CO]/dT

  // reaction 110 (elementary): C2H2 + OH <=> CH3 + CO
  phi_f = sc[7] * sc[9];
  k_f = 4.83e-10 * exp(4 * logT - (-1006.43906699753) * invT);
  dlnkfdT = 4 * invT + (-1006.43906699753) * invT2;
  phi_r = sc[4] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[4] * ge[11] * inv_ge[9])
             : exp(-g_RT[4] + g_RT[7] + g_RT[9] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[9]) + (h_RT[4] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[7] -= q;  // OH
  wdot[9] -= q;  // C2H2
  wdot[11] += q; // CO
  dqdci = -k_r * sc[11];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[167] -= dqdci; // dwdot[OH]/d[CH3]
  J[169] -= dqdci; // dwdot[C2H2]/d[CH3]
  J[171] += dqdci; // dwdot[CO]/d[CH3]
  dqdci = +k_f * sc[9];
  J[284] += dqdci; // dwdot[CH3]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[289] -= dqdci; // dwdot[C2H2]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  dqdci = +k_f * sc[7];
  J[364] += dqdci; // dwdot[CH3]/d[C2H2]
  J[367] -= dqdci; // dwdot[OH]/d[C2H2]
  J[369] -= dqdci; // dwdot[C2H2]/d[C2H2]
  J[371] += dqdci; // dwdot[CO]/d[C2H2]
  dqdci = -k_r * sc[4];
  J[444] += dqdci; // dwdot[CH3]/d[CO]
  J[447] -= dqdci; // dwdot[OH]/d[CO]
  J[449] -= dqdci; // dwdot[C2H2]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1569] -= dqdT; // dwdot[C2H2]/dT
  J[1571] += dqdT; // dwdot[CO]/dT

  // reaction 112 (elementary): CH2 + O <=> H + HCO
  phi_f = sc[2] * sc[5];
  k_f = 80000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[13];
  Kc =
    (kc_fast ? (ge[13] * ge[0] * inv_ge[5] * inv_ge[2])
             : exp(-g_RT[0] + g_RT[2] + g_RT[5] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[5]) + (h_RT[0] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[2] -= q;  // CH2
  wdot[5] -= q;  // O
  wdot[13] += q; // HCO
  dqdci = -k_r * sc[13];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[2] -= dqdci;  // dwdot[CH2]/d[H]
  J[5] -= dqdci;  // dwdot[O]/d[H]
  J[13] += dqdci; // dwdot[HCO]/d[H]
  dqdci = +k_f * sc[5];
  J[80] += dqdci; // dwdot[H]/d[CH2]
  J[82] -= dqdci; // dwdot[CH2]/d[CH2]
  J[85] -= dqdci; // dwdot[O]/d[CH2]
  J[93] += dqdci; // dwdot[HCO]/d[CH2]
  dqdci = +k_f * sc[2];
  J[200] += dqdci; // dwdot[H]/d[O]
  J[202] -= dqdci; // dwdot[CH2]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[213] += dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[0];
  J[520] += dqdci; // dwdot[H]/d[HCO]
  J[522] -= dqdci; // dwdot[CH2]/d[HCO]
  J[525] -= dqdci; // dwdot[O]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT

  // reaction 113 (elementary): CH2 + OH <=> CH2O + H
  phi_f = sc[2] * sc[7];
  k_f = 20000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[15] * ge[0] * inv_ge[2])
             : exp(-g_RT[0] + g_RT[2] + g_RT[7] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[7]) + (h_RT[0] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[2] -= q;  // CH2
  wdot[7] -= q;  // OH
  wdot[15] += q; // CH2O
  dqdci = -k_r * sc[15];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[2] -= dqdci;  // dwdot[CH2]/d[H]
  J[7] -= dqdci;  // dwdot[OH]/d[H]
  J[15] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[7];
  J[80] += dqdci; // dwdot[H]/d[CH2]
  J[82] -= dqdci; // dwdot[CH2]/d[CH2]
  J[87] -= dqdci; // dwdot[OH]/d[CH2]
  J[95] += dqdci; // dwdot[CH2O]/d[CH2]
  dqdci = +k_f * sc[2];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[282] -= dqdci; // dwdot[CH2]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = -k_r * sc[0];
  J[600] += dqdci; // dwdot[H]/d[CH2O]
  J[602] -= dqdci; // dwdot[CH2]/d[CH2O]
  J[607] -= dqdci; // dwdot[OH]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT

  // reaction 114 (elementary): CH2 + H2 <=> CH3 + H
  phi_f = sc[1] * sc[2];
  k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
  dlnkfdT = 2 * invT + (3638.27722719608) * invT2;
  phi_r = sc[0] * sc[4];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[4] * inv_ge[2] * ge[0])
             : exp(-g_RT[0] + g_RT[1] + g_RT[2] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[2]) + (h_RT[0] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[2] -= q; // CH2
  wdot[4] += q; // CH3
  dqdci = -k_r * sc[4];
  J[0] += dqdci; // dwdot[H]/d[H]
  J[1] -= dqdci; // dwdot[H2]/d[H]
  J[2] -= dqdci; // dwdot[CH2]/d[H]
  J[4] += dqdci; // dwdot[CH3]/d[H]
  dqdci = +k_f * sc[2];
  J[40] += dqdci; // dwdot[H]/d[H2]
  J[41] -= dqdci; // dwdot[H2]/d[H2]
  J[42] -= dqdci; // dwdot[CH2]/d[H2]
  J[44] += dqdci; // dwdot[CH3]/d[H2]
  dqdci = +k_f * sc[1];
  J[80] += dqdci; // dwdot[H]/d[CH2]
  J[81] -= dqdci; // dwdot[H2]/d[CH2]
  J[82] -= dqdci; // dwdot[CH2]/d[CH2]
  J[84] += dqdci; // dwdot[CH3]/d[CH2]
  dqdci = -k_r * sc[0];
  J[160] += dqdci; // dwdot[H]/d[CH3]
  J[161] -= dqdci; // dwdot[H2]/d[CH3]
  J[162] -= dqdci; // dwdot[CH2]/d[CH3]
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1561] -= dqdT; // dwdot[H2]/dT
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1564] += dqdT; // dwdot[CH3]/dT

  // reaction 115 (elementary): CH2 + O2 <=> HCO + OH
  phi_f = sc[2] * sc[19];
  k_f = 13200000.0 * exp(-(754.829300248149) * invT);
  dlnkfdT = (754.829300248149) * invT2;
  phi_r = sc[7] * sc[13];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[19] * ge[13] * inv_ge[2])
             : exp(g_RT[2] - g_RT[7] - g_RT[13] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[19]) + (h_RT[7] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] -= q;  // CH2
  wdot[7] += q;  // OH
  wdot[13] += q; // HCO
  wdot[19] -= q; // O2
  dqdci = +k_f * sc[19];
  J[82] -= dqdci; // dwdot[CH2]/d[CH2]
  J[87] += dqdci; // dwdot[OH]/d[CH2]
  J[93] += dqdci; // dwdot[HCO]/d[CH2]
  J[99] -= dqdci; // dwdot[O2]/d[CH2]
  dqdci = -k_r * sc[13];
  J[282] -= dqdci; // dwdot[CH2]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[293] += dqdci; // dwdot[HCO]/d[OH]
  J[299] -= dqdci; // dwdot[O2]/d[OH]
  dqdci = -k_r * sc[7];
  J[522] -= dqdci; // dwdot[CH2]/d[HCO]
  J[527] += dqdci; // dwdot[OH]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[539] -= dqdci; // dwdot[O2]/d[HCO]
  dqdci = +k_f * sc[2];
  J[762] -= dqdci; // dwdot[CH2]/d[O2]
  J[767] += dqdci; // dwdot[OH]/d[O2]
  J[773] += dqdci; // dwdot[HCO]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 116 (elementary): CH2 + HO2 <=> CH2O + OH
  phi_f = sc[2] * sc[20];
  k_f = 20000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[7] * sc[15];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[20] * ge[15] * inv_ge[2])
             : exp(g_RT[2] - g_RT[7] - g_RT[15] + g_RT[20]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[20]) + (h_RT[7] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] -= q;  // CH2
  wdot[7] += q;  // OH
  wdot[15] += q; // CH2O
  wdot[20] -= q; // HO2
  dqdci = +k_f * sc[20];
  J[82] -= dqdci;  // dwdot[CH2]/d[CH2]
  J[87] += dqdci;  // dwdot[OH]/d[CH2]
  J[95] += dqdci;  // dwdot[CH2O]/d[CH2]
  J[100] -= dqdci; // dwdot[HO2]/d[CH2]
  dqdci = -k_r * sc[15];
  J[282] -= dqdci; // dwdot[CH2]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[7];
  J[602] -= dqdci; // dwdot[CH2]/d[CH2O]
  J[607] += dqdci; // dwdot[OH]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[620] -= dqdci; // dwdot[HO2]/d[CH2O]
  dqdci = +k_f * sc[2];
  J[802] -= dqdci; // dwdot[CH2]/d[HO2]
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[815] += dqdci; // dwdot[CH2O]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[1562] -= dqdT; // dwdot[CH2]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1580] -= dqdT; // dwdot[HO2]/dT

  // reaction 117 (elementary): 2 CH2 <=> C2H2 + H2
  phi_f = (sc[2] * sc[2]);
  k_f = 32000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * sc[9];
  Kc =
    (kc_fast ? (ge[1] * ge[9] * inv_ge[2] * inv_ge[2])
             : exp(-g_RT[1] + 2.000000 * g_RT[2] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[2]) + (h_RT[1] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[1] += q;     // H2
  wdot[2] -= 2 * q; // CH2
  wdot[9] += q;     // C2H2
  dqdci = -k_r * sc[9];
  J[41] += dqdci;      // dwdot[H2]/d[H2]
  J[42] += -2 * dqdci; // dwdot[CH2]/d[H2]
  J[49] += dqdci;      // dwdot[C2H2]/d[H2]
  dqdci = +k_f * 2.000000 * sc[2];
  J[81] += dqdci;      // dwdot[H2]/d[CH2]
  J[82] += -2 * dqdci; // dwdot[CH2]/d[CH2]
  J[89] += dqdci;      // dwdot[C2H2]/d[CH2]
  dqdci = -k_r * sc[1];
  J[361] += dqdci;      // dwdot[H2]/d[C2H2]
  J[362] += -2 * dqdci; // dwdot[CH2]/d[C2H2]
  J[369] += dqdci;      // dwdot[C2H2]/d[C2H2]
  J[1561] += dqdT;      // dwdot[H2]/dT
  J[1562] += -2 * dqdT; // dwdot[CH2]/dT
  J[1569] += dqdT;      // dwdot[C2H2]/dT

  // reaction 119 (elementary): CH2(S) + H2O <=> CH2 + H2O
  phi_f = sc[3] * sc[8];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[2] * sc[8];
  Kc = (kc_fast ? (ge[2] * inv_ge[3]) : exp(-g_RT[2] + g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[8]) + (h_RT[2] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] += q; // CH2
  wdot[3] -= q; // CH2(S)
  dqdci = -k_r * sc[8];
  J[82] += dqdci; // dwdot[CH2]/d[CH2]
  J[83] -= dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[8];
  J[122] += dqdci; // dwdot[CH2]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  dqdci = +k_f * sc[3] - k_r * sc[2];
  J[322] += dqdci; // dwdot[CH2]/d[H2O]
  J[323] -= dqdci; // dwdot[CH2(S)]/d[H2O]
  J[1562] += dqdT; // dwdot[CH2]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 120 (elementary): CH2(S) + CO <=> CH2 + CO
  phi_f = sc[3] * sc[11];
  k_f = 9000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[2] * sc[11];
  Kc = (kc_fast ? (ge[2] * inv_ge[3]) : exp(-g_RT[2] + g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[11]) + (h_RT[2] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] += q; // CH2
  wdot[3] -= q; // CH2(S)
  dqdci = -k_r * sc[11];
  J[82] += dqdci; // dwdot[CH2]/d[CH2]
  J[83] -= dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[11];
  J[122] += dqdci; // dwdot[CH2]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  dqdci = +k_f * sc[3] - k_r * sc[2];
  J[442] += dqdci; // dwdot[CH2]/d[CO]
  J[443] -= dqdci; // dwdot[CH2(S)]/d[CO]
  J[1562] += dqdT; // dwdot[CH2]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 121 (elementary): CH2(S) + CO2 <=> CH2 + CO2
  phi_f = sc[3] * sc[22];
  k_f = 7000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[2] * sc[22];
  Kc = (kc_fast ? (ge[2] * inv_ge[3]) : exp(-g_RT[2] + g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[22]) + (h_RT[2] + h_RT[22]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[2] += q; // CH2
  wdot[3] -= q; // CH2(S)
  dqdci = -k_r * sc[22];
  J[82] += dqdci; // dwdot[CH2]/d[CH2]
  J[83] -= dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[22];
  J[122] += dqdci; // dwdot[CH2]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  dqdci = +k_f * sc[3] - k_r * sc[2];
  J[882] += dqdci; // dwdot[CH2]/d[CO2]
  J[883] -= dqdci; // dwdot[CH2(S)]/d[CO2]
  J[1562] += dqdT; // dwdot[CH2]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 122 (elementary): CH2(S) + O <=> CO + H2
  phi_f = sc[3] * sc[5];
  k_f = 15000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[1] * sc[11];
  Kc =
    (kc_fast ? (ge[1] * ge[11] * inv_ge[5] * inv_ge[3])
             : exp(-g_RT[1] + g_RT[3] + g_RT[5] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[5]) + (h_RT[1] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[1] += q;  // H2
  wdot[3] -= q;  // CH2(S)
  wdot[5] -= q;  // O
  wdot[11] += q; // CO
  dqdci = -k_r * sc[11];
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[43] -= dqdci; // dwdot[CH2(S)]/d[H2]
  J[45] -= dqdci; // dwdot[O]/d[H2]
  J[51] += dqdci; // dwdot[CO]/d[H2]
  dqdci = +k_f * sc[5];
  J[121] += dqdci; // dwdot[H2]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[125] -= dqdci; // dwdot[O]/d[CH2(S)]
  J[131] += dqdci; // dwdot[CO]/d[CH2(S)]
  dqdci = +k_f * sc[3];
  J[201] += dqdci; // dwdot[H2]/d[O]
  J[203] -= dqdci; // dwdot[CH2(S)]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[211] += dqdci; // dwdot[CO]/d[O]
  dqdci = -k_r * sc[1];
  J[441] += dqdci; // dwdot[H2]/d[CO]
  J[443] -= dqdci; // dwdot[CH2(S)]/d[CO]
  J[445] -= dqdci; // dwdot[O]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[1561] += dqdT; // dwdot[H2]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1571] += dqdT; // dwdot[CO]/dT

  // reaction 123 (elementary): CH2(S) + O <=> H + HCO
  phi_f = sc[3] * sc[5];
  k_f = 15000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[13];
  Kc =
    (kc_fast ? (ge[13] * ge[0] * inv_ge[5] * inv_ge[3])
             : exp(-g_RT[0] + g_RT[3] + g_RT[5] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[5]) + (h_RT[0] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[3] -= q;  // CH2(S)
  wdot[5] -= q;  // O
  wdot[13] += q; // HCO
  dqdci = -k_r * sc[13];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[3] -= dqdci;  // dwdot[CH2(S)]/d[H]
  J[5] -= dqdci;  // dwdot[O]/d[H]
  J[13] += dqdci; // dwdot[HCO]/d[H]
  dqdci = +k_f * sc[5];
  J[120] += dqdci; // dwdot[H]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[125] -= dqdci; // dwdot[O]/d[CH2(S)]
  J[133] += dqdci; // dwdot[HCO]/d[CH2(S)]
  dqdci = +k_f * sc[3];
  J[200] += dqdci; // dwdot[H]/d[O]
  J[203] -= dqdci; // dwdot[CH2(S)]/d[O]
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[213] += dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[0];
  J[520] += dqdci; // dwdot[H]/d[HCO]
  J[523] -= dqdci; // dwdot[CH2(S)]/d[HCO]
  J[525] -= dqdci; // dwdot[O]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1565] -= dqdT; // dwdot[O]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT

  // reaction 124 (elementary): CH2(S) + OH <=> CH2O + H
  phi_f = sc[3] * sc[7];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[15];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[15] * ge[0] * inv_ge[3])
             : exp(-g_RT[0] + g_RT[3] + g_RT[7] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[7]) + (h_RT[0] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[3] -= q;  // CH2(S)
  wdot[7] -= q;  // OH
  wdot[15] += q; // CH2O
  dqdci = -k_r * sc[15];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[3] -= dqdci;  // dwdot[CH2(S)]/d[H]
  J[7] -= dqdci;  // dwdot[OH]/d[H]
  J[15] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[7];
  J[120] += dqdci; // dwdot[H]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[127] -= dqdci; // dwdot[OH]/d[CH2(S)]
  J[135] += dqdci; // dwdot[CH2O]/d[CH2(S)]
  dqdci = +k_f * sc[3];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[283] -= dqdci; // dwdot[CH2(S)]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[295] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = -k_r * sc[0];
  J[600] += dqdci; // dwdot[H]/d[CH2O]
  J[603] -= dqdci; // dwdot[CH2(S)]/d[CH2O]
  J[607] -= dqdci; // dwdot[OH]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1567] -= dqdT; // dwdot[OH]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT

  // reaction 125 (elementary): CH2(S) + H2 <=> CH3 + H
  phi_f = sc[1] * sc[3];
  k_f = 70000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[4];
  Kc =
    (kc_fast ? (inv_ge[1] * ge[4] * inv_ge[3] * ge[0])
             : exp(-g_RT[0] + g_RT[1] + g_RT[3] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[3]) + (h_RT[0] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q; // H
  wdot[1] -= q; // H2
  wdot[3] -= q; // CH2(S)
  wdot[4] += q; // CH3
  dqdci = -k_r * sc[4];
  J[0] += dqdci; // dwdot[H]/d[H]
  J[1] -= dqdci; // dwdot[H2]/d[H]
  J[3] -= dqdci; // dwdot[CH2(S)]/d[H]
  J[4] += dqdci; // dwdot[CH3]/d[H]
  dqdci = +k_f * sc[3];
  J[40] += dqdci; // dwdot[H]/d[H2]
  J[41] -= dqdci; // dwdot[H2]/d[H2]
  J[43] -= dqdci; // dwdot[CH2(S)]/d[H2]
  J[44] += dqdci; // dwdot[CH3]/d[H2]
  dqdci = +k_f * sc[1];
  J[120] += dqdci; // dwdot[H]/d[CH2(S)]
  J[121] -= dqdci; // dwdot[H2]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[124] += dqdci; // dwdot[CH3]/d[CH2(S)]
  dqdci = -k_r * sc[0];
  J[160] += dqdci; // dwdot[H]/d[CH3]
  J[161] -= dqdci; // dwdot[H2]/d[CH3]
  J[163] -= dqdci; // dwdot[CH2(S)]/d[CH3]
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1561] -= dqdT; // dwdot[H2]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1564] += dqdT; // dwdot[CH3]/dT

  // reaction 126 (elementary): CH2(S) + O2 <=> CO + H + OH
  phi_f = sc[3] * sc[19];
  k_f = 28000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[0] * sc[7] * sc[11];
  Kc =
    refC * (kc_fast ? (ge[7] * inv_ge[19] * ge[11] * ge[0] * inv_ge[3])
                    : exp(-g_RT[0] + g_RT[3] - g_RT[7] - g_RT[11] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[3] + h_RT[19]) + (h_RT[0] + h_RT[7] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[3] -= q;  // CH2(S)
  wdot[7] += q;  // OH
  wdot[11] += q; // CO
  wdot[19] -= q; // O2
  dqdci = -k_r * sc[7] * sc[11];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[3] -= dqdci;  // dwdot[CH2(S)]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[11] += dqdci; // dwdot[CO]/d[H]
  J[19] -= dqdci; // dwdot[O2]/d[H]
  dqdci = +k_f * sc[19];
  J[120] += dqdci; // dwdot[H]/d[CH2(S)]
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[127] += dqdci; // dwdot[OH]/d[CH2(S)]
  J[131] += dqdci; // dwdot[CO]/d[CH2(S)]
  J[139] -= dqdci; // dwdot[O2]/d[CH2(S)]
  dqdci = -k_r * sc[0] * sc[11];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[283] -= dqdci; // dwdot[CH2(S)]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[299] -= dqdci; // dwdot[O2]/d[OH]
  dqdci = -k_r * sc[0] * sc[7];
  J[440] += dqdci; // dwdot[H]/d[CO]
  J[443] -= dqdci; // dwdot[CH2(S)]/d[CO]
  J[447] += dqdci; // dwdot[OH]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[459] -= dqdci; // dwdot[O2]/d[CO]
  dqdci = +k_f * sc[3];
  J[760] += dqdci; // dwdot[H]/d[O2]
  J[763] -= dqdci; // dwdot[CH2(S)]/d[O2]
  J[767] += dqdci; // dwdot[OH]/d[O2]
  J[771] += dqdci; // dwdot[CO]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1560] += dqdT; // dwdot[H]/dT
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1567] += dqdT; // dwdot[OH]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 127 (elementary): CH2(S) + O2 <=> CO + H2O
  phi_f = sc[3] * sc[19];
  k_f = 12000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[8] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[11] * ge[8] * inv_ge[3])
             : exp(g_RT[3] - g_RT[8] - g_RT[11] + g_RT[19]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[19]) + (h_RT[8] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[3] -= q;  // CH2(S)
  wdot[8] += q;  // H2O
  wdot[11] += q; // CO
  wdot[19] -= q; // O2
  dqdci = +k_f * sc[19];
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[128] += dqdci; // dwdot[H2O]/d[CH2(S)]
  J[131] += dqdci; // dwdot[CO]/d[CH2(S)]
  J[139] -= dqdci; // dwdot[O2]/d[CH2(S)]
  dqdci = -k_r * sc[11];
  J[323] -= dqdci; // dwdot[CH2(S)]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[331] += dqdci; // dwdot[CO]/d[H2O]
  J[339] -= dqdci; // dwdot[O2]/d[H2O]
  dqdci = -k_r * sc[8];
  J[443] -= dqdci; // dwdot[CH2(S)]/d[CO]
  J[448] += dqdci; // dwdot[H2O]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[459] -= dqdci; // dwdot[O2]/d[CO]
  dqdci = +k_f * sc[3];
  J[763] -= dqdci; // dwdot[CH2(S)]/d[O2]
  J[768] += dqdci; // dwdot[H2O]/d[O2]
  J[771] += dqdci; // dwdot[CO]/d[O2]
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1568] += dqdT; // dwdot[H2O]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1579] -= dqdT; // dwdot[O2]/dT

  // reaction 128 (elementary): CH2(S) + CO2 <=> CH2O + CO
  phi_f = sc[3] * sc[22];
  k_f = 14000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[11] * sc[15];
  Kc =
    (kc_fast ? (ge[11] * inv_ge[22] * inv_ge[3] * ge[15])
             : exp(g_RT[3] - g_RT[11] - g_RT[15] + g_RT[22]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[22]) + (h_RT[11] + h_RT[15]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[3] -= q;  // CH2(S)
  wdot[11] += q; // CO
  wdot[15] += q; // CH2O
  wdot[22] -= q; // CO2
  dqdci = +k_f * sc[22];
  J[123] -= dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[131] += dqdci; // dwdot[CO]/d[CH2(S)]
  J[135] += dqdci; // dwdot[CH2O]/d[CH2(S)]
  J[142] -= dqdci; // dwdot[CO2]/d[CH2(S)]
  dqdci = -k_r * sc[15];
  J[443] -= dqdci; // dwdot[CH2(S)]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[455] += dqdci; // dwdot[CH2O]/d[CO]
  J[462] -= dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[11];
  J[603] -= dqdci; // dwdot[CH2(S)]/d[CH2O]
  J[611] += dqdci; // dwdot[CO]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[622] -= dqdci; // dwdot[CO2]/d[CH2O]
  dqdci = +k_f * sc[3];
  J[883] -= dqdci; // dwdot[CH2(S)]/d[CO2]
  J[891] += dqdci; // dwdot[CO]/d[CO2]
  J[895] += dqdci; // dwdot[CH2O]/d[CO2]
  J[902] -= dqdci; // dwdot[CO2]/d[CO2]
  J[1563] -= dqdT; // dwdot[CH2(S)]/dT
  J[1571] += dqdT; // dwdot[CO]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1582] -= dqdT; // dwdot[CO2]/dT

  // reaction 129 (elementary): CH3HCO <=> CH3 + HCO
  phi_f = sc[23];
  k_f = 7e+15 * exp(-(41099.9521789782) * invT);
  dlnkfdT = (41099.9521789782) * invT2;
  phi_r = sc[4] * sc[13];
  Kc = refC * (kc_fast ? (ge[13] * ge[4] * inv_ge[23])
                       : exp(-g_RT[4] - g_RT[13] + g_RT[23]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[23]) + (h_RT[4] + h_RT[13]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[13] += q; // HCO
  wdot[23] -= q; // CH3HCO
  dqdci = -k_r * sc[13];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[173] += dqdci; // dwdot[HCO]/d[CH3]
  J[183] -= dqdci; // dwdot[CH3HCO]/d[CH3]
  dqdci = -k_r * sc[4];
  J[524] += dqdci; // dwdot[CH3]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[543] -= dqdci; // dwdot[CH3HCO]/d[HCO]
  dqdci = +k_f;
  J[924] += dqdci; // dwdot[CH3]/d[CH3HCO]
  J[933] += dqdci; // dwdot[HCO]/d[CH3HCO]
  J[943] -= dqdci; // dwdot[CH3HCO]/d[CH3HCO]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1573] += dqdT; // dwdot[HCO]/dT
  J[1583] -= dqdT; // dwdot[CH3HCO]/dT

  // reaction 130 (elementary): CH3OCH3 <=> CH3 + CH3O
  phi_f = sc[26];
  k_f = 1.69897e+42 * exp(-7.95359 * logT - (46198.8744241078) * invT);
  dlnkfdT = -7.95359 * invT + (46198.8744241078) * invT2;
  phi_r = sc[4] * sc[18];
  Kc = refC * (kc_fast ? (ge[18] * ge[4] * inv_ge[26])
                       : exp(-g_RT[4] - g_RT[18] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[26]) + (h_RT[4] + h_RT[18]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[18] += q; // CH3O
  wdot[26] -= q; // CH3OCH3
  dqdci = -k_r * sc[18];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[178] += dqdci; // dwdot[CH3O]/d[CH3]
  J[186] -= dqdci; // dwdot[CH3OCH3]/d[CH3]
  dqdci = -k_r * sc[4];
  J[724] += dqdci; // dwdot[CH3]/d[CH3O]
  J[738] += dqdci; // dwdot[CH3O]/d[CH3O]
  J[746] -= dqdci; // dwdot[CH3OCH3]/d[CH3O]
  dqdci = +k_f;
  J[1044] += dqdci; // dwdot[CH3]/d[CH3OCH3]
  J[1058] += dqdci; // dwdot[CH3O]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1564] += dqdT;  // dwdot[CH3]/dT
  J[1578] += dqdT;  // dwdot[CH3O]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 131 (elementary): CH3OCH3 + OH <=> CH3OCH2 + H2O
  phi_f = sc[7] * sc[26];
  k_f = 6.71 * (T * T) * exp(-(-316.967919760203) * invT);
  dlnkfdT = 2 * invT + (-316.967919760203) * invT2;
  phi_r = sc[8] * sc[24];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[24] * inv_ge[26] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[24] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[26]) + (h_RT[8] + h_RT[24]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[24] += q; // CH3OCH2
  wdot[26] -= q; // CH3OCH3
  dqdci = +k_f * sc[26];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[304] += dqdci; // dwdot[CH3OCH2]/d[OH]
  J[306] -= dqdci; // dwdot[CH3OCH3]/d[OH]
  dqdci = -k_r * sc[24];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[344] += dqdci; // dwdot[CH3OCH2]/d[H2O]
  J[346] -= dqdci; // dwdot[CH3OCH3]/d[H2O]
  dqdci = -k_r * sc[8];
  J[967] -= dqdci; // dwdot[OH]/d[CH3OCH2]
  J[968] += dqdci; // dwdot[H2O]/d[CH3OCH2]
  J[984] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = +k_f * sc[7];
  J[1047] -= dqdci; // dwdot[OH]/d[CH3OCH3]
  J[1048] += dqdci; // dwdot[H2O]/d[CH3OCH3]
  J[1064] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1567] -= dqdT;  // dwdot[OH]/dT
  J[1568] += dqdT;  // dwdot[H2O]/dT
  J[1584] += dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 132 (elementary): CH3OCH3 + H <=> CH3OCH2 + H2
  phi_f = sc[0] * sc[26];
  k_f = 29.7 * (T * T) * exp(-(2029.79134251596) * invT);
  dlnkfdT = 2 * invT + (2029.79134251596) * invT2;
  phi_r = sc[1] * sc[24];
  Kc =
    (kc_fast ? (ge[1] * ge[24] * inv_ge[26] * inv_ge[0])
             : exp(g_RT[0] - g_RT[1] - g_RT[24] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[26]) + (h_RT[1] + h_RT[24]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[24] += q; // CH3OCH2
  wdot[26] -= q; // CH3OCH3
  dqdci = +k_f * sc[26];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[24] += dqdci; // dwdot[CH3OCH2]/d[H]
  J[26] -= dqdci; // dwdot[CH3OCH3]/d[H]
  dqdci = -k_r * sc[24];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[64] += dqdci; // dwdot[CH3OCH2]/d[H2]
  J[66] -= dqdci; // dwdot[CH3OCH3]/d[H2]
  dqdci = -k_r * sc[1];
  J[960] -= dqdci; // dwdot[H]/d[CH3OCH2]
  J[961] += dqdci; // dwdot[H2]/d[CH3OCH2]
  J[984] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = +k_f * sc[0];
  J[1040] -= dqdci; // dwdot[H]/d[CH3OCH3]
  J[1041] += dqdci; // dwdot[H2]/d[CH3OCH3]
  J[1064] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1560] -= dqdT;  // dwdot[H]/dT
  J[1561] += dqdT;  // dwdot[H2]/dT
  J[1584] += dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 133 (elementary): CH3 + CH3OCH3 <=> CH3OCH2 + CH4
  phi_f = sc[4] * sc[26];
  k_f = 2.68e-05 * exp(3.7779 * logT - (4846.65829298666) * invT);
  dlnkfdT = 3.7779 * invT + (4846.65829298666) * invT2;
  phi_r = sc[6] * sc[24];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[24] * inv_ge[26] * ge[6])
             : exp(g_RT[4] - g_RT[6] - g_RT[24] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[26]) + (h_RT[6] + h_RT[24]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[24] += q; // CH3OCH2
  wdot[26] -= q; // CH3OCH3
  dqdci = +k_f * sc[26];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[184] += dqdci; // dwdot[CH3OCH2]/d[CH3]
  J[186] -= dqdci; // dwdot[CH3OCH3]/d[CH3]
  dqdci = -k_r * sc[24];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[264] += dqdci; // dwdot[CH3OCH2]/d[CH4]
  J[266] -= dqdci; // dwdot[CH3OCH3]/d[CH4]
  dqdci = -k_r * sc[6];
  J[964] -= dqdci; // dwdot[CH3]/d[CH3OCH2]
  J[966] += dqdci; // dwdot[CH4]/d[CH3OCH2]
  J[984] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = +k_f * sc[4];
  J[1044] -= dqdci; // dwdot[CH3]/d[CH3OCH3]
  J[1046] += dqdci; // dwdot[CH4]/d[CH3OCH3]
  J[1064] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1564] -= dqdT;  // dwdot[CH3]/dT
  J[1566] += dqdT;  // dwdot[CH4]/dT
  J[1584] += dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 134 (elementary): CH3OCH3 + O <=> CH3OCH2 + OH
  phi_f = sc[5] * sc[26];
  k_f = 1.855e-09 * exp(5.29 * logT - (-54.8509291513655) * invT);
  dlnkfdT = 5.29 * invT + (-54.8509291513655) * invT2;
  phi_r = sc[7] * sc[24];
  Kc =
    (kc_fast ? (ge[7] * ge[24] * inv_ge[26] * inv_ge[5])
             : exp(g_RT[5] - g_RT[7] - g_RT[24] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[26]) + (h_RT[7] + h_RT[24]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[24] += q; // CH3OCH2
  wdot[26] -= q; // CH3OCH3
  dqdci = +k_f * sc[26];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[224] += dqdci; // dwdot[CH3OCH2]/d[O]
  J[226] -= dqdci; // dwdot[CH3OCH3]/d[O]
  dqdci = -k_r * sc[24];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[304] += dqdci; // dwdot[CH3OCH2]/d[OH]
  J[306] -= dqdci; // dwdot[CH3OCH3]/d[OH]
  dqdci = -k_r * sc[7];
  J[965] -= dqdci; // dwdot[O]/d[CH3OCH2]
  J[967] += dqdci; // dwdot[OH]/d[CH3OCH2]
  J[984] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = +k_f * sc[5];
  J[1045] -= dqdci; // dwdot[O]/d[CH3OCH3]
  J[1047] += dqdci; // dwdot[OH]/d[CH3OCH3]
  J[1064] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1565] -= dqdT;  // dwdot[O]/dT
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1584] += dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 135 (elementary): CH3OCH3 + HO2 <=> CH3OCH2 + H2O2
  phi_f = sc[20] * sc[26];
  k_f = 20000000.0 * exp(-(8303.12230272964) * invT);
  dlnkfdT = (8303.12230272964) * invT2;
  phi_r = sc[21] * sc[24];
  Kc =
    (kc_fast ? (inv_ge[20] * ge[24] * ge[21] * inv_ge[26])
             : exp(g_RT[20] - g_RT[21] - g_RT[24] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[20] + h_RT[26]) + (h_RT[21] + h_RT[24]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  wdot[24] += q; // CH3OCH2
  wdot[26] -= q; // CH3OCH3
  dqdci = +k_f * sc[26];
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  J[824] += dqdci; // dwdot[CH3OCH2]/d[HO2]
  J[826] -= dqdci; // dwdot[CH3OCH3]/d[HO2]
  dqdci = -k_r * sc[24];
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[864] += dqdci; // dwdot[CH3OCH2]/d[H2O2]
  J[866] -= dqdci; // dwdot[CH3OCH3]/d[H2O2]
  dqdci = -k_r * sc[21];
  J[980] -= dqdci; // dwdot[HO2]/d[CH3OCH2]
  J[981] += dqdci; // dwdot[H2O2]/d[CH3OCH2]
  J[984] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = +k_f * sc[20];
  J[1060] -= dqdci; // dwdot[HO2]/d[CH3OCH3]
  J[1061] += dqdci; // dwdot[H2O2]/d[CH3OCH3]
  J[1064] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1580] -= dqdT;  // dwdot[HO2]/dT
  J[1581] += dqdT;  // dwdot[H2O2]/dT
  J[1584] += dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 136 (elementary): CH3OCH3 + O2 <=> CH3OCH2 + HO2
  phi_f = sc[19] * sc[26];
  k_f = 41000000.0 * exp(-(22599.5892494296) * invT);
  dlnkfdT = (22599.5892494296) * invT2;
  phi_r = sc[20] * sc[24];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * ge[24] * inv_ge[26])
             : exp(g_RT[19] - g_RT[20] - g_RT[24] + g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[19] + h_RT[26]) + (h_RT[20] + h_RT[24]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  wdot[24] += q; // CH3OCH2
  wdot[26] -= q; // CH3OCH3
  dqdci = +k_f * sc[26];
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  J[784] += dqdci; // dwdot[CH3OCH2]/d[O2]
  J[786] -= dqdci; // dwdot[CH3OCH3]/d[O2]
  dqdci = -k_r * sc[24];
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[824] += dqdci; // dwdot[CH3OCH2]/d[HO2]
  J[826] -= dqdci; // dwdot[CH3OCH3]/d[HO2]
  dqdci = -k_r * sc[20];
  J[979] -= dqdci; // dwdot[O2]/d[CH3OCH2]
  J[980] += dqdci; // dwdot[HO2]/d[CH3OCH2]
  J[984] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = +k_f * sc[19];
  J[1059] -= dqdci; // dwdot[O2]/d[CH3OCH3]
  J[1060] += dqdci; // dwdot[HO2]/d[CH3OCH3]
  J[1064] += dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] -= dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1579] -= dqdT;  // dwdot[O2]/dT
  J[1580] += dqdT;  // dwdot[HO2]/dT
  J[1584] += dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] -= dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 137 (elementary): CH3OCH2 <=> CH2O + CH3
  phi_f = sc[24];
  k_f = 12000000000000.0 * exp(-(12957.9029875932) * invT);
  dlnkfdT = (12957.9029875932) * invT2;
  phi_r = sc[4] * sc[15];
  Kc = refC * (kc_fast ? (ge[4] * ge[15] * inv_ge[24])
                       : exp(-g_RT[4] - g_RT[15] + g_RT[24]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[24]) + (h_RT[4] + h_RT[15]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[15] += q; // CH2O
  wdot[24] -= q; // CH3OCH2
  dqdci = -k_r * sc[15];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[175] += dqdci; // dwdot[CH2O]/d[CH3]
  J[184] -= dqdci; // dwdot[CH3OCH2]/d[CH3]
  dqdci = -k_r * sc[4];
  J[604] += dqdci; // dwdot[CH3]/d[CH2O]
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[624] -= dqdci; // dwdot[CH3OCH2]/d[CH2O]
  dqdci = +k_f;
  J[964] += dqdci; // dwdot[CH3]/d[CH3OCH2]
  J[975] += dqdci; // dwdot[CH2O]/d[CH3OCH2]
  J[984] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[1564] += dqdT; // dwdot[CH3]/dT
  J[1575] += dqdT; // dwdot[CH2O]/dT
  J[1584] -= dqdT; // dwdot[CH3OCH2]/dT

  // reaction 138 (elementary): CH3O + CH3OCH2 <=> CH2O + CH3OCH3
  phi_f = sc[18] * sc[24];
  k_f = 24100000.0;
  dlnkfdT = 0.0;
  phi_r = sc[15] * sc[26];
  Kc =
    (kc_fast ? (inv_ge[18] * ge[15] * inv_ge[24] * ge[26])
             : exp(-g_RT[15] + g_RT[18] + g_RT[24] - g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[18] + h_RT[24]) + (h_RT[15] + h_RT[26]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[18] -= q; // CH3O
  wdot[24] -= q; // CH3OCH2
  wdot[26] += q; // CH3OCH3
  dqdci = -k_r * sc[26];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] -= dqdci; // dwdot[CH3O]/d[CH2O]
  J[624] -= dqdci; // dwdot[CH3OCH2]/d[CH2O]
  J[626] += dqdci; // dwdot[CH3OCH3]/d[CH2O]
  dqdci = +k_f * sc[24];
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] -= dqdci; // dwdot[CH3O]/d[CH3O]
  J[744] -= dqdci; // dwdot[CH3OCH2]/d[CH3O]
  J[746] += dqdci; // dwdot[CH3OCH3]/d[CH3O]
  dqdci = +k_f * sc[18];
  J[975] += dqdci; // dwdot[CH2O]/d[CH3OCH2]
  J[978] -= dqdci; // dwdot[CH3O]/d[CH3OCH2]
  J[984] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] += dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = -k_r * sc[15];
  J[1055] += dqdci; // dwdot[CH2O]/d[CH3OCH3]
  J[1058] -= dqdci; // dwdot[CH3O]/d[CH3OCH3]
  J[1064] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] += dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1575] += dqdT;  // dwdot[CH2O]/dT
  J[1578] -= dqdT;  // dwdot[CH3O]/dT
  J[1584] -= dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] += dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 139 (elementary): CH2O + CH3OCH2 <=> CH3OCH3 + HCO
  phi_f = sc[15] * sc[24];
  k_f = 0.00549 * exp(2.8 * logT - (2949.87290536977) * invT);
  dlnkfdT = 2.8 * invT + (2949.87290536977) * invT2;
  phi_r = sc[13] * sc[26];
  Kc =
    (kc_fast ? (ge[13] * inv_ge[24] * ge[26] * inv_ge[15])
             : exp(-g_RT[13] + g_RT[15] + g_RT[24] - g_RT[26]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[15] + h_RT[24]) + (h_RT[13] + h_RT[26]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[13] += q; // HCO
  wdot[15] -= q; // CH2O
  wdot[24] -= q; // CH3OCH2
  wdot[26] += q; // CH3OCH3
  dqdci = -k_r * sc[26];
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[535] -= dqdci; // dwdot[CH2O]/d[HCO]
  J[544] -= dqdci; // dwdot[CH3OCH2]/d[HCO]
  J[546] += dqdci; // dwdot[CH3OCH3]/d[HCO]
  dqdci = +k_f * sc[24];
  J[613] += dqdci; // dwdot[HCO]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[624] -= dqdci; // dwdot[CH3OCH2]/d[CH2O]
  J[626] += dqdci; // dwdot[CH3OCH3]/d[CH2O]
  dqdci = +k_f * sc[15];
  J[973] += dqdci; // dwdot[HCO]/d[CH3OCH2]
  J[975] -= dqdci; // dwdot[CH2O]/d[CH3OCH2]
  J[984] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[986] += dqdci; // dwdot[CH3OCH3]/d[CH3OCH2]
  dqdci = -k_r * sc[13];
  J[1053] += dqdci; // dwdot[HCO]/d[CH3OCH3]
  J[1055] -= dqdci; // dwdot[CH2O]/d[CH3OCH3]
  J[1064] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH3]
  J[1066] += dqdci; // dwdot[CH3OCH3]/d[CH3OCH3]
  J[1573] += dqdT;  // dwdot[HCO]/dT
  J[1575] -= dqdT;  // dwdot[CH2O]/dT
  J[1584] -= dqdT;  // dwdot[CH3OCH2]/dT
  J[1586] += dqdT;  // dwdot[CH3OCH3]/dT

  // reaction 140 (elementary): CH3OCH2 + HO2 <=> CH3OCH2O + OH
  phi_f = sc[20] * sc[24];
  k_f = 9000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[7] * sc[30];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[20] * inv_ge[24] * ge[30])
             : exp(-g_RT[7] + g_RT[20] + g_RT[24] - g_RT[30]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[20] + h_RT[24]) + (h_RT[7] + h_RT[30]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;  // OH
  wdot[20] -= q; // HO2
  wdot[24] -= q; // CH3OCH2
  wdot[30] += q; // CH3OCH2O
  dqdci = -k_r * sc[30];
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  J[304] -= dqdci; // dwdot[CH3OCH2]/d[OH]
  J[310] += dqdci; // dwdot[CH3OCH2O]/d[OH]
  dqdci = +k_f * sc[24];
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[824] -= dqdci; // dwdot[CH3OCH2]/d[HO2]
  J[830] += dqdci; // dwdot[CH3OCH2O]/d[HO2]
  dqdci = +k_f * sc[20];
  J[967] += dqdci; // dwdot[OH]/d[CH3OCH2]
  J[980] -= dqdci; // dwdot[HO2]/d[CH3OCH2]
  J[984] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[990] += dqdci; // dwdot[CH3OCH2O]/d[CH3OCH2]
  dqdci = -k_r * sc[7];
  J[1207] += dqdci; // dwdot[OH]/d[CH3OCH2O]
  J[1220] -= dqdci; // dwdot[HO2]/d[CH3OCH2O]
  J[1224] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2O]
  J[1230] += dqdci; // dwdot[CH3OCH2O]/d[CH3OCH2O]
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1580] -= dqdT;  // dwdot[HO2]/dT
  J[1584] -= dqdT;  // dwdot[CH3OCH2]/dT
  J[1590] += dqdT;  // dwdot[CH3OCH2O]/dT

  // reaction 141 (elementary): CH3OCH2O <=> CH3OCHO + H
  phi_f = sc[30];
  k_f = 1.745e+16 * exp(-0.66 * logT - (5897.73293260554) * invT);
  dlnkfdT = -0.66 * invT + (5897.73293260554) * invT2;
  phi_r = sc[0] * sc[29];
  Kc = refC * (kc_fast ? (ge[0] * ge[29] * inv_ge[30])
                       : exp(-g_RT[0] - g_RT[29] + g_RT[30]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[30]) + (h_RT[0] + h_RT[29]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[29] += q; // CH3OCHO
  wdot[30] -= q; // CH3OCH2O
  dqdci = -k_r * sc[29];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[29] += dqdci; // dwdot[CH3OCHO]/d[H]
  J[30] -= dqdci; // dwdot[CH3OCH2O]/d[H]
  dqdci = -k_r * sc[0];
  J[1160] += dqdci; // dwdot[H]/d[CH3OCHO]
  J[1189] += dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1190] -= dqdci; // dwdot[CH3OCH2O]/d[CH3OCHO]
  dqdci = +k_f;
  J[1200] += dqdci; // dwdot[H]/d[CH3OCH2O]
  J[1229] += dqdci; // dwdot[CH3OCHO]/d[CH3OCH2O]
  J[1230] -= dqdci; // dwdot[CH3OCH2O]/d[CH3OCH2O]
  J[1560] += dqdT;  // dwdot[H]/dT
  J[1589] += dqdT;  // dwdot[CH3OCHO]/dT
  J[1590] -= dqdT;  // dwdot[CH3OCH2O]/dT

  // reaction 142 (elementary): CH3OCHO + O2 <=> CH3OCO + HO2
  phi_f = sc[19] * sc[29];
  k_f = 10000000.0 * exp(-(25010.0108148887) * invT);
  dlnkfdT = (25010.0108148887) * invT2;
  phi_r = sc[20] * sc[28];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * ge[28] * inv_ge[29])
             : exp(g_RT[19] - g_RT[20] - g_RT[28] + g_RT[29]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[19] + h_RT[29]) + (h_RT[20] + h_RT[28]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  wdot[28] += q; // CH3OCO
  wdot[29] -= q; // CH3OCHO
  dqdci = +k_f * sc[29];
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  J[788] += dqdci; // dwdot[CH3OCO]/d[O2]
  J[789] -= dqdci; // dwdot[CH3OCHO]/d[O2]
  dqdci = -k_r * sc[28];
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[828] += dqdci; // dwdot[CH3OCO]/d[HO2]
  J[829] -= dqdci; // dwdot[CH3OCHO]/d[HO2]
  dqdci = -k_r * sc[20];
  J[1139] -= dqdci; // dwdot[O2]/d[CH3OCO]
  J[1140] += dqdci; // dwdot[HO2]/d[CH3OCO]
  J[1148] += dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1149] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCO]
  dqdci = +k_f * sc[19];
  J[1179] -= dqdci; // dwdot[O2]/d[CH3OCHO]
  J[1180] += dqdci; // dwdot[HO2]/d[CH3OCHO]
  J[1188] += dqdci; // dwdot[CH3OCO]/d[CH3OCHO]
  J[1189] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1579] -= dqdT;  // dwdot[O2]/dT
  J[1580] += dqdT;  // dwdot[HO2]/dT
  J[1588] += dqdT;  // dwdot[CH3OCO]/dT
  J[1589] -= dqdT;  // dwdot[CH3OCHO]/dT

  // reaction 143 (elementary): CH3OCHO + OH <=> CH3OCO + H2O
  phi_f = sc[7] * sc[29];
  k_f = 23.4 * exp(1.61 * logT - (-17.6126836724568) * invT);
  dlnkfdT = 1.61 * invT + (-17.6126836724568) * invT2;
  phi_r = sc[8] * sc[28];
  Kc =
    (kc_fast ? (inv_ge[7] * ge[28] * inv_ge[29] * ge[8])
             : exp(g_RT[7] - g_RT[8] - g_RT[28] + g_RT[29]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[29]) + (h_RT[8] + h_RT[28]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[28] += q; // CH3OCO
  wdot[29] -= q; // CH3OCHO
  dqdci = +k_f * sc[29];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[308] += dqdci; // dwdot[CH3OCO]/d[OH]
  J[309] -= dqdci; // dwdot[CH3OCHO]/d[OH]
  dqdci = -k_r * sc[28];
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[348] += dqdci; // dwdot[CH3OCO]/d[H2O]
  J[349] -= dqdci; // dwdot[CH3OCHO]/d[H2O]
  dqdci = -k_r * sc[8];
  J[1127] -= dqdci; // dwdot[OH]/d[CH3OCO]
  J[1128] += dqdci; // dwdot[H2O]/d[CH3OCO]
  J[1148] += dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1149] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCO]
  dqdci = +k_f * sc[7];
  J[1167] -= dqdci; // dwdot[OH]/d[CH3OCHO]
  J[1168] += dqdci; // dwdot[H2O]/d[CH3OCHO]
  J[1188] += dqdci; // dwdot[CH3OCO]/d[CH3OCHO]
  J[1189] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1567] -= dqdT;  // dwdot[OH]/dT
  J[1568] += dqdT;  // dwdot[H2O]/dT
  J[1588] += dqdT;  // dwdot[CH3OCO]/dT
  J[1589] -= dqdT;  // dwdot[CH3OCHO]/dT

  // reaction 144 (elementary): CH3OCHO + HO2 <=> CH3OCO + H2O2
  phi_f = sc[20] * sc[29];
  k_f = 1220000.0 * exp(-(8554.73206947902) * invT);
  dlnkfdT = (8554.73206947902) * invT2;
  phi_r = sc[21] * sc[28];
  Kc =
    (kc_fast ? (inv_ge[20] * ge[21] * inv_ge[29] * ge[28])
             : exp(g_RT[20] - g_RT[21] - g_RT[28] + g_RT[29]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[20] + h_RT[29]) + (h_RT[21] + h_RT[28]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  wdot[28] += q; // CH3OCO
  wdot[29] -= q; // CH3OCHO
  dqdci = +k_f * sc[29];
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  J[828] += dqdci; // dwdot[CH3OCO]/d[HO2]
  J[829] -= dqdci; // dwdot[CH3OCHO]/d[HO2]
  dqdci = -k_r * sc[28];
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[868] += dqdci; // dwdot[CH3OCO]/d[H2O2]
  J[869] -= dqdci; // dwdot[CH3OCHO]/d[H2O2]
  dqdci = -k_r * sc[21];
  J[1140] -= dqdci; // dwdot[HO2]/d[CH3OCO]
  J[1141] += dqdci; // dwdot[H2O2]/d[CH3OCO]
  J[1148] += dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1149] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCO]
  dqdci = +k_f * sc[20];
  J[1180] -= dqdci; // dwdot[HO2]/d[CH3OCHO]
  J[1181] += dqdci; // dwdot[H2O2]/d[CH3OCHO]
  J[1188] += dqdci; // dwdot[CH3OCO]/d[CH3OCHO]
  J[1189] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1580] -= dqdT;  // dwdot[HO2]/dT
  J[1581] += dqdT;  // dwdot[H2O2]/dT
  J[1588] += dqdT;  // dwdot[CH3OCO]/dT
  J[1589] -= dqdT;  // dwdot[CH3OCHO]/dT

  // reaction 145 (elementary): CH3OCHO + O <=> CH3OCO + OH
  phi_f = sc[5] * sc[29];
  k_f = 0.235 * exp(2.5 * logT - (1122.17955970225) * invT);
  dlnkfdT = 2.5 * invT + (1122.17955970225) * invT2;
  phi_r = sc[7] * sc[28];
  Kc =
    (kc_fast ? (ge[7] * inv_ge[5] * inv_ge[29] * ge[28])
             : exp(g_RT[5] - g_RT[7] - g_RT[28] + g_RT[29]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[29]) + (h_RT[7] + h_RT[28]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;  // O
  wdot[7] += q;  // OH
  wdot[28] += q; // CH3OCO
  wdot[29] -= q; // CH3OCHO
  dqdci = +k_f * sc[29];
  J[205] -= dqdci; // dwdot[O]/d[O]
  J[207] += dqdci; // dwdot[OH]/d[O]
  J[228] += dqdci; // dwdot[CH3OCO]/d[O]
  J[229] -= dqdci; // dwdot[CH3OCHO]/d[O]
  dqdci = -k_r * sc[28];
  J[285] -= dqdci; // dwdot[O]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[308] += dqdci; // dwdot[CH3OCO]/d[OH]
  J[309] -= dqdci; // dwdot[CH3OCHO]/d[OH]
  dqdci = -k_r * sc[7];
  J[1125] -= dqdci; // dwdot[O]/d[CH3OCO]
  J[1127] += dqdci; // dwdot[OH]/d[CH3OCO]
  J[1148] += dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1149] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCO]
  dqdci = +k_f * sc[5];
  J[1165] -= dqdci; // dwdot[O]/d[CH3OCHO]
  J[1167] += dqdci; // dwdot[OH]/d[CH3OCHO]
  J[1188] += dqdci; // dwdot[CH3OCO]/d[CH3OCHO]
  J[1189] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1565] -= dqdT;  // dwdot[O]/dT
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1588] += dqdT;  // dwdot[CH3OCO]/dT
  J[1589] -= dqdT;  // dwdot[CH3OCHO]/dT

  // reaction 146 (elementary): CH3OCHO + H <=> CH3OCO + H2
  phi_f = sc[0] * sc[29];
  k_f = 4.55 * (T * T) * exp(-(2516.09766749383) * invT);
  dlnkfdT = 2 * invT + (2516.09766749383) * invT2;
  phi_r = sc[1] * sc[28];
  Kc =
    (kc_fast ? (ge[1] * inv_ge[0] * inv_ge[29] * ge[28])
             : exp(g_RT[0] - g_RT[1] - g_RT[28] + g_RT[29]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[29]) + (h_RT[1] + h_RT[28]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[28] += q; // CH3OCO
  wdot[29] -= q; // CH3OCHO
  dqdci = +k_f * sc[29];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[28] += dqdci; // dwdot[CH3OCO]/d[H]
  J[29] -= dqdci; // dwdot[CH3OCHO]/d[H]
  dqdci = -k_r * sc[28];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[68] += dqdci; // dwdot[CH3OCO]/d[H2]
  J[69] -= dqdci; // dwdot[CH3OCHO]/d[H2]
  dqdci = -k_r * sc[1];
  J[1120] -= dqdci; // dwdot[H]/d[CH3OCO]
  J[1121] += dqdci; // dwdot[H2]/d[CH3OCO]
  J[1148] += dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1149] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCO]
  dqdci = +k_f * sc[0];
  J[1160] -= dqdci; // dwdot[H]/d[CH3OCHO]
  J[1161] += dqdci; // dwdot[H2]/d[CH3OCHO]
  J[1188] += dqdci; // dwdot[CH3OCO]/d[CH3OCHO]
  J[1189] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1560] -= dqdT;  // dwdot[H]/dT
  J[1561] += dqdT;  // dwdot[H2]/dT
  J[1588] += dqdT;  // dwdot[CH3OCO]/dT
  J[1589] -= dqdT;  // dwdot[CH3OCHO]/dT

  // reaction 147 (elementary): CH3 + CH3OCHO <=> CH3OCO + CH4
  phi_f = sc[4] * sc[29];
  k_f = 7.55e-07 * exp(3.46 * logT - (2758.14626310674) * invT);
  dlnkfdT = 3.46 * invT + (2758.14626310674) * invT2;
  phi_r = sc[6] * sc[28];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[29] * ge[28])
             : exp(g_RT[4] - g_RT[6] - g_RT[28] + g_RT[29]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[29]) + (h_RT[6] + h_RT[28]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[28] += q; // CH3OCO
  wdot[29] -= q; // CH3OCHO
  dqdci = +k_f * sc[29];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[188] += dqdci; // dwdot[CH3OCO]/d[CH3]
  J[189] -= dqdci; // dwdot[CH3OCHO]/d[CH3]
  dqdci = -k_r * sc[28];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[268] += dqdci; // dwdot[CH3OCO]/d[CH4]
  J[269] -= dqdci; // dwdot[CH3OCHO]/d[CH4]
  dqdci = -k_r * sc[6];
  J[1124] -= dqdci; // dwdot[CH3]/d[CH3OCO]
  J[1126] += dqdci; // dwdot[CH4]/d[CH3OCO]
  J[1148] += dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1149] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCO]
  dqdci = +k_f * sc[4];
  J[1164] -= dqdci; // dwdot[CH3]/d[CH3OCHO]
  J[1166] += dqdci; // dwdot[CH4]/d[CH3OCHO]
  J[1188] += dqdci; // dwdot[CH3OCO]/d[CH3OCHO]
  J[1189] -= dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1564] -= dqdT;  // dwdot[CH3]/dT
  J[1566] += dqdT;  // dwdot[CH4]/dT
  J[1588] += dqdT;  // dwdot[CH3OCO]/dT
  J[1589] -= dqdT;  // dwdot[CH3OCHO]/dT

  // reaction 148 (elementary): CH3OCO <=> CH3O + CO
  phi_f = sc[28];
  k_f = 7451000000000.0 * exp(-1.76 * logT - (8630.21499950383) * invT);
  dlnkfdT = -1.76 * invT + (8630.21499950383) * invT2;
  phi_r = sc[11] * sc[18];
  Kc = refC * (kc_fast ? (ge[18] * ge[11] * inv_ge[28])
                       : exp(-g_RT[11] - g_RT[18] + g_RT[28]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[28]) + (h_RT[11] + h_RT[18]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[11] += q; // CO
  wdot[18] += q; // CH3O
  wdot[28] -= q; // CH3OCO
  dqdci = -k_r * sc[18];
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[458] += dqdci; // dwdot[CH3O]/d[CO]
  J[468] -= dqdci; // dwdot[CH3OCO]/d[CO]
  dqdci = -k_r * sc[11];
  J[731] += dqdci; // dwdot[CO]/d[CH3O]
  J[738] += dqdci; // dwdot[CH3O]/d[CH3O]
  J[748] -= dqdci; // dwdot[CH3OCO]/d[CH3O]
  dqdci = +k_f;
  J[1131] += dqdci; // dwdot[CO]/d[CH3OCO]
  J[1138] += dqdci; // dwdot[CH3O]/d[CH3OCO]
  J[1148] -= dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1571] += dqdT;  // dwdot[CO]/dT
  J[1578] += dqdT;  // dwdot[CH3O]/dT
  J[1588] -= dqdT;  // dwdot[CH3OCO]/dT

  // reaction 149 (elementary): CH3OCO <=> CH3 + CO2
  phi_f = sc[28];
  k_f = 1514000000000.0 * exp(-1.78 * logT - (6954.49395295294) * invT);
  dlnkfdT = -1.78 * invT + (6954.49395295294) * invT2;
  phi_r = sc[4] * sc[22];
  Kc = refC * (kc_fast ? (ge[4] * ge[22] * inv_ge[28])
                       : exp(-g_RT[4] - g_RT[22] + g_RT[28]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[28]) + (h_RT[4] + h_RT[22]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] += q;  // CH3
  wdot[22] += q; // CO2
  wdot[28] -= q; // CH3OCO
  dqdci = -k_r * sc[22];
  J[164] += dqdci; // dwdot[CH3]/d[CH3]
  J[182] += dqdci; // dwdot[CO2]/d[CH3]
  J[188] -= dqdci; // dwdot[CH3OCO]/d[CH3]
  dqdci = -k_r * sc[4];
  J[884] += dqdci; // dwdot[CH3]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[908] -= dqdci; // dwdot[CH3OCO]/d[CO2]
  dqdci = +k_f;
  J[1124] += dqdci; // dwdot[CH3]/d[CH3OCO]
  J[1142] += dqdci; // dwdot[CO2]/d[CH3OCO]
  J[1148] -= dqdci; // dwdot[CH3OCO]/d[CH3OCO]
  J[1564] += dqdT;  // dwdot[CH3]/dT
  J[1582] += dqdT;  // dwdot[CO2]/dT
  J[1588] -= dqdT;  // dwdot[CH3OCO]/dT

  // reaction 150 (elementary): CH3OCH2 + O2 <=> CH3OCH2O2
  phi_f = sc[19] * sc[24];
  k_f = 2000000.0;
  dlnkfdT = 0.0;
  phi_r = sc[34];
  Kc = refCinv * (kc_fast ? (inv_ge[19] * ge[34] * inv_ge[24])
                          : exp(g_RT[19] + g_RT[24] - g_RT[34]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[19] + h_RT[24]) + (h_RT[34]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] -= q; // O2
  wdot[24] -= q; // CH3OCH2
  wdot[34] += q; // CH3OCH2O2
  dqdci = +k_f * sc[24];
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[784] -= dqdci; // dwdot[CH3OCH2]/d[O2]
  J[794] += dqdci; // dwdot[CH3OCH2O2]/d[O2]
  dqdci = +k_f * sc[19];
  J[979] -= dqdci; // dwdot[O2]/d[CH3OCH2]
  J[984] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2]
  J[994] += dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2]
  dqdci = -k_r;
  J[1379] -= dqdci; // dwdot[O2]/d[CH3OCH2O2]
  J[1384] -= dqdci; // dwdot[CH3OCH2]/d[CH3OCH2O2]
  J[1394] += dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2O2]
  J[1579] -= dqdT;  // dwdot[O2]/dT
  J[1584] -= dqdT;  // dwdot[CH3OCH2]/dT
  J[1594] += dqdT;  // dwdot[CH3OCH2O2]/dT

  // reaction 151 (elementary): 2 CH3OCH2O2 <=> 2 CH3OCH2O + O2
  phi_f = (sc[34] * sc[34]);
  k_f = 1.597e+17 * exp(-4.5 * logT);
  dlnkfdT = -4.5 * invT;
  phi_r = sc[19] * (sc[30] * sc[30]);
  Kc = refC * (kc_fast
                 ? (ge[19] * inv_ge[34] * ge[30] * inv_ge[34] * ge[30])
                 : exp(-g_RT[19] - 2.000000 * g_RT[30] + 2.000000 * g_RT[34]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[34]) + (h_RT[19] + 2.000000 * h_RT[30]) -
                    1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] += q;     // O2
  wdot[30] += 2 * q; // CH3OCH2O
  wdot[34] -= 2 * q; // CH3OCH2O2
  dqdci = -k_r * sc[30] * sc[30];
  J[779] += dqdci;      // dwdot[O2]/d[O2]
  J[790] += 2 * dqdci;  // dwdot[CH3OCH2O]/d[O2]
  J[794] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[O2]
  dqdci = -k_r * sc[19] * 2.000000 * sc[30];
  J[1219] += dqdci;      // dwdot[O2]/d[CH3OCH2O]
  J[1230] += 2 * dqdci;  // dwdot[CH3OCH2O]/d[CH3OCH2O]
  J[1234] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2O]
  dqdci = +k_f * 2.000000 * sc[34];
  J[1379] += dqdci;      // dwdot[O2]/d[CH3OCH2O2]
  J[1390] += 2 * dqdci;  // dwdot[CH3OCH2O]/d[CH3OCH2O2]
  J[1394] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2O2]
  J[1579] += dqdT;       // dwdot[O2]/dT
  J[1590] += 2 * dqdT;   // dwdot[CH3OCH2O]/dT
  J[1594] += -2 * dqdT;  // dwdot[CH3OCH2O2]/dT

  // reaction 152 (elementary): 2 CH3OCH2O2 <=> CH3OCH2OH + CH3OCHO + O2
  phi_f = (sc[34] * sc[34]);
  k_f = 6.844e+16 * exp(-4.5 * logT);
  dlnkfdT = -4.5 * invT;
  phi_r = sc[19] * sc[29] * sc[31];
  Kc = refC * (kc_fast
                 ? (ge[19] * inv_ge[34] * ge[29] * inv_ge[34] * ge[31])
                 : exp(-g_RT[19] - g_RT[29] - g_RT[31] + 2.000000 * g_RT[34]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[34]) + (h_RT[19] + h_RT[29] + h_RT[31]) -
                    1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] += q;     // O2
  wdot[29] += q;     // CH3OCHO
  wdot[31] += q;     // CH3OCH2OH
  wdot[34] -= 2 * q; // CH3OCH2O2
  dqdci = -k_r * sc[29] * sc[31];
  J[779] += dqdci;      // dwdot[O2]/d[O2]
  J[789] += dqdci;      // dwdot[CH3OCHO]/d[O2]
  J[791] += dqdci;      // dwdot[CH3OCH2OH]/d[O2]
  J[794] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[O2]
  dqdci = -k_r * sc[19] * sc[31];
  J[1179] += dqdci;      // dwdot[O2]/d[CH3OCHO]
  J[1189] += dqdci;      // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1191] += dqdci;      // dwdot[CH3OCH2OH]/d[CH3OCHO]
  J[1194] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[CH3OCHO]
  dqdci = -k_r * sc[19] * sc[29];
  J[1259] += dqdci;      // dwdot[O2]/d[CH3OCH2OH]
  J[1269] += dqdci;      // dwdot[CH3OCHO]/d[CH3OCH2OH]
  J[1271] += dqdci;      // dwdot[CH3OCH2OH]/d[CH3OCH2OH]
  J[1274] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2OH]
  dqdci = +k_f * 2.000000 * sc[34];
  J[1379] += dqdci;      // dwdot[O2]/d[CH3OCH2O2]
  J[1389] += dqdci;      // dwdot[CH3OCHO]/d[CH3OCH2O2]
  J[1391] += dqdci;      // dwdot[CH3OCH2OH]/d[CH3OCH2O2]
  J[1394] += -2 * dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2O2]
  J[1579] += dqdT;       // dwdot[O2]/dT
  J[1589] += dqdT;       // dwdot[CH3OCHO]/dT
  J[1591] += dqdT;       // dwdot[CH3OCH2OH]/dT
  J[1594] += -2 * dqdT;  // dwdot[CH3OCH2O2]/dT

  // reaction 153 (elementary): CH3OCH2O <=> CH2O + CH3O
  phi_f = sc[30];
  k_f = 9.722e+15 * exp(-1.1 * logT - (10386.4511714145) * invT);
  dlnkfdT = -1.1 * invT + (10386.4511714145) * invT2;
  phi_r = sc[15] * sc[18];
  Kc = refC * (kc_fast ? (ge[18] * inv_ge[30] * ge[15])
                       : exp(-g_RT[15] - g_RT[18] + g_RT[30]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[30]) + (h_RT[15] + h_RT[18]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[15] += q; // CH2O
  wdot[18] += q; // CH3O
  wdot[30] -= q; // CH3OCH2O
  dqdci = -k_r * sc[18];
  J[615] += dqdci; // dwdot[CH2O]/d[CH2O]
  J[618] += dqdci; // dwdot[CH3O]/d[CH2O]
  J[630] -= dqdci; // dwdot[CH3OCH2O]/d[CH2O]
  dqdci = -k_r * sc[15];
  J[735] += dqdci; // dwdot[CH2O]/d[CH3O]
  J[738] += dqdci; // dwdot[CH3O]/d[CH3O]
  J[750] -= dqdci; // dwdot[CH3OCH2O]/d[CH3O]
  dqdci = +k_f;
  J[1215] += dqdci; // dwdot[CH2O]/d[CH3OCH2O]
  J[1218] += dqdci; // dwdot[CH3O]/d[CH3OCH2O]
  J[1230] -= dqdci; // dwdot[CH3OCH2O]/d[CH3OCH2O]
  J[1575] += dqdT;  // dwdot[CH2O]/dT
  J[1578] += dqdT;  // dwdot[CH3O]/dT
  J[1590] -= dqdT;  // dwdot[CH3OCH2O]/dT

  // reaction 154 (elementary): CH3OCH2O + O2 <=> CH3OCHO + HO2
  phi_f = sc[19] * sc[30];
  k_f = 50000.0 * exp(-(251.609766749383) * invT);
  dlnkfdT = (251.609766749383) * invT2;
  phi_r = sc[20] * sc[29];
  Kc =
    (kc_fast ? (inv_ge[19] * ge[20] * inv_ge[30] * ge[29])
             : exp(g_RT[19] - g_RT[20] - g_RT[29] + g_RT[30]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[19] + h_RT[30]) + (h_RT[20] + h_RT[29]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] -= q; // O2
  wdot[20] += q; // HO2
  wdot[29] += q; // CH3OCHO
  wdot[30] -= q; // CH3OCH2O
  dqdci = +k_f * sc[30];
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[780] += dqdci; // dwdot[HO2]/d[O2]
  J[789] += dqdci; // dwdot[CH3OCHO]/d[O2]
  J[790] -= dqdci; // dwdot[CH3OCH2O]/d[O2]
  dqdci = -k_r * sc[29];
  J[819] -= dqdci; // dwdot[O2]/d[HO2]
  J[820] += dqdci; // dwdot[HO2]/d[HO2]
  J[829] += dqdci; // dwdot[CH3OCHO]/d[HO2]
  J[830] -= dqdci; // dwdot[CH3OCH2O]/d[HO2]
  dqdci = -k_r * sc[20];
  J[1179] -= dqdci; // dwdot[O2]/d[CH3OCHO]
  J[1180] += dqdci; // dwdot[HO2]/d[CH3OCHO]
  J[1189] += dqdci; // dwdot[CH3OCHO]/d[CH3OCHO]
  J[1190] -= dqdci; // dwdot[CH3OCH2O]/d[CH3OCHO]
  dqdci = +k_f * sc[19];
  J[1219] -= dqdci; // dwdot[O2]/d[CH3OCH2O]
  J[1220] += dqdci; // dwdot[HO2]/d[CH3OCH2O]
  J[1229] += dqdci; // dwdot[CH3OCHO]/d[CH3OCH2O]
  J[1230] -= dqdci; // dwdot[CH3OCH2O]/d[CH3OCH2O]
  J[1579] -= dqdT;  // dwdot[O2]/dT
  J[1580] += dqdT;  // dwdot[HO2]/dT
  J[1589] += dqdT;  // dwdot[CH3OCHO]/dT
  J[1590] -= dqdT;  // dwdot[CH3OCH2O]/dT

  // reaction 155 (elementary): CH3OCH2O2 <=> CH2OCH2O2H
  phi_f = sc[34];
  k_f = 60000000000.0 * exp(-(10819.2199702235) * invT);
  dlnkfdT = (10819.2199702235) * invT2;
  phi_r = sc[35];
  Kc = (kc_fast ? (ge[35] * inv_ge[34]) : exp(g_RT[34] - g_RT[35]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[34]) + (h_RT[35]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[34] -= q; // CH3OCH2O2
  wdot[35] += q; // CH2OCH2O2H
  dqdci = +k_f;
  J[1394] -= dqdci; // dwdot[CH3OCH2O2]/d[CH3OCH2O2]
  J[1395] += dqdci; // dwdot[CH2OCH2O2H]/d[CH3OCH2O2]
  dqdci = -k_r;
  J[1434] -= dqdci; // dwdot[CH3OCH2O2]/d[CH2OCH2O2H]
  J[1435] += dqdci; // dwdot[CH2OCH2O2H]/d[CH2OCH2O2H]
  J[1594] -= dqdT;  // dwdot[CH3OCH2O2]/dT
  J[1595] += dqdT;  // dwdot[CH2OCH2O2H]/dT

  // reaction 156 (elementary): CH2OCH2O2H <=> 2 CH2O + OH
  phi_f = sc[35];
  k_f = 15000000000000.0 * exp(-(10316.0004367247) * invT);
  dlnkfdT = (10316.0004367247) * invT2;
  phi_r = sc[7] * (sc[15] * sc[15]);
  Kc =
    (refC * refC) * (kc_fast ? (ge[7] * ge[15] * inv_ge[35] * ge[15])
                             : exp(-g_RT[7] - 2.000000 * g_RT[15] + g_RT[35]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[35]) + (h_RT[7] + 2.000000 * h_RT[15]) - 2.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;      // OH
  wdot[15] += 2 * q; // CH2O
  wdot[35] -= q;     // CH2OCH2O2H
  dqdci = -k_r * sc[15] * sc[15];
  J[287] += dqdci;     // dwdot[OH]/d[OH]
  J[295] += 2 * dqdci; // dwdot[CH2O]/d[OH]
  J[315] -= dqdci;     // dwdot[CH2OCH2O2H]/d[OH]
  dqdci = -k_r * sc[7] * 2.000000 * sc[15];
  J[607] += dqdci;     // dwdot[OH]/d[CH2O]
  J[615] += 2 * dqdci; // dwdot[CH2O]/d[CH2O]
  J[635] -= dqdci;     // dwdot[CH2OCH2O2H]/d[CH2O]
  dqdci = +k_f;
  J[1407] += dqdci;     // dwdot[OH]/d[CH2OCH2O2H]
  J[1415] += 2 * dqdci; // dwdot[CH2O]/d[CH2OCH2O2H]
  J[1435] -= dqdci;     // dwdot[CH2OCH2O2H]/d[CH2OCH2O2H]
  J[1567] += dqdT;      // dwdot[OH]/dT
  J[1575] += 2 * dqdT;  // dwdot[CH2O]/dT
  J[1595] -= dqdT;      // dwdot[CH2OCH2O2H]/dT

  // reaction 157 (elementary): CH2OCH2O2H + O2 <=> O2CH2OCH2O2H
  phi_f = sc[19] * sc[35];
  k_f = 700000.0;
  dlnkfdT = 0.0;
  phi_r = sc[37];
  Kc = refCinv * (kc_fast ? (inv_ge[19] * inv_ge[35] * ge[37])
                          : exp(g_RT[19] + g_RT[35] - g_RT[37]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[19] + h_RT[35]) + (h_RT[37]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[19] -= q; // O2
  wdot[35] -= q; // CH2OCH2O2H
  wdot[37] += q; // O2CH2OCH2O2H
  dqdci = +k_f * sc[35];
  J[779] -= dqdci; // dwdot[O2]/d[O2]
  J[795] -= dqdci; // dwdot[CH2OCH2O2H]/d[O2]
  J[797] += dqdci; // dwdot[O2CH2OCH2O2H]/d[O2]
  dqdci = +k_f * sc[19];
  J[1419] -= dqdci; // dwdot[O2]/d[CH2OCH2O2H]
  J[1435] -= dqdci; // dwdot[CH2OCH2O2H]/d[CH2OCH2O2H]
  J[1437] += dqdci; // dwdot[O2CH2OCH2O2H]/d[CH2OCH2O2H]
  dqdci = -k_r;
  J[1499] -= dqdci; // dwdot[O2]/d[O2CH2OCH2O2H]
  J[1515] -= dqdci; // dwdot[CH2OCH2O2H]/d[O2CH2OCH2O2H]
  J[1517] += dqdci; // dwdot[O2CH2OCH2O2H]/d[O2CH2OCH2O2H]
  J[1579] -= dqdT;  // dwdot[O2]/dT
  J[1595] -= dqdT;  // dwdot[CH2OCH2O2H]/dT
  J[1597] += dqdT;  // dwdot[O2CH2OCH2O2H]/dT

  // reaction 158 (elementary): O2CH2OCH2O2H <=> HO2CH2OCHO + OH
  phi_f = sc[37];
  k_f = 40000000000.0 * exp(-(9309.56136972717) * invT);
  dlnkfdT = (9309.56136972717) * invT2;
  phi_r = sc[7] * sc[36];
  Kc = refC * (kc_fast ? (ge[7] * inv_ge[37] * ge[36])
                       : exp(-g_RT[7] - g_RT[36] + g_RT[37]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[37]) + (h_RT[7] + h_RT[36]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;  // OH
  wdot[36] += q; // HO2CH2OCHO
  wdot[37] -= q; // O2CH2OCH2O2H
  dqdci = -k_r * sc[36];
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[316] += dqdci; // dwdot[HO2CH2OCHO]/d[OH]
  J[317] -= dqdci; // dwdot[O2CH2OCH2O2H]/d[OH]
  dqdci = -k_r * sc[7];
  J[1447] += dqdci; // dwdot[OH]/d[HO2CH2OCHO]
  J[1476] += dqdci; // dwdot[HO2CH2OCHO]/d[HO2CH2OCHO]
  J[1477] -= dqdci; // dwdot[O2CH2OCH2O2H]/d[HO2CH2OCHO]
  dqdci = +k_f;
  J[1487] += dqdci; // dwdot[OH]/d[O2CH2OCH2O2H]
  J[1516] += dqdci; // dwdot[HO2CH2OCHO]/d[O2CH2OCH2O2H]
  J[1517] -= dqdci; // dwdot[O2CH2OCH2O2H]/d[O2CH2OCH2O2H]
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1596] += dqdT;  // dwdot[HO2CH2OCHO]/dT
  J[1597] -= dqdT;  // dwdot[O2CH2OCH2O2H]/dT

  // reaction 159 (elementary): HO2CH2OCHO <=> OCH2OCHO + OH
  phi_f = sc[36];
  k_f = 3e+16 * exp(-(20128.7813399506) * invT);
  dlnkfdT = (20128.7813399506) * invT2;
  phi_r = sc[7] * sc[32];
  Kc = refC * (kc_fast ? (ge[7] * ge[32] * inv_ge[36])
                       : exp(-g_RT[7] - g_RT[32] + g_RT[36]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[36]) + (h_RT[7] + h_RT[32]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;  // OH
  wdot[32] += q; // OCH2OCHO
  wdot[36] -= q; // HO2CH2OCHO
  dqdci = -k_r * sc[32];
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[312] += dqdci; // dwdot[OCH2OCHO]/d[OH]
  J[316] -= dqdci; // dwdot[HO2CH2OCHO]/d[OH]
  dqdci = -k_r * sc[7];
  J[1287] += dqdci; // dwdot[OH]/d[OCH2OCHO]
  J[1312] += dqdci; // dwdot[OCH2OCHO]/d[OCH2OCHO]
  J[1316] -= dqdci; // dwdot[HO2CH2OCHO]/d[OCH2OCHO]
  dqdci = +k_f;
  J[1447] += dqdci; // dwdot[OH]/d[HO2CH2OCHO]
  J[1472] += dqdci; // dwdot[OCH2OCHO]/d[HO2CH2OCHO]
  J[1476] -= dqdci; // dwdot[HO2CH2OCHO]/d[HO2CH2OCHO]
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1592] += dqdT;  // dwdot[OCH2OCHO]/dT
  J[1596] -= dqdT;  // dwdot[HO2CH2OCHO]/dT

  // reaction 160 (elementary): OCH2OCHO <=> HOCH2OCO
  phi_f = sc[32];
  k_f = 100000000000.0 * exp(-(7045.07346898272) * invT);
  dlnkfdT = (7045.07346898272) * invT2;
  phi_r = sc[33];
  Kc = (kc_fast ? (inv_ge[32] * ge[33]) : exp(g_RT[32] - g_RT[33]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[32]) + (h_RT[33]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[32] -= q; // OCH2OCHO
  wdot[33] += q; // HOCH2OCO
  dqdci = +k_f;
  J[1312] -= dqdci; // dwdot[OCH2OCHO]/d[OCH2OCHO]
  J[1313] += dqdci; // dwdot[HOCH2OCO]/d[OCH2OCHO]
  dqdci = -k_r;
  J[1352] -= dqdci; // dwdot[OCH2OCHO]/d[HOCH2OCO]
  J[1353] += dqdci; // dwdot[HOCH2OCO]/d[HOCH2OCO]
  J[1592] -= dqdT;  // dwdot[OCH2OCHO]/dT
  J[1593] += dqdT;  // dwdot[HOCH2OCO]/dT

  // reaction 161 (elementary): HOCH2OCO <=> CO + HOCH2O
  phi_f = sc[33];
  k_f = 2.177e+16 * exp(-2.69 * logT - (8655.37597617877) * invT);
  dlnkfdT = -2.69 * invT + (8655.37597617877) * invT2;
  phi_r = sc[11] * sc[27];
  Kc = refC * (kc_fast ? (ge[11] * inv_ge[33] * ge[27])
                       : exp(-g_RT[11] - g_RT[27] + g_RT[33]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[33]) + (h_RT[11] + h_RT[27]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[11] += q; // CO
  wdot[27] += q; // HOCH2O
  wdot[33] -= q; // HOCH2OCO
  dqdci = -k_r * sc[27];
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[467] += dqdci; // dwdot[HOCH2O]/d[CO]
  J[473] -= dqdci; // dwdot[HOCH2OCO]/d[CO]
  dqdci = -k_r * sc[11];
  J[1091] += dqdci; // dwdot[CO]/d[HOCH2O]
  J[1107] += dqdci; // dwdot[HOCH2O]/d[HOCH2O]
  J[1113] -= dqdci; // dwdot[HOCH2OCO]/d[HOCH2O]
  dqdci = +k_f;
  J[1331] += dqdci; // dwdot[CO]/d[HOCH2OCO]
  J[1347] += dqdci; // dwdot[HOCH2O]/d[HOCH2OCO]
  J[1353] -= dqdci; // dwdot[HOCH2OCO]/d[HOCH2OCO]
  J[1571] += dqdT;  // dwdot[CO]/dT
  J[1587] += dqdT;  // dwdot[HOCH2O]/dT
  J[1593] -= dqdT;  // dwdot[HOCH2OCO]/dT

  // reaction 162 (elementary): HOCH2OCO <=> CH2OH + CO2
  phi_f = sc[33];
  k_f = 5.311e+15 * exp(-2.61 * logT - (10471.9984921093) * invT);
  dlnkfdT = -2.61 * invT + (10471.9984921093) * invT2;
  phi_r = sc[17] * sc[22];
  Kc = refC * (kc_fast ? (ge[17] * inv_ge[33] * ge[22])
                       : exp(-g_RT[17] - g_RT[22] + g_RT[33]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[33]) + (h_RT[17] + h_RT[22]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[17] += q; // CH2OH
  wdot[22] += q; // CO2
  wdot[33] -= q; // HOCH2OCO
  dqdci = -k_r * sc[22];
  J[697] += dqdci; // dwdot[CH2OH]/d[CH2OH]
  J[702] += dqdci; // dwdot[CO2]/d[CH2OH]
  J[713] -= dqdci; // dwdot[HOCH2OCO]/d[CH2OH]
  dqdci = -k_r * sc[17];
  J[897] += dqdci; // dwdot[CH2OH]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[913] -= dqdci; // dwdot[HOCH2OCO]/d[CO2]
  dqdci = +k_f;
  J[1337] += dqdci; // dwdot[CH2OH]/d[HOCH2OCO]
  J[1342] += dqdci; // dwdot[CO2]/d[HOCH2OCO]
  J[1353] -= dqdci; // dwdot[HOCH2OCO]/d[HOCH2OCO]
  J[1577] += dqdT;  // dwdot[CH2OH]/dT
  J[1582] += dqdT;  // dwdot[CO2]/dT
  J[1593] -= dqdT;  // dwdot[HOCH2OCO]/dT

  // reaction 163 (elementary): HOCH2O <=> H + HCOOH
  phi_f = sc[27];
  k_f = 100000000000000.0 * exp(-(7497.97104913161) * invT);
  dlnkfdT = (7497.97104913161) * invT2;
  phi_r = sc[0] * sc[25];
  Kc = refC * (kc_fast ? (ge[0] * ge[25] * inv_ge[27])
                       : exp(-g_RT[0] - g_RT[25] + g_RT[27]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[27]) + (h_RT[0] + h_RT[25]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[25] += q; // HCOOH
  wdot[27] -= q; // HOCH2O
  dqdci = -k_r * sc[25];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[25] += dqdci; // dwdot[HCOOH]/d[H]
  J[27] -= dqdci; // dwdot[HOCH2O]/d[H]
  dqdci = -k_r * sc[0];
  J[1000] += dqdci; // dwdot[H]/d[HCOOH]
  J[1025] += dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1027] -= dqdci; // dwdot[HOCH2O]/d[HCOOH]
  dqdci = +k_f;
  J[1080] += dqdci; // dwdot[H]/d[HOCH2O]
  J[1105] += dqdci; // dwdot[HCOOH]/d[HOCH2O]
  J[1107] -= dqdci; // dwdot[HOCH2O]/d[HOCH2O]
  J[1560] += dqdT;  // dwdot[H]/dT
  J[1585] += dqdT;  // dwdot[HCOOH]/dT
  J[1587] -= dqdT;  // dwdot[HOCH2O]/dT

  // reaction 164 (elementary): CH2O + OH <=> HOCH2O
  phi_f = sc[7] * sc[15];
  k_f = 4500000000.0 * exp(-1.11 * logT);
  dlnkfdT = -1.11 * invT;
  phi_r = sc[27];
  Kc = refCinv * (kc_fast ? (inv_ge[7] * inv_ge[15] * ge[27])
                          : exp(g_RT[7] + g_RT[15] - g_RT[27]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[15]) + (h_RT[27]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] -= q;  // OH
  wdot[15] -= q; // CH2O
  wdot[27] += q; // HOCH2O
  dqdci = +k_f * sc[15];
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[295] -= dqdci; // dwdot[CH2O]/d[OH]
  J[307] += dqdci; // dwdot[HOCH2O]/d[OH]
  dqdci = +k_f * sc[7];
  J[607] -= dqdci; // dwdot[OH]/d[CH2O]
  J[615] -= dqdci; // dwdot[CH2O]/d[CH2O]
  J[627] += dqdci; // dwdot[HOCH2O]/d[CH2O]
  dqdci = -k_r;
  J[1087] -= dqdci; // dwdot[OH]/d[HOCH2O]
  J[1095] -= dqdci; // dwdot[CH2O]/d[HOCH2O]
  J[1107] += dqdci; // dwdot[HOCH2O]/d[HOCH2O]
  J[1567] -= dqdT;  // dwdot[OH]/dT
  J[1575] -= dqdT;  // dwdot[CH2O]/dT
  J[1587] += dqdT;  // dwdot[HOCH2O]/dT

  // reaction 167 (elementary): HCOOH <=> HCO + OH
  phi_f = sc[25];
  k_f = 4.593e+18 * exp(-0.46 * logT - (54498.6754779163) * invT);
  dlnkfdT = -0.46 * invT + (54498.6754779163) * invT2;
  phi_r = sc[7] * sc[13];
  Kc = refC * (kc_fast ? (ge[7] * ge[13] * inv_ge[25])
                       : exp(-g_RT[7] - g_RT[13] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[25]) + (h_RT[7] + h_RT[13]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;  // OH
  wdot[13] += q; // HCO
  wdot[25] -= q; // HCOOH
  dqdci = -k_r * sc[13];
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[293] += dqdci; // dwdot[HCO]/d[OH]
  J[305] -= dqdci; // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[7];
  J[527] += dqdci; // dwdot[OH]/d[HCO]
  J[533] += dqdci; // dwdot[HCO]/d[HCO]
  J[545] -= dqdci; // dwdot[HCOOH]/d[HCO]
  dqdci = +k_f;
  J[1007] += dqdci; // dwdot[OH]/d[HCOOH]
  J[1013] += dqdci; // dwdot[HCO]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1573] += dqdT;  // dwdot[HCO]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 168 (elementary): HCOOH + OH <=> CO2 + H + H2O
  phi_f = sc[7] * sc[25];
  k_f = 2.62 * exp(2.06 * logT - (460.949092684869) * invT);
  dlnkfdT = 2.06 * invT + (460.949092684869) * invT2;
  phi_r = sc[0] * sc[8] * sc[22];
  Kc =
    refC * (kc_fast ? (inv_ge[7] * ge[0] * ge[8] * inv_ge[25] * ge[22])
                    : exp(-g_RT[0] + g_RT[7] - g_RT[8] - g_RT[22] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[7] + h_RT[25]) + (h_RT[0] + h_RT[8] + h_RT[22]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] += q;  // H
  wdot[7] -= q;  // OH
  wdot[8] += q;  // H2O
  wdot[22] += q; // CO2
  wdot[25] -= q; // HCOOH
  dqdci = -k_r * sc[8] * sc[22];
  J[0] += dqdci;  // dwdot[H]/d[H]
  J[7] -= dqdci;  // dwdot[OH]/d[H]
  J[8] += dqdci;  // dwdot[H2O]/d[H]
  J[22] += dqdci; // dwdot[CO2]/d[H]
  J[25] -= dqdci; // dwdot[HCOOH]/d[H]
  dqdci = +k_f * sc[25];
  J[280] += dqdci; // dwdot[H]/d[OH]
  J[287] -= dqdci; // dwdot[OH]/d[OH]
  J[288] += dqdci; // dwdot[H2O]/d[OH]
  J[302] += dqdci; // dwdot[CO2]/d[OH]
  J[305] -= dqdci; // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[0] * sc[22];
  J[320] += dqdci; // dwdot[H]/d[H2O]
  J[327] -= dqdci; // dwdot[OH]/d[H2O]
  J[328] += dqdci; // dwdot[H2O]/d[H2O]
  J[342] += dqdci; // dwdot[CO2]/d[H2O]
  J[345] -= dqdci; // dwdot[HCOOH]/d[H2O]
  dqdci = -k_r * sc[0] * sc[8];
  J[880] += dqdci; // dwdot[H]/d[CO2]
  J[887] -= dqdci; // dwdot[OH]/d[CO2]
  J[888] += dqdci; // dwdot[H2O]/d[CO2]
  J[902] += dqdci; // dwdot[CO2]/d[CO2]
  J[905] -= dqdci; // dwdot[HCOOH]/d[CO2]
  dqdci = +k_f * sc[7];
  J[1000] += dqdci; // dwdot[H]/d[HCOOH]
  J[1007] -= dqdci; // dwdot[OH]/d[HCOOH]
  J[1008] += dqdci; // dwdot[H2O]/d[HCOOH]
  J[1022] += dqdci; // dwdot[CO2]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1560] += dqdT;  // dwdot[H]/dT
  J[1567] -= dqdT;  // dwdot[OH]/dT
  J[1568] += dqdT;  // dwdot[H2O]/dT
  J[1582] += dqdT;  // dwdot[CO2]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 171 (elementary): H + HCOOH <=> CO + H2 + OH
  phi_f = sc[0] * sc[25];
  k_f = 60300000.0 * exp(-0.35 * logT - (1503.61996609431) * invT);
  dlnkfdT = -0.35 * invT + (1503.61996609431) * invT2;
  phi_r = sc[1] * sc[7] * sc[11];
  Kc =
    refC * (kc_fast ? (ge[1] * ge[7] * ge[11] * inv_ge[25] * inv_ge[0])
                    : exp(g_RT[0] - g_RT[1] - g_RT[7] - g_RT[11] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[0] + h_RT[25]) + (h_RT[1] + h_RT[7] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[0] -= q;  // H
  wdot[1] += q;  // H2
  wdot[7] += q;  // OH
  wdot[11] += q; // CO
  wdot[25] -= q; // HCOOH
  dqdci = +k_f * sc[25];
  J[0] -= dqdci;  // dwdot[H]/d[H]
  J[1] += dqdci;  // dwdot[H2]/d[H]
  J[7] += dqdci;  // dwdot[OH]/d[H]
  J[11] += dqdci; // dwdot[CO]/d[H]
  J[25] -= dqdci; // dwdot[HCOOH]/d[H]
  dqdci = -k_r * sc[7] * sc[11];
  J[40] -= dqdci; // dwdot[H]/d[H2]
  J[41] += dqdci; // dwdot[H2]/d[H2]
  J[47] += dqdci; // dwdot[OH]/d[H2]
  J[51] += dqdci; // dwdot[CO]/d[H2]
  J[65] -= dqdci; // dwdot[HCOOH]/d[H2]
  dqdci = -k_r * sc[1] * sc[11];
  J[280] -= dqdci; // dwdot[H]/d[OH]
  J[281] += dqdci; // dwdot[H2]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[305] -= dqdci; // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[1] * sc[7];
  J[440] -= dqdci; // dwdot[H]/d[CO]
  J[441] += dqdci; // dwdot[H2]/d[CO]
  J[447] += dqdci; // dwdot[OH]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[465] -= dqdci; // dwdot[HCOOH]/d[CO]
  dqdci = +k_f * sc[0];
  J[1000] -= dqdci; // dwdot[H]/d[HCOOH]
  J[1001] += dqdci; // dwdot[H2]/d[HCOOH]
  J[1007] += dqdci; // dwdot[OH]/d[HCOOH]
  J[1011] += dqdci; // dwdot[CO]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1560] -= dqdT;  // dwdot[H]/dT
  J[1561] += dqdT;  // dwdot[H2]/dT
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1571] += dqdT;  // dwdot[CO]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 172 (elementary): CH3 + HCOOH <=> CH4 + CO + OH
  phi_f = sc[4] * sc[25];
  k_f = 3.9e-13 * exp(5.8 * logT - (1107.08297369728) * invT);
  dlnkfdT = 5.8 * invT + (1107.08297369728) * invT2;
  phi_r = sc[6] * sc[7] * sc[11];
  Kc =
    refC * (kc_fast ? (ge[7] * inv_ge[4] * ge[6] * inv_ge[25] * ge[11])
                    : exp(g_RT[4] - g_RT[6] - g_RT[7] - g_RT[11] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[4] + h_RT[25]) + (h_RT[6] + h_RT[7] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[4] -= q;  // CH3
  wdot[6] += q;  // CH4
  wdot[7] += q;  // OH
  wdot[11] += q; // CO
  wdot[25] -= q; // HCOOH
  dqdci = +k_f * sc[25];
  J[164] -= dqdci; // dwdot[CH3]/d[CH3]
  J[166] += dqdci; // dwdot[CH4]/d[CH3]
  J[167] += dqdci; // dwdot[OH]/d[CH3]
  J[171] += dqdci; // dwdot[CO]/d[CH3]
  J[185] -= dqdci; // dwdot[HCOOH]/d[CH3]
  dqdci = -k_r * sc[7] * sc[11];
  J[244] -= dqdci; // dwdot[CH3]/d[CH4]
  J[246] += dqdci; // dwdot[CH4]/d[CH4]
  J[247] += dqdci; // dwdot[OH]/d[CH4]
  J[251] += dqdci; // dwdot[CO]/d[CH4]
  J[265] -= dqdci; // dwdot[HCOOH]/d[CH4]
  dqdci = -k_r * sc[6] * sc[11];
  J[284] -= dqdci; // dwdot[CH3]/d[OH]
  J[286] += dqdci; // dwdot[CH4]/d[OH]
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[305] -= dqdci; // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[6] * sc[7];
  J[444] -= dqdci; // dwdot[CH3]/d[CO]
  J[446] += dqdci; // dwdot[CH4]/d[CO]
  J[447] += dqdci; // dwdot[OH]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[465] -= dqdci; // dwdot[HCOOH]/d[CO]
  dqdci = +k_f * sc[4];
  J[1004] -= dqdci; // dwdot[CH3]/d[HCOOH]
  J[1006] += dqdci; // dwdot[CH4]/d[HCOOH]
  J[1007] += dqdci; // dwdot[OH]/d[HCOOH]
  J[1011] += dqdci; // dwdot[CO]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1564] -= dqdT;  // dwdot[CH3]/dT
  J[1566] += dqdT;  // dwdot[CH4]/dT
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1571] += dqdT;  // dwdot[CO]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 173 (elementary): HCOOH + HO2 <=> CO + H2O2 + OH
  phi_f = sc[20] * sc[25];
  k_f = 1000000.0 * exp(-(5998.37683930529) * invT);
  dlnkfdT = (5998.37683930529) * invT2;
  phi_r = sc[7] * sc[11] * sc[21];
  Kc = refC * (kc_fast
                 ? (ge[7] * inv_ge[20] * ge[11] * ge[21] * inv_ge[25])
                 : exp(-g_RT[7] - g_RT[11] + g_RT[20] - g_RT[21] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[20] + h_RT[25]) + (h_RT[7] + h_RT[11] + h_RT[21]) -
                    1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[7] += q;  // OH
  wdot[11] += q; // CO
  wdot[20] -= q; // HO2
  wdot[21] += q; // H2O2
  wdot[25] -= q; // HCOOH
  dqdci = -k_r * sc[11] * sc[21];
  J[287] += dqdci; // dwdot[OH]/d[OH]
  J[291] += dqdci; // dwdot[CO]/d[OH]
  J[300] -= dqdci; // dwdot[HO2]/d[OH]
  J[301] += dqdci; // dwdot[H2O2]/d[OH]
  J[305] -= dqdci; // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[7] * sc[21];
  J[447] += dqdci; // dwdot[OH]/d[CO]
  J[451] += dqdci; // dwdot[CO]/d[CO]
  J[460] -= dqdci; // dwdot[HO2]/d[CO]
  J[461] += dqdci; // dwdot[H2O2]/d[CO]
  J[465] -= dqdci; // dwdot[HCOOH]/d[CO]
  dqdci = +k_f * sc[25];
  J[807] += dqdci; // dwdot[OH]/d[HO2]
  J[811] += dqdci; // dwdot[CO]/d[HO2]
  J[820] -= dqdci; // dwdot[HO2]/d[HO2]
  J[821] += dqdci; // dwdot[H2O2]/d[HO2]
  J[825] -= dqdci; // dwdot[HCOOH]/d[HO2]
  dqdci = -k_r * sc[7] * sc[11];
  J[847] += dqdci; // dwdot[OH]/d[H2O2]
  J[851] += dqdci; // dwdot[CO]/d[H2O2]
  J[860] -= dqdci; // dwdot[HO2]/d[H2O2]
  J[861] += dqdci; // dwdot[H2O2]/d[H2O2]
  J[865] -= dqdci; // dwdot[HCOOH]/d[H2O2]
  dqdci = +k_f * sc[20];
  J[1007] += dqdci; // dwdot[OH]/d[HCOOH]
  J[1011] += dqdci; // dwdot[CO]/d[HCOOH]
  J[1020] -= dqdci; // dwdot[HO2]/d[HCOOH]
  J[1021] += dqdci; // dwdot[H2O2]/d[HCOOH]
  J[1025] -= dqdci; // dwdot[HCOOH]/d[HCOOH]
  J[1567] += dqdT;  // dwdot[OH]/dT
  J[1571] += dqdT;  // dwdot[CO]/dT
  J[1580] -= dqdT;  // dwdot[HO2]/dT
  J[1581] += dqdT;  // dwdot[H2O2]/dT
  J[1585] -= dqdT;  // dwdot[HCOOH]/dT

  // reaction 174 (elementary): HCOOH + O <=> CO + 2 OH
  phi_f = sc[5] * sc[25];
  k_f = 1770000000000.0 * exp(-1.9 * logT - (1497.07811215883) * invT);
  dlnkfdT = -1.9 * invT + (1497.07811215883) * invT2;
  phi_r = (sc[7] * sc[7]) * sc[11];
  Kc =
    refC * (kc_fast ? (ge[7] * ge[7] * ge[11] * inv_ge[25] * inv_ge[5])
                    : exp(g_RT[5] - 2.000000 * g_RT[7] - g_RT[11] + g_RT[25]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[5] + h_RT[25]) + (2.000000 * h_RT[7] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  wdot[5] -= q;     // O
  wdot[7] += 2 * q; // OH
  wdot[11] += q;    // CO
  wdot[25] -= q;    // HCOOH
  dqdci = +k_f * sc[25];
  J[205] -= dqdci;     // dwdot[O]/d[O]
  J[207] += 2 * dqdci; // dwdot[OH]/d[O]
  J[211] += dqdci;     // dwdot[CO]/d[O]
  J[225] -= dqdci;     // dwdot[HCOOH]/d[O]
  dqdci = -k_r * 2.000000 * sc[7] * sc[11];
  J[285] -= dqdci;     // dwdot[O]/d[OH]
  J[287] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[291] += dqdci;     // dwdot[CO]/d[OH]
  J[305] -= dqdci;     // dwdot[HCOOH]/d[OH]
  dqdci = -k_r * sc[7] * sc[7];
  J[445] -= dqdci;     // dwdot[O]/d[CO]
  J[447] += 2 * dqdci; // dwdot[OH]/d[CO]
  J[451] += dqdci;     // dwdot[CO]/d[CO]
  J[465] -= dqdci;     // dwdot[HCOOH]/d[CO]
  dqdci = +k_f * sc[5];
  J[1005] -= dqdci;     // dwdot[O]/d[HCOOH]
  J[1007] += 2 * dqdci; // dwdot[OH]/d[HCOOH]
  J[1011] += dqdci;     // dwdot[CO]/d[HCOOH]
  J[1025] -= dqdci;     // dwdot[HCOOH]/d[HCOOH]
  J[1565] -= dqdT;      // dwdot[O]/dT
  J[1567] += 2 * dqdT;  // dwdot[OH]/dT
  J[1571] += dqdT;      // dwdot[CO]/dT
  J[1585] -= dqdT;      // dwdot[HCOOH]/dT

  amrex::Real c_R[39], dcRdT[39], e_RT[39];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 39; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  for (int k = 0; k < 39; ++k) {
    cmix += c_R[k] * sc[k];
    dcmixdT += dcRdT[k] * sc[k];
    ehmix += eh_RT[k] * wdot[k];
    dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[1560 + k];
  }

  amrex::Real cmixinv = 1.0 / cmix;
  amrex::Real tmp1 = ehmix * cmixinv;
  amrex::Real tmp3 = cmixinv * T;
  amrex::Real tmp2 = tmp1 * tmp3;
  amrex::Real dehmixdc;
  // dTdot/d[X]
  for (int k = 0; k < 39; ++k) {
    dehmixdc = 0.0;
    for (int m = 0; m < 39; ++m) {
      dehmixdc += eh_RT[m] * J[k * 40 + m];
    }
    J[k * 40 + 39] = tmp2 * c_R[k] - tmp3 * dehmixdc;
  }
  // dTdot/dT
  J[1599] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
  aJacobian_impl<true>(J, sc, T, HP);
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[39];

  for (int k = 0; k < 39; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 39; k++) {
    J[1560 + k] *= 1.e-6;
    J[k * 40 + 39] *= 1.e6;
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
  aJacobian_impl<false>(J, sc, T, consP);
}

// compute the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT(
  amrex::Real* J,
  const amrex::Real* sc,
  const amrex::Real* Tp,
  const int* consP)
{
  amrex::Real c[39];

  for (int k = 0; k < 39; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 39; k++) {
    J[1560 + k] *= 1.e-6;
    J[k * 40 + 39] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 158;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 30264;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 39;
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
  static constexpr amrex::Real table[39] = {
    1.45000000E+02, 3.80000000E+01, 1.44000000E+02, 1.44000000E+02,
    1.44000000E+02, 8.00000000E+01, 1.41400000E+02, 8.00000000E+01,
    5.72400000E+02, 2.65300000E+02, 2.65300000E+02, 9.81000000E+01,
    2.38400000E+02, 4.98000000E+02, 2.47500000E+02, 4.98000000E+02,
    2.47500000E+02, 4.17000000E+02, 4.17000000E+02, 1.07400000E+02,
    1.07400000E+02, 1.07400000E+02, 2.44000000E+02, 4.36000000E+02,
    3.29400000E+02, 4.70600000E+02, 3.29400000E+02, 4.81800000E+02,
    4.06500000E+02, 4.06500000E+02, 4.70900000E+02, 3.29400000E+02,
    3.29400000E+02, 3.29400000E+02, 3.29400000E+02, 3.29400000E+02,
    3.29400000E+02, 3.29400000E+02, 9.75300000E+01};
  for (int i = 0; i < 39; ++i) {
    EPS[i] = table[i];
  }
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  static constexpr amrex::Real table[39] = {
    2.05000000E+00, 2.92000000E+00, 3.80000000E+00, 3.80000000E+00,
    3.80000000E+00, 2.75000000E+00, 3.74600000E+00, 2.75000000E+00,
    2.60500000E+00, 3.72100000E+00, 3.72100000E+00, 3.65000000E+00,
    3.49600000E+00, 3.59000000E+00, 4.35000000E+00, 3.59000000E+00,
    4.35000000E+00, 3.69000000E+00, 3.69000000E+00, 3.45800000E+00,
    3.45800000E+00, 3.45800000E+00, 3.76300000E+00, 3.97000000E+00,
    4.62400000E+00, 4.41000000E+00, 4.62400000E+00, 3.62600000E+00,
    4.70900000E+00, 4.70900000E+00, 4.86200000E+00, 4.62400000E+00,
    4.62400000E+00, 4.62400000E+00, 4.62400000E+00, 4.62400000E+00,
    4.62400000E+00, 4.62400000E+00, 3.62100000E+00};
  for (int i = 0; i < 39; ++i) {
    SIG[i] = table[i];
  }
}

// the dipole moment in Debye
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetDIP(amrex::Real* DIP)
{
  static constexpr amrex::Real table[39] = {
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    1.84400000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 1.70000000E+00, 1.70000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00};
  for (int i = 0; i < 39; ++i) {
    DIP[i] = table[i];
  }
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  static constexpr amrex::Real table[39] = {
    0.00000000E+00, 7.90000000E-01, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 2.60000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 1.95000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 1.60000000E+00,
    0.00000000E+00, 0.00000000E+00, 2.65000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 1.76000000E+00};
  for (int i = 0; i < 39; ++i) {
    POL[i] = table[i];
  }
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  static constexpr amrex::Real table[39] = {
    0.00000000E+00, 2.80000000E+02, 0.00000000E+00, 0.00000000E+00,
    0.00000000E+00, 0.00000000E+00, 1.30000000E+01, 0.00000000E+00,
    4.00000000E+00, 2.50000000E+00, 1.00000000E+00, 1.80000000E+00,
    1.50000000E+00, 0.00000000E+00, 1.50000000E+00, 2.00000000E+00,
    1.50000000E+00, 2.00000000E+00, 2.00000000E+00, 3.80000000E+00,
    1.00000000E+00, 3.80000000E+00, 2.10000000E+00, 2.00000000E+00,
    1.00000000E+00, 1.50000000E+00, 1.00000000E+00, 1.00000000E+00,
    1.00000000E+00, 1.00000000E+00, 1.00000000E+00, 1.00000000E+00,
    1.00000000E+00, 1.00000000E+00, 1.00000000E+00, 1.00000000E+00,
    1.00000000E+00, 1.00000000E+00, 4.00000000E+00};
  for (int i = 0; i < 39; ++i) {
    ZROT[i] = table[i];
  }
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  static constexpr int table[39] = {0, 1, 1, 1, 1, 0, 2, 1, 2, 1, 2, 1, 2,
                                    2, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 2,
                                    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1};
  for (int i = 0; i < 39; ++i) {
    NLIN[i] = table[i];
  }
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  static constexpr amrex::Real fit[156] = {
    -2.08585663E+01, 3.84825248E+00,  -4.25944930E-01, 1.88895861E-02,
    -1.40437297E+01, 1.09843353E+00,  -6.48262134E-02, 3.08089003E-03,
    -2.07243246E+01, 3.82924279E+00,  -4.23580336E-01, 1.87913322E-02,
    -2.07243246E+01, 3.82924279E+00,  -4.23580336E-01, 1.87913322E-02,
    -2.06896263E+01, 3.82924279E+00,  -4.23580336E-01, 1.87913322E-02,
    -1.52922542E+01, 2.01242513E+00,  -1.85842485E-01, 8.41044628E-03,
    -2.04926100E+01, 3.77960876E+00,  -4.17402748E-01, 1.85342727E-02,
    -1.52617048E+01, 2.01242513E+00,  -1.85842485E-01, 8.41044628E-03,
    -1.03862507E+01, -1.43983260E+00, 4.28570390E-01,  -2.44042384E-02,
    -2.46255452E+01, 5.23489039E+00,  -5.79418882E-01, 2.44353630E-02,
    -2.46065542E+01, 5.23489039E+00,  -5.79418882E-01, 2.44353630E-02,
    -1.69276194E+01, 2.53705775E+00,  -2.55401100E-01, 1.14851556E-02,
    -2.40879355E+01, 5.16556416E+00,  -5.79296264E-01, 2.48020717E-02,
    -1.81822344E+01, 1.97206825E+00,  -6.23130747E-02, -1.76546082E-03,
    -2.45808814E+01, 5.16642604E+00,  -5.76200251E-01, 2.45338933E-02,
    -1.81651608E+01, 1.97206825E+00,  -6.23130747E-02, -1.76546082E-03,
    -2.45638332E+01, 5.16642604E+00,  -5.76200251E-01, 2.45338933E-02,
    -1.87180840E+01, 2.31432590E+00,  -1.23522124E-01, 1.59234074E-03,
    -1.87180840E+01, 2.31432590E+00,  -1.23522124E-01, 1.59234074E-03,
    -1.75192471E+01, 2.83544546E+00,  -2.94814925E-01, 1.32204282E-02,
    -1.75037391E+01, 2.83544546E+00,  -2.94814925E-01, 1.32204282E-02,
    -1.74886977E+01, 2.83544546E+00,  -2.94814925E-01, 1.32204282E-02,
    -2.40686695E+01, 5.17216304E+00,  -5.78292924E-01, 2.46811976E-02,
    -2.09208041E+01, 3.25673572E+00,  -2.54025515E-01, 7.53557485E-03,
    -2.43872515E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -1.97873166E+01, 2.62854621E+00,  -1.59479230E-01, 2.92493084E-03,
    -2.43761899E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -1.88537881E+01, 2.38239557E+00,  -1.22970821E-01, 1.16165342E-03,
    -2.22345184E+01, 3.79869347E+00,  -3.36855836E-01, 1.16301917E-02,
    -2.22260544E+01, 3.79869347E+00,  -3.36855836E-01, 1.16301917E-02,
    -1.98275598E+01, 2.62223759E+00,  -1.58542608E-01, 2.87969787E-03,
    -2.42271447E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -2.41322294E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -2.41322294E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -2.41189743E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -2.41189743E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -2.40300941E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -2.39453247E+01, 4.87223664E+00,  -5.08269343E-01, 2.03631474E-02,
    -1.68857592E+01, 2.52787515E+00,  -2.54282238E-01, 1.14399816E-02};
  for (int i = 0; i < 156; ++i) {
    COFETA[i] = fit[i];
  }
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  static constexpr amrex::Real fit[156] = {
    -1.30868558E+00, 3.84825248E+00,  -4.25944930E-01, 1.88895861E-02,
    6.01891895E+00,  9.21332787E-01,  -8.28218174E-02, 6.80152457E-03,
    1.07747036E+01,  -2.80233726E+00, 5.80753694E-01,  -2.99231163E-02,
    1.84792237E+01,  -6.29982622E+00, 1.10102018E+00,  -5.53590776E-02,
    1.28066176E+01,  -4.10170051E+00, 8.26065723E-01,  -4.36424766E-02,
    1.49306840E+00,  2.01242513E+00,  -1.85842485E-01, 8.41044628E-03,
    1.48011156E+01,  -5.64012814E+00, 1.13928534E+00,  -6.21147522E-02,
    1.23039847E+01,  -2.45598964E+00, 4.23653997E-01,  -1.82397409E-02,
    2.10019125E+01,  -7.95856362E+00, 1.38797383E+00,  -6.94498714E-02,
    -1.12053668E+01, 5.99320678E+00,  -5.90929181E-01, 2.22503782E-02,
    -9.37823210E+00, 4.56799222E+00,  -3.02243665E-01, 5.14096476E-03,
    1.16277982E+01,  -3.03217240E+00, 5.82280589E-01,  -2.92799603E-02,
    -1.13725548E+01, 5.18938237E+00,  -3.47696142E-01, 5.64057474E-03,
    8.89978296E+00,  -3.32820530E+00, 7.91416468E-01,  -4.52436346E-02,
    -7.36658425E+00, 3.36940908E+00,  -9.56372631E-02, -5.86734497E-03,
    8.89381332E+00,  -3.88811040E+00, 9.50608044E-01,  -5.56910723E-02,
    -1.12286570E+01, 4.90888962E+00,  -2.97300456E-01, 3.10446178E-03,
    -3.76969877E+00, 2.10842252E+00,  3.95284912E-02,  -1.04796006E-02,
    -1.57902076E+00, 4.86798865E-01,  3.50616635E-01,  -2.81811468E-02,
    6.10013878E-02,  2.02503447E+00,  -1.46734565E-01, 5.61505088E-03,
    -8.47859424E-02, 1.87669640E+00,  -9.51897206E-02, 2.49393014E-03,
    3.94873850E-01,  1.54053027E+00,  -1.22225054E-02, -3.04711780E-03,
    -1.04072156E+01, 5.47500338E+00,  -5.11601025E-01, 1.77134181E-02,
    -5.97401422E+00, 2.43243743E+00,  7.15028421E-02,  -1.50619625E-02,
    -3.86648195E+00, 1.82992341E+00,  1.17707464E-01,  -1.58143842E-02,
    -1.04120550E+01, 4.30448103E+00,  -2.14149639E-01, -1.14054917E-03,
    -4.72500700E+00, 1.90019070E+00,  1.46481327E-01,  -1.86225814E-02,
    5.75187261E+00,  -2.35857519E+00, 7.19890248E-01,  -4.42566523E-02,
    -1.39277100E+01, 6.35278092E+00,  -5.51589292E-01, 1.61782955E-02,
    -4.73036634E+00, 1.88663612E+00,  1.40925600E-01,  -1.83206349E-02,
    -2.48267344E+00, 8.28843944E-01,  2.96088753E-01,  -2.55388933E-02,
    -5.24634814E+00, 2.33295091E+00,  5.91032055E-02,  -1.35324336E-02,
    -4.49505740E+00, 2.16571635E+00,  6.07371532E-02,  -1.31814676E-02,
    -7.92618358E-01, 6.81149791E-01,  2.56368211E-01,  -2.17197549E-02,
    -1.33301642E+01, 6.04748550E+00,  -4.98643544E-01, 1.37506428E-02,
    -1.73750959E+01, 8.00689543E+00,  -7.98824070E-01, 2.85392862E-02,
    -1.60288516E+01, 7.39981115E+00,  -7.09629417E-01, 2.40871934E-02,
    -2.10731721E+01, 9.64677279E+00,  -1.03587872E+00, 3.98099245E-02,
    1.23482347E+01,  -3.26541674E+00, 6.06290654E-01,  -3.00019967E-02};
  for (int i = 0; i < 156; ++i) {
    COFLAM[i] = fit[i];
  }
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  static constexpr amrex::Real fit[3120] = {
    -1.51342703E+01, 4.37525196E+00, -3.56764268E-01, 1.56223542E-02,
    -1.16334211E+01, 2.86825069E+00, -1.63369994E-01, 7.32687338E-03,
    -1.05896615E+01, 2.31612252E+00, -9.45960373E-02, 4.49786870E-03,
    -1.61377472E+01, 4.36847065E+00, -3.55944878E-01, 1.55892334E-02,
    -1.27087066E+01, 2.86461563E+00, -1.62915391E-01, 7.30794133E-03,
    -1.76473788E+01, 4.36208282E+00, -3.55182641E-01, 1.55588484E-02,
    -1.61377472E+01, 4.36847065E+00, -3.55944878E-01, 1.55892334E-02,
    -1.27087066E+01, 2.86461563E+00, -1.62915391E-01, 7.30794133E-03,
    -1.76473788E+01, 4.36208282E+00, -3.55182641E-01, 1.55588484E-02,
    -1.76473788E+01, 4.36208282E+00, -3.55182641E-01, 1.55588484E-02,
    -1.61399996E+01, 4.36847065E+00, -3.55944878E-01, 1.55892334E-02,
    -1.27129368E+01, 2.86461563E+00, -1.62915391E-01, 7.30794133E-03,
    -1.76644270E+01, 4.36208282E+00, -3.55182641E-01, 1.55588484E-02,
    -1.76644270E+01, 4.36208282E+00, -3.55182641E-01, 1.55588484E-02,
    -1.76820771E+01, 4.36208282E+00, -3.55182641E-01, 1.55588484E-02,
    -1.37111983E+01, 3.61145908E+00, -2.59539788E-01, 1.14807234E-02,
    -1.11509254E+01, 2.39028455E+00, -9.92165402E-02, 4.44994275E-03,
    -1.53331978E+01, 3.59883227E+00, -2.57845939E-01, 1.14048461E-02,
    -1.53331978E+01, 3.59883227E+00, -2.57845939E-01, 1.14048461E-02,
    -1.53513864E+01, 3.59883227E+00, -2.57845939E-01, 1.14048461E-02,
    -1.33171766E+01, 2.95443922E+00, -1.74060053E-01, 7.76770016E-03,
    -1.60754726E+01, 4.35188181E+00, -3.53971009E-01, 1.55107957E-02,
    -1.26725900E+01, 2.85456803E+00, -1.61646695E-01, 7.25452230E-03,
    -1.76178205E+01, 4.34558348E+00, -3.53220865E-01, 1.54809392E-02,
    -1.76178205E+01, 4.34558348E+00, -3.53220865E-01, 1.54809392E-02,
    -1.76360328E+01, 4.34558348E+00, -3.53220865E-01, 1.54809392E-02,
    -1.52663431E+01, 3.56527294E+00, -2.53341584E-01, 1.12029788E-02,
    -1.75870908E+01, 4.32754959E+00, -3.51023681E-01, 1.53910523E-02,
    -1.37129578E+01, 3.61145908E+00, -2.59539788E-01, 1.14807234E-02,
    -1.11542528E+01, 2.39028455E+00, -9.92165402E-02, 4.44994275E-03,
    -1.53472374E+01, 3.59883227E+00, -2.57845939E-01, 1.14048461E-02,
    -1.53472374E+01, 3.59883227E+00, -2.57845939E-01, 1.14048461E-02,
    -1.53659537E+01, 3.59883227E+00, -2.57845939E-01, 1.14048461E-02,
    -1.33322181E+01, 2.95443922E+00, -1.74060053E-01, 7.76770016E-03,
    -1.52814055E+01, 3.56527294E+00, -2.53341584E-01, 1.12029788E-02,
    -1.33477261E+01, 2.95443922E+00, -1.74060053E-01, 7.76770016E-03,
    -1.94927805E+01, 5.57442735E+00, -4.84718902E-01, 2.00567865E-02,
    -1.73031603E+01, 4.70425580E+00, -3.95371956E-01, 1.71254688E-02,
    -2.11972570E+01, 5.58164419E+00, -4.86017986E-01, 2.01278562E-02,
    -2.11972570E+01, 5.58164419E+00, -4.86017986E-01, 2.01278562E-02,
    -2.12164684E+01, 5.58164419E+00, -4.86017986E-01, 2.01278562E-02,
    -1.96150614E+01, 5.24788277E+00, -4.59194365E-01, 1.96231508E-02,
    -2.08974577E+01, 5.36677159E+00, -4.46934477E-01, 1.79776526E-02,
    -1.96310087E+01, 5.24788277E+00, -4.59194365E-01, 1.96231508E-02,
    -1.13650456E+01, 6.94804364E-01, 2.74988998E-01,  -1.75082433E-02,
    -1.80659947E+01, 5.03868290E+00, -4.35008686E-01, 1.86943714E-02,
    -1.41391814E+01, 3.39367225E+00, -2.30756409E-01, 1.02109288E-02,
    -1.97002092E+01, 5.03422776E+00, -4.34600588E-01, 1.86837504E-02,
    -1.97002092E+01, 5.03422776E+00, -4.34600588E-01, 1.86837504E-02,
    -1.97224837E+01, 5.03422776E+00, -4.34600588E-01, 1.86837504E-02,
    -1.75625002E+01, 4.38443872E+00, -3.57872874E-01, 1.56670958E-02,
    -1.96788339E+01, 5.01857768E+00, -4.32944708E-01, 1.86273602E-02,
    -1.75812016E+01, 4.38443872E+00, -3.57872874E-01, 1.56670958E-02,
    -2.02388968E+01, 4.87262980E+00, -3.61605876E-01, 1.34332741E-02,
    -2.14194753E+01, 5.49581572E+00, -4.79103392E-01, 1.99881075E-02,
    -1.80666897E+01, 5.03868290E+00, -4.35008686E-01, 1.86943714E-02,
    -1.41405224E+01, 3.39367225E+00, -2.30756409E-01, 1.02109288E-02,
    -1.97067764E+01, 5.03422776E+00, -4.34600588E-01, 1.86837504E-02,
    -1.97067764E+01, 5.03422776E+00, -4.34600588E-01, 1.86837504E-02,
    -1.97293521E+01, 5.03422776E+00, -4.34600588E-01, 1.86837504E-02,
    -1.75696433E+01, 4.38443872E+00, -3.57872874E-01, 1.56670958E-02,
    -1.96859892E+01, 5.01857768E+00, -4.32944708E-01, 1.86273602E-02,
    -1.75886190E+01, 4.38443872E+00, -3.57872874E-01, 1.56670958E-02,
    -2.02465760E+01, 4.87262980E+00, -3.61605876E-01, 1.34332741E-02,
    -2.14288807E+01, 5.49581572E+00, -4.79103392E-01, 1.99881075E-02,
    -2.14384664E+01, 5.49581572E+00, -4.79103392E-01, 1.99881075E-02,
    -1.46349073E+01, 3.81825550E+00, -2.85463497E-01, 1.25669249E-02,
    -1.18750393E+01, 2.55019472E+00, -1.21211861E-01, 5.46193972E-03,
    -1.62857358E+01, 3.81274930E+00, -2.84804843E-01, 1.25407031E-02,
    -1.62857358E+01, 3.81274930E+00, -2.84804843E-01, 1.25407031E-02,
    -1.63085863E+01, 3.81274930E+00, -2.84804843E-01, 1.25407031E-02,
    -1.42744601E+01, 3.15675598E+00, -2.00437308E-01, 8.91480430E-03,
    -1.62739989E+01, 3.79862027E+00, -2.83123946E-01, 1.24742222E-02,
    -1.42936865E+01, 3.15675598E+00, -2.00437308E-01, 8.91480430E-03,
    -2.09829519E+01, 5.50157509E+00, -4.79814210E-01, 2.00177098E-02,
    -1.84569737E+01, 4.53996714E+00, -3.74948552E-01, 1.62768933E-02,
    -1.84667256E+01, 4.53996714E+00, -3.74948552E-01, 1.62768933E-02,
    -1.52557325E+01, 3.36757047E+00, -2.27802273E-01, 1.01021122E-02,
    -1.77244464E+01, 4.95867563E+00, -4.26996522E-01, 1.84454216E-02,
    -1.38744582E+01, 3.32562159E+00, -2.22693747E-01, 9.89524006E-03,
    -1.93975989E+01, 4.95787933E+00, -4.27097710E-01, 1.84583637E-02,
    -1.93975989E+01, 4.95787933E+00, -4.27097710E-01, 1.84583637E-02,
    -1.94204616E+01, 4.95787933E+00, -4.27097710E-01, 1.84583637E-02,
    -1.72120755E+01, 4.28201288E+00, -3.45580663E-01, 1.51737862E-02,
    -1.94070370E+01, 4.95504052E+00, -4.27252640E-01, 1.84869320E-02,
    -1.72313131E+01, 4.28201288E+00, -3.45580663E-01, 1.51737862E-02,
    -2.05226517E+01, 5.06273365E+00, -3.92764313E-01, 1.50432316E-02,
    -2.11024081E+01, 5.41948702E+00, -4.72498533E-01, 1.98375397E-02,
    -2.11121675E+01, 5.41948702E+00, -4.72498533E-01, 1.98375397E-02,
    -1.82152357E+01, 4.48347217E+00, -3.69867148E-01, 1.61529417E-02,
    -2.10191007E+01, 5.44189318E+00, -4.79664940E-01, 2.03245969E-02,
    -1.96955143E+01, 5.54152920E+00, -4.84760331E-01, 2.02246494E-02,
    -1.64261555E+01, 4.27299343E+00, -3.44466967E-01, 1.51277229E-02,
    -2.13389830E+01, 5.52953027E+00, -4.83280939E-01, 2.01629970E-02,
    -2.13389830E+01, 5.52953027E+00, -4.83280939E-01, 2.01629970E-02,
    -2.13621077E+01, 5.52953027E+00, -4.83280939E-01, 2.01629970E-02,
    -1.95546531E+01, 5.07861876E+00, -4.39559083E-01, 1.88658927E-02,
    -2.12774836E+01, 5.49664377E+00, -4.79204584E-01, 1.99922727E-02,
    -1.95741303E+01, 5.07861876E+00, -4.39559083E-01, 1.88658927E-02,
    -1.64804266E+01, 3.02200260E+00, -7.67528710E-02, -6.76520365E-04,
    -2.10752794E+01, 5.10900197E+00, -4.00495102E-01, 1.54461225E-02,
    -2.10851989E+01, 5.10900197E+00, -4.00495102E-01, 1.54461225E-02,
    -2.07634970E+01, 5.34953976E+00, -4.71568118E-01, 2.01284570E-02,
    -2.12734806E+01, 5.25471771E+00, -4.25165961E-01, 1.67430439E-02,
    -1.79882007E+01, 3.53977251E+00, -1.55063807E-01, 3.15789240E-03,
    -1.80636587E+01, 4.96930707E+00, -4.27297041E-01, 1.84128231E-02,
    -1.42098709E+01, 3.35624565E+00, -2.26537227E-01, 1.00561787E-02,
    -1.96637203E+01, 4.96288128E+00, -4.26605597E-01, 1.83887911E-02,
    -1.96637203E+01, 4.96288128E+00, -4.26605597E-01, 1.83887911E-02,
    -1.96868566E+01, 4.96288128E+00, -4.26605597E-01, 1.83887911E-02,
    -1.75758276E+01, 4.31691976E+00, -3.49714489E-01, 1.53369654E-02,
    -1.96735647E+01, 4.95958084E+00, -4.26733912E-01, 1.84180205E-02,
    -1.75953155E+01, 4.31691976E+00, -3.49714489E-01, 1.53369654E-02,
    -2.06823999E+01, 5.00117680E+00, -3.82632550E-01, 1.45189531E-02,
    -2.14190121E+01, 5.44117214E+00, -4.74074380E-01, 1.98546026E-02,
    -2.14289388E+01, 5.44117214E+00, -4.74074380E-01, 1.98546026E-02,
    -1.85355684E+01, 4.51113079E+00, -3.72886654E-01, 1.62600689E-02,
    -2.12931065E+01, 5.44380363E+00, -4.78629972E-01, 2.02272675E-02,
    -2.14094918E+01, 5.19643362E+00, -4.15432491E-01, 1.62343543E-02,
    -2.15125317E+01, 5.43167088E+00, -4.75502093E-01, 2.00273608E-02,
    -1.96960781E+01, 5.54152920E+00, -4.84760331E-01, 2.02246494E-02,
    -1.64272471E+01, 4.27299343E+00, -3.44466967E-01, 1.51277229E-02,
    -2.13444830E+01, 5.52953027E+00, -4.83280939E-01, 2.01629970E-02,
    -2.13444830E+01, 5.52953027E+00, -4.83280939E-01, 2.01629970E-02,
    -2.13678695E+01, 5.52953027E+00, -4.83280939E-01, 2.01629970E-02,
    -1.95606545E+01, 5.07861876E+00, -4.39559083E-01, 1.88658927E-02,
    -2.12834957E+01, 5.49664377E+00, -4.79204584E-01, 1.99922727E-02,
    -1.95803716E+01, 5.07861876E+00, -4.39559083E-01, 1.88658927E-02,
    -1.64868976E+01, 3.02200260E+00, -7.67528710E-02, -6.76520365E-04,
    -2.10832816E+01, 5.10900197E+00, -4.00495102E-01, 1.54461225E-02,
    -2.10933627E+01, 5.10900197E+00, -4.00495102E-01, 1.54461225E-02,
    -2.07718101E+01, 5.34953976E+00, -4.71568118E-01, 2.01284570E-02,
    -2.12818004E+01, 5.25471771E+00, -4.25165961E-01, 1.67430439E-02,
    -1.79966647E+01, 3.53977251E+00, -1.55063807E-01, 3.15789240E-03,
    -2.14179622E+01, 5.19643362E+00, -4.15432491E-01, 1.62343543E-02,
    -1.80052744E+01, 3.53977251E+00, -1.55063807E-01, 3.15789240E-03,
    -1.80642209E+01, 4.96930707E+00, -4.27297041E-01, 1.84128231E-02,
    -1.42109594E+01, 3.35624565E+00, -2.26537227E-01, 1.00561787E-02,
    -1.96692065E+01, 4.96288128E+00, -4.26605597E-01, 1.83887911E-02,
    -1.96692065E+01, 4.96288128E+00, -4.26605597E-01, 1.83887911E-02,
    -1.96926042E+01, 4.96288128E+00, -4.26605597E-01, 1.83887911E-02,
    -1.75818143E+01, 4.31691976E+00, -3.49714489E-01, 1.53369654E-02,
    -1.96795621E+01, 4.95958084E+00, -4.26733912E-01, 1.84180205E-02,
    -1.76015416E+01, 4.31691976E+00, -3.49714489E-01, 1.53369654E-02,
    -2.06888553E+01, 5.00117680E+00, -3.82632550E-01, 1.45189531E-02,
    -2.14269960E+01, 5.44117214E+00, -4.74074380E-01, 1.98546026E-02,
    -2.14370841E+01, 5.44117214E+00, -4.74074380E-01, 1.98546026E-02,
    -1.85438628E+01, 4.51113079E+00, -3.72886654E-01, 1.62600689E-02,
    -2.13014076E+01, 5.44380363E+00, -4.78629972E-01, 2.02272675E-02,
    -2.14179368E+01, 5.19643362E+00, -4.15432491E-01, 1.62343543E-02,
    -2.15209831E+01, 5.43167088E+00, -4.75502093E-01, 2.00273608E-02,
    -2.14265527E+01, 5.19643362E+00, -4.15432491E-01, 1.62343543E-02,
    -2.15295799E+01, 5.43167088E+00, -4.75502093E-01, 2.00273608E-02,
    -1.93259466E+01, 5.43451545E+00, -4.76403287E-01, 2.00884662E-02,
    -1.61660376E+01, 4.16646001E+00, -3.30802751E-01, 1.45404452E-02,
    -2.10048455E+01, 5.43738563E+00, -4.77075802E-01, 2.01300911E-02,
    -2.10048455E+01, 5.43738563E+00, -4.77075802E-01, 2.01300911E-02,
    -2.10284823E+01, 5.43738563E+00, -4.77075802E-01, 2.01300911E-02,
    -1.91591570E+01, 4.94510275E+00, -4.26133003E-01, 1.84452340E-02,
    -2.10676726E+01, 5.42900561E+00, -4.73297332E-01, 1.98541457E-02,
    -1.91791038E+01, 4.94510275E+00, -4.26133003E-01, 1.84452340E-02,
    -1.55804484E+01, 2.56718886E+00, -9.42721605E-03, -3.82387127E-03,
    -2.13790890E+01, 5.29059160E+00, -4.32888780E-01, 1.71984244E-02,
    -2.13893262E+01, 5.29059160E+00, -4.32888780E-01, 1.71984244E-02,
    -2.04130836E+01, 5.21372451E+00, -4.55298354E-01, 1.94755399E-02,
    -2.14641342E+01, 5.38908276E+00, -4.51296950E-01, 1.82265053E-02,
    -1.93284041E+01, 4.16284681E+00, -2.49303170E-01, 7.76719043E-03,
    -2.16666760E+01, 5.36052071E+00, -4.45725390E-01, 1.79089947E-02,
    -1.93371547E+01, 4.16284681E+00, -2.49303170E-01, 7.76719043E-03,
    -2.16754072E+01, 5.36052071E+00, -4.45725390E-01, 1.79089947E-02,
    -1.86689880E+01, 3.87635989E+00, -2.10409457E-01, 6.02921524E-03,
    -1.93259466E+01, 5.43451545E+00, -4.76403287E-01, 2.00884662E-02,
    -1.61660376E+01, 4.16646001E+00, -3.30802751E-01, 1.45404452E-02,
    -2.10048455E+01, 5.43738563E+00, -4.77075802E-01, 2.01300911E-02,
    -2.10048455E+01, 5.43738563E+00, -4.77075802E-01, 2.01300911E-02,
    -2.10284823E+01, 5.43738563E+00, -4.77075802E-01, 2.01300911E-02,
    -1.91591570E+01, 4.94510275E+00, -4.26133003E-01, 1.84452340E-02,
    -2.10676726E+01, 5.42900561E+00, -4.73297332E-01, 1.98541457E-02,
    -1.91791038E+01, 4.94510275E+00, -4.26133003E-01, 1.84452340E-02,
    -1.55804484E+01, 2.56718886E+00, -9.42721605E-03, -3.82387127E-03,
    -2.13790890E+01, 5.29059160E+00, -4.32888780E-01, 1.71984244E-02,
    -2.13893262E+01, 5.29059160E+00, -4.32888780E-01, 1.71984244E-02,
    -2.04130836E+01, 5.21372451E+00, -4.55298354E-01, 1.94755399E-02,
    -2.14641342E+01, 5.38908276E+00, -4.51296950E-01, 1.82265053E-02,
    -1.93284041E+01, 4.16284681E+00, -2.49303170E-01, 7.76719043E-03,
    -2.16666760E+01, 5.36052071E+00, -4.45725390E-01, 1.79089947E-02,
    -1.93371547E+01, 4.16284681E+00, -2.49303170E-01, 7.76719043E-03,
    -2.16754072E+01, 5.36052071E+00, -4.45725390E-01, 1.79089947E-02,
    -1.86689880E+01, 3.87635989E+00, -2.10409457E-01, 6.02921524E-03,
    -1.86689880E+01, 3.87635989E+00, -2.10409457E-01, 6.02921524E-03,
    -1.48946649E+01, 3.94051912E+00, -3.01126189E-01, 1.32375048E-02,
    -1.20076278E+01, 2.62210887E+00, -1.30752427E-01, 5.88395799E-03,
    -1.65669123E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.65669123E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.65907783E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.45541686E+01, 3.28097277E+00, -2.17046005E-01, 9.65649581E-03,
    -1.65184825E+01, 3.89850407E+00, -2.95608891E-01, 1.29951981E-02,
    -1.45743261E+01, 3.28097277E+00, -2.17046005E-01, 9.65649581E-03,
    -2.12461166E+01, 5.60527508E+00, -4.92206046E-01, 2.05189436E-02,
    -1.87934716E+01, 4.66952176E+00, -3.90903024E-01, 1.69326287E-02,
    -1.88038530E+01, 4.66952176E+00, -3.90903024E-01, 1.69326287E-02,
    -1.54643467E+01, 3.45088447E+00, -2.38174261E-01, 1.05317298E-02,
    -1.83573373E+01, 4.52988510E+00, -3.73999653E-01, 1.62512962E-02,
    -2.09802269E+01, 5.42141771E+00, -4.78790126E-01, 2.03581425E-02,
    -1.86843833E+01, 4.55617532E+00, -3.76630553E-01, 1.63316122E-02,
    -2.09891079E+01, 5.42141771E+00, -4.78790126E-01, 2.03581425E-02,
    -1.86932448E+01, 4.55617532E+00, -3.76630553E-01, 1.63316122E-02,
    -2.07351692E+01, 5.33330449E+00, -4.69635332E-01, 2.00514354E-02,
    -2.07351692E+01, 5.33330449E+00, -4.69635332E-01, 2.00514354E-02,
    -1.58284122E+01, 3.60117328E+00, -2.58160015E-01, 1.14189167E-02,
    -1.48951314E+01, 3.94051912E+00, -3.01126189E-01, 1.32375048E-02,
    -1.20085337E+01, 2.62210887E+00, -1.30752427E-01, 5.88395799E-03,
    -1.65715879E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.65715879E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.65956836E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.45592847E+01, 3.28097277E+00, -2.17046005E-01, 9.65649581E-03,
    -1.65236080E+01, 3.89850407E+00, -2.95608891E-01, 1.29951981E-02,
    -1.45796537E+01, 3.28097277E+00, -2.17046005E-01, 9.65649581E-03,
    -2.06813371E+01, 5.43091508E+00, -4.75258233E-01, 2.00107534E-02,
    -1.88003699E+01, 4.66952176E+00, -3.90903024E-01, 1.69326287E-02,
    -1.88108970E+01, 4.66952176E+00, -3.90903024E-01, 1.69326287E-02,
    -1.54715256E+01, 3.45088447E+00, -2.38174261E-01, 1.05317298E-02,
    -1.83645223E+01, 4.52988510E+00, -3.73999653E-01, 1.62512962E-02,
    -2.09875422E+01, 5.42141771E+00, -4.78790126E-01, 2.03581425E-02,
    -1.86917045E+01, 4.55617532E+00, -3.76630553E-01, 1.63316122E-02,
    -2.09965553E+01, 5.42141771E+00, -4.78790126E-01, 2.03581425E-02,
    -1.87006979E+01, 4.55617532E+00, -3.76630553E-01, 1.63316122E-02,
    -2.04393995E+01, 5.22424284E+00, -4.56507108E-01, 1.95215745E-02,
    -2.04393995E+01, 5.22424284E+00, -4.56507108E-01, 1.95215745E-02,
    -1.58361060E+01, 3.60117328E+00, -2.58160015E-01, 1.14189167E-02,
    -1.58439201E+01, 3.60117328E+00, -2.58160015E-01, 1.14189167E-02,
    -1.48955707E+01, 3.94051912E+00, -3.01126189E-01, 1.32375048E-02,
    -1.20093874E+01, 2.62210887E+00, -1.30752427E-01, 5.88395799E-03,
    -1.65760267E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.65760267E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.66003426E+01, 3.92903957E+00, -2.99620136E-01, 1.31714229E-02,
    -1.45641458E+01, 3.28097277E+00, -2.17046005E-01, 9.65649581E-03,
    -1.65284782E+01, 3.89850407E+00, -2.95608891E-01, 1.29951981E-02,
    -1.45847180E+01, 3.28097277E+00, -2.17046005E-01, 9.65649581E-03,
    -2.06865965E+01, 5.43091508E+00, -4.75258233E-01, 2.00107534E-02,
    -1.88069474E+01, 4.66952176E+00, -3.90903024E-01, 1.69326287E-02,
    -1.88176154E+01, 4.66952176E+00, -3.90903024E-01, 1.69326287E-02,
    -1.54783744E+01, 3.45088447E+00, -2.38174261E-01, 1.05317298E-02,
    -1.83713769E+01, 4.52988510E+00, -3.73999653E-01, 1.62512962E-02,
    -2.09945231E+01, 5.42141771E+00, -4.78790126E-01, 2.03581425E-02,
    -1.86986911E+01, 4.55617532E+00, -3.76630553E-01, 1.63316122E-02,
    -2.10036641E+01, 5.42141771E+00, -4.78790126E-01, 2.03581425E-02,
    -1.87078121E+01, 4.55617532E+00, -3.76630553E-01, 1.63316122E-02,
    -2.04466322E+01, 5.22424284E+00, -4.56507108E-01, 1.95215745E-02,
    -2.04466322E+01, 5.22424284E+00, -4.56507108E-01, 1.95215745E-02,
    -1.58434536E+01, 3.60117328E+00, -2.58160015E-01, 1.14189167E-02,
    -1.58513843E+01, 3.60117328E+00, -2.58160015E-01, 1.14189167E-02,
    -1.58589616E+01, 3.60117328E+00, -2.58160015E-01, 1.14189167E-02,
    -1.78451794E+01, 4.96014048E+00, -4.26455454E-01, 1.83909948E-02,
    -1.40203618E+01, 3.34452601E+00, -2.25066899E-01, 9.99464110E-03,
    -1.95548936E+01, 4.95970609E+00, -4.26620973E-01, 1.84076189E-02,
    -1.95548936E+01, 4.95970609E+00, -4.26620973E-01, 1.84076189E-02,
    -1.95809822E+01, 4.95970609E+00, -4.26620973E-01, 1.84076189E-02,
    -1.74287451E+01, 4.30350630E+00, -3.48121211E-01, 1.52738480E-02,
    -1.95744715E+01, 4.95843832E+00, -4.27022400E-01, 1.84489141E-02,
    -1.74509654E+01, 4.30350630E+00, -3.48121211E-01, 1.52738480E-02,
    -1.99078785E+01, 4.65052112E+00, -3.26054854E-01, 1.16208112E-02,
    -2.13261850E+01, 5.43416168E+00, -4.73652031E-01, 1.98564961E-02,
    -2.13380322E+01, 5.43416168E+00, -4.73652031E-01, 1.98564961E-02,
    -1.84423731E+01, 4.50093347E+00, -3.71788256E-01, 1.62218781E-02,
    -2.12181061E+01, 5.44415053E+00, -4.79175507E-01, 2.02713771E-02,
    -2.13833275E+01, 5.21698116E+00, -4.18902340E-01, 1.64168018E-02,
    -2.14611005E+01, 5.43496304E+00, -4.76515430E-01, 2.00955788E-02,
    -2.13935468E+01, 5.21698116E+00, -4.18902340E-01, 1.64168018E-02,
    -2.14712985E+01, 5.43496304E+00, -4.76515430E-01, 2.00955788E-02,
    -2.15269717E+01, 5.30546124E+00, -4.35774850E-01, 1.73622828E-02,
    -2.15269717E+01, 5.30546124E+00, -4.35774850E-01, 1.73622828E-02,
    -1.85902454E+01, 4.54483440E+00, -3.75437354E-01, 1.62919127E-02,
    -1.85991660E+01, 4.54483440E+00, -3.75437354E-01, 1.62919127E-02,
    -1.86077057E+01, 4.54483440E+00, -3.75437354E-01, 1.62919127E-02,
    -2.14279768E+01, 5.44136466E+00, -4.77961234E-01, 2.01837835E-02,
    -1.94297237E+01, 5.41916138E+00, -4.72469636E-01, 1.98368380E-02,
    -1.60056345E+01, 4.06724502E+00, -3.17976185E-01, 1.39862667E-02,
    -2.11304450E+01, 5.42217607E+00, -4.73177766E-01, 1.98808686E-02,
    -2.11304450E+01, 5.42217607E+00, -4.73177766E-01, 1.98808686E-02,
    -2.11565402E+01, 5.42217607E+00, -4.73177766E-01, 1.98808686E-02,
    -1.93618617E+01, 4.95949702E+00, -4.26830077E-01, 1.84267271E-02,
    -2.11690646E+01, 5.43028751E+00, -4.75060695E-01, 1.99973812E-02,
    -1.93840881E+01, 4.95949702E+00, -4.26830077E-01, 1.84267271E-02,
    -1.76912360E+01, 3.51243934E+00, -1.50950128E-01, 2.95678573E-03,
    -2.15396246E+01, 5.27912509E+00, -4.29574060E-01, 1.69827357E-02,
    -2.15514762E+01, 5.27912509E+00, -4.29574060E-01, 1.69827357E-02,
    -2.04365204E+01, 5.16808697E+00, -4.50007914E-01, 1.92718790E-02,
    -2.15785286E+01, 5.35488655E+00, -4.44636253E-01, 1.78471643E-02,
    -1.92223935E+01, 4.03515238E+00, -2.29728403E-01, 6.80239066E-03,
    -2.17415457E+01, 5.31142960E+00, -4.36857852E-01, 1.74218476E-02,
    -1.92326170E+01, 4.03515238E+00, -2.29728403E-01, 6.80239066E-03,
    -2.17517478E+01, 5.31142960E+00, -4.36857852E-01, 1.74218476E-02,
    -2.01068871E+01, 4.46176637E+00, -2.96142891E-01, 1.01081247E-02,
    -2.01068871E+01, 4.46176637E+00, -2.96142891E-01, 1.01081247E-02,
    -2.07474882E+01, 5.27799131E+00, -4.62769382E-01, 1.97652595E-02,
    -2.07564125E+01, 5.27799131E+00, -4.62769382E-01, 1.97652595E-02,
    -2.07649559E+01, 5.27799131E+00, -4.62769382E-01, 1.97652595E-02,
    -2.17415432E+01, 5.33122645E+00, -4.40290510E-01, 1.76062939E-02,
    -2.00341095E+01, 4.34141868E+00, -2.77482896E-01, 9.17953839E-03,
    -1.91635773E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52741265E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.07876938E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.07876938E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08139344E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84204328E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07345755E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.84427954E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96160172E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20139098E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.20258619E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.97589586E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.20778976E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.06812505E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.22930447E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.06915665E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23033393E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.13826197E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.13826197E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -1.99760988E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -1.99851087E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -1.99937355E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.22753960E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.14211281E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.20708574E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.97404480E+01, 5.46221544E+00, -4.75543771E-01, 1.98662611E-02,
    -1.64626083E+01, 4.19332450E+00, -3.34265507E-01, 1.46898416E-02,
    -2.13991965E+01, 5.45841179E+00, -4.75274613E-01, 1.98638305E-02,
    -2.13991965E+01, 5.45841179E+00, -4.75274613E-01, 1.98638305E-02,
    -2.14255718E+01, 5.45841179E+00, -4.75274613E-01, 1.98638305E-02,
    -1.96964945E+01, 5.02271356E+00, -4.33424048E-01, 1.86458224E-02,
    -2.13969472E+01, 5.44837493E+00, -4.74567193E-01, 1.98577002E-02,
    -1.97189833E+01, 5.02271356E+00, -4.33424048E-01, 1.86458224E-02,
    -1.72052074E+01, 3.21466238E+00, -1.05893564E-01, 7.47883022E-04,
    -2.15000778E+01, 5.18059956E+00, -4.12686704E-01, 1.60879100E-02,
    -2.15121235E+01, 5.18059956E+00, -4.12686704E-01, 1.60879100E-02,
    -2.08174159E+01, 5.25586966E+00, -4.60080390E-01, 1.96556080E-02,
    -2.16088884E+01, 5.28357621E+00, -4.31352655E-01, 1.71068372E-02,
    -1.88174620E+01, 3.78124363E+00, -1.91314157E-01, 4.92489150E-03,
    -2.18333543E+01, 5.27263435E+00, -4.28403775E-01, 1.69191657E-02,
    -1.88278642E+01, 3.78124363E+00, -1.91314157E-01, 4.92489150E-03,
    -2.18437350E+01, 5.27263435E+00, -4.28403775E-01, 1.69191657E-02,
    -1.98420409E+01, 4.26642975E+00, -2.65714427E-01, 8.58972244E-03,
    -1.98420409E+01, 4.26642975E+00, -2.65714427E-01, 8.58972244E-03,
    -2.11723117E+01, 5.38229705E+00, -4.75134292E-01, 2.02562212E-02,
    -2.11814014E+01, 5.38229705E+00, -4.75134292E-01, 2.02562212E-02,
    -2.11901059E+01, 5.38229705E+00, -4.75134292E-01, 2.02562212E-02,
    -2.18236448E+01, 5.28334559E+00, -4.30436481E-01, 1.70323609E-02,
    -1.98481881E+01, 4.18228842E+00, -2.52423398E-01, 7.92455028E-03,
    -2.12408338E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -1.95432480E+01, 3.97459255E+00, -2.20535223E-01, 6.35258621E-03,
    -1.91638168E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52745952E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.07902976E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.07902976E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08166790E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84233076E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07374561E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.84458021E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96191516E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20179324E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.20299823E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.97631699E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.20821130E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.06855544E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.22973526E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.06959605E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23077372E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.13871014E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.13871014E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -1.99806623E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -1.99897556E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -1.99984636E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.22808309E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.14265657E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.20763576E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.12463925E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.20819190E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.95561268E+01, 5.48501205E+00, -4.77854031E-01, 1.99399590E-02,
    -1.63331015E+01, 4.22970357E+00, -3.38957139E-01, 1.48924208E-02,
    -2.12621467E+01, 5.47564477E+00, -4.76797662E-01, 1.99005801E-02,
    -2.12621467E+01, 5.47564477E+00, -4.76797662E-01, 1.99005801E-02,
    -2.12886583E+01, 5.47564477E+00, -4.76797662E-01, 1.99005801E-02,
    -1.95247096E+01, 5.03996849E+00, -4.35127690E-01, 1.86975427E-02,
    -2.12487902E+01, 5.46132508E+00, -4.75480702E-01, 1.98656859E-02,
    -1.95473263E+01, 5.03996849E+00, -4.35127690E-01, 1.86975427E-02,
    -1.67810958E+01, 3.12383576E+00, -9.21803835E-02, 7.69609937E-05,
    -2.12581866E+01, 5.15313880E+00, -4.07951438E-01, 1.58371051E-02,
    -2.12703274E+01, 5.15313880E+00, -4.07951438E-01, 1.58371051E-02,
    -2.07248881E+01, 5.29468390E+00, -4.64841116E-01, 1.98516139E-02,
    -2.14250844E+01, 5.28334013E+00, -4.30424238E-01, 1.70313784E-02,
    -1.83984557E+01, 3.67904417E+00, -1.76001195E-01, 4.17949964E-03,
    -2.16127374E+01, 5.24750326E+00, -4.23969976E-01, 1.66807898E-02,
    -1.84089457E+01, 3.67904417E+00, -1.76001195E-01, 4.17949964E-03,
    -2.16232059E+01, 5.24750326E+00, -4.23969976E-01, 1.66807898E-02,
    -1.95525316E+01, 4.21928055E+00, -2.58308002E-01, 8.22007910E-03,
    -1.95525316E+01, 4.21928055E+00, -2.58308002E-01, 8.22007910E-03,
    -2.10476257E+01, 5.40924647E+00, -4.78199242E-01, 2.03724405E-02,
    -2.10567967E+01, 5.40924647E+00, -4.78199242E-01, 2.03724405E-02,
    -2.10655805E+01, 5.40924647E+00, -4.78199242E-01, 2.03724405E-02,
    -2.16026961E+01, 5.26383935E+00, -4.26821109E-01, 1.68332783E-02,
    -1.95792192E+01, 4.14045353E+00, -2.45772299E-01, 7.59065246E-03,
    -2.09647963E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -1.92055368E+01, 3.89882926E+00, -2.09076796E-01, 5.79321458E-03,
    -2.09704149E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -1.88325460E+01, 3.81575546E+00, -1.96524129E-01, 5.17950561E-03,
    -1.96605325E+01, 5.44390879E+00, -4.78681014E-01, 2.02310061E-02,
    -1.58564517E+01, 3.92703678E+00, -2.99357271E-01, 1.31598843E-02,
    -2.13349276E+01, 5.44437627E+00, -4.78987312E-01, 2.02543113E-02,
    -2.13349276E+01, 5.44437627E+00, -4.78987312E-01, 2.02543113E-02,
    -2.13627757E+01, 5.44437627E+00, -4.78987312E-01, 2.02543113E-02,
    -1.94225751E+01, 4.90087265E+00, -4.20480077E-01, 1.82024072E-02,
    -2.13583488E+01, 5.44326232E+00, -4.79466762E-01, 2.03006395E-02,
    -1.94464531E+01, 4.90087265E+00, -4.20480077E-01, 1.82024072E-02,
    -1.85654427E+01, 3.80725927E+00, -1.95241261E-01, 5.11680555E-03,
    -2.17844638E+01, 5.31208361E+00, -4.36976132E-01, 1.74283418E-02,
    -2.17975660E+01, 5.31208361E+00, -4.36976132E-01, 1.74283418E-02,
    -2.04165410E+01, 5.07982743E+00, -4.39700643E-01, 1.88714125E-02,
    -2.18953938E+01, 5.41571690E+00, -4.56086310E-01, 1.84883865E-02,
    -1.97944274E+01, 4.20365126E+00, -2.55862039E-01, 8.09828986E-03,
    -2.20583283E+01, 5.38061379E+00, -4.49616370E-01, 1.81300594E-02,
    -1.98058103E+01, 4.20365126E+00, -2.55862039E-01, 8.09828986E-03,
    -2.20696887E+01, 5.38061379E+00, -4.49616370E-01, 1.81300594E-02,
    -2.06598853E+01, 4.62439017E+00, -3.21864332E-01, 1.14071871E-02,
    -2.06598853E+01, 4.62439017E+00, -3.21864332E-01, 1.14071871E-02,
    -2.07456201E+01, 5.19351583E+00, -4.52964856E-01, 1.93861398E-02,
    -2.07556226E+01, 5.19351583E+00, -4.52964856E-01, 1.93861398E-02,
    -2.07652185E+01, 5.19351583E+00, -4.52964856E-01, 1.93861398E-02,
    -2.20651730E+01, 5.39134583E+00, -4.51708926E-01, 1.82491810E-02,
    -2.06487102E+01, 4.52713295E+00, -3.06345965E-01, 1.06186523E-02,
    -2.18427808E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.03614645E+01, 4.32608482E+00, -2.75075445E-01, 9.05874587E-03,
    -2.18490243E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.00792502E+01, 4.27030808E+00, -2.66325576E-01, 8.62028377E-03,
    -2.11798640E+01, 4.67987325E+00, -3.30743837E-01, 1.18594482E-02,
    -1.96606734E+01, 5.44390879E+00, -4.78681014E-01, 2.02310061E-02,
    -1.58567289E+01, 3.92703678E+00, -2.99357271E-01, 1.31598843E-02,
    -2.13365413E+01, 5.44437627E+00, -4.78987312E-01, 2.02543113E-02,
    -2.13365413E+01, 5.44437627E+00, -4.78987312E-01, 2.02543113E-02,
    -2.13644820E+01, 5.44437627E+00, -4.78987312E-01, 2.02543113E-02,
    -1.94243677E+01, 4.90087265E+00, -4.20480077E-01, 1.82024072E-02,
    -2.13601452E+01, 5.44326232E+00, -4.79466762E-01, 2.03006395E-02,
    -1.94483335E+01, 4.90087265E+00, -4.20480077E-01, 1.82024072E-02,
    -1.85674087E+01, 3.80725927E+00, -1.95241261E-01, 5.11680555E-03,
    -2.17870389E+01, 5.31208361E+00, -4.36976132E-01, 1.74283418E-02,
    -2.18002096E+01, 5.31208361E+00, -4.36976132E-01, 1.74283418E-02,
    -2.04192487E+01, 5.07982743E+00, -4.39700643E-01, 1.88714125E-02,
    -2.18981044E+01, 5.41571690E+00, -4.56086310E-01, 1.84883865E-02,
    -1.97972006E+01, 4.20365126E+00, -2.55862039E-01, 8.09828986E-03,
    -2.20611044E+01, 5.38061379E+00, -4.49616370E-01, 1.81300594E-02,
    -1.98086476E+01, 4.20365126E+00, -2.55862039E-01, 8.09828986E-03,
    -2.20725287E+01, 5.38061379E+00, -4.49616370E-01, 1.81300594E-02,
    -2.06627852E+01, 4.62439017E+00, -3.21864332E-01, 1.14071871E-02,
    -2.06627852E+01, 4.62439017E+00, -3.21864332E-01, 1.14071871E-02,
    -2.07485786E+01, 5.19351583E+00, -4.52964856E-01, 1.93861398E-02,
    -2.07586410E+01, 5.19351583E+00, -4.52964856E-01, 1.93861398E-02,
    -2.07682956E+01, 5.19351583E+00, -4.52964856E-01, 1.93861398E-02,
    -2.20687701E+01, 5.39134583E+00, -4.51708926E-01, 1.82491810E-02,
    -2.06523093E+01, 4.52713295E+00, -3.06345965E-01, 1.06186523E-02,
    -2.18464267E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.03651545E+01, 4.32608482E+00, -2.75075445E-01, 9.05874587E-03,
    -2.18527163E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.00829853E+01, 4.27030808E+00, -2.66325576E-01, 8.62028377E-03,
    -2.11840781E+01, 4.67987325E+00, -3.30743837E-01, 1.18594482E-02,
    -2.11883280E+01, 4.67987325E+00, -3.30743837E-01, 1.18594482E-02,
    -1.98797357E+01, 5.46256559E+00, -4.75568585E-01, 1.98664885E-02,
    -1.65901006E+01, 4.19431621E+00, -3.34393460E-01, 1.46953685E-02,
    -2.15373843E+01, 5.45876219E+00, -4.75299379E-01, 1.98640516E-02,
    -2.15373843E+01, 5.45876219E+00, -4.75299379E-01, 1.98640516E-02,
    -2.15654152E+01, 5.45876219E+00, -4.75299379E-01, 1.98640516E-02,
    -1.98536423E+01, 5.02333828E+00, -4.33493464E-01, 1.86483582E-02,
    -2.15390955E+01, 5.44872677E+00, -4.74591938E-01, 1.98579095E-02,
    -1.98776937E+01, 5.02333828E+00, -4.33493464E-01, 1.86483582E-02,
    -1.73608074E+01, 3.21218848E+00, -1.05519949E-01, 7.29599824E-04,
    -2.16536086E+01, 5.17980284E+00, -4.12548995E-01, 1.60805788E-02,
    -2.16668463E+01, 5.17980284E+00, -4.12548995E-01, 1.60805788E-02,
    -2.09775124E+01, 5.25655620E+00, -4.60157482E-01, 1.96584711E-02,
    -2.17689547E+01, 5.28329384E+00, -4.31288080E-01, 1.71029249E-02,
    -1.89725631E+01, 3.77892276E+00, -1.90963897E-01, 4.90777622E-03,
    -2.19832215E+01, 5.27203347E+00, -4.28295535E-01, 1.69132887E-02,
    -1.89840727E+01, 3.77892276E+00, -1.90963897E-01, 4.90777622E-03,
    -2.19947084E+01, 5.27203347E+00, -4.28295535E-01, 1.69132887E-02,
    -2.00004810E+01, 4.26517951E+00, -2.65517478E-01, 8.57987573E-03,
    -2.00004810E+01, 4.26517951E+00, -2.65517478E-01, 8.57987573E-03,
    -2.13391410E+01, 5.38290005E+00, -4.75199578E-01, 2.02585433E-02,
    -2.13492621E+01, 5.38290005E+00, -4.75199578E-01, 2.02585433E-02,
    -2.13589741E+01, 5.38290005E+00, -4.75199578E-01, 2.02585433E-02,
    -2.19959787E+01, 5.28333374E+00, -4.30410625E-01, 1.70302875E-02,
    -2.00156238E+01, 4.18129326E+00, -2.52262973E-01, 7.91643994E-03,
    -2.14003316E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -1.97047982E+01, 3.97260722E+00, -2.20234380E-01, 6.33788482E-03,
    -2.14066663E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -1.93768152E+01, 3.89661053E+00, -2.08741327E-01, 5.77680853E-03,
    -2.05296540E+01, 4.32452820E+00, -2.74831084E-01, 9.04648333E-03,
    -2.05339391E+01, 4.32452820E+00, -2.74831084E-01, 9.04648333E-03,
    -1.98714990E+01, 3.97060295E+00, -2.19930957E-01, 6.32306784E-03,
    -1.91665840E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52800281E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08213231E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08213231E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08494417E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84576843E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07719054E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.84818190E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96567623E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20667828E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.20800860E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98144431E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.21334390E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.07380212E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23498708E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.07495920E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23614189E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.14418698E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.14418698E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.00364928E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00466714E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00564396E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.23481314E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.14939030E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.21445294E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.13153465E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.21509084E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.10401709E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.19272296E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.19315494E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.14861161E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.22309642E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.91679675E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52827551E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08375185E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08375185E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08665902E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84757229E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07899842E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.85007668E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96765980E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20930074E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.21070371E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98420748E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.21611013E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.07663500E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23782297E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.07786036E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23904600E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.14715504E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.14715504E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.00668006E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00776221E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00880206E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.23853492E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.15311434E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.21822827E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.13535817E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.21891654E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.10789014E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.19712584E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.19759777E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.15309377E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.22761730E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23258795E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.91679675E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52827551E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08375185E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08375185E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08665902E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84757229E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07899842E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.85007668E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96765980E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20930074E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.21070371E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98420748E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.21611013E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.07663500E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23782297E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.07786036E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23904600E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.14715504E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.14715504E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.00668006E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00776221E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00880206E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.23853492E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.15311434E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.21822827E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.13535817E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.21891654E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.10789014E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.19712584E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.19759777E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.15309377E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.22761730E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23258795E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23258795E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.91681409E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52830975E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08395828E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08395828E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08687783E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84780269E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07922934E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.85031895E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96791367E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20963884E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.21105146E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98456429E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.21646735E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.07700110E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23818948E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.07823558E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23942162E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.14753921E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.14753921E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.00707262E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00816340E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00921172E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.23902082E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.15360055E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.21872146E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.13585794E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.21941660E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.10839667E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.19770519E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.19818264E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.15368409E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.22821298E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23324631E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23324631E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23391346E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.91681409E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52830975E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08395828E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08395828E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08687783E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84780269E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.07922934E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.85031895E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96791367E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.20963884E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.21105146E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98456429E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.21646735E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.07700110E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23818948E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.07823558E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.23942162E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.14753921E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.14753921E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.00707262E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00816340E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.00921172E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.23902082E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.15360055E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.21872146E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.13585794E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.21941660E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.10839667E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.19770519E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.19818264E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.15368409E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.22821298E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23324631E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23324631E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23391346E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23391346E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.91691934E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52851778E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08522825E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08522825E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08822520E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.84922262E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.08065255E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.85181327E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.96948092E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.21173887E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.21321299E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98678360E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.21868928E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.07927977E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.24047072E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.08057257E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.24176112E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.14993348E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.14993348E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.00952076E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.01066690E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.01176964E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.24207203E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.15665377E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.22182016E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.13899947E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.22256007E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.11158231E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.20136871E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.20188264E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.15742007E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.23198444E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23743438E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23743438E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23816024E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.23816024E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.24280148E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.91700387E+01, 5.31325582E+00, -4.67142078E-01, 1.99473373E-02,
    -1.52868517E+01, 3.72931069E+00, -2.75157223E-01, 1.21727302E-02,
    -2.08627009E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08627009E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -2.08933212E+01, 5.30103810E+00, -4.65629351E-01, 1.98844564E-02,
    -1.85039072E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -2.08182342E+01, 5.26801515E+00, -4.61522091E-01, 1.97128699E-02,
    -1.85304426E+01, 4.54906216E+00, -3.75874232E-01, 1.63060248E-02,
    -1.97077372E+01, 4.36108374E+00, -2.80571053E-01, 9.33442632E-03,
    -2.21348841E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -2.21501583E+01, 5.52347224E+00, -4.75459866E-01, 1.95476971E-02,
    -1.98863662E+01, 4.88998134E+00, -4.19091394E-01, 1.81429140E-02,
    -2.22054458E+01, 5.60510522E+00, -4.91045180E-01, 2.04241781E-02,
    -2.08118448E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.24237766E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.08252815E+01, 4.69673527E+00, -3.33433172E-01, 1.19962021E-02,
    -2.24371891E+01, 5.59360788E+00, -4.88135183E-01, 2.02425263E-02,
    -2.15193916E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.15193916E+01, 5.05291656E+00, -3.91133913E-01, 1.49585496E-02,
    -2.01157363E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.01276839E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.01391901E+01, 4.96013476E+00, -4.26456904E-01, 1.83911510E-02,
    -2.24465994E+01, 5.59948159E+00, -4.89443513E-01, 2.03205160E-02,
    -2.15924348E+01, 4.98206837E+00, -3.79401650E-01, 1.43491271E-02,
    -2.22445071E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.14166856E+01, 4.82473278E+00, -3.53930058E-01, 1.30412479E-02,
    -2.22523091E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.11429116E+01, 4.77179452E+00, -3.45439552E-01, 1.26078841E-02,
    -2.20451250E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.20505998E+01, 5.09022522E+00, -3.97348048E-01, 1.52818307E-02,
    -2.16063052E+01, 4.82312580E+00, -3.53674550E-01, 1.30282601E-02,
    -2.23522759E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.24106489E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.24106489E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.24184584E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.24184584E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.24686052E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -2.25127842E+01, 5.30560999E+00, -4.35801926E-01, 1.73637743E-02,
    -1.46113457E+01, 3.81361512E+00, -2.84908341E-01, 1.25448204E-02,
    -1.18543517E+01, 2.54563932E+00, -1.20604244E-01, 5.43490114E-03,
    -1.62647134E+01, 3.80815771E+00, -2.84256403E-01, 1.25189049E-02,
    -1.62647134E+01, 3.80815771E+00, -2.84256403E-01, 1.25189049E-02,
    -1.62875650E+01, 3.80815771E+00, -2.84256403E-01, 1.25189049E-02,
    -1.42445698E+01, 3.14858591E+00, -1.99344350E-01, 8.86603040E-03,
    -1.62535442E+01, 3.79431712E+00, -2.82619708E-01, 1.24546631E-02,
    -1.42637972E+01, 3.14858591E+00, -1.99344350E-01, 8.86603040E-03,
    -2.08806383E+01, 5.46941770E+00, -4.76092871E-01, 1.98741919E-02,
    -1.84363413E+01, 4.53613893E+00, -3.74576766E-01, 1.62661784E-02,
    -1.84460939E+01, 4.53613893E+00, -3.74576766E-01, 1.62661784E-02,
    -1.52397441E+01, 3.36506893E+00, -2.27537812E-01, 1.00932793E-02,
    -1.81932875E+01, 4.47893241E+00, -3.69360588E-01, 1.61343960E-02,
    -2.07368383E+01, 5.34346270E+00, -4.70898659E-01, 2.01041963E-02,
    -1.85153684E+01, 4.50700700E+00, -3.72444820E-01, 1.62448320E-02,
    -2.07451520E+01, 5.34346270E+00, -4.70898659E-01, 2.01041963E-02,
    -1.85236634E+01, 4.50700700E+00, -3.72444820E-01, 1.62448320E-02,
    -2.03640106E+01, 5.19956354E+00, -4.53664721E-01, 1.94130254E-02,
    -2.03640106E+01, 5.19956354E+00, -4.53664721E-01, 1.94130254E-02,
    -1.54340557E+01, 3.44231968E+00, -2.37045344E-01, 1.04820534E-02,
    -1.54412351E+01, 3.44231968E+00, -2.37045344E-01, 1.04820534E-02,
    -1.54480844E+01, 3.44231968E+00, -2.37045344E-01, 1.04820534E-02,
    -1.84212623E+01, 4.49664694E+00, -3.71321008E-01, 1.62053383E-02,
    -2.04075311E+01, 5.16073234E+00, -4.49148472E-01, 1.92384714E-02,
    -1.97250330E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -2.07926663E+01, 5.25012632E+00, -4.59443040E-01, 1.96322519E-02,
    -1.97292447E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -2.06882967E+01, 5.28427089E+00, -4.63549209E-01, 1.97977830E-02,
    -2.03879256E+01, 5.07234848E+00, -4.38824184E-01, 1.88372127E-02,
    -2.03906336E+01, 5.07234848E+00, -4.38824184E-01, 1.88372127E-02,
    -2.09529793E+01, 5.25074743E+00, -4.59511878E-01, 1.96347710E-02,
    -1.97805227E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.98081572E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.98081572E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.98117256E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.98117256E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.98339211E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.98524534E+01, 4.87992405E+00, -4.17807983E-01, 1.80878878E-02,
    -1.52239669E+01, 3.36266996E+00, -2.27287676E-01, 1.00851099E-02};
  for (int i = 0; i < 3120; ++i) {
    COFD[i] = fit[i];
  }
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  static constexpr int table[2] = {0, 1};
  for (int i = 0; i < 2; ++i) {
    KTDIF[i] = table[i];
  }
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  static constexpr amrex::Real fit[312] = {
    0.00000000E+00,  0.00000000E+00,  0.00000000E+00,  0.00000000E+00,
    1.34852550E-01,  9.88251727E-05,  -5.91499073E-08, 1.07417055E-11,
    6.87274378E-02,  7.03421912E-04,  -3.68983624E-07, 6.02233490E-11,
    6.87274378E-02,  7.03421912E-04,  -3.68983624E-07, 6.02233490E-11,
    6.93961172E-02,  7.10265814E-04,  -3.72573628E-07, 6.08092885E-11,
    2.04691789E-01,  5.26306653E-04,  -2.92840353E-07, 4.97620086E-11,
    7.41639124E-02,  7.11114080E-04,  -3.73716928E-07, 6.10691372E-11,
    2.06232022E-01,  5.30266925E-04,  -2.95043874E-07, 5.01364502E-11,
    -1.88933533E-01, 8.88313035E-04,  -3.91263846E-07, 5.73944544E-11,
    -6.59369765E-02, 8.92926374E-04,  -4.38217089E-07, 6.86461152E-11,
    -6.61277968E-02, 8.95510485E-04,  -4.39485280E-07, 6.88447756E-11,
    1.67198997E-01,  6.29707701E-04,  -3.43355153E-07, 5.75039135E-11,
    -4.33415168E-02, 8.79717786E-04,  -4.37111256E-07, 6.89861920E-11,
    -1.79024056E-01, 9.36749650E-04,  -4.22271867E-07, 6.28396403E-11,
    -5.16156880E-02, 8.88666260E-04,  -4.39667071E-07, 6.92098161E-11,
    -1.79442571E-01, 9.38939547E-04,  -4.23259038E-07, 6.29865443E-11,
    -5.17359934E-02, 8.90737555E-04,  -4.40691842E-07, 6.93711297E-11,
    -1.52680776E-01, 9.43756577E-04,  -4.36943019E-07, 6.60896797E-11,
    -1.52680776E-01, 9.43756577E-04,  -4.36943019E-07, 6.60896797E-11,
    1.46515532E-01,  6.67277873E-04,  -3.60568308E-07, 6.00122827E-11,
    1.46797991E-01,  6.68564281E-04,  -3.61263427E-07, 6.01279770E-11,
    1.47064191E-01,  6.69776637E-04,  -3.61918533E-07, 6.02370115E-11,
    -4.96810108E-02, 9.07288215E-04,  -4.49615620E-07, 7.08458798E-11,
    -1.62991387E-01, 9.62394406E-04,  -4.42709770E-07, 6.67009319E-11,
    -1.12809697E-01, 9.50125813E-04,  -4.54098940E-07, 7.00114089E-11,
    -1.75313185E-01, 9.63237708E-04,  -4.38059949E-07, 6.55424506E-11,
    -1.12920235E-01, 9.51056809E-04,  -4.54543896E-07, 7.00800108E-11,
    -1.79015319E-01, 9.63404570E-04,  -4.36548852E-07, 6.51715516E-11,
    -1.53090088E-01, 9.72809433E-04,  -4.52026892E-07, 6.85209462E-11,
    -1.53177878E-01, 9.73367292E-04,  -4.52286108E-07, 6.85602396E-11,
    -1.77312811E-01, 9.73669330E-04,  -4.42760801E-07, 6.62418400E-11,
    -1.14201651E-01, 9.61849379E-04,  -4.59702049E-07, 7.08752770E-11,
    -1.14844944E-01, 9.67267432E-04,  -4.62291530E-07, 7.12745142E-11,
    -1.14844944E-01, 9.67267432E-04,  -4.62291530E-07, 7.12745142E-11,
    -1.14925702E-01, 9.67947610E-04,  -4.62616611E-07, 7.13246341E-11,
    -1.14925702E-01, 9.67947610E-04,  -4.62616611E-07, 7.13246341E-11,
    -1.15416474E-01, 9.72081076E-04,  -4.64592142E-07, 7.16292146E-11,
    -1.15811381E-01, 9.75407133E-04,  -4.66181783E-07, 7.18743000E-11,
    1.68611513E-01,  6.27649518E-04,  -3.42431434E-07, 5.73724081E-11,
    -1.34852550E-01, -9.88251727E-05, 5.91499073E-08,  -1.07417055E-11,
    0.00000000E+00,  0.00000000E+00,  0.00000000E+00,  0.00000000E+00,
    3.03923968E-01,  2.19952688E-04,  -1.31734081E-07, 2.39421728E-11,
    3.03923968E-01,  2.19952688E-04,  -1.31734081E-07, 2.39421728E-11,
    3.09955352E-01,  2.24317658E-04,  -1.34348350E-07, 2.44173062E-11,
    3.92015087E-01,  6.89285145E-05,  -4.24888501E-08, 8.64043728E-12,
    3.18140921E-01,  2.22718631E-04,  -1.33618182E-07, 2.43362645E-11,
    3.98004779E-01,  6.99816897E-05,  -4.31380473E-08, 8.77245657E-12,
    -3.62921843E-03, 7.24017403E-04,  -3.66791035E-07, 5.85756196E-11,
    2.29023121E-01,  4.62851618E-04,  -2.61132700E-07, 4.48460175E-11,
    2.30356414E-01,  4.65546180E-04,  -2.62652924E-07, 4.51070955E-11,
    4.11363757E-01,  1.33135155E-04,  -8.21857292E-08, 1.58150575E-11,
    2.54267854E-01,  4.30303136E-04,  -2.45348529E-07, 4.24943744E-11,
    9.13734041E-02,  6.78537097E-04,  -3.59524904E-07, 5.90618522E-11,
    2.47627673E-01,  4.45787236E-04,  -2.53237904E-07, 4.37285295E-11,
    9.18026294E-02,  6.81724515E-04,  -3.61213767E-07, 5.93392944E-11,
    2.48787415E-01,  4.47875041E-04,  -2.54423922E-07, 4.39333282E-11,
    1.09178869E-01,  6.62314600E-04,  -3.53562867E-07, 5.83683933E-11,
    1.09178869E-01,  6.62314600E-04,  -3.53562867E-07, 5.83683933E-11,
    4.05745867E-01,  1.63047824E-04,  -1.00110394E-07, 1.89461528E-11,
    4.07316352E-01,  1.63678918E-04,  -1.00497883E-07, 1.90194860E-11,
    4.08798962E-01,  1.64274701E-04,  -1.00863690E-07, 1.90887159E-11,
    2.62781383E-01,  4.62062011E-04,  -2.62852846E-07, 4.54406832E-11,
    1.27595357E-01,  6.69113961E-04,  -3.59323658E-07, 5.95549613E-11,
    1.94541494E-01,  5.73510064E-04,  -3.16708589E-07, 5.35214243E-11,
    1.09770820E-01,  6.96568665E-04,  -3.71201196E-07, 6.12097158E-11,
    1.94923492E-01,  5.74636197E-04,  -3.17330472E-07, 5.36265179E-11,
    1.04325334E-01,  7.05367670E-04,  -3.74996942E-07, 6.17389005E-11,
    1.47726640E-01,  6.60951613E-04,  -3.57440052E-07, 5.95245440E-11,
    1.47896263E-01,  6.61710531E-04,  -3.57850471E-07, 5.95928913E-11,
    1.12011794E-01,  7.11988556E-04,  -3.79394019E-07, 6.25580255E-11,
    1.99377515E-01,  5.87766696E-04,  -3.24581508E-07, 5.48518896E-11,
    2.01631511E-01,  5.94411498E-04,  -3.28250956E-07, 5.54719995E-11,
    2.01631511E-01,  5.94411498E-04,  -3.28250956E-07, 5.54719995E-11,
    2.01915333E-01,  5.95248209E-04,  -3.28713012E-07, 5.55500835E-11,
    2.01915333E-01,  5.95248209E-04,  -3.28713012E-07, 5.55500835E-11,
    2.03644264E-01,  6.00345112E-04,  -3.31527667E-07, 5.60257395E-11,
    2.05040650E-01,  6.04461669E-04,  -3.33800947E-07, 5.64099072E-11,
    4.12171576E-01,  1.31440409E-04,  -8.11617326E-08, 1.56364500E-11};
  for (int i = 0; i < 312; ++i) {
    COFTD[i] = fit[i];
  }
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{
  // Tc (K), Pc (bar) and acentric factor from NIST where from_nist is 1;
  // otherwise from the Lennard-Jones parameters, with no acentric factor
  static constexpr int from_nist[39] = {0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1,
                                        0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0,
                                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
  static constexpr amrex::Real nist_Tc[39] = {
    0.0,        33.145000,  0.0, 0.0,        0.0,        0.0, 190.560000, 0.0,
    647.096000, 308.300000, 0.0, 132.850000, 282.340000, 0.0, 0.0,        0.0,
    305.320000, 0.0,        0.0, 154.581000, 0.0,        0.0, 304.120000, 0.0,
    0.0,        0.0,        0.0, 0.0,        0.0,        0.0, 0.0,        0.0,
    0.0,        0.0,        0.0, 0.0,        0.0,        0.0, 126.192000};
  static constexpr double nist_Pc[39] = {
    0.0,        12.964000, 0.0, 0.0,       0.0,       0.0, 45.990000, 0.0,
    220.640000, 61.140000, 0.0, 34.940000, 50.410000, 0.0, 0.0,       0.0,
    48.720000,  0.0,       0.0, 50.430466, 0.0,       0.0, 73.740000, 0.0,
    0.0,        0.0,       0.0, 0.0,       0.0,       0.0, 0.0,       0.0,
    0.0,        0.0,       0.0, 0.0,       0.0,       0.0, 33.958000};
  static constexpr amrex::Real nist_omega[39] = {
    0.0, -0.219000, 0.0,      0.0, 0.0, 0.0, 0.011000, 0.0, 0.344300, 0.189000,
    0.0, 0.045000,  0.087000, 0.0, 0.0, 0.0, 0.099000, 0.0, 0.0,      0.022200,
    0.0, 0.0,       0.225000, 0.0, 0.0, 0.0, 0.0,      0.0, 0.0,      0.0,
    0.0, 0.0,       0.0,      0.0, 0.0, 0.0, 0.0,      0.0, 0.037200};
  constexpr amrex::Real Rcst = 83.144598; // bar, CGS
  constexpr amrex::Real avogadro = 6.02214199e23;
  constexpr amrex::Real boltzmann = 1.3806503e-16;
  amrex::Real EPS[39], SIG[39], wt[39];
  egtransetEPS(EPS);
  egtransetSIG(SIG);
  get_mw(wt);
  for (int i = 0; i < 39; ++i) {
    if (from_nist[i] != 0) {
      Tci[i] = nist_Tc[i];
      ai[i] = 1e6 * 0.42748 * Rcst * Rcst * Tci[i] * Tci[i] /
              (wt[i] * wt[i] * nist_Pc[i]);
      bi[i] = 0.08664 * Rcst * Tci[i] / (wt[i] * nist_Pc[i]);
      acentric_i[i] = nist_omega[i];
    } else {
      Tci[i] = 1.316 * EPS[i];
      ai[i] = (5.55 * avogadro * avogadro * EPS[i] * boltzmann * 1e-24 *
               SIG[i] * SIG[i] * SIG[i]) /
              (wt[i] * wt[i]);
      bi[i] = 0.855 * avogadro * 1e-24 * SIG[i] * SIG[i] * SIG[i] / (wt[i]);
      acentric_i[i] = 0.0;
    }
  }
}

// compute the critical parameter quantities for each species for SRK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS_SRK(
  amrex::Real* sqrtOneOverTc,
  amrex::Real* sqrtAsti,
  amrex::Real* Bi,
  amrex::Real* Fomega)
{
  // critical parameters from NIST for H2, CH4, H2O, C2H2, CO, C2H4, C2H6, O2,
  // CO2, N2; the others computed from Lennard-Jones
  static constexpr amrex::Real table_sqrtOneOverTc[39] = {
    7.2391579785311e-02, 1.7369646834812e-01, 7.2642504557751e-02,
    7.2642504557751e-02, 7.2642504557751e-02, 9.7460146948181e-02,
    7.2440948474968e-02, 9.7460146948181e-02, 3.9311140369715e-02,
    5.6952558345025e-02, 5.3518438102537e-02, 8.6759935530451e-02,
    5.9513267432530e-02, 3.9062261583604e-02, 5.5409528387934e-02,
    3.9062261583604e-02, 5.7229819101749e-02, 4.2687825036676e-02,
    4.2687825036676e-02, 8.0430717653241e-02, 8.4114315417892e-02,
    8.4114315417892e-02, 5.7342616962522e-02, 4.1747340173827e-02,
    4.8029742462969e-02, 4.0183345726875e-02, 4.8029742462969e-02,
    3.9713545161155e-02, 4.3235628884638e-02, 4.3235628884638e-02,
    4.0170543726106e-02, 4.8029742462969e-02, 4.8029742462969e-02,
    4.8029742462969e-02, 4.8029742462969e-02, 4.8029742462969e-02,
    4.8029742462969e-02, 4.8029742462969e-02, 8.9019282240563e-02};
  static constexpr amrex::Real table_sqrtAsti[39] = {
    5.8451221185793e+05, 2.4822751673214e+05, 1.0564067619908e+05,
    1.0564067619908e+05, 9.8558148656101e+04, 4.2500156012386e+04,
    9.5215224135411e+04, 3.9981183985545e+04, 1.3145716516138e+05,
    8.2318059295808e+04, 7.2060026048447e+04, 4.3619324712923e+04,
    7.7056842134487e+04, 8.7202351509582e+04, 8.1871984438529e+04,
    8.4274889632487e+04, 7.9078809765212e+04, 7.7751566794340e+04,
    7.7751566794340e+04, 3.6981006484573e+04, 3.3657825710980e+04,
    3.2660380884830e+04, 4.3746554457255e+04, 6.2501845947638e+04,
    6.6761646453993e+04, 7.2766146573364e+04, 6.5300886732149e+04,
    5.3716999347795e+04, 5.8168366436216e+04, 5.7191984078131e+04,
    6.3513976712916e+04, 4.8468559497057e+04, 4.0088303384238e+04,
    4.0088303384238e+04, 3.9039522325275e+04, 3.9039522325275e+04,
    3.2681657260873e+04, 2.7585084413319e+04, 4.2022083887070e+04};
  static constexpr amrex::Real table_Bi[39] = {
    4.4006634563410e+00, 9.1356815940508e+00, 2.0142023516102e+00,
    2.0142023516102e+00, 1.8791630452967e+00, 6.6930234851885e-01,
    1.8605238111914e+00, 6.2963299076575e-01, 1.1727425465638e+00,
    1.3950602011188e+00, 9.8082848983884e-01, 9.7786303823350e-01,
    1.4381805192666e+00, 8.2098075206475e-01, 1.4583419820767e+00,
    7.9341968505345e-01, 1.5012984197383e+00, 8.3360142526260e-01,
    8.3360142526260e-01, 6.9006941683238e-01, 6.4505861132042e-01,
    6.2594239211036e-01, 6.7507625063210e-01, 7.3132957554014e-01,
    1.1297172407737e+00, 9.5948696055939e-01, 1.1049987754564e+00,
    5.2191265081356e-01, 9.1059949596341e-01, 8.9531467127928e-01,
    9.6918161997696e-01, 8.2016801872950e-01, 6.7836025460739e-01,
    6.7836025460739e-01, 6.6061314819168e-01, 6.6061314819168e-01,
    5.5302757834332e-01, 4.6678515442844e-01, 9.5558005529504e-01};
  static constexpr amrex::Real table_Fomega[39] = {
    4.8508000000000e-01, 1.3798618890700e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 4.8508000000000e-01, 4.8508000000000e-01,
    5.0213035482700e-01, 4.8508000000000e-01, 1.0013577274636e+00,
    7.7293553202700e-01, 4.8508000000000e-01, 5.5459948367500e-01,
    6.1893034120300e-01, 4.8508000000000e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 6.3721234098700e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 5.1945301904908e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 8.2653709187500e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 4.8508000000000e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 4.8508000000000e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 4.8508000000000e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 4.8508000000000e-01, 4.8508000000000e-01,
    4.8508000000000e-01, 4.8508000000000e-01, 5.4259343186608e-01};
  for (int i = 0; i < 39; ++i) {
    sqrtOneOverTc[i] = table_sqrtOneOverTc[i];
    sqrtAsti[i] = table_sqrtAsti[i];
    Bi[i] = table_Bi[i];
    Fomega[i] = table_Fomega[i];
  }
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
