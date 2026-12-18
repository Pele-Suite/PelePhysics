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
*/

// Species
#define H2_ID 0
#define H_ID 1
#define O_ID 2
#define O2_ID 3
#define OH_ID 4
#define H2O_ID 5
#define HO2_ID 6
#define CH2_ID 7
#define CH2_S_ID 8
#define CH3_ID 9
#define CH4_ID 10
#define CO_ID 11
#define CO2_ID 12
#define HCO_ID 13
#define CH2O_ID 14
#define CH2OH_ID 15
#define N2_ID 16

#define NUM_GAS_ELEMENTS 5   // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 17   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 73 // Reactions in the homogeneous phase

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
  mm = 5;
  kk = 17;
  ii = 73;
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
  int kd = 5;
  // Zero ncf
  for (int id = 0; id < kd * 17; ++id) {
    ncf[id] = 0;
  }

  // H2
  ncf[0 * kd + 1] = 2; // H

  // H
  ncf[1 * kd + 1] = 1; // H

  // O
  ncf[2 * kd + 0] = 1; // O

  // O2
  ncf[3 * kd + 0] = 2; // O

  // OH
  ncf[4 * kd + 1] = 1; // H
  ncf[4 * kd + 0] = 1; // O

  // H2O
  ncf[5 * kd + 1] = 2; // H
  ncf[5 * kd + 0] = 1; // O

  // HO2
  ncf[6 * kd + 1] = 1; // H
  ncf[6 * kd + 0] = 2; // O

  // CH2
  ncf[7 * kd + 2] = 1; // C
  ncf[7 * kd + 1] = 2; // H

  // CH2(S)
  ncf[8 * kd + 2] = 1; // C
  ncf[8 * kd + 1] = 2; // H

  // CH3
  ncf[9 * kd + 2] = 1; // C
  ncf[9 * kd + 1] = 3; // H

  // CH4
  ncf[10 * kd + 2] = 1; // C
  ncf[10 * kd + 1] = 4; // H

  // CO
  ncf[11 * kd + 2] = 1; // C
  ncf[11 * kd + 0] = 1; // O

  // CO2
  ncf[12 * kd + 2] = 1; // C
  ncf[12 * kd + 0] = 2; // O

  // HCO
  ncf[13 * kd + 2] = 1; // C
  ncf[13 * kd + 1] = 1; // H
  ncf[13 * kd + 0] = 1; // O

  // CH2O
  ncf[14 * kd + 2] = 1; // C
  ncf[14 * kd + 1] = 2; // H
  ncf[14 * kd + 0] = 1; // O

  // CH2OH
  ncf[15 * kd + 2] = 1; // C
  ncf[15 * kd + 1] = 3; // H
  ncf[15 * kd + 0] = 1; // O

  // N2
  ncf[16 * kd + 3] = 2; // N
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[17] = {
  4.9603174603174605e-01, // H2
  9.9206349206349209e-01, // H
  6.2503906494155881e-02, // O
  3.1251953247077940e-02, // O2
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.0297521662727988e-02, // HO2
  7.1291081485706148e-02, // CH2
  7.1291081485706148e-02, // CH2(S)
  6.6511473229132020e-02, // CH3
  6.2332481456086768e-02, // CH4
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  3.4461368805568958e-02, // HCO
  3.3304469459801506e-02, // CH2O
  3.2222723464587225e-02, // CH2OH
  3.5696437495537948e-02, // N2
};
#endif
const amrex::Real h_global_imw[17] = {
  4.9603174603174605e-01, // H2
  9.9206349206349209e-01, // H
  6.2503906494155881e-02, // O
  3.1251953247077940e-02, // O2
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.0297521662727988e-02, // HO2
  7.1291081485706148e-02, // CH2
  7.1291081485706148e-02, // CH2(S)
  6.6511473229132020e-02, // CH3
  6.2332481456086768e-02, // CH4
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  3.4461368805568958e-02, // HCO
  3.3304469459801506e-02, // CH2O
  3.2222723464587225e-02, // CH2OH
  3.5696437495537948e-02, // N2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[17] = {
  2.0160000000000000e+00, // H2
  1.0080000000000000e+00, // H
  1.5999000000000001e+01, // O
  3.1998000000000001e+01, // O2
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  3.3006000000000000e+01, // HO2
  1.4026999999999999e+01, // CH2
  1.4026999999999999e+01, // CH2(S)
  1.5035000000000000e+01, // CH3
  1.6042999999999999e+01, // CH4
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  2.9018000000000001e+01, // HCO
  3.0026000000000000e+01, // CH2O
  3.1033999999999999e+01, // CH2OH
  2.8013999999999999e+01, // N2
};
#endif
const amrex::Real h_global_mw[17] = {
  2.0160000000000000e+00, // H2
  1.0080000000000000e+00, // H
  1.5999000000000001e+01, // O
  3.1998000000000001e+01, // O2
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  3.3006000000000000e+01, // HO2
  1.4026999999999999e+01, // CH2
  1.4026999999999999e+01, // CH2(S)
  1.5035000000000000e+01, // CH3
  1.6042999999999999e+01, // CH4
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  2.9018000000000001e+01, // HCO
  3.0026000000000000e+01, // CH2O
  3.1033999999999999e+01, // CH2OH
  2.8013999999999999e+01, // N2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 4.9603174603174605e-01;  // H2
  imw_new[1] = 9.9206349206349209e-01;  // H
  imw_new[2] = 6.2503906494155881e-02;  // O
  imw_new[3] = 3.1251953247077940e-02;  // O2
  imw_new[4] = 5.8799317927912029e-02;  // OH
  imw_new[5] = 5.5509297807382736e-02;  // H2O
  imw_new[6] = 3.0297521662727988e-02;  // HO2
  imw_new[7] = 7.1291081485706148e-02;  // CH2
  imw_new[8] = 7.1291081485706148e-02;  // CH2(S)
  imw_new[9] = 6.6511473229132020e-02;  // CH3
  imw_new[10] = 6.2332481456086768e-02; // CH4
  imw_new[11] = 3.5701535166012141e-02; // CO
  imw_new[12] = 2.2722624917630486e-02; // CO2
  imw_new[13] = 3.4461368805568958e-02; // HCO
  imw_new[14] = 3.3304469459801506e-02; // CH2O
  imw_new[15] = 3.2222723464587225e-02; // CH2OH
  imw_new[16] = 3.5696437495537948e-02; // N2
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
  mw_new[2] = 1.5999000000000001e+01;  // O
  mw_new[3] = 3.1998000000000001e+01;  // O2
  mw_new[4] = 1.7007000000000001e+01;  // OH
  mw_new[5] = 1.8015000000000001e+01;  // H2O
  mw_new[6] = 3.3006000000000000e+01;  // HO2
  mw_new[7] = 1.4026999999999999e+01;  // CH2
  mw_new[8] = 1.4026999999999999e+01;  // CH2(S)
  mw_new[9] = 1.5035000000000000e+01;  // CH3
  mw_new[10] = 1.6042999999999999e+01; // CH4
  mw_new[11] = 2.8009999999999998e+01; // CO
  mw_new[12] = 4.4009000000000000e+01; // CO2
  mw_new[13] = 2.9018000000000001e+01; // HCO
  mw_new[14] = 3.0026000000000000e+01; // CH2O
  mw_new[15] = 3.1033999999999999e+01; // CH2OH
  mw_new[16] = 2.8013999999999999e+01; // N2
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
    // species 2: O
    species[2] =
      +(+3.168267100000000e+00 - Shift) +
      T * (-3.279318840000000e-03 +
           T * (6.643063960000000e-06 +
                T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))));
    // species 3: O2
    species[3] =
      +(+3.782456360000000e+00 - Shift) +
      T * (-2.996734160000000e-03 +
           T * (9.847302010000000e-06 +
                T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))));
    // species 4: OH
    species[4] =
      +(+3.992015430000000e+00 - Shift) +
      T * (-2.401317520000000e-03 +
           T * (4.617938410000000e-06 +
                T * (-3.881133330000000e-09 + T * (1.364114700000000e-12))));
    // species 5: H2O
    species[5] =
      +(+4.198640560000000e+00 - Shift) +
      T * (-2.036434100000000e-03 +
           T * (6.520402110000000e-06 +
                T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))));
    // species 6: HO2
    species[6] =
      +(+4.301798010000000e+00 - Shift) +
      T * (-4.749120510000000e-03 +
           T * (2.115828910000000e-05 +
                T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))));
    // species 7: CH2
    species[7] =
      +(+3.762678670000000e+00 - Shift) +
      T * (9.688721430000000e-04 +
           T * (2.794898410000000e-06 +
                T * (-3.850911530000000e-09 + T * (1.687417190000000e-12))));
    // species 8: CH2(S)
    species[8] =
      +(+4.198604110000000e+00 - Shift) +
      T * (-2.366614190000000e-03 +
           T * (8.232962200000000e-06 +
                T * (-6.688159810000000e-09 + T * (1.943147370000000e-12))));
    // species 9: CH3
    species[9] =
      +(+3.673590400000000e+00 - Shift) +
      T * (2.010951750000000e-03 +
           T * (5.730218560000000e-06 +
                T * (-6.871174250000000e-09 + T * (2.543857340000000e-12))));
    // species 10: CH4
    species[10] =
      +(+5.149876130000000e+00 - Shift) +
      T * (-1.367097880000000e-02 +
           T * (4.918005990000000e-05 +
                T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))));
    // species 11: CO
    species[11] =
      +(+3.579533470000000e+00 - Shift) +
      T * (-6.103536800000000e-04 +
           T * (1.016814330000000e-06 +
                T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))));
    // species 12: CO2
    species[12] =
      +(+2.356773520000000e+00 - Shift) +
      T * (8.984596770000000e-03 +
           T * (-7.123562690000000e-06 +
                T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))));
    // species 13: HCO
    species[13] =
      +(+4.221185840000000e+00 - Shift) +
      T * (-3.243925320000000e-03 +
           T * (1.377994460000000e-05 +
                T * (-1.331440930000000e-08 + T * (4.337688650000000e-12))));
    // species 14: CH2O
    species[14] =
      +(+4.793723150000000e+00 - Shift) +
      T * (-9.908333690000000e-03 +
           T * (3.732200080000000e-05 +
                T * (-3.792852610000000e-08 + T * (1.317726520000000e-11))));
    // species 15: CH2OH
    species[15] =
      +(+3.863889180000000e+00 - Shift) +
      T * (5.596723040000000e-03 +
           T * (5.932717910000000e-06 +
                T * (-1.045320120000000e-08 + T * (4.369672780000000e-12))));
    // species 16: N2
    species[16] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240400000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))));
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
    // species 2: O
    species[2] =
      +(+2.569420780000000e+00 - Shift) +
      T * (-8.597411370000000e-05 +
           T * (4.194845890000000e-08 +
                T * (-1.001777990000000e-11 + T * (1.228336910000000e-15))));
    // species 3: O2
    species[3] =
      +(+3.282537840000000e+00 - Shift) +
      T * (1.483087540000000e-03 +
           T * (-7.579666690000000e-07 +
                T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))));
    // species 4: OH
    species[4] =
      +(+3.092887670000000e+00 - Shift) +
      T * (5.484297160000000e-04 +
           T * (1.265052280000000e-07 +
                T * (-8.794615559999999e-11 + T * (1.174123760000000e-14))));
    // species 5: H2O
    species[5] =
      +(+3.033992490000000e+00 - Shift) +
      T * (2.176918040000000e-03 +
           T * (-1.640725180000000e-07 +
                T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))));
    // species 6: HO2
    species[6] =
      +(+4.017210900000000e+00 - Shift) +
      T * (2.239820130000000e-03 +
           T * (-6.336581500000000e-07 +
                T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))));
    // species 7: CH2
    species[7] =
      +(+2.874101130000000e+00 - Shift) +
      T * (3.656392920000000e-03 +
           T * (-1.408945970000000e-06 +
                T * (2.601795490000000e-10 + T * (-1.877275670000000e-14))));
    // species 8: CH2(S)
    species[8] =
      +(+2.292038420000000e+00 - Shift) +
      T * (4.655886370000000e-03 +
           T * (-2.011919470000000e-06 +
                T * (4.179060000000000e-10 + T * (-3.397163650000000e-14))));
    // species 9: CH3
    species[9] =
      +(+2.285717720000000e+00 - Shift) +
      T * (7.239900370000000e-03 +
           T * (-2.987143480000000e-06 +
                T * (5.956846440000000e-10 + T * (-4.671543940000000e-14))));
    // species 10: CH4
    species[10] =
      +(+7.485149500000000e-02 - Shift) +
      T * (1.339094670000000e-02 +
           T * (-5.732858090000000e-06 +
                T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))));
    // species 11: CO
    species[11] =
      +(+2.715185610000000e+00 - Shift) +
      T * (2.062527430000000e-03 +
           T * (-9.988257710000001e-07 +
                T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))));
    // species 12: CO2
    species[12] =
      +(+3.857460290000000e+00 - Shift) +
      T * (4.414370260000000e-03 +
           T * (-2.214814040000000e-06 +
                T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))));
    // species 13: HCO
    species[13] =
      +(+2.772174380000000e+00 - Shift) +
      T * (4.956955260000000e-03 +
           T * (-2.484456130000000e-06 +
                T * (5.891617780000000e-10 + T * (-5.335087110000000e-14))));
    // species 14: CH2O
    species[14] =
      +(+1.760690080000000e+00 - Shift) +
      T * (9.200000820000000e-03 +
           T * (-4.422588130000000e-06 +
                T * (1.006412120000000e-09 + T * (-8.838556400000001e-14))));
    // species 15: CH2OH
    species[15] =
      +(+3.692665690000000e+00 - Shift) +
      T * (8.645767970000001e-03 +
           T * (-3.751011200000000e-06 +
                T * (7.872346360000000e-10 + T * (-6.485542010000000e-14))));
    // species 16: N2
    species[16] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487976800000000e-03 +
           T * (-5.684760000000000e-07 +
                T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))));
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
    // species 2: O
    species[2] =
      +2.912225920000000e+04 * invT + (+1.116333640000000e+00 - Shift) -
      3.168267100000000e+00 * logT +
      T * (1.639659420000000e-03 +
           T * (-1.107177326666667e-06 +
                T * (5.106721866666666e-10 + T * (-1.056329855000000e-13))));
    // species 3: O2
    species[3] =
      -1.063943560000000e+03 * invT + (+1.247806300000001e-01 - Shift) -
      3.782456360000000e+00 * logT +
      T * (1.498367080000000e-03 +
           T * (-1.641217001666667e-06 +
                T * (8.067745908333334e-10 + T * (-1.621864185000000e-13))));
    // species 4: OH
    species[4] =
      +3.615080560000000e+03 * invT + (+4.095940888000000e+00 - Shift) -
      3.992015430000000e+00 * logT +
      T * (1.200658760000000e-03 +
           T * (-7.696564016666666e-07 +
                T * (3.234277775000000e-10 + T * (-6.820573500000000e-14))));
    // species 5: H2O
    species[5] =
      -3.029372670000000e+04 * invT + (+5.047672768000000e+00 - Shift) -
      4.198640560000000e+00 * logT +
      T * (1.018217050000000e-03 +
           T * (-1.086733685000000e-06 +
                T * (4.573308850000000e-10 + T * (-8.859890850000000e-14))));
    // species 6: HO2
    species[6] =
      +2.948080400000000e+02 * invT + (+5.851355599999999e-01 - Shift) -
      4.301798010000000e+00 * logT +
      T * (2.374560255000000e-03 +
           T * (-3.526381516666666e-06 +
                T * (2.023032450000000e-09 + T * (-4.646125620000001e-13))));
    // species 7: CH2
    species[7] =
      +4.600404010000000e+04 * invT + (+2.200146820000000e+00 - Shift) -
      3.762678670000000e+00 * logT +
      T * (-4.844360715000000e-04 +
           T * (-4.658164016666667e-07 +
                T * (3.209092941666667e-10 + T * (-8.437085950000000e-14))));
    // species 8: CH2(S)
    species[8] =
      +5.049681630000000e+04 * invT + (+4.967723077000000e+00 - Shift) -
      4.198604110000000e+00 * logT +
      T * (1.183307095000000e-03 +
           T * (-1.372160366666667e-06 +
                T * (5.573466508333334e-10 + T * (-9.715736850000000e-14))));
    // species 9: CH3
    species[9] =
      +1.644499880000000e+04 * invT + (+2.069026070000000e+00 - Shift) -
      3.673590400000000e+00 * logT +
      T * (-1.005475875000000e-03 +
           T * (-9.550364266666668e-07 +
                T * (5.725978541666666e-10 + T * (-1.271928670000000e-13))));
    // species 10: CH4
    species[10] =
      -1.024664760000000e+04 * invT + (+9.791179889999999e+00 - Shift) -
      5.149876130000000e+00 * logT +
      T * (6.835489400000000e-03 +
           T * (-8.196676650000000e-06 +
                T * (4.039525216666667e-09 + T * (-8.334697800000000e-13))));
    // species 11: CO
    species[11] =
      -1.434408600000000e+04 * invT + (+7.112418999999992e-02 - Shift) -
      3.579533470000000e+00 * logT +
      T * (3.051768400000000e-04 +
           T * (-1.694690550000000e-07 +
                T * (-7.558382366666667e-11 + T * (4.522122495000000e-14))));
    // species 12: CO2
    species[12] =
      -4.837196970000000e+04 * invT + (-7.544278700000000e+00 - Shift) -
      2.356773520000000e+00 * logT +
      T * (-4.492298385000000e-03 +
           T * (1.187260448333333e-06 +
                T * (-2.049325183333333e-10 + T * (7.184977399999999e-15))));
    // species 13: HCO
    species[13] =
      +3.839564960000000e+03 * invT + (+8.268134100000002e-01 - Shift) -
      4.221185840000000e+00 * logT +
      T * (1.621962660000000e-03 +
           T * (-2.296657433333333e-06 +
                T * (1.109534108333333e-09 + T * (-2.168844325000000e-13))));
    // species 14: CH2O
    species[14] =
      -1.430895670000000e+04 * invT + (+4.190910250000000e+00 - Shift) -
      4.793723150000000e+00 * logT +
      T * (4.954166845000000e-03 +
           T * (-6.220333466666666e-06 +
                T * (3.160710508333333e-09 + T * (-6.588632600000000e-13))));
    // species 15: CH2OH
    species[15] =
      -3.193913670000000e+03 * invT + (-1.609133250000000e+00 - Shift) -
      3.863889180000000e+00 * logT +
      T * (-2.798361520000000e-03 +
           T * (-9.887863183333334e-07 +
                T * (8.711001000000001e-10 + T * (-2.184836390000000e-13))));
    // species 16: N2
    species[16] =
      -1.020899900000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041202000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427000000000e-13))));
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
    // species 2: O
    species[2] =
      +2.921757910000000e+04 * invT + (-2.214917859999999e+00 - Shift) -
      2.569420780000000e+00 * logT +
      T * (4.298705685000000e-05 +
           T * (-6.991409816666667e-09 +
                T * (8.348149916666666e-13 + T * (-6.141684549999999e-17))));
    // species 3: O2
    species[3] =
      -1.088457720000000e+03 * invT + (-2.170693450000000e+00 - Shift) -
      3.282537840000000e+00 * logT +
      T * (-7.415437700000000e-04 +
           T * (1.263277781666667e-07 +
                T * (-1.745587958333333e-11 + T * (1.083588970000000e-15))));
    // species 4: OH
    species[4] =
      +3.858657000000000e+03 * invT + (-1.383808430000000e+00 - Shift) -
      3.092887670000000e+00 * logT +
      T * (-2.742148580000000e-04 +
           T * (-2.108420466666667e-08 +
                T * (7.328846300000000e-12 + T * (-5.870618800000000e-16))));
    // species 5: H2O
    species[5] =
      -3.000429710000000e+04 * invT + (-1.932777610000000e+00 - Shift) -
      3.033992490000000e+00 * logT +
      T * (-1.088459020000000e-03 +
           T * (2.734541966666666e-08 +
                T * (8.086832250000000e-12 + T * (-8.410049600000000e-16))));
    // species 6: HO2
    species[6] =
      +1.118567130000000e+02 * invT + (+2.321087500000001e-01 - Shift) -
      4.017210900000000e+00 * logT +
      T * (-1.119910065000000e-03 +
           T * (1.056096916666667e-07 +
                T * (-9.520530833333334e-12 + T * (5.395426750000000e-16))));
    // species 7: CH2
    species[7] =
      +4.626360400000000e+04 * invT + (-3.297092110000000e+00 - Shift) -
      2.874101130000000e+00 * logT +
      T * (-1.828196460000000e-03 +
           T * (2.348243283333333e-07 +
                T * (-2.168162908333333e-11 + T * (9.386378350000000e-16))));
    // species 8: CH2(S)
    species[8] =
      +5.092599970000000e+04 * invT + (-6.334463270000000e+00 - Shift) -
      2.292038420000000e+00 * logT +
      T * (-2.327943185000000e-03 +
           T * (3.353199116666667e-07 +
                T * (-3.482550000000000e-11 + T * (1.698581825000000e-15))));
    // species 9: CH3
    species[9] =
      +1.677558430000000e+04 * invT + (-6.194354070000000e+00 - Shift) -
      2.285717720000000e+00 * logT +
      T * (-3.619950185000000e-03 +
           T * (4.978572466666667e-07 +
                T * (-4.964038700000000e-11 + T * (2.335771970000000e-15))));
    // species 10: CH4
    species[10] =
      -9.468344590000001e+03 * invT + (-1.836246650500000e+01 - Shift) -
      7.485149500000000e-02 * logT +
      T * (-6.695473350000000e-03 +
           T * (9.554763483333333e-07 +
                T * (-1.019104458333333e-10 + T * (5.090761500000000e-15))));
    // species 11: CO
    species[11] =
      -1.415187240000000e+04 * invT + (-5.103502110000000e+00 - Shift) -
      2.715185610000000e+00 * logT +
      T * (-1.031263715000000e-03 +
           T * (1.664709618333334e-07 +
                T * (-1.917108400000000e-11 + T * (1.018238580000000e-15))));
    // species 12: CO2
    species[12] =
      -4.875916600000000e+04 * invT + (+1.585822230000000e+00 - Shift) -
      3.857460290000000e+00 * logT +
      T * (-2.207185130000000e-03 +
           T * (3.691356733333334e-07 +
                T * (-4.362418233333334e-11 + T * (2.360420820000000e-15))));
    // species 13: HCO
    species[13] =
      +4.011918150000000e+03 * invT + (-7.026170540000000e+00 - Shift) -
      2.772174380000000e+00 * logT +
      T * (-2.478477630000000e-03 +
           T * (4.140760216666667e-07 +
                T * (-4.909681483333334e-11 + T * (2.667543555000000e-15))));
    // species 14: CH2O
    species[14] =
      -1.399583230000000e+04 * invT + (-1.189563292000000e+01 - Shift) -
      1.760690080000000e+00 * logT +
      T * (-4.600000410000000e-03 +
           T * (7.370980216666666e-07 +
                T * (-8.386767666666666e-11 + T * (4.419278200000001e-15))));
    // species 15: CH2OH
    species[15] =
      -3.242506270000000e+03 * invT + (-2.117766459999999e+00 - Shift) -
      3.692665690000000e+00 * logT +
      T * (-4.322883985000000e-03 +
           T * (6.251685333333334e-07 +
                T * (-6.560288633333334e-11 + T * (3.242771005000000e-15))));
    // species 16: N2
    species[16] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439884000000000e-04 +
           T * (9.474600000000001e-08 +
                T * (-8.414198333333333e-12 + T * (3.376675500000000e-16))));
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
    // species 2: O
    species[2] =
      +(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
      T * (-1.639659420000000e-03 +
           T * (2.214354653333333e-06 +
                T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))));
    // species 3: O2
    species[3] =
      +(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
      T * (-1.498367080000000e-03 +
           T * (3.282434003333333e-06 +
                T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))));
    // species 4: OH
    species[4] =
      +(+3.992015430000000e+00 - Shift) + 3.615080560000000e+03 * invT +
      T * (-1.200658760000000e-03 +
           T * (1.539312803333333e-06 +
                T * (-9.702833325000000e-10 + T * (2.728229400000000e-13))));
    // species 5: H2O
    species[5] =
      +(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
      T * (-1.018217050000000e-03 +
           T * (2.173467370000000e-06 +
                T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))));
    // species 6: HO2
    species[6] =
      +(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
      T * (-2.374560255000000e-03 +
           T * (7.052763033333333e-06 +
                T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))));
    // species 7: CH2
    species[7] =
      +(+3.762678670000000e+00 - Shift) + 4.600404010000000e+04 * invT +
      T * (4.844360715000000e-04 +
           T * (9.316328033333334e-07 +
                T * (-9.627278825000001e-10 + T * (3.374834380000000e-13))));
    // species 8: CH2(S)
    species[8] =
      +(+4.198604110000000e+00 - Shift) + 5.049681630000000e+04 * invT +
      T * (-1.183307095000000e-03 +
           T * (2.744320733333333e-06 +
                T * (-1.672039952500000e-09 + T * (3.886294740000000e-13))));
    // species 9: CH3
    species[9] =
      +(+3.673590400000000e+00 - Shift) + 1.644499880000000e+04 * invT +
      T * (1.005475875000000e-03 +
           T * (1.910072853333334e-06 +
                T * (-1.717793562500000e-09 + T * (5.087714680000000e-13))));
    // species 10: CH4
    species[10] =
      +(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
      T * (-6.835489400000000e-03 +
           T * (1.639335330000000e-05 +
                T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))));
    // species 11: CO
    species[11] =
      +(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
      T * (-3.051768400000000e-04 +
           T * (3.389381100000000e-07 +
                T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))));
    // species 12: CO2
    species[12] =
      +(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
      T * (4.492298385000000e-03 +
           T * (-2.374520896666666e-06 +
                T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))));
    // species 13: HCO
    species[13] =
      +(+4.221185840000000e+00 - Shift) + 3.839564960000000e+03 * invT +
      T * (-1.621962660000000e-03 +
           T * (4.593314866666667e-06 +
                T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))));
    // species 14: CH2O
    species[14] =
      +(+4.793723150000000e+00 - Shift) - 1.430895670000000e+04 * invT +
      T * (-4.954166845000000e-03 +
           T * (1.244066693333333e-05 +
                T * (-9.482131524999999e-09 + T * (2.635453040000000e-12))));
    // species 15: CH2OH
    species[15] =
      +(+3.863889180000000e+00 - Shift) - 3.193913670000000e+03 * invT +
      T * (2.798361520000000e-03 +
           T * (1.977572636666667e-06 +
                T * (-2.613300300000000e-09 + T * (8.739345560000000e-13))));
    // species 16: N2
    species[16] =
      +(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
      T * (7.041202000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))));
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
    // species 2: O
    species[2] =
      +(+2.569420780000000e+00 - Shift) + 2.921757910000000e+04 * invT +
      T * (-4.298705685000000e-05 +
           T * (1.398281963333333e-08 +
                T * (-2.504444975000000e-12 + T * (2.456673820000000e-16))));
    // species 3: O2
    species[3] =
      +(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
      T * (7.415437700000000e-04 +
           T * (-2.526555563333333e-07 +
                T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))));
    // species 4: OH
    species[4] =
      +(+3.092887670000000e+00 - Shift) + 3.858657000000000e+03 * invT +
      T * (2.742148580000000e-04 +
           T * (4.216840933333333e-08 +
                T * (-2.198653890000000e-11 + T * (2.348247520000000e-15))));
    // species 5: H2O
    species[5] =
      +(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
      T * (1.088459020000000e-03 +
           T * (-5.469083933333333e-08 +
                T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))));
    // species 6: HO2
    species[6] =
      +(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
      T * (1.119910065000000e-03 +
           T * (-2.112193833333333e-07 +
                T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))));
    // species 7: CH2
    species[7] =
      +(+2.874101130000000e+00 - Shift) + 4.626360400000000e+04 * invT +
      T * (1.828196460000000e-03 +
           T * (-4.696486566666667e-07 +
                T * (6.504488725000000e-11 + T * (-3.754551340000000e-15))));
    // species 8: CH2(S)
    species[8] =
      +(+2.292038420000000e+00 - Shift) + 5.092599970000000e+04 * invT +
      T * (2.327943185000000e-03 +
           T * (-6.706398233333333e-07 +
                T * (1.044765000000000e-10 + T * (-6.794327300000000e-15))));
    // species 9: CH3
    species[9] =
      +(+2.285717720000000e+00 - Shift) + 1.677558430000000e+04 * invT +
      T * (3.619950185000000e-03 +
           T * (-9.957144933333333e-07 +
                T * (1.489211610000000e-10 + T * (-9.343087880000001e-15))));
    // species 10: CH4
    species[10] =
      +(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
      T * (6.695473350000000e-03 +
           T * (-1.910952696666667e-06 +
                T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))));
    // species 11: CO
    species[11] =
      +(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
      T * (1.031263715000000e-03 +
           T * (-3.329419236666667e-07 +
                T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))));
    // species 12: CO2
    species[12] =
      +(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
      T * (2.207185130000000e-03 +
           T * (-7.382713466666667e-07 +
                T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))));
    // species 13: HCO
    species[13] =
      +(+2.772174380000000e+00 - Shift) + 4.011918150000000e+03 * invT +
      T * (2.478477630000000e-03 +
           T * (-8.281520433333334e-07 +
                T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))));
    // species 14: CH2O
    species[14] =
      +(+1.760690080000000e+00 - Shift) - 1.399583230000000e+04 * invT +
      T * (4.600000410000000e-03 +
           T * (-1.474196043333333e-06 +
                T * (2.516030300000000e-10 + T * (-1.767711280000000e-14))));
    // species 15: CH2OH
    species[15] =
      +(+3.692665690000000e+00 - Shift) - 3.242506270000000e+03 * invT +
      T * (4.322883985000000e-03 +
           T * (-1.250337066666667e-06 +
                T * (1.968086590000000e-10 + T * (-1.297108402000000e-14))));
    // species 16: N2
    species[16] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439884000000000e-04 +
           T * (-1.894920000000000e-07 +
                T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))));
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
    // species 2: O
    species[2] =
      +3.168267100000000e+00 * logT + 2.051933460000000e+00 +
      T * (-3.279318840000000e-03 +
           T * (3.321531980000000e-06 +
                T * (-2.042688746666667e-09 + T * (5.281649275000000e-13))));
    // species 3: O2
    species[3] =
      +3.782456360000000e+00 * logT + 3.657675730000000e+00 +
      T * (-2.996734160000000e-03 +
           T * (4.923651005000000e-06 +
                T * (-3.227098363333333e-09 + T * (8.109320925000000e-13))));
    // species 4: OH
    species[4] =
      +3.992015430000000e+00 * logT - 1.039254580000000e-01 +
      T * (-2.401317520000000e-03 +
           T * (2.308969205000000e-06 +
                T * (-1.293711110000000e-09 + T * (3.410286750000000e-13))));
    // species 5: H2O
    species[5] =
      +4.198640560000000e+00 * logT - 8.490322080000000e-01 +
      T * (-2.036434100000000e-03 +
           T * (3.260201055000000e-06 +
                T * (-1.829323540000000e-09 + T * (4.429945425000000e-13))));
    // species 6: HO2
    species[6] =
      +4.301798010000000e+00 * logT + 3.716662450000000e+00 +
      T * (-4.749120510000000e-03 +
           T * (1.057914455000000e-05 +
                T * (-8.092129800000001e-09 + T * (2.323062810000000e-12))));
    // species 7: CH2
    species[7] =
      +3.762678670000000e+00 * logT + 1.562531850000000e+00 +
      T * (9.688721430000000e-04 +
           T * (1.397449205000000e-06 +
                T * (-1.283637176666667e-09 + T * (4.218542975000000e-13))));
    // species 8: CH2(S)
    species[8] =
      +4.198604110000000e+00 * logT - 7.691189670000000e-01 +
      T * (-2.366614190000000e-03 +
           T * (4.116481100000000e-06 +
                T * (-2.229386603333334e-09 + T * (4.857868425000000e-13))));
    // species 9: CH3
    species[9] =
      +3.673590400000000e+00 * logT + 1.604564330000000e+00 +
      T * (2.010951750000000e-03 +
           T * (2.865109280000000e-06 +
                T * (-2.290391416666667e-09 + T * (6.359643350000000e-13))));
    // species 10: CH4
    species[10] =
      +5.149876130000000e+00 * logT - 4.641303760000000e+00 +
      T * (-1.367097880000000e-02 +
           T * (2.459002995000000e-05 +
                T * (-1.615810086666667e-08 + T * (4.167348900000000e-12))));
    // species 11: CO
    species[11] =
      +3.579533470000000e+00 * logT + 3.508409280000000e+00 +
      T * (-6.103536800000000e-04 +
           T * (5.084071650000000e-07 +
                T * (3.023352946666667e-10 + T * (-2.261061247500000e-13))));
    // species 12: CO2
    species[12] =
      +2.356773520000000e+00 * logT + 9.901052220000000e+00 +
      T * (8.984596770000000e-03 +
           T * (-3.561781345000000e-06 +
                T * (8.197300733333333e-10 + T * (-3.592488700000000e-14))));
    // species 13: HCO
    species[13] =
      +4.221185840000000e+00 * logT + 3.394372430000000e+00 +
      T * (-3.243925320000000e-03 +
           T * (6.889972300000000e-06 +
                T * (-4.438136433333333e-09 + T * (1.084422162500000e-12))));
    // species 14: CH2O
    species[14] =
      +4.793723150000000e+00 * logT + 6.028129000000000e-01 +
      T * (-9.908333690000000e-03 +
           T * (1.866100040000000e-05 +
                T * (-1.264284203333333e-08 + T * (3.294316300000000e-12))));
    // species 15: CH2OH
    species[15] =
      +3.863889180000000e+00 * logT + 5.473022430000000e+00 +
      T * (5.596723040000000e-03 +
           T * (2.966358955000000e-06 +
                T * (-3.484400400000000e-09 + T * (1.092418195000000e-12))));
    // species 16: N2
    species[16] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240400000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112135000000000e-13))));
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
    // species 2: O
    species[2] =
      +2.569420780000000e+00 * logT + 4.784338640000000e+00 +
      T * (-8.597411370000000e-05 +
           T * (2.097422945000000e-08 +
                T * (-3.339259966666666e-12 + T * (3.070842275000000e-16))));
    // species 3: O2
    species[3] =
      +3.282537840000000e+00 * logT + 5.453231290000000e+00 +
      T * (1.483087540000000e-03 +
           T * (-3.789833345000000e-07 +
                T * (6.982351833333333e-11 + T * (-5.417944850000000e-15))));
    // species 4: OH
    species[4] =
      +3.092887670000000e+00 * logT + 4.476696100000000e+00 +
      T * (5.484297160000000e-04 +
           T * (6.325261399999999e-08 +
                T * (-2.931538520000000e-11 + T * (2.935309400000000e-15))));
    // species 5: H2O
    species[5] =
      +3.033992490000000e+00 * logT + 4.966770100000000e+00 +
      T * (2.176918040000000e-03 +
           T * (-8.203625899999999e-08 +
                T * (-3.234732900000000e-11 + T * (4.205024800000000e-15))));
    // species 6: HO2
    species[6] =
      +4.017210900000000e+00 * logT + 3.785102150000000e+00 +
      T * (2.239820130000000e-03 +
           T * (-3.168290750000000e-07 +
                T * (3.808212333333334e-11 + T * (-2.697713375000000e-15))));
    // species 7: CH2
    species[7] =
      +2.874101130000000e+00 * logT + 6.171193240000000e+00 +
      T * (3.656392920000000e-03 +
           T * (-7.044729850000000e-07 +
                T * (8.672651633333333e-11 + T * (-4.693189175000000e-15))));
    // species 8: CH2(S)
    species[8] =
      +2.292038420000000e+00 * logT + 8.626501690000000e+00 +
      T * (4.655886370000000e-03 +
           T * (-1.005959735000000e-06 +
                T * (1.393020000000000e-10 + T * (-8.492909125000000e-15))));
    // species 9: CH3
    species[9] =
      +2.285717720000000e+00 * logT + 8.480071790000000e+00 +
      T * (7.239900370000000e-03 +
           T * (-1.493571740000000e-06 +
                T * (1.985615480000000e-10 + T * (-1.167885985000000e-14))));
    // species 10: CH4
    species[10] =
      +7.485149500000000e-02 * logT + 1.843731800000000e+01 +
      T * (1.339094670000000e-02 +
           T * (-2.866429045000000e-06 +
                T * (4.076417833333333e-10 + T * (-2.545380750000000e-14))));
    // species 11: CO
    species[11] =
      +2.715185610000000e+00 * logT + 7.818687720000000e+00 +
      T * (2.062527430000000e-03 +
           T * (-4.994128855000000e-07 +
                T * (7.668433600000000e-11 + T * (-5.091192900000000e-15))));
    // species 12: CO2
    species[12] =
      +3.857460290000000e+00 * logT + 2.271638060000000e+00 +
      T * (4.414370260000000e-03 +
           T * (-1.107407020000000e-06 +
                T * (1.744967293333334e-10 + T * (-1.180210410000000e-14))));
    // species 13: HCO
    species[13] =
      +2.772174380000000e+00 * logT + 9.798344920000000e+00 +
      T * (4.956955260000000e-03 +
           T * (-1.242228065000000e-06 +
                T * (1.963872593333333e-10 + T * (-1.333771777500000e-14))));
    // species 14: CH2O
    species[14] =
      +1.760690080000000e+00 * logT + 1.365632300000000e+01 +
      T * (9.200000820000000e-03 +
           T * (-2.211294065000000e-06 +
                T * (3.354707066666666e-10 + T * (-2.209639100000000e-14))));
    // species 15: CH2OH
    species[15] =
      +3.692665690000000e+00 * logT + 5.810432150000000e+00 +
      T * (8.645767970000001e-03 +
           T * (-1.875505600000000e-06 +
                T * (2.624115453333333e-10 + T * (-1.621385502500000e-14))));
    // species 16: N2
    species[16] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487976800000000e-03 +
           T * (-2.842380000000000e-07 +
                T * (3.365679333333333e-11 + T * (-1.688337750000000e-15))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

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
    // species 2: O
    species[2] =
      -3.279318840000000e-03 +
      T * (1.328612792000000e-05 +
           T * (-1.838419872000000e-08 + T * (8.450638840000000e-12)));
    // species 3: O2
    species[3] =
      -2.996734160000000e-03 +
      T * (1.969460402000000e-05 +
           T * (-2.904388527000000e-08 + T * (1.297491348000000e-11)));
    // species 4: OH
    species[4] =
      -2.401317520000000e-03 +
      T * (9.235876819999999e-06 +
           T * (-1.164339999000000e-08 + T * (5.456458800000000e-12)));
    // species 5: H2O
    species[5] =
      -2.036434100000000e-03 +
      T * (1.304080422000000e-05 +
           T * (-1.646391186000000e-08 + T * (7.087912680000000e-12)));
    // species 6: HO2
    species[6] =
      -4.749120510000000e-03 +
      T * (4.231657820000000e-05 +
           T * (-7.282916820000000e-08 + T * (3.716900496000000e-11)));
    // species 7: CH2
    species[7] =
      +9.688721430000000e-04 +
      T * (5.589796820000000e-06 +
           T * (-1.155273459000000e-08 + T * (6.749668760000000e-12)));
    // species 8: CH2(S)
    species[8] =
      -2.366614190000000e-03 +
      T * (1.646592440000000e-05 +
           T * (-2.006447943000000e-08 + T * (7.772589480000000e-12)));
    // species 9: CH3
    species[9] =
      +2.010951750000000e-03 +
      T * (1.146043712000000e-05 +
           T * (-2.061352275000000e-08 + T * (1.017542936000000e-11)));
    // species 10: CH4
    species[10] =
      -1.367097880000000e-02 +
      T * (9.836011980000000e-05 +
           T * (-1.454229078000000e-07 + T * (6.667758240000000e-11)));
    // species 11: CO
    species[11] =
      -6.103536800000000e-04 +
      T * (2.033628660000000e-06 +
           T * (2.721017652000000e-09 + T * (-3.617697996000000e-12)));
    // species 12: CO2
    species[12] =
      +8.984596770000000e-03 +
      T * (-1.424712538000000e-05 +
           T * (7.377570659999999e-09 + T * (-5.747981920000000e-13)));
    // species 13: HCO
    species[13] =
      -3.243925320000000e-03 +
      T * (2.755988920000000e-05 +
           T * (-3.994322790000000e-08 + T * (1.735075460000000e-11)));
    // species 14: CH2O
    species[14] =
      -9.908333690000000e-03 +
      T * (7.464400160000000e-05 +
           T * (-1.137855783000000e-07 + T * (5.270906080000000e-11)));
    // species 15: CH2OH
    species[15] =
      +5.596723040000000e-03 +
      T * (1.186543582000000e-05 +
           T * (-3.135960360000000e-08 + T * (1.747869112000000e-11)));
    // species 16: N2
    species[16] =
      +1.408240400000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779416000000000e-12)));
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
    // species 2: O
    species[2] =
      -8.597411370000000e-05 +
      T * (8.389691780000000e-08 +
           T * (-3.005333970000000e-11 + T * (4.913347640000000e-15)));
    // species 3: O2
    species[3] =
      +1.483087540000000e-03 +
      T * (-1.515933338000000e-06 +
           T * (6.284116650000000e-10 + T * (-8.668711760000000e-14)));
    // species 4: OH
    species[4] =
      +5.484297160000000e-04 +
      T * (2.530104560000000e-07 +
           T * (-2.638384668000000e-10 + T * (4.696495040000000e-14)));
    // species 5: H2O
    species[5] =
      +2.176918040000000e-03 +
      T * (-3.281450360000000e-07 +
           T * (-2.911259610000000e-10 + T * (6.728039680000000e-14)));
    // species 6: HO2
    species[6] =
      +2.239820130000000e-03 +
      T * (-1.267316300000000e-06 +
           T * (3.427391100000000e-10 + T * (-4.316341400000000e-14)));
    // species 7: CH2
    species[7] =
      +3.656392920000000e-03 +
      T * (-2.817891940000000e-06 +
           T * (7.805386470000000e-10 + T * (-7.509102680000000e-14)));
    // species 8: CH2(S)
    species[8] =
      +4.655886370000000e-03 +
      T * (-4.023838940000000e-06 +
           T * (1.253718000000000e-09 + T * (-1.358865460000000e-13)));
    // species 9: CH3
    species[9] =
      +7.239900370000000e-03 +
      T * (-5.974286960000000e-06 +
           T * (1.787053932000000e-09 + T * (-1.868617576000000e-13)));
    // species 10: CH4
    species[10] =
      +1.339094670000000e-02 +
      T * (-1.146571618000000e-05 +
           T * (3.668776050000000e-09 + T * (-4.072609200000000e-13)));
    // species 11: CO
    species[11] =
      +2.062527430000000e-03 +
      T * (-1.997651542000000e-06 +
           T * (6.901590240000000e-10 + T * (-8.145908640000000e-14)));
    // species 12: CO2
    species[12] =
      +4.414370260000000e-03 +
      T * (-4.429628080000000e-06 +
           T * (1.570470564000000e-09 + T * (-1.888336656000000e-13)));
    // species 13: HCO
    species[13] =
      +4.956955260000000e-03 +
      T * (-4.968912260000000e-06 +
           T * (1.767485334000000e-09 + T * (-2.134034844000000e-13)));
    // species 14: CH2O
    species[14] =
      +9.200000820000000e-03 +
      T * (-8.845176259999999e-06 +
           T * (3.019236360000000e-09 + T * (-3.535422560000000e-13)));
    // species 15: CH2OH
    species[15] =
      +8.645767970000001e-03 +
      T * (-7.502022400000000e-06 +
           T * (2.361703908000000e-09 + T * (-2.594216804000000e-13)));
    // species 16: N2
    species[16] =
      +1.487976800000000e-03 +
      T * (-1.136952000000000e-06 +
           T * (3.029111400000000e-10 + T * (-2.701340400000000e-14)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[17]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 17; ++id) {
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
    // species 2: O
    result +=
      y[2] *
      (+(+3.168267100000000e+00 - Shift) +
       T * (-3.279318840000000e-03 +
            T * (6.643063960000000e-06 +
                 T * (-6.128066240000000e-09 + T * (2.112659710000000e-12))))) *
      0.0625039064941559;
    // species 3: O2
    result +=
      y[3] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 4: OH
    result +=
      y[4] *
      (+(+3.992015430000000e+00 - Shift) +
       T * (-2.401317520000000e-03 +
            T * (4.617938410000000e-06 +
                 T * (-3.881133330000000e-09 + T * (1.364114700000000e-12))))) *
      0.0587993179279120;
    // species 5: H2O
    result +=
      y[5] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.301798010000000e+00 - Shift) +
       T * (-4.749120510000000e-03 +
            T * (2.115828910000000e-05 +
                 T * (-2.427638940000000e-08 + T * (9.292251240000000e-12))))) *
      0.0302975216627280;
    // species 7: CH2
    result +=
      y[7] *
      (+(+3.762678670000000e+00 - Shift) +
       T * (9.688721430000000e-04 +
            T * (2.794898410000000e-06 +
                 T * (-3.850911530000000e-09 + T * (1.687417190000000e-12))))) *
      0.0712910814857061;
    // species 8: CH2(S)
    result +=
      y[8] *
      (+(+4.198604110000000e+00 - Shift) +
       T * (-2.366614190000000e-03 +
            T * (8.232962200000000e-06 +
                 T * (-6.688159810000000e-09 + T * (1.943147370000000e-12))))) *
      0.0712910814857061;
    // species 9: CH3
    result +=
      y[9] *
      (+(+3.673590400000000e+00 - Shift) +
       T * (2.010951750000000e-03 +
            T * (5.730218560000000e-06 +
                 T * (-6.871174250000000e-09 + T * (2.543857340000000e-12))))) *
      0.0665114732291320;
    // species 10: CH4
    result +=
      y[10] *
      (+(+5.149876130000000e+00 - Shift) +
       T * (-1.367097880000000e-02 +
            T * (4.918005990000000e-05 +
                 T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))))) *
      0.0623324814560868;
    // species 11: CO
    result +=
      y[11] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
    // species 13: HCO
    result +=
      y[13] *
      (+(+4.221185840000000e+00 - Shift) +
       T * (-3.243925320000000e-03 +
            T * (1.377994460000000e-05 +
                 T * (-1.331440930000000e-08 + T * (4.337688650000000e-12))))) *
      0.0344613688055690;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+4.793723150000000e+00 - Shift) +
       T * (-9.908333690000000e-03 +
            T * (3.732200080000000e-05 +
                 T * (-3.792852610000000e-08 + T * (1.317726520000000e-11))))) *
      0.0333044694598015;
    // species 15: CH2OH
    result +=
      y[15] *
      (+(+3.863889180000000e+00 - Shift) +
       T * (5.596723040000000e-03 +
            T * (5.932717910000000e-06 +
                 T * (-1.045320120000000e-08 + T * (4.369672780000000e-12))))) *
      0.0322227234645872;
    // species 16: N2
    result +=
      y[16] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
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
    // species 2: O
    result +=
      y[2] *
      (+(+2.569420780000000e+00 - Shift) +
       T * (-8.597411370000000e-05 +
            T * (4.194845890000000e-08 +
                 T * (-1.001777990000000e-11 + T * (1.228336910000000e-15))))) *
      0.0625039064941559;
    // species 3: O2
    result +=
      y[3] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 4: OH
    result +=
      y[4] *
      (+(+3.092887670000000e+00 - Shift) +
       T * (5.484297160000000e-04 +
            T * (1.265052280000000e-07 +
                 T * (-8.794615559999999e-11 + T * (1.174123760000000e-14))))) *
      0.0587993179279120;
    // species 5: H2O
    result +=
      y[5] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.017210900000000e+00 - Shift) +
       T * (2.239820130000000e-03 +
            T * (-6.336581500000000e-07 +
                 T * (1.142463700000000e-10 + T * (-1.079085350000000e-14))))) *
      0.0302975216627280;
    // species 7: CH2
    result +=
      y[7] *
      (+(+2.874101130000000e+00 - Shift) +
       T * (3.656392920000000e-03 +
            T * (-1.408945970000000e-06 +
                 T * (2.601795490000000e-10 + T * (-1.877275670000000e-14))))) *
      0.0712910814857061;
    // species 8: CH2(S)
    result +=
      y[8] *
      (+(+2.292038420000000e+00 - Shift) +
       T * (4.655886370000000e-03 +
            T * (-2.011919470000000e-06 +
                 T * (4.179060000000000e-10 + T * (-3.397163650000000e-14))))) *
      0.0712910814857061;
    // species 9: CH3
    result +=
      y[9] *
      (+(+2.285717720000000e+00 - Shift) +
       T * (7.239900370000000e-03 +
            T * (-2.987143480000000e-06 +
                 T * (5.956846440000000e-10 + T * (-4.671543940000000e-14))))) *
      0.0665114732291320;
    // species 10: CH4
    result +=
      y[10] *
      (+(+7.485149500000000e-02 - Shift) +
       T * (1.339094670000000e-02 +
            T * (-5.732858090000000e-06 +
                 T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))))) *
      0.0623324814560868;
    // species 11: CO
    result +=
      y[11] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
    // species 13: HCO
    result +=
      y[13] *
      (+(+2.772174380000000e+00 - Shift) +
       T * (4.956955260000000e-03 +
            T * (-2.484456130000000e-06 +
                 T * (5.891617780000000e-10 + T * (-5.335087110000000e-14))))) *
      0.0344613688055690;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+1.760690080000000e+00 - Shift) +
       T * (9.200000820000000e-03 +
            T * (-4.422588130000000e-06 +
                 T * (1.006412120000000e-09 + T * (-8.838556400000001e-14))))) *
      0.0333044694598015;
    // species 15: CH2OH
    result +=
      y[15] *
      (+(+3.692665690000000e+00 - Shift) +
       T * (8.645767970000001e-03 +
            T * (-3.751011200000000e-06 +
                 T * (7.872346360000000e-10 + T * (-6.485542010000000e-14))))) *
      0.0322227234645872;
    // species 16: N2
    result +=
      y[16] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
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
  amrex::Real cvor[17]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 17; ++id) {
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
  amrex::Real hml[17];                       //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 17; ++id) {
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
    // species 2: O
    result +=
      y[2] *
      (+(+3.168267100000000e+00 - Shift) + 2.912225920000000e+04 * invT +
       T * (-1.639659420000000e-03 +
            T * (2.214354653333333e-06 +
                 T * (-1.532016560000000e-09 + T * (4.225319420000000e-13))))) *
      0.0625039064941559;
    // species 3: O2
    result +=
      y[3] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    // species 4: OH
    result +=
      y[4] *
      (+(+3.992015430000000e+00 - Shift) + 3.615080560000000e+03 * invT +
       T * (-1.200658760000000e-03 +
            T * (1.539312803333333e-06 +
                 T * (-9.702833325000000e-10 + T * (2.728229400000000e-13))))) *
      0.0587993179279120;
    // species 5: H2O
    result +=
      y[5] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.301798010000000e+00 - Shift) + 2.948080400000000e+02 * invT +
       T * (-2.374560255000000e-03 +
            T * (7.052763033333333e-06 +
                 T * (-6.069097350000000e-09 + T * (1.858450248000000e-12))))) *
      0.0302975216627280;
    // species 7: CH2
    result +=
      y[7] *
      (+(+3.762678670000000e+00 - Shift) + 4.600404010000000e+04 * invT +
       T * (4.844360715000000e-04 +
            T * (9.316328033333334e-07 +
                 T * (-9.627278825000001e-10 + T * (3.374834380000000e-13))))) *
      0.0712910814857061;
    // species 8: CH2(S)
    result +=
      y[8] *
      (+(+4.198604110000000e+00 - Shift) + 5.049681630000000e+04 * invT +
       T * (-1.183307095000000e-03 +
            T * (2.744320733333333e-06 +
                 T * (-1.672039952500000e-09 + T * (3.886294740000000e-13))))) *
      0.0712910814857061;
    // species 9: CH3
    result +=
      y[9] *
      (+(+3.673590400000000e+00 - Shift) + 1.644499880000000e+04 * invT +
       T * (1.005475875000000e-03 +
            T * (1.910072853333334e-06 +
                 T * (-1.717793562500000e-09 + T * (5.087714680000000e-13))))) *
      0.0665114732291320;
    // species 10: CH4
    result +=
      y[10] *
      (+(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
       T * (-6.835489400000000e-03 +
            T * (1.639335330000000e-05 +
                 T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))))) *
      0.0623324814560868;
    // species 11: CO
    result +=
      y[11] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    // species 13: HCO
    result +=
      y[13] *
      (+(+4.221185840000000e+00 - Shift) + 3.839564960000000e+03 * invT +
       T * (-1.621962660000000e-03 +
            T * (4.593314866666667e-06 +
                 T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))))) *
      0.0344613688055690;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+4.793723150000000e+00 - Shift) - 1.430895670000000e+04 * invT +
       T * (-4.954166845000000e-03 +
            T * (1.244066693333333e-05 +
                 T * (-9.482131524999999e-09 + T * (2.635453040000000e-12))))) *
      0.0333044694598015;
    // species 15: CH2OH
    result +=
      y[15] *
      (+(+3.863889180000000e+00 - Shift) - 3.193913670000000e+03 * invT +
       T * (2.798361520000000e-03 +
            T * (1.977572636666667e-06 +
                 T * (-2.613300300000000e-09 + T * (8.739345560000000e-13))))) *
      0.0322227234645872;
    // species 16: N2
    result +=
      y[16] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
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
    // species 2: O
    result +=
      y[2] *
      (+(+2.569420780000000e+00 - Shift) + 2.921757910000000e+04 * invT +
       T * (-4.298705685000000e-05 +
            T * (1.398281963333333e-08 +
                 T * (-2.504444975000000e-12 + T * (2.456673820000000e-16))))) *
      0.0625039064941559;
    // species 3: O2
    result +=
      y[3] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    // species 4: OH
    result +=
      y[4] *
      (+(+3.092887670000000e+00 - Shift) + 3.858657000000000e+03 * invT +
       T * (2.742148580000000e-04 +
            T * (4.216840933333333e-08 +
                 T * (-2.198653890000000e-11 + T * (2.348247520000000e-15))))) *
      0.0587993179279120;
    // species 5: H2O
    result +=
      y[5] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    // species 6: HO2
    result +=
      y[6] *
      (+(+4.017210900000000e+00 - Shift) + 1.118567130000000e+02 * invT +
       T * (1.119910065000000e-03 +
            T * (-2.112193833333333e-07 +
                 T * (2.856159250000000e-11 + T * (-2.158170700000000e-15))))) *
      0.0302975216627280;
    // species 7: CH2
    result +=
      y[7] *
      (+(+2.874101130000000e+00 - Shift) + 4.626360400000000e+04 * invT +
       T * (1.828196460000000e-03 +
            T * (-4.696486566666667e-07 +
                 T * (6.504488725000000e-11 + T * (-3.754551340000000e-15))))) *
      0.0712910814857061;
    // species 8: CH2(S)
    result +=
      y[8] *
      (+(+2.292038420000000e+00 - Shift) + 5.092599970000000e+04 * invT +
       T * (2.327943185000000e-03 +
            T * (-6.706398233333333e-07 +
                 T * (1.044765000000000e-10 + T * (-6.794327300000000e-15))))) *
      0.0712910814857061;
    // species 9: CH3
    result +=
      y[9] *
      (+(+2.285717720000000e+00 - Shift) + 1.677558430000000e+04 * invT +
       T * (3.619950185000000e-03 +
            T * (-9.957144933333333e-07 +
                 T * (1.489211610000000e-10 + T * (-9.343087880000001e-15))))) *
      0.0665114732291320;
    // species 10: CH4
    result +=
      y[10] *
      (+(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
       T * (6.695473350000000e-03 +
            T * (-1.910952696666667e-06 +
                 T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))))) *
      0.0623324814560868;
    // species 11: CO
    result +=
      y[11] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    // species 12: CO2
    result +=
      y[12] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    // species 13: HCO
    result +=
      y[13] *
      (+(+2.772174380000000e+00 - Shift) + 4.011918150000000e+03 * invT +
       T * (2.478477630000000e-03 +
            T * (-8.281520433333334e-07 +
                 T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))))) *
      0.0344613688055690;
    // species 14: CH2O
    result +=
      y[14] *
      (+(+1.760690080000000e+00 - Shift) - 1.399583230000000e+04 * invT +
       T * (4.600000410000000e-03 +
            T * (-1.474196043333333e-06 +
                 T * (2.516030300000000e-10 + T * (-1.767711280000000e-14))))) *
      0.0333044694598015;
    // species 15: CH2OH
    result +=
      y[15] *
      (+(+3.692665690000000e+00 - Shift) - 3.242506270000000e+03 * invT +
       T * (4.322883985000000e-03 +
            T * (-1.250337066666667e-06 +
                 T * (1.968086590000000e-10 + T * (-1.297108402000000e-14))))) *
      0.0322227234645872;
    // species 16: N2
    result +=
      y[16] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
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
  amrex::Real uml[17];                       //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 17; ++id) {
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
    // species 3: O2
    result_mean +=
      y[3] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[3] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 4: OH
    result_mean +=
      y[4] *
      (+(+3.992015430000000e+00 - Shift) + 3.615080560000000e+03 * invT +
       T * (-1.200658760000000e-03 +
            T * (1.539312803333333e-06 +
                 T * (-9.702833325000000e-10 + T * (2.728229400000000e-13))))) *
      0.0587993179279120;
    result_cap +=
      y[4] *
      (+(+3.992015430000000e+00 - Shift) +
       T * (-2.401317520000000e-03 +
            T * (4.617938410000000e-06 +
                 T * (-3.881133330000000e-09 + T * (1.364114700000000e-12))))) *
      0.0587993179279120;
    // species 5: H2O
    result_mean +=
      y[5] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[5] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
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
    // species 7: CH2
    result_mean +=
      y[7] *
      (+(+3.762678670000000e+00 - Shift) + 4.600404010000000e+04 * invT +
       T * (4.844360715000000e-04 +
            T * (9.316328033333334e-07 +
                 T * (-9.627278825000001e-10 + T * (3.374834380000000e-13))))) *
      0.0712910814857061;
    result_cap +=
      y[7] *
      (+(+3.762678670000000e+00 - Shift) +
       T * (9.688721430000000e-04 +
            T * (2.794898410000000e-06 +
                 T * (-3.850911530000000e-09 + T * (1.687417190000000e-12))))) *
      0.0712910814857061;
    // species 8: CH2(S)
    result_mean +=
      y[8] *
      (+(+4.198604110000000e+00 - Shift) + 5.049681630000000e+04 * invT +
       T * (-1.183307095000000e-03 +
            T * (2.744320733333333e-06 +
                 T * (-1.672039952500000e-09 + T * (3.886294740000000e-13))))) *
      0.0712910814857061;
    result_cap +=
      y[8] *
      (+(+4.198604110000000e+00 - Shift) +
       T * (-2.366614190000000e-03 +
            T * (8.232962200000000e-06 +
                 T * (-6.688159810000000e-09 + T * (1.943147370000000e-12))))) *
      0.0712910814857061;
    // species 9: CH3
    result_mean +=
      y[9] *
      (+(+3.673590400000000e+00 - Shift) + 1.644499880000000e+04 * invT +
       T * (1.005475875000000e-03 +
            T * (1.910072853333334e-06 +
                 T * (-1.717793562500000e-09 + T * (5.087714680000000e-13))))) *
      0.0665114732291320;
    result_cap +=
      y[9] *
      (+(+3.673590400000000e+00 - Shift) +
       T * (2.010951750000000e-03 +
            T * (5.730218560000000e-06 +
                 T * (-6.871174250000000e-09 + T * (2.543857340000000e-12))))) *
      0.0665114732291320;
    // species 10: CH4
    result_mean +=
      y[10] *
      (+(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
       T * (-6.835489400000000e-03 +
            T * (1.639335330000000e-05 +
                 T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))))) *
      0.0623324814560868;
    result_cap +=
      y[10] *
      (+(+5.149876130000000e+00 - Shift) +
       T * (-1.367097880000000e-02 +
            T * (4.918005990000000e-05 +
                 T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))))) *
      0.0623324814560868;
    // species 11: CO
    result_mean +=
      y[11] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[11] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 12: CO2
    result_mean +=
      y[12] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[12] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
    // species 13: HCO
    result_mean +=
      y[13] *
      (+(+4.221185840000000e+00 - Shift) + 3.839564960000000e+03 * invT +
       T * (-1.621962660000000e-03 +
            T * (4.593314866666667e-06 +
                 T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))))) *
      0.0344613688055690;
    result_cap +=
      y[13] *
      (+(+4.221185840000000e+00 - Shift) +
       T * (-3.243925320000000e-03 +
            T * (1.377994460000000e-05 +
                 T * (-1.331440930000000e-08 + T * (4.337688650000000e-12))))) *
      0.0344613688055690;
    // species 14: CH2O
    result_mean +=
      y[14] *
      (+(+4.793723150000000e+00 - Shift) - 1.430895670000000e+04 * invT +
       T * (-4.954166845000000e-03 +
            T * (1.244066693333333e-05 +
                 T * (-9.482131524999999e-09 + T * (2.635453040000000e-12))))) *
      0.0333044694598015;
    result_cap +=
      y[14] *
      (+(+4.793723150000000e+00 - Shift) +
       T * (-9.908333690000000e-03 +
            T * (3.732200080000000e-05 +
                 T * (-3.792852610000000e-08 + T * (1.317726520000000e-11))))) *
      0.0333044694598015;
    // species 15: CH2OH
    result_mean +=
      y[15] *
      (+(+3.863889180000000e+00 - Shift) - 3.193913670000000e+03 * invT +
       T * (2.798361520000000e-03 +
            T * (1.977572636666667e-06 +
                 T * (-2.613300300000000e-09 + T * (8.739345560000000e-13))))) *
      0.0322227234645872;
    result_cap +=
      y[15] *
      (+(+3.863889180000000e+00 - Shift) +
       T * (5.596723040000000e-03 +
            T * (5.932717910000000e-06 +
                 T * (-1.045320120000000e-08 + T * (4.369672780000000e-12))))) *
      0.0322227234645872;
    // species 16: N2
    result_mean +=
      y[16] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[16] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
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
    // species 2: O
    result_mean +=
      y[2] *
      (+(+2.569420780000000e+00 - Shift) + 2.921757910000000e+04 * invT +
       T * (-4.298705685000000e-05 +
            T * (1.398281963333333e-08 +
                 T * (-2.504444975000000e-12 + T * (2.456673820000000e-16))))) *
      0.0625039064941559;
    result_cap +=
      y[2] *
      (+(+2.569420780000000e+00 - Shift) +
       T * (-8.597411370000000e-05 +
            T * (4.194845890000000e-08 +
                 T * (-1.001777990000000e-11 + T * (1.228336910000000e-15))))) *
      0.0625039064941559;
    // species 3: O2
    result_mean +=
      y[3] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    result_cap +=
      y[3] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 4: OH
    result_mean +=
      y[4] *
      (+(+3.092887670000000e+00 - Shift) + 3.858657000000000e+03 * invT +
       T * (2.742148580000000e-04 +
            T * (4.216840933333333e-08 +
                 T * (-2.198653890000000e-11 + T * (2.348247520000000e-15))))) *
      0.0587993179279120;
    result_cap +=
      y[4] *
      (+(+3.092887670000000e+00 - Shift) +
       T * (5.484297160000000e-04 +
            T * (1.265052280000000e-07 +
                 T * (-8.794615559999999e-11 + T * (1.174123760000000e-14))))) *
      0.0587993179279120;
    // species 5: H2O
    result_mean +=
      y[5] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    result_cap +=
      y[5] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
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
    // species 7: CH2
    result_mean +=
      y[7] *
      (+(+2.874101130000000e+00 - Shift) + 4.626360400000000e+04 * invT +
       T * (1.828196460000000e-03 +
            T * (-4.696486566666667e-07 +
                 T * (6.504488725000000e-11 + T * (-3.754551340000000e-15))))) *
      0.0712910814857061;
    result_cap +=
      y[7] *
      (+(+2.874101130000000e+00 - Shift) +
       T * (3.656392920000000e-03 +
            T * (-1.408945970000000e-06 +
                 T * (2.601795490000000e-10 + T * (-1.877275670000000e-14))))) *
      0.0712910814857061;
    // species 8: CH2(S)
    result_mean +=
      y[8] *
      (+(+2.292038420000000e+00 - Shift) + 5.092599970000000e+04 * invT +
       T * (2.327943185000000e-03 +
            T * (-6.706398233333333e-07 +
                 T * (1.044765000000000e-10 + T * (-6.794327300000000e-15))))) *
      0.0712910814857061;
    result_cap +=
      y[8] *
      (+(+2.292038420000000e+00 - Shift) +
       T * (4.655886370000000e-03 +
            T * (-2.011919470000000e-06 +
                 T * (4.179060000000000e-10 + T * (-3.397163650000000e-14))))) *
      0.0712910814857061;
    // species 9: CH3
    result_mean +=
      y[9] *
      (+(+2.285717720000000e+00 - Shift) + 1.677558430000000e+04 * invT +
       T * (3.619950185000000e-03 +
            T * (-9.957144933333333e-07 +
                 T * (1.489211610000000e-10 + T * (-9.343087880000001e-15))))) *
      0.0665114732291320;
    result_cap +=
      y[9] *
      (+(+2.285717720000000e+00 - Shift) +
       T * (7.239900370000000e-03 +
            T * (-2.987143480000000e-06 +
                 T * (5.956846440000000e-10 + T * (-4.671543940000000e-14))))) *
      0.0665114732291320;
    // species 10: CH4
    result_mean +=
      y[10] *
      (+(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
       T * (6.695473350000000e-03 +
            T * (-1.910952696666667e-06 +
                 T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))))) *
      0.0623324814560868;
    result_cap +=
      y[10] *
      (+(+7.485149500000000e-02 - Shift) +
       T * (1.339094670000000e-02 +
            T * (-5.732858090000000e-06 +
                 T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))))) *
      0.0623324814560868;
    // species 11: CO
    result_mean +=
      y[11] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    result_cap +=
      y[11] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 12: CO2
    result_mean +=
      y[12] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[12] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
    // species 13: HCO
    result_mean +=
      y[13] *
      (+(+2.772174380000000e+00 - Shift) + 4.011918150000000e+03 * invT +
       T * (2.478477630000000e-03 +
            T * (-8.281520433333334e-07 +
                 T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))))) *
      0.0344613688055690;
    result_cap +=
      y[13] *
      (+(+2.772174380000000e+00 - Shift) +
       T * (4.956955260000000e-03 +
            T * (-2.484456130000000e-06 +
                 T * (5.891617780000000e-10 + T * (-5.335087110000000e-14))))) *
      0.0344613688055690;
    // species 14: CH2O
    result_mean +=
      y[14] *
      (+(+1.760690080000000e+00 - Shift) - 1.399583230000000e+04 * invT +
       T * (4.600000410000000e-03 +
            T * (-1.474196043333333e-06 +
                 T * (2.516030300000000e-10 + T * (-1.767711280000000e-14))))) *
      0.0333044694598015;
    result_cap +=
      y[14] *
      (+(+1.760690080000000e+00 - Shift) +
       T * (9.200000820000000e-03 +
            T * (-4.422588130000000e-06 +
                 T * (1.006412120000000e-09 + T * (-8.838556400000001e-14))))) *
      0.0333044694598015;
    // species 15: CH2OH
    result_mean +=
      y[15] *
      (+(+3.692665690000000e+00 - Shift) - 3.242506270000000e+03 * invT +
       T * (4.322883985000000e-03 +
            T * (-1.250337066666667e-06 +
                 T * (1.968086590000000e-10 + T * (-1.297108402000000e-14))))) *
      0.0322227234645872;
    result_cap +=
      y[15] *
      (+(+3.692665690000000e+00 - Shift) +
       T * (8.645767970000001e-03 +
            T * (-3.751011200000000e-06 +
                 T * (7.872346360000000e-10 + T * (-6.485542010000000e-14))))) *
      0.0322227234645872;
    // species 16: N2
    result_mean +=
      y[16] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[16] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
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
  amrex::Real sor[17]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 17; ++id) {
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
  amrex::Real sor[17]; //  temporary storage
  amrex::Real x[17];   //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 17; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (2.0160000000000000e+00 * YOW);
  x[1] = y[1] / (1.0080000000000000e+00 * YOW);
  x[2] = y[2] / (1.5999000000000001e+01 * YOW);
  x[3] = y[3] / (3.1998000000000001e+01 * YOW);
  x[4] = y[4] / (1.7007000000000001e+01 * YOW);
  x[5] = y[5] / (1.8015000000000001e+01 * YOW);
  x[6] = y[6] / (3.3006000000000000e+01 * YOW);
  x[7] = y[7] / (1.4026999999999999e+01 * YOW);
  x[8] = y[8] / (1.4026999999999999e+01 * YOW);
  x[9] = y[9] / (1.5035000000000000e+01 * YOW);
  x[10] = y[10] / (1.6042999999999999e+01 * YOW);
  x[11] = y[11] / (2.8009999999999998e+01 * YOW);
  x[12] = y[12] / (4.4009000000000000e+01 * YOW);
  x[13] = y[13] / (2.9018000000000001e+01 * YOW);
  x[14] = y[14] / (3.0026000000000000e+01 * YOW);
  x[15] = y[15] / (3.1033999999999999e+01 * YOW);
  x[16] = y[16] / (2.8013999999999999e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 17; i++) {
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
  XW += x[2] * 1.5999000000000001e+01;     // O
  XW += x[3] * 3.1998000000000001e+01;     // O2
  XW += x[4] * 1.7007000000000001e+01;     // OH
  XW += x[5] * 1.8015000000000001e+01;     // H2O
  XW += x[6] * 3.3006000000000000e+01;     // HO2
  XW += x[7] * 1.4026999999999999e+01;     // CH2
  XW += x[8] * 1.4026999999999999e+01;     // CH2(S)
  XW += x[9] * 1.5035000000000000e+01;     // CH3
  XW += x[10] * 1.6042999999999999e+01;    // CH4
  XW += x[11] * 2.8009999999999998e+01;    // CO
  XW += x[12] * 4.4009000000000000e+01;    // CO2
  XW += x[13] * 2.9018000000000001e+01;    // HCO
  XW += x[14] * 3.0026000000000000e+01;    // CH2O
  XW += x[15] * 3.1033999999999999e+01;    // CH2OH
  XW += x[16] * 2.8013999999999999e+01;    // N2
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

  for (int i = 0; i < 17; i++) {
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
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 3.1998000000000001e+01;  // O2
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 1.8015000000000001e+01;  // H2O
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 1.4026999999999999e+01;  // CH2
  W += c[8] * 1.4026999999999999e+01;  // CH2(S)
  W += c[9] * 1.5035000000000000e+01;  // CH3
  W += c[10] * 1.6042999999999999e+01; // CH4
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 4.4009000000000000e+01; // CO2
  W += c[13] * 2.9018000000000001e+01; // HCO
  W += c[14] * 3.0026000000000000e+01; // CH2O
  W += c[15] * 3.1033999999999999e+01; // CH2OH
  W += c[16] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 17; ++id) {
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
  XW += x[2] * 1.5999000000000001e+01;       // O
  XW += x[3] * 3.1998000000000001e+01;       // O2
  XW += x[4] * 1.7007000000000001e+01;       // OH
  XW += x[5] * 1.8015000000000001e+01;       // H2O
  XW += x[6] * 3.3006000000000000e+01;       // HO2
  XW += x[7] * 1.4026999999999999e+01;       // CH2
  XW += x[8] * 1.4026999999999999e+01;       // CH2(S)
  XW += x[9] * 1.5035000000000000e+01;       // CH3
  XW += x[10] * 1.6042999999999999e+01;      // CH4
  XW += x[11] * 2.8009999999999998e+01;      // CO
  XW += x[12] * 4.4009000000000000e+01;      // CO2
  XW += x[13] * 2.9018000000000001e+01;      // HCO
  XW += x[14] * 3.0026000000000000e+01;      // CH2O
  XW += x[15] * 3.1033999999999999e+01;      // CH2OH
  XW += x[16] * 2.8013999999999999e+01;      // N2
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

  for (int i = 0; i < 17; i++) {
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
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 3.1998000000000001e+01;  // O2
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 1.8015000000000001e+01;  // H2O
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 1.4026999999999999e+01;  // CH2
  W += c[8] * 1.4026999999999999e+01;  // CH2(S)
  W += c[9] * 1.5035000000000000e+01;  // CH3
  W += c[10] * 1.6042999999999999e+01; // CH4
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 4.4009000000000000e+01; // CO2
  W += c[13] * 2.9018000000000001e+01; // HCO
  W += c[14] * 3.0026000000000000e+01; // CH2O
  W += c[15] * 3.1033999999999999e+01; // CH2OH
  W += c[16] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 17; ++id) {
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

  for (int i = 0; i < 17; i++) {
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
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.4026999999999999e+01;  // CH2
  XW += x[8] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[9] * 1.5035000000000000e+01;  // CH3
  XW += x[10] * 1.6042999999999999e+01; // CH4
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 3.1033999999999999e+01; // CH2OH
  XW += x[16] * 2.8013999999999999e+01; // N2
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
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 3.1998000000000001e+01;  // O2
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 1.8015000000000001e+01;  // H2O
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 1.4026999999999999e+01;  // CH2
  W += c[8] * 1.4026999999999999e+01;  // CH2(S)
  W += c[9] * 1.5035000000000000e+01;  // CH3
  W += c[10] * 1.6042999999999999e+01; // CH4
  W += c[11] * 2.8009999999999998e+01; // CO
  W += c[12] * 4.4009000000000000e+01; // CO2
  W += c[13] * 2.9018000000000001e+01; // HCO
  W += c[14] * 3.0026000000000000e+01; // CH2O
  W += c[15] * 3.1033999999999999e+01; // CH2OH
  W += c[16] * 2.8013999999999999e+01; // N2

  for (int id = 0; id < 17; ++id) {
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

  for (int i = 0; i < 17; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 17; i++) {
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
  for (int i = 0; i < 17; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 17; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 17; i++) {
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

  for (int i = 0; i < 17; i++) {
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
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.4026999999999999e+01;  // CH2
  XW += x[8] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[9] * 1.5035000000000000e+01;  // CH3
  XW += x[10] * 1.6042999999999999e+01; // CH4
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 3.1033999999999999e+01; // CH2OH
  XW += x[16] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 2.0160000000000000e+00 * XWinv;
  y[1] = x[1] * 1.0080000000000000e+00 * XWinv;
  y[2] = x[2] * 1.5999000000000001e+01 * XWinv;
  y[3] = x[3] * 3.1998000000000001e+01 * XWinv;
  y[4] = x[4] * 1.7007000000000001e+01 * XWinv;
  y[5] = x[5] * 1.8015000000000001e+01 * XWinv;
  y[6] = x[6] * 3.3006000000000000e+01 * XWinv;
  y[7] = x[7] * 1.4026999999999999e+01 * XWinv;
  y[8] = x[8] * 1.4026999999999999e+01 * XWinv;
  y[9] = x[9] * 1.5035000000000000e+01 * XWinv;
  y[10] = x[10] * 1.6042999999999999e+01 * XWinv;
  y[11] = x[11] * 2.8009999999999998e+01 * XWinv;
  y[12] = x[12] * 4.4009000000000000e+01 * XWinv;
  y[13] = x[13] * 2.9018000000000001e+01 * XWinv;
  y[14] = x[14] * 3.0026000000000000e+01 * XWinv;
  y[15] = x[15] * 3.1033999999999999e+01 * XWinv;
  y[16] = x[16] * 2.8013999999999999e+01 * XWinv;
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
  for (int id = 0; id < 17; ++id) {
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
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.4026999999999999e+01;  // CH2
  XW += x[8] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[9] * 1.5035000000000000e+01;  // CH3
  XW += x[10] * 1.6042999999999999e+01; // CH4
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 3.1033999999999999e+01; // CH2OH
  XW += x[16] * 2.8013999999999999e+01; // N2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 17; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 17; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 17; ++id) {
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
  CW += c[2] * 1.5999000000000001e+01;  // O
  CW += c[3] * 3.1998000000000001e+01;  // O2
  CW += c[4] * 1.7007000000000001e+01;  // OH
  CW += c[5] * 1.8015000000000001e+01;  // H2O
  CW += c[6] * 3.3006000000000000e+01;  // HO2
  CW += c[7] * 1.4026999999999999e+01;  // CH2
  CW += c[8] * 1.4026999999999999e+01;  // CH2(S)
  CW += c[9] * 1.5035000000000000e+01;  // CH3
  CW += c[10] * 1.6042999999999999e+01; // CH4
  CW += c[11] * 2.8009999999999998e+01; // CO
  CW += c[12] * 4.4009000000000000e+01; // CO2
  CW += c[13] * 2.9018000000000001e+01; // HCO
  CW += c[14] * 3.0026000000000000e+01; // CH2O
  CW += c[15] * 3.1033999999999999e+01; // CH2OH
  CW += c[16] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 2.0160000000000000e+00 * CWinv;
  y[1] = c[1] * 1.0080000000000000e+00 * CWinv;
  y[2] = c[2] * 1.5999000000000001e+01 * CWinv;
  y[3] = c[3] * 3.1998000000000001e+01 * CWinv;
  y[4] = c[4] * 1.7007000000000001e+01 * CWinv;
  y[5] = c[5] * 1.8015000000000001e+01 * CWinv;
  y[6] = c[6] * 3.3006000000000000e+01 * CWinv;
  y[7] = c[7] * 1.4026999999999999e+01 * CWinv;
  y[8] = c[8] * 1.4026999999999999e+01 * CWinv;
  y[9] = c[9] * 1.5035000000000000e+01 * CWinv;
  y[10] = c[10] * 1.6042999999999999e+01 * CWinv;
  y[11] = c[11] * 2.8009999999999998e+01 * CWinv;
  y[12] = c[12] * 4.4009000000000000e+01 * CWinv;
  y[13] = c[13] * 2.9018000000000001e+01 * CWinv;
  y[14] = c[14] * 3.0026000000000000e+01 * CWinv;
  y[15] = c[15] * 3.1033999999999999e+01 * CWinv;
  y[16] = c[16] * 2.8013999999999999e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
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
  for (int id = 0; id < 17; ++id) {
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
  for (int id = 0; id < 17; ++id) {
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
  for (int id = 0; id < 17; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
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
  cvms[2] *= 5.196863940342046e+06;  // O
  cvms[3] *= 2.598431970171023e+06;  // O2
  cvms[4] *= 4.888847308845322e+06;  // OH
  cvms[5] *= 4.615299815794193e+06;  // H2O
  cvms[6] *= 2.519076112874398e+06;  // HO2
  cvms[7] *= 5.927470320206203e+06;  // CH2
  cvms[8] *= 5.927470320206203e+06;  // CH2(S)
  cvms[9] *= 5.530071578419182e+06;  // CH3
  cvms[10] *= 5.182610869633635e+06; // CH4
  cvms[11] *= 2.968390795484913e+06; // CO
  cvms[12] *= 1.889264154639560e+06; // CO2
  cvms[13] *= 2.865277627042952e+06; // HCO
  cvms[14] *= 2.769087663409458e+06; // CH2O
  cvms[15] *= 2.679146297013998e+06; // CH2OH
  cvms[16] *= 2.967966951578939e+06; // N2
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
  cpms[2] *= 5.196863940342046e+06;  // O
  cpms[3] *= 2.598431970171023e+06;  // O2
  cpms[4] *= 4.888847308845322e+06;  // OH
  cpms[5] *= 4.615299815794193e+06;  // H2O
  cpms[6] *= 2.519076112874398e+06;  // HO2
  cpms[7] *= 5.927470320206203e+06;  // CH2
  cpms[8] *= 5.927470320206203e+06;  // CH2(S)
  cpms[9] *= 5.530071578419182e+06;  // CH3
  cpms[10] *= 5.182610869633635e+06; // CH4
  cpms[11] *= 2.968390795484913e+06; // CO
  cpms[12] *= 1.889264154639560e+06; // CO2
  cpms[13] *= 2.865277627042952e+06; // HCO
  cpms[14] *= 2.769087663409458e+06; // CH2O
  cpms[15] *= 2.679146297013998e+06; // CH2OH
  cpms[16] *= 2.967966951578939e+06; // N2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 17; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 17; i++) {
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
  sms[2] *= 5.196863940342046e+06;  // O
  sms[3] *= 2.598431970171023e+06;  // O2
  sms[4] *= 4.888847308845322e+06;  // OH
  sms[5] *= 4.615299815794193e+06;  // H2O
  sms[6] *= 2.519076112874398e+06;  // HO2
  sms[7] *= 5.927470320206203e+06;  // CH2
  sms[8] *= 5.927470320206203e+06;  // CH2(S)
  sms[9] *= 5.530071578419182e+06;  // CH3
  sms[10] *= 5.182610869633635e+06; // CH4
  sms[11] *= 2.968390795484913e+06; // CO
  sms[12] *= 1.889264154639560e+06; // CO2
  sms[13] *= 2.865277627042952e+06; // HCO
  sms[14] *= 2.769087663409458e+06; // CH2O
  sms[15] *= 2.679146297013998e+06; // CH2OH
  sms[16] *= 2.967966951578939e+06; // N2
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

  // reaction 28: CH2 + H (+M) <=> CH3 (+M)
  qf[0] = sc[1] * sc[7];
  qr[0] = sc[9];

  // reaction 29: CH3 + H (+M) <=> CH4 (+M)
  qf[1] = sc[1] * sc[9];
  qr[1] = sc[10];

  // reaction 31: H + HCO (+M) <=> CH2O (+M)
  qf[2] = sc[1] * sc[13];
  qr[2] = sc[14];

  // reaction 33: CH2O + H (+M) <=> CH2OH (+M)
  qf[3] = sc[1] * sc[14];
  qr[3] = sc[15];

  // reaction 38: CO + H2 (+M) <=> CH2O (+M)
  qf[4] = sc[0] * sc[11];
  qr[4] = sc[14];

  // reaction 0: 2 O + M <=> O2 + M
  qf[5] = (sc[2] * sc[2]);
  qr[5] = sc[3];

  // reaction 1: H + O + M <=> OH + M
  qf[6] = sc[1] * sc[2];
  qr[6] = sc[4];

  // reaction 8: CO + O + M <=> CO2 + M
  qf[7] = sc[2] * sc[11];
  qr[7] = sc[12];

  // reaction 15: H + O2 + M <=> HO2 + M
  qf[8] = sc[1] * sc[3];
  qr[8] = sc[6];

  // reaction 16: H + O2 + O2 <=> HO2 + O2
  qf[9] = sc[1] * (sc[3] * sc[3]);
  qr[9] = sc[3] * sc[6];

  // reaction 17: H + O2 + H2O <=> HO2 + H2O
  qf[10] = sc[1] * sc[3] * sc[5];
  qr[10] = sc[5] * sc[6];

  // reaction 18: H + O2 + N2 <=> HO2 + N2
  qf[11] = sc[1] * sc[3] * sc[16];
  qr[11] = sc[6] * sc[16];

  // reaction 20: 2 H + M <=> H2 + M
  qf[12] = (sc[1] * sc[1]);
  qr[12] = sc[0];

  // reaction 21: 2 H + H2 <=> H2 + H2
  qf[13] = sc[0] * (sc[1] * sc[1]);
  qr[13] = (sc[0] * sc[0]);

  // reaction 22: 2 H + H2O <=> H2 + H2O
  qf[14] = (sc[1] * sc[1]) * sc[5];
  qr[14] = sc[0] * sc[5];

  // reaction 23: 2 H + CO2 <=> H2 + CO2
  qf[15] = (sc[1] * sc[1]) * sc[12];
  qr[15] = sc[0] * sc[12];

  // reaction 24: H + OH + M <=> H2O + M
  qf[16] = sc[1] * sc[4];
  qr[16] = sc[5];

  // reaction 69: HCO + H2O <=> CO + H + H2O
  qf[17] = sc[5] * sc[13];
  qr[17] = sc[1] * sc[5] * sc[11];

  // reaction 70: HCO + M <=> CO + H + M
  qf[18] = sc[13];
  qr[18] = sc[1] * sc[11];

  // reaction 2: H2 + O <=> H + OH
  qf[19] = sc[0] * sc[2];
  qr[19] = sc[1] * sc[4];

  // reaction 3: HO2 + O <=> O2 + OH
  qf[20] = sc[2] * sc[6];
  qr[20] = sc[3] * sc[4];

  // reaction 4: CH2 + O <=> H + HCO
  qf[21] = sc[2] * sc[7];
  qr[21] = sc[1] * sc[13];

  // reaction 5: CH2(S) + O <=> CO + H2
  qf[22] = sc[2] * sc[8];
  qr[22] = sc[0] * sc[11];

  // reaction 6: CH3 + O <=> CH2O + H
  qf[23] = sc[2] * sc[9];
  qr[23] = sc[1] * sc[14];

  // reaction 7: CH4 + O <=> CH3 + OH
  qf[24] = sc[2] * sc[10];
  qr[24] = sc[4] * sc[9];

  // reaction 9: HCO + O <=> CO + OH
  qf[25] = sc[2] * sc[13];
  qr[25] = sc[4] * sc[11];

  // reaction 10: HCO + O <=> CO2 + H
  qf[26] = sc[2] * sc[13];
  qr[26] = sc[1] * sc[12];

  // reaction 11: CH2O + O <=> HCO + OH
  qf[27] = sc[2] * sc[14];
  qr[27] = sc[4] * sc[13];

  // reaction 12: CH2OH + O <=> CH2O + OH
  qf[28] = sc[2] * sc[15];
  qr[28] = sc[4] * sc[14];

  // reaction 13: CO + O2 <=> CO2 + O
  qf[29] = sc[3] * sc[11];
  qr[29] = sc[2] * sc[12];

  // reaction 14: CH2O + O2 <=> HCO + HO2
  qf[30] = sc[3] * sc[14];
  qr[30] = sc[6] * sc[13];

  // reaction 19: H + O2 <=> O + OH
  qf[31] = sc[1] * sc[3];
  qr[31] = sc[2] * sc[4];

  // reaction 25: H + HO2 <=> H2O + O
  qf[32] = sc[1] * sc[6];
  qr[32] = sc[2] * sc[5];

  // reaction 26: H + HO2 <=> H2 + O2
  qf[33] = sc[1] * sc[6];
  qr[33] = sc[0] * sc[3];

  // reaction 27: H + HO2 <=> 2 OH
  qf[34] = sc[1] * sc[6];
  qr[34] = (sc[4] * sc[4]);

  // reaction 30: CH4 + H <=> CH3 + H2
  qf[35] = sc[1] * sc[10];
  qr[35] = sc[0] * sc[9];

  // reaction 32: H + HCO <=> CO + H2
  qf[36] = sc[1] * sc[13];
  qr[36] = sc[0] * sc[11];

  // reaction 34: CH2O + H <=> H2 + HCO
  qf[37] = sc[1] * sc[14];
  qr[37] = sc[0] * sc[13];

  // reaction 35: CH2OH + H <=> CH2O + H2
  qf[38] = sc[1] * sc[15];
  qr[38] = sc[0] * sc[14];

  // reaction 36: CH2OH + H <=> CH3 + OH
  qf[39] = sc[1] * sc[15];
  qr[39] = sc[4] * sc[9];

  // reaction 37: CH2OH + H <=> CH2(S) + H2O
  qf[40] = sc[1] * sc[15];
  qr[40] = sc[5] * sc[8];

  // reaction 39: H2 + OH <=> H + H2O
  qf[41] = sc[0] * sc[4];
  qr[41] = sc[1] * sc[5];

  // reaction 40: 2 OH <=> H2O + O
  qf[42] = (sc[4] * sc[4]);
  qr[42] = sc[2] * sc[5];

  // reaction 41: HO2 + OH <=> H2O + O2
  qf[43] = sc[4] * sc[6];
  qr[43] = sc[3] * sc[5];

  // reaction 42: CH2 + OH <=> CH2O + H
  qf[44] = sc[4] * sc[7];
  qr[44] = sc[1] * sc[14];

  // reaction 43: CH2(S) + OH <=> CH2O + H
  qf[45] = sc[4] * sc[8];
  qr[45] = sc[1] * sc[14];

  // reaction 44: CH3 + OH <=> CH2 + H2O
  qf[46] = sc[4] * sc[9];
  qr[46] = sc[5] * sc[7];

  // reaction 45: CH3 + OH <=> CH2(S) + H2O
  qf[47] = sc[4] * sc[9];
  qr[47] = sc[5] * sc[8];

  // reaction 46: CH4 + OH <=> CH3 + H2O
  qf[48] = sc[4] * sc[10];
  qr[48] = sc[5] * sc[9];

  // reaction 47: CO + OH <=> CO2 + H
  qf[49] = sc[4] * sc[11];
  qr[49] = sc[1] * sc[12];

  // reaction 48: HCO + OH <=> CO + H2O
  qf[50] = sc[4] * sc[13];
  qr[50] = sc[5] * sc[11];

  // reaction 49: CH2O + OH <=> H2O + HCO
  qf[51] = sc[4] * sc[14];
  qr[51] = sc[5] * sc[13];

  // reaction 50: CH2OH + OH <=> CH2O + H2O
  qf[52] = sc[4] * sc[15];
  qr[52] = sc[5] * sc[14];

  // reaction 51: CH2 + HO2 <=> CH2O + OH
  qf[53] = sc[6] * sc[7];
  qr[53] = sc[4] * sc[14];

  // reaction 52: CH3 + HO2 <=> CH4 + O2
  qf[54] = sc[6] * sc[9];
  qr[54] = sc[3] * sc[10];

  // reaction 53: CO + HO2 <=> CO2 + OH
  qf[55] = sc[6] * sc[11];
  qr[55] = sc[4] * sc[12];

  // reaction 54: CH2 + O2 <=> HCO + OH
  qf[56] = sc[3] * sc[7];
  qr[56] = sc[4] * sc[13];

  // reaction 55: CH2 + H2 <=> CH3 + H
  qf[57] = sc[0] * sc[7];
  qr[57] = sc[1] * sc[9];

  // reaction 56: CH2 + CH4 <=> 2 CH3
  qf[58] = sc[7] * sc[10];
  qr[58] = (sc[9] * sc[9]);

  // reaction 57: CH2(S) + N2 <=> CH2 + N2
  qf[59] = sc[8] * sc[16];
  qr[59] = sc[7] * sc[16];

  // reaction 58: CH2(S) + O2 <=> CO + H + OH
  qf[60] = sc[3] * sc[8];
  qr[60] = sc[1] * sc[4] * sc[11];

  // reaction 59: CH2(S) + O2 <=> CO + H2O
  qf[61] = sc[3] * sc[8];
  qr[61] = sc[5] * sc[11];

  // reaction 60: CH2(S) + H2 <=> CH3 + H
  qf[62] = sc[0] * sc[8];
  qr[62] = sc[1] * sc[9];

  // reaction 61: CH2(S) + H2O <=> CH2 + H2O
  qf[63] = sc[5] * sc[8];
  qr[63] = sc[5] * sc[7];

  // reaction 62: CH2(S) + CH4 <=> 2 CH3
  qf[64] = sc[8] * sc[10];
  qr[64] = (sc[9] * sc[9]);

  // reaction 63: CH2(S) + CO <=> CH2 + CO
  qf[65] = sc[8] * sc[11];
  qr[65] = sc[7] * sc[11];

  // reaction 64: CH2(S) + CO2 <=> CH2 + CO2
  qf[66] = sc[8] * sc[12];
  qr[66] = sc[7] * sc[12];

  // reaction 65: CH2(S) + CO2 <=> CH2O + CO
  qf[67] = sc[8] * sc[12];
  qr[67] = sc[11] * sc[14];

  // reaction 66: CH3 + O2 <=> CH2O + OH
  qf[68] = sc[3] * sc[9];
  qr[68] = sc[4] * sc[14];

  // reaction 67: CH3 + HCO <=> CH4 + CO
  qf[69] = sc[9] * sc[13];
  qr[69] = sc[10] * sc[11];

  // reaction 68: CH2O + CH3 <=> CH4 + HCO
  qf[70] = sc[9] * sc[14];
  qr[70] = sc[10] * sc[13];

  // reaction 71: HCO + O2 <=> CO + HO2
  qf[71] = sc[3] * sc[13];
  qr[71] = sc[6] * sc[11];

  // reaction 72: CH2OH + O2 <=> CH2O + HO2
  qf[72] = sc[3] * sc[15];
  qr[72] = sc[6] * sc[14];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 17; ++i) {
    mixture += sc[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + sc[0] + (5) * sc[5] + sc[10] + (0.5) * sc[11] + sc[12];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  // compute the Gibbs free energy
  amrex::Real g_RT[17];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[17] = {}, inv_ge[17] = {};
  if (kc_fast) {
    for (int i = 0; i < 17; ++i) {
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
  k_f = 120000.0 * (invT);
  Corr = mixture + (1.4) * sc[0] + (14.4) * sc[5] + sc[10] + (0.75) * sc[11] +
         (2.6) * sc[12];
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (inv_ge[3] * ge[2] * ge[2])
                    : exp(-(2.000000 * g_RT[2] - g_RT[3]))) *
           (refC);
  // reaction 1:  H + O + M <=> OH + M
  k_f = 500000.0 * (invT);
  Corr = tb0;
  qf[6] *= Corr * k_f;
  qr[6] *= Corr * k_f *
           (kc_fast ? (inv_ge[4] * ge[1] * ge[2])
                    : exp(-(g_RT[1] + g_RT[2] - g_RT[4]))) *
           (refC);
  // reaction 2:  H2 + O <=> H + OH
  k_f = 0.05 * exp((2.67) * logT - (3165.25086570724) * invT);
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (ge[0] * inv_ge[4] * ge[2] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[2] - g_RT[4])));
  // reaction 3:  HO2 + O <=> O2 + OH
  k_f = 20000000.0;
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[3] * ge[2])
                           : exp(-(g_RT[2] - g_RT[3] - g_RT[4] + g_RT[6])));
  // reaction 4:  CH2 + O <=> H + HCO
  k_f = 80000000.0;
  qf[21] *= k_f;
  qr[21] *= k_f * (kc_fast ? (inv_ge[13] * inv_ge[1] * ge[2] * ge[7])
                           : exp(-(-g_RT[1] + g_RT[2] + g_RT[7] - g_RT[13])));
  // reaction 5:  CH2(S) + O <=> CO + H2
  k_f = 15000000.0;
  qf[22] *= k_f;
  qr[22] *= k_f * (kc_fast ? (inv_ge[0] * inv_ge[11] * ge[2] * ge[8])
                           : exp(-(-g_RT[0] + g_RT[2] + g_RT[8] - g_RT[11])));
  // reaction 6:  CH3 + O <=> CH2O + H
  k_f = 84300000.0;
  qf[23] *= k_f;
  qr[23] *= k_f * (kc_fast ? (ge[9] * inv_ge[1] * inv_ge[14] * ge[2])
                           : exp(-(-g_RT[1] + g_RT[2] + g_RT[9] - g_RT[14])));
  // reaction 7:  CH4 + O <=> CH3 + OH
  k_f = 1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f * (kc_fast ? (inv_ge[4] * ge[10] * ge[2] * inv_ge[9])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[9] + g_RT[10])));
  // reaction 8:  CO + O + M <=> CO2 + M
  k_f = 602.0 * exp(-(1509.6586004963) * invT);
  Corr = mixture + sc[0] + (5) * sc[3] + (5) * sc[5] + sc[10] + (0.5) * sc[11] +
         (2.5) * sc[12];
  qf[7] *= Corr * k_f;
  qr[7] *= Corr * k_f *
           (kc_fast ? (ge[11] * ge[2] * inv_ge[12])
                    : exp(-(g_RT[2] + g_RT[11] - g_RT[12]))) *
           (refC);
  // reaction 9:  HCO + O <=> CO + OH
  k_f = 30000000.0;
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (inv_ge[4] * ge[13] * inv_ge[11] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[11] + g_RT[13])));
  // reaction 10:  HCO + O <=> CO2 + H
  k_f = 30000000.0;
  qf[26] *= k_f;
  qr[26] *= k_f * (kc_fast ? (ge[13] * inv_ge[1] * ge[2] * inv_ge[12])
                           : exp(-(-g_RT[1] + g_RT[2] - g_RT[12] + g_RT[13])));
  // reaction 11:  CH2O + O <=> HCO + OH
  k_f = 39000000.0 * exp(-(1781.39714858563) * invT);
  qf[27] *= k_f;
  qr[27] *= k_f * (kc_fast ? (inv_ge[4] * inv_ge[13] * ge[14] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[13] + g_RT[14])));
  // reaction 12:  CH2OH + O <=> CH2O + OH
  k_f = 10000000.0;
  qf[28] *= k_f;
  qr[28] *= k_f * (kc_fast ? (inv_ge[4] * ge[15] * inv_ge[14] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[14] + g_RT[15])));
  // reaction 13:  CO + O2 <=> CO2 + O
  k_f = 2500000.0 * exp(-(24053.893701241) * invT);
  qf[29] *= k_f;
  qr[29] *= k_f * (kc_fast ? (ge[3] * ge[11] * inv_ge[12] * inv_ge[2])
                           : exp(-(-g_RT[2] + g_RT[3] + g_RT[11] - g_RT[12])));
  // reaction 14:  CH2O + O2 <=> HCO + HO2
  k_f = 100000000.0 * exp(-(20128.7813399506) * invT);
  qf[30] *= k_f;
  qr[30] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * inv_ge[13] * ge[14])
                           : exp(-(g_RT[3] - g_RT[6] - g_RT[13] + g_RT[14])));
  // reaction 15:  H + O2 + M <=> HO2 + M
  k_f = 2800000.0 * exp((-0.86) * logT);
  Corr = mixture + (-1) * sc[3] + (-1) * sc[5] + (-0.25) * sc[11] +
         (0.5) * sc[12] + (-1) * sc[16];
  qf[8] *= Corr * k_f;
  qr[8] *= Corr * k_f *
           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
           (refC);
  // reaction 16:  H + O2 + O2 <=> HO2 + O2
  k_f = 300000000.0 * exp((-1.72) * logT);
  qf[9] *= k_f;
  qr[9] *= k_f *
           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
           (refC);
  // reaction 17:  H + O2 + H2O <=> HO2 + H2O
  k_f = 9380000.0 * exp((-0.76) * logT);
  qf[10] *= k_f;
  qr[10] *= k_f *
            (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                     : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
            (refC);
  // reaction 18:  H + O2 + N2 <=> HO2 + N2
  k_f = 375000000.0 * exp((-1.72) * logT);
  qf[11] *= k_f;
  qr[11] *= k_f *
            (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                     : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
            (refC);
  // reaction 19:  H + O2 <=> O + OH
  k_f = 83000000.0 * exp(-(7252.90313631771) * invT);
  qf[31] *= k_f;
  qr[31] *= k_f * (kc_fast ? (inv_ge[4] * ge[3] * ge[1] * inv_ge[2])
                           : exp(-(g_RT[1] - g_RT[2] + g_RT[3] - g_RT[4])));
  // reaction 20:  2 H + M <=> H2 + M
  k_f = 1000000.0 * (invT);
  Corr = mixture + (-1) * sc[0] + (-1) * sc[5] + sc[10] + (-1) * sc[12];
  qf[12] *= Corr * k_f;
  qr[12] *= Corr * k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 21:  2 H + H2 <=> H2 + H2
  k_f = 90000.0 * exp((-0.6) * logT);
  qf[13] *= k_f;
  qr[13] *= k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 22:  2 H + H2O <=> H2 + H2O
  k_f = 60000000.0 * exp((-1.25) * logT);
  qf[14] *= k_f;
  qr[14] *= k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 23:  2 H + CO2 <=> H2 + CO2
  k_f = 550000000.0 * (invT * invT);
  qf[15] *= k_f;
  qr[15] *= k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 24:  H + OH + M <=> H2O + M
  k_f = 22000000000.0 * (invT * invT);
  Corr = mixture + (-0.27) * sc[0] + (2.65) * sc[5] + sc[10];
  qf[16] *= Corr * k_f;
  qr[16] *= Corr * k_f *
            (kc_fast ? (ge[4] * ge[1] * inv_ge[5])
                     : exp(-(g_RT[1] + g_RT[4] - g_RT[5]))) *
            (refC);
  // reaction 25:  H + HO2 <=> H2O + O
  k_f = 3970000.0 * exp(-(337.660306977672) * invT);
  qf[32] *= k_f;
  qr[32] *= k_f * (kc_fast ? (ge[6] * ge[1] * inv_ge[2] * inv_ge[5])
                           : exp(-(g_RT[1] - g_RT[2] - g_RT[5] + g_RT[6])));
  // reaction 26:  H + HO2 <=> H2 + O2
  k_f = 28000000.0 * exp(-(537.438461776682) * invT);
  qf[33] *= k_f;
  qr[33] *= k_f * (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[3] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[3] + g_RT[6])));
  // reaction 27:  H + HO2 <=> 2 OH
  k_f = 134000000.0 * exp(-(319.544403771716) * invT);
  qf[34] *= k_f;
  qr[34] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[4] * ge[1])
                           : exp(-(g_RT[1] - 2.000000 * g_RT[4] + g_RT[6])));
  // reaction 28:  CH2 + H (+M) <=> CH3 (+M)
  k_f = 25000000000.0 * exp((-0.8) * logT);
  {
    const amrex::Real lnPred = lntb0 + (11.759785542901755) + (-2.34) * logT -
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
  qf[0] *= Corr * k_f;
  qr[0] *= Corr * k_f *
           (kc_fast ? (inv_ge[9] * ge[1] * ge[7])
                    : exp(-(g_RT[1] + g_RT[7] - g_RT[9]))) *
           (refC);
  // reaction 29:  CH3 + H (+M) <=> CH4 (+M)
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
  qf[1] *= Corr * k_f;
  qr[1] *= Corr * k_f *
           (kc_fast ? (ge[9] * inv_ge[10] * ge[1])
                    : exp(-(g_RT[1] + g_RT[9] - g_RT[10]))) *
           (refC);
  // reaction 30:  CH4 + H <=> CH3 + H2
  k_f = 660.0 * exp((1.62) * logT - (5454.89974312662) * invT);
  qf[35] *= k_f;
  qr[35] *= k_f * (kc_fast ? (inv_ge[0] * ge[10] * ge[1] * inv_ge[9])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT[10])));
  // reaction 31:  H + HCO (+M) <=> CH2O (+M)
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
  qf[2] *= Corr * k_f;
  qr[2] *= Corr * k_f *
           (kc_fast ? (ge[13] * inv_ge[14] * ge[1])
                    : exp(-(g_RT[1] + g_RT[13] - g_RT[14]))) *
           (refC);
  // reaction 32:  H + HCO <=> CO + H2
  k_f = 73400000.0;
  qf[36] *= k_f;
  qr[36] *= k_f * (kc_fast ? (inv_ge[0] * ge[13] * inv_ge[11] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT[13])));
  // reaction 33:  CH2O + H (+M) <=> CH2OH (+M)
  k_f = 540000.0 * exp((0.454) * logT - (1811.59032059556) * invT);
  {
    const amrex::Real lnPred = lntb0 + (33.091394341810954) + (-5.274) * logT -
                               (1474.4332331513838) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.2813 * exp(-T * 0.00970873786407767) +
      0.7187 * exp(-T * 0.000774593338497289) + exp(-4160.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[3] *= Corr * k_f;
  qr[3] *= Corr * k_f *
           (kc_fast ? (inv_ge[15] * ge[14] * ge[1])
                    : exp(-(g_RT[1] + g_RT[14] - g_RT[15]))) *
           (refC);
  // reaction 34:  CH2O + H <=> H2 + HCO
  k_f = 23000.0 * exp((1.05) * logT - (1648.04397220846) * invT);
  qf[37] *= k_f;
  qr[37] *= k_f * (kc_fast ? (inv_ge[0] * inv_ge[13] * ge[14] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[13] + g_RT[14])));
  // reaction 35:  CH2OH + H <=> CH2O + H2
  k_f = 20000000.0;
  qf[38] *= k_f;
  qr[38] *= k_f * (kc_fast ? (inv_ge[0] * ge[15] * inv_ge[14] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[14] + g_RT[15])));
  // reaction 36:  CH2OH + H <=> CH3 + OH
  k_f = 12000000.0;
  qf[39] *= k_f;
  qr[39] *= k_f * (kc_fast ? (inv_ge[4] * ge[15] * ge[1] * inv_ge[9])
                           : exp(-(g_RT[1] - g_RT[4] - g_RT[9] + g_RT[15])));
  // reaction 37:  CH2OH + H <=> CH2(S) + H2O
  k_f = 6000000.0;
  qf[40] *= k_f;
  qr[40] *= k_f * (kc_fast ? (ge[15] * ge[1] * inv_ge[8] * inv_ge[5])
                           : exp(-(g_RT[1] - g_RT[5] - g_RT[8] + g_RT[15])));
  // reaction 38:  CO + H2 (+M) <=> CH2O (+M)
  k_f = 43.0 * exp((1.5) * logT - (40056.2748665018) * invT);
  {
    const amrex::Real lnPred = lntb0 + (32.400917096820216) + (-4.92) * logT -
                               (2390.2927841191413) * invT;
    const amrex::Real redP = exp(lnPred);
    const amrex::Real F = redP / (1.0 + redP);
    const amrex::Real lnFcent = log(
      0.0679999999999999 * exp(-T * 0.0050761421319797) +
      0.932 * exp(-T * 0.000649350649350649) + exp(-10300.0 * invT));
    const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
    const amrex::Real troe =
      troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
    const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
    Corr = F * F_troe;
  }
  qf[4] *= Corr * k_f;
  qr[4] *= Corr * k_f *
           (kc_fast ? (ge[0] * inv_ge[14] * ge[11])
                    : exp(-(g_RT[0] + g_RT[11] - g_RT[14]))) *
           (refC);
  // reaction 39:  H2 + OH <=> H + H2O
  k_f = 216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[41] *= k_f;
  qr[41] *= k_f * (kc_fast ? (ge[0] * ge[4] * inv_ge[1] * inv_ge[5])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[4] - g_RT[5])));
  // reaction 40:  2 OH <=> H2O + O
  k_f = 0.0357 * exp((2.4) * logT - (-1061.7932156824) * invT);
  qf[42] *= k_f;
  qr[42] *= k_f * (kc_fast ? (ge[4] * ge[4] * inv_ge[2] * inv_ge[5])
                           : exp(-(-g_RT[2] + 2.000000 * g_RT[4] - g_RT[5])));
  // reaction 41:  HO2 + OH <=> H2O + O2
  k_f = 29000000.0 * exp(-(-251.609766749383) * invT);
  qf[43] *= k_f;
  qr[43] *= k_f * (kc_fast ? (ge[4] * inv_ge[3] * ge[6] * inv_ge[5])
                           : exp(-(-g_RT[3] + g_RT[4] - g_RT[5] + g_RT[6])));
  // reaction 42:  CH2 + OH <=> CH2O + H
  k_f = 20000000.0;
  qf[44] *= k_f;
  qr[44] *= k_f * (kc_fast ? (ge[4] * inv_ge[14] * inv_ge[1] * ge[7])
                           : exp(-(-g_RT[1] + g_RT[4] + g_RT[7] - g_RT[14])));
  // reaction 43:  CH2(S) + OH <=> CH2O + H
  k_f = 30000000.0;
  qf[45] *= k_f;
  qr[45] *= k_f * (kc_fast ? (ge[4] * inv_ge[14] * inv_ge[1] * ge[8])
                           : exp(-(-g_RT[1] + g_RT[4] + g_RT[8] - g_RT[14])));
  // reaction 44:  CH3 + OH <=> CH2 + H2O
  k_f = 56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
  qf[46] *= k_f;
  qr[46] *= k_f * (kc_fast ? (ge[4] * ge[9] * inv_ge[7] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[7] + g_RT[9])));
  // reaction 45:  CH3 + OH <=> CH2(S) + H2O
  k_f = 25010000.0;
  qf[47] *= k_f;
  qr[47] *= k_f * (kc_fast ? (ge[4] * ge[9] * inv_ge[8] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[8] + g_RT[9])));
  // reaction 46:  CH4 + OH <=> CH3 + H2O
  k_f = 100.0 * exp((1.6) * logT - (1570.04494451615) * invT);
  qf[48] *= k_f;
  qr[48] *= k_f * (kc_fast ? (ge[4] * inv_ge[9] * inv_ge[5] * ge[10])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[9] + g_RT[10])));
  // reaction 47:  CO + OH <=> CO2 + H
  k_f = 47.6 * exp((1.228) * logT - (35.2253673449136) * invT);
  qf[49] *= k_f;
  qr[49] *= k_f * (kc_fast ? (ge[4] * ge[11] * inv_ge[12] * inv_ge[1])
                           : exp(-(-g_RT[1] + g_RT[4] + g_RT[11] - g_RT[12])));
  // reaction 48:  HCO + OH <=> CO + H2O
  k_f = 50000000.0;
  qf[50] *= k_f;
  qr[50] *= k_f * (kc_fast ? (ge[4] * ge[13] * inv_ge[11] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[11] + g_RT[13])));
  // reaction 49:  CH2O + OH <=> H2O + HCO
  k_f = 3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
  qf[51] *= k_f;
  qr[51] *= k_f * (kc_fast ? (ge[4] * inv_ge[13] * ge[14] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[13] + g_RT[14])));
  // reaction 50:  CH2OH + OH <=> CH2O + H2O
  k_f = 5000000.0;
  qf[52] *= k_f;
  qr[52] *= k_f * (kc_fast ? (ge[4] * ge[15] * inv_ge[14] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[14] + g_RT[15])));
  // reaction 51:  CH2 + HO2 <=> CH2O + OH
  k_f = 20000000.0;
  qf[53] *= k_f;
  qr[53] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[14] * ge[7])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[14])));
  // reaction 52:  CH3 + HO2 <=> CH4 + O2
  k_f = 1000000.0;
  qf[54] *= k_f;
  qr[54] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * ge[9] * inv_ge[10])
                           : exp(-(-g_RT[3] + g_RT[6] + g_RT[9] - g_RT[10])));
  // reaction 53:  CO + HO2 <=> CO2 + OH
  k_f = 150000000.0 * exp(-(11875.9809905709) * invT);
  qf[55] *= k_f;
  qr[55] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * ge[11] * inv_ge[12])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[11] - g_RT[12])));
  // reaction 54:  CH2 + O2 <=> HCO + OH
  k_f = 13200000.0 * exp(-(754.829300248149) * invT);
  qf[56] *= k_f;
  qr[56] *= k_f * (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[13] * ge[7])
                           : exp(-(g_RT[3] - g_RT[4] + g_RT[7] - g_RT[13])));
  // reaction 55:  CH2 + H2 <=> CH3 + H
  k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
  qf[57] *= k_f;
  qr[57] *= k_f * (kc_fast ? (ge[0] * inv_ge[9] * ge[7] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[7] - g_RT[9])));
  // reaction 56:  CH2 + CH4 <=> 2 CH3
  k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
  qf[58] *= k_f;
  qr[58] *= k_f * (kc_fast ? (inv_ge[9] * inv_ge[9] * ge[7] * ge[10])
                           : exp(-(g_RT[7] - 2.000000 * g_RT[9] + g_RT[10])));
  // reaction 57:  CH2(S) + N2 <=> CH2 + N2
  k_f = 15000000.0 * exp(-(301.93172009926) * invT);
  qf[59] *= k_f;
  qr[59] *= k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8])));
  // reaction 58:  CH2(S) + O2 <=> CO + H + OH
  k_f = 28000000.0;
  qf[60] *= k_f;
  qr[60] *=
    k_f *
    (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[11] * inv_ge[1] * ge[8])
             : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] + g_RT[8] - g_RT[11]))) *
    (refCinv);
  // reaction 59:  CH2(S) + O2 <=> CO + H2O
  k_f = 12000000.0;
  qf[61] *= k_f;
  qr[61] *= k_f * (kc_fast ? (ge[3] * inv_ge[11] * inv_ge[5] * ge[8])
                           : exp(-(g_RT[3] - g_RT[5] + g_RT[8] - g_RT[11])));
  // reaction 60:  CH2(S) + H2 <=> CH3 + H
  k_f = 70000000.0;
  qf[62] *= k_f;
  qr[62] *= k_f * (kc_fast ? (ge[0] * inv_ge[9] * ge[8] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[8] - g_RT[9])));
  // reaction 61:  CH2(S) + H2O <=> CH2 + H2O
  k_f = 30000000.0;
  qf[63] *= k_f;
  qr[63] *= k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8])));
  // reaction 62:  CH2(S) + CH4 <=> 2 CH3
  k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
  qf[64] *= k_f;
  qr[64] *= k_f * (kc_fast ? (inv_ge[9] * inv_ge[9] * ge[8] * ge[10])
                           : exp(-(g_RT[8] - 2.000000 * g_RT[9] + g_RT[10])));
  // reaction 63:  CH2(S) + CO <=> CH2 + CO
  k_f = 9000000.0;
  qf[65] *= k_f;
  qr[65] *= k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8])));
  // reaction 64:  CH2(S) + CO2 <=> CH2 + CO2
  k_f = 7000000.0;
  qf[66] *= k_f;
  qr[66] *= k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8])));
  // reaction 65:  CH2(S) + CO2 <=> CH2O + CO
  k_f = 14000000.0;
  qf[67] *= k_f;
  qr[67] *= k_f * (kc_fast ? (inv_ge[11] * ge[12] * ge[8] * inv_ge[14])
                           : exp(-(g_RT[8] - g_RT[11] + g_RT[12] - g_RT[14])));
  // reaction 66:  CH3 + O2 <=> CH2O + OH
  k_f = 36000.0 * exp(-(4498.78262947897) * invT);
  qf[68] *= k_f;
  qr[68] *= k_f * (kc_fast ? (inv_ge[4] * ge[3] * ge[9] * inv_ge[14])
                           : exp(-(g_RT[3] - g_RT[4] + g_RT[9] - g_RT[14])));
  // reaction 67:  CH3 + HCO <=> CH4 + CO
  k_f = 26480000.0;
  qf[69] *= k_f;
  qr[69] *= k_f * (kc_fast ? (ge[13] * inv_ge[10] * ge[9] * inv_ge[11])
                           : exp(-(g_RT[9] - g_RT[10] - g_RT[11] + g_RT[13])));
  // reaction 68:  CH2O + CH3 <=> CH4 + HCO
  k_f = 0.00332 * exp((2.81) * logT - (2948.86646630277) * invT);
  qf[70] *= k_f;
  qr[70] *= k_f * (kc_fast ? (inv_ge[13] * ge[9] * ge[14] * inv_ge[10])
                           : exp(-(g_RT[9] - g_RT[10] - g_RT[13] + g_RT[14])));
  // reaction 69:  HCO + H2O <=> CO + H + H2O
  k_f = 2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f *
            (kc_fast ? (ge[13] * inv_ge[11] * inv_ge[1])
                     : exp(-(-g_RT[1] - g_RT[11] + g_RT[13]))) *
            (refCinv);
  // reaction 70:  HCO + M <=> CO + H + M
  k_f = 187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  Corr = mixture + sc[0] + (-1) * sc[5] + sc[10] + (0.5) * sc[11] + sc[12];
  qf[18] *= Corr * k_f;
  qr[18] *= Corr * k_f *
            (kc_fast ? (ge[13] * inv_ge[11] * inv_ge[1])
                     : exp(-(-g_RT[1] - g_RT[11] + g_RT[13]))) *
            (refCinv);
  // reaction 71:  HCO + O2 <=> CO + HO2
  k_f = 7600000.0 * exp(-(201.287813399506) * invT);
  qf[71] *= k_f;
  qr[71] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge[13] * inv_ge[11])
                           : exp(-(g_RT[3] - g_RT[6] - g_RT[11] + g_RT[13])));
  // reaction 72:  CH2OH + O2 <=> CH2O + HO2
  k_f = 18000000.0 * exp(-(452.897580148889) * invT);
  qf[72] *= k_f;
  qr[72] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge[15] * inv_ge[14])
                           : exp(-(g_RT[3] - g_RT[6] - g_RT[14] + g_RT[15])));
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

  for (int i = 0; i < 17; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 17; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[17];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[17] = {}, inv_ge[17] = {};
  if (kc_fast) {
    for (int i = 0; i < 17; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + sc[0] + (5) * sc[5] + sc[10] + (0.5) * sc[11] + sc[12];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  {
    // reaction 28:  CH2 + H (+M) <=> CH3 (+M)
    const amrex::Real k_f = 25000000000.0 * exp((-0.8) * logT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb0 + (11.759785542901755) + (-2.34) * logT -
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[9] * ge[1] * ge[7])
                                    : exp(-(g_RT[1] + g_RT[7] - g_RT[9]))) *
                           (refC) * (sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[7] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 29:  CH3 + H (+M) <=> CH4 (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[9]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[9] * inv_ge[10] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[9] - g_RT[10]))) *
                           (refC) * (sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 31:  H + HCO (+M) <=> CH2O (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[13]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[13] * inv_ge[14] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[13] - g_RT[14]))) *
                           (refC) * (sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[13] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 33:  CH2O + H (+M) <=> CH2OH (+M)
    const amrex::Real k_f =
      540000.0 * exp((0.454) * logT - (1811.59032059556) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb0 + (33.091394341810954) +
                                 (-5.274) * logT - (1474.4332331513838) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.2813 * exp(-T * 0.00970873786407767) +
        0.7187 * exp(-T * 0.000774593338497289) + exp(-4160.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[14]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[15] * ge[14] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[14] - g_RT[15]))) *
                           (refC) * (sc[15]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[14] -= qdot;
    wdot[15] += qdot;
  }

  {
    // reaction 38:  CO + H2 (+M) <=> CH2O (+M)
    const amrex::Real k_f =
      43.0 * exp((1.5) * logT - (40056.2748665018) * invT);
    amrex::Real Corr;
    {
      const amrex::Real lnPred = lntb0 + (32.400917096820216) + (-4.92) * logT -
                                 (2390.2927841191413) * invT;
      const amrex::Real redP = exp(lnPred);
      const amrex::Real F = redP / (1.0 + redP);
      const amrex::Real lnFcent = log(
        0.0679999999999999 * exp(-T * 0.0050761421319797) +
        0.932 * exp(-T * 0.000649350649350649) + exp(-10300.0 * invT));
      const amrex::Real troe_cp = -0.9210340371976184 - 0.67 * lnFcent + lnPred;
      const amrex::Real troe =
        troe_cp / (1.7269388197455344 - 1.27 * lnFcent - 0.14 * troe_cp);
      const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));
      Corr = F * F_troe;
    }
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[11]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[0] * inv_ge[14] * ge[11])
                                    : exp(-(g_RT[0] + g_RT[11] - g_RT[14]))) *
                           (refC) * (sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[11] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 0:  2 O + M <=> O2 + M
    const amrex::Real k_f = 120000.0 * (invT);
    const amrex::Real Corr = mixture + (1.4) * sc[0] + (14.4) * sc[5] + sc[10] +
                             (0.75) * sc[11] + (2.6) * sc[12];
    const amrex::Real qf = Corr * k_f * ((sc[2] * sc[2]));
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[3] * ge[2] * ge[2])
                                    : exp(-(2.000000 * g_RT[2] - g_RT[3]))) *
                           (refC) * (sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= 2.000000 * qdot;
    wdot[3] += qdot;
  }

  {
    // reaction 1:  H + O + M <=> OH + M
    const amrex::Real k_f = 500000.0 * (invT);
    const amrex::Real Corr = tb0;
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[2]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[4] * ge[1] * ge[2])
                                    : exp(-(g_RT[1] + g_RT[2] - g_RT[4]))) *
                           (refC) * (sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 8:  CO + O + M <=> CO2 + M
    const amrex::Real k_f = 602.0 * exp(-(1509.6586004963) * invT);
    const amrex::Real Corr = mixture + sc[0] + (5) * sc[3] + (5) * sc[5] +
                             sc[10] + (0.5) * sc[11] + (2.5) * sc[12];
    const amrex::Real qf = Corr * k_f * (sc[2] * sc[11]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[11] * ge[2] * inv_ge[12])
                                    : exp(-(g_RT[2] + g_RT[11] - g_RT[12]))) *
                           (refC) * (sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[11] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 15:  H + O2 + M <=> HO2 + M
    const amrex::Real k_f = 2800000.0 * exp((-0.86) * logT);
    const amrex::Real Corr = mixture + (-1) * sc[3] + (-1) * sc[5] +
                             (-0.25) * sc[11] + (0.5) * sc[12] + (-1) * sc[16];
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[3]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 16:  H + O2 + O2 <=> HO2 + O2
    const amrex::Real k_f = 300000000.0 * exp((-1.72) * logT);
    const amrex::Real qf = k_f * (sc[1] * (sc[3] * sc[3]));
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[3] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 17:  H + O2 + H2O <=> HO2 + H2O
    const amrex::Real k_f = 9380000.0 * exp((-0.76) * logT);
    const amrex::Real qf = k_f * (sc[1] * sc[3] * sc[5]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[5] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 18:  H + O2 + N2 <=> HO2 + N2
    const amrex::Real k_f = 375000000.0 * exp((-1.72) * logT);
    const amrex::Real qf = k_f * (sc[1] * sc[3] * sc[16]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[6] * sc[16]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 20:  2 H + M <=> H2 + M
    const amrex::Real k_f = 1000000.0 * (invT);
    const amrex::Real Corr =
      mixture + (-1) * sc[0] + (-1) * sc[5] + sc[10] + (-1) * sc[12];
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
    // reaction 21:  2 H + H2 <=> H2 + H2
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
    // reaction 22:  2 H + H2O <=> H2 + H2O
    const amrex::Real k_f = 60000000.0 * exp((-1.25) * logT);
    const amrex::Real qf = k_f * ((sc[1] * sc[1]) * sc[5]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 23:  2 H + CO2 <=> H2 + CO2
    const amrex::Real k_f = 550000000.0 * (invT * invT);
    const amrex::Real qf = k_f * ((sc[1] * sc[1]) * sc[12]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 24:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 22000000000.0 * (invT * invT);
    const amrex::Real Corr =
      mixture + (-0.27) * sc[0] + (2.65) * sc[5] + sc[10];
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[4]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[4] * ge[1] * inv_ge[5])
                                    : exp(-(g_RT[1] + g_RT[4] - g_RT[5]))) *
                           (refC) * (sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 69:  HCO + H2O <=> CO + H + H2O
    const amrex::Real k_f =
      2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc[13]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[13] * inv_ge[11] * inv_ge[1])
                                    : exp(-(-g_RT[1] - g_RT[11] + g_RT[13]))) *
                           (refCinv) * (sc[1] * sc[5] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 70:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real Corr =
      mixture + sc[0] + (-1) * sc[5] + sc[10] + (0.5) * sc[11] + sc[12];
    const amrex::Real qf = Corr * k_f * (sc[13]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[13] * inv_ge[11] * inv_ge[1])
                                    : exp(-(-g_RT[1] - g_RT[11] + g_RT[13]))) *
                           (refCinv) * (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 2:  H2 + O <=> H + OH
    const amrex::Real k_f =
      0.05 * exp((2.67) * logT - (3165.25086570724) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[4] * ge[2] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] + g_RT[2] - g_RT[4]))) *
      (sc[1] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 3:  HO2 + O <=> O2 + OH
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[3] * ge[2])
               : exp(-(g_RT[2] - g_RT[3] - g_RT[4] + g_RT[6]))) *
      (sc[3] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[3] += qdot;
    wdot[4] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 4:  CH2 + O <=> H + HCO
    const amrex::Real k_f = 80000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * inv_ge[1] * ge[2] * ge[7])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT[7] - g_RT[13]))) *
      (sc[1] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[7] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 5:  CH2(S) + O <=> CO + H2
    const amrex::Real k_f = 15000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[11] * ge[2] * ge[8])
               : exp(-(-g_RT[0] + g_RT[2] + g_RT[8] - g_RT[11]))) *
      (sc[0] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[8] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 6:  CH3 + O <=> CH2O + H
    const amrex::Real k_f = 84300000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[9] * inv_ge[1] * inv_ge[14] * ge[2])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT[9] - g_RT[14]))) *
      (sc[1] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[9] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 7:  CH4 + O <=> CH3 + OH
    const amrex::Real k_f =
      1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[10] * ge[2] * inv_ge[9])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[9] + g_RT[10]))) *
      (sc[4] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 9:  HCO + O <=> CO + OH
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[13] * inv_ge[11] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[11] + g_RT[13]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 10:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * inv_ge[1] * ge[2] * inv_ge[12])
               : exp(-(-g_RT[1] + g_RT[2] - g_RT[12] + g_RT[13]))) *
      (sc[1] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[12] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 11:  CH2O + O <=> HCO + OH
    const amrex::Real k_f = 39000000.0 * exp(-(1781.39714858563) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge[13] * ge[14] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[13] + g_RT[14]))) *
      (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[13] += qdot;
    wdot[14] -= qdot;
  }

  {
    // reaction 12:  CH2OH + O <=> CH2O + OH
    const amrex::Real k_f = 10000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[15] * inv_ge[14] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[14] + g_RT[15]))) *
      (sc[4] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[14] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 13:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 2500000.0 * exp(-(24053.893701241) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * ge[11] * inv_ge[12] * inv_ge[2])
               : exp(-(-g_RT[2] + g_RT[3] + g_RT[11] - g_RT[12]))) *
      (sc[2] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[11] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 14:  CH2O + O2 <=> HCO + HO2
    const amrex::Real k_f = 100000000.0 * exp(-(20128.7813399506) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * inv_ge[13] * ge[14])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[13] + g_RT[14]))) *
      (sc[6] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[13] += qdot;
    wdot[14] -= qdot;
  }

  {
    // reaction 19:  H + O2 <=> O + OH
    const amrex::Real k_f = 83000000.0 * exp(-(7252.90313631771) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * ge[1] * inv_ge[2])
               : exp(-(g_RT[1] - g_RT[2] + g_RT[3] - g_RT[4]))) *
      (sc[2] * sc[4]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 25:  H + HO2 <=> H2O + O
    const amrex::Real k_f = 3970000.0 * exp(-(337.660306977672) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[6] * ge[1] * inv_ge[2] * inv_ge[5])
               : exp(-(g_RT[1] - g_RT[2] - g_RT[5] + g_RT[6]))) *
      (sc[2] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += qdot;
    wdot[5] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 26:  H + HO2 <=> H2 + O2
    const amrex::Real k_f = 28000000.0 * exp(-(537.438461776682) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[3] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[3] + g_RT[6]))) *
      (sc[0] * sc[3]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[3] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 27:  H + HO2 <=> 2 OH
    const amrex::Real k_f = 134000000.0 * exp(-(319.544403771716) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[4] * ge[1])
               : exp(-(g_RT[1] - 2.000000 * g_RT[4] + g_RT[6]))) *
      ((sc[4] * sc[4]));
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[4] += 2.000000 * qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 30:  CH4 + H <=> CH3 + H2
    const amrex::Real k_f =
      660.0 * exp((1.62) * logT - (5454.89974312662) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[10] * ge[1] * inv_ge[9])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT[10]))) *
      (sc[0] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 32:  H + HCO <=> CO + H2
    const amrex::Real k_f = 73400000.0;
    const amrex::Real qf = k_f * (sc[1] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[13] * inv_ge[11] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT[13]))) *
      (sc[0] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 34:  CH2O + H <=> H2 + HCO
    const amrex::Real k_f =
      23000.0 * exp((1.05) * logT - (1648.04397220846) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[13] * ge[14] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[13] + g_RT[14]))) *
      (sc[0] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[13] += qdot;
    wdot[14] -= qdot;
  }

  {
    // reaction 35:  CH2OH + H <=> CH2O + H2
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[15] * inv_ge[14] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[14] + g_RT[15]))) *
      (sc[0] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[14] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 36:  CH2OH + H <=> CH3 + OH
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[15] * ge[1] * inv_ge[9])
               : exp(-(g_RT[1] - g_RT[4] - g_RT[9] + g_RT[15]))) *
      (sc[4] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[4] += qdot;
    wdot[9] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 37:  CH2OH + H <=> CH2(S) + H2O
    const amrex::Real k_f = 6000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[15] * ge[1] * inv_ge[8] * inv_ge[5])
               : exp(-(g_RT[1] - g_RT[5] - g_RT[8] + g_RT[15]))) *
      (sc[5] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] += qdot;
    wdot[8] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 39:  H2 + OH <=> H + H2O
    const amrex::Real k_f =
      216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * ge[4] * inv_ge[1] * inv_ge[5])
               : exp(-(g_RT[0] - g_RT[1] + g_RT[4] - g_RT[5]))) *
      (sc[1] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 40:  2 OH <=> H2O + O
    const amrex::Real k_f =
      0.0357 * exp((2.4) * logT - (-1061.7932156824) * invT);
    const amrex::Real qf = k_f * ((sc[4] * sc[4]));
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[4] * inv_ge[2] * inv_ge[5])
               : exp(-(-g_RT[2] + 2.000000 * g_RT[4] - g_RT[5]))) *
      (sc[2] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[4] -= 2.000000 * qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 41:  HO2 + OH <=> H2O + O2
    const amrex::Real k_f = 29000000.0 * exp(-(-251.609766749383) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[6]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[3] * ge[6] * inv_ge[5])
               : exp(-(-g_RT[3] + g_RT[4] - g_RT[5] + g_RT[6]))) *
      (sc[3] * sc[5]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[6] -= qdot;
  }

  {
    // reaction 42:  CH2 + OH <=> CH2O + H
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[14] * inv_ge[1] * ge[7])
               : exp(-(-g_RT[1] + g_RT[4] + g_RT[7] - g_RT[14]))) *
      (sc[1] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[7] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 43:  CH2(S) + OH <=> CH2O + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[14] * inv_ge[1] * ge[8])
               : exp(-(-g_RT[1] + g_RT[4] + g_RT[8] - g_RT[14]))) *
      (sc[1] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[8] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 44:  CH3 + OH <=> CH2 + H2O
    const amrex::Real k_f =
      56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[9] * inv_ge[7] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[7] + g_RT[9]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] += qdot;
    wdot[9] -= qdot;
  }

  {
    // reaction 45:  CH3 + OH <=> CH2(S) + H2O
    const amrex::Real k_f = 25010000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[9] * inv_ge[8] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[8] + g_RT[9]))) *
      (sc[5] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[8] += qdot;
    wdot[9] -= qdot;
  }

  {
    // reaction 46:  CH4 + OH <=> CH3 + H2O
    const amrex::Real k_f =
      100.0 * exp((1.6) * logT - (1570.04494451615) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[9] * inv_ge[5] * ge[10])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[9] + g_RT[10]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[9] += qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 47:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      47.6 * exp((1.228) * logT - (35.2253673449136) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[11] * inv_ge[12] * inv_ge[1])
               : exp(-(-g_RT[1] + g_RT[4] + g_RT[11] - g_RT[12]))) *
      (sc[1] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[11] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 48:  HCO + OH <=> CO + H2O
    const amrex::Real k_f = 50000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[13] * inv_ge[11] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[11] + g_RT[13]))) *
      (sc[5] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 49:  CH2O + OH <=> H2O + HCO
    const amrex::Real k_f =
      3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[13] * ge[14] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[13] + g_RT[14]))) *
      (sc[5] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[13] += qdot;
    wdot[14] -= qdot;
  }

  {
    // reaction 50:  CH2OH + OH <=> CH2O + H2O
    const amrex::Real k_f = 5000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[15] * inv_ge[14] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[14] + g_RT[15]))) *
      (sc[5] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[14] += qdot;
    wdot[15] -= qdot;
  }

  {
    // reaction 51:  CH2 + HO2 <=> CH2O + OH
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[14] * ge[7])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[14]))) *
      (sc[4] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[7] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 52:  CH3 + HO2 <=> CH4 + O2
    const amrex::Real k_f = 1000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * ge[9] * inv_ge[10])
               : exp(-(-g_RT[3] + g_RT[6] + g_RT[9] - g_RT[10]))) *
      (sc[3] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[6] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 53:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f = 150000000.0 * exp(-(11875.9809905709) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * ge[11] * inv_ge[12])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[11] - g_RT[12]))) *
      (sc[4] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[11] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 54:  CH2 + O2 <=> HCO + OH
    const amrex::Real k_f = 13200000.0 * exp(-(754.829300248149) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[13] * ge[7])
               : exp(-(g_RT[3] - g_RT[4] + g_RT[7] - g_RT[13]))) *
      (sc[4] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[7] -= qdot;
    wdot[13] += qdot;
  }

  {
    // reaction 55:  CH2 + H2 <=> CH3 + H
    const amrex::Real k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[9] * ge[7] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] + g_RT[7] - g_RT[9]))) *
      (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[7] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 56:  CH2 + CH4 <=> 2 CH3
    const amrex::Real k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[9] * inv_ge[9] * ge[7] * ge[10])
               : exp(-(g_RT[7] - 2.000000 * g_RT[9] + g_RT[10]))) *
      ((sc[9] * sc[9]));
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[9] += 2.000000 * qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 57:  CH2(S) + N2 <=> CH2 + N2
    const amrex::Real k_f = 15000000.0 * exp(-(301.93172009926) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc[16]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8]))) *
      (sc[7] * sc[16]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[8] -= qdot;
    wdot[16] -= qdot;
    wdot[16] += qdot;
  }

  {
    // reaction 58:  CH2(S) + O2 <=> CO + H + OH
    const amrex::Real k_f = 28000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[11] * inv_ge[1] * ge[8])
               : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] + g_RT[8] - g_RT[11]))) *
      (refCinv) * (sc[1] * sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[8] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 59:  CH2(S) + O2 <=> CO + H2O
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[11] * inv_ge[5] * ge[8])
               : exp(-(g_RT[3] - g_RT[5] + g_RT[8] - g_RT[11]))) *
      (sc[5] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[5] += qdot;
    wdot[8] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 60:  CH2(S) + H2 <=> CH3 + H
    const amrex::Real k_f = 70000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[9] * ge[8] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] + g_RT[8] - g_RT[9]))) *
      (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[8] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 61:  CH2(S) + H2O <=> CH2 + H2O
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc[8]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[5] += qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 62:  CH2(S) + CH4 <=> 2 CH3
    const amrex::Real k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc[10]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[9] * inv_ge[9] * ge[8] * ge[10])
               : exp(-(g_RT[8] - 2.000000 * g_RT[9] + g_RT[10]))) *
      ((sc[9] * sc[9]));
    const amrex::Real qdot = qf - qr;
    wdot[8] -= qdot;
    wdot[9] += 2.000000 * qdot;
    wdot[10] -= qdot;
  }

  {
    // reaction 63:  CH2(S) + CO <=> CH2 + CO
    const amrex::Real k_f = 9000000.0;
    const amrex::Real qf = k_f * (sc[8] * sc[11]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8]))) *
      (sc[7] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[8] -= qdot;
    wdot[11] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 64:  CH2(S) + CO2 <=> CH2 + CO2
    const amrex::Real k_f = 7000000.0;
    const amrex::Real qf = k_f * (sc[8] * sc[12]);
    const amrex::Real qr =
      k_f * (kc_fast ? (inv_ge[7] * ge[8]) : exp(-(-g_RT[7] + g_RT[8]))) *
      (sc[7] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[7] += qdot;
    wdot[8] -= qdot;
    wdot[12] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 65:  CH2(S) + CO2 <=> CH2O + CO
    const amrex::Real k_f = 14000000.0;
    const amrex::Real qf = k_f * (sc[8] * sc[12]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[11] * ge[12] * ge[8] * inv_ge[14])
               : exp(-(g_RT[8] - g_RT[11] + g_RT[12] - g_RT[14]))) *
      (sc[11] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[8] -= qdot;
    wdot[11] += qdot;
    wdot[12] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 66:  CH3 + O2 <=> CH2O + OH
    const amrex::Real k_f = 36000.0 * exp(-(4498.78262947897) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * ge[9] * inv_ge[14])
               : exp(-(g_RT[3] - g_RT[4] + g_RT[9] - g_RT[14]))) *
      (sc[4] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[9] -= qdot;
    wdot[14] += qdot;
  }

  {
    // reaction 67:  CH3 + HCO <=> CH4 + CO
    const amrex::Real k_f = 26480000.0;
    const amrex::Real qf = k_f * (sc[9] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[13] * inv_ge[10] * ge[9] * inv_ge[11])
               : exp(-(g_RT[9] - g_RT[10] - g_RT[11] + g_RT[13]))) *
      (sc[10] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[9] -= qdot;
    wdot[10] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 68:  CH2O + CH3 <=> CH4 + HCO
    const amrex::Real k_f =
      0.00332 * exp((2.81) * logT - (2948.86646630277) * invT);
    const amrex::Real qf = k_f * (sc[9] * sc[14]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[13] * ge[9] * ge[14] * inv_ge[10])
               : exp(-(g_RT[9] - g_RT[10] - g_RT[13] + g_RT[14]))) *
      (sc[10] * sc[13]);
    const amrex::Real qdot = qf - qr;
    wdot[9] -= qdot;
    wdot[10] += qdot;
    wdot[13] += qdot;
    wdot[14] -= qdot;
  }

  {
    // reaction 71:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f = 7600000.0 * exp(-(201.287813399506) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[13]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge[13] * inv_ge[11])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[11] + g_RT[13]))) *
      (sc[6] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[11] += qdot;
    wdot[13] -= qdot;
  }

  {
    // reaction 72:  CH2OH + O2 <=> CH2O + HO2
    const amrex::Real k_f = 18000000.0 * exp(-(452.897580148889) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[15]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge[15] * inv_ge[14])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[14] + g_RT[15]))) *
      (sc[6] * sc[14]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[14] += qdot;
    wdot[15] -= qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 17; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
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
  amrex::Real c[17]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 17; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 17; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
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
  amrex::Real c[17]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 17; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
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
  amrex::Real c[17]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 17; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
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
  amrex::Real c[17];  // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.4026999999999999e+01;  // CH2
  XW += x[8] * 1.4026999999999999e+01;  // CH2(S)
  XW += x[9] * 1.5035000000000000e+01;  // CH3
  XW += x[10] * 1.6042999999999999e+01; // CH4
  XW += x[11] * 2.8009999999999998e+01; // CO
  XW += x[12] * 4.4009000000000000e+01; // CO2
  XW += x[13] * 2.9018000000000001e+01; // HCO
  XW += x[14] * 3.0026000000000000e+01; // CH2O
  XW += x[15] * 3.1033999999999999e+01; // CH2OH
  XW += x[16] * 2.8013999999999999e+01; // N2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 17; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 17; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0;  // H2
  kcharge[1] = 0;  // H
  kcharge[2] = 0;  // O
  kcharge[3] = 0;  // O2
  kcharge[4] = 0;  // OH
  kcharge[5] = 0;  // H2O
  kcharge[6] = 0;  // HO2
  kcharge[7] = 0;  // CH2
  kcharge[8] = 0;  // CH2(S)
  kcharge[9] = 0;  // CH3
  kcharge[10] = 0; // CH4
  kcharge[11] = 0; // CO
  kcharge[12] = 0; // CO2
  kcharge[13] = 0; // HCO
  kcharge[14] = 0; // CH2O
  kcharge[15] = 0; // CH2OH
  kcharge[16] = 0; // N2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[17];
  CKCHRG(kchrg);

  for (int id = 0; id < 17; ++id) {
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
  constexpr int n_entries = jacobian_entry<Precond, Csr>(324, 306, 293);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[17];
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
  for (int k = 0; k < 17; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[17];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[17] = {}, inv_ge[17] = {};
  if (kc_fast) {
    for (int i = 0; i < 17; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[17];
  speciesEnthalpy(h_RT, T);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + sc[0] + (5) * sc[5] + sc[10] + (0.5) * sc[11] + sc[12];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[17];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 28: CH2 + H (+M) <=> CH3 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1] * sc[7];
  k_f = 25000000000.0 * exp(-0.8 * logT);
  dlnkfdT = -0.8 * invT;
  // pressure-fall-off
  lnPr =
    lntb0 + (11.759785542901755) + (-2.34) * logT - (618.9600262034819) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3.14 * invT + (618.960026203482) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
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
  // reverse
  phi_r = sc[9];
  Kc = refCinv * (kc_fast ? (ge[9] * inv_ge[1] * inv_ge[7])
                          : exp(g_RT[1] + g_RT[7] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[7]) + (h_RT[9]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q; // H
  wdot[7] -= q; // CH2
  wdot[9] += q; // CH3
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[7];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(25, 127, 127)] -= dqdci; // dwdot[CH2]/d[H]
    J[jacobian_entry<Precond, Csr>(27, 160, 160)] += dqdci; // dwdot[CH3]/d[H]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(127, 25, 25)] -= dqdci; // dwdot[H]/d[CH2]
    J[jacobian_entry<Precond, Csr>(133, 133, 133)] -=
      dqdci; // dwdot[CH2]/d[CH2]
    J[jacobian_entry<Precond, Csr>(135, 166, 166)] +=
      dqdci; // dwdot[CH3]/d[CH2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(163, 27, 27)] -= dqdci; // dwdot[H]/d[CH3]
    J[jacobian_entry<Precond, Csr>(169, 135, 135)] -=
      dqdci; // dwdot[CH2]/d[CH3]
    J[jacobian_entry<Precond, Csr>(171, 168, 168)] +=
      dqdci; // dwdot[CH3]/d[CH3]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;   // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(7, 126, 126)] -= dqdci; // dwdot[CH2]/d[H2]
    J[jacobian_entry<Precond, Csr>(9, 160, 160)] += dqdci; // dwdot[CH3]/d[H2]
    dqdci = +k_f * sc[7];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(25, 127, 127)] -= dqdci; // dwdot[CH2]/d[H]
    J[jacobian_entry<Precond, Csr>(27, 161, 161)] += dqdci; // dwdot[CH3]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(97, 131, 131)] -= dqdci; // dwdot[CH2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(99, 165, 165)] += dqdci; // dwdot[CH3]/d[H2O]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(127, 25, 25)] -= dqdci; // dwdot[H]/d[CH2]
    J[jacobian_entry<Precond, Csr>(133, 133, 133)] -=
      dqdci; // dwdot[CH2]/d[CH2]
    J[jacobian_entry<Precond, Csr>(135, 167, 167)] +=
      dqdci; // dwdot[CH3]/d[CH2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(163, 27, 27)] -= dqdci; // dwdot[H]/d[CH3]
    J[jacobian_entry<Precond, Csr>(169, 135, 135)] -=
      dqdci; // dwdot[CH2]/d[CH3]
    J[jacobian_entry<Precond, Csr>(171, 169, 169)] +=
      dqdci; // dwdot[CH3]/d[CH3]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(187, 136, 136)] -=
      dqdci; // dwdot[CH2]/d[CH4]
    J[jacobian_entry<Precond, Csr>(189, 170, 170)] +=
      dqdci; // dwdot[CH3]/d[CH4]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(205, 137, 137)] -= dqdci; // dwdot[CH2]/d[CO]
    J[jacobian_entry<Precond, Csr>(207, 171, 171)] += dqdci; // dwdot[CH3]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(223, 138, 138)] -=
      dqdci; // dwdot[CH2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(225, 172, 172)] +=
      dqdci; // dwdot[CH3]/d[CO2]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = dcdc_fac + k_f * sc[7];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = 6 * dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac + k_f * sc[1];
    dqdc[8] = dcdc_fac;
    dqdc[9] = dcdc_fac - k_r;
    dqdc[10] = 2 * dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = 2 * dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 7, 126 + k, 126 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 9, 160 + k, 160 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT; // dwdot[CH3]/dT

  // reaction 29: CH3 + H (+M) <=> CH4 (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1] * sc[9];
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
  phi_r = sc[10];
  Kc = refCinv * (kc_fast ? (inv_ge[9] * ge[10] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[9]) + (h_RT[10]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q;  // H
  wdot[9] -= q;  // CH3
  wdot[10] += q; // CH4
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[9];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(27, 160, 160)] -= dqdci; // dwdot[CH3]/d[H]
    J[jacobian_entry<Precond, Csr>(28, 176, 176)] += dqdci; // dwdot[CH4]/d[H]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(163, 27, 27)] -= dqdci; // dwdot[H]/d[CH3]
    J[jacobian_entry<Precond, Csr>(171, 168, 168)] -=
      dqdci; // dwdot[CH3]/d[CH3]
    J[jacobian_entry<Precond, Csr>(172, 184, 184)] +=
      dqdci; // dwdot[CH4]/d[CH3]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(189, 169, 169)] -=
      dqdci; // dwdot[CH3]/d[CH4]
    J[jacobian_entry<Precond, Csr>(190, 185, 185)] +=
      dqdci; // dwdot[CH4]/d[CH4]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(9, 160, 160)] -= dqdci;  // dwdot[CH3]/d[H2]
    J[jacobian_entry<Precond, Csr>(10, 178, 178)] += dqdci; // dwdot[CH4]/d[H2]
    dqdci = +k_f * sc[9];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(27, 161, 161)] -= dqdci; // dwdot[CH3]/d[H]
    J[jacobian_entry<Precond, Csr>(28, 179, 179)] += dqdci; // dwdot[CH4]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(99, 165, 165)] -= dqdci; // dwdot[CH3]/d[H2O]
    J[jacobian_entry<Precond, Csr>(100, 183, 183)] +=
      dqdci; // dwdot[CH4]/d[H2O]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(163, 27, 27)] -= dqdci; // dwdot[H]/d[CH3]
    J[jacobian_entry<Precond, Csr>(171, 169, 169)] -=
      dqdci; // dwdot[CH3]/d[CH3]
    J[jacobian_entry<Precond, Csr>(172, 187, 187)] +=
      dqdci; // dwdot[CH4]/d[CH3]
    dqdci = dcdc_fac - k_r;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(189, 170, 170)] -=
      dqdci; // dwdot[CH3]/d[CH4]
    J[jacobian_entry<Precond, Csr>(190, 188, 188)] +=
      dqdci; // dwdot[CH4]/d[CH4]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(207, 171, 171)] -= dqdci; // dwdot[CH3]/d[CO]
    J[jacobian_entry<Precond, Csr>(208, 189, 189)] += dqdci; // dwdot[CH4]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(225, 172, 172)] -=
      dqdci; // dwdot[CH3]/d[CO2]
    J[jacobian_entry<Precond, Csr>(226, 190, 190)] +=
      dqdci; // dwdot[CH4]/d[CO2]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = dcdc_fac + k_f * sc[9];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = 6 * dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = dcdc_fac + k_f * sc[1];
    dqdc[10] = 2 * dcdc_fac - k_r;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = 2 * dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 9, 160 + k, 160 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 10, 178 + k, 178 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] += dqdT; // dwdot[CH4]/dT

  // reaction 31: H + HCO (+M) <=> CH2O (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1] * sc[13];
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
  Kc = refCinv * (kc_fast ? (inv_ge[13] * ge[14] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[13] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[13]) + (h_RT[14]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q;  // H
  wdot[13] -= q; // HCO
  wdot[14] += q; // CH2O
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[13];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(31, 227, 227)] -= dqdci; // dwdot[HCO]/d[H]
    J[jacobian_entry<Precond, Csr>(32, 245, 245)] += dqdci; // dwdot[CH2O]/d[H]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(235, 31, 31)] -= dqdci; // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(247, 239, 239)] -=
      dqdci; // dwdot[HCO]/d[HCO]
    J[jacobian_entry<Precond, Csr>(248, 257, 257)] +=
      dqdci; // dwdot[CH2O]/d[HCO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(253, 32, 32)] -= dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(265, 240, 240)] -=
      dqdci; // dwdot[HCO]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(266, 258, 258)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(13, 232, 232)] -= dqdci; // dwdot[HCO]/d[H2]
    J[jacobian_entry<Precond, Csr>(14, 250, 250)] += dqdci; // dwdot[CH2O]/d[H2]
    dqdci = +k_f * sc[13];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(31, 233, 233)] -= dqdci; // dwdot[HCO]/d[H]
    J[jacobian_entry<Precond, Csr>(32, 251, 251)] += dqdci; // dwdot[CH2O]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(103, 237, 237)] -=
      dqdci; // dwdot[HCO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(104, 255, 255)] +=
      dqdci; // dwdot[CH2O]/d[H2O]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(193, 242, 242)] -=
      dqdci; // dwdot[HCO]/d[CH4]
    J[jacobian_entry<Precond, Csr>(194, 260, 260)] +=
      dqdci; // dwdot[CH2O]/d[CH4]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(211, 243, 243)] -= dqdci; // dwdot[HCO]/d[CO]
    J[jacobian_entry<Precond, Csr>(212, 261, 261)] +=
      dqdci; // dwdot[CH2O]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(229, 244, 244)] -=
      dqdci; // dwdot[HCO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(230, 262, 262)] +=
      dqdci; // dwdot[CH2O]/d[CO2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(235, 31, 31)] -= dqdci; // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(247, 245, 245)] -=
      dqdci; // dwdot[HCO]/d[HCO]
    J[jacobian_entry<Precond, Csr>(248, 263, 263)] +=
      dqdci; // dwdot[CH2O]/d[HCO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(253, 32, 32)] -= dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(265, 246, 246)] -=
      dqdci; // dwdot[HCO]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(266, 264, 264)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = dcdc_fac + k_f * sc[13];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = 6 * dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = 2 * dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = 2 * dcdc_fac;
    dqdc[13] = dcdc_fac + k_f * sc[1];
    dqdc[14] = dcdc_fac - k_r;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 13, 232 + k, 232 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 14, 250 + k, 250 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT; // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 33: CH2O + H (+M) <=> CH2OH (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1] * sc[14];
  k_f = 540000.0 * exp(0.454 * logT - (1811.59032059556) * invT);
  dlnkfdT = 0.454 * invT + (1811.59032059556) * invT2;
  // pressure-fall-off
  lnPr = lntb0 + (33.091394341810954) + (-5.274) * logT -
         (1474.4332331513838) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -4.82 * invT + (3286.02355374694) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.7187) * exp(-T / 103.0);
  Fcent2 = 0.7187 * exp(-T / 1291.0);
  Fcent3 = exp(-4160.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT =
    1.0 / Fcent * (-Fcent1 / 103.0 - Fcent2 / 1291.0 + Fcent3 * 4160.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[15];
  Kc = refCinv * (kc_fast ? (ge[15] * inv_ge[14] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[14] - g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[14]) + (h_RT[15]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[1] -= q;  // H
  wdot[14] -= q; // CH2O
  wdot[15] += q; // CH2OH
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[14];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(32, 245, 245)] -= dqdci; // dwdot[CH2O]/d[H]
    J[jacobian_entry<Precond, Csr>(33, 262, 262)] += dqdci; // dwdot[CH2OH]/d[H]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(253, 32, 32)] -= dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(266, 258, 258)] -=
      dqdci; // dwdot[CH2O]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(267, 270, 270)] +=
      dqdci; // dwdot[CH2OH]/d[CH2O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(271, 33, 33)] -= dqdci; // dwdot[H]/d[CH2OH]
    J[jacobian_entry<Precond, Csr>(284, 259, 259)] -=
      dqdci; // dwdot[CH2O]/d[CH2OH]
    J[jacobian_entry<Precond, Csr>(285, 271, 271)] +=
      dqdci; // dwdot[CH2OH]/d[CH2OH]
  } else if (consP == 1) {
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(14, 250, 250)] -= dqdci; // dwdot[CH2O]/d[H2]
    J[jacobian_entry<Precond, Csr>(15, 268, 268)] +=
      dqdci; // dwdot[CH2OH]/d[H2]
    dqdci = +k_f * sc[14];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(32, 251, 251)] -= dqdci; // dwdot[CH2O]/d[H]
    J[jacobian_entry<Precond, Csr>(33, 269, 269)] += dqdci; // dwdot[CH2OH]/d[H]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(104, 255, 255)] -=
      dqdci; // dwdot[CH2O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(105, 273, 273)] +=
      dqdci; // dwdot[CH2OH]/d[H2O]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(194, 260, 260)] -=
      dqdci; // dwdot[CH2O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(195, 278, 278)] +=
      dqdci; // dwdot[CH2OH]/d[CH4]
    dqdci = 0.5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(212, 261, 261)] -=
      dqdci; // dwdot[CH2O]/d[CO]
    J[jacobian_entry<Precond, Csr>(213, 279, 279)] +=
      dqdci; // dwdot[CH2OH]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(230, 262, 262)] -=
      dqdci; // dwdot[CH2O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(231, 280, 280)] +=
      dqdci; // dwdot[CH2OH]/d[CO2]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(253, 32, 32)] -= dqdci; // dwdot[H]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(266, 264, 264)] -=
      dqdci; // dwdot[CH2O]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(267, 282, 282)] +=
      dqdci; // dwdot[CH2OH]/d[CH2O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(271, 33, 33)] -= dqdci; // dwdot[H]/d[CH2OH]
    J[jacobian_entry<Precond, Csr>(284, 265, 265)] -=
      dqdci; // dwdot[CH2O]/d[CH2OH]
    J[jacobian_entry<Precond, Csr>(285, 283, 283)] +=
      dqdci; // dwdot[CH2OH]/d[CH2OH]
  } else {
    dqdc[0] = 2 * dcdc_fac;
    dqdc[1] = dcdc_fac + k_f * sc[14];
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = 6 * dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = 2 * dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac;
    dqdc[12] = 2 * dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac + k_f * sc[1];
    dqdc[15] = dcdc_fac - k_r;
    dqdc[16] = dcdc_fac;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 14, 250 + k, 250 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 15, 268 + k, 268 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] -= dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] += dqdT; // dwdot[CH2OH]/dT

  // reaction 38: CO + H2 (+M) <=> CH2O (+M)
  // a third-body and pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[0] * sc[11];
  k_f = 43.0 * exp(1.5 * logT - (40056.2748665018) * invT);
  dlnkfdT = 1.5 * invT + (40056.2748665018) * invT2;
  // pressure-fall-off
  lnPr =
    lntb0 + (32.400917096820216) + (-4.92) * logT - (2390.2927841191413) * invT;
  Pr = exp(lnPr);
  fPr = Pr / (1.0 + Pr);
  dlnk0dT = -3.42 * invT + (42446.5676506209) * invT2;
  dlnPrdT = dlnk0dT - dlnkfdT;
  dlnfPrdT = dlnPrdT / (1.0 + Pr);
  // Troe form
  Fcent1 = (1. - 0.932) * exp(-T / 197.0);
  Fcent2 = 0.932 * exp(-T / 1540.0);
  Fcent3 = exp(-10300.0 * invT);
  Fcent = Fcent1 + Fcent2 + Fcent3;
  lnFcent = log(Fcent);
  troe_c = -0.9210340371976184 - .67 * lnFcent;
  troe_n = 1.7269388197455344 - 1.27 * lnFcent;
  troePr_den = 1.0 / (troe_n - .14 * (troe_c + lnPr));
  troePr = (troe_c + lnPr) * troePr_den;
  troe = 1.0 / (1.0 + troePr * troePr);
  F = exp(lnFcent * troe);
  dlnFcentdT = 1.0 / Fcent *
               (-Fcent1 / 197.0 - Fcent2 / 1540.0 + Fcent3 * 10300.0 * invT2);
  dlnFdcn_fac = 2.0 * lnFcent * troe * troe * troePr * troePr_den;
  dlnFdc = -troe_n * dlnFdcn_fac * troePr_den;
  dlnFdn = dlnFdcn_fac * troePr;
  dlnFdlnPr = dlnFdc;
  dlnFdT =
    dlnFcentdT * (troe - 0.67 * dlnFdc - 1.27 * dlnFdn) + dlnFdlnPr * dlnPrdT;
  // reverse
  phi_r = sc[14];
  Kc = refCinv * (kc_fast ? (inv_ge[0] * ge[14] * inv_ge[11])
                          : exp(g_RT[0] + g_RT[11] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[11]) + (h_RT[14]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  Corr = fPr * F;
  q = Corr * q_nocor;
  dlnCorrdT = dlnfPrdT + dlnFdT;
  dqdT = Corr * (dlnkfdT * k_f * phi_f - dkrdT * phi_r) + dlnCorrdT * q;
  // update wdot
  wdot[0] -= q;  // H2
  wdot[11] -= q; // CO
  wdot[14] += q; // CH2O
  // for convenience
  k_f *= Corr;
  k_r *= Corr;
  dcdc_fac = q / alpha * (1.0 / (Pr + 1.0) + dlnFdlnPr);
  if constexpr (Precond) {
    dqdci = +k_f * sc[11];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H2]/d[H2]
    J[jacobian_entry<Precond, Csr>(11, 190, 190)] -= dqdci; // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(14, 244, 244)] += dqdci; // dwdot[CH2O]/d[H2]
    dqdci = +k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(198, 11, 11)] -= dqdci;   // dwdot[H2]/d[CO]
    J[jacobian_entry<Precond, Csr>(209, 201, 201)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(212, 255, 255)] +=
      dqdci; // dwdot[CH2O]/d[CO]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(252, 14, 14)] -= dqdci; // dwdot[H2]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(263, 204, 204)] -=
      dqdci; // dwdot[CO]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(266, 258, 258)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
  } else if (consP == 1) {
    dqdci = dcdc_fac + k_f * sc[11];
    J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;      // dwdot[H2]/d[H2]
    J[jacobian_entry<Precond, Csr>(11, 196, 196)] -= dqdci; // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(14, 250, 250)] += dqdci; // dwdot[CH2O]/d[H2]
    dqdci = 5 * dcdc_fac;
    J[jacobian_entry<Precond, Csr>(90, 5, 5)] -= dqdci;      // dwdot[H2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(101, 201, 201)] -= dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(104, 255, 255)] +=
      dqdci; // dwdot[CH2O]/d[H2O]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(180, 10, 10)] -= dqdci;   // dwdot[H2]/d[CH4]
    J[jacobian_entry<Precond, Csr>(191, 206, 206)] -= dqdci; // dwdot[CO]/d[CH4]
    J[jacobian_entry<Precond, Csr>(194, 260, 260)] +=
      dqdci; // dwdot[CH2O]/d[CH4]
    dqdci = 0.5 * dcdc_fac + k_f * sc[0];
    J[jacobian_entry<Precond, Csr>(198, 11, 11)] -= dqdci;   // dwdot[H2]/d[CO]
    J[jacobian_entry<Precond, Csr>(209, 207, 207)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(212, 261, 261)] +=
      dqdci; // dwdot[CH2O]/d[CO]
    dqdci = dcdc_fac;
    J[jacobian_entry<Precond, Csr>(216, 12, 12)] -= dqdci;   // dwdot[H2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(227, 208, 208)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(230, 262, 262)] +=
      dqdci; // dwdot[CH2O]/d[CO2]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(252, 14, 14)] -= dqdci; // dwdot[H2]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(263, 210, 210)] -=
      dqdci; // dwdot[CO]/d[CH2O]
    J[jacobian_entry<Precond, Csr>(266, 264, 264)] +=
      dqdci; // dwdot[CH2O]/d[CH2O]
  } else {
    dqdc[0] = 2 * dcdc_fac + k_f * sc[11];
    dqdc[1] = dcdc_fac;
    dqdc[2] = dcdc_fac;
    dqdc[3] = dcdc_fac;
    dqdc[4] = dcdc_fac;
    dqdc[5] = 6 * dcdc_fac;
    dqdc[6] = dcdc_fac;
    dqdc[7] = dcdc_fac;
    dqdc[8] = dcdc_fac;
    dqdc[9] = dcdc_fac;
    dqdc[10] = 2 * dcdc_fac;
    dqdc[11] = 1.5 * dcdc_fac + k_f * sc[0];
    dqdc[12] = 2 * dcdc_fac;
    dqdc[13] = dcdc_fac;
    dqdc[14] = dcdc_fac - k_r;
    dqdc[15] = dcdc_fac;
    dqdc[16] = dcdc_fac;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 0, 0 + k, 0 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 11, 196 + k, 196 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 14, 250 + k, 250 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] -= dqdT;   // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] -= dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 0: 2 O + M <=> O2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (1.4) * sc[0] + (14.4) * sc[5] + sc[10] + (0.75) * sc[11] +
          (2.6) * sc[12];
  // forward
  phi_f = (sc[2] * sc[2]);
  k_f = 120000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[3];
  Kc = refCinv * (kc_fast ? (ge[3] * inv_ge[2] * inv_ge[2])
                          : exp(2.000000 * g_RT[2] - g_RT[3]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[2]) + (h_RT[3]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= 2 * q; // O
  wdot[3] += q;     // O2
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = 1.4 * q_nocor;
    J[jacobian_entry<Precond, Csr>(2, 36, 36)] += -2 * dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(3, 54, 54)] += dqdci;      // dwdot[O2]/d[H2]
    dqdci = +k_f * 2.000000 * sc[2];
    J[jacobian_entry<Precond, Csr>(38, 38, 38)] += -2 * dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(39, 56, 56)] += dqdci;      // dwdot[O2]/d[O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(56, 39, 39)] += -2 * dqdci; // dwdot[O]/d[O2]
    J[jacobian_entry<Precond, Csr>(57, 57, 57)] += dqdci; // dwdot[O2]/d[O2]
    dqdci = 14.4 * q_nocor;
    J[jacobian_entry<Precond, Csr>(92, 41, 41)] +=
      -2 * dqdci;                                         // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(93, 59, 59)] += dqdci; // dwdot[O2]/d[H2O]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(182, 46, 46)] +=
      -2 * dqdci;                                          // dwdot[O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(183, 64, 64)] += dqdci; // dwdot[O2]/d[CH4]
    dqdci = 0.75 * q_nocor;
    J[jacobian_entry<Precond, Csr>(200, 47, 47)] +=
      -2 * dqdci;                                          // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(201, 65, 65)] += dqdci; // dwdot[O2]/d[CO]
    dqdci = 2.6 * q_nocor;
    J[jacobian_entry<Precond, Csr>(218, 48, 48)] +=
      -2 * dqdci;                                          // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(219, 66, 66)] += dqdci; // dwdot[O2]/d[CO2]
  } else {
    dqdc[0] = 2.4 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor + k_f * 2.000000 * sc[2];
    dqdc[3] = q_nocor - k_r;
    dqdc[4] = q_nocor;
    dqdc[5] = 15.4 * q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 2 * q_nocor;
    dqdc[11] = 1.75 * q_nocor;
    dqdc[12] = 3.6 * q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 2, 36 + k, 36 + k)] +=
        -2 * dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 3, 54 + k, 54 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] += -2 * dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] += dqdT;      // dwdot[O2]/dT

  // reaction 1: H + O + M <=> OH + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = tb0;
  // forward
  phi_f = sc[1] * sc[2];
  k_f = 500000.0 * (invT);
  dlnkfdT = -1 * invT;
  // reverse
  phi_r = sc[4];
  Kc = refCinv * (kc_fast ? (ge[4] * inv_ge[1] * inv_ge[2])
                          : exp(g_RT[1] + g_RT[2] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[2]) + (h_RT[4]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[2] -= q; // O
  wdot[4] += q; // OH
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(2, 36, 36)] -= dqdci; // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(4, 72, 72)] += dqdci; // dwdot[OH]/d[H2]
    dqdci = +k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci; // dwdot[O]/d[H]
    J[jacobian_entry<Precond, Csr>(22, 73, 73)] += dqdci; // dwdot[OH]/d[H]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(37, 20, 20)] -= dqdci; // dwdot[H]/d[O]
    J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci; // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci; // dwdot[OH]/d[O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(73, 22, 22)] -= dqdci; // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci; // dwdot[O]/d[OH]
    J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci; // dwdot[OH]/d[OH]
    dqdci = 5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(92, 41, 41)] -= dqdci; // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(94, 77, 77)] += dqdci; // dwdot[OH]/d[H2O]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(182, 46, 46)] -= dqdci; // dwdot[O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(184, 82, 82)] += dqdci; // dwdot[OH]/d[CH4]
    dqdci = 0.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci; // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(200, 47, 47)] -= dqdci; // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(202, 83, 83)] += dqdci; // dwdot[OH]/d[CO]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(218, 48, 48)] -= dqdci; // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(220, 84, 84)] += dqdci; // dwdot[OH]/d[CO2]
  } else {
    dqdc[0] = 2 * q_nocor;
    dqdc[1] = q_nocor + k_f * sc[2];
    dqdc[2] = q_nocor + k_f * sc[1];
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor - k_r;
    dqdc[5] = 6 * q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 2 * q_nocor;
    dqdc[11] = 1.5 * q_nocor;
    dqdc[12] = 2 * q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 2, 36 + k, 36 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 4, 72 + k, 72 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT; // dwdot[OH]/dT

  // reaction 8: CO + O + M <=> CO2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[0] + (5) * sc[3] + (5) * sc[5] + sc[10] +
          (0.5) * sc[11] + (2.5) * sc[12];
  // forward
  phi_f = sc[2] * sc[11];
  k_f = 602.0 * exp(-(1509.6586004963) * invT);
  dlnkfdT = (1509.6586004963) * invT2;
  // reverse
  phi_r = sc[12];
  Kc = refCinv * (kc_fast ? (inv_ge[11] * inv_ge[2] * ge[12])
                          : exp(g_RT[2] + g_RT[11] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[11]) + (h_RT[12]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[11] -= q; // CO
  wdot[12] += q; // CO2
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(2, 36, 36)] -= dqdci;    // dwdot[O]/d[H2]
    J[jacobian_entry<Precond, Csr>(11, 196, 196)] -= dqdci; // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(12, 214, 214)] += dqdci; // dwdot[CO2]/d[H2]
    dqdci = +k_f * sc[11];
    J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
    J[jacobian_entry<Precond, Csr>(47, 198, 198)] -= dqdci; // dwdot[CO]/d[O]
    J[jacobian_entry<Precond, Csr>(48, 216, 216)] += dqdci; // dwdot[CO2]/d[O]
    dqdci = 5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(56, 39, 39)] -= dqdci;   // dwdot[O]/d[O2]
    J[jacobian_entry<Precond, Csr>(65, 199, 199)] -= dqdci; // dwdot[CO]/d[O2]
    J[jacobian_entry<Precond, Csr>(66, 217, 217)] += dqdci; // dwdot[CO2]/d[O2]
    dqdci = 5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(92, 41, 41)] -= dqdci;    // dwdot[O]/d[H2O]
    J[jacobian_entry<Precond, Csr>(101, 201, 201)] -= dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(102, 219, 219)] +=
      dqdci; // dwdot[CO2]/d[H2O]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(182, 46, 46)] -= dqdci;   // dwdot[O]/d[CH4]
    J[jacobian_entry<Precond, Csr>(191, 206, 206)] -= dqdci; // dwdot[CO]/d[CH4]
    J[jacobian_entry<Precond, Csr>(192, 224, 224)] +=
      dqdci; // dwdot[CO2]/d[CH4]
    dqdci = 0.5 * q_nocor + k_f * sc[2];
    J[jacobian_entry<Precond, Csr>(200, 47, 47)] -= dqdci;   // dwdot[O]/d[CO]
    J[jacobian_entry<Precond, Csr>(209, 207, 207)] -= dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(210, 225, 225)] += dqdci; // dwdot[CO2]/d[CO]
    dqdci = 2.5 * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(218, 48, 48)] -= dqdci;   // dwdot[O]/d[CO2]
    J[jacobian_entry<Precond, Csr>(227, 208, 208)] -= dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(228, 226, 226)] +=
      dqdci; // dwdot[CO2]/d[CO2]
  } else {
    dqdc[0] = 2 * q_nocor;
    dqdc[1] = q_nocor;
    dqdc[2] = q_nocor + k_f * sc[11];
    dqdc[3] = 6 * q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = 6 * q_nocor;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 2 * q_nocor;
    dqdc[11] = 1.5 * q_nocor + k_f * sc[2];
    dqdc[12] = 3.5 * q_nocor - k_r;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 2, 36 + k, 36 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 11, 196 + k, 190 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 12, 214 + k, 208 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] -= dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(318, 231, 225)] += dqdT; // dwdot[CO2]/dT

  // reaction 15: H + O2 + M <=> HO2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (-1) * sc[3] + (-1) * sc[5] + (-0.25) * sc[11] +
          (0.5) * sc[12] + (-1) * sc[16];
  // forward
  phi_f = sc[1] * sc[3];
  k_f = 2800000.0 * exp(-0.86 * logT);
  dlnkfdT = -0.86 * invT;
  // reverse
  phi_r = sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[3] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[3]) + (h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[3] -= q; // O2
  wdot[6] += q; // HO2
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = +k_f * sc[3];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(21, 55, 55)] -= dqdci;   // dwdot[O2]/d[H]
    J[jacobian_entry<Precond, Csr>(24, 109, 109)] += dqdci; // dwdot[HO2]/d[H]
    dqdci = (-1) * q_nocor + k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(55, 21, 21)] -= dqdci;   // dwdot[H]/d[O2]
    J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
    J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci;   // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(93, 59, 59)] -= dqdci;   // dwdot[O2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(96, 113, 113)] += dqdci; // dwdot[HO2]/d[H2O]
    dqdci = -k_r;
    J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci; // dwdot[H]/d[HO2]
    J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci; // dwdot[O2]/d[HO2]
    J[jacobian_entry<Precond, Csr>(114, 114, 114)] +=
      dqdci; // dwdot[HO2]/d[HO2]
    dqdci = (-0.25) * q_nocor;
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(201, 65, 65)] -= dqdci;   // dwdot[O2]/d[CO]
    J[jacobian_entry<Precond, Csr>(204, 119, 119)] += dqdci; // dwdot[HO2]/d[CO]
    dqdci = 0.5 * q_nocor;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] -= dqdci; // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(219, 66, 66)] -= dqdci; // dwdot[O2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(222, 120, 120)] +=
      dqdci; // dwdot[HO2]/d[CO2]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(289, 34, 34)] -= dqdci;   // dwdot[H]/d[N2]
    J[jacobian_entry<Precond, Csr>(291, 70, 70)] -= dqdci;   // dwdot[O2]/d[N2]
    J[jacobian_entry<Precond, Csr>(294, 124, 124)] += dqdci; // dwdot[HO2]/d[N2]
  } else {
    dqdc[0] = q_nocor;
    dqdc[1] = q_nocor + k_f * sc[3];
    dqdc[2] = q_nocor;
    dqdc[3] = +k_f * sc[1];
    dqdc[4] = q_nocor;
    dqdc[5] = 0.0;
    dqdc[6] = q_nocor - k_r;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = q_nocor;
    dqdc[11] = 0.75 * q_nocor;
    dqdc[12] = 1.5 * q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = 0.0;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 3, 54 + k, 54 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 6, 108 + k, 108 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT; // dwdot[HO2]/dT

  // reaction 16: H + O2 + O2 <=> HO2 + O2
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * (sc[3] * sc[3]);
  k_f = 300000000.0 * exp(-1.72 * logT);
  dlnkfdT = -1.72 * invT;
  // reverse
  phi_r = sc[3] * sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[3] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[1] + 2.000000 * h_RT[3]) + (h_RT[3] + h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[3] -= q; // O2
  wdot[6] += q; // HO2
  dqdci = +k_f * sc[3] * sc[3];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 55, 55)] -= dqdci;   // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 109, 109)] += dqdci; // dwdot[HO2]/d[H]
  dqdci = +k_f * sc[1] * 2.000000 * sc[3] - k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(55, 21, 21)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT;  // dwdot[HO2]/dT

  // reaction 17: H + O2 + H2O <=> HO2 + H2O
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[3] * sc[5];
  k_f = 9380000.0 * exp(-0.76 * logT);
  dlnkfdT = -0.76 * invT;
  // reverse
  phi_r = sc[5] * sc[6];
  Kc = refCinv * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[3] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[1] + h_RT[3] + h_RT[5]) + (h_RT[5] + h_RT[6]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[3] -= q; // O2
  wdot[6] += q; // HO2
  dqdci = +k_f * sc[3] * sc[5];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 55, 55)] -= dqdci;   // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 109, 109)] += dqdci; // dwdot[HO2]/d[H]
  dqdci = +k_f * sc[1] * sc[5];
  J[jacobian_entry<Precond, Csr>(55, 21, 21)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[1] * sc[3] - k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(93, 59, 59)] -= dqdci;   // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(96, 113, 113)] += dqdci; // dwdot[HO2]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT;  // dwdot[HO2]/dT

  // reaction 18: H + O2 + N2 <=> HO2 + N2
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[3] * sc[16];
  k_f = 375000000.0 * exp(-1.72 * logT);
  dlnkfdT = -1.72 * invT;
  // reverse
  phi_r = sc[6] * sc[16];
  Kc = refCinv * (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[1])
                          : exp(g_RT[1] + g_RT[3] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[1] + h_RT[3] + h_RT[16]) + (h_RT[6] + h_RT[16]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[3] -= q; // O2
  wdot[6] += q; // HO2
  dqdci = +k_f * sc[3] * sc[16];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 55, 55)] -= dqdci;   // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 109, 109)] += dqdci; // dwdot[HO2]/d[H]
  dqdci = +k_f * sc[1] * sc[16];
  J[jacobian_entry<Precond, Csr>(55, 21, 21)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[16];
  J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] += dqdci; // dwdot[HO2]/d[HO2]
  dqdci = +k_f * sc[1] * sc[3] - k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(289, 34, 34)] -= dqdci;   // dwdot[H]/d[N2]
  J[jacobian_entry<Precond, Csr>(291, 70, 70)] -= dqdci;   // dwdot[O2]/d[N2]
  J[jacobian_entry<Precond, Csr>(294, 124, 124)] += dqdci; // dwdot[HO2]/d[N2]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT;  // dwdot[HO2]/dT

  // reaction 20: 2 H + M <=> H2 + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (-1) * sc[0] + (-1) * sc[5] + sc[10] + (-1) * sc[12];
  // forward
  phi_f = (sc[1] * sc[1]);
  k_f = 1000000.0 * (invT);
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
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] += -2 * dqdci; // dwdot[H]/d[H2]
    dqdci = +k_f * 2.000000 * sc[1];
    J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] += -2 * dqdci; // dwdot[H]/d[H]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(90, 5, 5)] += dqdci; // dwdot[H2]/d[H2O]
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] +=
      -2 * dqdci; // dwdot[H]/d[H2O]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(180, 10, 10)] += dqdci; // dwdot[H2]/d[CH4]
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] +=
      -2 * dqdci; // dwdot[H]/d[CH4]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(216, 12, 12)] += dqdci; // dwdot[H2]/d[CO2]
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] +=
      -2 * dqdci; // dwdot[H]/d[CO2]
  } else {
    dqdc[0] = -k_r;
    dqdc[1] = q_nocor + k_f * 2.000000 * sc[1];
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = 0.0;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 2 * q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = 0.0;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 0, 0 + k, 0 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] +=
        -2 * dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;      // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += -2 * dqdT; // dwdot[H]/dT

  // reaction 21: 2 H + H2 <=> H2 + H2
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
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += -2 * dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * sc[0] * 2.000000 * sc[1];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += -2 * dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;      // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += -2 * dqdT; // dwdot[H]/dT

  // reaction 22: 2 H + H2O <=> H2 + H2O
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[1] * sc[1]) * sc[5];
  k_f = 60000000.0 * exp(-1.25 * logT);
  dlnkfdT = -1.25 * invT;
  // reverse
  phi_r = sc[0] * sc[5];
  Kc = refCinv * (kc_fast ? (ge[0] * inv_ge[1] * inv_ge[1])
                          : exp(-g_RT[0] + 2.000000 * g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[1] + h_RT[5]) + (h_RT[0] + h_RT[5]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;     // H2
  wdot[1] -= 2 * q; // H
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;        // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += -2 * dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * 2.000000 * sc[1] * sc[5];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += -2 * dqdci; // dwdot[H]/d[H]
  dqdci = +k_f * sc[1] * sc[1] - k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(90, 5, 5)] += dqdci;        // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(91, 23, 23)] += -2 * dqdci; // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;      // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += -2 * dqdT; // dwdot[H]/dT

  // reaction 23: 2 H + CO2 <=> H2 + CO2
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[1] * sc[1]) * sc[12];
  k_f = 550000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[0] * sc[12];
  Kc = refCinv * (kc_fast ? (ge[0] * inv_ge[1] * inv_ge[1])
                          : exp(-g_RT[0] + 2.000000 * g_RT[1]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(2.000000 * h_RT[1] + h_RT[12]) + (h_RT[0] + h_RT[12]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;     // H2
  wdot[1] -= 2 * q; // H
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;        // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += -2 * dqdci; // dwdot[H]/d[H2]
  dqdci = +k_f * 2.000000 * sc[1] * sc[12];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;        // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += -2 * dqdci; // dwdot[H]/d[H]
  dqdci = +k_f * sc[1] * sc[1] - k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(216, 12, 12)] += dqdci; // dwdot[H2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(217, 30, 30)] += -2 * dqdci; // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;       // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += -2 * dqdT;  // dwdot[H]/dT

  // reaction 24: H + OH + M <=> H2O + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + (-0.27) * sc[0] + (2.65) * sc[5] + sc[10];
  // forward
  phi_f = sc[1] * sc[4];
  k_f = 22000000000.0 * (invT * invT);
  dlnkfdT = -2 * invT;
  // reverse
  phi_r = sc[5];
  Kc = refCinv * (kc_fast ? (inv_ge[4] * inv_ge[1] * ge[5])
                          : exp(g_RT[1] + g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[4]) + (h_RT[5]) + 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[4] -= q; // OH
  wdot[5] += q; // H2O
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = (-0.27) * q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci; // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(4, 72, 72)] -= dqdci; // dwdot[OH]/d[H2]
    J[jacobian_entry<Precond, Csr>(5, 90, 90)] += dqdci; // dwdot[H2O]/d[H2]
    dqdci = +k_f * sc[4];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci; // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(22, 73, 73)] -= dqdci; // dwdot[OH]/d[H]
    J[jacobian_entry<Precond, Csr>(23, 91, 91)] += dqdci; // dwdot[H2O]/d[H]
    dqdci = +k_f * sc[1];
    J[jacobian_entry<Precond, Csr>(73, 22, 22)] -= dqdci; // dwdot[H]/d[OH]
    J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci; // dwdot[OH]/d[OH]
    J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci; // dwdot[H2O]/d[OH]
    dqdci = 2.65 * q_nocor - k_r;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci; // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci; // dwdot[OH]/d[H2O]
    J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci; // dwdot[H2O]/d[H2O]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci; // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(184, 82, 82)] -= dqdci; // dwdot[OH]/d[CH4]
    J[jacobian_entry<Precond, Csr>(185, 100, 100)] +=
      dqdci; // dwdot[H2O]/d[CH4]
  } else {
    dqdc[0] = 0.73 * q_nocor;
    dqdc[1] = q_nocor + k_f * sc[4];
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor + k_f * sc[1];
    dqdc[5] = 3.65 * q_nocor - k_r;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 2 * q_nocor;
    dqdc[11] = q_nocor;
    dqdc[12] = q_nocor;
    dqdc[13] = q_nocor;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 4, 72 + k, 72 + k)] -= dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 5, 90 + k, 90 + k)] += dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT; // dwdot[H2O]/dT

  // reaction 69: HCO + H2O <=> CO + H + H2O
  // a third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[13];
  k_f = 2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  dlnkfdT = -1 * invT + (8554.73206947902) * invT2;
  // reverse
  phi_r = sc[1] * sc[5] * sc[11];
  Kc = refC * (kc_fast ? (inv_ge[13] * ge[11] * ge[1])
                       : exp(-g_RT[1] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[5] + h_RT[13]) + (h_RT[1] + h_RT[5] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = -k_r * sc[5] * sc[11];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(29, 197, 191)] += dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(31, 233, 227)] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = +k_f * sc[13] - k_r * sc[1] * sc[11];
  J[jacobian_entry<Precond, Csr>(91, 23, 23)] += dqdci;    // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(101, 201, 195)] += dqdci; // dwdot[CO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(103, 237, 231)] -= dqdci; // dwdot[HCO]/d[H2O]
  dqdci = -k_r * sc[1] * sc[5];
  J[jacobian_entry<Precond, Csr>(199, 29, 29)] += dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 243, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(235, 31, 31)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(245, 209, 203)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 70: HCO + M <=> CO + H + M
  // a third-body and non-pressure-fall-off reaction
  // 3-body correction factor
  alpha = mixture + sc[0] + (-1) * sc[5] + sc[10] + (0.5) * sc[11] + sc[12];
  // forward
  phi_f = sc[13];
  k_f = 187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  dlnkfdT = -1 * invT + (8554.73206947902) * invT2;
  // reverse
  phi_r = sc[1] * sc[11];
  Kc = refC * (kc_fast ? (inv_ge[13] * ge[11] * ge[1])
                       : exp(-g_RT[1] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[13]) + (h_RT[1] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q_nocor = k_f * phi_f - k_r * phi_r;
  q = alpha * q_nocor;
  dqdT = alpha * (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  // for convenience
  k_f *= alpha;
  k_r *= alpha;
  if (!Precond && consP == 1) {
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(1, 18, 18)] += dqdci;    // dwdot[H]/d[H2]
    J[jacobian_entry<Precond, Csr>(11, 196, 196)] += dqdci; // dwdot[CO]/d[H2]
    J[jacobian_entry<Precond, Csr>(13, 232, 232)] -= dqdci; // dwdot[HCO]/d[H2]
    dqdci = -k_r * sc[11];
    J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
    J[jacobian_entry<Precond, Csr>(29, 197, 197)] += dqdci; // dwdot[CO]/d[H]
    J[jacobian_entry<Precond, Csr>(31, 233, 233)] -= dqdci; // dwdot[HCO]/d[H]
    dqdci = (-1) * q_nocor;
    J[jacobian_entry<Precond, Csr>(91, 23, 23)] += dqdci;    // dwdot[H]/d[H2O]
    J[jacobian_entry<Precond, Csr>(101, 201, 201)] += dqdci; // dwdot[CO]/d[H2O]
    J[jacobian_entry<Precond, Csr>(103, 237, 237)] -=
      dqdci; // dwdot[HCO]/d[H2O]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(181, 28, 28)] += dqdci;   // dwdot[H]/d[CH4]
    J[jacobian_entry<Precond, Csr>(191, 206, 206)] += dqdci; // dwdot[CO]/d[CH4]
    J[jacobian_entry<Precond, Csr>(193, 242, 242)] -=
      dqdci; // dwdot[HCO]/d[CH4]
    dqdci = 0.5 * q_nocor - k_r * sc[1];
    J[jacobian_entry<Precond, Csr>(199, 29, 29)] += dqdci;   // dwdot[H]/d[CO]
    J[jacobian_entry<Precond, Csr>(209, 207, 207)] += dqdci; // dwdot[CO]/d[CO]
    J[jacobian_entry<Precond, Csr>(211, 243, 243)] -= dqdci; // dwdot[HCO]/d[CO]
    dqdci = q_nocor;
    J[jacobian_entry<Precond, Csr>(217, 30, 30)] += dqdci;   // dwdot[H]/d[CO2]
    J[jacobian_entry<Precond, Csr>(227, 208, 208)] += dqdci; // dwdot[CO]/d[CO2]
    J[jacobian_entry<Precond, Csr>(229, 244, 244)] -=
      dqdci; // dwdot[HCO]/d[CO2]
    dqdci = +k_f;
    J[jacobian_entry<Precond, Csr>(235, 31, 31)] += dqdci;   // dwdot[H]/d[HCO]
    J[jacobian_entry<Precond, Csr>(245, 209, 209)] += dqdci; // dwdot[CO]/d[HCO]
    J[jacobian_entry<Precond, Csr>(247, 245, 245)] -=
      dqdci; // dwdot[HCO]/d[HCO]
  } else {
    dqdc[0] = 2 * q_nocor;
    dqdc[1] = q_nocor - k_r * sc[11];
    dqdc[2] = q_nocor;
    dqdc[3] = q_nocor;
    dqdc[4] = q_nocor;
    dqdc[5] = 0.0;
    dqdc[6] = q_nocor;
    dqdc[7] = q_nocor;
    dqdc[8] = q_nocor;
    dqdc[9] = q_nocor;
    dqdc[10] = 2 * q_nocor;
    dqdc[11] = 1.5 * q_nocor - k_r * sc[1];
    dqdc[12] = 2 * q_nocor;
    dqdc[13] = q_nocor + k_f;
    dqdc[14] = q_nocor;
    dqdc[15] = q_nocor;
    dqdc[16] = q_nocor;
    for (int k = 0; k < 17; k++) {
      J[jacobian_entry<Precond, Csr>(18 * k + 1, 18 + k, 18 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 11, 196 + k, 190 + k)] += dqdc[k];
      J[jacobian_entry<Precond, Csr>(18 * k + 13, 232 + k, 226 + k)] -= dqdc[k];
    }
  }
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT; // dwdot[HCO]/dT

  // reaction 2: H2 + O <=> H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[2];
  k_f = 0.05 * exp(2.67 * logT - (3165.25086570724) * invT);
  dlnkfdT = 2.67 * invT + (3165.25086570724) * invT2;
  // reverse
  phi_r = sc[1] * sc[4];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[4] * inv_ge[2] * ge[1])
             : exp(g_RT[0] - g_RT[1] + g_RT[2] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[2]) + (h_RT[1] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[1] += q; // H
  wdot[2] -= q; // O
  wdot[4] += q; // OH
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(2, 36, 36)] -= dqdci; // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(4, 72, 72)] += dqdci; // dwdot[OH]/d[H2]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] += dqdci; // dwdot[OH]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(36, 2, 2)] -= dqdci;   // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(37, 20, 20)] += dqdci; // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci; // dwdot[OH]/d[O]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(72, 4, 4)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] += dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] -= dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT; // dwdot[OH]/dT

  // reaction 3: HO2 + O <=> O2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[6];
  k_f = 20000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[3] * sc[4];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * ge[3] * inv_ge[2])
             : exp(g_RT[2] - g_RT[3] - g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[6]) + (h_RT[3] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q; // O
  wdot[3] += q; // O2
  wdot[4] += q; // OH
  wdot[6] -= q; // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(39, 56, 56)] += dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(42, 110, 110)] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(56, 39, 39)] -= dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(58, 75, 75)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 58, 58)] += dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 112, 112)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(110, 42, 42)] -= dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(112, 78, 78)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 4: CH2 + O <=> H + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[7];
  k_f = 80000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[13];
  Kc =
    (kc_fast ? (ge[13] * ge[1] * inv_ge[2] * inv_ge[7])
             : exp(-g_RT[1] + g_RT[2] + g_RT[7] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[7]) + (h_RT[1] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[2] -= q;  // O
  wdot[7] -= q;  // CH2
  wdot[13] += q; // HCO
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 127, 127)] -= dqdci; // dwdot[CH2]/d[H]
  J[jacobian_entry<Precond, Csr>(31, 233, 227)] += dqdci; // dwdot[HCO]/d[H]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(37, 20, 20)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(43, 128, 128)] -= dqdci; // dwdot[CH2]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 234, 228)] += dqdci; // dwdot[HCO]/d[O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(127, 25, 25)] += dqdci;   // dwdot[H]/d[CH2]
  J[jacobian_entry<Precond, Csr>(128, 43, 43)] -= dqdci;   // dwdot[O]/d[CH2]
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] -= dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(139, 239, 233)] += dqdci; // dwdot[HCO]/d[CH2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(235, 31, 31)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(236, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(241, 139, 139)] -= dqdci; // dwdot[CH2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT;  // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT;  // dwdot[HCO]/dT

  // reaction 5: CH2(S) + O <=> CO + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[8];
  k_f = 15000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[0] * sc[11];
  Kc =
    (kc_fast ? (ge[0] * ge[11] * inv_ge[2] * inv_ge[8])
             : exp(-g_RT[0] + g_RT[2] + g_RT[8] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[8]) + (h_RT[0] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[2] -= q;  // O
  wdot[8] -= q;  // CH2(S)
  wdot[11] += q; // CO
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(2, 36, 36)] -= dqdci;    // dwdot[O]/d[H2]
  J[jacobian_entry<Precond, Csr>(8, 144, 143)] -= dqdci;  // dwdot[CH2(S)]/d[H2]
  J[jacobian_entry<Precond, Csr>(11, 196, 190)] += dqdci; // dwdot[CO]/d[H2]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(36, 2, 2)] += dqdci;     // dwdot[H2]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(44, 146, 145)] -= dqdci; // dwdot[CH2(S)]/d[O]
  J[jacobian_entry<Precond, Csr>(47, 198, 192)] += dqdci; // dwdot[CO]/d[O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(144, 8, 8)] += dqdci;   // dwdot[H2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(146, 44, 44)] -= dqdci; // dwdot[O]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(155, 204, 198)] +=
    dqdci; // dwdot[CO]/d[CH2(S)]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(198, 11, 11)] += dqdci; // dwdot[H2]/d[CO]
  J[jacobian_entry<Precond, Csr>(200, 47, 47)] -= dqdci; // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(206, 154, 153)] -=
    dqdci; // dwdot[CH2(S)]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT;  // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT

  // reaction 6: CH3 + O <=> CH2O + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[9];
  k_f = 84300000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[9] * ge[1] * ge[14] * inv_ge[2])
             : exp(-g_RT[1] + g_RT[2] + g_RT[9] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[9]) + (h_RT[1] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[2] -= q;  // O
  wdot[9] -= q;  // CH3
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 161, 160)] -= dqdci; // dwdot[CH3]/d[H]
  J[jacobian_entry<Precond, Csr>(32, 251, 245)] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(37, 20, 20)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 162, 161)] -= dqdci; // dwdot[CH3]/d[O]
  J[jacobian_entry<Precond, Csr>(50, 252, 246)] += dqdci; // dwdot[CH2O]/d[O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(163, 27, 27)] += dqdci;   // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(164, 45, 45)] -= dqdci;   // dwdot[O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(176, 259, 253)] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(253, 32, 32)] += dqdci;   // dwdot[H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(254, 50, 50)] -= dqdci;   // dwdot[O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(261, 174, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 7: CH4 + O <=> CH3 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[10];
  k_f = 1020.0 * exp(1.5 * logT - (4327.68798808939) * invT);
  dlnkfdT = 1.5 * invT + (4327.68798808939) * invT2;
  // reverse
  phi_r = sc[4] * sc[9];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[10] * inv_ge[2] * ge[9])
             : exp(g_RT[2] - g_RT[4] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[10]) + (h_RT[4] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[9] += q;  // CH3
  wdot[10] -= q; // CH4
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(45, 162, 161)] += dqdci; // dwdot[CH3]/d[O]
  J[jacobian_entry<Precond, Csr>(46, 180, 177)] -= dqdci; // dwdot[CH4]/d[O]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 164, 163)] += dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(82, 182, 179)] -= dqdci; // dwdot[CH4]/d[OH]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(164, 45, 45)] -= dqdci;   // dwdot[O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(166, 81, 81)] += dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] -= dqdci; // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(182, 46, 46)] -= dqdci;   // dwdot[O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(184, 82, 82)] += dqdci;   // dwdot[OH]/d[CH4]
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] += dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] -= dqdT;  // dwdot[CH4]/dT

  // reaction 9: HCO + O <=> CO + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[13];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[4] * sc[11];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[13] * ge[11] * inv_ge[2])
             : exp(g_RT[2] - g_RT[4] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[13]) + (h_RT[4] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(47, 198, 192)] += dqdci; // dwdot[CO]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 234, 228)] -= dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 200, 194)] += dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(85, 236, 230)] -= dqdci; // dwdot[HCO]/d[OH]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(200, 47, 47)] -= dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(202, 83, 83)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 243, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(236, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(238, 85, 85)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(245, 209, 203)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 10: HCO + O <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[13];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[12];
  Kc =
    (kc_fast ? (inv_ge[13] * ge[1] * inv_ge[2] * ge[12])
             : exp(-g_RT[1] + g_RT[2] - g_RT[12] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[13]) + (h_RT[1] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[2] -= q;  // O
  wdot[12] += q; // CO2
  wdot[13] -= q; // HCO
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] -= dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(30, 215, 209)] += dqdci; // dwdot[CO2]/d[H]
  J[jacobian_entry<Precond, Csr>(31, 233, 227)] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(37, 20, 20)] += dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(48, 216, 210)] += dqdci; // dwdot[CO2]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 234, 228)] -= dqdci; // dwdot[HCO]/d[O]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(217, 30, 30)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(218, 48, 48)] -= dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(228, 226, 220)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(229, 244, 238)] -= dqdci; // dwdot[HCO]/d[CO2]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(235, 31, 31)] += dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(236, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(246, 227, 221)] += dqdci; // dwdot[CO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(318, 231, 225)] += dqdT;  // dwdot[CO2]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 11: CH2O + O <=> HCO + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[14];
  k_f = 39000000.0 * exp(-(1781.39714858563) * invT);
  dlnkfdT = (1781.39714858563) * invT2;
  // reverse
  phi_r = sc[4] * sc[13];
  Kc =
    (kc_fast ? (ge[4] * ge[13] * inv_ge[14] * inv_ge[2])
             : exp(g_RT[2] - g_RT[4] - g_RT[13] + g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[14]) + (h_RT[4] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[13] += q; // HCO
  wdot[14] -= q; // CH2O
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(49, 234, 228)] += dqdci; // dwdot[HCO]/d[O]
  J[jacobian_entry<Precond, Csr>(50, 252, 246)] -= dqdci; // dwdot[CH2O]/d[O]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(85, 236, 230)] += dqdci; // dwdot[HCO]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] -= dqdci; // dwdot[CH2O]/d[OH]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(236, 49, 49)] -= dqdci;   // dwdot[O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(238, 85, 85)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(248, 263, 257)] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(254, 50, 50)] -= dqdci;   // dwdot[O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] += dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(265, 246, 240)] += dqdci; // dwdot[HCO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] -=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT;   // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT; // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] -= dqdT; // dwdot[CH2O]/dT

  // reaction 12: CH2OH + O <=> CH2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[15];
  k_f = 10000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[4] * sc[14];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[15] * ge[14] * inv_ge[2])
             : exp(g_RT[2] - g_RT[4] - g_RT[14] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[15]) + (h_RT[4] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q;  // O
  wdot[4] += q;  // OH
  wdot[14] += q; // CH2O
  wdot[15] -= q; // CH2OH
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] -= dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci;   // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(50, 252, 246)] += dqdci; // dwdot[CH2O]/d[O]
  J[jacobian_entry<Precond, Csr>(51, 270, 263)] -= dqdci; // dwdot[CH2OH]/d[O]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] -= dqdci;   // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] += dqdci; // dwdot[CH2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(87, 272, 265)] -= dqdci; // dwdot[CH2OH]/d[OH]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(254, 50, 50)] -= dqdci; // dwdot[O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] += dqdci; // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(267, 282, 270)] -=
    dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(272, 51, 51)] -= dqdci; // dwdot[O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(274, 87, 87)] += dqdci; // dwdot[OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(284, 265, 259)] +=
    dqdci; // dwdot[CH2O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(285, 283, 271)] -=
    dqdci;                                              // dwdot[CH2OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] -= dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 13: CO + O2 <=> CO2 + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[11];
  k_f = 2500000.0 * exp(-(24053.893701241) * invT);
  dlnkfdT = (24053.893701241) * invT2;
  // reverse
  phi_r = sc[2] * sc[12];
  Kc =
    (kc_fast ? (inv_ge[3] * inv_ge[11] * ge[12] * ge[2])
             : exp(-g_RT[2] + g_RT[3] + g_RT[11] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[11]) + (h_RT[2] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q;  // O
  wdot[3] -= q;  // O2
  wdot[11] -= q; // CO
  wdot[12] += q; // CO2
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(39, 56, 56)] -= dqdci;   // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(47, 198, 192)] -= dqdci; // dwdot[CO]/d[O]
  J[jacobian_entry<Precond, Csr>(48, 216, 210)] += dqdci; // dwdot[CO2]/d[O]
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(56, 39, 39)] += dqdci;   // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(65, 199, 193)] -= dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(66, 217, 211)] += dqdci; // dwdot[CO2]/d[O2]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(200, 47, 47)] += dqdci;   // dwdot[O]/d[CO]
  J[jacobian_entry<Precond, Csr>(201, 65, 65)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(210, 225, 219)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(218, 48, 48)] += dqdci;   // dwdot[O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(219, 66, 66)] -= dqdci;   // dwdot[O2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(227, 208, 202)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(228, 226, 220)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(318, 231, 225)] += dqdT;  // dwdot[CO2]/dT

  // reaction 14: CH2O + O2 <=> HCO + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[14];
  k_f = 100000000.0 * exp(-(20128.7813399506) * invT);
  dlnkfdT = (20128.7813399506) * invT2;
  // reverse
  phi_r = sc[6] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[6] * ge[13] * inv_ge[14])
             : exp(g_RT[3] - g_RT[6] - g_RT[13] + g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[14]) + (h_RT[6] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[13] += q; // HCO
  wdot[14] -= q; // CH2O
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(67, 235, 229)] += dqdci; // dwdot[HCO]/d[O2]
  J[jacobian_entry<Precond, Csr>(68, 253, 247)] -= dqdci; // dwdot[CH2O]/d[O2]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(121, 238, 232)] += dqdci; // dwdot[HCO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(122, 256, 250)] -= dqdci; // dwdot[CH2O]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(237, 67, 67)] -= dqdci;   // dwdot[O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(240, 121, 121)] += dqdci; // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(248, 263, 257)] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(255, 68, 68)] -= dqdci;   // dwdot[O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(258, 122, 122)] += dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(265, 246, 240)] += dqdci; // dwdot[HCO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] -=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT; // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] -= dqdT; // dwdot[CH2O]/dT

  // reaction 19: H + O2 <=> O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[3];
  k_f = 83000000.0 * exp(-(7252.90313631771) * invT);
  dlnkfdT = (7252.90313631771) * invT2;
  // reverse
  phi_r = sc[2] * sc[4];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[3] * inv_ge[1] * ge[2])
             : exp(g_RT[1] - g_RT[2] + g_RT[3] - g_RT[4]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[3]) + (h_RT[2] + h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[2] += q; // O
  wdot[3] -= q; // O2
  wdot[4] += q; // OH
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] += dqdci; // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 55, 55)] -= dqdci; // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] += dqdci; // dwdot[OH]/d[H]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(37, 20, 20)] -= dqdci; // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] += dqdci; // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(39, 56, 56)] -= dqdci; // dwdot[O2]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += dqdci; // dwdot[OH]/d[O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(55, 21, 21)] -= dqdci; // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(56, 39, 39)] += dqdci; // dwdot[O]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci; // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(58, 75, 75)] += dqdci; // dwdot[OH]/d[O2]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] -= dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] += dqdci; // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 58, 58)] -= dqdci; // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] += dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT; // dwdot[OH]/dT

  // reaction 25: H + HO2 <=> H2O + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[6];
  k_f = 3970000.0 * exp(-(337.660306977672) * invT);
  dlnkfdT = (337.660306977672) * invT2;
  // reverse
  phi_r = sc[2] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[6] * inv_ge[1] * ge[2] * ge[5])
             : exp(g_RT[1] - g_RT[2] - g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[6]) + (h_RT[2] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q; // H
  wdot[2] += q; // O
  wdot[5] += q; // H2O
  wdot[6] -= q; // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(20, 37, 37)] += dqdci;   // dwdot[O]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 91, 91)] += dqdci;   // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 109, 109)] -= dqdci; // dwdot[HO2]/d[H]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(37, 20, 20)] -= dqdci;   // dwdot[H]/d[O]
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] += dqdci;   // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(41, 92, 92)] += dqdci;   // dwdot[H2O]/d[O]
  J[jacobian_entry<Precond, Csr>(42, 110, 110)] -= dqdci; // dwdot[HO2]/d[O]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(92, 41, 41)] += dqdci;   // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(96, 113, 113)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(110, 42, 42)] += dqdci;   // dwdot[O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(113, 96, 96)] += dqdci;   // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] += dqdT;    // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 26: H + HO2 <=> H2 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[6];
  k_f = 28000000.0 * exp(-(537.438461776682) * invT);
  dlnkfdT = (537.438461776682) * invT2;
  // reverse
  phi_r = sc[0] * sc[3];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[6] * ge[3] * inv_ge[1])
             : exp(-g_RT[0] + g_RT[1] - g_RT[3] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[6]) + (h_RT[0] + h_RT[3]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q; // H2
  wdot[1] -= q; // H
  wdot[3] += q; // O2
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;     // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(3, 54, 54)] += dqdci;   // dwdot[O2]/d[H2]
  J[jacobian_entry<Precond, Csr>(6, 108, 108)] -= dqdci; // dwdot[HO2]/d[H2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 55, 55)] += dqdci;   // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 109, 109)] -= dqdci; // dwdot[HO2]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(54, 3, 3)] += dqdci;     // dwdot[H2]/d[O2]
  J[jacobian_entry<Precond, Csr>(55, 21, 21)] -= dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(108, 6, 6)] += dqdci;     // dwdot[H2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci;   // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 27: H + HO2 <=> 2 OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[6];
  k_f = 134000000.0 * exp(-(319.544403771716) * invT);
  dlnkfdT = (319.544403771716) * invT2;
  // reverse
  phi_r = (sc[4] * sc[4]);
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * ge[4] * inv_ge[1])
             : exp(g_RT[1] - 2.000000 * g_RT[4] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[6]) + (2.000000 * h_RT[4]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;     // H
  wdot[4] += 2 * q; // OH
  wdot[6] -= q;     // HO2
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;     // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] += 2 * dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(24, 109, 109)] -= dqdci;   // dwdot[HO2]/d[H]
  dqdci = -k_r * 2.000000 * sc[4];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] -= dqdci;     // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += 2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 112, 112)] -= dqdci;   // dwdot[HO2]/d[OH]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(109, 24, 24)] -= dqdci;     // dwdot[H]/d[HO2]
  J[jacobian_entry<Precond, Csr>(112, 78, 78)] += 2 * dqdci; // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci;  // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;     // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += 2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;   // dwdot[HO2]/dT

  // reaction 30: CH4 + H <=> CH3 + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[10];
  k_f = 660.0 * exp(1.62 * logT - (5454.89974312662) * invT);
  dlnkfdT = 1.62 * invT + (5454.89974312662) * invT2;
  // reverse
  phi_r = sc[0] * sc[9];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[10] * inv_ge[1] * ge[9])
             : exp(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[10]) + (h_RT[0] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[1] -= q;  // H
  wdot[9] += q;  // CH3
  wdot[10] -= q; // CH4
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(9, 160, 159)] += dqdci;  // dwdot[CH3]/d[H2]
  J[jacobian_entry<Precond, Csr>(10, 178, 175)] -= dqdci; // dwdot[CH4]/d[H2]
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 161, 160)] += dqdci; // dwdot[CH3]/d[H]
  J[jacobian_entry<Precond, Csr>(28, 179, 176)] -= dqdci; // dwdot[CH4]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(162, 9, 9)] += dqdci;     // dwdot[H2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(163, 27, 27)] -= dqdci;   // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] -= dqdci; // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(180, 10, 10)] += dqdci;   // dwdot[H2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(181, 28, 28)] -= dqdci;   // dwdot[H]/d[CH4]
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] += dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] -= dqdT;  // dwdot[CH4]/dT

  // reaction 32: H + HCO <=> CO + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[13];
  k_f = 73400000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[0] * sc[11];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[13] * ge[11] * inv_ge[1])
             : exp(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[13]) + (h_RT[0] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[1] -= q;  // H
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(11, 196, 190)] += dqdci; // dwdot[CO]/d[H2]
  J[jacobian_entry<Precond, Csr>(13, 232, 226)] -= dqdci; // dwdot[HCO]/d[H2]
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(29, 197, 191)] += dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(31, 233, 227)] -= dqdci; // dwdot[HCO]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(198, 11, 11)] += dqdci;   // dwdot[H2]/d[CO]
  J[jacobian_entry<Precond, Csr>(199, 29, 29)] -= dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 243, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(234, 13, 13)] += dqdci;   // dwdot[H2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(235, 31, 31)] -= dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(245, 209, 203)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 34: CH2O + H <=> H2 + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[14];
  k_f = 23000.0 * exp(1.05 * logT - (1648.04397220846) * invT);
  dlnkfdT = 1.05 * invT + (1648.04397220846) * invT2;
  // reverse
  phi_r = sc[0] * sc[13];
  Kc =
    (kc_fast ? (ge[0] * ge[13] * inv_ge[14] * inv_ge[1])
             : exp(-g_RT[0] + g_RT[1] - g_RT[13] + g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[14]) + (h_RT[0] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[1] -= q;  // H
  wdot[13] += q; // HCO
  wdot[14] -= q; // CH2O
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(13, 232, 226)] += dqdci; // dwdot[HCO]/d[H2]
  J[jacobian_entry<Precond, Csr>(14, 250, 244)] -= dqdci; // dwdot[CH2O]/d[H2]
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(31, 233, 227)] += dqdci; // dwdot[HCO]/d[H]
  J[jacobian_entry<Precond, Csr>(32, 251, 245)] -= dqdci; // dwdot[CH2O]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(234, 13, 13)] += dqdci;   // dwdot[H2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(235, 31, 31)] -= dqdci;   // dwdot[H]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(248, 263, 257)] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(252, 14, 14)] += dqdci;   // dwdot[H2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 32, 32)] -= dqdci;   // dwdot[H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(265, 246, 240)] += dqdci; // dwdot[HCO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] -=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT;   // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT; // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] -= dqdT; // dwdot[CH2O]/dT

  // reaction 35: CH2OH + H <=> CH2O + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[15];
  k_f = 20000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[0] * sc[14];
  Kc =
    (kc_fast ? (ge[0] * inv_ge[15] * ge[14] * inv_ge[1])
             : exp(-g_RT[0] + g_RT[1] - g_RT[14] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[15]) + (h_RT[0] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] += q;  // H2
  wdot[1] -= q;  // H
  wdot[14] += q; // CH2O
  wdot[15] -= q; // CH2OH
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += dqdci;      // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] -= dqdci;    // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(14, 250, 244)] += dqdci; // dwdot[CH2O]/d[H2]
  J[jacobian_entry<Precond, Csr>(15, 268, 261)] -= dqdci; // dwdot[CH2OH]/d[H2]
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] += dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(32, 251, 245)] += dqdci; // dwdot[CH2O]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 269, 262)] -= dqdci; // dwdot[CH2OH]/d[H]
  dqdci = -k_r * sc[0];
  J[jacobian_entry<Precond, Csr>(252, 14, 14)] += dqdci; // dwdot[H2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(253, 32, 32)] -= dqdci; // dwdot[H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(267, 282, 270)] -=
    dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(270, 15, 15)] += dqdci; // dwdot[H2]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(271, 33, 33)] -= dqdci; // dwdot[H]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(284, 265, 259)] +=
    dqdci; // dwdot[CH2O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(285, 283, 271)] -=
    dqdci;                                              // dwdot[CH2OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] += dqdT; // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 36: CH2OH + H <=> CH3 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[15];
  k_f = 12000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[4] * sc[9];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[15] * inv_ge[1] * ge[9])
             : exp(g_RT[1] - g_RT[4] - g_RT[9] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[15]) + (h_RT[4] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // H
  wdot[4] += q;  // OH
  wdot[9] += q;  // CH3
  wdot[15] -= q; // CH2OH
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] += dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 161, 160)] += dqdci; // dwdot[CH3]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 269, 262)] -= dqdci; // dwdot[CH2OH]/d[H]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] -= dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 164, 163)] += dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(87, 272, 265)] -= dqdci; // dwdot[CH2OH]/d[OH]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(163, 27, 27)] -= dqdci;   // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(166, 81, 81)] += dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(177, 277, 269)] -=
    dqdci; // dwdot[CH2OH]/d[CH3]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(271, 33, 33)] -= dqdci; // dwdot[H]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(274, 87, 87)] += dqdci; // dwdot[OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(279, 175, 173)] +=
    dqdci; // dwdot[CH3]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(285, 283, 271)] -=
    dqdci;                                              // dwdot[CH2OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 37: CH2OH + H <=> CH2(S) + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[1] * sc[15];
  k_f = 6000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[15] * inv_ge[1] * ge[8] * ge[5])
             : exp(g_RT[1] - g_RT[5] - g_RT[8] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[1] + h_RT[15]) + (h_RT[5] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] -= q;  // H
  wdot[5] += q;  // H2O
  wdot[8] += q;  // CH2(S)
  wdot[15] -= q; // CH2OH
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] -= dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 91, 91)] += dqdci;   // dwdot[H2O]/d[H]
  J[jacobian_entry<Precond, Csr>(26, 145, 144)] += dqdci; // dwdot[CH2(S)]/d[H]
  J[jacobian_entry<Precond, Csr>(33, 269, 262)] -= dqdci; // dwdot[CH2OH]/d[H]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(91, 23, 23)] -= dqdci; // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(98, 149, 148)] +=
    dqdci; // dwdot[CH2(S)]/d[H2O]
  J[jacobian_entry<Precond, Csr>(105, 273, 266)] -=
    dqdci; // dwdot[CH2OH]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(145, 26, 26)] -= dqdci; // dwdot[H]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(149, 98, 98)] += dqdci; // dwdot[H2O]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] +=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(159, 276, 268)] -=
    dqdci; // dwdot[CH2OH]/d[CH2(S)]
  dqdci = +k_f * sc[1];
  J[jacobian_entry<Precond, Csr>(271, 33, 33)] -= dqdci; // dwdot[H]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(275, 105, 105)] +=
    dqdci; // dwdot[H2O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(278, 157, 156)] +=
    dqdci; // dwdot[CH2(S)]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(285, 283, 271)] -=
    dqdci;                                              // dwdot[CH2OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] -= dqdT; // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] += dqdT; // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 39: H2 + OH <=> H + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[4];
  k_f = 216.0 * exp(1.51 * logT - (1726.04299990077) * invT);
  dlnkfdT = 1.51 * invT + (1726.04299990077) * invT2;
  // reverse
  phi_r = sc[1] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[0] * inv_ge[4] * ge[1] * ge[5])
             : exp(g_RT[0] - g_RT[1] + g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[4]) + (h_RT[1] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[1] += q; // H
  wdot[4] -= q; // OH
  wdot[5] += q; // H2O
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;   // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += dqdci; // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(4, 72, 72)] -= dqdci; // dwdot[OH]/d[H2]
  J[jacobian_entry<Precond, Csr>(5, 90, 90)] += dqdci; // dwdot[H2O]/d[H2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] -= dqdci;   // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci; // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] -= dqdci; // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(23, 91, 91)] += dqdci; // dwdot[H2O]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(72, 4, 4)] -= dqdci;   // dwdot[H2]/d[OH]
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] += dqdci; // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci; // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(90, 5, 5)] -= dqdci;     // dwdot[H2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(91, 23, 23)] += dqdci;   // dwdot[H]/d[H2O]
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] -= dqdT;   // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT; // dwdot[H2O]/dT

  // reaction 40: 2 OH <=> H2O + O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = (sc[4] * sc[4]);
  k_f = 0.0357 * exp(2.4 * logT - (-1061.7932156824) * invT);
  dlnkfdT = 2.4 * invT + (-1061.7932156824) * invT2;
  // reverse
  phi_r = sc[2] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[4] * ge[2] * ge[5])
             : exp(-g_RT[2] + 2.000000 * g_RT[4] - g_RT[5]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(2.000000 * h_RT[4]) + (h_RT[2] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] += q;     // O
  wdot[4] -= 2 * q; // OH
  wdot[5] += q;     // H2O
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(38, 38, 38)] += dqdci;      // dwdot[O]/d[O]
  J[jacobian_entry<Precond, Csr>(40, 74, 74)] += -2 * dqdci; // dwdot[OH]/d[O]
  J[jacobian_entry<Precond, Csr>(41, 92, 92)] += dqdci;      // dwdot[H2O]/d[O]
  dqdci = +k_f * 2.000000 * sc[4];
  J[jacobian_entry<Precond, Csr>(74, 40, 40)] += dqdci;      // dwdot[O]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += -2 * dqdci; // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;      // dwdot[H2O]/d[OH]
  dqdci = -k_r * sc[2];
  J[jacobian_entry<Precond, Csr>(92, 41, 41)] += dqdci;      // dwdot[O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] += -2 * dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(308, 53, 53)] += dqdT; // dwdot[O]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += -2 * dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;    // dwdot[H2O]/dT

  // reaction 41: HO2 + OH <=> H2O + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[6];
  k_f = 29000000.0 * exp(-(-251.609766749383) * invT);
  dlnkfdT = (-251.609766749383) * invT2;
  // reverse
  phi_r = sc[3] * sc[5];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[6] * ge[5])
             : exp(-g_RT[3] + g_RT[4] - g_RT[5] + g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[6]) + (h_RT[3] + h_RT[5]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q; // O2
  wdot[4] -= q; // OH
  wdot[5] += q; // H2O
  wdot[6] -= q; // HO2
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(58, 75, 75)] -= dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(59, 93, 93)] += dqdci;   // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] -= dqdci; // dwdot[HO2]/d[O2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(75, 58, 58)] += dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 112, 112)] -= dqdci; // dwdot[HO2]/d[OH]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(93, 59, 59)] += dqdci;   // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(96, 113, 113)] -= dqdci; // dwdot[HO2]/d[H2O]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(112, 78, 78)] -= dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(113, 96, 96)] += dqdci;   // dwdot[H2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;  // dwdot[HO2]/dT

  // reaction 42: CH2 + OH <=> CH2O + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[7];
  k_f = 20000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[14] * ge[1] * inv_ge[7])
             : exp(-g_RT[1] + g_RT[4] + g_RT[7] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[7]) + (h_RT[1] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[4] -= q;  // OH
  wdot[7] -= q;  // CH2
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 127, 127)] -= dqdci; // dwdot[CH2]/d[H]
  J[jacobian_entry<Precond, Csr>(32, 251, 245)] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(79, 130, 130)] -= dqdci; // dwdot[CH2]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(127, 25, 25)] += dqdci;   // dwdot[H]/d[CH2]
  J[jacobian_entry<Precond, Csr>(130, 79, 79)] -= dqdci;   // dwdot[OH]/d[CH2]
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] -= dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(140, 257, 251)] += dqdci; // dwdot[CH2O]/d[CH2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(253, 32, 32)] += dqdci;   // dwdot[H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] -= dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(259, 140, 140)] -= dqdci; // dwdot[CH2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 43: CH2(S) + OH <=> CH2O + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[8];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[14] * ge[1] * inv_ge[8])
             : exp(-g_RT[1] + g_RT[4] + g_RT[8] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[8]) + (h_RT[1] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[4] -= q;  // OH
  wdot[8] -= q;  // CH2(S)
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(26, 145, 144)] -= dqdci; // dwdot[CH2(S)]/d[H]
  J[jacobian_entry<Precond, Csr>(32, 251, 245)] += dqdci; // dwdot[CH2O]/d[H]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(80, 148, 147)] -= dqdci; // dwdot[CH2(S)]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(145, 26, 26)] += dqdci; // dwdot[H]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(148, 80, 80)] -= dqdci; // dwdot[OH]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(158, 258, 252)] +=
    dqdci; // dwdot[CH2O]/d[CH2(S)]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(253, 32, 32)] += dqdci; // dwdot[H]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] -= dqdci; // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(260, 156, 155)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;   // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT; // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 44: CH3 + OH <=> CH2 + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[9];
  k_f = 56.0 * exp(1.6 * logT - (2727.44987156331) * invT);
  dlnkfdT = 1.6 * invT + (2727.44987156331) * invT2;
  // reverse
  phi_r = sc[5] * sc[7];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[9] * ge[7] * ge[5])
             : exp(g_RT[4] - g_RT[5] - g_RT[7] + g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[9]) + (h_RT[5] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q; // OH
  wdot[5] += q; // H2O
  wdot[7] += q; // CH2
  wdot[9] -= q; // CH3
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(79, 130, 130)] += dqdci; // dwdot[CH2]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 164, 163)] -= dqdci; // dwdot[CH3]/d[OH]
  dqdci = -k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;   // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;   // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(97, 131, 131)] += dqdci; // dwdot[CH2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(99, 165, 164)] -= dqdci; // dwdot[CH3]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(130, 79, 79)] -= dqdci;   // dwdot[OH]/d[CH2]
  J[jacobian_entry<Precond, Csr>(131, 97, 97)] += dqdci;   // dwdot[H2O]/d[CH2]
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] += dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(135, 167, 166)] -= dqdci; // dwdot[CH3]/d[CH2]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(166, 81, 81)] -= dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(167, 99, 99)] += dqdci;   // dwdot[H2O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(169, 135, 135)] += dqdci; // dwdot[CH2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] += dqdT;  // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT;  // dwdot[CH3]/dT

  // reaction 45: CH3 + OH <=> CH2(S) + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[9];
  k_f = 25010000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[8];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[9] * ge[8] * ge[5])
             : exp(g_RT[4] - g_RT[5] - g_RT[8] + g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[9]) + (h_RT[5] + h_RT[8]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q; // OH
  wdot[5] += q; // H2O
  wdot[8] += q; // CH2(S)
  wdot[9] -= q; // CH3
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(80, 148, 147)] += dqdci; // dwdot[CH2(S)]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 164, 163)] -= dqdci; // dwdot[CH3]/d[OH]
  dqdci = -k_r * sc[8];
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci; // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(98, 149, 148)] +=
    dqdci; // dwdot[CH2(S)]/d[H2O]
  J[jacobian_entry<Precond, Csr>(99, 165, 164)] -= dqdci; // dwdot[CH3]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(148, 80, 80)] -= dqdci; // dwdot[OH]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(149, 98, 98)] += dqdci; // dwdot[H2O]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] +=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(153, 168, 167)] -=
    dqdci; // dwdot[CH3]/d[CH2(S)]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(166, 81, 81)] -= dqdci; // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(167, 99, 99)] += dqdci; // dwdot[H2O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(170, 152, 151)] +=
    dqdci; // dwdot[CH2(S)]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] += dqdT;  // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT;  // dwdot[CH3]/dT

  // reaction 46: CH4 + OH <=> CH3 + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[10];
  k_f = 100.0 * exp(1.6 * logT - (1570.04494451615) * invT);
  dlnkfdT = 1.6 * invT + (1570.04494451615) * invT2;
  // reverse
  phi_r = sc[5] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[9] * ge[5] * inv_ge[10])
             : exp(g_RT[4] - g_RT[5] - g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[10]) + (h_RT[5] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q;  // OH
  wdot[5] += q;  // H2O
  wdot[9] += q;  // CH3
  wdot[10] -= q; // CH4
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 164, 163)] += dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(82, 182, 179)] -= dqdci; // dwdot[CH4]/d[OH]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;    // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;    // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(99, 165, 164)] += dqdci;  // dwdot[CH3]/d[H2O]
  J[jacobian_entry<Precond, Csr>(100, 183, 180)] -= dqdci; // dwdot[CH4]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(166, 81, 81)] -= dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(167, 99, 99)] += dqdci;   // dwdot[H2O]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] -= dqdci; // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(184, 82, 82)] -= dqdci;   // dwdot[OH]/d[CH4]
  J[jacobian_entry<Precond, Csr>(185, 100, 100)] += dqdci; // dwdot[H2O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] += dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] -= dqdT;  // dwdot[CH4]/dT

  // reaction 47: CO + OH <=> CO2 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[11];
  k_f = 47.6 * exp(1.228 * logT - (35.2253673449136) * invT);
  dlnkfdT = 1.228 * invT + (35.2253673449136) * invT2;
  // reverse
  phi_r = sc[1] * sc[12];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[11] * ge[12] * ge[1])
             : exp(-g_RT[1] + g_RT[4] + g_RT[11] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[11]) + (h_RT[1] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[4] -= q;  // OH
  wdot[11] -= q; // CO
  wdot[12] += q; // CO2
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] -= dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(29, 197, 191)] -= dqdci; // dwdot[CO]/d[H]
  J[jacobian_entry<Precond, Csr>(30, 215, 209)] += dqdci; // dwdot[CO2]/d[H]
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 200, 194)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(84, 218, 212)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(199, 29, 29)] += dqdci;   // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(202, 83, 83)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(210, 225, 219)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(217, 30, 30)] += dqdci;   // dwdot[H]/d[CO2]
  J[jacobian_entry<Precond, Csr>(220, 84, 84)] -= dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(227, 208, 202)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(228, 226, 220)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(318, 231, 225)] += dqdT;  // dwdot[CO2]/dT

  // reaction 48: HCO + OH <=> CO + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[13];
  k_f = 50000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[13] * ge[11] * ge[5])
             : exp(g_RT[4] - g_RT[5] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[13]) + (h_RT[5] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q;  // OH
  wdot[5] += q;  // H2O
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 200, 194)] += dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(85, 236, 230)] -= dqdci; // dwdot[HCO]/d[OH]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;    // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;    // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(101, 201, 195)] += dqdci; // dwdot[CO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(103, 237, 231)] -= dqdci; // dwdot[HCO]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(202, 83, 83)] -= dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(203, 101, 101)] += dqdci; // dwdot[H2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 243, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(238, 85, 85)] -= dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(239, 103, 103)] += dqdci; // dwdot[H2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(245, 209, 203)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 49: CH2O + OH <=> H2O + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[14];
  k_f = 3430.0 * exp(1.18 * logT - (-224.939131473948) * invT);
  dlnkfdT = 1.18 * invT + (-224.939131473948) * invT2;
  // reverse
  phi_r = sc[5] * sc[13];
  Kc =
    (kc_fast ? (inv_ge[4] * ge[13] * inv_ge[14] * ge[5])
             : exp(g_RT[4] - g_RT[5] - g_RT[13] + g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[14]) + (h_RT[5] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q;  // OH
  wdot[5] += q;  // H2O
  wdot[13] += q; // HCO
  wdot[14] -= q; // CH2O
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(85, 236, 230)] += dqdci; // dwdot[HCO]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] -= dqdci; // dwdot[CH2O]/d[OH]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;    // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;    // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(103, 237, 231)] += dqdci; // dwdot[HCO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(104, 255, 249)] -= dqdci; // dwdot[CH2O]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(238, 85, 85)] -= dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(239, 103, 103)] += dqdci; // dwdot[H2O]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(248, 263, 257)] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] -= dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(257, 104, 104)] += dqdci; // dwdot[H2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(265, 246, 240)] += dqdci; // dwdot[HCO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] -=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT; // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] -= dqdT; // dwdot[CH2O]/dT

  // reaction 50: CH2OH + OH <=> CH2O + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[4] * sc[15];
  k_f = 5000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[4] * inv_ge[15] * ge[14] * ge[5])
             : exp(g_RT[4] - g_RT[5] - g_RT[14] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[4] + h_RT[15]) + (h_RT[5] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] -= q;  // OH
  wdot[5] += q;  // H2O
  wdot[14] += q; // CH2O
  wdot[15] -= q; // CH2OH
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] -= dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(77, 94, 94)] += dqdci;   // dwdot[H2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] += dqdci; // dwdot[CH2O]/d[OH]
  J[jacobian_entry<Precond, Csr>(87, 272, 265)] -= dqdci; // dwdot[CH2OH]/d[OH]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(94, 77, 77)] -= dqdci;    // dwdot[OH]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci;    // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(104, 255, 249)] += dqdci; // dwdot[CH2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(105, 273, 266)] -=
    dqdci; // dwdot[CH2OH]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] -= dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(257, 104, 104)] += dqdci; // dwdot[H2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(267, 282, 270)] -=
    dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(274, 87, 87)] -= dqdci; // dwdot[OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(275, 105, 105)] +=
    dqdci; // dwdot[H2O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(284, 265, 259)] +=
    dqdci; // dwdot[CH2O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(285, 283, 271)] -=
    dqdci;                                              // dwdot[CH2OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] -= dqdT; // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT; // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] -= dqdT; // dwdot[CH2OH]/dT

  // reaction 51: CH2 + HO2 <=> CH2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[7];
  k_f = 20000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[4] * sc[14];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * ge[14] * inv_ge[7])
             : exp(-g_RT[4] + g_RT[6] + g_RT[7] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[7]) + (h_RT[4] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] += q;  // OH
  wdot[6] -= q;  // HO2
  wdot[7] -= q;  // CH2
  wdot[14] += q; // CH2O
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 112, 112)] -= dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(79, 130, 130)] -= dqdci; // dwdot[CH2]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(112, 78, 78)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(115, 132, 132)] -= dqdci; // dwdot[CH2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(122, 256, 250)] += dqdci; // dwdot[CH2O]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(130, 79, 79)] += dqdci;   // dwdot[OH]/d[CH2]
  J[jacobian_entry<Precond, Csr>(132, 115, 115)] -= dqdci; // dwdot[HO2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] -= dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(140, 257, 251)] += dqdci; // dwdot[CH2O]/d[CH2]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] += dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(258, 122, 122)] -= dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(259, 140, 140)] -= dqdci; // dwdot[CH2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 52: CH3 + HO2 <=> CH4 + O2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[9];
  k_f = 1000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[3] * sc[10];
  Kc =
    (kc_fast ? (ge[3] * inv_ge[6] * inv_ge[9] * ge[10])
             : exp(-g_RT[3] + g_RT[6] + g_RT[9] - g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[9]) + (h_RT[3] + h_RT[10]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] += q;  // O2
  wdot[6] -= q;  // HO2
  wdot[9] -= q;  // CH3
  wdot[10] += q; // CH4
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] += dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] -= dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(63, 163, 162)] -= dqdci; // dwdot[CH3]/d[O2]
  J[jacobian_entry<Precond, Csr>(64, 181, 178)] += dqdci; // dwdot[CH4]/d[O2]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] += dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(117, 166, 165)] -= dqdci; // dwdot[CH3]/d[HO2]
  J[jacobian_entry<Precond, Csr>(118, 184, 181)] += dqdci; // dwdot[CH4]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(165, 63, 63)] += dqdci;   // dwdot[O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(168, 117, 117)] -= dqdci; // dwdot[HO2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] += dqdci; // dwdot[CH4]/d[CH3]
  dqdci = -k_r * sc[3];
  J[jacobian_entry<Precond, Csr>(183, 64, 64)] += dqdci;   // dwdot[O2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(186, 118, 118)] -= dqdci; // dwdot[HO2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] -= dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] += dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] += dqdT;  // dwdot[CH4]/dT

  // reaction 53: CO + HO2 <=> CO2 + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[6] * sc[11];
  k_f = 150000000.0 * exp(-(11875.9809905709) * invT);
  dlnkfdT = (11875.9809905709) * invT2;
  // reverse
  phi_r = sc[4] * sc[12];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[6] * inv_ge[11] * ge[12])
             : exp(-g_RT[4] + g_RT[6] + g_RT[11] - g_RT[12]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[6] + h_RT[11]) + (h_RT[4] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[4] += q;  // OH
  wdot[6] -= q;  // HO2
  wdot[11] -= q; // CO
  wdot[12] += q; // CO2
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(78, 112, 112)] -= dqdci; // dwdot[HO2]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 200, 194)] -= dqdci; // dwdot[CO]/d[OH]
  J[jacobian_entry<Precond, Csr>(84, 218, 212)] += dqdci; // dwdot[CO2]/d[OH]
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(112, 78, 78)] += dqdci;   // dwdot[OH]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] -= dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(119, 202, 196)] -= dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(120, 220, 214)] += dqdci; // dwdot[CO2]/d[HO2]
  dqdci = +k_f * sc[6];
  J[jacobian_entry<Precond, Csr>(202, 83, 83)] += dqdci;   // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(204, 119, 119)] -= dqdci; // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(210, 225, 219)] += dqdci; // dwdot[CO2]/d[CO]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(220, 84, 84)] += dqdci;   // dwdot[OH]/d[CO2]
  J[jacobian_entry<Precond, Csr>(222, 120, 120)] -= dqdci; // dwdot[HO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(227, 208, 202)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(228, 226, 220)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] -= dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(318, 231, 225)] += dqdT;  // dwdot[CO2]/dT

  // reaction 54: CH2 + O2 <=> HCO + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[7];
  k_f = 13200000.0 * exp(-(754.829300248149) * invT);
  dlnkfdT = (754.829300248149) * invT2;
  // reverse
  phi_r = sc[4] * sc[13];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[3] * ge[13] * inv_ge[7])
             : exp(g_RT[3] - g_RT[4] + g_RT[7] - g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[7]) + (h_RT[4] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;  // O2
  wdot[4] += q;  // OH
  wdot[7] -= q;  // CH2
  wdot[13] += q; // HCO
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(58, 75, 75)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(61, 129, 129)] -= dqdci; // dwdot[CH2]/d[O2]
  J[jacobian_entry<Precond, Csr>(67, 235, 229)] += dqdci; // dwdot[HCO]/d[O2]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(75, 58, 58)] -= dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(79, 130, 130)] -= dqdci; // dwdot[CH2]/d[OH]
  J[jacobian_entry<Precond, Csr>(85, 236, 230)] += dqdci; // dwdot[HCO]/d[OH]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(129, 61, 61)] -= dqdci;   // dwdot[O2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(130, 79, 79)] += dqdci;   // dwdot[OH]/d[CH2]
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] -= dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(139, 239, 233)] += dqdci; // dwdot[HCO]/d[CH2]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(237, 67, 67)] -= dqdci;   // dwdot[O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(238, 85, 85)] += dqdci;   // dwdot[OH]/d[HCO]
  J[jacobian_entry<Precond, Csr>(241, 139, 139)] -= dqdci; // dwdot[CH2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT;  // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT;  // dwdot[HCO]/dT

  // reaction 55: CH2 + H2 <=> CH3 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[7];
  k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
  dlnkfdT = 2 * invT + (3638.27722719608) * invT2;
  // reverse
  phi_r = sc[1] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[9] * inv_ge[7] * ge[1])
             : exp(g_RT[0] - g_RT[1] + g_RT[7] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[7]) + (h_RT[1] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[1] += q; // H
  wdot[7] -= q; // CH2
  wdot[9] += q; // CH3
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;     // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(7, 126, 126)] -= dqdci; // dwdot[CH2]/d[H2]
  J[jacobian_entry<Precond, Csr>(9, 160, 159)] += dqdci; // dwdot[CH3]/d[H2]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] -= dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(25, 127, 127)] -= dqdci; // dwdot[CH2]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 161, 160)] += dqdci; // dwdot[CH3]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(126, 7, 7)] -= dqdci;     // dwdot[H2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(127, 25, 25)] += dqdci;   // dwdot[H]/d[CH2]
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] -= dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(135, 167, 166)] += dqdci; // dwdot[CH3]/d[CH2]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(162, 9, 9)] -= dqdci;     // dwdot[H2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(163, 27, 27)] += dqdci;   // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(169, 135, 135)] -= dqdci; // dwdot[CH2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] -= dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT;  // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT;  // dwdot[CH3]/dT

  // reaction 56: CH2 + CH4 <=> 2 CH3
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[7] * sc[10];
  k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
  dlnkfdT = 2 * invT + (4161.62554203479) * invT2;
  // reverse
  phi_r = (sc[9] * sc[9]);
  Kc =
    (kc_fast ? (ge[9] * ge[9] * inv_ge[7] * inv_ge[10])
             : exp(g_RT[7] - 2.000000 * g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[7] + h_RT[10]) + (2.000000 * h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] -= q;     // CH2
  wdot[9] += 2 * q; // CH3
  wdot[10] -= q;    // CH4
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] -= dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(135, 167, 166)] +=
    2 * dqdci;                                             // dwdot[CH3]/d[CH2]
  J[jacobian_entry<Precond, Csr>(136, 185, 182)] -= dqdci; // dwdot[CH4]/d[CH2]
  dqdci = -k_r * 2.000000 * sc[9];
  J[jacobian_entry<Precond, Csr>(169, 135, 135)] -= dqdci; // dwdot[CH2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] +=
    2 * dqdci;                                             // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] -= dqdci; // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[7];
  J[jacobian_entry<Precond, Csr>(187, 136, 136)] -= dqdci; // dwdot[CH2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] +=
    2 * dqdci;                                             // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] -= dqdT;  // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += 2 * dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] -= dqdT;     // dwdot[CH4]/dT

  // reaction 57: CH2(S) + N2 <=> CH2 + N2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[8] * sc[16];
  k_f = 15000000.0 * exp(-(301.93172009926) * invT);
  dlnkfdT = (301.93172009926) * invT2;
  // reverse
  phi_r = sc[7] * sc[16];
  Kc = (kc_fast ? (ge[7] * inv_ge[8]) : exp(-g_RT[7] + g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[8] + h_RT[16]) + (h_RT[7] + h_RT[16]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] += q; // CH2
  wdot[8] -= q; // CH2(S)
  dqdci = -k_r * sc[16];
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] += dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(134, 150, 149)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[16];
  J[jacobian_entry<Precond, Csr>(151, 134, 134)] +=
    dqdci; // dwdot[CH2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  dqdci = +k_f * sc[8] - k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(295, 142, 141)] += dqdci; // dwdot[CH2]/d[N2]
  J[jacobian_entry<Precond, Csr>(296, 158, 157)] -=
    dqdci;                                                // dwdot[CH2(S)]/d[N2]
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] += dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 58: CH2(S) + O2 <=> CO + H + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[8];
  k_f = 28000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[4] * sc[11];
  Kc =
    refC * (kc_fast ? (ge[4] * inv_ge[3] * ge[11] * ge[1] * inv_ge[8])
                    : exp(-g_RT[1] + g_RT[3] - g_RT[4] + g_RT[8] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[3] + h_RT[8]) + (h_RT[1] + h_RT[4] + h_RT[11]) - 1.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[1] += q;  // H
  wdot[3] -= q;  // O2
  wdot[4] += q;  // OH
  wdot[8] -= q;  // CH2(S)
  wdot[11] += q; // CO
  dqdci = -k_r * sc[4] * sc[11];
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(21, 55, 55)] -= dqdci;   // dwdot[O2]/d[H]
  J[jacobian_entry<Precond, Csr>(22, 73, 73)] += dqdci;   // dwdot[OH]/d[H]
  J[jacobian_entry<Precond, Csr>(26, 145, 144)] -= dqdci; // dwdot[CH2(S)]/d[H]
  J[jacobian_entry<Precond, Csr>(29, 197, 191)] += dqdci; // dwdot[CO]/d[H]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(55, 21, 21)] += dqdci;   // dwdot[H]/d[O2]
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(58, 75, 75)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(62, 147, 146)] -= dqdci; // dwdot[CH2(S)]/d[O2]
  J[jacobian_entry<Precond, Csr>(65, 199, 193)] += dqdci; // dwdot[CO]/d[O2]
  dqdci = -k_r * sc[1] * sc[11];
  J[jacobian_entry<Precond, Csr>(73, 22, 22)] += dqdci;   // dwdot[H]/d[OH]
  J[jacobian_entry<Precond, Csr>(75, 58, 58)] -= dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(80, 148, 147)] -= dqdci; // dwdot[CH2(S)]/d[OH]
  J[jacobian_entry<Precond, Csr>(83, 200, 194)] += dqdci; // dwdot[CO]/d[OH]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(145, 26, 26)] += dqdci; // dwdot[H]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(147, 62, 62)] -= dqdci; // dwdot[O2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(148, 80, 80)] += dqdci; // dwdot[OH]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(155, 204, 198)] +=
    dqdci; // dwdot[CO]/d[CH2(S)]
  dqdci = -k_r * sc[1] * sc[4];
  J[jacobian_entry<Precond, Csr>(199, 29, 29)] += dqdci; // dwdot[H]/d[CO]
  J[jacobian_entry<Precond, Csr>(201, 65, 65)] -= dqdci; // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(202, 83, 83)] += dqdci; // dwdot[OH]/d[CO]
  J[jacobian_entry<Precond, Csr>(206, 154, 153)] -=
    dqdci; // dwdot[CH2(S)]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;    // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT;  // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT

  // reaction 59: CH2(S) + O2 <=> CO + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[8];
  k_f = 12000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[11] * ge[5] * inv_ge[8])
             : exp(g_RT[3] - g_RT[5] + g_RT[8] - g_RT[11]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[8]) + (h_RT[5] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;  // O2
  wdot[5] += q;  // H2O
  wdot[8] -= q;  // CH2(S)
  wdot[11] += q; // CO
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(59, 93, 93)] += dqdci;   // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(62, 147, 146)] -= dqdci; // dwdot[CH2(S)]/d[O2]
  J[jacobian_entry<Precond, Csr>(65, 199, 193)] += dqdci; // dwdot[CO]/d[O2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(93, 59, 59)] -= dqdci; // dwdot[O2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(95, 95, 95)] += dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(98, 149, 148)] -=
    dqdci; // dwdot[CH2(S)]/d[H2O]
  J[jacobian_entry<Precond, Csr>(101, 201, 195)] += dqdci; // dwdot[CO]/d[H2O]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(147, 62, 62)] -= dqdci; // dwdot[O2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(149, 98, 98)] += dqdci; // dwdot[H2O]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(155, 204, 198)] +=
    dqdci; // dwdot[CO]/d[CH2(S)]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(201, 65, 65)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(203, 101, 101)] += dqdci; // dwdot[H2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(206, 154, 153)] -=
    dqdci; // dwdot[CH2(S)]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(311, 107, 107)] += dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT;  // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT

  // reaction 60: CH2(S) + H2 <=> CH3 + H
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[8];
  k_f = 70000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[1] * sc[9];
  Kc =
    (kc_fast ? (inv_ge[0] * ge[9] * inv_ge[8] * ge[1])
             : exp(g_RT[0] - g_RT[1] + g_RT[8] - g_RT[9]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[0] + h_RT[8]) + (h_RT[1] + h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q; // H2
  wdot[1] += q; // H
  wdot[8] -= q; // CH2(S)
  wdot[9] += q; // CH3
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;     // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(1, 18, 18)] += dqdci;   // dwdot[H]/d[H2]
  J[jacobian_entry<Precond, Csr>(8, 144, 143)] -= dqdci; // dwdot[CH2(S)]/d[H2]
  J[jacobian_entry<Precond, Csr>(9, 160, 159)] += dqdci; // dwdot[CH3]/d[H2]
  dqdci = -k_r * sc[9];
  J[jacobian_entry<Precond, Csr>(18, 1, 1)] -= dqdci;     // dwdot[H2]/d[H]
  J[jacobian_entry<Precond, Csr>(19, 19, 19)] += dqdci;   // dwdot[H]/d[H]
  J[jacobian_entry<Precond, Csr>(26, 145, 144)] -= dqdci; // dwdot[CH2(S)]/d[H]
  J[jacobian_entry<Precond, Csr>(27, 161, 160)] += dqdci; // dwdot[CH3]/d[H]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(144, 8, 8)] -= dqdci;   // dwdot[H2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(145, 26, 26)] += dqdci; // dwdot[H]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(153, 168, 167)] +=
    dqdci; // dwdot[CH3]/d[CH2(S)]
  dqdci = -k_r * sc[1];
  J[jacobian_entry<Precond, Csr>(162, 9, 9)] -= dqdci;   // dwdot[H2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(163, 27, 27)] += dqdci; // dwdot[H]/d[CH3]
  J[jacobian_entry<Precond, Csr>(170, 152, 151)] -=
    dqdci; // dwdot[CH2(S)]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] += dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(306, 17, 17)] -= dqdT;    // dwdot[H2]/dT
  J[jacobian_entry<Precond, Csr>(307, 35, 35)] += dqdT;    // dwdot[H]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT;  // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += dqdT;  // dwdot[CH3]/dT

  // reaction 61: CH2(S) + H2O <=> CH2 + H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[5] * sc[8];
  k_f = 30000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[5] * sc[7];
  Kc = (kc_fast ? (ge[7] * inv_ge[8]) : exp(-g_RT[7] + g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[5] + h_RT[8]) + (h_RT[5] + h_RT[7]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] += q; // CH2
  wdot[8] -= q; // CH2(S)
  dqdci = +k_f * sc[8] - k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(97, 131, 131)] += dqdci; // dwdot[CH2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(98, 149, 148)] -=
    dqdci; // dwdot[CH2(S)]/d[H2O]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] += dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(134, 150, 149)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[5];
  J[jacobian_entry<Precond, Csr>(151, 134, 134)] +=
    dqdci; // dwdot[CH2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] += dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 62: CH2(S) + CH4 <=> 2 CH3
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[8] * sc[10];
  k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
  dlnkfdT = (-286.835134094297) * invT2;
  // reverse
  phi_r = (sc[9] * sc[9]);
  Kc =
    (kc_fast ? (ge[9] * ge[9] * inv_ge[8] * inv_ge[10])
             : exp(g_RT[8] - 2.000000 * g_RT[9] + g_RT[10]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[8] + h_RT[10]) + (2.000000 * h_RT[9]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[8] -= q;     // CH2(S)
  wdot[9] += 2 * q; // CH3
  wdot[10] -= q;    // CH4
  dqdci = +k_f * sc[10];
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(153, 168, 167)] +=
    2 * dqdci; // dwdot[CH3]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(154, 186, 183)] -=
    dqdci; // dwdot[CH4]/d[CH2(S)]
  dqdci = -k_r * 2.000000 * sc[9];
  J[jacobian_entry<Precond, Csr>(170, 152, 151)] -=
    dqdci; // dwdot[CH2(S)]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] +=
    2 * dqdci;                                             // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] -= dqdci; // dwdot[CH4]/d[CH3]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(188, 153, 152)] -=
    dqdci; // dwdot[CH2(S)]/d[CH4]
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] +=
    2 * dqdci;                                             // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] -= dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT;  // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] += 2 * dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] -= dqdT;     // dwdot[CH4]/dT

  // reaction 63: CH2(S) + CO <=> CH2 + CO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[8] * sc[11];
  k_f = 9000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[7] * sc[11];
  Kc = (kc_fast ? (ge[7] * inv_ge[8]) : exp(-g_RT[7] + g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[8] + h_RT[11]) + (h_RT[7] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] += q; // CH2
  wdot[8] -= q; // CH2(S)
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] += dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(134, 150, 149)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[11];
  J[jacobian_entry<Precond, Csr>(151, 134, 134)] +=
    dqdci; // dwdot[CH2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  dqdci = +k_f * sc[8] - k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(205, 137, 137)] += dqdci; // dwdot[CH2]/d[CO]
  J[jacobian_entry<Precond, Csr>(206, 154, 153)] -=
    dqdci;                                                // dwdot[CH2(S)]/d[CO]
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] += dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 64: CH2(S) + CO2 <=> CH2 + CO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[8] * sc[12];
  k_f = 7000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[7] * sc[12];
  Kc = (kc_fast ? (ge[7] * inv_ge[8]) : exp(-g_RT[7] + g_RT[8]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[8] + h_RT[12]) + (h_RT[7] + h_RT[12]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[7] += q; // CH2
  wdot[8] -= q; // CH2(S)
  dqdci = -k_r * sc[12];
  J[jacobian_entry<Precond, Csr>(133, 133, 133)] += dqdci; // dwdot[CH2]/d[CH2]
  J[jacobian_entry<Precond, Csr>(134, 150, 149)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2]
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(151, 134, 134)] +=
    dqdci; // dwdot[CH2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  dqdci = +k_f * sc[8] - k_r * sc[7];
  J[jacobian_entry<Precond, Csr>(223, 138, 138)] += dqdci; // dwdot[CH2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(224, 155, 154)] -=
    dqdci; // dwdot[CH2(S)]/d[CO2]
  J[jacobian_entry<Precond, Csr>(313, 143, 142)] += dqdT; // dwdot[CH2]/dT
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT; // dwdot[CH2(S)]/dT

  // reaction 65: CH2(S) + CO2 <=> CH2O + CO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[8] * sc[12];
  k_f = 14000000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[11] * sc[14];
  Kc =
    (kc_fast ? (ge[11] * inv_ge[12] * inv_ge[8] * ge[14])
             : exp(g_RT[8] - g_RT[11] + g_RT[12] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[8] + h_RT[12]) + (h_RT[11] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[8] -= q;  // CH2(S)
  wdot[11] += q; // CO
  wdot[12] -= q; // CO2
  wdot[14] += q; // CH2O
  dqdci = +k_f * sc[12];
  J[jacobian_entry<Precond, Csr>(152, 151, 150)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(155, 204, 198)] +=
    dqdci; // dwdot[CO]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(156, 222, 216)] -=
    dqdci; // dwdot[CO2]/d[CH2(S)]
  J[jacobian_entry<Precond, Csr>(158, 258, 252)] +=
    dqdci; // dwdot[CH2O]/d[CH2(S)]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(206, 154, 153)] -=
    dqdci; // dwdot[CH2(S)]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(210, 225, 219)] -= dqdci; // dwdot[CO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(212, 261, 255)] += dqdci; // dwdot[CH2O]/d[CO]
  dqdci = +k_f * sc[8];
  J[jacobian_entry<Precond, Csr>(224, 155, 154)] -=
    dqdci; // dwdot[CH2(S)]/d[CO2]
  J[jacobian_entry<Precond, Csr>(227, 208, 202)] += dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(228, 226, 220)] -= dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(230, 262, 256)] += dqdci; // dwdot[CH2O]/d[CO2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(260, 156, 155)] -=
    dqdci; // dwdot[CH2(S)]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(263, 210, 204)] += dqdci; // dwdot[CO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(264, 228, 222)] -= dqdci; // dwdot[CO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(314, 159, 158)] -= dqdT; // dwdot[CH2(S)]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT; // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(318, 231, 225)] -= dqdT; // dwdot[CO2]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 66: CH3 + O2 <=> CH2O + OH
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[9];
  k_f = 36000.0 * exp(-(4498.78262947897) * invT);
  dlnkfdT = (4498.78262947897) * invT2;
  // reverse
  phi_r = sc[4] * sc[14];
  Kc =
    (kc_fast ? (ge[4] * inv_ge[3] * inv_ge[9] * ge[14])
             : exp(g_RT[3] - g_RT[4] + g_RT[9] - g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[9]) + (h_RT[4] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;  // O2
  wdot[4] += q;  // OH
  wdot[9] -= q;  // CH3
  wdot[14] += q; // CH2O
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(58, 75, 75)] += dqdci;   // dwdot[OH]/d[O2]
  J[jacobian_entry<Precond, Csr>(63, 163, 162)] -= dqdci; // dwdot[CH3]/d[O2]
  J[jacobian_entry<Precond, Csr>(68, 253, 247)] += dqdci; // dwdot[CH2O]/d[O2]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(75, 58, 58)] -= dqdci;   // dwdot[O2]/d[OH]
  J[jacobian_entry<Precond, Csr>(76, 76, 76)] += dqdci;   // dwdot[OH]/d[OH]
  J[jacobian_entry<Precond, Csr>(81, 164, 163)] -= dqdci; // dwdot[CH3]/d[OH]
  J[jacobian_entry<Precond, Csr>(86, 254, 248)] += dqdci; // dwdot[CH2O]/d[OH]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(165, 63, 63)] -= dqdci;   // dwdot[O2]/d[CH3]
  J[jacobian_entry<Precond, Csr>(166, 81, 81)] += dqdci;   // dwdot[OH]/d[CH3]
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(176, 259, 253)] += dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = -k_r * sc[4];
  J[jacobian_entry<Precond, Csr>(255, 68, 68)] -= dqdci;   // dwdot[O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(256, 86, 86)] += dqdci;   // dwdot[OH]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(261, 174, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;   // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(310, 89, 89)] += dqdT;   // dwdot[OH]/dT
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT

  // reaction 67: CH3 + HCO <=> CH4 + CO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[9] * sc[13];
  k_f = 26480000.0;
  dlnkfdT = 0.0;
  // reverse
  phi_r = sc[10] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[13] * ge[10] * inv_ge[9] * ge[11])
             : exp(g_RT[9] - g_RT[10] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[9] + h_RT[13]) + (h_RT[10] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[9] -= q;  // CH3
  wdot[10] += q; // CH4
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] += dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(173, 205, 199)] += dqdci; // dwdot[CO]/d[CH3]
  J[jacobian_entry<Precond, Csr>(175, 241, 235)] -= dqdci; // dwdot[HCO]/d[CH3]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] -= dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(191, 206, 200)] += dqdci; // dwdot[CO]/d[CH4]
  J[jacobian_entry<Precond, Csr>(193, 242, 236)] -= dqdci; // dwdot[HCO]/d[CH4]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(207, 171, 170)] -= dqdci; // dwdot[CH3]/d[CO]
  J[jacobian_entry<Precond, Csr>(208, 189, 186)] += dqdci; // dwdot[CH4]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 243, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(243, 173, 171)] -= dqdci; // dwdot[CH3]/d[HCO]
  J[jacobian_entry<Precond, Csr>(244, 191, 187)] += dqdci; // dwdot[CH4]/d[HCO]
  J[jacobian_entry<Precond, Csr>(245, 209, 203)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT;  // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] += dqdT;  // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 68: CH2O + CH3 <=> CH4 + HCO
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[9] * sc[14];
  k_f = 0.00332 * exp(2.81 * logT - (2948.86646630277) * invT);
  dlnkfdT = 2.81 * invT + (2948.86646630277) * invT2;
  // reverse
  phi_r = sc[10] * sc[13];
  Kc =
    (kc_fast ? (ge[13] * inv_ge[9] * inv_ge[14] * ge[10])
             : exp(g_RT[9] - g_RT[10] - g_RT[13] + g_RT[14]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[9] + h_RT[14]) + (h_RT[10] + h_RT[13]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[9] -= q;  // CH3
  wdot[10] += q; // CH4
  wdot[13] += q; // HCO
  wdot[14] -= q; // CH2O
  dqdci = +k_f * sc[14];
  J[jacobian_entry<Precond, Csr>(171, 169, 168)] -= dqdci; // dwdot[CH3]/d[CH3]
  J[jacobian_entry<Precond, Csr>(172, 187, 184)] += dqdci; // dwdot[CH4]/d[CH3]
  J[jacobian_entry<Precond, Csr>(175, 241, 235)] += dqdci; // dwdot[HCO]/d[CH3]
  J[jacobian_entry<Precond, Csr>(176, 259, 253)] -= dqdci; // dwdot[CH2O]/d[CH3]
  dqdci = -k_r * sc[13];
  J[jacobian_entry<Precond, Csr>(189, 170, 169)] -= dqdci; // dwdot[CH3]/d[CH4]
  J[jacobian_entry<Precond, Csr>(190, 188, 185)] += dqdci; // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(193, 242, 236)] += dqdci; // dwdot[HCO]/d[CH4]
  J[jacobian_entry<Precond, Csr>(194, 260, 254)] -= dqdci; // dwdot[CH2O]/d[CH4]
  dqdci = -k_r * sc[10];
  J[jacobian_entry<Precond, Csr>(243, 173, 171)] -= dqdci; // dwdot[CH3]/d[HCO]
  J[jacobian_entry<Precond, Csr>(244, 191, 187)] += dqdci; // dwdot[CH4]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] += dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(248, 263, 257)] -= dqdci; // dwdot[CH2O]/d[HCO]
  dqdci = +k_f * sc[9];
  J[jacobian_entry<Precond, Csr>(261, 174, 172)] -= dqdci; // dwdot[CH3]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(262, 192, 188)] += dqdci; // dwdot[CH4]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(265, 246, 240)] += dqdci; // dwdot[HCO]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] -=
    dqdci;                                                // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(315, 177, 174)] -= dqdT; // dwdot[CH3]/dT
  J[jacobian_entry<Precond, Csr>(316, 195, 189)] += dqdT; // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] += dqdT; // dwdot[HCO]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] -= dqdT; // dwdot[CH2O]/dT

  // reaction 71: HCO + O2 <=> CO + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[13];
  k_f = 7600000.0 * exp(-(201.287813399506) * invT);
  dlnkfdT = (201.287813399506) * invT2;
  // reverse
  phi_r = sc[6] * sc[11];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[13] * ge[11])
             : exp(g_RT[3] - g_RT[6] - g_RT[11] + g_RT[13]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[13]) + (h_RT[6] + h_RT[11]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[11] += q; // CO
  wdot[13] -= q; // HCO
  dqdci = +k_f * sc[13];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(65, 199, 193)] += dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(67, 235, 229)] -= dqdci; // dwdot[HCO]/d[O2]
  dqdci = -k_r * sc[11];
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(119, 202, 196)] += dqdci; // dwdot[CO]/d[HO2]
  J[jacobian_entry<Precond, Csr>(121, 238, 232)] -= dqdci; // dwdot[HCO]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(201, 65, 65)] -= dqdci;   // dwdot[O2]/d[CO]
  J[jacobian_entry<Precond, Csr>(204, 119, 119)] += dqdci; // dwdot[HO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(209, 207, 201)] += dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(211, 243, 237)] -= dqdci; // dwdot[HCO]/d[CO]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(237, 67, 67)] -= dqdci;   // dwdot[O2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(240, 121, 121)] += dqdci; // dwdot[HO2]/d[HCO]
  J[jacobian_entry<Precond, Csr>(245, 209, 203)] += dqdci; // dwdot[CO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(247, 245, 239)] -= dqdci; // dwdot[HCO]/d[HCO]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT;    // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT;  // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(317, 213, 207)] += dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(319, 249, 243)] -= dqdT;  // dwdot[HCO]/dT

  // reaction 72: CH2OH + O2 <=> CH2O + HO2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[3] * sc[15];
  k_f = 18000000.0 * exp(-(452.897580148889) * invT);
  dlnkfdT = (452.897580148889) * invT2;
  // reverse
  phi_r = sc[6] * sc[14];
  Kc =
    (kc_fast ? (inv_ge[3] * ge[6] * inv_ge[15] * ge[14])
             : exp(g_RT[3] - g_RT[6] - g_RT[14] + g_RT[15]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[3] + h_RT[15]) + (h_RT[6] + h_RT[14]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[3] -= q;  // O2
  wdot[6] += q;  // HO2
  wdot[14] += q; // CH2O
  wdot[15] -= q; // CH2OH
  dqdci = +k_f * sc[15];
  J[jacobian_entry<Precond, Csr>(57, 57, 57)] -= dqdci;   // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(60, 111, 111)] += dqdci; // dwdot[HO2]/d[O2]
  J[jacobian_entry<Precond, Csr>(68, 253, 247)] += dqdci; // dwdot[CH2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(69, 271, 264)] -= dqdci; // dwdot[CH2OH]/d[O2]
  dqdci = -k_r * sc[14];
  J[jacobian_entry<Precond, Csr>(111, 60, 60)] -= dqdci;   // dwdot[O2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(114, 114, 114)] += dqdci; // dwdot[HO2]/d[HO2]
  J[jacobian_entry<Precond, Csr>(122, 256, 250)] += dqdci; // dwdot[CH2O]/d[HO2]
  J[jacobian_entry<Precond, Csr>(123, 274, 267)] -=
    dqdci; // dwdot[CH2OH]/d[HO2]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(255, 68, 68)] -= dqdci;   // dwdot[O2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(258, 122, 122)] += dqdci; // dwdot[HO2]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(266, 264, 258)] +=
    dqdci; // dwdot[CH2O]/d[CH2O]
  J[jacobian_entry<Precond, Csr>(267, 282, 270)] -=
    dqdci; // dwdot[CH2OH]/d[CH2O]
  dqdci = +k_f * sc[3];
  J[jacobian_entry<Precond, Csr>(273, 69, 69)] -= dqdci; // dwdot[O2]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(276, 123, 123)] +=
    dqdci; // dwdot[HO2]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(284, 265, 259)] +=
    dqdci; // dwdot[CH2O]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(285, 283, 271)] -=
    dqdci;                                              // dwdot[CH2OH]/d[CH2OH]
  J[jacobian_entry<Precond, Csr>(309, 71, 71)] -= dqdT; // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(312, 125, 125)] += dqdT; // dwdot[HO2]/dT
  J[jacobian_entry<Precond, Csr>(320, 267, 260)] += dqdT; // dwdot[CH2O]/dT
  J[jacobian_entry<Precond, Csr>(321, 285, 272)] -= dqdT; // dwdot[CH2OH]/dT

  amrex::Real c_R[17], dcRdT[17], e_RT[17];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 17; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 17; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[17];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[35];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[53];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[71];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[89];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[107];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[125];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[142];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[158];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[174];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[189];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[207];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[225];
      dehmixdT += invT * (c_R[13] - eh_RT[13]) * wdot[13] + eh_RT[13] * J[243];
      dehmixdT += invT * (c_R[14] - eh_RT[14]) * wdot[14] + eh_RT[14] * J[260];
      dehmixdT += invT * (c_R[15] - eh_RT[15]) * wdot[15] + eh_RT[15] * J[272];
      dehmixdT += invT * (c_R[16] - eh_RT[16]) * wdot[16] + eh_RT[16] * J[274];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[17];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[35];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[53];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[71];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[89];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[107];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[125];
      dehmixdT += invT * (c_R[7] - eh_RT[7]) * wdot[7] + eh_RT[7] * J[143];
      dehmixdT += invT * (c_R[8] - eh_RT[8]) * wdot[8] + eh_RT[8] * J[159];
      dehmixdT += invT * (c_R[9] - eh_RT[9]) * wdot[9] + eh_RT[9] * J[177];
      dehmixdT += invT * (c_R[10] - eh_RT[10]) * wdot[10] + eh_RT[10] * J[195];
      dehmixdT += invT * (c_R[11] - eh_RT[11]) * wdot[11] + eh_RT[11] * J[213];
      dehmixdT += invT * (c_R[12] - eh_RT[12]) * wdot[12] + eh_RT[12] * J[231];
      dehmixdT += invT * (c_R[13] - eh_RT[13]) * wdot[13] + eh_RT[13] * J[249];
      dehmixdT += invT * (c_R[14] - eh_RT[14]) * wdot[14] + eh_RT[14] * J[267];
      dehmixdT += invT * (c_R[15] - eh_RT[15]) * wdot[15] + eh_RT[15] * J[285];
      dehmixdT += invT * (c_R[16] - eh_RT[16]) * wdot[16] + eh_RT[16] * J[287];
    }
  } else {
    for (int k = 0; k < 17; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[306 + k];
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
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[54];
      dehmixdc += eh_RT[4] * J[72];
      dehmixdc += eh_RT[5] * J[90];
      dehmixdc += eh_RT[6] * J[108];
      dehmixdc += eh_RT[7] * J[126];
      dehmixdc += eh_RT[8] * J[143];
      dehmixdc += eh_RT[9] * J[159];
      dehmixdc += eh_RT[10] * J[175];
      dehmixdc += eh_RT[11] * J[190];
      dehmixdc += eh_RT[12] * J[208];
      dehmixdc += eh_RT[13] * J[226];
      dehmixdc += eh_RT[14] * J[244];
      dehmixdc += eh_RT[15] * J[261];
      J[275] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[55];
      dehmixdc += eh_RT[4] * J[73];
      dehmixdc += eh_RT[5] * J[91];
      dehmixdc += eh_RT[6] * J[109];
      dehmixdc += eh_RT[7] * J[127];
      dehmixdc += eh_RT[8] * J[144];
      dehmixdc += eh_RT[9] * J[160];
      dehmixdc += eh_RT[10] * J[176];
      dehmixdc += eh_RT[11] * J[191];
      dehmixdc += eh_RT[12] * J[209];
      dehmixdc += eh_RT[13] * J[227];
      dehmixdc += eh_RT[14] * J[245];
      dehmixdc += eh_RT[15] * J[262];
      J[276] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[38];
      dehmixdc += eh_RT[3] * J[56];
      dehmixdc += eh_RT[4] * J[74];
      dehmixdc += eh_RT[5] * J[92];
      dehmixdc += eh_RT[6] * J[110];
      dehmixdc += eh_RT[7] * J[128];
      dehmixdc += eh_RT[8] * J[145];
      dehmixdc += eh_RT[9] * J[161];
      dehmixdc += eh_RT[10] * J[177];
      dehmixdc += eh_RT[11] * J[192];
      dehmixdc += eh_RT[12] * J[210];
      dehmixdc += eh_RT[13] * J[228];
      dehmixdc += eh_RT[14] * J[246];
      dehmixdc += eh_RT[15] * J[263];
      J[277] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[39];
      dehmixdc += eh_RT[3] * J[57];
      dehmixdc += eh_RT[4] * J[75];
      dehmixdc += eh_RT[5] * J[93];
      dehmixdc += eh_RT[6] * J[111];
      dehmixdc += eh_RT[7] * J[129];
      dehmixdc += eh_RT[8] * J[146];
      dehmixdc += eh_RT[9] * J[162];
      dehmixdc += eh_RT[10] * J[178];
      dehmixdc += eh_RT[11] * J[193];
      dehmixdc += eh_RT[12] * J[211];
      dehmixdc += eh_RT[13] * J[229];
      dehmixdc += eh_RT[14] * J[247];
      dehmixdc += eh_RT[15] * J[264];
      J[278] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[40];
      dehmixdc += eh_RT[3] * J[58];
      dehmixdc += eh_RT[4] * J[76];
      dehmixdc += eh_RT[5] * J[94];
      dehmixdc += eh_RT[6] * J[112];
      dehmixdc += eh_RT[7] * J[130];
      dehmixdc += eh_RT[8] * J[147];
      dehmixdc += eh_RT[9] * J[163];
      dehmixdc += eh_RT[10] * J[179];
      dehmixdc += eh_RT[11] * J[194];
      dehmixdc += eh_RT[12] * J[212];
      dehmixdc += eh_RT[13] * J[230];
      dehmixdc += eh_RT[14] * J[248];
      dehmixdc += eh_RT[15] * J[265];
      J[279] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[41];
      dehmixdc += eh_RT[3] * J[59];
      dehmixdc += eh_RT[4] * J[77];
      dehmixdc += eh_RT[5] * J[95];
      dehmixdc += eh_RT[6] * J[113];
      dehmixdc += eh_RT[7] * J[131];
      dehmixdc += eh_RT[8] * J[148];
      dehmixdc += eh_RT[9] * J[164];
      dehmixdc += eh_RT[10] * J[180];
      dehmixdc += eh_RT[11] * J[195];
      dehmixdc += eh_RT[12] * J[213];
      dehmixdc += eh_RT[13] * J[231];
      dehmixdc += eh_RT[14] * J[249];
      dehmixdc += eh_RT[15] * J[266];
      J[280] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[42];
      dehmixdc += eh_RT[3] * J[60];
      dehmixdc += eh_RT[4] * J[78];
      dehmixdc += eh_RT[5] * J[96];
      dehmixdc += eh_RT[6] * J[114];
      dehmixdc += eh_RT[7] * J[132];
      dehmixdc += eh_RT[9] * J[165];
      dehmixdc += eh_RT[10] * J[181];
      dehmixdc += eh_RT[11] * J[196];
      dehmixdc += eh_RT[12] * J[214];
      dehmixdc += eh_RT[13] * J[232];
      dehmixdc += eh_RT[14] * J[250];
      dehmixdc += eh_RT[15] * J[267];
      J[281] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[2] * J[43];
      dehmixdc += eh_RT[3] * J[61];
      dehmixdc += eh_RT[4] * J[79];
      dehmixdc += eh_RT[5] * J[97];
      dehmixdc += eh_RT[6] * J[115];
      dehmixdc += eh_RT[7] * J[133];
      dehmixdc += eh_RT[8] * J[149];
      dehmixdc += eh_RT[9] * J[166];
      dehmixdc += eh_RT[10] * J[182];
      dehmixdc += eh_RT[11] * J[197];
      dehmixdc += eh_RT[12] * J[215];
      dehmixdc += eh_RT[13] * J[233];
      dehmixdc += eh_RT[14] * J[251];
      J[282] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[2] * J[44];
      dehmixdc += eh_RT[3] * J[62];
      dehmixdc += eh_RT[4] * J[80];
      dehmixdc += eh_RT[5] * J[98];
      dehmixdc += eh_RT[6] * J[116];
      dehmixdc += eh_RT[7] * J[134];
      dehmixdc += eh_RT[8] * J[150];
      dehmixdc += eh_RT[9] * J[167];
      dehmixdc += eh_RT[10] * J[183];
      dehmixdc += eh_RT[11] * J[198];
      dehmixdc += eh_RT[12] * J[216];
      dehmixdc += eh_RT[13] * J[234];
      dehmixdc += eh_RT[14] * J[252];
      dehmixdc += eh_RT[15] * J[268];
      J[283] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[27];
      dehmixdc += eh_RT[2] * J[45];
      dehmixdc += eh_RT[3] * J[63];
      dehmixdc += eh_RT[4] * J[81];
      dehmixdc += eh_RT[5] * J[99];
      dehmixdc += eh_RT[6] * J[117];
      dehmixdc += eh_RT[7] * J[135];
      dehmixdc += eh_RT[8] * J[151];
      dehmixdc += eh_RT[9] * J[168];
      dehmixdc += eh_RT[10] * J[184];
      dehmixdc += eh_RT[11] * J[199];
      dehmixdc += eh_RT[12] * J[217];
      dehmixdc += eh_RT[13] * J[235];
      dehmixdc += eh_RT[14] * J[253];
      dehmixdc += eh_RT[15] * J[269];
      J[284] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[28];
      dehmixdc += eh_RT[2] * J[46];
      dehmixdc += eh_RT[3] * J[64];
      dehmixdc += eh_RT[4] * J[82];
      dehmixdc += eh_RT[5] * J[100];
      dehmixdc += eh_RT[6] * J[118];
      dehmixdc += eh_RT[7] * J[136];
      dehmixdc += eh_RT[8] * J[152];
      dehmixdc += eh_RT[9] * J[169];
      dehmixdc += eh_RT[10] * J[185];
      dehmixdc += eh_RT[11] * J[200];
      dehmixdc += eh_RT[12] * J[218];
      dehmixdc += eh_RT[13] * J[236];
      dehmixdc += eh_RT[14] * J[254];
      J[285] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[29];
      dehmixdc += eh_RT[2] * J[47];
      dehmixdc += eh_RT[3] * J[65];
      dehmixdc += eh_RT[4] * J[83];
      dehmixdc += eh_RT[5] * J[101];
      dehmixdc += eh_RT[6] * J[119];
      dehmixdc += eh_RT[7] * J[137];
      dehmixdc += eh_RT[8] * J[153];
      dehmixdc += eh_RT[9] * J[170];
      dehmixdc += eh_RT[10] * J[186];
      dehmixdc += eh_RT[11] * J[201];
      dehmixdc += eh_RT[12] * J[219];
      dehmixdc += eh_RT[13] * J[237];
      dehmixdc += eh_RT[14] * J[255];
      J[286] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[30];
      dehmixdc += eh_RT[2] * J[48];
      dehmixdc += eh_RT[3] * J[66];
      dehmixdc += eh_RT[4] * J[84];
      dehmixdc += eh_RT[5] * J[102];
      dehmixdc += eh_RT[6] * J[120];
      dehmixdc += eh_RT[7] * J[138];
      dehmixdc += eh_RT[8] * J[154];
      dehmixdc += eh_RT[11] * J[202];
      dehmixdc += eh_RT[12] * J[220];
      dehmixdc += eh_RT[13] * J[238];
      dehmixdc += eh_RT[14] * J[256];
      J[287] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[13];
      dehmixdc += eh_RT[1] * J[31];
      dehmixdc += eh_RT[2] * J[49];
      dehmixdc += eh_RT[3] * J[67];
      dehmixdc += eh_RT[4] * J[85];
      dehmixdc += eh_RT[5] * J[103];
      dehmixdc += eh_RT[6] * J[121];
      dehmixdc += eh_RT[7] * J[139];
      dehmixdc += eh_RT[9] * J[171];
      dehmixdc += eh_RT[10] * J[187];
      dehmixdc += eh_RT[11] * J[203];
      dehmixdc += eh_RT[12] * J[221];
      dehmixdc += eh_RT[13] * J[239];
      dehmixdc += eh_RT[14] * J[257];
      J[288] = tmp2 * c_R[13] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[14];
      dehmixdc += eh_RT[1] * J[32];
      dehmixdc += eh_RT[2] * J[50];
      dehmixdc += eh_RT[3] * J[68];
      dehmixdc += eh_RT[4] * J[86];
      dehmixdc += eh_RT[5] * J[104];
      dehmixdc += eh_RT[6] * J[122];
      dehmixdc += eh_RT[7] * J[140];
      dehmixdc += eh_RT[8] * J[155];
      dehmixdc += eh_RT[9] * J[172];
      dehmixdc += eh_RT[10] * J[188];
      dehmixdc += eh_RT[11] * J[204];
      dehmixdc += eh_RT[12] * J[222];
      dehmixdc += eh_RT[13] * J[240];
      dehmixdc += eh_RT[14] * J[258];
      dehmixdc += eh_RT[15] * J[270];
      J[289] = tmp2 * c_R[14] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[15];
      dehmixdc += eh_RT[1] * J[33];
      dehmixdc += eh_RT[2] * J[51];
      dehmixdc += eh_RT[3] * J[69];
      dehmixdc += eh_RT[4] * J[87];
      dehmixdc += eh_RT[5] * J[105];
      dehmixdc += eh_RT[6] * J[123];
      dehmixdc += eh_RT[8] * J[156];
      dehmixdc += eh_RT[9] * J[173];
      dehmixdc += eh_RT[11] * J[205];
      dehmixdc += eh_RT[12] * J[223];
      dehmixdc += eh_RT[13] * J[241];
      dehmixdc += eh_RT[14] * J[259];
      dehmixdc += eh_RT[15] * J[271];
      J[290] = tmp2 * c_R[15] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[16];
      dehmixdc += eh_RT[1] * J[34];
      dehmixdc += eh_RT[2] * J[52];
      dehmixdc += eh_RT[3] * J[70];
      dehmixdc += eh_RT[4] * J[88];
      dehmixdc += eh_RT[5] * J[106];
      dehmixdc += eh_RT[6] * J[124];
      dehmixdc += eh_RT[7] * J[141];
      dehmixdc += eh_RT[8] * J[157];
      dehmixdc += eh_RT[11] * J[206];
      dehmixdc += eh_RT[12] * J[224];
      dehmixdc += eh_RT[13] * J[242];
      dehmixdc += eh_RT[16] * J[273];
      J[291] = tmp2 * c_R[16] - tmp3 * dehmixdc;
      // dTdot/dT
      J[292] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[18];
      dehmixdc += eh_RT[2] * J[36];
      dehmixdc += eh_RT[3] * J[54];
      dehmixdc += eh_RT[4] * J[72];
      dehmixdc += eh_RT[5] * J[90];
      dehmixdc += eh_RT[6] * J[108];
      dehmixdc += eh_RT[7] * J[126];
      dehmixdc += eh_RT[8] * J[144];
      dehmixdc += eh_RT[9] * J[160];
      dehmixdc += eh_RT[10] * J[178];
      dehmixdc += eh_RT[11] * J[196];
      dehmixdc += eh_RT[12] * J[214];
      dehmixdc += eh_RT[13] * J[232];
      dehmixdc += eh_RT[14] * J[250];
      dehmixdc += eh_RT[15] * J[268];
      J[288] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[19];
      dehmixdc += eh_RT[2] * J[37];
      dehmixdc += eh_RT[3] * J[55];
      dehmixdc += eh_RT[4] * J[73];
      dehmixdc += eh_RT[5] * J[91];
      dehmixdc += eh_RT[6] * J[109];
      dehmixdc += eh_RT[7] * J[127];
      dehmixdc += eh_RT[8] * J[145];
      dehmixdc += eh_RT[9] * J[161];
      dehmixdc += eh_RT[10] * J[179];
      dehmixdc += eh_RT[11] * J[197];
      dehmixdc += eh_RT[12] * J[215];
      dehmixdc += eh_RT[13] * J[233];
      dehmixdc += eh_RT[14] * J[251];
      dehmixdc += eh_RT[15] * J[269];
      J[289] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[1] * J[20];
      dehmixdc += eh_RT[2] * J[38];
      dehmixdc += eh_RT[3] * J[56];
      dehmixdc += eh_RT[4] * J[74];
      dehmixdc += eh_RT[5] * J[92];
      dehmixdc += eh_RT[6] * J[110];
      dehmixdc += eh_RT[7] * J[128];
      dehmixdc += eh_RT[8] * J[146];
      dehmixdc += eh_RT[9] * J[162];
      dehmixdc += eh_RT[10] * J[180];
      dehmixdc += eh_RT[11] * J[198];
      dehmixdc += eh_RT[12] * J[216];
      dehmixdc += eh_RT[13] * J[234];
      dehmixdc += eh_RT[14] * J[252];
      dehmixdc += eh_RT[15] * J[270];
      J[290] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[1] * J[21];
      dehmixdc += eh_RT[2] * J[39];
      dehmixdc += eh_RT[3] * J[57];
      dehmixdc += eh_RT[4] * J[75];
      dehmixdc += eh_RT[5] * J[93];
      dehmixdc += eh_RT[6] * J[111];
      dehmixdc += eh_RT[7] * J[129];
      dehmixdc += eh_RT[8] * J[147];
      dehmixdc += eh_RT[9] * J[163];
      dehmixdc += eh_RT[10] * J[181];
      dehmixdc += eh_RT[11] * J[199];
      dehmixdc += eh_RT[12] * J[217];
      dehmixdc += eh_RT[13] * J[235];
      dehmixdc += eh_RT[14] * J[253];
      dehmixdc += eh_RT[15] * J[271];
      J[291] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[22];
      dehmixdc += eh_RT[2] * J[40];
      dehmixdc += eh_RT[3] * J[58];
      dehmixdc += eh_RT[4] * J[76];
      dehmixdc += eh_RT[5] * J[94];
      dehmixdc += eh_RT[6] * J[112];
      dehmixdc += eh_RT[7] * J[130];
      dehmixdc += eh_RT[8] * J[148];
      dehmixdc += eh_RT[9] * J[164];
      dehmixdc += eh_RT[10] * J[182];
      dehmixdc += eh_RT[11] * J[200];
      dehmixdc += eh_RT[12] * J[218];
      dehmixdc += eh_RT[13] * J[236];
      dehmixdc += eh_RT[14] * J[254];
      dehmixdc += eh_RT[15] * J[272];
      J[292] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[5];
      dehmixdc += eh_RT[1] * J[23];
      dehmixdc += eh_RT[2] * J[41];
      dehmixdc += eh_RT[3] * J[59];
      dehmixdc += eh_RT[4] * J[77];
      dehmixdc += eh_RT[5] * J[95];
      dehmixdc += eh_RT[6] * J[113];
      dehmixdc += eh_RT[7] * J[131];
      dehmixdc += eh_RT[8] * J[149];
      dehmixdc += eh_RT[9] * J[165];
      dehmixdc += eh_RT[10] * J[183];
      dehmixdc += eh_RT[11] * J[201];
      dehmixdc += eh_RT[12] * J[219];
      dehmixdc += eh_RT[13] * J[237];
      dehmixdc += eh_RT[14] * J[255];
      dehmixdc += eh_RT[15] * J[273];
      J[293] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[6];
      dehmixdc += eh_RT[1] * J[24];
      dehmixdc += eh_RT[2] * J[42];
      dehmixdc += eh_RT[3] * J[60];
      dehmixdc += eh_RT[4] * J[78];
      dehmixdc += eh_RT[5] * J[96];
      dehmixdc += eh_RT[6] * J[114];
      dehmixdc += eh_RT[7] * J[132];
      dehmixdc += eh_RT[9] * J[166];
      dehmixdc += eh_RT[10] * J[184];
      dehmixdc += eh_RT[11] * J[202];
      dehmixdc += eh_RT[12] * J[220];
      dehmixdc += eh_RT[13] * J[238];
      dehmixdc += eh_RT[14] * J[256];
      dehmixdc += eh_RT[15] * J[274];
      J[294] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[7];
      dehmixdc += eh_RT[1] * J[25];
      dehmixdc += eh_RT[2] * J[43];
      dehmixdc += eh_RT[3] * J[61];
      dehmixdc += eh_RT[4] * J[79];
      dehmixdc += eh_RT[5] * J[97];
      dehmixdc += eh_RT[6] * J[115];
      dehmixdc += eh_RT[7] * J[133];
      dehmixdc += eh_RT[8] * J[150];
      dehmixdc += eh_RT[9] * J[167];
      dehmixdc += eh_RT[10] * J[185];
      dehmixdc += eh_RT[11] * J[203];
      dehmixdc += eh_RT[12] * J[221];
      dehmixdc += eh_RT[13] * J[239];
      dehmixdc += eh_RT[14] * J[257];
      dehmixdc += eh_RT[15] * J[275];
      J[295] = tmp2 * c_R[7] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[8];
      dehmixdc += eh_RT[1] * J[26];
      dehmixdc += eh_RT[2] * J[44];
      dehmixdc += eh_RT[3] * J[62];
      dehmixdc += eh_RT[4] * J[80];
      dehmixdc += eh_RT[5] * J[98];
      dehmixdc += eh_RT[6] * J[116];
      dehmixdc += eh_RT[7] * J[134];
      dehmixdc += eh_RT[8] * J[151];
      dehmixdc += eh_RT[9] * J[168];
      dehmixdc += eh_RT[10] * J[186];
      dehmixdc += eh_RT[11] * J[204];
      dehmixdc += eh_RT[12] * J[222];
      dehmixdc += eh_RT[13] * J[240];
      dehmixdc += eh_RT[14] * J[258];
      dehmixdc += eh_RT[15] * J[276];
      J[296] = tmp2 * c_R[8] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[9];
      dehmixdc += eh_RT[1] * J[27];
      dehmixdc += eh_RT[2] * J[45];
      dehmixdc += eh_RT[3] * J[63];
      dehmixdc += eh_RT[4] * J[81];
      dehmixdc += eh_RT[5] * J[99];
      dehmixdc += eh_RT[6] * J[117];
      dehmixdc += eh_RT[7] * J[135];
      dehmixdc += eh_RT[8] * J[152];
      dehmixdc += eh_RT[9] * J[169];
      dehmixdc += eh_RT[10] * J[187];
      dehmixdc += eh_RT[11] * J[205];
      dehmixdc += eh_RT[12] * J[223];
      dehmixdc += eh_RT[13] * J[241];
      dehmixdc += eh_RT[14] * J[259];
      dehmixdc += eh_RT[15] * J[277];
      J[297] = tmp2 * c_R[9] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[10];
      dehmixdc += eh_RT[1] * J[28];
      dehmixdc += eh_RT[2] * J[46];
      dehmixdc += eh_RT[3] * J[64];
      dehmixdc += eh_RT[4] * J[82];
      dehmixdc += eh_RT[5] * J[100];
      dehmixdc += eh_RT[6] * J[118];
      dehmixdc += eh_RT[7] * J[136];
      dehmixdc += eh_RT[8] * J[153];
      dehmixdc += eh_RT[9] * J[170];
      dehmixdc += eh_RT[10] * J[188];
      dehmixdc += eh_RT[11] * J[206];
      dehmixdc += eh_RT[12] * J[224];
      dehmixdc += eh_RT[13] * J[242];
      dehmixdc += eh_RT[14] * J[260];
      dehmixdc += eh_RT[15] * J[278];
      J[298] = tmp2 * c_R[10] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[11];
      dehmixdc += eh_RT[1] * J[29];
      dehmixdc += eh_RT[2] * J[47];
      dehmixdc += eh_RT[3] * J[65];
      dehmixdc += eh_RT[4] * J[83];
      dehmixdc += eh_RT[5] * J[101];
      dehmixdc += eh_RT[6] * J[119];
      dehmixdc += eh_RT[7] * J[137];
      dehmixdc += eh_RT[8] * J[154];
      dehmixdc += eh_RT[9] * J[171];
      dehmixdc += eh_RT[10] * J[189];
      dehmixdc += eh_RT[11] * J[207];
      dehmixdc += eh_RT[12] * J[225];
      dehmixdc += eh_RT[13] * J[243];
      dehmixdc += eh_RT[14] * J[261];
      dehmixdc += eh_RT[15] * J[279];
      J[299] = tmp2 * c_R[11] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[12];
      dehmixdc += eh_RT[1] * J[30];
      dehmixdc += eh_RT[2] * J[48];
      dehmixdc += eh_RT[3] * J[66];
      dehmixdc += eh_RT[4] * J[84];
      dehmixdc += eh_RT[5] * J[102];
      dehmixdc += eh_RT[6] * J[120];
      dehmixdc += eh_RT[7] * J[138];
      dehmixdc += eh_RT[8] * J[155];
      dehmixdc += eh_RT[9] * J[172];
      dehmixdc += eh_RT[10] * J[190];
      dehmixdc += eh_RT[11] * J[208];
      dehmixdc += eh_RT[12] * J[226];
      dehmixdc += eh_RT[13] * J[244];
      dehmixdc += eh_RT[14] * J[262];
      dehmixdc += eh_RT[15] * J[280];
      J[300] = tmp2 * c_R[12] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[13];
      dehmixdc += eh_RT[1] * J[31];
      dehmixdc += eh_RT[2] * J[49];
      dehmixdc += eh_RT[3] * J[67];
      dehmixdc += eh_RT[4] * J[85];
      dehmixdc += eh_RT[5] * J[103];
      dehmixdc += eh_RT[6] * J[121];
      dehmixdc += eh_RT[7] * J[139];
      dehmixdc += eh_RT[9] * J[173];
      dehmixdc += eh_RT[10] * J[191];
      dehmixdc += eh_RT[11] * J[209];
      dehmixdc += eh_RT[12] * J[227];
      dehmixdc += eh_RT[13] * J[245];
      dehmixdc += eh_RT[14] * J[263];
      dehmixdc += eh_RT[15] * J[281];
      J[301] = tmp2 * c_R[13] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[14];
      dehmixdc += eh_RT[1] * J[32];
      dehmixdc += eh_RT[2] * J[50];
      dehmixdc += eh_RT[3] * J[68];
      dehmixdc += eh_RT[4] * J[86];
      dehmixdc += eh_RT[5] * J[104];
      dehmixdc += eh_RT[6] * J[122];
      dehmixdc += eh_RT[7] * J[140];
      dehmixdc += eh_RT[8] * J[156];
      dehmixdc += eh_RT[9] * J[174];
      dehmixdc += eh_RT[10] * J[192];
      dehmixdc += eh_RT[11] * J[210];
      dehmixdc += eh_RT[12] * J[228];
      dehmixdc += eh_RT[13] * J[246];
      dehmixdc += eh_RT[14] * J[264];
      dehmixdc += eh_RT[15] * J[282];
      J[302] = tmp2 * c_R[14] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[15];
      dehmixdc += eh_RT[1] * J[33];
      dehmixdc += eh_RT[2] * J[51];
      dehmixdc += eh_RT[3] * J[69];
      dehmixdc += eh_RT[4] * J[87];
      dehmixdc += eh_RT[5] * J[105];
      dehmixdc += eh_RT[6] * J[123];
      dehmixdc += eh_RT[7] * J[141];
      dehmixdc += eh_RT[8] * J[157];
      dehmixdc += eh_RT[9] * J[175];
      dehmixdc += eh_RT[10] * J[193];
      dehmixdc += eh_RT[11] * J[211];
      dehmixdc += eh_RT[12] * J[229];
      dehmixdc += eh_RT[13] * J[247];
      dehmixdc += eh_RT[14] * J[265];
      dehmixdc += eh_RT[15] * J[283];
      J[303] = tmp2 * c_R[15] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[16];
      dehmixdc += eh_RT[1] * J[34];
      dehmixdc += eh_RT[2] * J[52];
      dehmixdc += eh_RT[3] * J[70];
      dehmixdc += eh_RT[4] * J[88];
      dehmixdc += eh_RT[5] * J[106];
      dehmixdc += eh_RT[6] * J[124];
      dehmixdc += eh_RT[7] * J[142];
      dehmixdc += eh_RT[8] * J[158];
      dehmixdc += eh_RT[9] * J[176];
      dehmixdc += eh_RT[10] * J[194];
      dehmixdc += eh_RT[11] * J[212];
      dehmixdc += eh_RT[12] * J[230];
      dehmixdc += eh_RT[13] * J[248];
      dehmixdc += eh_RT[14] * J[266];
      dehmixdc += eh_RT[15] * J[284];
      dehmixdc += eh_RT[16] * J[286];
      J[304] = tmp2 * c_R[16] - tmp3 * dehmixdc;
      // dTdot/dT
      J[305] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 17; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 17; ++m) {
        dehmixdc += eh_RT[m] * J[k * 18 + m];
      }
      J[k * 18 + 17] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[323] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
constexpr int NUM_PRECOND_JAC_ENTRIES = 293;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[19] = {0,   18,  36,  54,  72,  90,  108, 126, 143, 159,
                          175, 190, 208, 226, 244, 261, 273, 275, 293};
  constexpr int ci[293] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,  2,
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,  2,  3,
    4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,  2,  3,  4,
    5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,  2,  3,  4,  5,  6,
    7,  8,  9,  10, 11, 12, 13, 14, 16, 17, 0,  1,  2,  3,  4,  5,  7,  8,  9,
    10, 11, 12, 14, 15, 16, 17, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
    13, 14, 15, 17, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 17,
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 0,  1,  2,
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 17, 0,  1,  2,  3,  4,
    5,  6,  8,  9,  14, 15, 17, 16, 17, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, 11, 12, 13, 14, 15, 16, 17};
  for (int i = 0; i < 19; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 293; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[17];

  for (int k = 0; k < 17; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 17; k++) {
    J[306 + k] *= 1.e-6;
    J[k * 18 + 17] *= 1.e6;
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
constexpr int NUM_JAC_ENTRIES = 306;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[19] = {0,   18,  36,  54,  72,  90,  108, 126, 144, 160,
                          178, 196, 214, 232, 250, 268, 286, 288, 306};
  constexpr int ci[306] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    0, 1, 2, 3, 4, 5, 7, 8, 9,  10, 11, 12, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0,  1,
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 16, 17,
    0, 1, 2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17};
  for (int i = 0; i < 19; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 306; ++i) {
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
  amrex::Real c[17];

  for (int k = 0; k < 17; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 17; k++) {
    J[306 + k] *= 1.e-6;
    J[k * 18 + 17] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 70;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 6086;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 17;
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
  EPS[1] = 1.45000000E+02;
  EPS[2] = 8.00000000E+01;
  EPS[3] = 1.07400000E+02;
  EPS[4] = 8.00000000E+01;
  EPS[5] = 5.72400000E+02;
  EPS[6] = 1.07400000E+02;
  EPS[7] = 1.44000000E+02;
  EPS[8] = 1.44000000E+02;
  EPS[9] = 1.44000000E+02;
  EPS[10] = 1.41400000E+02;
  EPS[11] = 9.81000000E+01;
  EPS[12] = 2.44000000E+02;
  EPS[13] = 4.98000000E+02;
  EPS[14] = 4.98000000E+02;
  EPS[15] = 4.17000000E+02;
  EPS[16] = 9.75300000E+01;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.92000000E+00;
  SIG[1] = 2.05000000E+00;
  SIG[2] = 2.75000000E+00;
  SIG[3] = 3.45800000E+00;
  SIG[4] = 2.75000000E+00;
  SIG[5] = 2.60500000E+00;
  SIG[6] = 3.45800000E+00;
  SIG[7] = 3.80000000E+00;
  SIG[8] = 3.80000000E+00;
  SIG[9] = 3.80000000E+00;
  SIG[10] = 3.74600000E+00;
  SIG[11] = 3.65000000E+00;
  SIG[12] = 3.76300000E+00;
  SIG[13] = 3.59000000E+00;
  SIG[14] = 3.59000000E+00;
  SIG[15] = 3.69000000E+00;
  SIG[16] = 3.62100000E+00;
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
  DIP[5] = 1.84400000E+00;
  DIP[6] = 0.00000000E+00;
  DIP[7] = 0.00000000E+00;
  DIP[8] = 0.00000000E+00;
  DIP[9] = 0.00000000E+00;
  DIP[10] = 0.00000000E+00;
  DIP[11] = 0.00000000E+00;
  DIP[12] = 0.00000000E+00;
  DIP[13] = 0.00000000E+00;
  DIP[14] = 0.00000000E+00;
  DIP[15] = 1.70000000E+00;
  DIP[16] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 7.90000000E-01;
  POL[1] = 0.00000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 1.60000000E+00;
  POL[4] = 0.00000000E+00;
  POL[5] = 0.00000000E+00;
  POL[6] = 0.00000000E+00;
  POL[7] = 0.00000000E+00;
  POL[8] = 0.00000000E+00;
  POL[9] = 0.00000000E+00;
  POL[10] = 2.60000000E+00;
  POL[11] = 1.95000000E+00;
  POL[12] = 2.65000000E+00;
  POL[13] = 0.00000000E+00;
  POL[14] = 0.00000000E+00;
  POL[15] = 0.00000000E+00;
  POL[16] = 1.76000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 2.80000000E+02;
  ZROT[1] = 0.00000000E+00;
  ZROT[2] = 0.00000000E+00;
  ZROT[3] = 3.80000000E+00;
  ZROT[4] = 0.00000000E+00;
  ZROT[5] = 4.00000000E+00;
  ZROT[6] = 1.00000000E+00;
  ZROT[7] = 0.00000000E+00;
  ZROT[8] = 0.00000000E+00;
  ZROT[9] = 0.00000000E+00;
  ZROT[10] = 1.30000000E+01;
  ZROT[11] = 1.80000000E+00;
  ZROT[12] = 2.10000000E+00;
  ZROT[13] = 0.00000000E+00;
  ZROT[14] = 2.00000000E+00;
  ZROT[15] = 2.00000000E+00;
  ZROT[16] = 4.00000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 1;
  NLIN[1] = 0;
  NLIN[2] = 0;
  NLIN[3] = 1;
  NLIN[4] = 1;
  NLIN[5] = 2;
  NLIN[6] = 2;
  NLIN[7] = 1;
  NLIN[8] = 1;
  NLIN[9] = 1;
  NLIN[10] = 2;
  NLIN[11] = 1;
  NLIN[12] = 1;
  NLIN[13] = 2;
  NLIN[14] = 2;
  NLIN[15] = 2;
  NLIN[16] = 1;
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
  COFETA[8] = -1.50812536E+01;
  COFETA[9] = 1.91607901E+00;
  COFETA[10] = -1.71255574E-01;
  COFETA[11] = 7.67841973E-03;
  COFETA[12] = -1.71484544E+01;
  COFETA[13] = 2.66837001E+00;
  COFETA[14] = -2.69879084E-01;
  COFETA[15] = 1.19874371E-02;
  COFETA[16] = -1.50507042E+01;
  COFETA[17] = 1.91607901E+00;
  COFETA[18] = -1.71255574E-01;
  COFETA[19] = 7.67841973E-03;
  COFETA[20] = -1.12258781E+01;
  COFETA[21] = -1.05997681E+00;
  COFETA[22] = 3.71615427E-01;
  COFETA[23] = -2.15736840E-02;
  COFETA[24] = -1.71329464E+01;
  COFETA[25] = 2.66837001E+00;
  COFETA[26] = -2.69879084E-01;
  COFETA[27] = 1.19874371E-02;
  COFETA[28] = -2.03165247E+01;
  COFETA[29] = 3.64300047E+00;
  COFETA[30] = -3.95397047E-01;
  COFETA[31] = 1.73786355E-02;
  COFETA[32] = -2.03165247E+01;
  COFETA[33] = 3.64300047E+00;
  COFETA[34] = -3.95397047E-01;
  COFETA[35] = 1.73786355E-02;
  COFETA[36] = -2.02818263E+01;
  COFETA[37] = 3.64300047E+00;
  COFETA[38] = -3.95397047E-01;
  COFETA[39] = 1.73786355E-02;
  COFETA[40] = -2.00787693E+01;
  COFETA[41] = 3.59166834E+00;
  COFETA[42] = -3.89117421E-01;
  COFETA[43] = 1.71236768E-02;
  COFETA[44] = -1.66554379E+01;
  COFETA[45] = 2.41275472E+00;
  COFETA[46] = -2.36590412E-01;
  COFETA[47] = 1.05422004E-02;
  COFETA[48] = -2.38575564E+01;
  COFETA[49] = 5.07472310E+00;
  COFETA[50] = -5.63400391E-01;
  COFETA[51] = 2.39279367E-02;
  COFETA[52] = -1.95158773E+01;
  COFETA[53] = 2.57529286E+00;
  COFETA[54] = -1.52695010E-01;
  COFETA[55] = 2.72072746E-03;
  COFETA[56] = -1.94988036E+01;
  COFETA[57] = 2.57529286E+00;
  COFETA[58] = -1.52695010E-01;
  COFETA[59] = 2.72072746E-03;
  COFETA[60] = -1.96817936E+01;
  COFETA[61] = 2.75353518E+00;
  COFETA[62] = -1.89829338E-01;
  COFETA[63] = 4.90735739E-03;
  COFETA[64] = -1.66091126E+01;
  COFETA[65] = 2.40153089E+00;
  COFETA[66] = -2.35164458E-01;
  COFETA[67] = 1.04818039E-02;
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
  COFLAM[8] = 1.70406900E+00;
  COFLAM[9] = 1.91607901E+00;
  COFLAM[10] = -1.71255574E-01;
  COFLAM[11] = 7.67841973E-03;
  COFLAM[12] = -7.71495843E-01;
  COFLAM[13] = 2.40932659E+00;
  COFLAM[14] = -2.05632349E-01;
  COFLAM[15] = 8.61076452E-03;
  COFLAM[16] = 1.26557676E+01;
  COFLAM[17] = -2.61586988E+00;
  COFLAM[18] = 4.47281889E-01;
  COFLAM[19] = -1.93751402E-02;
  COFLAM[20] = 2.14323049E+01;
  COFLAM[21] = -8.11752651E+00;
  COFLAM[22] = 1.40569224E+00;
  COFLAM[23] = -6.99854940E-02;
  COFLAM[24] = 9.69658256E-01;
  COFLAM[25] = 1.40142922E+00;
  COFLAM[26] = -2.42219154E-02;
  COFLAM[27] = -1.01745181E-03;
  COFLAM[28] = 1.07143736E+01;
  COFLAM[29] = -2.77571316E+00;
  COFLAM[30] = 5.76874177E-01;
  COFLAM[31] = -2.97364398E-02;
  COFLAM[32] = 1.68248608E+01;
  COFLAM[33] = -5.55054032E+00;
  COFLAM[34] = 9.88591867E-01;
  COFLAM[35] = -4.97704339E-02;
  COFLAM[36] = 1.20494997E+01;
  COFLAM[37] = -3.76614344E+00;
  COFLAM[38] = 7.76834451E-01;
  COFLAM[39] = -4.12502110E-02;
  COFLAM[40] = 1.28823920E+01;
  COFLAM[41] = -4.68358305E+00;
  COFLAM[42] = 9.78698425E-01;
  COFLAM[43] = -5.30333702E-02;
  COFLAM[44] = 1.07693097E+01;
  COFLAM[45] = -2.63761853E+00;
  COFLAM[46] = 5.22230696E-01;
  COFLAM[47] = -2.62543565E-02;
  COFLAM[48] = -1.15090990E+01;
  COFLAM[49] = 5.96351283E+00;
  COFLAM[50] = -5.83372723E-01;
  COFLAM[51] = 2.12079443E-02;
  COFLAM[52] = 6.12050459E+00;
  COFLAM[53] = -2.06001330E+00;
  COFLAM[54] = 5.99425394E-01;
  COFLAM[55] = -3.56052319E-02;
  COFLAM[56] = 5.95069553E+00;
  COFLAM[57] = -2.53093652E+00;
  COFLAM[58] = 7.43218355E-01;
  COFLAM[59] = -4.51955448E-02;
  COFLAM[60] = 5.65767836E-01;
  COFLAM[61] = 3.00384050E-01;
  COFLAM[62] = 2.87511115E-01;
  COFLAM[63] = -2.16365585E-02;
  COFLAM[64] = 1.15083669E+01;
  COFLAM[65] = -2.88590379E+00;
  COFLAM[66] = 5.49477563E-01;
  COFLAM[67] = -2.71842677E-02;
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
  COFD[12] = -1.08817111E+01;
  COFD[13] = 2.26860923E+00;
  COFD[14] = -8.09985700E-02;
  COFD[15] = 3.54612755E-03;
  COFD[16] = -1.34330593E+01;
  COFD[17] = 3.48645367E+00;
  COFD[18] = -2.40933383E-01;
  COFD[19] = 1.05632226E-02;
  COFD[20] = -1.31771458E+01;
  COFD[21] = 2.89024134E+00;
  COFD[22] = -1.64297275E-01;
  COFD[23] = 7.27546966E-03;
  COFD[24] = -1.17583513E+01;
  COFD[25] = 2.50878138E+00;
  COFD[26] = -1.13680555E-01;
  COFD[27] = 5.03184823E-03;
  COFD[28] = -1.46273835E+01;
  COFD[29] = 3.81898453E+00;
  COFD[30] = -2.82823132E-01;
  COFD[31] = 1.23246872E-02;
  COFD[32] = -1.43273141E+01;
  COFD[33] = 3.17801656E+00;
  COFD[34] = -2.01568229E-01;
  COFD[35] = 8.88580743E-03;
  COFD[36] = -1.55529334E+01;
  COFD[37] = 3.47737076E+00;
  COFD[38] = -2.39733314E-01;
  COFD[39] = 1.05102929E-02;
  COFD[40] = -1.08850385E+01;
  COFD[41] = 2.26860923E+00;
  COFD[42] = -8.09985700E-02;
  COFD[43] = 3.54612755E-03;
  COFD[44] = -1.34348189E+01;
  COFD[45] = 3.48645367E+00;
  COFD[46] = -2.40933383E-01;
  COFD[47] = 1.05632226E-02;
  COFD[48] = -1.31921872E+01;
  COFD[49] = 2.89024134E+00;
  COFD[50] = -1.64297275E-01;
  COFD[51] = 7.27546966E-03;
  COFD[52] = -1.43474716E+01;
  COFD[53] = 3.17801656E+00;
  COFD[54] = -2.01568229E-01;
  COFD[55] = 8.88580743E-03;
  COFD[56] = -1.32076952E+01;
  COFD[57] = 2.89024134E+00;
  COFD[58] = -1.64297275E-01;
  COFD[59] = 7.27546966E-03;
  COFD[60] = -1.69932880E+01;
  COFD[61] = 4.56536873E+00;
  COFD[62] = -3.74755086E-01;
  COFD[63] = 1.61113959E-02;
  COFD[64] = -1.94369504E+01;
  COFD[65] = 5.54662990E+00;
  COFD[66] = -4.80163449E-01;
  COFD[67] = 1.98117670E-02;
  COFD[68] = -1.92926582E+01;
  COFD[69] = 5.10397931E+00;
  COFD[70] = -4.37926838E-01;
  COFD[71] = 1.85817488E-02;
  COFD[72] = -2.10170231E+01;
  COFD[73] = 5.50384428E+00;
  COFD[74] = -4.77353755E-01;
  COFD[75] = 1.97989312E-02;
  COFD[76] = -1.93086055E+01;
  COFD[77] = 5.10397931E+00;
  COFD[78] = -4.37926838E-01;
  COFD[79] = 1.85817488E-02;
  COFD[80] = -1.22904449E+01;
  COFD[81] = 1.11322176E+00;
  COFD[82] = 2.12292767E-01;
  COFD[83] = -1.43945474E-02;
  COFD[84] = -1.17592571E+01;
  COFD[85] = 2.50878138E+00;
  COFD[86] = -1.13680555E-01;
  COFD[87] = 5.03184823E-03;
  COFD[88] = -1.46278501E+01;
  COFD[89] = 3.81898453E+00;
  COFD[90] = -2.82823132E-01;
  COFD[91] = 1.23246872E-02;
  COFD[92] = -1.43324302E+01;
  COFD[93] = 3.17801656E+00;
  COFD[94] = -2.01568229E-01;
  COFD[95] = 8.88580743E-03;
  COFD[96] = -1.55606272E+01;
  COFD[97] = 3.47737076E+00;
  COFD[98] = -2.39733314E-01;
  COFD[99] = 1.05102929E-02;
  COFD[100] = -1.43527993E+01;
  COFD[101] = 3.17801656E+00;
  COFD[102] = -2.01568229E-01;
  COFD[103] = 8.88580743E-03;
  COFD[104] = -2.05506234E+01;
  COFD[105] = 5.37081763E+00;
  COFD[106] = -4.66090624E-01;
  COFD[107] = 1.95472205E-02;
  COFD[108] = -1.55684413E+01;
  COFD[109] = 3.47737076E+00;
  COFD[110] = -2.39733314E-01;
  COFD[111] = 1.05102929E-02;
  COFD[112] = -1.24423580E+01;
  COFD[113] = 2.74395468E+00;
  COFD[114] = -1.44816789E-01;
  COFD[115] = 6.40923160E-03;
  COFD[116] = -1.58227724E+01;
  COFD[117] = 4.22424999E+00;
  COFD[118] = -3.34065524E-01;
  COFD[119] = 1.44899166E-02;
  COFD[120] = -1.50583137E+01;
  COFD[121] = 3.47529865E+00;
  COFD[122] = -2.39459410E-01;
  COFD[123] = 1.04982068E-02;
  COFD[124] = -1.63027415E+01;
  COFD[125] = 3.80888426E+00;
  COFD[126] = -2.81518975E-01;
  COFD[127] = 1.22683779E-02;
  COFD[128] = -1.50723532E+01;
  COFD[129] = 3.47529865E+00;
  COFD[130] = -2.39459410E-01;
  COFD[131] = 1.04982068E-02;
  COFD[132] = -2.11403125E+01;
  COFD[133] = 5.55326346E+00;
  COFD[134] = -4.81367060E-01;
  COFD[135] = 1.98777985E-02;
  COFD[136] = -1.63074171E+01;
  COFD[137] = 3.80888426E+00;
  COFD[138] = -2.81518975E-01;
  COFD[139] = 1.22683779E-02;
  COFD[140] = -1.73410650E+01;
  COFD[141] = 4.22173009E+00;
  COFD[142] = -3.33873676E-01;
  COFD[143] = 1.44873144E-02;
  COFD[144] = -1.24423580E+01;
  COFD[145] = 2.74395468E+00;
  COFD[146] = -1.44816789E-01;
  COFD[147] = 6.40923160E-03;
  COFD[148] = -1.58227724E+01;
  COFD[149] = 4.22424999E+00;
  COFD[150] = -3.34065524E-01;
  COFD[151] = 1.44899166E-02;
  COFD[152] = -1.50583137E+01;
  COFD[153] = 3.47529865E+00;
  COFD[154] = -2.39459410E-01;
  COFD[155] = 1.04982068E-02;
  COFD[156] = -1.63027415E+01;
  COFD[157] = 3.80888426E+00;
  COFD[158] = -2.81518975E-01;
  COFD[159] = 1.22683779E-02;
  COFD[160] = -1.50723532E+01;
  COFD[161] = 3.47529865E+00;
  COFD[162] = -2.39459410E-01;
  COFD[163] = 1.04982068E-02;
  COFD[164] = -2.11403125E+01;
  COFD[165] = 5.55326346E+00;
  COFD[166] = -4.81367060E-01;
  COFD[167] = 1.98777985E-02;
  COFD[168] = -1.63074171E+01;
  COFD[169] = 3.80888426E+00;
  COFD[170] = -2.81518975E-01;
  COFD[171] = 1.22683779E-02;
  COFD[172] = -1.73410650E+01;
  COFD[173] = 4.22173009E+00;
  COFD[174] = -3.33873676E-01;
  COFD[175] = 1.44873144E-02;
  COFD[176] = -1.73410650E+01;
  COFD[177] = 4.22173009E+00;
  COFD[178] = -3.33873676E-01;
  COFD[179] = 1.44873144E-02;
  COFD[180] = -1.24465883E+01;
  COFD[181] = 2.74395468E+00;
  COFD[182] = -1.44816789E-01;
  COFD[183] = 6.40923160E-03;
  COFD[184] = -1.58250249E+01;
  COFD[185] = 4.22424999E+00;
  COFD[186] = -3.34065524E-01;
  COFD[187] = 1.44899166E-02;
  COFD[188] = -1.50765022E+01;
  COFD[189] = 3.47529865E+00;
  COFD[190] = -2.39459410E-01;
  COFD[191] = 1.04982068E-02;
  COFD[192] = -1.63266075E+01;
  COFD[193] = 3.80888426E+00;
  COFD[194] = -2.81518975E-01;
  COFD[195] = 1.22683779E-02;
  COFD[196] = -1.50910695E+01;
  COFD[197] = 3.47529865E+00;
  COFD[198] = -2.39459410E-01;
  COFD[199] = 1.04982068E-02;
  COFD[200] = -2.11595239E+01;
  COFD[201] = 5.55326346E+00;
  COFD[202] = -4.81367060E-01;
  COFD[203] = 1.98777985E-02;
  COFD[204] = -1.63315128E+01;
  COFD[205] = 3.80888426E+00;
  COFD[206] = -2.81518975E-01;
  COFD[207] = 1.22683779E-02;
  COFD[208] = -1.73581132E+01;
  COFD[209] = 4.22173009E+00;
  COFD[210] = -3.33873676E-01;
  COFD[211] = 1.44873144E-02;
  COFD[212] = -1.73581132E+01;
  COFD[213] = 4.22173009E+00;
  COFD[214] = -3.33873676E-01;
  COFD[215] = 1.44873144E-02;
  COFD[216] = -1.73757634E+01;
  COFD[217] = 4.22173009E+00;
  COFD[218] = -3.33873676E-01;
  COFD[219] = 1.44873144E-02;
  COFD[220] = -1.24017835E+01;
  COFD[221] = 2.73189589E+00;
  COFD[222] = -1.43247253E-01;
  COFD[223] = 6.34092566E-03;
  COFD[224] = -1.57745921E+01;
  COFD[225] = 4.21409920E+00;
  COFD[226] = -3.33062255E-01;
  COFD[227] = 1.44597583E-02;
  COFD[228] = -1.49995879E+01;
  COFD[229] = 3.44541570E+00;
  COFD[230] = -2.35504279E-01;
  COFD[231] = 1.03234710E-02;
  COFD[232] = -1.62632517E+01;
  COFD[233] = 3.78232327E+00;
  COFD[234] = -2.78091020E-01;
  COFD[235] = 1.21204556E-02;
  COFD[236] = -1.50146503E+01;
  COFD[237] = 3.44541570E+00;
  COFD[238] = -2.35504279E-01;
  COFD[239] = 1.03234710E-02;
  COFD[240] = -2.09468921E+01;
  COFD[241] = 5.38953715E+00;
  COFD[242] = -4.50408675E-01;
  COFD[243] = 1.81529802E-02;
  COFD[244] = -1.62683772E+01;
  COFD[245] = 3.78232327E+00;
  COFD[246] = -2.78091020E-01;
  COFD[247] = 1.21204556E-02;
  COFD[248] = -1.73125625E+01;
  COFD[249] = 4.20606890E+00;
  COFD[250] = -3.32089585E-01;
  COFD[251] = 1.44206159E-02;
  COFD[252] = -1.73125625E+01;
  COFD[253] = 4.20606890E+00;
  COFD[254] = -3.32089585E-01;
  COFD[255] = 1.44206159E-02;
  COFD[256] = -1.73307748E+01;
  COFD[257] = 4.20606890E+00;
  COFD[258] = -3.32089585E-01;
  COFD[259] = 1.44206159E-02;
  COFD[260] = -1.72735143E+01;
  COFD[261] = 4.18497513E+00;
  COFD[262] = -3.29539027E-01;
  COFD[263] = 1.43182112E-02;
  COFD[264] = -1.15390117E+01;
  COFD[265] = 2.39766432E+00;
  COFD[266] = -9.82793103E-02;
  COFD[267] = 4.32017385E-03;
  COFD[268] = -1.44167015E+01;
  COFD[269] = 3.71828459E+00;
  COFD[270] = -2.70283303E-01;
  COFD[271] = 1.18033669E-02;
  COFD[272] = -1.40404440E+01;
  COFD[273] = 3.05140842E+00;
  COFD[274] = -1.84733119E-01;
  COFD[275] = 8.13948922E-03;
  COFD[276] = -1.52655779E+01;
  COFD[277] = 3.36052328E+00;
  COFD[278] = -2.24561609E-01;
  COFD[279] = 9.85226394E-03;
  COFD[280] = -1.40596703E+01;
  COFD[281] = 3.05140842E+00;
  COFD[282] = -1.84733119E-01;
  COFD[283] = 8.13948922E-03;
  COFD[284] = -2.08190297E+01;
  COFD[285] = 5.43015948E+00;
  COFD[286] = -4.69521166E-01;
  COFD[287] = 1.95260663E-02;
  COFD[288] = -1.52727568E+01;
  COFD[289] = 3.36052328E+00;
  COFD[290] = -2.24561609E-01;
  COFD[291] = 9.85226394E-03;
  COFD[292] = -1.60721255E+01;
  COFD[293] = 3.71484610E+00;
  COFD[294] = -2.69931604E-01;
  COFD[295] = 1.17921826E-02;
  COFD[296] = -1.60721255E+01;
  COFD[297] = 3.71484610E+00;
  COFD[298] = -2.69931604E-01;
  COFD[299] = 1.17921826E-02;
  COFD[300] = -1.60949759E+01;
  COFD[301] = 3.71484610E+00;
  COFD[302] = -2.69931604E-01;
  COFD[303] = 1.17921826E-02;
  COFD[304] = -1.60731016E+01;
  COFD[305] = 3.70643306E+00;
  COFD[306] = -2.69098650E-01;
  COFD[307] = 1.17672122E-02;
  COFD[308] = -1.50704901E+01;
  COFD[309] = 3.28270831E+00;
  COFD[310] = -2.14919154E-01;
  COFD[311] = 9.45426015E-03;
  COFD[312] = -1.38334846E+01;
  COFD[313] = 3.25876188E+00;
  COFD[314] = -2.12025538E-01;
  COFD[315] = 9.33788540E-03;
  COFD[316] = -1.76350845E+01;
  COFD[317] = 4.86306236E+00;
  COFD[318] = -4.11591341E-01;
  COFD[319] = 1.76374697E-02;
  COFD[320] = -1.71054606E+01;
  COFD[321] = 4.15727089E+00;
  COFD[322] = -3.26197712E-01;
  COFD[323] = 1.41845166E-02;
  COFD[324] = -1.83320058E+01;
  COFD[325] = 4.42763083E+00;
  COFD[326] = -3.57799694E-01;
  COFD[327] = 1.54119802E-02;
  COFD[328] = -1.71276808E+01;
  COFD[329] = 4.15727089E+00;
  COFD[330] = -3.26197712E-01;
  COFD[331] = 1.41845166E-02;
  COFD[332] = -2.04711744E+01;
  COFD[333] = 4.90612781E+00;
  COFD[334] = -3.64461703E-01;
  COFD[335] = 1.35314079E-02;
  COFD[336] = -1.83409264E+01;
  COFD[337] = 4.42763083E+00;
  COFD[338] = -3.57799694E-01;
  COFD[339] = 1.54119802E-02;
  COFD[340] = -1.93237342E+01;
  COFD[341] = 4.85326981E+00;
  COFD[342] = -4.10383457E-01;
  COFD[343] = 1.75874668E-02;
  COFD[344] = -1.93237342E+01;
  COFD[345] = 4.85326981E+00;
  COFD[346] = -4.10383457E-01;
  COFD[347] = 1.75874668E-02;
  COFD[348] = -1.93498229E+01;
  COFD[349] = 4.85326981E+00;
  COFD[350] = -4.10383457E-01;
  COFD[351] = 1.75874668E-02;
  COFD[352] = -1.92858700E+01;
  COFD[353] = 4.82656474E+00;
  COFD[354] = -4.07065338E-01;
  COFD[355] = 1.74490450E-02;
  COFD[356] = -1.80746607E+01;
  COFD[357] = 4.33375078E+00;
  COFD[358] = -3.46613360E-01;
  COFD[359] = 1.49664854E-02;
  COFD[360] = -2.12741450E+01;
  COFD[361] = 5.36983045E+00;
  COFD[362] = -4.66949298E-01;
  COFD[363] = 1.96230747E-02;
  COFD[364] = -1.60922262E+01;
  COFD[365] = 4.12239975E+00;
  COFD[366] = -3.21967435E-01;
  COFD[367] = 1.40137861E-02;
  COFD[368] = -1.94969431E+01;
  COFD[369] = 5.45465813E+00;
  COFD[370] = -4.72191282E-01;
  COFD[371] = 1.96222670E-02;
  COFD[372] = -1.93391909E+01;
  COFD[373] = 4.98023556E+00;
  COFD[374] = -4.24662415E-01;
  COFD[375] = 1.81182271E-02;
  COFD[376] = -2.07872947E+01;
  COFD[377] = 5.33167186E+00;
  COFD[378] = -4.64969079E-01;
  COFD[379] = 1.96541793E-02;
  COFD[380] = -1.93586681E+01;
  COFD[381] = 4.98023556E+00;
  COFD[382] = -4.24662415E-01;
  COFD[383] = 1.81182271E-02;
  COFD[384] = -1.74800050E+01;
  COFD[385] = 3.47858122E+00;
  COFD[386] = -1.45832160E-01;
  COFD[387] = 2.78394781E-03;
  COFD[388] = -2.07946100E+01;
  COFD[389] = 5.33167186E+00;
  COFD[390] = -4.64969079E-01;
  COFD[391] = 1.96541793E-02;
  COFD[392] = -2.11507502E+01;
  COFD[393] = 5.44727373E+00;
  COFD[394] = -4.71391887E-01;
  COFD[395] = 1.95937212E-02;
  COFD[396] = -2.11507502E+01;
  COFD[397] = 5.44727373E+00;
  COFD[398] = -4.71391887E-01;
  COFD[399] = 1.95937212E-02;
  COFD[400] = -2.11738749E+01;
  COFD[401] = 5.44727373E+00;
  COFD[402] = -4.71391887E-01;
  COFD[403] = 1.95937212E-02;
  COFD[404] = -2.11177526E+01;
  COFD[405] = 5.42708301E+00;
  COFD[406] = -4.69182457E-01;
  COFD[407] = 1.95137032E-02;
  COFD[408] = -2.04109531E+01;
  COFD[409] = 5.19184762E+00;
  COFD[410] = -4.48214261E-01;
  COFD[411] = 1.89828776E-02;
  COFD[412] = -2.15418618E+01;
  COFD[413] = 5.29044987E+00;
  COFD[414] = -4.30176835E-01;
  COFD[415] = 1.69893929E-02;
  COFD[416] = -1.88958739E+01;
  COFD[417] = 3.94989870E+00;
  COFD[418] = -2.16444590E-01;
  COFD[419] = 6.20106378E-03;
  COFD[420] = -1.60933178E+01;
  COFD[421] = 4.12239975E+00;
  COFD[422] = -3.21967435E-01;
  COFD[423] = 1.40137861E-02;
  COFD[424] = -1.94975069E+01;
  COFD[425] = 5.45465813E+00;
  COFD[426] = -4.72191282E-01;
  COFD[427] = 1.96222670E-02;
  COFD[428] = -1.93451923E+01;
  COFD[429] = 4.98023556E+00;
  COFD[430] = -4.24662415E-01;
  COFD[431] = 1.81182271E-02;
  COFD[432] = -2.07961757E+01;
  COFD[433] = 5.33167186E+00;
  COFD[434] = -4.64969079E-01;
  COFD[435] = 1.96541793E-02;
  COFD[436] = -1.93649094E+01;
  COFD[437] = 4.98023556E+00;
  COFD[438] = -4.24662415E-01;
  COFD[439] = 1.81182271E-02;
  COFD[440] = -1.74864760E+01;
  COFD[441] = 3.47858122E+00;
  COFD[442] = -1.45832160E-01;
  COFD[443] = 2.78394781E-03;
  COFD[444] = -2.08036231E+01;
  COFD[445] = 5.33167186E+00;
  COFD[446] = -4.64969079E-01;
  COFD[447] = 1.96541793E-02;
  COFD[448] = -2.11562502E+01;
  COFD[449] = 5.44727373E+00;
  COFD[450] = -4.71391887E-01;
  COFD[451] = 1.95937212E-02;
  COFD[452] = -2.11562502E+01;
  COFD[453] = 5.44727373E+00;
  COFD[454] = -4.71391887E-01;
  COFD[455] = 1.95937212E-02;
  COFD[456] = -2.11796367E+01;
  COFD[457] = 5.44727373E+00;
  COFD[458] = -4.71391887E-01;
  COFD[459] = 1.95937212E-02;
  COFD[460] = -2.11237647E+01;
  COFD[461] = 5.42708301E+00;
  COFD[462] = -4.69182457E-01;
  COFD[463] = 1.95137032E-02;
  COFD[464] = -2.04192662E+01;
  COFD[465] = 5.19184762E+00;
  COFD[466] = -4.48214261E-01;
  COFD[467] = 1.89828776E-02;
  COFD[468] = -2.15520811E+01;
  COFD[469] = 5.29044987E+00;
  COFD[470] = -4.30176835E-01;
  COFD[471] = 1.69893929E-02;
  COFD[472] = -1.89043379E+01;
  COFD[473] = 3.94989870E+00;
  COFD[474] = -2.16444590E-01;
  COFD[475] = 6.20106378E-03;
  COFD[476] = -1.89129476E+01;
  COFD[477] = 3.94989870E+00;
  COFD[478] = -2.16444590E-01;
  COFD[479] = 6.20106378E-03;
  COFD[480] = -1.58711118E+01;
  COFD[481] = 4.03359514E+00;
  COFD[482] = -3.10967271E-01;
  COFD[483] = 1.35589467E-02;
  COFD[484] = -1.91878623E+01;
  COFD[485] = 5.37047302E+00;
  COFD[486] = -4.66562577E-01;
  COFD[487] = 1.95879429E-02;
  COFD[488] = -1.87998145E+01;
  COFD[489] = 4.78195315E+00;
  COFD[490] = -4.01612536E-01;
  COFD[491] = 1.72254405E-02;
  COFD[492] = -2.03829828E+01;
  COFD[493] = 5.17600125E+00;
  COFD[494] = -4.46371552E-01;
  COFD[495] = 1.89117298E-02;
  COFD[496] = -1.88197612E+01;
  COFD[497] = 4.78195315E+00;
  COFD[498] = -4.01612536E-01;
  COFD[499] = 1.72254405E-02;
  COFD[500] = -1.65117412E+01;
  COFD[501] = 2.98684803E+00;
  COFD[502] = -7.20828318E-02;
  COFD[503] = -7.23889568E-04;
  COFD[504] = -2.01248846E+01;
  COFD[505] = 5.08382300E+00;
  COFD[506] = -4.35746605E-01;
  COFD[507] = 1.85044974E-02;
  COFD[508] = -2.08602580E+01;
  COFD[509] = 5.37020209E+00;
  COFD[510] = -4.66738187E-01;
  COFD[511] = 1.96037945E-02;
  COFD[512] = -2.08602580E+01;
  COFD[513] = 5.37020209E+00;
  COFD[514] = -4.66738187E-01;
  COFD[515] = 1.96037945E-02;
  COFD[516] = -2.08838948E+01;
  COFD[517] = 5.37020209E+00;
  COFD[518] = -4.66738187E-01;
  COFD[519] = 1.96037945E-02;
  COFD[520] = -2.09471685E+01;
  COFD[521] = 5.37439222E+00;
  COFD[522] = -4.65086260E-01;
  COFD[523] = 1.94446956E-02;
  COFD[524] = -2.01048183E+01;
  COFD[525] = 5.07588658E+00;
  COFD[526] = -4.34887259E-01;
  COFD[527] = 1.84739883E-02;
  COFD[528] = -2.16600348E+01;
  COFD[529] = 5.36757567E+00;
  COFD[530] = -4.45355918E-01;
  COFD[531] = 1.78499685E-02;
  COFD[532] = -1.98801411E+01;
  COFD[533] = 4.41316317E+00;
  COFD[534] = -2.86953378E-01;
  COFD[535] = 9.64470900E-03;
  COFD[536] = -1.98888917E+01;
  COFD[537] = 4.41316317E+00;
  COFD[538] = -2.86953378E-01;
  COFD[539] = 9.64470900E-03;
  COFD[540] = -1.93511767E+01;
  COFD[541] = 4.18703615E+00;
  COFD[542] = -2.57272906E-01;
  COFD[543] = 8.36999158E-03;
  COFD[544] = -1.15142749E+01;
  COFD[545] = 2.39129029E+00;
  COFD[546] = -9.74011757E-02;
  COFD[547] = 4.27981872E-03;
  COFD[548] = -1.43969980E+01;
  COFD[549] = 3.71538010E+00;
  COFD[550] = -2.69985830E-01;
  COFD[551] = 1.17938854E-02;
  COFD[552] = -1.40128425E+01;
  COFD[553] = 3.04430574E+00;
  COFD[554] = -1.83804326E-01;
  COFD[555] = 8.09903794E-03;
  COFD[556] = -1.52405047E+01;
  COFD[557] = 3.35424451E+00;
  COFD[558] = -2.23763317E-01;
  COFD[559] = 9.81839474E-03;
  COFD[560] = -1.40320699E+01;
  COFD[561] = 3.04430574E+00;
  COFD[562] = -1.83804326E-01;
  COFD[563] = 8.09903794E-03;
  COFD[564] = -2.07446991E+01;
  COFD[565] = 5.40970250E+00;
  COFD[566] = -4.67408342E-01;
  COFD[567] = 1.94554134E-02;
  COFD[568] = -1.52476841E+01;
  COFD[569] = 3.35424451E+00;
  COFD[570] = -2.23763317E-01;
  COFD[571] = 9.81839474E-03;
  COFD[572] = -1.60551050E+01;
  COFD[573] = 3.71205615E+00;
  COFD[574] = -2.69650779E-01;
  COFD[575] = 1.17835023E-02;
  COFD[576] = -1.60551050E+01;
  COFD[577] = 3.71205615E+00;
  COFD[578] = -2.69650779E-01;
  COFD[579] = 1.17835023E-02;
  COFD[580] = -1.60779565E+01;
  COFD[581] = 3.71205615E+00;
  COFD[582] = -2.69650779E-01;
  COFD[583] = 1.17835023E-02;
  COFD[584] = -1.60555728E+01;
  COFD[585] = 3.70344461E+00;
  COFD[586] = -2.68789275E-01;
  COFD[587] = 1.17571822E-02;
  COFD[588] = -1.50514837E+01;
  COFD[589] = 3.27883501E+00;
  COFD[590] = -2.14449247E-01;
  COFD[591] = 9.43528002E-03;
  COFD[592] = -1.80463808E+01;
  COFD[593] = 4.32625410E+00;
  COFD[594] = -3.45671307E-01;
  COFD[595] = 1.49267419E-02;
  COFD[596] = -2.03794511E+01;
  COFD[597] = 5.18377705E+00;
  COFD[598] = -4.47275096E-01;
  COFD[599] = 1.89465872E-02;
  COFD[600] = -2.03877648E+01;
  COFD[601] = 5.18377705E+00;
  COFD[602] = -4.47275096E-01;
  COFD[603] = 1.89465872E-02;
  COFD[604] = -2.00645104E+01;
  COFD[605] = 5.06535343E+00;
  COFD[606] = -4.33745611E-01;
  COFD[607] = 1.84333886E-02;
  COFD[608] = -1.50325607E+01;
  COFD[609] = 3.27500874E+00;
  COFD[610] = -2.13985695E-01;
  COFD[611] = 9.41658443E-03;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 0;
  KTDIF[1] = 1;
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
  COFTD[8] = 4.01590915E-01;
  COFTD[9] = 3.71667529E-05;
  COFTD[10] = -1.69595200E-08;
  COFTD[11] = 3.02492179E-12;
  COFTD[12] = 4.21933240E-01;
  COFTD[13] = 1.09392811E-04;
  COFTD[14] = -5.70265230E-08;
  COFTD[15] = 9.47972316E-12;
  COFTD[16] = 4.07726918E-01;
  COFTD[17] = 3.77346326E-05;
  COFTD[18] = -1.72186486E-08;
  COFTD[19] = 3.07114029E-12;
  COFTD[20] = 2.93840813E-02;
  COFTD[21] = 6.14740363E-04;
  COFTD[22] = -2.79219580E-07;
  COFTD[23] = 3.93773307E-11;
  COFTD[24] = 4.23566379E-01;
  COFTD[25] = 1.09816228E-04;
  COFTD[26] = -5.72472505E-08;
  COFTD[27] = 9.51641548E-12;
  COFTD[28] = 3.21986735E-01;
  COFTD[29] = 1.60103788E-04;
  COFTD[30] = -8.37028992E-08;
  COFTD[31] = 1.33951376E-11;
  COFTD[32] = 3.21986735E-01;
  COFTD[33] = 1.60103788E-04;
  COFTD[34] = -8.37028992E-08;
  COFTD[35] = 1.33951376E-11;
  COFTD[36] = 3.28376576E-01;
  COFTD[37] = 1.63281054E-04;
  COFTD[38] = -8.53639868E-08;
  COFTD[39] = 1.36609647E-11;
  COFTD[40] = 3.36611429E-01;
  COFTD[41] = 1.61517586E-04;
  COFTD[42] = -8.45005044E-08;
  COFTD[43] = 1.35503199E-11;
  COFTD[44] = 4.25669899E-01;
  COFTD[45] = 8.57080839E-05;
  COFTD[46] = -4.40938041E-08;
  COFTD[47] = 7.44327050E-12;
  COFTD[48] = 2.93003439E-01;
  COFTD[49] = 3.61965587E-04;
  COFTD[50] = -1.82569446E-07;
  COFTD[51] = 2.78232356E-11;
  COFTD[52] = 1.26617710E-01;
  COFTD[53] = 5.61850794E-04;
  COFTD[54] = -2.65987131E-07;
  COFTD[55] = 3.85485209E-11;
  COFTD[56] = 1.27212495E-01;
  COFTD[57] = 5.64490080E-04;
  COFTD[58] = -2.67236602E-07;
  COFTD[59] = 3.87296021E-11;
  COFTD[60] = 1.44359429E-01;
  COFTD[61] = 5.45835171E-04;
  COFTD[62] = -2.60186017E-07;
  COFTD[63] = 3.78891500E-11;
  COFTD[64] = 4.26375047E-01;
  COFTD[65] = 8.43531681E-05;
  COFTD[66] = -4.33421152E-08;
  COFTD[67] = 7.32435551E-12;
  COFTD[68] = 1.42938361E-01;
  COFTD[69] = 7.20339571E-05;
  COFTD[70] = -3.76490844E-08;
  COFTD[71] = 6.02045275E-12;
  COFTD[72] = 0.00000000E+00;
  COFTD[73] = 0.00000000E+00;
  COFTD[74] = 0.00000000E+00;
  COFTD[75] = 0.00000000E+00;
  COFTD[76] = 2.36553509E-01;
  COFTD[77] = 4.20793242E-04;
  COFTD[78] = -2.08228234E-07;
  COFTD[79] = 3.11985904E-11;
  COFTD[80] = 1.83297235E-01;
  COFTD[81] = 5.45489977E-04;
  COFTD[82] = -2.62927358E-07;
  COFTD[83] = 3.85957579E-11;
  COFTD[84] = 2.38333491E-01;
  COFTD[85] = 4.23959563E-04;
  COFTD[86] = -2.09795078E-07;
  COFTD[87] = 3.14333488E-11;
  COFTD[88] = -1.62004323E-01;
  COFTD[89] = 7.99240856E-04;
  COFTD[90] = -3.19961609E-07;
  COFTD[91] = 4.17818927E-11;
  COFTD[92] = 1.83650603E-01;
  COFTD[93] = 5.46541596E-04;
  COFTD[94] = -2.63434241E-07;
  COFTD[95] = 3.86701645E-11;
  COFTD[96] = 1.04195016E-01;
  COFTD[97] = 5.86001980E-04;
  COFTD[98] = -2.74864326E-07;
  COFTD[99] = 3.95840947E-11;
  COFTD[100] = 1.04195016E-01;
  COFTD[101] = 5.86001980E-04;
  COFTD[102] = -2.74864326E-07;
  COFTD[103] = 3.95840947E-11;
  COFTD[104] = 1.05208775E-01;
  COFTD[105] = 5.91703451E-04;
  COFTD[106] = -2.77538602E-07;
  COFTD[107] = 3.99692258E-11;
  COFTD[108] = 1.10217028E-01;
  COFTD[109] = 5.91754604E-04;
  COFTD[110] = -2.78041731E-07;
  COFTD[111] = 4.00883897E-11;
  COFTD[112] = 2.02900996E-01;
  COFTD[113] = 5.11489444E-04;
  COFTD[114] = -2.48569774E-07;
  COFTD[115] = 3.67121815E-11;
  COFTD[116] = -1.08255079E-02;
  COFTD[117] = 7.78686183E-04;
  COFTD[118] = -3.46573249E-07;
  COFTD[119] = 4.82597196E-11;
  COFTD[120] = -1.48536606E-01;
  COFTD[121] = 8.35893509E-04;
  COFTD[122] = -3.41519408E-07;
  COFTD[123] = 4.51536160E-11;
  COFTD[124] = -1.48883849E-01;
  COFTD[125] = 8.37847629E-04;
  COFTD[126] = -3.42317799E-07;
  COFTD[127] = 4.52591744E-11;
  COFTD[128] = -1.19428242E-01;
  COFTD[129] = 8.33736487E-04;
  COFTD[130] = -3.48833578E-07;
  COFTD[131] = 4.67875348E-11;
  COFTD[132] = 2.04261935E-01;
  COFTD[133] = 5.09601696E-04;
  COFTD[134] = -2.47782296E-07;
  COFTD[135] = 3.66104608E-11;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[17];
  amrex::Real SIG[17];
  amrex::Real wt[17];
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

  // species 2: O
  Tci[2] = 1.316 * EPS[2];
  ai[2] = (5.55 * avogadro * avogadro * EPS[2] * boltzmann * 1e-24 * SIG[2] *
           SIG[2] * SIG[2]) /
          (wt[2] * wt[2]);
  bi[2] = 0.855 * avogadro * 1e-24 * SIG[2] * SIG[2] * SIG[2] / (wt[2]);
  acentric_i[2] = 0.0;

  // species 3: O2
  // Imported from NIST
  Tci[3] = 154.581000;
  ai[3] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[3] * Tci[3] / (wt[3] * wt[3] * 50.430466);
  bi[3] = 0.08664 * Rcst * Tci[3] / (wt[3] * 50.430466);
  acentric_i[3] = 0.022200;

  // species 4: OH
  Tci[4] = 1.316 * EPS[4];
  ai[4] = (5.55 * avogadro * avogadro * EPS[4] * boltzmann * 1e-24 * SIG[4] *
           SIG[4] * SIG[4]) /
          (wt[4] * wt[4]);
  bi[4] = 0.855 * avogadro * 1e-24 * SIG[4] * SIG[4] * SIG[4] / (wt[4]);
  acentric_i[4] = 0.0;

  // species 5: H2O
  // Imported from NIST
  Tci[5] = 647.096000;
  ai[5] = 1e6 * 0.42748 * Rcst * Rcst * Tci[5] * Tci[5] /
          (wt[5] * wt[5] * 220.640000);
  bi[5] = 0.08664 * Rcst * Tci[5] / (wt[5] * 220.640000);
  acentric_i[5] = 0.344300;

  // species 6: HO2
  Tci[6] = 1.316 * EPS[6];
  ai[6] = (5.55 * avogadro * avogadro * EPS[6] * boltzmann * 1e-24 * SIG[6] *
           SIG[6] * SIG[6]) /
          (wt[6] * wt[6]);
  bi[6] = 0.855 * avogadro * 1e-24 * SIG[6] * SIG[6] * SIG[6] / (wt[6]);
  acentric_i[6] = 0.0;

  // species 7: CH2
  Tci[7] = 1.316 * EPS[7];
  ai[7] = (5.55 * avogadro * avogadro * EPS[7] * boltzmann * 1e-24 * SIG[7] *
           SIG[7] * SIG[7]) /
          (wt[7] * wt[7]);
  bi[7] = 0.855 * avogadro * 1e-24 * SIG[7] * SIG[7] * SIG[7] / (wt[7]);
  acentric_i[7] = 0.0;

  // species 8: CH2(S)
  Tci[8] = 1.316 * EPS[8];
  ai[8] = (5.55 * avogadro * avogadro * EPS[8] * boltzmann * 1e-24 * SIG[8] *
           SIG[8] * SIG[8]) /
          (wt[8] * wt[8]);
  bi[8] = 0.855 * avogadro * 1e-24 * SIG[8] * SIG[8] * SIG[8] / (wt[8]);
  acentric_i[8] = 0.0;

  // species 9: CH3
  Tci[9] = 1.316 * EPS[9];
  ai[9] = (5.55 * avogadro * avogadro * EPS[9] * boltzmann * 1e-24 * SIG[9] *
           SIG[9] * SIG[9]) /
          (wt[9] * wt[9]);
  bi[9] = 0.855 * avogadro * 1e-24 * SIG[9] * SIG[9] * SIG[9] / (wt[9]);
  acentric_i[9] = 0.0;

  // species 10: CH4
  // Imported from NIST
  Tci[10] = 190.560000;
  ai[10] = 1e6 * 0.42748 * Rcst * Rcst * Tci[10] * Tci[10] /
           (wt[10] * wt[10] * 45.990000);
  bi[10] = 0.08664 * Rcst * Tci[10] / (wt[10] * 45.990000);
  acentric_i[10] = 0.011000;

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

  // species 13: HCO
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

  // species 15: CH2OH
  Tci[15] = 1.316 * EPS[15];
  ai[15] = (5.55 * avogadro * avogadro * EPS[15] * boltzmann * 1e-24 * SIG[15] *
            SIG[15] * SIG[15]) /
           (wt[15] * wt[15]);
  bi[15] = 0.855 * avogadro * 1e-24 * SIG[15] * SIG[15] * SIG[15] / (wt[15]);
  acentric_i[15] = 0.0;

  // species 16: N2
  // Imported from NIST
  Tci[16] = 126.192000;
  ai[16] = 1e6 * 0.42748 * Rcst * Rcst * Tci[16] * Tci[16] /
           (wt[16] * wt[16] * 33.958000);
  bi[16] = 0.08664 * Rcst * Tci[16] / (wt[16] * 33.958000);
  acentric_i[16] = 0.037200;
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

  // species 2: O
  // Computed from Lennard-Jones
  sqrtOneOverTc[2] = 9.7460146948181e-02;
  sqrtAsti[2] = 4.2500156012386e+04;
  Bi[2] = 6.6930234851885e-01;
  Fomega[2] = 4.8508000000000e-01;

  // species 3: O2
  // Imported from NIST
  sqrtOneOverTc[3] = 8.0430717653241e-02;
  sqrtAsti[3] = 3.6981006484573e+04;
  Bi[3] = 6.9006941683238e-01;
  Fomega[3] = 5.1945301904908e-01;

  // species 4: OH
  // Computed from Lennard-Jones
  sqrtOneOverTc[4] = 9.7460146948181e-02;
  sqrtAsti[4] = 3.9981183985545e+04;
  Bi[4] = 6.2963299076575e-01;
  Fomega[4] = 4.8508000000000e-01;

  // species 5: H2O
  // Imported from NIST
  sqrtOneOverTc[5] = 3.9311140369715e-02;
  sqrtAsti[5] = 1.3145716516138e+05;
  Bi[5] = 1.1727425465638e+00;
  Fomega[5] = 1.0013577274636e+00;

  // species 6: HO2
  // Computed from Lennard-Jones
  sqrtOneOverTc[6] = 8.4114315417892e-02;
  sqrtAsti[6] = 3.3657825710980e+04;
  Bi[6] = 6.4505861132042e-01;
  Fomega[6] = 4.8508000000000e-01;

  // species 7: CH2
  // Computed from Lennard-Jones
  sqrtOneOverTc[7] = 7.2642504557751e-02;
  sqrtAsti[7] = 1.0564067619908e+05;
  Bi[7] = 2.0142023516102e+00;
  Fomega[7] = 4.8508000000000e-01;

  // species 8: CH2(S)
  // Computed from Lennard-Jones
  sqrtOneOverTc[8] = 7.2642504557751e-02;
  sqrtAsti[8] = 1.0564067619908e+05;
  Bi[8] = 2.0142023516102e+00;
  Fomega[8] = 4.8508000000000e-01;

  // species 9: CH3
  // Computed from Lennard-Jones
  sqrtOneOverTc[9] = 7.2642504557751e-02;
  sqrtAsti[9] = 9.8558148656101e+04;
  Bi[9] = 1.8791630452967e+00;
  Fomega[9] = 4.8508000000000e-01;

  // species 10: CH4
  // Imported from NIST
  sqrtOneOverTc[10] = 7.2440948474968e-02;
  sqrtAsti[10] = 9.5215224135411e+04;
  Bi[10] = 1.8605238111914e+00;
  Fomega[10] = 5.0213035482700e-01;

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

  // species 13: HCO
  // Computed from Lennard-Jones
  sqrtOneOverTc[13] = 3.9062261583604e-02;
  sqrtAsti[13] = 8.7202351509582e+04;
  Bi[13] = 8.2098075206475e-01;
  Fomega[13] = 4.8508000000000e-01;

  // species 14: CH2O
  // Computed from Lennard-Jones
  sqrtOneOverTc[14] = 3.9062261583604e-02;
  sqrtAsti[14] = 8.4274889632487e+04;
  Bi[14] = 7.9341968505345e-01;
  Fomega[14] = 4.8508000000000e-01;

  // species 15: CH2OH
  // Computed from Lennard-Jones
  sqrtOneOverTc[15] = 4.2687825036676e-02;
  sqrtAsti[15] = 7.7751566794340e+04;
  Bi[15] = 8.3360142526260e-01;
  Fomega[15] = 4.8508000000000e-01;

  // species 16: N2
  // Imported from NIST
  sqrtOneOverTc[16] = 8.9019282240563e-02;
  sqrtAsti[16] = 4.2022083887070e+04;
  Bi[16] = 9.5558005529504e-01;
  Fomega[16] = 5.4259343186608e-01;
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
