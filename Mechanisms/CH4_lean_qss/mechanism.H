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
2  C
3  N
*/

// Species
#define H2_ID 0
#define H_ID 1
#define O_ID 2
#define O2_ID 3
#define OH_ID 4
#define H2O_ID 5
#define HO2_ID 6
#define CH3_ID 7
#define CH4_ID 8
#define CO_ID 9
#define CO2_ID 10
#define CH2O_ID 11
#define N2_ID 12

#define NUM_GAS_ELEMENTS 4      // Elements in the homogeneous phase
#define NUM_QSSA_GAS_SPECIES 13 // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 73    // Reactions in the homogeneous phase

#define SITE_DENSITY 0.000000E+00 // mol/cm^2

#define NUM_SURFACE_ELEMENTS 0  // Additional elements in heterogeneous phase
#define NUM_SURFACE_SPECIES 0   // Species in the heterogeneous phase
#define NUM_SURFACE_REACTIONS 0 // Reactions in the heterogeneous phase

#define NUM_ELEMENTS (NUM_GAS_ELEMENTS + NUM_SURFACE_ELEMENTS)
#define NUM_SPECIES (NUM_QSSA_GAS_SPECIES + NUM_SURFACE_SPECIES)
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
  kk = 13;
  ii = 73;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 1.008000;  // H
  awt[1] = 15.999000; // O
  awt[2] = 12.011000; // C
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
  for (int id = 0; id < kd * 13; ++id) {
    ncf[id] = 0;
  }

  // H2
  ncf[0 * kd + 0] = 2; // H

  // H
  ncf[1 * kd + 0] = 1; // H

  // O
  ncf[2 * kd + 1] = 1; // O

  // O2
  ncf[3 * kd + 1] = 2; // O

  // OH
  ncf[4 * kd + 0] = 1; // H
  ncf[4 * kd + 1] = 1; // O

  // H2O
  ncf[5 * kd + 0] = 2; // H
  ncf[5 * kd + 1] = 1; // O

  // HO2
  ncf[6 * kd + 0] = 1; // H
  ncf[6 * kd + 1] = 2; // O

  // CH3
  ncf[7 * kd + 2] = 1; // C
  ncf[7 * kd + 0] = 3; // H

  // CH4
  ncf[8 * kd + 2] = 1; // C
  ncf[8 * kd + 0] = 4; // H

  // CO
  ncf[9 * kd + 2] = 1; // C
  ncf[9 * kd + 1] = 1; // O

  // CO2
  ncf[10 * kd + 2] = 1; // C
  ncf[10 * kd + 1] = 2; // O

  // CH2O
  ncf[11 * kd + 2] = 1; // C
  ncf[11 * kd + 0] = 2; // H
  ncf[11 * kd + 1] = 1; // O

  // N2
  ncf[12 * kd + 3] = 2; // N
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[13] = {
  4.9603174603174605e-01, // H2
  9.9206349206349209e-01, // H
  6.2503906494155881e-02, // O
  3.1251953247077940e-02, // O2
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.0297521662727988e-02, // HO2
  6.6511473229132020e-02, // CH3
  6.2332481456086768e-02, // CH4
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  3.3304469459801506e-02, // CH2O
  3.5696437495537948e-02, // N2
};
#endif
const amrex::Real h_global_imw[13] = {
  4.9603174603174605e-01, // H2
  9.9206349206349209e-01, // H
  6.2503906494155881e-02, // O
  3.1251953247077940e-02, // O2
  5.8799317927912029e-02, // OH
  5.5509297807382736e-02, // H2O
  3.0297521662727988e-02, // HO2
  6.6511473229132020e-02, // CH3
  6.2332481456086768e-02, // CH4
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  3.3304469459801506e-02, // CH2O
  3.5696437495537948e-02, // N2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[13] = {
  2.0160000000000000e+00, // H2
  1.0080000000000000e+00, // H
  1.5999000000000001e+01, // O
  3.1998000000000001e+01, // O2
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  3.3006000000000000e+01, // HO2
  1.5035000000000000e+01, // CH3
  1.6042999999999999e+01, // CH4
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  3.0026000000000000e+01, // CH2O
  2.8013999999999999e+01, // N2
};
#endif
const amrex::Real h_global_mw[13] = {
  2.0160000000000000e+00, // H2
  1.0080000000000000e+00, // H
  1.5999000000000001e+01, // O
  3.1998000000000001e+01, // O2
  1.7007000000000001e+01, // OH
  1.8015000000000001e+01, // H2O
  3.3006000000000000e+01, // HO2
  1.5035000000000000e+01, // CH3
  1.6042999999999999e+01, // CH4
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  3.0026000000000000e+01, // CH2O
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
  imw_new[7] = 6.6511473229132020e-02;  // CH3
  imw_new[8] = 6.2332481456086768e-02;  // CH4
  imw_new[9] = 3.5701535166012141e-02;  // CO
  imw_new[10] = 2.2722624917630486e-02; // CO2
  imw_new[11] = 3.3304469459801506e-02; // CH2O
  imw_new[12] = 3.5696437495537948e-02; // N2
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
  mw_new[7] = 1.5035000000000000e+01;  // CH3
  mw_new[8] = 1.6042999999999999e+01;  // CH4
  mw_new[9] = 2.8009999999999998e+01;  // CO
  mw_new[10] = 4.4009000000000000e+01; // CO2
  mw_new[11] = 3.0026000000000000e+01; // CH2O
  mw_new[12] = 2.8013999999999999e+01; // N2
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
    // species 7: CH3
    species[7] =
      +(+3.673590400000000e+00 - Shift) +
      T * (2.010951750000000e-03 +
           T * (5.730218560000000e-06 +
                T * (-6.871174250000000e-09 + T * (2.543857340000000e-12))));
    // species 8: CH4
    species[8] =
      +(+5.149876130000000e+00 - Shift) +
      T * (-1.367097880000000e-02 +
           T * (4.918005990000000e-05 +
                T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))));
    // species 9: CO
    species[9] =
      +(+3.579533470000000e+00 - Shift) +
      T * (-6.103536800000000e-04 +
           T * (1.016814330000000e-06 +
                T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))));
    // species 10: CO2
    species[10] =
      +(+2.356773520000000e+00 - Shift) +
      T * (8.984596770000000e-03 +
           T * (-7.123562690000000e-06 +
                T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))));
    // species 11: CH2O
    species[11] =
      +(+4.793723150000000e+00 - Shift) +
      T * (-9.908333690000000e-03 +
           T * (3.732200080000000e-05 +
                T * (-3.792852610000000e-08 + T * (1.317726520000000e-11))));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +(+2.285717720000000e+00 - Shift) +
      T * (7.239900370000000e-03 +
           T * (-2.987143480000000e-06 +
                T * (5.956846440000000e-10 + T * (-4.671543940000000e-14))));
    // species 8: CH4
    species[8] =
      +(+7.485149500000000e-02 - Shift) +
      T * (1.339094670000000e-02 +
           T * (-5.732858090000000e-06 +
                T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))));
    // species 9: CO
    species[9] =
      +(+2.715185610000000e+00 - Shift) +
      T * (2.062527430000000e-03 +
           T * (-9.988257710000001e-07 +
                T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))));
    // species 10: CO2
    species[10] =
      +(+3.857460290000000e+00 - Shift) +
      T * (4.414370260000000e-03 +
           T * (-2.214814040000000e-06 +
                T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))));
    // species 11: CH2O
    species[11] =
      +(+1.760690080000000e+00 - Shift) +
      T * (9.200000820000000e-03 +
           T * (-4.422588130000000e-06 +
                T * (1.006412120000000e-09 + T * (-8.838556400000001e-14))));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +1.644499880000000e+04 * invT + (+2.069026070000000e+00 - Shift) -
      3.673590400000000e+00 * logT +
      T * (-1.005475875000000e-03 +
           T * (-9.550364266666668e-07 +
                T * (5.725978541666666e-10 + T * (-1.271928670000000e-13))));
    // species 8: CH4
    species[8] =
      -1.024664760000000e+04 * invT + (+9.791179889999999e+00 - Shift) -
      5.149876130000000e+00 * logT +
      T * (6.835489400000000e-03 +
           T * (-8.196676650000000e-06 +
                T * (4.039525216666667e-09 + T * (-8.334697800000000e-13))));
    // species 9: CO
    species[9] =
      -1.434408600000000e+04 * invT + (+7.112418999999992e-02 - Shift) -
      3.579533470000000e+00 * logT +
      T * (3.051768400000000e-04 +
           T * (-1.694690550000000e-07 +
                T * (-7.558382366666667e-11 + T * (4.522122495000000e-14))));
    // species 10: CO2
    species[10] =
      -4.837196970000000e+04 * invT + (-7.544278700000000e+00 - Shift) -
      2.356773520000000e+00 * logT +
      T * (-4.492298385000000e-03 +
           T * (1.187260448333333e-06 +
                T * (-2.049325183333333e-10 + T * (7.184977399999999e-15))));
    // species 11: CH2O
    species[11] =
      -1.430895670000000e+04 * invT + (+4.190910250000000e+00 - Shift) -
      4.793723150000000e+00 * logT +
      T * (4.954166845000000e-03 +
           T * (-6.220333466666666e-06 +
                T * (3.160710508333333e-09 + T * (-6.588632600000000e-13))));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +1.677558430000000e+04 * invT + (-6.194354070000000e+00 - Shift) -
      2.285717720000000e+00 * logT +
      T * (-3.619950185000000e-03 +
           T * (4.978572466666667e-07 +
                T * (-4.964038700000000e-11 + T * (2.335771970000000e-15))));
    // species 8: CH4
    species[8] =
      -9.468344590000001e+03 * invT + (-1.836246650500000e+01 - Shift) -
      7.485149500000000e-02 * logT +
      T * (-6.695473350000000e-03 +
           T * (9.554763483333333e-07 +
                T * (-1.019104458333333e-10 + T * (5.090761500000000e-15))));
    // species 9: CO
    species[9] =
      -1.415187240000000e+04 * invT + (-5.103502110000000e+00 - Shift) -
      2.715185610000000e+00 * logT +
      T * (-1.031263715000000e-03 +
           T * (1.664709618333334e-07 +
                T * (-1.917108400000000e-11 + T * (1.018238580000000e-15))));
    // species 10: CO2
    species[10] =
      -4.875916600000000e+04 * invT + (+1.585822230000000e+00 - Shift) -
      3.857460290000000e+00 * logT +
      T * (-2.207185130000000e-03 +
           T * (3.691356733333334e-07 +
                T * (-4.362418233333334e-11 + T * (2.360420820000000e-15))));
    // species 11: CH2O
    species[11] =
      -1.399583230000000e+04 * invT + (-1.189563292000000e+01 - Shift) -
      1.760690080000000e+00 * logT +
      T * (-4.600000410000000e-03 +
           T * (7.370980216666666e-07 +
                T * (-8.386767666666666e-11 + T * (4.419278200000001e-15))));
    // species 12: N2
    species[12] =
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

// compute the g/(RT) at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
gibbs_qss(amrex::Real* species, const amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;
  const amrex::Real logT = log(T);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: CH2
    species[0] =
      +4.600404010000000e+04 * invT + 2.200146820000000e+00 -
      3.762678670000000e+00 * logT +
      T * (-4.844360715000000e-04 +
           T * (-4.658164016666667e-07 +
                T * (3.209092941666667e-10 + T * (-8.437085950000000e-14))));
    // species 1: CH2(S)
    species[1] =
      +5.049681630000000e+04 * invT + 4.967723077000000e+00 -
      4.198604110000000e+00 * logT +
      T * (1.183307095000000e-03 +
           T * (-1.372160366666667e-06 +
                T * (5.573466508333334e-10 + T * (-9.715736850000000e-14))));
    // species 2: HCO
    species[2] =
      +3.839564960000000e+03 * invT + 8.268134100000002e-01 -
      4.221185840000000e+00 * logT +
      T * (1.621962660000000e-03 +
           T * (-2.296657433333333e-06 +
                T * (1.109534108333333e-09 + T * (-2.168844325000000e-13))));
    // species 3: CH2OH
    species[3] =
      -3.193913670000000e+03 * invT - 1.609133250000000e+00 -
      3.863889180000000e+00 * logT +
      T * (-2.798361520000000e-03 +
           T * (-9.887863183333334e-07 +
                T * (8.711001000000001e-10 + T * (-2.184836390000000e-13))));
  } else {
    // species 0: CH2
    species[0] =
      +4.626360400000000e+04 * invT - 3.297092110000000e+00 -
      2.874101130000000e+00 * logT +
      T * (-1.828196460000000e-03 +
           T * (2.348243283333333e-07 +
                T * (-2.168162908333333e-11 + T * (9.386378350000000e-16))));
    // species 1: CH2(S)
    species[1] =
      +5.092599970000000e+04 * invT - 6.334463270000000e+00 -
      2.292038420000000e+00 * logT +
      T * (-2.327943185000000e-03 +
           T * (3.353199116666667e-07 +
                T * (-3.482550000000000e-11 + T * (1.698581825000000e-15))));
    // species 2: HCO
    species[2] =
      +4.011918150000000e+03 * invT - 7.026170540000000e+00 -
      2.772174380000000e+00 * logT +
      T * (-2.478477630000000e-03 +
           T * (4.140760216666667e-07 +
                T * (-4.909681483333334e-11 + T * (2.667543555000000e-15))));
    // species 3: CH2OH
    species[3] =
      -3.242506270000000e+03 * invT - 2.117766459999999e+00 -
      3.692665690000000e+00 * logT +
      T * (-4.322883985000000e-03 +
           T * (6.251685333333334e-07 +
                T * (-6.560288633333334e-11 + T * (3.242771005000000e-15))));
  }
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
    // species 7: CH3
    species[7] =
      +(+3.673590400000000e+00 - Shift) + 1.644499880000000e+04 * invT +
      T * (1.005475875000000e-03 +
           T * (1.910072853333334e-06 +
                T * (-1.717793562500000e-09 + T * (5.087714680000000e-13))));
    // species 8: CH4
    species[8] =
      +(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
      T * (-6.835489400000000e-03 +
           T * (1.639335330000000e-05 +
                T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))));
    // species 9: CO
    species[9] =
      +(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
      T * (-3.051768400000000e-04 +
           T * (3.389381100000000e-07 +
                T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))));
    // species 10: CO2
    species[10] =
      +(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
      T * (4.492298385000000e-03 +
           T * (-2.374520896666666e-06 +
                T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))));
    // species 11: CH2O
    species[11] =
      +(+4.793723150000000e+00 - Shift) - 1.430895670000000e+04 * invT +
      T * (-4.954166845000000e-03 +
           T * (1.244066693333333e-05 +
                T * (-9.482131524999999e-09 + T * (2.635453040000000e-12))));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +(+2.285717720000000e+00 - Shift) + 1.677558430000000e+04 * invT +
      T * (3.619950185000000e-03 +
           T * (-9.957144933333333e-07 +
                T * (1.489211610000000e-10 + T * (-9.343087880000001e-15))));
    // species 8: CH4
    species[8] =
      +(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
      T * (6.695473350000000e-03 +
           T * (-1.910952696666667e-06 +
                T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))));
    // species 9: CO
    species[9] =
      +(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
      T * (1.031263715000000e-03 +
           T * (-3.329419236666667e-07 +
                T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))));
    // species 10: CO2
    species[10] =
      +(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
      T * (2.207185130000000e-03 +
           T * (-7.382713466666667e-07 +
                T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))));
    // species 11: CH2O
    species[11] =
      +(+1.760690080000000e+00 - Shift) - 1.399583230000000e+04 * invT +
      T * (4.600000410000000e-03 +
           T * (-1.474196043333333e-06 +
                T * (2.516030300000000e-10 + T * (-1.767711280000000e-14))));
    // species 12: N2
    species[12] =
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

// compute the h/(RT) at the given temperature (Eq 20)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
speciesEnthalpy_qss(amrex::Real* species, const amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: CH2
    species[0] =
      +3.762678670000000e+00 + 4.600404010000000e+04 * invT +
      T * (4.844360715000000e-04 +
           T * (9.316328033333334e-07 +
                T * (-9.627278825000001e-10 + T * (3.374834380000000e-13))));
    // species 1: CH2(S)
    species[1] =
      +4.198604110000000e+00 + 5.049681630000000e+04 * invT +
      T * (-1.183307095000000e-03 +
           T * (2.744320733333333e-06 +
                T * (-1.672039952500000e-09 + T * (3.886294740000000e-13))));
    // species 2: HCO
    species[2] =
      +4.221185840000000e+00 + 3.839564960000000e+03 * invT +
      T * (-1.621962660000000e-03 +
           T * (4.593314866666667e-06 +
                T * (-3.328602325000000e-09 + T * (8.675377300000000e-13))));
    // species 3: CH2OH
    species[3] =
      +3.863889180000000e+00 - 3.193913670000000e+03 * invT +
      T * (2.798361520000000e-03 +
           T * (1.977572636666667e-06 +
                T * (-2.613300300000000e-09 + T * (8.739345560000000e-13))));
  } else {
    // species 0: CH2
    species[0] =
      +2.874101130000000e+00 + 4.626360400000000e+04 * invT +
      T * (1.828196460000000e-03 +
           T * (-4.696486566666667e-07 +
                T * (6.504488725000000e-11 + T * (-3.754551340000000e-15))));
    // species 1: CH2(S)
    species[1] =
      +2.292038420000000e+00 + 5.092599970000000e+04 * invT +
      T * (2.327943185000000e-03 +
           T * (-6.706398233333333e-07 +
                T * (1.044765000000000e-10 + T * (-6.794327300000000e-15))));
    // species 2: HCO
    species[2] =
      +2.772174380000000e+00 + 4.011918150000000e+03 * invT +
      T * (2.478477630000000e-03 +
           T * (-8.281520433333334e-07 +
                T * (1.472904445000000e-10 + T * (-1.067017422000000e-14))));
    // species 3: CH2OH
    species[3] =
      +3.692665690000000e+00 - 3.242506270000000e+03 * invT +
      T * (4.322883985000000e-03 +
           T * (-1.250337066666667e-06 +
                T * (1.968086590000000e-10 + T * (-1.297108402000000e-14))));
  }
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
    // species 7: CH3
    species[7] =
      +3.673590400000000e+00 * logT + 1.604564330000000e+00 +
      T * (2.010951750000000e-03 +
           T * (2.865109280000000e-06 +
                T * (-2.290391416666667e-09 + T * (6.359643350000000e-13))));
    // species 8: CH4
    species[8] =
      +5.149876130000000e+00 * logT - 4.641303760000000e+00 +
      T * (-1.367097880000000e-02 +
           T * (2.459002995000000e-05 +
                T * (-1.615810086666667e-08 + T * (4.167348900000000e-12))));
    // species 9: CO
    species[9] =
      +3.579533470000000e+00 * logT + 3.508409280000000e+00 +
      T * (-6.103536800000000e-04 +
           T * (5.084071650000000e-07 +
                T * (3.023352946666667e-10 + T * (-2.261061247500000e-13))));
    // species 10: CO2
    species[10] =
      +2.356773520000000e+00 * logT + 9.901052220000000e+00 +
      T * (8.984596770000000e-03 +
           T * (-3.561781345000000e-06 +
                T * (8.197300733333333e-10 + T * (-3.592488700000000e-14))));
    // species 11: CH2O
    species[11] =
      +4.793723150000000e+00 * logT + 6.028129000000000e-01 +
      T * (-9.908333690000000e-03 +
           T * (1.866100040000000e-05 +
                T * (-1.264284203333333e-08 + T * (3.294316300000000e-12))));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +2.285717720000000e+00 * logT + 8.480071790000000e+00 +
      T * (7.239900370000000e-03 +
           T * (-1.493571740000000e-06 +
                T * (1.985615480000000e-10 + T * (-1.167885985000000e-14))));
    // species 8: CH4
    species[8] =
      +7.485149500000000e-02 * logT + 1.843731800000000e+01 +
      T * (1.339094670000000e-02 +
           T * (-2.866429045000000e-06 +
                T * (4.076417833333333e-10 + T * (-2.545380750000000e-14))));
    // species 9: CO
    species[9] =
      +2.715185610000000e+00 * logT + 7.818687720000000e+00 +
      T * (2.062527430000000e-03 +
           T * (-4.994128855000000e-07 +
                T * (7.668433600000000e-11 + T * (-5.091192900000000e-15))));
    // species 10: CO2
    species[10] =
      +3.857460290000000e+00 * logT + 2.271638060000000e+00 +
      T * (4.414370260000000e-03 +
           T * (-1.107407020000000e-06 +
                T * (1.744967293333334e-10 + T * (-1.180210410000000e-14))));
    // species 11: CH2O
    species[11] =
      +1.760690080000000e+00 * logT + 1.365632300000000e+01 +
      T * (9.200000820000000e-03 +
           T * (-2.211294065000000e-06 +
                T * (3.354707066666666e-10 + T * (-2.209639100000000e-14))));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +2.010951750000000e-03 +
      T * (1.146043712000000e-05 +
           T * (-2.061352275000000e-08 + T * (1.017542936000000e-11)));
    // species 8: CH4
    species[8] =
      -1.367097880000000e-02 +
      T * (9.836011980000000e-05 +
           T * (-1.454229078000000e-07 + T * (6.667758240000000e-11)));
    // species 9: CO
    species[9] =
      -6.103536800000000e-04 +
      T * (2.033628660000000e-06 +
           T * (2.721017652000000e-09 + T * (-3.617697996000000e-12)));
    // species 10: CO2
    species[10] =
      +8.984596770000000e-03 +
      T * (-1.424712538000000e-05 +
           T * (7.377570659999999e-09 + T * (-5.747981920000000e-13)));
    // species 11: CH2O
    species[11] =
      -9.908333690000000e-03 +
      T * (7.464400160000000e-05 +
           T * (-1.137855783000000e-07 + T * (5.270906080000000e-11)));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    species[7] =
      +7.239900370000000e-03 +
      T * (-5.974286960000000e-06 +
           T * (1.787053932000000e-09 + T * (-1.868617576000000e-13)));
    // species 8: CH4
    species[8] =
      +1.339094670000000e-02 +
      T * (-1.146571618000000e-05 +
           T * (3.668776050000000e-09 + T * (-4.072609200000000e-13)));
    // species 9: CO
    species[9] =
      +2.062527430000000e-03 +
      T * (-1.997651542000000e-06 +
           T * (6.901590240000000e-10 + T * (-8.145908640000000e-14)));
    // species 10: CO2
    species[10] =
      +4.414370260000000e-03 +
      T * (-4.429628080000000e-06 +
           T * (1.570470564000000e-09 + T * (-1.888336656000000e-13)));
    // species 11: CH2O
    species[11] =
      +9.200000820000000e-03 +
      T * (-8.845176259999999e-06 +
           T * (3.019236360000000e-09 + T * (-3.535422560000000e-13)));
    // species 12: N2
    species[12] =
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
    // species 7: CH3
    result +=
      y[7] *
      (+(+3.673590400000000e+00 - Shift) +
       T * (2.010951750000000e-03 +
            T * (5.730218560000000e-06 +
                 T * (-6.871174250000000e-09 + T * (2.543857340000000e-12))))) *
      0.0665114732291320;
    // species 8: CH4
    result +=
      y[8] *
      (+(+5.149876130000000e+00 - Shift) +
       T * (-1.367097880000000e-02 +
            T * (4.918005990000000e-05 +
                 T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))))) *
      0.0623324814560868;
    // species 9: CO
    result +=
      y[9] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 10: CO2
    result +=
      y[10] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
    // species 11: CH2O
    result +=
      y[11] *
      (+(+4.793723150000000e+00 - Shift) +
       T * (-9.908333690000000e-03 +
            T * (3.732200080000000e-05 +
                 T * (-3.792852610000000e-08 + T * (1.317726520000000e-11))))) *
      0.0333044694598015;
    // species 12: N2
    result +=
      y[12] *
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
    // species 7: CH3
    result +=
      y[7] *
      (+(+2.285717720000000e+00 - Shift) +
       T * (7.239900370000000e-03 +
            T * (-2.987143480000000e-06 +
                 T * (5.956846440000000e-10 + T * (-4.671543940000000e-14))))) *
      0.0665114732291320;
    // species 8: CH4
    result +=
      y[8] *
      (+(+7.485149500000000e-02 - Shift) +
       T * (1.339094670000000e-02 +
            T * (-5.732858090000000e-06 +
                 T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))))) *
      0.0623324814560868;
    // species 9: CO
    result +=
      y[9] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 10: CO2
    result +=
      y[10] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
    // species 11: CH2O
    result +=
      y[11] *
      (+(+1.760690080000000e+00 - Shift) +
       T * (9.200000820000000e-03 +
            T * (-4.422588130000000e-06 +
                 T * (1.006412120000000e-09 + T * (-8.838556400000001e-14))))) *
      0.0333044694598015;
    // species 12: N2
    result +=
      y[12] *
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
    // species 7: CH3
    result +=
      y[7] *
      (+(+3.673590400000000e+00 - Shift) + 1.644499880000000e+04 * invT +
       T * (1.005475875000000e-03 +
            T * (1.910072853333334e-06 +
                 T * (-1.717793562500000e-09 + T * (5.087714680000000e-13))))) *
      0.0665114732291320;
    // species 8: CH4
    result +=
      y[8] *
      (+(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
       T * (-6.835489400000000e-03 +
            T * (1.639335330000000e-05 +
                 T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))))) *
      0.0623324814560868;
    // species 9: CO
    result +=
      y[9] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    // species 10: CO2
    result +=
      y[10] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    // species 11: CH2O
    result +=
      y[11] *
      (+(+4.793723150000000e+00 - Shift) - 1.430895670000000e+04 * invT +
       T * (-4.954166845000000e-03 +
            T * (1.244066693333333e-05 +
                 T * (-9.482131524999999e-09 + T * (2.635453040000000e-12))))) *
      0.0333044694598015;
    // species 12: N2
    result +=
      y[12] *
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
    // species 7: CH3
    result +=
      y[7] *
      (+(+2.285717720000000e+00 - Shift) + 1.677558430000000e+04 * invT +
       T * (3.619950185000000e-03 +
            T * (-9.957144933333333e-07 +
                 T * (1.489211610000000e-10 + T * (-9.343087880000001e-15))))) *
      0.0665114732291320;
    // species 8: CH4
    result +=
      y[8] *
      (+(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
       T * (6.695473350000000e-03 +
            T * (-1.910952696666667e-06 +
                 T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))))) *
      0.0623324814560868;
    // species 9: CO
    result +=
      y[9] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    // species 10: CO2
    result +=
      y[10] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    // species 11: CH2O
    result +=
      y[11] *
      (+(+1.760690080000000e+00 - Shift) - 1.399583230000000e+04 * invT +
       T * (4.600000410000000e-03 +
            T * (-1.474196043333333e-06 +
                 T * (2.516030300000000e-10 + T * (-1.767711280000000e-14))))) *
      0.0333044694598015;
    // species 12: N2
    result +=
      y[12] *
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
    // species 7: CH3
    result_mean +=
      y[7] *
      (+(+3.673590400000000e+00 - Shift) + 1.644499880000000e+04 * invT +
       T * (1.005475875000000e-03 +
            T * (1.910072853333334e-06 +
                 T * (-1.717793562500000e-09 + T * (5.087714680000000e-13))))) *
      0.0665114732291320;
    result_cap +=
      y[7] *
      (+(+3.673590400000000e+00 - Shift) +
       T * (2.010951750000000e-03 +
            T * (5.730218560000000e-06 +
                 T * (-6.871174250000000e-09 + T * (2.543857340000000e-12))))) *
      0.0665114732291320;
    // species 8: CH4
    result_mean +=
      y[8] *
      (+(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
       T * (-6.835489400000000e-03 +
            T * (1.639335330000000e-05 +
                 T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))))) *
      0.0623324814560868;
    result_cap +=
      y[8] *
      (+(+5.149876130000000e+00 - Shift) +
       T * (-1.367097880000000e-02 +
            T * (4.918005990000000e-05 +
                 T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))))) *
      0.0623324814560868;
    // species 9: CO
    result_mean +=
      y[9] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[9] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 10: CO2
    result_mean +=
      y[10] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[10] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
    // species 11: CH2O
    result_mean +=
      y[11] *
      (+(+4.793723150000000e+00 - Shift) - 1.430895670000000e+04 * invT +
       T * (-4.954166845000000e-03 +
            T * (1.244066693333333e-05 +
                 T * (-9.482131524999999e-09 + T * (2.635453040000000e-12))))) *
      0.0333044694598015;
    result_cap +=
      y[11] *
      (+(+4.793723150000000e+00 - Shift) +
       T * (-9.908333690000000e-03 +
            T * (3.732200080000000e-05 +
                 T * (-3.792852610000000e-08 + T * (1.317726520000000e-11))))) *
      0.0333044694598015;
    // species 12: N2
    result_mean +=
      y[12] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[12] *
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
    // species 7: CH3
    result_mean +=
      y[7] *
      (+(+2.285717720000000e+00 - Shift) + 1.677558430000000e+04 * invT +
       T * (3.619950185000000e-03 +
            T * (-9.957144933333333e-07 +
                 T * (1.489211610000000e-10 + T * (-9.343087880000001e-15))))) *
      0.0665114732291320;
    result_cap +=
      y[7] *
      (+(+2.285717720000000e+00 - Shift) +
       T * (7.239900370000000e-03 +
            T * (-2.987143480000000e-06 +
                 T * (5.956846440000000e-10 + T * (-4.671543940000000e-14))))) *
      0.0665114732291320;
    // species 8: CH4
    result_mean +=
      y[8] *
      (+(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
       T * (6.695473350000000e-03 +
            T * (-1.910952696666667e-06 +
                 T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))))) *
      0.0623324814560868;
    result_cap +=
      y[8] *
      (+(+7.485149500000000e-02 - Shift) +
       T * (1.339094670000000e-02 +
            T * (-5.732858090000000e-06 +
                 T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))))) *
      0.0623324814560868;
    // species 9: CO
    result_mean +=
      y[9] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    result_cap +=
      y[9] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 10: CO2
    result_mean +=
      y[10] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[10] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
    // species 11: CH2O
    result_mean +=
      y[11] *
      (+(+1.760690080000000e+00 - Shift) - 1.399583230000000e+04 * invT +
       T * (4.600000410000000e-03 +
            T * (-1.474196043333333e-06 +
                 T * (2.516030300000000e-10 + T * (-1.767711280000000e-14))))) *
      0.0333044694598015;
    result_cap +=
      y[11] *
      (+(+1.760690080000000e+00 - Shift) +
       T * (9.200000820000000e-03 +
            T * (-4.422588130000000e-06 +
                 T * (1.006412120000000e-09 + T * (-8.838556400000001e-14))))) *
      0.0333044694598015;
    // species 12: N2
    result_mean +=
      y[12] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[12] *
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
  x[0] = y[0] / (2.0160000000000000e+00 * YOW);
  x[1] = y[1] / (1.0080000000000000e+00 * YOW);
  x[2] = y[2] / (1.5999000000000001e+01 * YOW);
  x[3] = y[3] / (3.1998000000000001e+01 * YOW);
  x[4] = y[4] / (1.7007000000000001e+01 * YOW);
  x[5] = y[5] / (1.8015000000000001e+01 * YOW);
  x[6] = y[6] / (3.3006000000000000e+01 * YOW);
  x[7] = y[7] / (1.5035000000000000e+01 * YOW);
  x[8] = y[8] / (1.6042999999999999e+01 * YOW);
  x[9] = y[9] / (2.8009999999999998e+01 * YOW);
  x[10] = y[10] / (4.4009000000000000e+01 * YOW);
  x[11] = y[11] / (3.0026000000000000e+01 * YOW);
  x[12] = y[12] / (2.8013999999999999e+01 * YOW);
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
  XW += x[0] * 2.0160000000000000e+00;     // H2
  XW += x[1] * 1.0080000000000000e+00;     // H
  XW += x[2] * 1.5999000000000001e+01;     // O
  XW += x[3] * 3.1998000000000001e+01;     // O2
  XW += x[4] * 1.7007000000000001e+01;     // OH
  XW += x[5] * 1.8015000000000001e+01;     // H2O
  XW += x[6] * 3.3006000000000000e+01;     // HO2
  XW += x[7] * 1.5035000000000000e+01;     // CH3
  XW += x[8] * 1.6042999999999999e+01;     // CH4
  XW += x[9] * 2.8009999999999998e+01;     // CO
  XW += x[10] * 4.4009000000000000e+01;    // CO2
  XW += x[11] * 3.0026000000000000e+01;    // CH2O
  XW += x[12] * 2.8013999999999999e+01;    // N2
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
  W += c[0] * 2.0160000000000000e+00;  // H2
  W += c[1] * 1.0080000000000000e+00;  // H
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 3.1998000000000001e+01;  // O2
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 1.8015000000000001e+01;  // H2O
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 1.5035000000000000e+01;  // CH3
  W += c[8] * 1.6042999999999999e+01;  // CH4
  W += c[9] * 2.8009999999999998e+01;  // CO
  W += c[10] * 4.4009000000000000e+01; // CO2
  W += c[11] * 3.0026000000000000e+01; // CH2O
  W += c[12] * 2.8013999999999999e+01; // N2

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
  XW += x[0] * 2.0160000000000000e+00;       // H2
  XW += x[1] * 1.0080000000000000e+00;       // H
  XW += x[2] * 1.5999000000000001e+01;       // O
  XW += x[3] * 3.1998000000000001e+01;       // O2
  XW += x[4] * 1.7007000000000001e+01;       // OH
  XW += x[5] * 1.8015000000000001e+01;       // H2O
  XW += x[6] * 3.3006000000000000e+01;       // HO2
  XW += x[7] * 1.5035000000000000e+01;       // CH3
  XW += x[8] * 1.6042999999999999e+01;       // CH4
  XW += x[9] * 2.8009999999999998e+01;       // CO
  XW += x[10] * 4.4009000000000000e+01;      // CO2
  XW += x[11] * 3.0026000000000000e+01;      // CH2O
  XW += x[12] * 2.8013999999999999e+01;      // N2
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
  W += c[0] * 2.0160000000000000e+00;  // H2
  W += c[1] * 1.0080000000000000e+00;  // H
  W += c[2] * 1.5999000000000001e+01;  // O
  W += c[3] * 3.1998000000000001e+01;  // O2
  W += c[4] * 1.7007000000000001e+01;  // OH
  W += c[5] * 1.8015000000000001e+01;  // H2O
  W += c[6] * 3.3006000000000000e+01;  // HO2
  W += c[7] * 1.5035000000000000e+01;  // CH3
  W += c[8] * 1.6042999999999999e+01;  // CH4
  W += c[9] * 2.8009999999999998e+01;  // CO
  W += c[10] * 4.4009000000000000e+01; // CO2
  W += c[11] * 3.0026000000000000e+01; // CH2O
  W += c[12] * 2.8013999999999999e+01; // N2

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
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.5035000000000000e+01;  // CH3
  XW += x[8] * 1.6042999999999999e+01;  // CH4
  XW += x[9] * 2.8009999999999998e+01;  // CO
  XW += x[10] * 4.4009000000000000e+01; // CO2
  XW += x[11] * 3.0026000000000000e+01; // CH2O
  XW += x[12] * 2.8013999999999999e+01; // N2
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
  W += c[7] * 1.5035000000000000e+01;  // CH3
  W += c[8] * 1.6042999999999999e+01;  // CH4
  W += c[9] * 2.8009999999999998e+01;  // CO
  W += c[10] * 4.4009000000000000e+01; // CO2
  W += c[11] * 3.0026000000000000e+01; // CH2O
  W += c[12] * 2.8013999999999999e+01; // N2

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
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.5035000000000000e+01;  // CH3
  XW += x[8] * 1.6042999999999999e+01;  // CH4
  XW += x[9] * 2.8009999999999998e+01;  // CO
  XW += x[10] * 4.4009000000000000e+01; // CO2
  XW += x[11] * 3.0026000000000000e+01; // CH2O
  XW += x[12] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 2.0160000000000000e+00 * XWinv;
  y[1] = x[1] * 1.0080000000000000e+00 * XWinv;
  y[2] = x[2] * 1.5999000000000001e+01 * XWinv;
  y[3] = x[3] * 3.1998000000000001e+01 * XWinv;
  y[4] = x[4] * 1.7007000000000001e+01 * XWinv;
  y[5] = x[5] * 1.8015000000000001e+01 * XWinv;
  y[6] = x[6] * 3.3006000000000000e+01 * XWinv;
  y[7] = x[7] * 1.5035000000000000e+01 * XWinv;
  y[8] = x[8] * 1.6042999999999999e+01 * XWinv;
  y[9] = x[9] * 2.8009999999999998e+01 * XWinv;
  y[10] = x[10] * 4.4009000000000000e+01 * XWinv;
  y[11] = x[11] * 3.0026000000000000e+01 * XWinv;
  y[12] = x[12] * 2.8013999999999999e+01 * XWinv;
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
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.5035000000000000e+01;  // CH3
  XW += x[8] * 1.6042999999999999e+01;  // CH4
  XW += x[9] * 2.8009999999999998e+01;  // CO
  XW += x[10] * 4.4009000000000000e+01; // CO2
  XW += x[11] * 3.0026000000000000e+01; // CH2O
  XW += x[12] * 2.8013999999999999e+01; // N2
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
  CW += c[0] * 2.0160000000000000e+00;  // H2
  CW += c[1] * 1.0080000000000000e+00;  // H
  CW += c[2] * 1.5999000000000001e+01;  // O
  CW += c[3] * 3.1998000000000001e+01;  // O2
  CW += c[4] * 1.7007000000000001e+01;  // OH
  CW += c[5] * 1.8015000000000001e+01;  // H2O
  CW += c[6] * 3.3006000000000000e+01;  // HO2
  CW += c[7] * 1.5035000000000000e+01;  // CH3
  CW += c[8] * 1.6042999999999999e+01;  // CH4
  CW += c[9] * 2.8009999999999998e+01;  // CO
  CW += c[10] * 4.4009000000000000e+01; // CO2
  CW += c[11] * 3.0026000000000000e+01; // CH2O
  CW += c[12] * 2.8013999999999999e+01; // N2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 2.0160000000000000e+00 * CWinv;
  y[1] = c[1] * 1.0080000000000000e+00 * CWinv;
  y[2] = c[2] * 1.5999000000000001e+01 * CWinv;
  y[3] = c[3] * 3.1998000000000001e+01 * CWinv;
  y[4] = c[4] * 1.7007000000000001e+01 * CWinv;
  y[5] = c[5] * 1.8015000000000001e+01 * CWinv;
  y[6] = c[6] * 3.3006000000000000e+01 * CWinv;
  y[7] = c[7] * 1.5035000000000000e+01 * CWinv;
  y[8] = c[8] * 1.6042999999999999e+01 * CWinv;
  y[9] = c[9] * 2.8009999999999998e+01 * CWinv;
  y[10] = c[10] * 4.4009000000000000e+01 * CWinv;
  y[11] = c[11] * 3.0026000000000000e+01 * CWinv;
  y[12] = c[12] * 2.8013999999999999e+01 * CWinv;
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
  cvms[0] *= 4.124237409798234e+07;  // H2
  cvms[1] *= 8.248474819596468e+07;  // H
  cvms[2] *= 5.196863940342046e+06;  // O
  cvms[3] *= 2.598431970171023e+06;  // O2
  cvms[4] *= 4.888847308845322e+06;  // OH
  cvms[5] *= 4.615299815794193e+06;  // H2O
  cvms[6] *= 2.519076112874398e+06;  // HO2
  cvms[7] *= 5.530071578419182e+06;  // CH3
  cvms[8] *= 5.182610869633635e+06;  // CH4
  cvms[9] *= 2.968390795484913e+06;  // CO
  cvms[10] *= 1.889264154639560e+06; // CO2
  cvms[11] *= 2.769087663409458e+06; // CH2O
  cvms[12] *= 2.967966951578939e+06; // N2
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
  cpms[7] *= 5.530071578419182e+06;  // CH3
  cpms[8] *= 5.182610869633635e+06;  // CH4
  cpms[9] *= 2.968390795484913e+06;  // CO
  cpms[10] *= 1.889264154639560e+06; // CO2
  cpms[11] *= 2.769087663409458e+06; // CH2O
  cpms[12] *= 2.967966951578939e+06; // N2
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
  sms[0] *= 4.124237409798234e+07;  // H2
  sms[1] *= 8.248474819596468e+07;  // H
  sms[2] *= 5.196863940342046e+06;  // O
  sms[3] *= 2.598431970171023e+06;  // O2
  sms[4] *= 4.888847308845322e+06;  // OH
  sms[5] *= 4.615299815794193e+06;  // H2O
  sms[6] *= 2.519076112874398e+06;  // HO2
  sms[7] *= 5.530071578419182e+06;  // CH3
  sms[8] *= 5.182610869633635e+06;  // CH4
  sms[9] *= 2.968390795484913e+06;  // CO
  sms[10] *= 1.889264154639560e+06; // CO2
  sms[11] *= 2.769087663409458e+06; // CH2O
  sms[12] *= 2.967966951578939e+06; // N2
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
comp_qss_coeff(
  const amrex::Real* k_f,
  amrex::Real* qf,
  amrex::Real* qr,
  const amrex::Real* sc,
  const amrex::Real T,
  amrex::Real* g_RT,
  amrex::Real* g_RT_qss)
{
  const amrex::Real invT = 1.0 / T;
  [[maybe_unused]] const amrex::Real logT = log(T);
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
  [[maybe_unused]] amrex::Real ge_qss[4] = {}, inv_ge_qss[4] = {};
  if (kc_fast) {
    for (int i = 0; i < 4; ++i) {
      ge_qss[i] = exp(-g_RT_qss[i]);
      inv_ge_qss[i] = 1.0 / ge_qss[i];
    }
  }

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  const amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] const amrex::Real refCinv = 1. / refC;
  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 13; ++i) {
    mixture += sc[i];
  }

  {
    // reaction 0: CH2 + H (+M) <=> CH3 (+M)
    amrex::Real Corr =
      mixture + sc[0] + (5) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (11.759785542901755) + (-2.34) * logT -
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
    qf[0] = Corr * k_f[0] * (sc[1]);
    qr[0] = Corr * k_f[0] *
            (kc_fast ? (inv_ge[7] * ge[1] * ge_qss[0])
                     : exp(-(g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
            (refC) * (sc[7]);
  }

  {
    // reaction 2: H + HCO (+M) <=> CH2O (+M)
    amrex::Real Corr =
      mixture + sc[0] + (5) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (14.029437454173559) + (-3.05) * logT -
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
    qf[1] = Corr * k_f[1] * (sc[1]);
    qr[1] = Corr * k_f[1] *
            (kc_fast ? (ge_qss[2] * inv_ge[11] * ge[1])
                     : exp(-(g_RT[1] - g_RT[11] + g_RT_qss[2]))) *
            (refC) * (sc[11]);
  }

  {
    // reaction 3: CH2O + H (+M) <=> CH2OH (+M)
    amrex::Real Corr =
      mixture + sc[0] + (5) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
    {
      const amrex::Real lnPred = log(amrex::max(Corr, amrex::Real(1e-20))) +
                                 (33.091394341810954) + (-5.274) * logT -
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
    qf[2] = Corr * k_f[2] * (sc[1] * sc[11]);
    qr[2] = Corr * k_f[2] *
            (kc_fast ? (inv_ge_qss[3] * ge[11] * ge[1])
                     : exp(-(g_RT[1] + g_RT[11] - g_RT_qss[3]))) *
            (refC) * (1.0);
  }

  {
    // reaction 17: HCO + H2O <=> CO + H + H2O
    qf[3] = k_f[3] * (sc[5]);
    qr[3] = k_f[3] *
            (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
                     : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
            (refCinv) * (sc[1] * sc[5] * sc[9]);
  }

  {
    // reaction 18: HCO + M <=> CO + H + M
    const amrex::Real Corr =
      mixture + sc[0] + (-1) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
    qf[4] = Corr * k_f[4] * (1.0);
    qr[4] = Corr * k_f[4] *
            (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
                     : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
            (refCinv) * (sc[1] * sc[9]);
  }

  {
    // reaction 21: CH2 + O <=> H + HCO
    qf[5] = k_f[5] * (sc[2]);
    qr[5] = k_f[5] *
            (kc_fast ? (inv_ge_qss[2] * inv_ge[1] * ge[2] * ge_qss[0])
                     : exp(-(-g_RT[1] + g_RT[2] + g_RT_qss[0] - g_RT_qss[2]))) *
            (sc[1]);
  }

  {
    // reaction 22: CH2(S) + O <=> CO + H2
    qf[6] = k_f[6] * (sc[2]);
    qr[6] = k_f[6] *
            (kc_fast ? (inv_ge[0] * inv_ge[9] * ge[2] * ge_qss[1])
                     : exp(-(-g_RT[0] + g_RT[2] - g_RT[9] + g_RT_qss[1]))) *
            (sc[0] * sc[9]);
  }

  {
    // reaction 25: HCO + O <=> CO + OH
    qf[7] = k_f[7] * (sc[2]);
    qr[7] = k_f[7] *
            (kc_fast ? (inv_ge[4] * ge_qss[2] * inv_ge[9] * ge[2])
                     : exp(-(g_RT[2] - g_RT[4] - g_RT[9] + g_RT_qss[2]))) *
            (sc[4] * sc[9]);
  }

  {
    // reaction 26: HCO + O <=> CO2 + H
    qf[8] = k_f[8] * (sc[2]);
    qr[8] = k_f[8] *
            (kc_fast ? (ge_qss[2] * inv_ge[1] * ge[2] * inv_ge[10])
                     : exp(-(-g_RT[1] + g_RT[2] - g_RT[10] + g_RT_qss[2]))) *
            (sc[1] * sc[10]);
  }

  {
    // reaction 27: CH2O + O <=> HCO + OH
    qf[9] = k_f[9] * (sc[2] * sc[11]);
    qr[9] = k_f[9] *
            (kc_fast ? (inv_ge[4] * inv_ge_qss[2] * ge[11] * ge[2])
                     : exp(-(g_RT[2] - g_RT[4] + g_RT[11] - g_RT_qss[2]))) *
            (sc[4]);
  }

  {
    // reaction 28: CH2OH + O <=> CH2O + OH
    qf[10] = k_f[10] * (sc[2]);
    qr[10] = k_f[10] *
             (kc_fast ? (inv_ge[4] * ge_qss[3] * inv_ge[11] * ge[2])
                      : exp(-(g_RT[2] - g_RT[4] - g_RT[11] + g_RT_qss[3]))) *
             (sc[4] * sc[11]);
  }

  {
    // reaction 30: CH2O + O2 <=> HCO + HO2
    qf[11] = k_f[11] * (sc[3] * sc[11]);
    qr[11] = k_f[11] *
             (kc_fast ? (ge[3] * inv_ge[6] * inv_ge_qss[2] * ge[11])
                      : exp(-(g_RT[3] - g_RT[6] + g_RT[11] - g_RT_qss[2]))) *
             (sc[6]);
  }

  {
    // reaction 36: H + HCO <=> CO + H2
    qf[12] = k_f[12] * (sc[1]);
    qr[12] = k_f[12] *
             (kc_fast ? (inv_ge[0] * ge_qss[2] * inv_ge[9] * ge[1])
                      : exp(-(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
             (sc[0] * sc[9]);
  }

  {
    // reaction 37: CH2O + H <=> H2 + HCO
    qf[13] = k_f[13] * (sc[1] * sc[11]);
    qr[13] = k_f[13] *
             (kc_fast ? (inv_ge[0] * inv_ge_qss[2] * ge[11] * ge[1])
                      : exp(-(-g_RT[0] + g_RT[1] + g_RT[11] - g_RT_qss[2]))) *
             (sc[0]);
  }

  {
    // reaction 38: CH2OH + H <=> CH2O + H2
    qf[14] = k_f[14] * (sc[1]);
    qr[14] = k_f[14] *
             (kc_fast ? (inv_ge[0] * ge_qss[3] * inv_ge[11] * ge[1])
                      : exp(-(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT_qss[3]))) *
             (sc[0] * sc[11]);
  }

  {
    // reaction 39: CH2OH + H <=> CH3 + OH
    qf[15] = k_f[15] * (sc[1]);
    qr[15] = k_f[15] *
             (kc_fast ? (inv_ge[4] * ge_qss[3] * ge[1] * inv_ge[7])
                      : exp(-(g_RT[1] - g_RT[4] - g_RT[7] + g_RT_qss[3]))) *
             (sc[4] * sc[7]);
  }

  {
    // reaction 40: CH2OH + H <=> CH2(S) + H2O
    qf[16] = k_f[16] * (sc[1]);
    qr[16] = k_f[16] *
             (kc_fast ? (ge_qss[3] * ge[1] * inv_ge_qss[1] * inv_ge[5])
                      : exp(-(g_RT[1] - g_RT[5] - g_RT_qss[1] + g_RT_qss[3]))) *
             (sc[5]);
  }

  {
    // reaction 44: CH2 + OH <=> CH2O + H
    qf[17] = k_f[17] * (sc[4]);
    qr[17] = k_f[17] *
             (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[0])
                      : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[0]))) *
             (sc[1] * sc[11]);
  }

  {
    // reaction 45: CH2(S) + OH <=> CH2O + H
    qf[18] = k_f[18] * (sc[4]);
    qr[18] = k_f[18] *
             (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[1])
                      : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[1]))) *
             (sc[1] * sc[11]);
  }

  {
    // reaction 46: CH3 + OH <=> CH2 + H2O
    qf[19] = k_f[19] * (sc[4] * sc[7]);
    qr[19] = k_f[19] *
             (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[0] * inv_ge[5])
                      : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[0]))) *
             (sc[5]);
  }

  {
    // reaction 47: CH3 + OH <=> CH2(S) + H2O
    qf[20] = k_f[20] * (sc[4] * sc[7]);
    qr[20] = k_f[20] *
             (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[1] * inv_ge[5])
                      : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[1]))) *
             (sc[5]);
  }

  {
    // reaction 50: HCO + OH <=> CO + H2O
    qf[21] = k_f[21] * (sc[4]);
    qr[21] = k_f[21] *
             (kc_fast ? (ge[4] * ge_qss[2] * inv_ge[9] * inv_ge[5])
                      : exp(-(g_RT[4] - g_RT[5] - g_RT[9] + g_RT_qss[2]))) *
             (sc[5] * sc[9]);
  }

  {
    // reaction 51: CH2O + OH <=> H2O + HCO
    qf[22] = k_f[22] * (sc[4] * sc[11]);
    qr[22] = k_f[22] *
             (kc_fast ? (ge[4] * inv_ge_qss[2] * ge[11] * inv_ge[5])
                      : exp(-(g_RT[4] - g_RT[5] + g_RT[11] - g_RT_qss[2]))) *
             (sc[5]);
  }

  {
    // reaction 52: CH2OH + OH <=> CH2O + H2O
    qf[23] = k_f[23] * (sc[4]);
    qr[23] = k_f[23] *
             (kc_fast ? (ge[4] * ge_qss[3] * inv_ge[11] * inv_ge[5])
                      : exp(-(g_RT[4] - g_RT[5] - g_RT[11] + g_RT_qss[3]))) *
             (sc[5] * sc[11]);
  }

  {
    // reaction 53: CH2 + HO2 <=> CH2O + OH
    qf[24] = k_f[24] * (sc[6]);
    qr[24] = k_f[24] *
             (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[11] * ge_qss[0])
                      : exp(-(-g_RT[4] + g_RT[6] - g_RT[11] + g_RT_qss[0]))) *
             (sc[4] * sc[11]);
  }

  {
    // reaction 56: CH2 + O2 <=> HCO + OH
    qf[25] = k_f[25] * (sc[3]);
    qr[25] = k_f[25] *
             (kc_fast ? (inv_ge[4] * ge[3] * inv_ge_qss[2] * ge_qss[0])
                      : exp(-(g_RT[3] - g_RT[4] + g_RT_qss[0] - g_RT_qss[2]))) *
             (sc[4]);
  }

  {
    // reaction 57: CH2 + H2 <=> CH3 + H
    qf[26] = k_f[26] * (sc[0]);
    qr[26] = k_f[26] *
             (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[0] * inv_ge[1])
                      : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
             (sc[1] * sc[7]);
  }

  {
    // reaction 58: CH2 + CH4 <=> 2 CH3
    qf[27] = k_f[27] * (sc[8]);
    qr[27] = k_f[27] *
             (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[0] * ge[8])
                      : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[0]))) *
             (sc[7] * sc[7]);
  }

  {
    // reaction 59: CH2(S) + N2 <=> CH2 + N2
    qf[28] = k_f[28] * (sc[12]);
    qr[28] = k_f[28] *
             (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                      : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
             (sc[12]);
  }

  {
    // reaction 60: CH2(S) + O2 <=> CO + H + OH
    qf[29] = k_f[29] * (sc[3]);
    qr[29] =
      k_f[29] *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[9] * inv_ge[1] * ge_qss[1])
               : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] - g_RT[9] + g_RT_qss[1]))) *
      (refCinv) * (sc[1] * sc[4] * sc[9]);
  }

  {
    // reaction 61: CH2(S) + O2 <=> CO + H2O
    qf[30] = k_f[30] * (sc[3]);
    qr[30] = k_f[30] *
             (kc_fast ? (ge[3] * inv_ge[9] * inv_ge[5] * ge_qss[1])
                      : exp(-(g_RT[3] - g_RT[5] - g_RT[9] + g_RT_qss[1]))) *
             (sc[5] * sc[9]);
  }

  {
    // reaction 62: CH2(S) + H2 <=> CH3 + H
    qf[31] = k_f[31] * (sc[0]);
    qr[31] = k_f[31] *
             (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[1] * inv_ge[1])
                      : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[1]))) *
             (sc[1] * sc[7]);
  }

  {
    // reaction 63: CH2(S) + H2O <=> CH2 + H2O
    qf[32] = k_f[32] * (sc[5]);
    qr[32] = k_f[32] *
             (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                      : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
             (sc[5]);
  }

  {
    // reaction 64: CH2(S) + CH4 <=> 2 CH3
    qf[33] = k_f[33] * (sc[8]);
    qr[33] = k_f[33] *
             (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[1] * ge[8])
                      : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[1]))) *
             (sc[7] * sc[7]);
  }

  {
    // reaction 65: CH2(S) + CO <=> CH2 + CO
    qf[34] = k_f[34] * (sc[9]);
    qr[34] = k_f[34] *
             (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                      : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
             (sc[9]);
  }

  {
    // reaction 66: CH2(S) + CO2 <=> CH2 + CO2
    qf[35] = k_f[35] * (sc[10]);
    qr[35] = k_f[35] *
             (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                      : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
             (sc[10]);
  }

  {
    // reaction 67: CH2(S) + CO2 <=> CH2O + CO
    qf[36] = k_f[36] * (sc[10]);
    qr[36] = k_f[36] *
             (kc_fast ? (inv_ge[9] * ge[10] * ge_qss[1] * inv_ge[11])
                      : exp(-(-g_RT[9] + g_RT[10] - g_RT[11] + g_RT_qss[1]))) *
             (sc[9] * sc[11]);
  }

  {
    // reaction 69: CH3 + HCO <=> CH4 + CO
    qf[37] = k_f[37] * (sc[7]);
    qr[37] = k_f[37] *
             (kc_fast ? (ge_qss[2] * inv_ge[8] * ge[7] * inv_ge[9])
                      : exp(-(g_RT[7] - g_RT[8] - g_RT[9] + g_RT_qss[2]))) *
             (sc[8] * sc[9]);
  }

  {
    // reaction 70: CH2O + CH3 <=> CH4 + HCO
    qf[38] = k_f[38] * (sc[7] * sc[11]);
    qr[38] = k_f[38] *
             (kc_fast ? (inv_ge_qss[2] * ge[7] * ge[11] * inv_ge[8])
                      : exp(-(g_RT[7] - g_RT[8] + g_RT[11] - g_RT_qss[2]))) *
             (sc[8]);
  }

  {
    // reaction 71: HCO + O2 <=> CO + HO2
    qf[39] = k_f[39] * (sc[3]);
    qr[39] = k_f[39] *
             (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[2] * inv_ge[9])
                      : exp(-(g_RT[3] - g_RT[6] - g_RT[9] + g_RT_qss[2]))) *
             (sc[6] * sc[9]);
  }

  {
    // reaction 72: CH2OH + O2 <=> CH2O + HO2
    qf[40] = k_f[40] * (sc[3]);
    qr[40] = k_f[40] *
             (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[3] * inv_ge[11])
                      : exp(-(g_RT[3] - g_RT[6] - g_RT[11] + g_RT_qss[3]))) *
             (sc[6] * sc[11]);
  }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
comp_k_f_qss(
  [[maybe_unused]] const amrex::Real T,
  const amrex::Real invT,
  [[maybe_unused]] const amrex::Real logT,
  amrex::Real* k_f)
{
  // reaction 0: CH2 + H (+M) <=> CH3 (+M)
  k_f[0] = 25000000000.0 * exp((-0.8) * logT);
  // reaction 2: H + HCO (+M) <=> CH2O (+M)
  k_f[1] = 1090000.0 * exp((0.48) * logT - (-130.837078709679) * invT);
  // reaction 3: CH2O + H (+M) <=> CH2OH (+M)
  k_f[2] = 540000.0 * exp((0.454) * logT - (1811.59032059556) * invT);
  // reaction 17: HCO + H2O <=> CO + H + H2O
  k_f[3] = 2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  // reaction 18: HCO + M <=> CO + H + M
  k_f[4] = 187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  // reaction 21: CH2 + O <=> H + HCO
  k_f[5] = 80000000.0;
  // reaction 22: CH2(S) + O <=> CO + H2
  k_f[6] = 15000000.0;
  // reaction 25: HCO + O <=> CO + OH
  k_f[7] = 30000000.0;
  // reaction 26: HCO + O <=> CO2 + H
  k_f[8] = 30000000.0;
  // reaction 27: CH2O + O <=> HCO + OH
  k_f[9] = 39000000.0 * exp(-(1781.39714858563) * invT);
  // reaction 28: CH2OH + O <=> CH2O + OH
  k_f[10] = 10000000.0;
  // reaction 30: CH2O + O2 <=> HCO + HO2
  k_f[11] = 100000000.0 * exp(-(20128.7813399506) * invT);
  // reaction 36: H + HCO <=> CO + H2
  k_f[12] = 73400000.0;
  // reaction 37: CH2O + H <=> H2 + HCO
  k_f[13] = 23000.0 * exp((1.05) * logT - (1648.04397220846) * invT);
  // reaction 38: CH2OH + H <=> CH2O + H2
  k_f[14] = 20000000.0;
  // reaction 39: CH2OH + H <=> CH3 + OH
  k_f[15] = 12000000.0;
  // reaction 40: CH2OH + H <=> CH2(S) + H2O
  k_f[16] = 6000000.0;
  // reaction 44: CH2 + OH <=> CH2O + H
  k_f[17] = 20000000.0;
  // reaction 45: CH2(S) + OH <=> CH2O + H
  k_f[18] = 30000000.0;
  // reaction 46: CH3 + OH <=> CH2 + H2O
  k_f[19] = 56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
  // reaction 47: CH3 + OH <=> CH2(S) + H2O
  k_f[20] = 25010000.0;
  // reaction 50: HCO + OH <=> CO + H2O
  k_f[21] = 50000000.0;
  // reaction 51: CH2O + OH <=> H2O + HCO
  k_f[22] = 3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
  // reaction 52: CH2OH + OH <=> CH2O + H2O
  k_f[23] = 5000000.0;
  // reaction 53: CH2 + HO2 <=> CH2O + OH
  k_f[24] = 20000000.0;
  // reaction 56: CH2 + O2 <=> HCO + OH
  k_f[25] = 13200000.0 * exp(-(754.829300248149) * invT);
  // reaction 57: CH2 + H2 <=> CH3 + H
  k_f[26] = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
  // reaction 58: CH2 + CH4 <=> 2 CH3
  k_f[27] = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
  // reaction 59: CH2(S) + N2 <=> CH2 + N2
  k_f[28] = 15000000.0 * exp(-(301.93172009926) * invT);
  // reaction 60: CH2(S) + O2 <=> CO + H + OH
  k_f[29] = 28000000.0;
  // reaction 61: CH2(S) + O2 <=> CO + H2O
  k_f[30] = 12000000.0;
  // reaction 62: CH2(S) + H2 <=> CH3 + H
  k_f[31] = 70000000.0;
  // reaction 63: CH2(S) + H2O <=> CH2 + H2O
  k_f[32] = 30000000.0;
  // reaction 64: CH2(S) + CH4 <=> 2 CH3
  k_f[33] = 16000000.0 * exp(-(-286.835134094297) * invT);
  // reaction 65: CH2(S) + CO <=> CH2 + CO
  k_f[34] = 9000000.0;
  // reaction 66: CH2(S) + CO2 <=> CH2 + CO2
  k_f[35] = 7000000.0;
  // reaction 67: CH2(S) + CO2 <=> CH2O + CO
  k_f[36] = 14000000.0;
  // reaction 69: CH3 + HCO <=> CH4 + CO
  k_f[37] = 26480000.0;
  // reaction 70: CH2O + CH3 <=> CH4 + HCO
  k_f[38] = 0.00332 * exp((2.81) * logT - (2948.86646630277) * invT);
  // reaction 71: HCO + O2 <=> CO + HO2
  k_f[39] = 7600000.0 * exp(-(201.287813399506) * invT);
  // reaction 72: CH2OH + O2 <=> CH2O + HO2
  k_f[40] = 18000000.0 * exp(-(452.897580148889) * invT);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
comp_sc_qss(
  amrex::Real* sc_qss, const amrex::Real* qf_co, const amrex::Real* qr_co)
{
  amrex::Real epsilon = 1e-12;

  // QSSA coupling between HCO  CH2OH  CH2(S)  CH2
  // QSSA species 2: HCO

  amrex::Real HCO_num = epsilon + 1.0 * qr_co[1] + 1.0 * qr_co[3] +
                        1.0 * qr_co[4] + 1.0 * qr_co[7] + 1.0 * qr_co[8] +
                        1.0 * qf_co[9] + 1.0 * qf_co[11] + 1.0 * qr_co[12] +
                        1.0 * qf_co[13] + 1.0 * qr_co[21] + 1.0 * qf_co[22] +
                        1.0 * qr_co[37] + 1.0 * qf_co[38] + 1.0 * qr_co[39];
  amrex::Real HCO_denom = epsilon - qf_co[1] - qf_co[3] - qf_co[4] - qr_co[5] -
                          qf_co[7] - qf_co[8] - qr_co[9] - qr_co[11] -
                          qf_co[12] - qr_co[13] - qf_co[21] - qr_co[22] -
                          qr_co[25] - qf_co[37] - qr_co[38] - qf_co[39];
  amrex::Real HCO_rhs = -HCO_num / HCO_denom;

  amrex::Real HCO_CH2 =
    (epsilon + 1.0 * qf_co[5] + 1.0 * qf_co[25]) / HCO_denom;

  // QSSA species 3: CH2OH

  amrex::Real CH2OH_num = epsilon + 1.0 * qf_co[2] + 1.0 * qr_co[10] +
                          1.0 * qr_co[14] + 1.0 * qr_co[15] + 1.0 * qr_co[23] +
                          1.0 * qr_co[40];
  amrex::Real CH2OH_denom = epsilon - qr_co[2] - qf_co[10] - qf_co[14] -
                            qf_co[15] - qf_co[16] - qf_co[23] - qf_co[40];
  amrex::Real CH2OH_rhs = -CH2OH_num / CH2OH_denom;

  amrex::Real CH2OH_CH2_S = (epsilon + 1.0 * qr_co[16]) / CH2OH_denom;

  // QSSA species 1: CH2(S)

  amrex::Real CH2_S_num = epsilon + 1.0 * qr_co[6] + 1.0 * qr_co[18] +
                          1.0 * qf_co[20] + 1.0 * qr_co[29] + 1.0 * qr_co[30] +
                          1.0 * qr_co[31] + 1.0 * qr_co[33] + 1.0 * qr_co[36];
  amrex::Real CH2_S_denom = epsilon - qf_co[6] - qr_co[16] - qf_co[18] -
                            qr_co[20] - qf_co[28] - qf_co[29] - qf_co[30] -
                            qf_co[31] - qf_co[32] - qf_co[33] - qf_co[34] -
                            qf_co[35] - qf_co[36];
  amrex::Real CH2_S_rhs = -CH2_S_num / CH2_S_denom;

  amrex::Real CH2_S_CH2OH = (epsilon + 1.0 * qf_co[16]) / CH2_S_denom;
  amrex::Real CH2_S_CH2 = (epsilon + 1.0 * qr_co[28] + 1.0 * qr_co[32] +
                           1.0 * qr_co[34] + 1.0 * qr_co[35]) /
                          CH2_S_denom;

  // QSSA species 0: CH2

  amrex::Real CH2_num = epsilon + 1.0 * qr_co[0] + 1.0 * qr_co[17] +
                        1.0 * qf_co[19] + 1.0 * qr_co[24] + 1.0 * qr_co[26] +
                        1.0 * qr_co[27];
  amrex::Real CH2_denom = epsilon - qf_co[0] - qf_co[5] - qf_co[17] -
                          qr_co[19] - qf_co[24] - qf_co[25] - qf_co[26] -
                          qf_co[27] - qr_co[28] - qr_co[32] - qr_co[34] -
                          qr_co[35];
  amrex::Real CH2_rhs = -CH2_num / CH2_denom;

  amrex::Real CH2_HCO =
    (epsilon + 1.0 * qr_co[5] + 1.0 * qr_co[25]) / CH2_denom;
  amrex::Real CH2_CH2_S = (epsilon + 1.0 * qf_co[28] + 1.0 * qf_co[32] +
                           1.0 * qf_co[34] + 1.0 * qf_co[35]) /
                          CH2_denom;

  // Putting it all together
  amrex::Real H_0 = CH2_HCO;
  amrex::Real H_1 = CH2_S_CH2OH;
  amrex::Real H_2 = CH2_CH2_S / (1 - CH2OH_CH2_S * H_1);
  sc_qss[0] =
    ((CH2_rhs - HCO_rhs * H_0) - (CH2_S_rhs - CH2OH_rhs * H_1) * H_2) /
    ((1 - HCO_CH2 * H_0) - CH2_S_CH2 * H_2);

  sc_qss[1] = ((CH2_S_rhs - CH2OH_rhs * H_1) - (CH2_S_CH2 * sc_qss[0])) /
              (1 - CH2OH_CH2_S * H_1);

  sc_qss[3] = CH2OH_rhs - (+CH2OH_CH2_S * sc_qss[1]);

  sc_qss[2] = HCO_rhs - (HCO_CH2 * sc_qss[0]);
}

// GPU version of productionRate: no more use of thermo namespace vectors
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
comp_qfqr(
  amrex::Real* qf,
  amrex::Real* qr,
  const amrex::Real* sc,
  const amrex::Real* sc_qss,
  const amrex::Real T,
  const amrex::Real invT,
  [[maybe_unused]] const amrex::Real logT)
{

  // reaction 0: CH2 + H (+M) <=> CH3 (+M)
  qf[0] = sc[1] * sc_qss[0];
  qr[0] = sc[7];

  // reaction 1: CH3 + H (+M) <=> CH4 (+M)
  qf[1] = sc[1] * sc[7];
  qr[1] = sc[8];

  // reaction 2: H + HCO (+M) <=> CH2O (+M)
  qf[2] = sc[1] * sc_qss[2];
  qr[2] = sc[11];

  // reaction 3: CH2O + H (+M) <=> CH2OH (+M)
  qf[3] = sc[1] * sc[11];
  qr[3] = sc_qss[3];

  // reaction 4: CO + H2 (+M) <=> CH2O (+M)
  qf[4] = sc[0] * sc[9];
  qr[4] = sc[11];

  // reaction 5: 2 O + M <=> O2 + M
  qf[5] = (sc[2] * sc[2]);
  qr[5] = sc[3];

  // reaction 6: H + O + M <=> OH + M
  qf[6] = sc[1] * sc[2];
  qr[6] = sc[4];

  // reaction 7: CO + O + M <=> CO2 + M
  qf[7] = sc[2] * sc[9];
  qr[7] = sc[10];

  // reaction 8: H + O2 + M <=> HO2 + M
  qf[8] = sc[1] * sc[3];
  qr[8] = sc[6];

  // reaction 9: H + O2 + O2 <=> HO2 + O2
  qf[9] = sc[1] * (sc[3] * sc[3]);
  qr[9] = sc[3] * sc[6];

  // reaction 10: H + O2 + H2O <=> HO2 + H2O
  qf[10] = sc[1] * sc[3] * sc[5];
  qr[10] = sc[5] * sc[6];

  // reaction 11: H + O2 + N2 <=> HO2 + N2
  qf[11] = sc[1] * sc[3] * sc[12];
  qr[11] = sc[6] * sc[12];

  // reaction 12: 2 H + M <=> H2 + M
  qf[12] = (sc[1] * sc[1]);
  qr[12] = sc[0];

  // reaction 13: 2 H + H2 <=> H2 + H2
  qf[13] = sc[0] * (sc[1] * sc[1]);
  qr[13] = (sc[0] * sc[0]);

  // reaction 14: 2 H + H2O <=> H2 + H2O
  qf[14] = (sc[1] * sc[1]) * sc[5];
  qr[14] = sc[0] * sc[5];

  // reaction 15: 2 H + CO2 <=> H2 + CO2
  qf[15] = (sc[1] * sc[1]) * sc[10];
  qr[15] = sc[0] * sc[10];

  // reaction 16: H + OH + M <=> H2O + M
  qf[16] = sc[1] * sc[4];
  qr[16] = sc[5];

  // reaction 17: HCO + H2O <=> CO + H + H2O
  qf[17] = sc[5] * sc_qss[2];
  qr[17] = sc[1] * sc[5] * sc[9];

  // reaction 18: HCO + M <=> CO + H + M
  qf[18] = sc_qss[2];
  qr[18] = sc[1] * sc[9];

  // reaction 19: H2 + O <=> H + OH
  qf[19] = sc[0] * sc[2];
  qr[19] = sc[1] * sc[4];

  // reaction 20: HO2 + O <=> O2 + OH
  qf[20] = sc[2] * sc[6];
  qr[20] = sc[3] * sc[4];

  // reaction 21: CH2 + O <=> H + HCO
  qf[21] = sc[2] * sc_qss[0];
  qr[21] = sc[1] * sc_qss[2];

  // reaction 22: CH2(S) + O <=> CO + H2
  qf[22] = sc[2] * sc_qss[1];
  qr[22] = sc[0] * sc[9];

  // reaction 23: CH3 + O <=> CH2O + H
  qf[23] = sc[2] * sc[7];
  qr[23] = sc[1] * sc[11];

  // reaction 24: CH4 + O <=> CH3 + OH
  qf[24] = sc[2] * sc[8];
  qr[24] = sc[4] * sc[7];

  // reaction 25: HCO + O <=> CO + OH
  qf[25] = sc[2] * sc_qss[2];
  qr[25] = sc[4] * sc[9];

  // reaction 26: HCO + O <=> CO2 + H
  qf[26] = sc[2] * sc_qss[2];
  qr[26] = sc[1] * sc[10];

  // reaction 27: CH2O + O <=> HCO + OH
  qf[27] = sc[2] * sc[11];
  qr[27] = sc[4] * sc_qss[2];

  // reaction 28: CH2OH + O <=> CH2O + OH
  qf[28] = sc[2] * sc_qss[3];
  qr[28] = sc[4] * sc[11];

  // reaction 29: CO + O2 <=> CO2 + O
  qf[29] = sc[3] * sc[9];
  qr[29] = sc[2] * sc[10];

  // reaction 30: CH2O + O2 <=> HCO + HO2
  qf[30] = sc[3] * sc[11];
  qr[30] = sc[6] * sc_qss[2];

  // reaction 31: H + O2 <=> O + OH
  qf[31] = sc[1] * sc[3];
  qr[31] = sc[2] * sc[4];

  // reaction 32: H + HO2 <=> H2O + O
  qf[32] = sc[1] * sc[6];
  qr[32] = sc[2] * sc[5];

  // reaction 33: H + HO2 <=> H2 + O2
  qf[33] = sc[1] * sc[6];
  qr[33] = sc[0] * sc[3];

  // reaction 34: H + HO2 <=> 2 OH
  qf[34] = sc[1] * sc[6];
  qr[34] = (sc[4] * sc[4]);

  // reaction 35: CH4 + H <=> CH3 + H2
  qf[35] = sc[1] * sc[8];
  qr[35] = sc[0] * sc[7];

  // reaction 36: H + HCO <=> CO + H2
  qf[36] = sc[1] * sc_qss[2];
  qr[36] = sc[0] * sc[9];

  // reaction 37: CH2O + H <=> H2 + HCO
  qf[37] = sc[1] * sc[11];
  qr[37] = sc[0] * sc_qss[2];

  // reaction 38: CH2OH + H <=> CH2O + H2
  qf[38] = sc[1] * sc_qss[3];
  qr[38] = sc[0] * sc[11];

  // reaction 39: CH2OH + H <=> CH3 + OH
  qf[39] = sc[1] * sc_qss[3];
  qr[39] = sc[4] * sc[7];

  // reaction 40: CH2OH + H <=> CH2(S) + H2O
  qf[40] = sc[1] * sc_qss[3];
  qr[40] = sc[5] * sc_qss[1];

  // reaction 41: H2 + OH <=> H + H2O
  qf[41] = sc[0] * sc[4];
  qr[41] = sc[1] * sc[5];

  // reaction 42: 2 OH <=> H2O + O
  qf[42] = (sc[4] * sc[4]);
  qr[42] = sc[2] * sc[5];

  // reaction 43: HO2 + OH <=> H2O + O2
  qf[43] = sc[4] * sc[6];
  qr[43] = sc[3] * sc[5];

  // reaction 44: CH2 + OH <=> CH2O + H
  qf[44] = sc[4] * sc_qss[0];
  qr[44] = sc[1] * sc[11];

  // reaction 45: CH2(S) + OH <=> CH2O + H
  qf[45] = sc[4] * sc_qss[1];
  qr[45] = sc[1] * sc[11];

  // reaction 46: CH3 + OH <=> CH2 + H2O
  qf[46] = sc[4] * sc[7];
  qr[46] = sc[5] * sc_qss[0];

  // reaction 47: CH3 + OH <=> CH2(S) + H2O
  qf[47] = sc[4] * sc[7];
  qr[47] = sc[5] * sc_qss[1];

  // reaction 48: CH4 + OH <=> CH3 + H2O
  qf[48] = sc[4] * sc[8];
  qr[48] = sc[5] * sc[7];

  // reaction 49: CO + OH <=> CO2 + H
  qf[49] = sc[4] * sc[9];
  qr[49] = sc[1] * sc[10];

  // reaction 50: HCO + OH <=> CO + H2O
  qf[50] = sc[4] * sc_qss[2];
  qr[50] = sc[5] * sc[9];

  // reaction 51: CH2O + OH <=> H2O + HCO
  qf[51] = sc[4] * sc[11];
  qr[51] = sc[5] * sc_qss[2];

  // reaction 52: CH2OH + OH <=> CH2O + H2O
  qf[52] = sc[4] * sc_qss[3];
  qr[52] = sc[5] * sc[11];

  // reaction 53: CH2 + HO2 <=> CH2O + OH
  qf[53] = sc[6] * sc_qss[0];
  qr[53] = sc[4] * sc[11];

  // reaction 54: CH3 + HO2 <=> CH4 + O2
  qf[54] = sc[6] * sc[7];
  qr[54] = sc[3] * sc[8];

  // reaction 55: CO + HO2 <=> CO2 + OH
  qf[55] = sc[6] * sc[9];
  qr[55] = sc[4] * sc[10];

  // reaction 56: CH2 + O2 <=> HCO + OH
  qf[56] = sc[3] * sc_qss[0];
  qr[56] = sc[4] * sc_qss[2];

  // reaction 57: CH2 + H2 <=> CH3 + H
  qf[57] = sc[0] * sc_qss[0];
  qr[57] = sc[1] * sc[7];

  // reaction 58: CH2 + CH4 <=> 2 CH3
  qf[58] = sc[8] * sc_qss[0];
  qr[58] = (sc[7] * sc[7]);

  // reaction 59: CH2(S) + N2 <=> CH2 + N2
  qf[59] = sc[12] * sc_qss[1];
  qr[59] = sc[12] * sc_qss[0];

  // reaction 60: CH2(S) + O2 <=> CO + H + OH
  qf[60] = sc[3] * sc_qss[1];
  qr[60] = sc[1] * sc[4] * sc[9];

  // reaction 61: CH2(S) + O2 <=> CO + H2O
  qf[61] = sc[3] * sc_qss[1];
  qr[61] = sc[5] * sc[9];

  // reaction 62: CH2(S) + H2 <=> CH3 + H
  qf[62] = sc[0] * sc_qss[1];
  qr[62] = sc[1] * sc[7];

  // reaction 63: CH2(S) + H2O <=> CH2 + H2O
  qf[63] = sc[5] * sc_qss[1];
  qr[63] = sc[5] * sc_qss[0];

  // reaction 64: CH2(S) + CH4 <=> 2 CH3
  qf[64] = sc[8] * sc_qss[1];
  qr[64] = (sc[7] * sc[7]);

  // reaction 65: CH2(S) + CO <=> CH2 + CO
  qf[65] = sc[9] * sc_qss[1];
  qr[65] = sc[9] * sc_qss[0];

  // reaction 66: CH2(S) + CO2 <=> CH2 + CO2
  qf[66] = sc[10] * sc_qss[1];
  qr[66] = sc[10] * sc_qss[0];

  // reaction 67: CH2(S) + CO2 <=> CH2O + CO
  qf[67] = sc[10] * sc_qss[1];
  qr[67] = sc[9] * sc[11];

  // reaction 68: CH3 + O2 <=> CH2O + OH
  qf[68] = sc[3] * sc[7];
  qr[68] = sc[4] * sc[11];

  // reaction 69: CH3 + HCO <=> CH4 + CO
  qf[69] = sc[7] * sc_qss[2];
  qr[69] = sc[8] * sc[9];

  // reaction 70: CH2O + CH3 <=> CH4 + HCO
  qf[70] = sc[7] * sc[11];
  qr[70] = sc[8] * sc_qss[2];

  // reaction 71: HCO + O2 <=> CO + HO2
  qf[71] = sc[3] * sc_qss[2];
  qr[71] = sc[6] * sc[9];

  // reaction 72: CH2OH + O2 <=> CH2O + HO2
  qf[72] = sc[3] * sc_qss[3];
  qr[72] = sc[6] * sc[11];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 13; ++i) {
    mixture += sc[i];
  }

  for (int i = 0; i < 4; ++i) {
    mixture += sc_qss[i];
  }

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + sc[0] + (5) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  // compute the Gibbs free energy
  amrex::Real g_RT[13];
  gibbs(g_RT, T);
  amrex::Real g_RT_qss[4];
  gibbs_qss(g_RT_qss, T);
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
  [[maybe_unused]] amrex::Real ge_qss[4] = {}, inv_ge_qss[4] = {};
  if (kc_fast) {
    for (int i = 0; i < 4; ++i) {
      ge_qss[i] = exp(-g_RT_qss[i]);
      inv_ge_qss[i] = 1.0 / ge_qss[i];
    }
  }

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] amrex::Real refCinv = 1 / refC;

  // Evaluate the kfs
  [[maybe_unused]] amrex::Real k_f, Corr;

  // reaction 0:  CH2 + H (+M) <=> CH3 (+M)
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
           (kc_fast ? (inv_ge[7] * ge[1] * ge_qss[0])
                    : exp(-(g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
           (refC);
  // reaction 1:  CH3 + H (+M) <=> CH4 (+M)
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
           (kc_fast ? (ge[7] * inv_ge[8] * ge[1])
                    : exp(-(g_RT[1] + g_RT[7] - g_RT[8]))) *
           (refC);
  // reaction 2:  H + HCO (+M) <=> CH2O (+M)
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
           (kc_fast ? (ge_qss[2] * inv_ge[11] * ge[1])
                    : exp(-(g_RT[1] - g_RT[11] + g_RT_qss[2]))) *
           (refC);
  // reaction 3:  CH2O + H (+M) <=> CH2OH (+M)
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
           (kc_fast ? (inv_ge_qss[3] * ge[11] * ge[1])
                    : exp(-(g_RT[1] + g_RT[11] - g_RT_qss[3]))) *
           (refC);
  // reaction 4:  CO + H2 (+M) <=> CH2O (+M)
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
           (kc_fast ? (ge[0] * inv_ge[11] * ge[9])
                    : exp(-(g_RT[0] + g_RT[9] - g_RT[11]))) *
           (refC);
  // reaction 5:  2 O + M <=> O2 + M
  k_f = 120000.0 * (invT);
  Corr = mixture + (1.4) * sc[0] + (14.4) * sc[5] + sc[8] + (0.75) * sc[9] +
         (2.6) * sc[10];
  qf[5] *= Corr * k_f;
  qr[5] *= Corr * k_f *
           (kc_fast ? (inv_ge[3] * ge[2] * ge[2])
                    : exp(-(2.000000 * g_RT[2] - g_RT[3]))) *
           (refC);
  // reaction 6:  H + O + M <=> OH + M
  k_f = 500000.0 * (invT);
  Corr = tb0;
  qf[6] *= Corr * k_f;
  qr[6] *= Corr * k_f *
           (kc_fast ? (inv_ge[4] * ge[1] * ge[2])
                    : exp(-(g_RT[1] + g_RT[2] - g_RT[4]))) *
           (refC);
  // reaction 7:  CO + O + M <=> CO2 + M
  k_f = 602.0 * exp(-(1509.6586004963) * invT);
  Corr = mixture + sc[0] + (5) * sc[3] + (5) * sc[5] + sc[8] + (0.5) * sc[9] +
         (2.5) * sc[10];
  qf[7] *= Corr * k_f;
  qr[7] *= Corr * k_f *
           (kc_fast ? (ge[9] * ge[2] * inv_ge[10])
                    : exp(-(g_RT[2] + g_RT[9] - g_RT[10]))) *
           (refC);
  // reaction 8:  H + O2 + M <=> HO2 + M
  k_f = 2800000.0 * exp((-0.86) * logT);
  Corr = mixture + (-1) * sc[3] + (-1) * sc[5] + (-0.25) * sc[9] +
         (0.5) * sc[10] + (-1) * sc[12];
  qf[8] *= Corr * k_f;
  qr[8] *= Corr * k_f *
           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
           (refC);
  // reaction 9:  H + O2 + O2 <=> HO2 + O2
  k_f = 300000000.0 * exp((-1.72) * logT);
  qf[9] *= k_f;
  qr[9] *= k_f *
           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
           (refC);
  // reaction 10:  H + O2 + H2O <=> HO2 + H2O
  k_f = 9380000.0 * exp((-0.76) * logT);
  qf[10] *= k_f;
  qr[10] *= k_f *
            (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                     : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
            (refC);
  // reaction 11:  H + O2 + N2 <=> HO2 + N2
  k_f = 375000000.0 * exp((-1.72) * logT);
  qf[11] *= k_f;
  qr[11] *= k_f *
            (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                     : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
            (refC);
  // reaction 12:  2 H + M <=> H2 + M
  k_f = 1000000.0 * (invT);
  Corr = mixture + (-1) * sc[0] + (-1) * sc[5] + sc[8] + (-1) * sc[10];
  qf[12] *= Corr * k_f;
  qr[12] *= Corr * k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 13:  2 H + H2 <=> H2 + H2
  k_f = 90000.0 * exp((-0.6) * logT);
  qf[13] *= k_f;
  qr[13] *= k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 14:  2 H + H2O <=> H2 + H2O
  k_f = 60000000.0 * exp((-1.25) * logT);
  qf[14] *= k_f;
  qr[14] *= k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 15:  2 H + CO2 <=> H2 + CO2
  k_f = 550000000.0 * (invT * invT);
  qf[15] *= k_f;
  qr[15] *= k_f *
            (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                     : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
            (refC);
  // reaction 16:  H + OH + M <=> H2O + M
  k_f = 22000000000.0 * (invT * invT);
  Corr = mixture + (-0.27) * sc[0] + (2.65) * sc[5] + sc[8];
  qf[16] *= Corr * k_f;
  qr[16] *= Corr * k_f *
            (kc_fast ? (ge[4] * ge[1] * inv_ge[5])
                     : exp(-(g_RT[1] + g_RT[4] - g_RT[5]))) *
            (refC);
  // reaction 17:  HCO + H2O <=> CO + H + H2O
  k_f = 2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  qf[17] *= k_f;
  qr[17] *= k_f *
            (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
                     : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
            (refCinv);
  // reaction 18:  HCO + M <=> CO + H + M
  k_f = 187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
  Corr = mixture + sc[0] + (-1) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
  qf[18] *= Corr * k_f;
  qr[18] *= Corr * k_f *
            (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
                     : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
            (refCinv);
  // reaction 19:  H2 + O <=> H + OH
  k_f = 0.05 * exp((2.67) * logT - (3165.25086570724) * invT);
  qf[19] *= k_f;
  qr[19] *= k_f * (kc_fast ? (ge[0] * inv_ge[4] * ge[2] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[2] - g_RT[4])));
  // reaction 20:  HO2 + O <=> O2 + OH
  k_f = 20000000.0;
  qf[20] *= k_f;
  qr[20] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[3] * ge[2])
                           : exp(-(g_RT[2] - g_RT[3] - g_RT[4] + g_RT[6])));
  // reaction 21:  CH2 + O <=> H + HCO
  k_f = 80000000.0;
  qf[21] *= k_f;
  qr[21] *=
    k_f * (kc_fast ? (inv_ge_qss[2] * inv_ge[1] * ge[2] * ge_qss[0])
                   : exp(-(-g_RT[1] + g_RT[2] + g_RT_qss[0] - g_RT_qss[2])));
  // reaction 22:  CH2(S) + O <=> CO + H2
  k_f = 15000000.0;
  qf[22] *= k_f;
  qr[22] *=
    k_f * (kc_fast ? (inv_ge[0] * inv_ge[9] * ge[2] * ge_qss[1])
                   : exp(-(-g_RT[0] + g_RT[2] - g_RT[9] + g_RT_qss[1])));
  // reaction 23:  CH3 + O <=> CH2O + H
  k_f = 84300000.0;
  qf[23] *= k_f;
  qr[23] *= k_f * (kc_fast ? (ge[7] * inv_ge[1] * inv_ge[11] * ge[2])
                           : exp(-(-g_RT[1] + g_RT[2] + g_RT[7] - g_RT[11])));
  // reaction 24:  CH4 + O <=> CH3 + OH
  k_f = 1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
  qf[24] *= k_f;
  qr[24] *= k_f * (kc_fast ? (inv_ge[4] * ge[8] * ge[2] * inv_ge[7])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[7] + g_RT[8])));
  // reaction 25:  HCO + O <=> CO + OH
  k_f = 30000000.0;
  qf[25] *= k_f;
  qr[25] *= k_f * (kc_fast ? (inv_ge[4] * ge_qss[2] * inv_ge[9] * ge[2])
                           : exp(-(g_RT[2] - g_RT[4] - g_RT[9] + g_RT_qss[2])));
  // reaction 26:  HCO + O <=> CO2 + H
  k_f = 30000000.0;
  qf[26] *= k_f;
  qr[26] *=
    k_f * (kc_fast ? (ge_qss[2] * inv_ge[1] * ge[2] * inv_ge[10])
                   : exp(-(-g_RT[1] + g_RT[2] - g_RT[10] + g_RT_qss[2])));
  // reaction 27:  CH2O + O <=> HCO + OH
  k_f = 39000000.0 * exp(-(1781.39714858563) * invT);
  qf[27] *= k_f;
  qr[27] *=
    k_f * (kc_fast ? (inv_ge[4] * inv_ge_qss[2] * ge[11] * ge[2])
                   : exp(-(g_RT[2] - g_RT[4] + g_RT[11] - g_RT_qss[2])));
  // reaction 28:  CH2OH + O <=> CH2O + OH
  k_f = 10000000.0;
  qf[28] *= k_f;
  qr[28] *=
    k_f * (kc_fast ? (inv_ge[4] * ge_qss[3] * inv_ge[11] * ge[2])
                   : exp(-(g_RT[2] - g_RT[4] - g_RT[11] + g_RT_qss[3])));
  // reaction 29:  CO + O2 <=> CO2 + O
  k_f = 2500000.0 * exp(-(24053.893701241) * invT);
  qf[29] *= k_f;
  qr[29] *= k_f * (kc_fast ? (ge[3] * ge[9] * inv_ge[10] * inv_ge[2])
                           : exp(-(-g_RT[2] + g_RT[3] + g_RT[9] - g_RT[10])));
  // reaction 30:  CH2O + O2 <=> HCO + HO2
  k_f = 100000000.0 * exp(-(20128.7813399506) * invT);
  qf[30] *= k_f;
  qr[30] *=
    k_f * (kc_fast ? (ge[3] * inv_ge[6] * inv_ge_qss[2] * ge[11])
                   : exp(-(g_RT[3] - g_RT[6] + g_RT[11] - g_RT_qss[2])));
  // reaction 31:  H + O2 <=> O + OH
  k_f = 83000000.0 * exp(-(7252.90313631771) * invT);
  qf[31] *= k_f;
  qr[31] *= k_f * (kc_fast ? (inv_ge[4] * ge[3] * ge[1] * inv_ge[2])
                           : exp(-(g_RT[1] - g_RT[2] + g_RT[3] - g_RT[4])));
  // reaction 32:  H + HO2 <=> H2O + O
  k_f = 3970000.0 * exp(-(337.660306977672) * invT);
  qf[32] *= k_f;
  qr[32] *= k_f * (kc_fast ? (ge[6] * ge[1] * inv_ge[2] * inv_ge[5])
                           : exp(-(g_RT[1] - g_RT[2] - g_RT[5] + g_RT[6])));
  // reaction 33:  H + HO2 <=> H2 + O2
  k_f = 28000000.0 * exp(-(537.438461776682) * invT);
  qf[33] *= k_f;
  qr[33] *= k_f * (kc_fast ? (inv_ge[0] * ge[6] * inv_ge[3] * ge[1])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[3] + g_RT[6])));
  // reaction 34:  H + HO2 <=> 2 OH
  k_f = 134000000.0 * exp(-(319.544403771716) * invT);
  qf[34] *= k_f;
  qr[34] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[4] * ge[1])
                           : exp(-(g_RT[1] - 2.000000 * g_RT[4] + g_RT[6])));
  // reaction 35:  CH4 + H <=> CH3 + H2
  k_f = 660.0 * exp((1.62) * logT - (5454.89974312662) * invT);
  qf[35] *= k_f;
  qr[35] *= k_f * (kc_fast ? (inv_ge[0] * ge[8] * ge[1] * inv_ge[7])
                           : exp(-(-g_RT[0] + g_RT[1] - g_RT[7] + g_RT[8])));
  // reaction 36:  H + HCO <=> CO + H2
  k_f = 73400000.0;
  qf[36] *= k_f;
  qr[36] *=
    k_f * (kc_fast ? (inv_ge[0] * ge_qss[2] * inv_ge[9] * ge[1])
                   : exp(-(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT_qss[2])));
  // reaction 37:  CH2O + H <=> H2 + HCO
  k_f = 23000.0 * exp((1.05) * logT - (1648.04397220846) * invT);
  qf[37] *= k_f;
  qr[37] *=
    k_f * (kc_fast ? (inv_ge[0] * inv_ge_qss[2] * ge[11] * ge[1])
                   : exp(-(-g_RT[0] + g_RT[1] + g_RT[11] - g_RT_qss[2])));
  // reaction 38:  CH2OH + H <=> CH2O + H2
  k_f = 20000000.0;
  qf[38] *= k_f;
  qr[38] *=
    k_f * (kc_fast ? (inv_ge[0] * ge_qss[3] * inv_ge[11] * ge[1])
                   : exp(-(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT_qss[3])));
  // reaction 39:  CH2OH + H <=> CH3 + OH
  k_f = 12000000.0;
  qf[39] *= k_f;
  qr[39] *= k_f * (kc_fast ? (inv_ge[4] * ge_qss[3] * ge[1] * inv_ge[7])
                           : exp(-(g_RT[1] - g_RT[4] - g_RT[7] + g_RT_qss[3])));
  // reaction 40:  CH2OH + H <=> CH2(S) + H2O
  k_f = 6000000.0;
  qf[40] *= k_f;
  qr[40] *=
    k_f * (kc_fast ? (ge_qss[3] * ge[1] * inv_ge_qss[1] * inv_ge[5])
                   : exp(-(g_RT[1] - g_RT[5] - g_RT_qss[1] + g_RT_qss[3])));
  // reaction 41:  H2 + OH <=> H + H2O
  k_f = 216.0 * exp((1.51) * logT - (1726.04299990077) * invT);
  qf[41] *= k_f;
  qr[41] *= k_f * (kc_fast ? (ge[0] * ge[4] * inv_ge[1] * inv_ge[5])
                           : exp(-(g_RT[0] - g_RT[1] + g_RT[4] - g_RT[5])));
  // reaction 42:  2 OH <=> H2O + O
  k_f = 0.0357 * exp((2.4) * logT - (-1061.7932156824) * invT);
  qf[42] *= k_f;
  qr[42] *= k_f * (kc_fast ? (ge[4] * ge[4] * inv_ge[2] * inv_ge[5])
                           : exp(-(-g_RT[2] + 2.000000 * g_RT[4] - g_RT[5])));
  // reaction 43:  HO2 + OH <=> H2O + O2
  k_f = 29000000.0 * exp(-(-251.609766749383) * invT);
  qf[43] *= k_f;
  qr[43] *= k_f * (kc_fast ? (ge[4] * inv_ge[3] * ge[6] * inv_ge[5])
                           : exp(-(-g_RT[3] + g_RT[4] - g_RT[5] + g_RT[6])));
  // reaction 44:  CH2 + OH <=> CH2O + H
  k_f = 20000000.0;
  qf[44] *= k_f;
  qr[44] *=
    k_f * (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[0])
                   : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[0])));
  // reaction 45:  CH2(S) + OH <=> CH2O + H
  k_f = 30000000.0;
  qf[45] *= k_f;
  qr[45] *=
    k_f * (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[1])
                   : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[1])));
  // reaction 46:  CH3 + OH <=> CH2 + H2O
  k_f = 56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
  qf[46] *= k_f;
  qr[46] *= k_f * (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[0] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[0])));
  // reaction 47:  CH3 + OH <=> CH2(S) + H2O
  k_f = 25010000.0;
  qf[47] *= k_f;
  qr[47] *= k_f * (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[1] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[1])));
  // reaction 48:  CH4 + OH <=> CH3 + H2O
  k_f = 100.0 * exp((1.6) * logT - (1570.04494451615) * invT);
  qf[48] *= k_f;
  qr[48] *= k_f * (kc_fast ? (ge[4] * inv_ge[7] * inv_ge[5] * ge[8])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[7] + g_RT[8])));
  // reaction 49:  CO + OH <=> CO2 + H
  k_f = 47.6 * exp((1.228) * logT - (35.2253673449136) * invT);
  qf[49] *= k_f;
  qr[49] *= k_f * (kc_fast ? (ge[4] * ge[9] * inv_ge[10] * inv_ge[1])
                           : exp(-(-g_RT[1] + g_RT[4] + g_RT[9] - g_RT[10])));
  // reaction 50:  HCO + OH <=> CO + H2O
  k_f = 50000000.0;
  qf[50] *= k_f;
  qr[50] *= k_f * (kc_fast ? (ge[4] * ge_qss[2] * inv_ge[9] * inv_ge[5])
                           : exp(-(g_RT[4] - g_RT[5] - g_RT[9] + g_RT_qss[2])));
  // reaction 51:  CH2O + OH <=> H2O + HCO
  k_f = 3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
  qf[51] *= k_f;
  qr[51] *=
    k_f * (kc_fast ? (ge[4] * inv_ge_qss[2] * ge[11] * inv_ge[5])
                   : exp(-(g_RT[4] - g_RT[5] + g_RT[11] - g_RT_qss[2])));
  // reaction 52:  CH2OH + OH <=> CH2O + H2O
  k_f = 5000000.0;
  qf[52] *= k_f;
  qr[52] *=
    k_f * (kc_fast ? (ge[4] * ge_qss[3] * inv_ge[11] * inv_ge[5])
                   : exp(-(g_RT[4] - g_RT[5] - g_RT[11] + g_RT_qss[3])));
  // reaction 53:  CH2 + HO2 <=> CH2O + OH
  k_f = 20000000.0;
  qf[53] *= k_f;
  qr[53] *=
    k_f * (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[11] * ge_qss[0])
                   : exp(-(-g_RT[4] + g_RT[6] - g_RT[11] + g_RT_qss[0])));
  // reaction 54:  CH3 + HO2 <=> CH4 + O2
  k_f = 1000000.0;
  qf[54] *= k_f;
  qr[54] *= k_f * (kc_fast ? (inv_ge[3] * ge[6] * ge[7] * inv_ge[8])
                           : exp(-(-g_RT[3] + g_RT[6] + g_RT[7] - g_RT[8])));
  // reaction 55:  CO + HO2 <=> CO2 + OH
  k_f = 150000000.0 * exp(-(11875.9809905709) * invT);
  qf[55] *= k_f;
  qr[55] *= k_f * (kc_fast ? (inv_ge[4] * ge[6] * ge[9] * inv_ge[10])
                           : exp(-(-g_RT[4] + g_RT[6] + g_RT[9] - g_RT[10])));
  // reaction 56:  CH2 + O2 <=> HCO + OH
  k_f = 13200000.0 * exp(-(754.829300248149) * invT);
  qf[56] *= k_f;
  qr[56] *=
    k_f * (kc_fast ? (inv_ge[4] * ge[3] * inv_ge_qss[2] * ge_qss[0])
                   : exp(-(g_RT[3] - g_RT[4] + g_RT_qss[0] - g_RT_qss[2])));
  // reaction 57:  CH2 + H2 <=> CH3 + H
  k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
  qf[57] *= k_f;
  qr[57] *= k_f * (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[0] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[0])));
  // reaction 58:  CH2 + CH4 <=> 2 CH3
  k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
  qf[58] *= k_f;
  qr[58] *=
    k_f * (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[0] * ge[8])
                   : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[0])));
  // reaction 59:  CH2(S) + N2 <=> CH2 + N2
  k_f = 15000000.0 * exp(-(301.93172009926) * invT);
  qf[59] *= k_f;
  qr[59] *= k_f * (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                           : exp(-(-g_RT_qss[0] + g_RT_qss[1])));
  // reaction 60:  CH2(S) + O2 <=> CO + H + OH
  k_f = 28000000.0;
  qf[60] *= k_f;
  qr[60] *=
    k_f *
    (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[9] * inv_ge[1] * ge_qss[1])
             : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] - g_RT[9] + g_RT_qss[1]))) *
    (refCinv);
  // reaction 61:  CH2(S) + O2 <=> CO + H2O
  k_f = 12000000.0;
  qf[61] *= k_f;
  qr[61] *= k_f * (kc_fast ? (ge[3] * inv_ge[9] * inv_ge[5] * ge_qss[1])
                           : exp(-(g_RT[3] - g_RT[5] - g_RT[9] + g_RT_qss[1])));
  // reaction 62:  CH2(S) + H2 <=> CH3 + H
  k_f = 70000000.0;
  qf[62] *= k_f;
  qr[62] *= k_f * (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[1] * inv_ge[1])
                           : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[1])));
  // reaction 63:  CH2(S) + H2O <=> CH2 + H2O
  k_f = 30000000.0;
  qf[63] *= k_f;
  qr[63] *= k_f * (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                           : exp(-(-g_RT_qss[0] + g_RT_qss[1])));
  // reaction 64:  CH2(S) + CH4 <=> 2 CH3
  k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
  qf[64] *= k_f;
  qr[64] *=
    k_f * (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[1] * ge[8])
                   : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[1])));
  // reaction 65:  CH2(S) + CO <=> CH2 + CO
  k_f = 9000000.0;
  qf[65] *= k_f;
  qr[65] *= k_f * (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                           : exp(-(-g_RT_qss[0] + g_RT_qss[1])));
  // reaction 66:  CH2(S) + CO2 <=> CH2 + CO2
  k_f = 7000000.0;
  qf[66] *= k_f;
  qr[66] *= k_f * (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                           : exp(-(-g_RT_qss[0] + g_RT_qss[1])));
  // reaction 67:  CH2(S) + CO2 <=> CH2O + CO
  k_f = 14000000.0;
  qf[67] *= k_f;
  qr[67] *=
    k_f * (kc_fast ? (inv_ge[9] * ge[10] * ge_qss[1] * inv_ge[11])
                   : exp(-(-g_RT[9] + g_RT[10] - g_RT[11] + g_RT_qss[1])));
  // reaction 68:  CH3 + O2 <=> CH2O + OH
  k_f = 36000.0 * exp(-(4498.78262947897) * invT);
  qf[68] *= k_f;
  qr[68] *= k_f * (kc_fast ? (inv_ge[4] * ge[3] * ge[7] * inv_ge[11])
                           : exp(-(g_RT[3] - g_RT[4] + g_RT[7] - g_RT[11])));
  // reaction 69:  CH3 + HCO <=> CH4 + CO
  k_f = 26480000.0;
  qf[69] *= k_f;
  qr[69] *= k_f * (kc_fast ? (ge_qss[2] * inv_ge[8] * ge[7] * inv_ge[9])
                           : exp(-(g_RT[7] - g_RT[8] - g_RT[9] + g_RT_qss[2])));
  // reaction 70:  CH2O + CH3 <=> CH4 + HCO
  k_f = 0.00332 * exp((2.81) * logT - (2948.86646630277) * invT);
  qf[70] *= k_f;
  qr[70] *=
    k_f * (kc_fast ? (inv_ge_qss[2] * ge[7] * ge[11] * inv_ge[8])
                   : exp(-(g_RT[7] - g_RT[8] + g_RT[11] - g_RT_qss[2])));
  // reaction 71:  HCO + O2 <=> CO + HO2
  k_f = 7600000.0 * exp(-(201.287813399506) * invT);
  qf[71] *= k_f;
  qr[71] *= k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[2] * inv_ge[9])
                           : exp(-(g_RT[3] - g_RT[6] - g_RT[9] + g_RT_qss[2])));
  // reaction 72:  CH2OH + O2 <=> CH2O + HO2
  k_f = 18000000.0 * exp(-(452.897580148889) * invT);
  qf[72] *= k_f;
  qr[72] *=
    k_f * (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[3] * inv_ge[11])
                   : exp(-(g_RT[3] - g_RT[6] - g_RT[11] + g_RT_qss[3])));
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
  amrex::Real g_RT_qss[4];
  gibbs_qss(g_RT_qss, T);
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
  [[maybe_unused]] amrex::Real ge_qss[4] = {}, inv_ge_qss[4] = {};
  if (kc_fast) {
    for (int i = 0; i < 4; ++i) {
      ge_qss[i] = exp(-g_RT_qss[i]);
      inv_ge_qss[i] = 1.0 / ge_qss[i];
    }
  }

  amrex::Real sc_qss[4];
  amrex::Real kf_qss[41], qf_qss[41], qr_qss[41];
  // Fill sc_qss here
  comp_k_f_qss(T, invT, logT, kf_qss);
  comp_qss_coeff(kf_qss, qf_qss, qr_qss, sc, T, g_RT, g_RT_qss);
  comp_sc_qss(sc_qss, qf_qss, qr_qss);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + sc[0] + (5) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  {
    // reaction 0:  CH2 + H (+M) <=> CH3 (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc_qss[0]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[7] * ge[1] * ge_qss[0])
                                    : exp(-(g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
                           (refC) * (sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 1:  CH3 + H (+M) <=> CH4 (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[7] * inv_ge[8] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[7] - g_RT[8]))) *
                           (refC) * (sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 2:  H + HCO (+M) <=> CH2O (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc_qss[2]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[11] * ge[1])
               : exp(-(g_RT[1] - g_RT[11] + g_RT_qss[2]))) *
      (refC) * (sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 3:  CH2O + H (+M) <=> CH2OH (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[11]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (inv_ge_qss[3] * ge[11] * ge[1])
               : exp(-(g_RT[1] + g_RT[11] - g_RT_qss[3]))) *
      (refC) * (sc_qss[3]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 4:  CO + H2 (+M) <=> CH2O (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[9]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[0] * inv_ge[11] * ge[9])
                                    : exp(-(g_RT[0] + g_RT[9] - g_RT[11]))) *
                           (refC) * (sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[9] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 5:  2 O + M <=> O2 + M
    const amrex::Real k_f = 120000.0 * (invT);
    const amrex::Real Corr = mixture + (1.4) * sc[0] + (14.4) * sc[5] + sc[8] +
                             (0.75) * sc[9] + (2.6) * sc[10];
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
    // reaction 6:  H + O + M <=> OH + M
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
    // reaction 7:  CO + O + M <=> CO2 + M
    const amrex::Real k_f = 602.0 * exp(-(1509.6586004963) * invT);
    const amrex::Real Corr = mixture + sc[0] + (5) * sc[3] + (5) * sc[5] +
                             sc[8] + (0.5) * sc[9] + (2.5) * sc[10];
    const amrex::Real qf = Corr * k_f * (sc[2] * sc[9]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[9] * ge[2] * inv_ge[10])
                                    : exp(-(g_RT[2] + g_RT[9] - g_RT[10]))) *
                           (refC) * (sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 8:  H + O2 + M <=> HO2 + M
    const amrex::Real k_f = 2800000.0 * exp((-0.86) * logT);
    const amrex::Real Corr = mixture + (-1) * sc[3] + (-1) * sc[5] +
                             (-0.25) * sc[9] + (0.5) * sc[10] + (-1) * sc[12];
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
    // reaction 9:  H + O2 + O2 <=> HO2 + O2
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
    // reaction 10:  H + O2 + H2O <=> HO2 + H2O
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
    // reaction 11:  H + O2 + N2 <=> HO2 + N2
    const amrex::Real k_f = 375000000.0 * exp((-1.72) * logT);
    const amrex::Real qf = k_f * (sc[1] * sc[3] * sc[12]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[6] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 12:  2 H + M <=> H2 + M
    const amrex::Real k_f = 1000000.0 * (invT);
    const amrex::Real Corr =
      mixture + (-1) * sc[0] + (-1) * sc[5] + sc[8] + (-1) * sc[10];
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
    // reaction 13:  2 H + H2 <=> H2 + H2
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
    // reaction 14:  2 H + H2O <=> H2 + H2O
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
    // reaction 15:  2 H + CO2 <=> H2 + CO2
    const amrex::Real k_f = 550000000.0 * (invT * invT);
    const amrex::Real qf = k_f * ((sc[1] * sc[1]) * sc[10]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 16:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 22000000000.0 * (invT * invT);
    const amrex::Real Corr = mixture + (-0.27) * sc[0] + (2.65) * sc[5] + sc[8];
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
    // reaction 17:  HCO + H2O <=> CO + H + H2O
    const amrex::Real k_f =
      2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
               : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
      (refCinv) * (sc[1] * sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 18:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real Corr =
      mixture + sc[0] + (-1) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
    const amrex::Real qf = Corr * k_f * (sc_qss[2]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
               : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
      (refCinv) * (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 19:  H2 + O <=> H + OH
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
    // reaction 20:  HO2 + O <=> O2 + OH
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
    // reaction 21:  CH2 + O <=> H + HCO
    const amrex::Real k_f = 80000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge_qss[2] * inv_ge[1] * ge[2] * ge_qss[0])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT_qss[0] - g_RT_qss[2]))) *
      (sc[1] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
  }

  {
    // reaction 22:  CH2(S) + O <=> CO + H2
    const amrex::Real k_f = 15000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[9] * ge[2] * ge_qss[1])
               : exp(-(-g_RT[0] + g_RT[2] - g_RT[9] + g_RT_qss[1]))) *
      (sc[0] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 23:  CH3 + O <=> CH2O + H
    const amrex::Real k_f = 84300000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[1] * inv_ge[11] * ge[2])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT[7] - g_RT[11]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[7] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 24:  CH4 + O <=> CH3 + OH
    const amrex::Real k_f =
      1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[8] * ge[2] * inv_ge[7])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[7] + g_RT[8]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 25:  HCO + O <=> CO + OH
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge_qss[2] * inv_ge[9] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[9] + g_RT_qss[2]))) *
      (sc[4] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 26:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[1] * ge[2] * inv_ge[10])
               : exp(-(-g_RT[1] + g_RT[2] - g_RT[10] + g_RT_qss[2]))) *
      (sc[1] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 27:  CH2O + O <=> HCO + OH
    const amrex::Real k_f = 39000000.0 * exp(-(1781.39714858563) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge_qss[2] * ge[11] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] + g_RT[11] - g_RT_qss[2]))) *
      (sc[4] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 28:  CH2OH + O <=> CH2O + OH
    const amrex::Real k_f = 10000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge_qss[3] * inv_ge[11] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[11] + g_RT_qss[3]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 29:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 2500000.0 * exp(-(24053.893701241) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * ge[9] * inv_ge[10] * inv_ge[2])
               : exp(-(-g_RT[2] + g_RT[3] + g_RT[9] - g_RT[10]))) *
      (sc[2] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 30:  CH2O + O2 <=> HCO + HO2
    const amrex::Real k_f = 100000000.0 * exp(-(20128.7813399506) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * inv_ge_qss[2] * ge[11])
               : exp(-(g_RT[3] - g_RT[6] + g_RT[11] - g_RT_qss[2]))) *
      (sc[6] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 31:  H + O2 <=> O + OH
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
    // reaction 32:  H + HO2 <=> H2O + O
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
    // reaction 33:  H + HO2 <=> H2 + O2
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
    // reaction 34:  H + HO2 <=> 2 OH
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
    // reaction 35:  CH4 + H <=> CH3 + H2
    const amrex::Real k_f =
      660.0 * exp((1.62) * logT - (5454.89974312662) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[8] * ge[1] * inv_ge[7])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[7] + g_RT[8]))) *
      (sc[0] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 36:  H + HCO <=> CO + H2
    const amrex::Real k_f = 73400000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge_qss[2] * inv_ge[9] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
      (sc[0] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 37:  CH2O + H <=> H2 + HCO
    const amrex::Real k_f =
      23000.0 * exp((1.05) * logT - (1648.04397220846) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge_qss[2] * ge[11] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[11] - g_RT_qss[2]))) *
      (sc[0] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 38:  CH2OH + H <=> CH2O + H2
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge_qss[3] * inv_ge[11] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT_qss[3]))) *
      (sc[0] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 39:  CH2OH + H <=> CH3 + OH
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge_qss[3] * ge[1] * inv_ge[7])
               : exp(-(g_RT[1] - g_RT[4] - g_RT[7] + g_RT_qss[3]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 40:  CH2OH + H <=> CH2(S) + H2O
    const amrex::Real k_f = 6000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[3] * ge[1] * inv_ge_qss[1] * inv_ge[5])
               : exp(-(g_RT[1] - g_RT[5] - g_RT_qss[1] + g_RT_qss[3]))) *
      (sc[5] * sc_qss[1]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 41:  H2 + OH <=> H + H2O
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
    // reaction 42:  2 OH <=> H2O + O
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
    // reaction 43:  HO2 + OH <=> H2O + O2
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
    // reaction 44:  CH2 + OH <=> CH2O + H
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[0])
               : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[0]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 45:  CH2(S) + OH <=> CH2O + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[1])
               : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[1]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 46:  CH3 + OH <=> CH2 + H2O
    const amrex::Real k_f =
      56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[0] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[0]))) *
      (sc[5] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 47:  CH3 + OH <=> CH2(S) + H2O
    const amrex::Real k_f = 25010000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[1] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[1]))) *
      (sc[5] * sc_qss[1]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 48:  CH4 + OH <=> CH3 + H2O
    const amrex::Real k_f =
      100.0 * exp((1.6) * logT - (1570.04494451615) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[7] * inv_ge[5] * ge[8])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[7] + g_RT[8]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 49:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      47.6 * exp((1.228) * logT - (35.2253673449136) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[9] * inv_ge[10] * inv_ge[1])
               : exp(-(-g_RT[1] + g_RT[4] + g_RT[9] - g_RT[10]))) *
      (sc[1] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 50:  HCO + OH <=> CO + H2O
    const amrex::Real k_f = 50000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge_qss[2] * inv_ge[9] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[9] + g_RT_qss[2]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 51:  CH2O + OH <=> H2O + HCO
    const amrex::Real k_f =
      3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge_qss[2] * ge[11] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] + g_RT[11] - g_RT_qss[2]))) *
      (sc[5] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 52:  CH2OH + OH <=> CH2O + H2O
    const amrex::Real k_f = 5000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge_qss[3] * inv_ge[11] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[11] + g_RT_qss[3]))) *
      (sc[5] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 53:  CH2 + HO2 <=> CH2O + OH
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[11] * ge_qss[0])
               : exp(-(-g_RT[4] + g_RT[6] - g_RT[11] + g_RT_qss[0]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 54:  CH3 + HO2 <=> CH4 + O2
    const amrex::Real k_f = 1000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * ge[7] * inv_ge[8])
               : exp(-(-g_RT[3] + g_RT[6] + g_RT[7] - g_RT[8]))) *
      (sc[3] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[6] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 55:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f = 150000000.0 * exp(-(11875.9809905709) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * ge[9] * inv_ge[10])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[9] - g_RT[10]))) *
      (sc[4] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 56:  CH2 + O2 <=> HCO + OH
    const amrex::Real k_f = 13200000.0 * exp(-(754.829300248149) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge_qss[2] * ge_qss[0])
               : exp(-(g_RT[3] - g_RT[4] + g_RT_qss[0] - g_RT_qss[2]))) *
      (sc[4] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 57:  CH2 + H2 <=> CH3 + H
    const amrex::Real k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[0] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
      (sc[1] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 58:  CH2 + CH4 <=> 2 CH3
    const amrex::Real k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[0] * ge[8])
               : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[0]))) *
      ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[7] += 2.000000 * qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 59:  CH2(S) + N2 <=> CH2 + N2
    const amrex::Real k_f = 15000000.0 * exp(-(301.93172009926) * invT);
    const amrex::Real qf = k_f * (sc[12] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[12] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[12] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 60:  CH2(S) + O2 <=> CO + H + OH
    const amrex::Real k_f = 28000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[9] * inv_ge[1] * ge_qss[1])
               : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] - g_RT[9] + g_RT_qss[1]))) *
      (refCinv) * (sc[1] * sc[4] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 61:  CH2(S) + O2 <=> CO + H2O
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[9] * inv_ge[5] * ge_qss[1])
               : exp(-(g_RT[3] - g_RT[5] - g_RT[9] + g_RT_qss[1]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[5] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 62:  CH2(S) + H2 <=> CH3 + H
    const amrex::Real k_f = 70000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[1] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[1]))) *
      (sc[1] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 63:  CH2(S) + H2O <=> CH2 + H2O
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[5] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 64:  CH2(S) + CH4 <=> 2 CH3
    const amrex::Real k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[1] * ge[8])
               : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[1]))) *
      ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[7] += 2.000000 * qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 65:  CH2(S) + CO <=> CH2 + CO
    const amrex::Real k_f = 9000000.0;
    const amrex::Real qf = k_f * (sc[9] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[9] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[9] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 66:  CH2(S) + CO2 <=> CH2 + CO2
    const amrex::Real k_f = 7000000.0;
    const amrex::Real qf = k_f * (sc[10] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[10] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[10] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 67:  CH2(S) + CO2 <=> CH2O + CO
    const amrex::Real k_f = 14000000.0;
    const amrex::Real qf = k_f * (sc[10] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[9] * ge[10] * ge_qss[1] * inv_ge[11])
               : exp(-(-g_RT[9] + g_RT[10] - g_RT[11] + g_RT_qss[1]))) *
      (sc[9] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[9] += qdot;
    wdot[10] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 68:  CH3 + O2 <=> CH2O + OH
    const amrex::Real k_f = 36000.0 * exp(-(4498.78262947897) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * ge[7] * inv_ge[11])
               : exp(-(g_RT[3] - g_RT[4] + g_RT[7] - g_RT[11]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[7] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 69:  CH3 + HCO <=> CH4 + CO
    const amrex::Real k_f = 26480000.0;
    const amrex::Real qf = k_f * (sc[7] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[8] * ge[7] * inv_ge[9])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[9] + g_RT_qss[2]))) *
      (sc[8] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 70:  CH2O + CH3 <=> CH4 + HCO
    const amrex::Real k_f =
      0.00332 * exp((2.81) * logT - (2948.86646630277) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge_qss[2] * ge[7] * ge[11] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] + g_RT[11] - g_RT_qss[2]))) *
      (sc[8] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 71:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f = 7600000.0 * exp(-(201.287813399506) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[2] * inv_ge[9])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[9] + g_RT_qss[2]))) *
      (sc[6] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 72:  CH2OH + O2 <=> CH2O + HO2
    const amrex::Real k_f = 18000000.0 * exp(-(452.897580148889) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[3] * inv_ge[11])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[11] + g_RT_qss[3]))) *
      (sc[6] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[11] += qdot;
  }
}

// GPU version of productionRate: no more use of thermo namespace vectors
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
productionRate_light(
  amrex::Real* wdot,
  amrex::Real* sc,
  amrex::Real* g_RT,
  amrex::Real* g_RT_qss,
  amrex::Real* sc_qss,
  amrex::Real* kf_qss,
  amrex::Real* qf_qss,
  amrex::Real* qr_qss,
  const amrex::Real T,
  const amrex::Real invT,
  [[maybe_unused]] const amrex::Real logT)
{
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
  gibbs(g_RT, T);
  gibbs_qss(g_RT_qss, T);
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
  [[maybe_unused]] amrex::Real ge_qss[4] = {}, inv_ge_qss[4] = {};
  if (kc_fast) {
    for (int i = 0; i < 4; ++i) {
      ge_qss[i] = exp(-g_RT_qss[i]);
      inv_ge_qss[i] = 1.0 / ge_qss[i];
    }
  }

  // Fill sc_qss here
  comp_k_f_qss(T, invT, logT, kf_qss);
  comp_qss_coeff(kf_qss, qf_qss, qr_qss, sc, T, g_RT, g_RT_qss);
  comp_sc_qss(sc_qss, qf_qss, qr_qss);

  // third-body enhancements used by several reactions
  const amrex::Real tb0 =
    mixture + sc[0] + (5) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
  const amrex::Real lntb0 = log(amrex::max(tb0, amrex::Real(1e-20)));

  {
    // reaction 0:  CH2 + H (+M) <=> CH3 (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc_qss[0]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (inv_ge[7] * ge[1] * ge_qss[0])
                                    : exp(-(g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
                           (refC) * (sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 1:  CH3 + H (+M) <=> CH4 (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[7]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[7] * inv_ge[8] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[7] - g_RT[8]))) *
                           (refC) * (sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 2:  H + HCO (+M) <=> CH2O (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc_qss[2]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[11] * ge[1])
               : exp(-(g_RT[1] - g_RT[11] + g_RT_qss[2]))) *
      (refC) * (sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 3:  CH2O + H (+M) <=> CH2OH (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[1] * sc[11]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (inv_ge_qss[3] * ge[11] * ge[1])
               : exp(-(g_RT[1] + g_RT[11] - g_RT_qss[3]))) *
      (refC) * (sc_qss[3]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 4:  CO + H2 (+M) <=> CH2O (+M)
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
    const amrex::Real qf = Corr * k_f * (sc[0] * sc[9]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[0] * inv_ge[11] * ge[9])
                                    : exp(-(g_RT[0] + g_RT[9] - g_RT[11]))) *
                           (refC) * (sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[9] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 5:  2 O + M <=> O2 + M
    const amrex::Real k_f = 120000.0 * (invT);
    const amrex::Real Corr = mixture + (1.4) * sc[0] + (14.4) * sc[5] + sc[8] +
                             (0.75) * sc[9] + (2.6) * sc[10];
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
    // reaction 6:  H + O + M <=> OH + M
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
    // reaction 7:  CO + O + M <=> CO2 + M
    const amrex::Real k_f = 602.0 * exp(-(1509.6586004963) * invT);
    const amrex::Real Corr = mixture + sc[0] + (5) * sc[3] + (5) * sc[5] +
                             sc[8] + (0.5) * sc[9] + (2.5) * sc[10];
    const amrex::Real qf = Corr * k_f * (sc[2] * sc[9]);
    const amrex::Real qr = Corr * k_f *
                           (kc_fast ? (ge[9] * ge[2] * inv_ge[10])
                                    : exp(-(g_RT[2] + g_RT[9] - g_RT[10]))) *
                           (refC) * (sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 8:  H + O2 + M <=> HO2 + M
    const amrex::Real k_f = 2800000.0 * exp((-0.86) * logT);
    const amrex::Real Corr = mixture + (-1) * sc[3] + (-1) * sc[5] +
                             (-0.25) * sc[9] + (0.5) * sc[10] + (-1) * sc[12];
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
    // reaction 9:  H + O2 + O2 <=> HO2 + O2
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
    // reaction 10:  H + O2 + H2O <=> HO2 + H2O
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
    // reaction 11:  H + O2 + N2 <=> HO2 + N2
    const amrex::Real k_f = 375000000.0 * exp((-1.72) * logT);
    const amrex::Real qf = k_f * (sc[1] * sc[3] * sc[12]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (ge[3] * inv_ge[6] * ge[1])
                                    : exp(-(g_RT[1] + g_RT[3] - g_RT[6]))) *
                           (refC) * (sc[6] * sc[12]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[3] -= qdot;
    wdot[6] += qdot;
  }

  {
    // reaction 12:  2 H + M <=> H2 + M
    const amrex::Real k_f = 1000000.0 * (invT);
    const amrex::Real Corr =
      mixture + (-1) * sc[0] + (-1) * sc[5] + sc[8] + (-1) * sc[10];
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
    // reaction 13:  2 H + H2 <=> H2 + H2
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
    // reaction 14:  2 H + H2O <=> H2 + H2O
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
    // reaction 15:  2 H + CO2 <=> H2 + CO2
    const amrex::Real k_f = 550000000.0 * (invT * invT);
    const amrex::Real qf = k_f * ((sc[1] * sc[1]) * sc[10]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge[0] * ge[1] * ge[1])
                                    : exp(-(-g_RT[0] + 2.000000 * g_RT[1]))) *
                           (refC) * (sc[0] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= 2.000000 * qdot;
  }

  {
    // reaction 16:  H + OH + M <=> H2O + M
    const amrex::Real k_f = 22000000000.0 * (invT * invT);
    const amrex::Real Corr = mixture + (-0.27) * sc[0] + (2.65) * sc[5] + sc[8];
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
    // reaction 17:  HCO + H2O <=> CO + H + H2O
    const amrex::Real k_f =
      2244000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real qf = k_f * (sc[5] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
               : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
      (refCinv) * (sc[1] * sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 18:  HCO + M <=> CO + H + M
    const amrex::Real k_f =
      187000000000.0 * (invT)*exp(-(8554.73206947902) * invT);
    const amrex::Real Corr =
      mixture + sc[0] + (-1) * sc[5] + sc[8] + (0.5) * sc[9] + sc[10];
    const amrex::Real qf = Corr * k_f * (sc_qss[2]);
    const amrex::Real qr =
      Corr * k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[9] * inv_ge[1])
               : exp(-(-g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
      (refCinv) * (sc[1] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 19:  H2 + O <=> H + OH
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
    // reaction 20:  HO2 + O <=> O2 + OH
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
    // reaction 21:  CH2 + O <=> H + HCO
    const amrex::Real k_f = 80000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge_qss[2] * inv_ge[1] * ge[2] * ge_qss[0])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT_qss[0] - g_RT_qss[2]))) *
      (sc[1] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
  }

  {
    // reaction 22:  CH2(S) + O <=> CO + H2
    const amrex::Real k_f = 15000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge[9] * ge[2] * ge_qss[1])
               : exp(-(-g_RT[0] + g_RT[2] - g_RT[9] + g_RT_qss[1]))) *
      (sc[0] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[2] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 23:  CH3 + O <=> CH2O + H
    const amrex::Real k_f = 84300000.0;
    const amrex::Real qf = k_f * (sc[2] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[7] * inv_ge[1] * inv_ge[11] * ge[2])
               : exp(-(-g_RT[1] + g_RT[2] + g_RT[7] - g_RT[11]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[7] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 24:  CH4 + O <=> CH3 + OH
    const amrex::Real k_f =
      1020.0 * exp((1.5) * logT - (4327.68798808939) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[8] * ge[2] * inv_ge[7])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[7] + g_RT[8]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 25:  HCO + O <=> CO + OH
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge_qss[2] * inv_ge[9] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[9] + g_RT_qss[2]))) *
      (sc[4] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 26:  HCO + O <=> CO2 + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[1] * ge[2] * inv_ge[10])
               : exp(-(-g_RT[1] + g_RT[2] - g_RT[10] + g_RT_qss[2]))) *
      (sc[1] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[2] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 27:  CH2O + O <=> HCO + OH
    const amrex::Real k_f = 39000000.0 * exp(-(1781.39714858563) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * inv_ge_qss[2] * ge[11] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] + g_RT[11] - g_RT_qss[2]))) *
      (sc[4] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 28:  CH2OH + O <=> CH2O + OH
    const amrex::Real k_f = 10000000.0;
    const amrex::Real qf = k_f * (sc[2] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge_qss[3] * inv_ge[11] * ge[2])
               : exp(-(g_RT[2] - g_RT[4] - g_RT[11] + g_RT_qss[3]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 29:  CO + O2 <=> CO2 + O
    const amrex::Real k_f = 2500000.0 * exp(-(24053.893701241) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * ge[9] * inv_ge[10] * inv_ge[2])
               : exp(-(-g_RT[2] + g_RT[3] + g_RT[9] - g_RT[10]))) *
      (sc[2] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[2] += qdot;
    wdot[3] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 30:  CH2O + O2 <=> HCO + HO2
    const amrex::Real k_f = 100000000.0 * exp(-(20128.7813399506) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * inv_ge_qss[2] * ge[11])
               : exp(-(g_RT[3] - g_RT[6] + g_RT[11] - g_RT_qss[2]))) *
      (sc[6] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 31:  H + O2 <=> O + OH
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
    // reaction 32:  H + HO2 <=> H2O + O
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
    // reaction 33:  H + HO2 <=> H2 + O2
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
    // reaction 34:  H + HO2 <=> 2 OH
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
    // reaction 35:  CH4 + H <=> CH3 + H2
    const amrex::Real k_f =
      660.0 * exp((1.62) * logT - (5454.89974312662) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge[8] * ge[1] * inv_ge[7])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[7] + g_RT[8]))) *
      (sc[0] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 36:  H + HCO <=> CO + H2
    const amrex::Real k_f = 73400000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge_qss[2] * inv_ge[9] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[9] + g_RT_qss[2]))) *
      (sc[0] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 37:  CH2O + H <=> H2 + HCO
    const amrex::Real k_f =
      23000.0 * exp((1.05) * logT - (1648.04397220846) * invT);
    const amrex::Real qf = k_f * (sc[1] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * inv_ge_qss[2] * ge[11] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] + g_RT[11] - g_RT_qss[2]))) *
      (sc[0] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 38:  CH2OH + H <=> CH2O + H2
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[0] * ge_qss[3] * inv_ge[11] * ge[1])
               : exp(-(-g_RT[0] + g_RT[1] - g_RT[11] + g_RT_qss[3]))) *
      (sc[0] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[0] += qdot;
    wdot[1] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 39:  CH2OH + H <=> CH3 + OH
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge_qss[3] * ge[1] * inv_ge[7])
               : exp(-(g_RT[1] - g_RT[4] - g_RT[7] + g_RT_qss[3]))) *
      (sc[4] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[4] += qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 40:  CH2OH + H <=> CH2(S) + H2O
    const amrex::Real k_f = 6000000.0;
    const amrex::Real qf = k_f * (sc[1] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[3] * ge[1] * inv_ge_qss[1] * inv_ge[5])
               : exp(-(g_RT[1] - g_RT[5] - g_RT_qss[1] + g_RT_qss[3]))) *
      (sc[5] * sc_qss[1]);
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 41:  H2 + OH <=> H + H2O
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
    // reaction 42:  2 OH <=> H2O + O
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
    // reaction 43:  HO2 + OH <=> H2O + O2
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
    // reaction 44:  CH2 + OH <=> CH2O + H
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[0])
               : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[0]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 45:  CH2(S) + OH <=> CH2O + H
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[11] * inv_ge[1] * ge_qss[1])
               : exp(-(-g_RT[1] + g_RT[4] - g_RT[11] + g_RT_qss[1]))) *
      (sc[1] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 46:  CH3 + OH <=> CH2 + H2O
    const amrex::Real k_f =
      56.0 * exp((1.6) * logT - (2727.44987156331) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[0] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[0]))) *
      (sc[5] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 47:  CH3 + OH <=> CH2(S) + H2O
    const amrex::Real k_f = 25010000.0;
    const amrex::Real qf = k_f * (sc[4] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[7] * inv_ge_qss[1] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] + g_RT[7] - g_RT_qss[1]))) *
      (sc[5] * sc_qss[1]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] -= qdot;
  }

  {
    // reaction 48:  CH4 + OH <=> CH3 + H2O
    const amrex::Real k_f =
      100.0 * exp((1.6) * logT - (1570.04494451615) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[8]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge[7] * inv_ge[5] * ge[8])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[7] + g_RT[8]))) *
      (sc[5] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[7] += qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 49:  CO + OH <=> CO2 + H
    const amrex::Real k_f =
      47.6 * exp((1.228) * logT - (35.2253673449136) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge[9] * inv_ge[10] * inv_ge[1])
               : exp(-(-g_RT[1] + g_RT[4] + g_RT[9] - g_RT[10]))) *
      (sc[1] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[4] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 50:  HCO + OH <=> CO + H2O
    const amrex::Real k_f = 50000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge_qss[2] * inv_ge[9] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[9] + g_RT_qss[2]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 51:  CH2O + OH <=> H2O + HCO
    const amrex::Real k_f =
      3430.0 * exp((1.18) * logT - (-224.939131473948) * invT);
    const amrex::Real qf = k_f * (sc[4] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * inv_ge_qss[2] * ge[11] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] + g_RT[11] - g_RT_qss[2]))) *
      (sc[5] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 52:  CH2OH + OH <=> CH2O + H2O
    const amrex::Real k_f = 5000000.0;
    const amrex::Real qf = k_f * (sc[4] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[4] * ge_qss[3] * inv_ge[11] * inv_ge[5])
               : exp(-(g_RT[4] - g_RT[5] - g_RT[11] + g_RT_qss[3]))) *
      (sc[5] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 53:  CH2 + HO2 <=> CH2O + OH
    const amrex::Real k_f = 20000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * inv_ge[11] * ge_qss[0])
               : exp(-(-g_RT[4] + g_RT[6] - g_RT[11] + g_RT_qss[0]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 54:  CH3 + HO2 <=> CH4 + O2
    const amrex::Real k_f = 1000000.0;
    const amrex::Real qf = k_f * (sc[6] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[3] * ge[6] * ge[7] * inv_ge[8])
               : exp(-(-g_RT[3] + g_RT[6] + g_RT[7] - g_RT[8]))) *
      (sc[3] * sc[8]);
    const amrex::Real qdot = qf - qr;
    wdot[3] += qdot;
    wdot[6] -= qdot;
    wdot[7] -= qdot;
    wdot[8] += qdot;
  }

  {
    // reaction 55:  CO + HO2 <=> CO2 + OH
    const amrex::Real k_f = 150000000.0 * exp(-(11875.9809905709) * invT);
    const amrex::Real qf = k_f * (sc[6] * sc[9]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[6] * ge[9] * inv_ge[10])
               : exp(-(-g_RT[4] + g_RT[6] + g_RT[9] - g_RT[10]))) *
      (sc[4] * sc[10]);
    const amrex::Real qdot = qf - qr;
    wdot[4] += qdot;
    wdot[6] -= qdot;
    wdot[9] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 56:  CH2 + O2 <=> HCO + OH
    const amrex::Real k_f = 13200000.0 * exp(-(754.829300248149) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge_qss[2] * ge_qss[0])
               : exp(-(g_RT[3] - g_RT[4] + g_RT_qss[0] - g_RT_qss[2]))) *
      (sc[4] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
  }

  {
    // reaction 57:  CH2 + H2 <=> CH3 + H
    const amrex::Real k_f = 0.5 * (T * T) * exp(-(3638.27722719608) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[0] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[0]))) *
      (sc[1] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 58:  CH2 + CH4 <=> 2 CH3
    const amrex::Real k_f = 2.46 * (T * T) * exp(-(4161.62554203479) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc_qss[0]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[0] * ge[8])
               : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[0]))) *
      ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[7] += 2.000000 * qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 59:  CH2(S) + N2 <=> CH2 + N2
    const amrex::Real k_f = 15000000.0 * exp(-(301.93172009926) * invT);
    const amrex::Real qf = k_f * (sc[12] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[12] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[12] -= qdot;
    wdot[12] += qdot;
  }

  {
    // reaction 60:  CH2(S) + O2 <=> CO + H + OH
    const amrex::Real k_f = 28000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * inv_ge[9] * inv_ge[1] * ge_qss[1])
               : exp(-(-g_RT[1] + g_RT[3] - g_RT[4] - g_RT[9] + g_RT_qss[1]))) *
      (refCinv) * (sc[1] * sc[4] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[1] += qdot;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 61:  CH2(S) + O2 <=> CO + H2O
    const amrex::Real k_f = 12000000.0;
    const amrex::Real qf = k_f * (sc[3] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[9] * inv_ge[5] * ge_qss[1])
               : exp(-(g_RT[3] - g_RT[5] - g_RT[9] + g_RT_qss[1]))) *
      (sc[5] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[5] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 62:  CH2(S) + H2 <=> CH3 + H
    const amrex::Real k_f = 70000000.0;
    const amrex::Real qf = k_f * (sc[0] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[0] * inv_ge[7] * ge_qss[1] * inv_ge[1])
               : exp(-(g_RT[0] - g_RT[1] - g_RT[7] + g_RT_qss[1]))) *
      (sc[1] * sc[7]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[1] += qdot;
    wdot[7] += qdot;
  }

  {
    // reaction 63:  CH2(S) + H2O <=> CH2 + H2O
    const amrex::Real k_f = 30000000.0;
    const amrex::Real qf = k_f * (sc[5] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[5] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[5] -= qdot;
    wdot[5] += qdot;
  }

  {
    // reaction 64:  CH2(S) + CH4 <=> 2 CH3
    const amrex::Real k_f = 16000000.0 * exp(-(-286.835134094297) * invT);
    const amrex::Real qf = k_f * (sc[8] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[7] * inv_ge[7] * ge_qss[1] * ge[8])
               : exp(-(-2.000000 * g_RT[7] + g_RT[8] + g_RT_qss[1]))) *
      ((sc[7] * sc[7]));
    const amrex::Real qdot = qf - qr;
    wdot[7] += 2.000000 * qdot;
    wdot[8] -= qdot;
  }

  {
    // reaction 65:  CH2(S) + CO <=> CH2 + CO
    const amrex::Real k_f = 9000000.0;
    const amrex::Real qf = k_f * (sc[9] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[9] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[9] -= qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 66:  CH2(S) + CO2 <=> CH2 + CO2
    const amrex::Real k_f = 7000000.0;
    const amrex::Real qf = k_f * (sc[10] * sc_qss[1]);
    const amrex::Real qr = k_f *
                           (kc_fast ? (inv_ge_qss[0] * ge_qss[1])
                                    : exp(-(-g_RT_qss[0] + g_RT_qss[1]))) *
                           (sc[10] * sc_qss[0]);
    const amrex::Real qdot = qf - qr;
    wdot[10] -= qdot;
    wdot[10] += qdot;
  }

  {
    // reaction 67:  CH2(S) + CO2 <=> CH2O + CO
    const amrex::Real k_f = 14000000.0;
    const amrex::Real qf = k_f * (sc[10] * sc_qss[1]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[9] * ge[10] * ge_qss[1] * inv_ge[11])
               : exp(-(-g_RT[9] + g_RT[10] - g_RT[11] + g_RT_qss[1]))) *
      (sc[9] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[9] += qdot;
    wdot[10] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 68:  CH3 + O2 <=> CH2O + OH
    const amrex::Real k_f = 36000.0 * exp(-(4498.78262947897) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc[7]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[4] * ge[3] * ge[7] * inv_ge[11])
               : exp(-(g_RT[3] - g_RT[4] + g_RT[7] - g_RT[11]))) *
      (sc[4] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[4] += qdot;
    wdot[7] -= qdot;
    wdot[11] += qdot;
  }

  {
    // reaction 69:  CH3 + HCO <=> CH4 + CO
    const amrex::Real k_f = 26480000.0;
    const amrex::Real qf = k_f * (sc[7] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge_qss[2] * inv_ge[8] * ge[7] * inv_ge[9])
               : exp(-(g_RT[7] - g_RT[8] - g_RT[9] + g_RT_qss[2]))) *
      (sc[8] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 70:  CH2O + CH3 <=> CH4 + HCO
    const amrex::Real k_f =
      0.00332 * exp((2.81) * logT - (2948.86646630277) * invT);
    const amrex::Real qf = k_f * (sc[7] * sc[11]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge_qss[2] * ge[7] * ge[11] * inv_ge[8])
               : exp(-(g_RT[7] - g_RT[8] + g_RT[11] - g_RT_qss[2]))) *
      (sc[8] * sc_qss[2]);
    const amrex::Real qdot = qf - qr;
    wdot[7] -= qdot;
    wdot[8] += qdot;
    wdot[11] -= qdot;
  }

  {
    // reaction 71:  HCO + O2 <=> CO + HO2
    const amrex::Real k_f = 7600000.0 * exp(-(201.287813399506) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc_qss[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[2] * inv_ge[9])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[9] + g_RT_qss[2]))) *
      (sc[6] * sc[9]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[9] += qdot;
  }

  {
    // reaction 72:  CH2OH + O2 <=> CH2O + HO2
    const amrex::Real k_f = 18000000.0 * exp(-(452.897580148889) * invT);
    const amrex::Real qf = k_f * (sc[3] * sc_qss[3]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (ge[3] * inv_ge[6] * ge_qss[3] * inv_ge[11])
               : exp(-(g_RT[3] - g_RT[6] - g_RT[11] + g_RT_qss[3]))) *
      (sc[6] * sc[11]);
    const amrex::Real qdot = qf - qr;
    wdot[3] -= qdot;
    wdot[6] += qdot;
    wdot[11] += qdot;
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
  XW += x[0] * 2.0160000000000000e+00;  // H2
  XW += x[1] * 1.0080000000000000e+00;  // H
  XW += x[2] * 1.5999000000000001e+01;  // O
  XW += x[3] * 3.1998000000000001e+01;  // O2
  XW += x[4] * 1.7007000000000001e+01;  // OH
  XW += x[5] * 1.8015000000000001e+01;  // H2O
  XW += x[6] * 3.3006000000000000e+01;  // HO2
  XW += x[7] * 1.5035000000000000e+01;  // CH3
  XW += x[8] * 1.6042999999999999e+01;  // CH4
  XW += x[9] * 2.8009999999999998e+01;  // CO
  XW += x[10] * 4.4009000000000000e+01; // CO2
  XW += x[11] * 3.0026000000000000e+01; // CH2O
  XW += x[12] * 2.8013999999999999e+01; // N2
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
  kcharge[0] = 0;  // H2
  kcharge[1] = 0;  // H
  kcharge[2] = 0;  // O
  kcharge[3] = 0;  // O2
  kcharge[4] = 0;  // OH
  kcharge[5] = 0;  // H2O
  kcharge[6] = 0;  // HO2
  kcharge[7] = 0;  // CH3
  kcharge[8] = 0;  // CH4
  kcharge[9] = 0;  // CO
  kcharge[10] = 0; // CO2
  kcharge[11] = 0; // CH2O
  kcharge[12] = 0; // N2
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

// compute an approx to the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond(
  amrex::Real* /*J*/,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*HP*/)
{

  // Analytical Jacobian with QSSA is only supported with symbolic
  // implementation. Re-build in ceptr with -qsj flag.
  amrex::Abort();
}

// aJacobian_precond, only the entries in aJacobian_precond_csr_pattern, in
// compressed sparse row (CSR) order
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond_csr(
  amrex::Real* /*Jv*/,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*HP*/)
{
  amrex::Abort("aJacobian_precond_csr is not available for this mechanism");
}

// the compressed sparse row (CSR) pattern of aJacobian_precond_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_precond_csr, and col_idx holds the column of each. Rows dwdot[k]/dt
// then dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_PRECOND_JAC_ENTRIES = 40;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[15] = {0,  2,  4,  6,  8,  10, 12, 14,
                          16, 18, 20, 22, 24, 26, 40};
  constexpr int ci[40] = {0, 13, 1, 13, 2, 13, 3,  13, 4,  13, 5,  13, 6, 13,
                          7, 13, 8, 13, 9, 13, 10, 13, 11, 13, 12, 13, 0, 1,
                          2, 3,  4, 5,  6, 7,  8,  9,  10, 11, 12, 13};
  for (int i = 0; i < 15; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 40; ++i) {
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

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian(
  amrex::Real* AMREX_RESTRICT J,
  amrex::Real* AMREX_RESTRICT sc,
  amrex::Real T,
  const int consP)
{
#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  const amrex::Real invT = 1.0 / T;
  [[maybe_unused]] const amrex::Real logT = log(T);

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  const amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] const amrex::Real refCinv = 1 / refC;
  amrex::Real g_RT[13];
  amrex::Real h_RT[13];
  amrex::Real g_RT_qss[4];
  [[maybe_unused]] amrex::Real h_RT_qss[4];
  amrex::Real sc_qss[4];
  amrex::Real kf_qss[41];
  amrex::Real T_pert1, pertT;
  amrex::Real wdot_pert1[13], wdot[13];

  // dwdot/dT by finite difference
  pertT = 1e-2;
  T_pert1 = T + pertT;

  const amrex::Real invT_pert1 = 1.0 / T_pert1;
  const amrex::Real logT_pert1 = log(T_pert1);
  productionRate_light(
    wdot_pert1, sc, g_RT, g_RT_qss, sc_qss, kf_qss, &J[0], &J[41], T_pert1,
    invT_pert1, logT_pert1);
  productionRate_light(
    wdot, sc, g_RT, g_RT_qss, sc_qss, kf_qss, &J[0], &J[41], T, invT, logT);

  // compute the species enthalpy
  speciesEnthalpy(h_RT, T);
  for (int i = 0; i < 196; i++) {
    J[i] = 0.0;
  }
  // Species terms
  const amrex::Real x3 = exp(-g_RT[1] + g_RT[5] + g_RT_qss[1] - g_RT_qss[3]);
  const amrex::Real x10 =
    sc[11] + sc[12] + sc[1] + sc[2] + sc[4] + sc[6] + sc[7] + 2 * sc[8];
  const amrex::Real x14 = 2 * sc[0] + 2 * sc[10] + sc[3] + 1.5 * sc[9] + x10;
  const amrex::Real x15 = 6.0 * sc[5] + x14;
  amrex::Real x18 = -g_RT[11] - g_RT[1] + g_RT_qss[3];
  amrex::Real x19 = -3286.0235537469407 * invT - 4.82 * logT;
  amrex::Real x23 = 1.27e+20 * x15 * exp(x19);
  amrex::Real x25 = log(
    exp(-4160.0 * invT) + 0.2813 * exp(-0.0097087378640776691 * T) +
    0.7187 * exp(-0.00077459333849728897 * T));
  amrex::Real x28 = -0.2909773028751787 * x25 +
                    0.43429448190325176 * log(x23 / kf_qss[2]) - 0.4;
  amrex::Real x33 =
    ((x28) * (x28)) / ((-0.55155399201712974 * x25 - 0.14 * x28 + 0.75) *
                       (-0.55155399201712974 * x25 - 0.14 * x28 + 0.75)) +
    1.0;
  amrex::Real x36 =
    exp(M_LN10 * (0.43429448190325176 * x25 / x33)) / (1.0 + x23 / kf_qss[2]);
  amrex::Real x38 = refC * x36 * exp(x18 + x19);
  amrex::Real x40 = -kf_qss[10] * sc[2] - kf_qss[14] * sc[1] -
                    kf_qss[15] * sc[1] - kf_qss[16] * sc[1] -
                    kf_qss[23] * sc[4] - kf_qss[40] * sc[3] -
                    1.27e+20 * x15 * x38 + 10.0e-13;
  const amrex::Real x42 = (kf_qss[16] * sc[5] * x3 + 10.0e-13) / x40;
  amrex::Real x45 = g_RT[4] - g_RT[5];
  const amrex::Real x47 = exp(-g_RT[7] + g_RT_qss[1] - x45);
  amrex::Real x51 =
    -kf_qss[16] * sc[5] * x3 - kf_qss[18] * sc[4] - kf_qss[20] * sc[5] * x47 -
    kf_qss[28] * sc[12] - kf_qss[29] * sc[3] - kf_qss[30] * sc[3] -
    kf_qss[31] * sc[0] - kf_qss[32] * sc[5] - kf_qss[33] * sc[8] -
    kf_qss[34] * sc[9] - kf_qss[35] * sc[10] - kf_qss[36] * sc[10] -
    kf_qss[6] * sc[2] + 10.0e-13;
  amrex::Real x53 = kf_qss[16] * sc[1] + 10.0e-13;
  amrex::Real x54 = x53 / x51;
  amrex::Real x55 = -x42 * x54 + 1;
  amrex::Real x58 = exp(g_RT_qss[0] - g_RT_qss[1]);
  amrex::Real x63 = kf_qss[28] * sc[12] * x58 + kf_qss[32] * sc[5] * x58 +
                    kf_qss[34] * sc[9] * x58 + kf_qss[35] * sc[10] * x58 +
                    10.0e-13;
  const amrex::Real x65 = x63 / (x51 * x55);
  amrex::Real x66 = g_RT[7] - g_RT[8];
  amrex::Real x68 = g_RT[11] - g_RT_qss[2];
  amrex::Real x71 = -717.0878352357413 * invT - 2.57 * logT;
  amrex::Real x73 = 1350000000000.0 * exp(x71);
  amrex::Real x76 = log(
    exp(-6570.0 * invT) + 0.2176 * exp(-0.0036900369003690036 * T) +
    0.7824 * exp(-0.00036297640653357529 * T));
  amrex::Real x79 = -0.2909773028751787 * x76 +
                    0.43429448190325176 * log(x15 * x73 / kf_qss[1]) - 0.4;
  amrex::Real x84 =
    ((x79) * (x79)) / ((-0.55155399201712974 * x76 - 0.14 * x79 + 0.75) *
                       (-0.55155399201712974 * x76 - 0.14 * x79 + 0.75)) +
    1.0;
  amrex::Real x87 = exp(M_LN10 * (0.43429448190325176 * x76 / x84)) /
                    (1.0 + x15 * x73 / kf_qss[1]);
  const amrex::Real x95 = exp(g_RT[1] - g_RT[2] - g_RT_qss[0] + g_RT_qss[2]);
  const amrex::Real x103 = g_RT[3] - g_RT[6];
  amrex::Real x107 = -g_RT[0] + g_RT[11] + g_RT[1] - g_RT_qss[2];
  amrex::Real x113 =
    kf_qss[25] * exp(-g_RT[3] + g_RT[4] - g_RT_qss[0] + g_RT_qss[2]);
  amrex::Real x115 = -kf_qss[11] * sc[6] * exp(-x103 - x68) -
                     kf_qss[12] * sc[1] - kf_qss[13] * sc[0] * exp(-x107) -
                     kf_qss[21] * sc[4] - kf_qss[22] * sc[5] * exp(-x45 - x68) -
                     kf_qss[37] * sc[7] - kf_qss[38] * sc[8] * exp(-x66 - x68) -
                     kf_qss[39] * sc[3] - kf_qss[3] * sc[5] - kf_qss[4] * x14 -
                     kf_qss[5] * sc[1] * x95 - kf_qss[7] * sc[2] -
                     kf_qss[8] * sc[2] -
                     kf_qss[9] * sc[4] * exp(-g_RT[2] + g_RT[4] - x68) -
                     sc[1] * x15 * x73 * x87 - sc[4] * x113 + 10.0e-13;
  const amrex::Real x120 =
    (kf_qss[25] * sc[3] + kf_qss[5] * sc[2] + 10.0e-13) / x115;
  amrex::Real x122 = -618.9600262034819 * invT - 3.14 * logT;
  amrex::Real x124 = 3200000000000000.0 * exp(x122);
  amrex::Real x127 = log(
    exp(-5590.0 * invT) + 0.32 * exp(-0.01282051282051282 * T) +
    0.68 * exp(-0.00050125313283208019 * T));
  amrex::Real x130 = -0.2909773028751787 * x127 +
                     0.43429448190325176 * log(x124 * x15 / kf_qss[0]) - 0.4;
  amrex::Real x135 =
    ((x130) * (x130)) / ((-0.55155399201712974 * x127 - 0.14 * x130 + 0.75) *
                         (-0.55155399201712974 * x127 - 0.14 * x130 + 0.75) *
                         (-0.55155399201712974 * x127 - 0.14 * x130 + 0.75));
  amrex::Real x136 = 0.43429448190325176 / x15;
  amrex::Real x139 =
    x130 / ((-0.55155399201712974 * x127 - 0.14 * x130 + 0.75) *
            (-0.55155399201712974 * x127 - 0.14 * x130 + 0.75));
  x130 =
    ((x130) * (x130)) / ((-0.55155399201712974 * x127 - 0.14 * x130 + 0.75) *
                         (-0.55155399201712974 * x127 - 0.14 * x130 + 0.75)) +
    1.0;
  amrex::Real x145 = exp(M_LN10 * (0.43429448190325176 * x127 / x130)) /
                     (1.0 + x124 * x15 / kf_qss[0]);
  amrex::Real x150 = sc[1] * x124 * x127 * x145 * x15 / ((x130) * (x130));
  amrex::Real x153 = exp(M_LN10 * (0.43429448190325176 * x127 / x130)) * x15 /
                     (kf_qss[0] * ((1.0 + x124 * x15 / kf_qss[0]) *
                                   (1.0 + x124 * x15 / kf_qss[0])));
  amrex::Real x157 =
    sc[1] * x153 * exp(-1237.9200524069638 * invT - 6.28 * logT);
  amrex::Real x158 = -6400000000000000.0 * sc[1] * x145 * exp(x122) +
                     x150 * (0.56 * x135 * x136 + 4.0 * x136 * x139) +
                     2.048e+31 * x157;
  amrex::Real x162 = -kf_qss[17] * sc[4] -
                     kf_qss[19] * sc[5] * exp(-g_RT[7] + g_RT_qss[0] - x45) -
                     kf_qss[24] * sc[6] - kf_qss[25] * sc[3] -
                     kf_qss[26] * sc[0] - kf_qss[27] * sc[8] -
                     kf_qss[28] * sc[12] * x58 - kf_qss[32] * sc[5] * x58 -
                     kf_qss[34] * sc[9] * x58 - kf_qss[35] * sc[10] * x58 -
                     kf_qss[5] * sc[2] - sc[1] * x124 * x145 * x15 + 10.0e-13;
  amrex::Real x165 =
    (kf_qss[5] * sc[1] * x95 + sc[4] * x113 + 10.0e-13) / ((x162) * (x162));
  amrex::Real x166 = x120 * x165;
  amrex::Real x169 =
    ((x79) * (x79)) / ((-0.55155399201712974 * x76 - 0.14 * x79 + 0.75) *
                       (-0.55155399201712974 * x76 - 0.14 * x79 + 0.75) *
                       (-0.55155399201712974 * x76 - 0.14 * x79 + 0.75));
  x79 = x79 / ((-0.55155399201712974 * x76 - 0.14 * x79 + 0.75) *
               (-0.55155399201712974 * x76 - 0.14 * x79 + 0.75));
  amrex::Real x173 = sc[1] * x15 * x73 * x76 * x87 / ((x84) * (x84));
  amrex::Real x176 = exp(M_LN10 * (0.43429448190325176 * x76 / x84)) * x15 /
                     (kf_qss[1] * ((1.0 + x15 * x73 / kf_qss[1]) *
                                   (1.0 + x15 * x73 / kf_qss[1])));
  amrex::Real x180 =
    -2 * kf_qss[4] +
    3.645e+24 * sc[1] * x176 * exp(-1434.1756704714826 * invT - 5.14 * logT) -
    2700000000000.0 * sc[1] * x87 * exp(x71) +
    x173 * (0.56 * x136 * x169 + 4.0 * x136 * x79);
  amrex::Real x181 = -kf_qss[13] * exp(-x107) + x180;
  amrex::Real x183 = (kf_qss[5] * sc[1] * x95 + sc[4] * x113 + 10.0e-13) / x162;
  amrex::Real x186 = x183 *
                     (kf_qss[25] * sc[3] + kf_qss[5] * sc[2] + 10.0e-13) /
                     ((x115) * (x115));
  amrex::Real x187 = kf_qss[28] * sc[12] + kf_qss[32] * sc[5] +
                     kf_qss[34] * sc[9] + kf_qss[35] * sc[10] + 10.0e-13;
  amrex::Real x189 = x187 * x65 / ((x162) * (x162));
  amrex::Real x191 =
    ((x28) * (x28)) / ((-0.55155399201712974 * x25 - 0.14 * x28 + 0.75) *
                       (-0.55155399201712974 * x25 - 0.14 * x28 + 0.75) *
                       (-0.55155399201712974 * x25 - 0.14 * x28 + 0.75));
  x28 = x28 / ((-0.55155399201712974 * x25 - 0.14 * x28 + 0.75) *
               (-0.55155399201712974 * x25 - 0.14 * x28 + 0.75));
  amrex::Real x197 = 1.27e+20 * x15 * x25 * x38 / ((x33) * (x33));
  amrex::Real x198 =
    exp(M_LN10 * (0.43429448190325176 * x25 / x33)) /
    (kf_qss[2] * ((1.0 + x23 / kf_qss[2]) * (1.0 + x23 / kf_qss[2])));
  const amrex::Real x200 = refC * x15;
  amrex::Real x201 = x200 * exp(-6572.0471074938814 * invT - 9.64 * logT + x18);
  amrex::Real x203 = x197 * (0.56 * x136 * x191 + 4.0 * x136 * x28) +
                     3.2258e+40 * x198 * x201 - 2.54e+20 * x38;
  amrex::Real x205 = (kf_qss[16] * sc[5] * x3 + 10.0e-13) / ((x40) * (x40));
  amrex::Real x206 = x205 * x54;
  amrex::Real x210 = x42 * x53 / ((x51) * (x51));
  amrex::Real x215 = x187 * x63 / (x162 * x51 * ((x55) * (x55)));
  amrex::Real x217 = x187 / (x162 * x55);
  amrex::Real x219 = x217 * x63 / ((x51) * (x51));
  amrex::Real x223 = kf_qss[40] * exp(g_RT[11] - g_RT_qss[3] - x103);
  const amrex::Real x225 = exp(g_RT[11] - g_RT_qss[3] - x45);
  const amrex::Real x230 = exp(-g_RT[1] + g_RT[4] + g_RT[7] - g_RT_qss[3]);
  const amrex::Real x234 = exp(g_RT[0] + g_RT[11] - g_RT[1] - g_RT_qss[3]);
  const amrex::Real x237 = exp(g_RT[11] - g_RT[2] + g_RT[4] - g_RT_qss[3]);
  amrex::Real x243 =
    kf_qss[10] * sc[11] * sc[4] * x237 + kf_qss[14] * sc[0] * sc[11] * x234 +
    kf_qss[15] * sc[4] * sc[7] * x230 + kf_qss[23] * sc[11] * sc[5] * x225 +
    sc[11] * sc[1] * x23 * x36 + sc[11] * sc[6] * x223 + 10.0e-13;
  const amrex::Real x244 = x243 / x40;
  const amrex::Real x247 = exp(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT_qss[1]);
  const amrex::Real x252 = exp(-g_RT[3] + g_RT[5] + g_RT[9] - g_RT_qss[1]);
  const amrex::Real x255 =
    exp(g_RT[1] - g_RT[3] + g_RT[4] + g_RT[9] - g_RT_qss[1]);
  const amrex::Real x257 = refCinv * sc[1];
  const amrex::Real x260 = exp(-g_RT[10] + g_RT[11] + g_RT[9] - g_RT_qss[1]);
  const amrex::Real x265 = exp(g_RT[11] + g_RT[1] - g_RT[4] - g_RT_qss[1]);
  const amrex::Real x269 = -2.0 * g_RT[7] + g_RT[8];
  const amrex::Real x272 = exp(g_RT[0] - g_RT[2] + g_RT[9] - g_RT_qss[1]);
  amrex::Real x275 =
    kf_qss[18] * sc[11] * sc[1] * x265 + kf_qss[20] * sc[4] * sc[7] +
    kf_qss[29] * sc[4] * sc[9] * x255 * x257 +
    kf_qss[30] * sc[5] * sc[9] * x252 + kf_qss[31] * sc[1] * sc[7] * x247 +
    kf_qss[33] * ((sc[7]) * (sc[7])) * exp(-g_RT_qss[1] - x269) +
    kf_qss[36] * sc[11] * sc[9] * x260 + kf_qss[6] * sc[0] * sc[9] * x272 +
    10.0e-13;
  amrex::Real x276 = x244 * x54 - x275 / x51;
  amrex::Real x277 = -g_RT[9] + g_RT_qss[2];
  amrex::Real x279 = kf_qss[39] * exp(-x103 - x277);
  const amrex::Real x281 = refC * sc[11];
  amrex::Real x283 = x87 * exp(g_RT[11] - g_RT[1] - g_RT_qss[2] + x71);
  amrex::Real x288 = exp(g_RT[1] - x277);
  const amrex::Real x290 = exp(-g_RT[2] + g_RT[4] - x277);
  const amrex::Real x294 = exp(g_RT[10] + g_RT[1] - g_RT[2] - g_RT_qss[2]);
  const amrex::Real x298 = exp(-x277 - x45);
  const amrex::Real x303 = exp(g_RT[0] - g_RT[1] - x277);
  const amrex::Real x307 = exp(-x277 - x66);
  amrex::Real x311 =
    kf_qss[11] * sc[11] * sc[3] + kf_qss[12] * sc[0] * sc[9] * x303 +
    kf_qss[13] * sc[11] * sc[1] + kf_qss[21] * sc[5] * sc[9] * x298 +
    kf_qss[22] * sc[11] * sc[4] + kf_qss[37] * sc[8] * sc[9] * x307 +
    kf_qss[38] * sc[11] * sc[7] + kf_qss[3] * sc[5] * sc[9] * x257 * x288 +
    kf_qss[4] * sc[9] * x14 * x257 * x288 + kf_qss[7] * sc[4] * sc[9] * x290 +
    kf_qss[8] * sc[10] * sc[1] * x294 + kf_qss[9] * sc[11] * sc[2] +
    sc[6] * sc[9] * x279 + 1350000000000.0 * x15 * x281 * x283 + 10.0e-13;
  const amrex::Real x312 = x311 / x115;
  amrex::Real x316 =
    kf_qss[26] * exp(-g_RT[0] + g_RT[1] + g_RT[7] - g_RT_qss[0]);
  const amrex::Real x319 = exp(g_RT[11] + g_RT[4] - g_RT[6] - g_RT_qss[0]);
  const amrex::Real x323 = exp(g_RT[11] + g_RT[1] - g_RT[4] - g_RT_qss[0]);
  amrex::Real x326 = -g_RT[1] + g_RT[7] - g_RT_qss[0];
  amrex::Real x329 = 3200000000000000.0 * x145 * exp(x122 + x326);
  amrex::Real x332 =
    kf_qss[17] * sc[11] * sc[1] * x323 + kf_qss[19] * sc[4] * sc[7] +
    kf_qss[24] * sc[11] * sc[4] * x319 +
    kf_qss[27] * ((sc[7]) * (sc[7])) * exp(-g_RT_qss[0] - x269) +
    sc[1] * sc[7] * x316 + sc[7] * x200 * x329 + 10.0e-13;
  amrex::Real x335 = (x183 * x312 - x217 * x276 - x332 / x162) /
                     ((-x120 * x183 + 1 - x187 * x65 / x162) *
                      (-x120 * x183 + 1 - x187 * x65 / x162));
  const amrex::Real x336 =
    x335 *
    (-kf_qss[31] * x219 + x166 * (-kf_qss[26] + x158) + x181 * x186 +
     x189 * (-kf_qss[26] + x158) + x215 * (-kf_qss[31] * x210 + x203 * x206));
  amrex::Real x337 = x332 / ((x162) * (x162));
  x130 = sc[7] * x127 * x200 * x329 / ((x130) * (x130));
  amrex::Real x341 =
    refC * sc[7] * exp(-1237.9200524069638 * invT - 6.28 * logT + x326);
  amrex::Real x343 =
    -(6400000000000000.0 * refC * sc[7] * x145 * exp(x122 + x326) -
      x130 * (0.56 * x135 * x136 + 4.0 * x136 * x139) -
      2.048e+31 * x153 * x341) /
    x162;
  x84 = 1350000000000.0 * x15 * x281 * x283 * x76 / ((x84) * (x84));
  amrex::Real x346 = x281 * exp(
                              g_RT[11] - g_RT[1] - g_RT_qss[2] -
                              1434.1756704714826 * invT - 5.14 * logT);
  amrex::Real x347 = 2 * kf_qss[4] * sc[9] * x257 * x288 -
                     3.645e+24 * x176 * x346 + 2700000000000.0 * x281 * x283 -
                     x84 * (0.56 * x136 * x169 + 4.0 * x136 * x79);
  amrex::Real x349 = x165 * x312;
  x311 = x311 / ((x115) * (x115));
  amrex::Real x353 = x187 * x276 / (((x162) * (x162)) * x55);
  amrex::Real x354 = x187 * x276 / (x162 * ((x55) * (x55)));
  x33 = sc[11] * sc[1] * x23 * x25 * x36 / ((x33) * (x33));
  amrex::Real x359 =
    sc[11] * sc[1] * x15 * exp(-6572.0471074938814 * invT - 9.64 * logT);
  amrex::Real x361 = sc[11] * sc[1] * x36 * exp(x19);
  amrex::Real x362 = -3.2258e+40 * x198 * x359 -
                     x33 * (0.56 * x136 * x191 + 4.0 * x136 * x28) +
                     2.54e+20 * x361;
  x275 = x275 / ((x51) * (x51));
  x243 = x243 / ((x40) * (x40));
  amrex::Real x368 = x244 * x53 / ((x51) * (x51));
  amrex::Real x369 = -kf_qss[31] * x275 + kf_qss[31] * x368 -
                     kf_qss[6] * sc[9] * x272 / x51 - x203 * x243 * x54 +
                     x54 * (kf_qss[14] * sc[11] * x234 + x362) / x40;
  amrex::Real x370 = (1.0 / ((-x120 * x183 + 1 - x187 * x65 / x162)));
  const amrex::Real x371 =
    x370 * (-x181 * x183 * x311 - x217 * x369 + x337 * (-kf_qss[26] + x158) +
            x343 - x349 * (-kf_qss[26] + x158) + x353 * (-kf_qss[26] + x158) +
            x354 * (-kf_qss[31] * x210 + x203 * x206) +
            x183 * (kf_qss[12] * sc[9] * x303 + x347) / x115);
  amrex::Real x377 =
    -sc[1] * x124 * x145 +
    1.024e+31 * sc[1] * x153 * exp(-1237.9200524069638 * invT - 6.28 * logT) +
    x150 * (0.28 * x135 * x136 + 2.0 * x136 * x139);
  x124 = -x124 * x145 * x15 + x377;
  amrex::Real x380 =
    sc[1] * x176 * exp(-1434.1756704714826 * invT - 5.14 * logT);
  amrex::Real x381 = -kf_qss[4] - sc[1] * x73 * x87 +
                     x173 * (0.28 * x136 * x169 + 2.0 * x136 * x79) +
                     1.8225e+24 * x380;
  x73 = -kf_qss[12] - kf_qss[5] * x95 - x15 * x73 * x87 + x381;
  amrex::Real x386 = x197 * (0.28 * x136 * x191 + 2.0 * x136 * x28) +
                     1.6129e+40 * x198 * x201 - 1.27e+20 * x38;
  amrex::Real x387 = -kf_qss[14] - kf_qss[15] - kf_qss[16] + x386;
  amrex::Real x388 = -kf_qss[16] * x42 / x51 + x206 * x387;
  const amrex::Real x389 =
    x335 * (-kf_qss[5] * x120 * x95 / x162 + x124 * x166 + x124 * x189 +
            x186 * x73 + x215 * x388);
  amrex::Real x390 = refC * sc[7] * x329 -
                     x130 * (0.28 * x135 * x136 + 2.0 * x136 * x139) -
                     1.024e+31 * x153 * x341;
  amrex::Real x396 = kf_qss[4] * sc[9] * x257 * x288 -
                     1.8225e+24 * x176 * x346 + 1350000000000.0 * x281 * x283 -
                     x84 * (0.28 * x136 * x169 + 2.0 * x136 * x79);
  amrex::Real x397 =
    (kf_qss[13] * sc[11] + kf_qss[3] * refCinv * sc[5] * sc[9] * x288 +
     kf_qss[4] * refCinv * sc[9] * x14 * x288 + kf_qss[8] * sc[10] * x294 +
     x396) /
    x115;
  amrex::Real x401 = -1.6129e+40 * x198 * x359 -
                     x33 * (0.28 * x136 * x191 + 2.0 * x136 * x28) +
                     1.27e+20 * x361;
  const amrex::Real x404 =
    (kf_qss[16] * x244 / x51 - x243 * x387 * x54 -
     (kf_qss[18] * sc[11] * x265 + kf_qss[29] * refCinv * sc[4] * sc[9] * x255 +
      kf_qss[31] * sc[7] * x247) /
       x51 +
     x54 * (sc[11] * x23 * x36 + x401) / x40) /
    x55;
  x124 = x370 * (kf_qss[5] * x312 * x95 / x162 + x124 * x337 - x124 * x349 +
                 x124 * x353 - x183 * x311 * x73 + x183 * x397 + x354 * x388 -
                 x187 * x404 / x162 -
                 (kf_qss[17] * sc[11] * x323 + sc[7] * x316 + x390) / x162);
  amrex::Real x407 = -kf_qss[7] - kf_qss[8] + x381;
  amrex::Real x412 =
    -kf_qss[6] * x42 * x53 / ((x51) * (x51)) + x206 * (-kf_qss[10] + x386);
  const amrex::Real x413 = x335 * (-kf_qss[5] * x183 / x115 -
                                   kf_qss[6] * x217 * x63 / ((x51) * (x51)) +
                                   x166 * (-kf_qss[5] + x377) + x186 * x407 +
                                   x189 * (-kf_qss[5] + x377) + x215 * x412);
  amrex::Real x420 = kf_qss[6] * x244 * x53 / ((x51) * (x51)) -
                     kf_qss[6] * x275 - x243 * x54 * (-kf_qss[10] + x386) +
                     x401 * x54 / x40;
  const amrex::Real x421 =
    x370 *
    (-x183 * x311 * x407 - x217 * x420 + x337 * (-kf_qss[5] + x377) -
     x349 * (-kf_qss[5] + x377) + x353 * (-kf_qss[5] + x377) + x354 * x412 -
     x390 / x162 + x183 * (kf_qss[9] * sc[11] + x396) / x115);
  amrex::Real x424 = -kf_qss[29] - kf_qss[30];
  amrex::Real x426 = x206 * (-kf_qss[40] + x386) + x210 * x424;
  const amrex::Real x427 =
    x335 * (-kf_qss[25] * x183 / x115 + x166 * (-kf_qss[25] + x377) +
            x186 * (-kf_qss[39] + x381) + x189 * (-kf_qss[25] + x377) +
            x215 * x426 + x219 * x424);
  amrex::Real x431 = -x243 * x54 * (-kf_qss[40] + x386) + x275 * x424 -
                     x368 * x424 + x401 * x54 / x40;
  const amrex::Real x432 =
    x370 * (-x183 * x311 * (-kf_qss[39] + x381) - x217 * x431 +
            x337 * (-kf_qss[25] + x377) - x349 * (-kf_qss[25] + x377) +
            x353 * (-kf_qss[25] + x377) + x354 * x426 - x390 / x162 +
            x183 * (kf_qss[11] * sc[11] + x396) / x115);
  amrex::Real x434 =
    -kf_qss[21] - kf_qss[9] * exp(-g_RT[2] + g_RT[4] - x68) - x113 + x381;
  amrex::Real x436 = -kf_qss[18] * x210 + x206 * (-kf_qss[23] + x386);
  const amrex::Real x437 = x335 * (-kf_qss[18] * x219 - x113 * x120 / x162 +
                                   x166 * (-kf_qss[17] + x377) + x186 * x434 +
                                   x189 * (-kf_qss[17] + x377) + x215 * x436);
  amrex::Real x445 =
    -kf_qss[18] * x275 + kf_qss[18] * x368 - x243 * x54 * (-kf_qss[23] + x386) -
    (kf_qss[20] * sc[7] + kf_qss[29] * sc[9] * x255 * x257) / x51 +
    x54 * (kf_qss[10] * sc[11] * x237 + kf_qss[15] * sc[7] * x230 + x401) / x40;
  x113 =
    x370 *
    (x113 * x312 / x162 - x183 * x311 * x434 - x217 * x445 +
     x337 * (-kf_qss[17] + x377) - x349 * (-kf_qss[17] + x377) +
     x353 * (-kf_qss[17] + x377) + x354 * x436 -
     (kf_qss[19] * sc[7] + kf_qss[24] * sc[11] * x319 + x390) / x162 +
     x183 * (kf_qss[22] * sc[11] + kf_qss[7] * sc[9] * x290 + x396) / x115);
  amrex::Real x451 = -kf_qss[22] * exp(-x45 - x68) - kf_qss[3] -
                     8100000000000.0 * sc[1] * x87 * exp(x71) +
                     x173 * (1.68 * x136 * x169 + 12.0 * x136 * x79) +
                     1.0935e+25 * x380;
  amrex::Real x456 = -kf_qss[19] * exp(-g_RT[7] + g_RT_qss[0] - x45) -
                     kf_qss[32] * x58 - 1.92e+16 * sc[1] * x145 * exp(x122) +
                     x150 * (1.68 * x135 * x136 + 12.0 * x136 * x139) +
                     6.144e+31 * x157;
  amrex::Real x461 = -7.62e+20 * refC * x36 * exp(x18 + x19) +
                     x197 * (1.68 * x136 * x191 + 12.0 * x136 * x28) +
                     9.6774e+40 * x198 * x201;
  amrex::Real x462 = -kf_qss[16] * x3 - kf_qss[20] * x47 - kf_qss[32];
  amrex::Real x463 = -kf_qss[16] * x3 * x54 / x40 + x206 * x461 + x210 * x462;
  const amrex::Real x464 =
    x335 *
    (-kf_qss[32] * x217 * x58 / x51 - kf_qss[32] * x65 / x162 + x166 * x456 +
     x186 * x451 + x189 * x456 + x215 * x463 + x219 * x462);
  amrex::Real x466 =
    (kf_qss[21] * sc[9] * x298 + kf_qss[3] * sc[9] * x257 * x288 -
     1.0935e+25 * x176 * x346 + 8100000000000.0 * x281 * x283 -
     x84 * (1.68 * x136 * x169 + 12.0 * x136 * x79)) /
    x115;
  amrex::Real x471 =
    (kf_qss[23] * sc[11] * x225 - 9.6774e+40 * x198 * x359 -
     x33 * (1.68 * x136 * x191 + 12.0 * x136 * x28) + 7.62e+20 * x361) /
    x40;
  amrex::Real x473 = -kf_qss[30] * sc[9] * x252 / x51 - x243 * x461 * x54 +
                     x275 * x462 - x368 * x462 + x471 * x54;
  x456 = x370 *
         (-kf_qss[32] * x276 / (x162 * x55) - x183 * x311 * x451 + x183 * x466 -
          x217 * x473 + x337 * x456 - x349 * x456 + x353 * x456 + x354 * x463 -
          (1.92e+16 * refC * sc[7] * x145 * exp(x122 + x326) -
           x130 * (1.68 * x135 * x136 + 12.0 * x136 * x139) -
           6.144e+31 * x153 * x341) /
            x162);
  amrex::Real x476 = -kf_qss[11] * exp(-x103 - x68) + x381;
  x53 =
    x187 * x205 * x386 * x53 * x63 / (x162 * ((x51) * (x51)) * ((x55) * (x55)));
  const amrex::Real x478 = x335 * (x166 * (-kf_qss[24] + x377) + x186 * x476 +
                                   x189 * (-kf_qss[24] + x377) + x53);
  amrex::Real x485 = -x243 * x386 * x54;
  const amrex::Real x486 = (x485 + x54 * (sc[11] * x223 + x401) / x40) / x55;
  const amrex::Real x487 =
    x370 *
    (-x183 * x311 * x476 + x206 * x354 * x386 + x337 * (-kf_qss[24] + x377) -
     x349 * (-kf_qss[24] + x377) + x353 * (-kf_qss[24] + x377) -
     x187 * x486 / x162 - x390 / x162 + x183 * (sc[9] * x279 + x396) / x115);
  const amrex::Real x490 =
    x335 * (x166 * x377 + x186 * (-kf_qss[37] + x381) + x189 * x377 + x53);
  const amrex::Real x495 =
    (x485 -
     (kf_qss[20] * sc[4] + kf_qss[31] * sc[1] * x247 +
      2.0 * kf_qss[33] * ((sc[7])) * exp(-g_RT_qss[1] - x269)) /
       x51 +
     x54 * (kf_qss[15] * sc[4] * x230 + x401) / x40) /
    x55;
  x316 = x370 * (-x183 * x311 * (-kf_qss[37] + x381) + x206 * x354 * x386 +
                 x337 * x377 - x349 * x377 + x353 * x377 - x187 * x495 / x162 -
                 (kf_qss[19] * sc[4] +
                  2.0 * kf_qss[27] * ((sc[7])) * exp(-g_RT_qss[0] - x269) +
                  sc[1] * x316 + x200 * x329 + x390) /
                   x162 +
                 x183 * (kf_qss[38] * sc[11] + x396) / x115);
  x329 = -kf_qss[38] * exp(-x66 - x68) + x180;
  const amrex::Real x501 =
    x335 *
    (-kf_qss[33] * x219 + x166 * (-kf_qss[27] + x158) + x186 * x329 +
     x189 * (-kf_qss[27] + x158) + x215 * (-kf_qss[33] * x210 + x203 * x206));
  amrex::Real x505 = -x203 * x243 * x54 + x362 * x54 / x40;
  const amrex::Real x507 =
    x370 *
    (-x183 * x311 * x329 -
     x217 * (-kf_qss[33] * x275 + kf_qss[33] * x368 + x505) +
     x337 * (-kf_qss[27] + x158) + x343 - x349 * (-kf_qss[27] + x158) +
     x353 * (-kf_qss[27] + x158) + x354 * (-kf_qss[33] * x210 + x203 * x206) +
     x183 * (kf_qss[37] * sc[9] * x307 + x347) / x115);
  x150 = -kf_qss[34] * x58 - 4800000000000000.0 * sc[1] * x145 * exp(x122) +
         x150 * (0.42 * x135 * x136 + 3.0 * x136 * x139) + 1.536e+31 * x157;
  x87 = -1.5 * kf_qss[4] - 2025000000000.0 * sc[1] * x87 * exp(x71) +
        x173 * (0.42 * x136 * x169 + 3.0 * x136 * x79) + 2.73375e+24 * x380;
  x38 = x197 * (0.42 * x136 * x191 + 3.0 * x136 * x28) +
        2.41935e+40 * x198 * x201 - 1.905e+20 * x38;
  x157 = x335 * (-kf_qss[34] * x217 * x58 / x51 - kf_qss[34] * x219 -
                 kf_qss[34] * x65 / x162 + x150 * x166 + x150 * x189 +
                 x186 * x87 + x215 * (-kf_qss[34] * x210 + x206 * x38));
  x169 =
    (kf_qss[12] * sc[0] * x303 + kf_qss[21] * sc[5] * x298 +
     kf_qss[37] * sc[8] * x307 + kf_qss[3] * sc[5] * x257 * x288 +
     1.5 * kf_qss[4] * sc[9] * x257 * x288 + kf_qss[4] * x14 * x257 * x288 +
     kf_qss[7] * sc[4] * x290 + sc[6] * x279 - 2.73375e+24 * x176 * x346 +
     2025000000000.0 * x281 * x283 -
     x84 * (0.42 * x136 * x169 + 3.0 * x136 * x79)) /
    x115;
  x79 = (-2.41935e+40 * x198 * x359 -
         x33 * (0.42 * x136 * x191 + 3.0 * x136 * x28) + 1.905e+20 * x361) /
        x40;
  x173 = -kf_qss[34] * x275 + kf_qss[34] * x368 - x243 * x38 * x54 + x54 * x79 -
         (kf_qss[29] * sc[4] * x255 * x257 + kf_qss[30] * sc[5] * x252 +
          kf_qss[36] * sc[11] * x260 + kf_qss[6] * sc[0] * x272) /
           x51;
  x122 = x370 * (-kf_qss[34] * x276 / (x162 * x55) + x150 * x337 - x150 * x349 +
                 x150 * x353 + x169 * x183 - x173 * x217 - x183 * x311 * x87 +
                 x354 * (-kf_qss[34] * x210 + x206 * x38) -
                 (4800000000000000.0 * refC * sc[7] * x145 * exp(x122 + x326) -
                  x130 * (0.42 * x135 * x136 + 3.0 * x136 * x139) -
                  1.536e+31 * x153 * x341) /
                   x162);
  x135 = -kf_qss[35] * x58 + x158;
  x139 = -kf_qss[35] - kf_qss[36];
  x145 =
    x335 * (-kf_qss[35] * x217 * x58 / x51 - kf_qss[35] * x65 / x162 +
            x120 * x135 * x165 + x135 * x187 * x65 / ((x162) * (x162)) +
            x139 * x219 + x180 * x186 + x215 * (x139 * x210 + x203 * x206));
  x153 =
    x370 * (-kf_qss[35] * x276 / (x162 * x55) - x135 * x165 * x312 +
            x135 * x337 + x135 * x187 * x276 / (((x162) * (x162)) * x55) -
            x180 * x183 * x311 - x217 * (x139 * x275 - x139 * x368 + x505) +
            x343 + x354 * (x139 * x210 + x203 * x206) +
            x183 * (kf_qss[8] * sc[1] * x294 + x347) / x115);
  x158 = x335 * (x166 * x377 + x186 * x381 + x189 * x377 + x53);
  x165 = (kf_qss[11] * sc[3] + kf_qss[13] * sc[1] + kf_qss[22] * sc[4] +
          kf_qss[38] * sc[7] + kf_qss[9] * sc[2] +
          1350000000000.0 * x200 * x283 + x396) /
         x115;
  x176 = (kf_qss[10] * sc[4] * x237 + kf_qss[14] * sc[0] * x234 +
          kf_qss[23] * sc[5] * x225 + sc[1] * x23 * x36 + sc[6] * x223 + x401) /
         x40;
  x191 = (x176 * x54 + x485 -
          (kf_qss[18] * sc[1] * x265 + kf_qss[36] * sc[9] * x260) / x51) /
         x55;
  x187 =
    x370 *
    (x165 * x183 - x183 * x311 * x381 + x206 * x354 * x386 + x337 * x377 -
     x349 * x377 + x353 * x377 - x187 * x191 / x162 -
     (kf_qss[17] * sc[1] * x323 + kf_qss[24] * sc[4] * x319 + x390) / x162);
  x28 = -kf_qss[28] * x58 + x377;
  x166 = x335 * (-kf_qss[28] * x217 * x58 / x51 - kf_qss[28] * x219 -
                 kf_qss[28] * x65 / x162 + x166 * x28 + x186 * x381 +
                 x189 * x28 + x215 * (-kf_qss[28] * x210 + x206 * x386));
  x186 =
    x370 *
    (-kf_qss[28] * x276 / (x162 * x55) - x183 * x311 * x381 -
     x217 * (-kf_qss[28] * x275 + kf_qss[28] * x368 + x485 + x401 * x54 / x40) +
     x28 * x337 - x28 * x349 + x28 * x353 +
     x354 * (-kf_qss[28] * x210 + x206 * x386) - x390 / x162 +
     x183 * x396 / x115);
  x189 = sc_qss[0] * x63 / ((x51) * (x51));
  x197 = (-kf_qss[31] * x189 + x369) / x55;
  x198 = (-sc_qss[0] * x63 / x51 + x276) / ((x55) * (x55));
  x201 = x198 * (-kf_qss[31] * x210 + x203 * x206);
  x215 = x198 * x388;
  x219 = (-kf_qss[6] * sc_qss[0] * x63 / ((x51) * (x51)) + x420) / x55;
  x283 = x198 * x412;
  x288 = (x189 * x424 + x431) / x55;
  x335 = x198 * x426;
  x337 = (-kf_qss[18] * x189 + x445) / x55;
  x130 = x198 * x436;
  x341 = (-kf_qss[32] * sc_qss[0] * x58 / x51 + x189 * x462 + x473) / x55;
  x343 = x198 * x463;
  x84 = x198 * x206 * x386;
  x346 =
    (-kf_qss[33] * x189 - kf_qss[33] * x275 + kf_qss[33] * x368 + x505) / x55;
  x349 = x198 * (-kf_qss[33] * x210 + x203 * x206);
  x353 = (-kf_qss[34] * sc_qss[0] * x58 / x51 - kf_qss[34] * x189 + x173) / x55;
  x354 = x198 * (-kf_qss[34] * x210 + x206 * x38);
  x33 = (-kf_qss[35] * sc_qss[0] * x58 / x51 + x139 * x189 + x139 * x275 -
         x139 * x368 + x505) /
        x55;
  x359 = x198 * (x139 * x210 + x203 * x206);
  x54 = (-kf_qss[28] * sc_qss[0] * x58 / x51 - kf_qss[28] * x189 -
         kf_qss[28] * x275 + kf_qss[28] * x368 + x485 + x401 * x54 / x40) /
        x55;
  x58 = x198 * (-kf_qss[28] * x210 + x206 * x386);
  x206 = sc_qss[0] * (kf_qss[25] * sc[3] + kf_qss[5] * sc[2] + 10.0e-13) /
         ((x115) * (x115));
  x181 = x181 * x206 + x181 * x311 - (kf_qss[12] * sc[9] * x303 + x347) / x115;
  x210 = x206 * x73 + x311 * x73 - x397;
  x361 = -kf_qss[5] * sc_qss[0] / x115 + x206 * x407 + x311 * x407 -
         (kf_qss[9] * sc[11] + x396) / x115;
  x275 = -kf_qss[25] * sc_qss[0] / x115 + x206 * (-kf_qss[39] + x381) +
         x311 * (-kf_qss[39] + x381) - (kf_qss[11] * sc[11] + x396) / x115;
  x368 = x206 * x434 + x311 * x434 -
         (kf_qss[22] * sc[11] + kf_qss[7] * sc[9] * x290 + x396) / x115;
  x369 = x206 * x451 + x311 * x451 - x466;
  x279 = x206 * x476 + x311 * x476 - (sc[9] * x279 + x396) / x115;
  x377 = x206 * (-kf_qss[37] + x381) + x311 * (-kf_qss[37] + x381) -
         (kf_qss[38] * sc[11] + x396) / x115;
  x380 = x206 * x329 + x311 * x329 - (kf_qss[37] * sc[9] * x307 + x347) / x115;
  x73 = -x169 + x206 * x87 + x311 * x87;
  x180 = x180 * x206 + x180 * x311 - (kf_qss[8] * sc[1] * x294 + x347) / x115;
  x347 = -x165 + x206 * x381 + x311 * x381;
  x115 = x206 * x381 + x311 * x381 - x396 / x115;
  x311 = sc_qss[1] * x203 * x205 + x203 * x243 -
         (kf_qss[14] * sc[11] * x234 + x362) / x40;
  x23 =
    sc_qss[1] * x205 * x387 + x243 * x387 - (sc[11] * x23 * x36 + x401) / x40;
  x36 = sc_qss[1] * x205 * (-kf_qss[10] + x386) + x243 * (-kf_qss[10] + x386) -
        x401 / x40;
  x381 = sc_qss[1] * x205 * (-kf_qss[40] + x386) + x243 * (-kf_qss[40] + x386) -
         x401 / x40;
  x387 = sc_qss[1] * x205 * (-kf_qss[23] + x386) + x243 * (-kf_qss[23] + x386) -
         (kf_qss[10] * sc[11] * x237 + kf_qss[15] * sc[7] * x230 + x401) / x40;
  x388 = -kf_qss[16] * sc_qss[1] * x3 / x40 + sc_qss[1] * x205 * x461 +
         x243 * x461 - x471;
  x386 = sc_qss[1] * x205 * x386 + x243 * x386;
  x223 = x386 - (sc[11] * x223 + x401) / x40;
  x390 = x386 - (kf_qss[15] * sc[4] * x230 + x401) / x40;
  x203 = sc_qss[1] * x203 * x205 + x203 * x243 - x362 / x40;
  x205 = sc_qss[1] * x205 * x38 + x243 * x38 - x79;
  x362 = -x176 + x386;
  x40 = x386 - x401 / x40;
  x107 = 23000.0 * exp(-1648.0439722084579 * invT + 1.05 * logT - x107);
  x243 = sc[0] * x107;
  x396 = 130.8370787096791 * invT + 0.48 * logT;
  x71 = 1238532.1100917431 * x15 * exp(-x396 + x71);
  x397 = -0.2909773028751787 * x76 + 0.43429448190325176 * log(x71) - 0.4;
  x401 = -0.14 * x397 - 0.55155399201712974 * x76 + 0.75;
  x407 = ((x397) * (x397)) / ((x401) * (x401)) + 1.0;
  x412 = exp(M_LN10 * (0.43429448190325176 * x76 / x407)) *
         exp(-586.25075652606222 * invT - 2.09 * logT - x396) / (x71 + 1.0);
  x420 = 1350000000000.0 * sc[1] * x15 * x412;
  x424 = 80000000.0 * sc[1] * x95;
  x426 = 6000000.0 * sc[5] * x3;
  x431 = exp(-8554.7320694790178 * invT - logT);
  x434 = 2244000000000.0 * sc[5] * x431;
  x436 = 187000000000.0 * x14 * x431;
  x445 = -3286.0235537469412 * invT - 4.82 * logT;
  x19 = 235185185185185.2 * x15 *
        exp(1811.5903205955569 * invT - 0.454 * logT + x19);
  x451 = -0.2909773028751787 * x25 + 0.43429448190325176 * log(x19) - 0.4;
  x461 = -0.55155399201712974 * x25 - 0.14 * x451 + 0.75;
  x462 = ((x451) * (x451)) / ((x461) * (x461)) + 1.0;
  x463 = exp(M_LN10 * (0.43429448190325176 * x25 / x462)) / (x19 + 1.0);
  x466 = 1.27e+20 * x15 * x463;
  x471 = refC * x466 * exp(x18 + x445);
  x473 = 39000000.0 * exp(-g_RT[2] + g_RT[4] - 1781.3971485856309 * invT - x68);
  x476 = sc[4] * x473;
  x53 = 100000000.0 * exp(-20128.78133995063 * invT - x103 - x68);
  x485 = sc[6] * x53;
  x329 = 13200000.0 * exp(
                        -g_RT[3] + g_RT[4] - g_RT_qss[0] + g_RT_qss[2] -
                        754.82930024814868 * invT);
  x505 = sc[4] * x329;
  x150 = 7600000.0 * sc[3] * exp(-201.28781339950632 * invT);
  x87 = 18000000.0 * sc[3] * exp(-452.89758014888923 * invT);
  x38 = 25010000.0 * sc[5] * x47;
  x169 = 3430.0 * exp(224.93913147394832 * invT + 1.18 * logT - x45 - x68);
  x79 = sc[5] * x169;
  x173 = 32000000.0 * sc[8] * exp(286.83513409429651 * invT);
  x68 = 0.00332 * exp(-2948.8664663027675 * invT + 2.81 * logT - x66 - x68);
  x135 = sc[8] * x68;
  x139 = 16000000.0 * sc[8] * exp(286.83513409429651 * invT);
  x165 = 28000000.0 *
         exp(g_RT[0] - g_RT[1] + g_RT[3] - g_RT[6] - 537.43846177668183 * invT);
  x176 = 0.05 * exp(-3165.2508657072367 * invT + 2.67 * logT);
  x28 = 216.0 * sc[4] * exp(-1726.0429999007667 * invT + 1.51 * logT);
  x189 = 0.5 * exp(-3638.2772271960766 * invT + 2.0 * logT);
  x198 = sc[0] * x189;
  x206 = g_RT[0] - 2.0 * g_RT[1];
  x386 = exp(-logT + x206);
  const amrex::Real x772 = refC * sc[0];
  const amrex::Real x776 = sc_qss[0] * x120;
  const amrex::Real x777 = -x312 - x776;
  const amrex::Real x781 = 660.0 * exp(
                                     g_RT[0] - g_RT[1] + g_RT[7] - g_RT[8] -
                                     5454.8997431266216 * invT + 1.62 * logT);
  x51 = (-sc_qss[0] * x63 / x51 + x276) / x55;
  x55 = x370 * (x183 * x312 - x217 * x276 - x332 / x162);
  x63 = -42446.567650620898 * invT - 3.42 * logT;
  x162 =
    117906976744186.05 * x15 * exp(-2390.2927841191413 * invT - 4.92 * logT);
  x183 = log(
    exp(-10300.0 * invT) + 0.068 * exp(-0.005076142131979695 * T) +
    0.932 * exp(-0.00064935064935064935 * T));
  x217 = -0.2909773028751787 * x183 + 0.43429448190325176 * log(x162) - 0.4;
  x276 = -0.55155399201712974 * x183 - 0.14 * x217 + 0.75;
  x332 = exp(
    M_LN10 * (0.43429448190325176 * x183 /
              (((x217) * (x217)) / ((x276) * (x276)) + 1.0)));
  x370 = x332 * exp(-g_RT[0] + g_RT[11] - g_RT[9] + x63) / (x162 + 1.0);
  const amrex::Real x815 = x281 * x370;
  const amrex::Real x817 = x332 / ((x162 + 1.0) * (x162 + 1.0));
  const amrex::Real x820 =
    sc[0] * sc[9] * x15 * exp(-44836.86043474004 * invT - 8.34 * logT);
  amrex::Real x825 = ((x217) * (x217)) / ((x276) * (x276) * (x276));
  amrex::Real x826 = 4.0 * x136 * x217 / ((x276) * (x276)) + 0.56 * x136 * x825;
  x183 = 5070000000000000.0 * x15 * x183 /
         ((((x217) * (x217)) / ((x276) * (x276)) + 1.0) *
          (((x217) * (x217)) / ((x276) * (x276)) + 1.0));
  const amrex::Real x832 = sc[0] * sc[9] * x332 * exp(x63) / (x162 + 1.0);
  const amrex::Real x837 =
    x15 * x281 *
    exp(-g_RT[0] + g_RT[11] - g_RT[9] - 44836.86043474004 * invT - 8.34 * logT);
  const amrex::Real x840 =
    -x183 * x815 * x826 + x183 * x826 * x832 + 1.014e+16 * x815 +
    1.1955767441860465e+30 * x817 * x820 -
    1.1955767441860465e+30 * x817 * x837 - 1.014e+16 * x832;
  x63 = 5070000000000000.0 * x15 * x332 * exp(x63) / (x162 + 1.0);
  x162 = 73400000.0 * sc[1] * x181 + 15000000.0 * sc[2] * x197 -
         15000000.0 * sc[2] * x201 - 15000000.0 * sc[9] * x272 -
         73400000.0 * sc[9] * x303 - sc[9] * x63;
  x332 = 28000000.0 * exp(-537.43846177668183 * invT);
  const amrex::Real x855 = 0.05 * exp(
                                    -g_RT[0] + g_RT[1] - g_RT[2] + g_RT[4] -
                                    3165.2508657072367 * invT + 2.67 * logT);
  const amrex::Real x857 =
    216.0 *
    exp(-g_RT[0] + g_RT[1] - 1726.0429999007667 * invT + 1.51 * logT - x45);
  const amrex::Real x862 = exp(-logT);
  const amrex::Real x866 =
    660.0 * sc[8] * exp(-5454.8997431266216 * invT + 1.62 * logT);
  const amrex::Real x874 = 0.5 * exp(
                                   -g_RT[0] + g_RT[1] + g_RT[7] - g_RT_qss[0] -
                                   3638.2772271960766 * invT + 2.0 * logT);
  const amrex::Real x876 =
    23000.0 * exp(-1648.0439722084579 * invT + 1.05 * logT);
  const amrex::Real x878 = exp(-2.0 * logT);
  amrex::Real x888 = 2.0 * x136 * x217 / ((x276) * (x276)) + 0.28 * x136 * x825;
  const amrex::Real x892 =
    -x183 * x815 * x888 + x183 * x832 * x888 + 5070000000000000.0 * x815 +
    5.9778837209302323e+29 * x817 * x820 -
    5.9778837209302323e+29 * x817 * x837 - 5070000000000000.0 * x832;
  const amrex::Real x893 =
    1000000.0 * ((sc[1]) * (sc[1])) * x862 - 1000000.0 * x386 * x772 + x892;
  const amrex::Real x899 =
    73400000.0 * sc[1] * x210 - 15000000.0 * sc[2] * x215 +
    15000000.0 * sc[2] * x404 - 73400000.0 * x312 - 73400000.0 * x776;
  const amrex::Real x900 = sc_qss[1] * x42;
  const amrex::Real x931 =
    216.0 * sc[0] * exp(-1726.0429999007667 * invT + 1.51 * logT);
  const amrex::Real x955 =
    12.0 * x136 * x217 / ((x276) * (x276)) + 1.68 * x136 * x825;
  const amrex::Real x959 =
    73400000.0 * sc[1] * x369 + 15000000.0 * sc[2] * x341 -
    15000000.0 * sc[2] * x343 - x183 * x815 * x955 + x183 * x832 * x955 +
    3.042e+16 * x815 + 3.5867302325581395e+30 * x817 * x820 -
    3.5867302325581395e+30 * x817 * x837 - 3.042e+16 * x832;
  const amrex::Real x969 =
    70000000.0 * sc[0] * x84 - 15000000.0 * sc[2] * x84 + x893;
  const amrex::Real x989 =
    660.0 * sc[1] * exp(-5454.8997431266216 * invT + 1.62 * logT);
  x217 = 3.0 * x136 * x217 / ((x276) * (x276)) + 0.42 * x136 * x825;
  x276 = -15000000.0 * sc[0] * x272 - 73400000.0 * sc[0] * x303 - sc[0] * x63 +
         73400000.0 * sc[1] * x73 + 15000000.0 * sc[2] * x353 -
         15000000.0 * sc[2] * x354 - x183 * x217 * x815 + x183 * x217 * x832 +
         7605000000000000.0 * x815 + 8.9668255813953487e+29 * x817 * x820 -
         8.9668255813953487e+29 * x817 * x837 - 7605000000000000.0 * x832;
  x825 =
    127999.99999999999 * x15 * exp(-618.9600262034819 * invT - 2.34 * logT);
  amrex::Real x1061 =
    -0.2909773028751787 * x127 + 0.43429448190325176 * log(x825) - 0.4;
  amrex::Real x1065 = ((x1061) * (x1061)) /
                        ((-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75) *
                         (-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75)) +
                      1.0;
  amrex::Real x1068 =
    exp(M_LN10 * (0.43429448190325176 * x127 / x1065)) / (x825 + 1.0);
  const amrex::Real x1069 =
    3199999999999999.5 * x1068 * exp(-618.9600262034819 * invT - 3.14 * logT);
  const amrex::Real x1070 = sc[1] * x1069 * x15;
  const amrex::Real x1074 = sc[1] * sc[3];
  const amrex::Real x1076 = exp(-0.86 * logT);
  const amrex::Real x1082 = refC * sc[6] * exp(-g_RT[1] - 0.86 * logT - x103);
  const amrex::Real x1084 = -2800000.0 * x1074 * x1076 + 2800000.0 * x1082;
  const amrex::Real x1088 = sc[1] * sc[4] * x878;
  const amrex::Real x1090 = exp(-g_RT[1] - g_RT[4] + g_RT[5] - 2.0 * logT);
  const amrex::Real x1091 = refC * sc[5] * x1090;
  const amrex::Real x1093 = sc[2] * x176 + 28000000.0 * sc[3] * x197 -
                            28000000.0 * sc[3] * x201 - 16060000000.0 * x1088 +
                            16060000000.0 * x1091;
  amrex::Real x1097 =
    195039370078.74014 * x15 * exp(-1035.1225804069613 * invT - 4.13 * logT);
  amrex::Real x1098 = log(
    exp(-6964.0 * invT) + 0.217 * exp(-0.013513513513513514 * T) +
    0.783 * exp(-0.00034002040122407346 * T));
  amrex::Real x1100 =
    -0.2909773028751787 * x1098 + 0.43429448190325176 * log(x1097) - 0.4;
  amrex::Real x1102 = -0.55155399201712974 * x1098 - 0.14 * x1100 + 0.75;
  const amrex::Real x1107 =
    exp(
      M_LN10 * (0.43429448190325176 * x1098 /
                (((x1100) * (x1100)) / ((x1102) * (x1102)) + 1.0))) /
    ((x1097 + 1.0) * (x1097 + 1.0));
  const amrex::Real x1111 =
    sc[8] * x200 * exp(-g_RT[1] - 2262.97824214395 * invT - 8.89 * logT - x66);
  const amrex::Real x1113 = -1227.8556617369886 * invT - 4.76 * logT;
  const amrex::Real x1114 = exp(-g_RT[1] + x1113 - x66);
  x1097 = exp(
            M_LN10 * (0.43429448190325176 * x1098 /
                      (((x1100) * (x1100)) / ((x1102) * (x1102)) + 1.0))) /
          (x1097 + 1.0);
  const amrex::Real x1119 = 2.477e+21 * sc[8] * x1097 * x1114 * x200;
  amrex::Real x1122 = ((x1100) * (x1100)) / ((x1102) * (x1102) * (x1102));
  x1098 = x1098 / ((((x1100) * (x1100)) / ((x1102) * (x1102)) + 1.0) *
                   (((x1100) * (x1100)) / ((x1102) * (x1102)) + 1.0));
  amrex::Real x1125 =
    x1098 * (4.0 * x1100 * x136 / ((x1102) * (x1102)) + 0.56 * x1122 * x136);
  const amrex::Real x1127 =
    sc[1] * sc[7] * x15 * exp(-2262.97824214395 * invT - 8.89 * logT);
  const amrex::Real x1131 = sc[1] * sc[7] * exp(x1113);
  const amrex::Real x1135 = refC * sc[8] * x1114;
  const amrex::Real x1138 = 2.477e+21 * x1097 * x1131 * x15;
  amrex::Real x1140 = -4.954e+21 * x1097 * x1131 + 4.954e+21 * x1097 * x1135 -
                      9.6622503937007858e+32 * x1107 * x1111 +
                      9.6622503937007858e+32 * x1107 * x1127 - x1119 * x1125 +
                      x1125 * x1138;
  const amrex::Real x1141 = 70000000.0 * sc[0] * x197 -
                            70000000.0 * sc[0] * x201 + x1140 + x189 * x55 -
                            x198 * x336 + x198 * x371 + 70000000.0 * x51;
  amrex::Real x1150 = x136 * x451 / ((x461) * (x461));
  amrex::Real x1152 = x136 * ((x451) * (x451)) / ((x461) * (x461) * (x461));
  const amrex::Real x1155 = -x244 - x900;
  amrex::Real x1157 = refC * x1155 * exp(x18 + x445);
  amrex::Real x1161 = sc[11] * exp(x445);
  x19 = exp(M_LN10 * (0.43429448190325176 * x25 / x462)) /
        ((x19 + 1.0) * (x19 + 1.0));
  amrex::Real x1166 =
    x1155 * x200 * exp(-4760.456786898324 * invT - 10.094 * logT + x18);
  amrex::Real x1169 =
    sc[11] * sc[1] * x15 * exp(-4760.456786898324 * invT - 10.094 * logT);
  amrex::Real x1171 =
    sc[1] * x1161 * x25 * x466 * (4.0 * x1150 + 0.56 * x1152) /
      ((x462) * (x462)) -
    2.54e+20 * sc[1] * x1161 * x463 -
    x1157 * x25 * x466 * (4.0 * x1150 + 0.56 * x1152) / ((x462) * (x462)) +
    2.54e+20 * x1157 * x463 - 5.973703703703704e+34 * x1166 * x19 +
    5.973703703703704e+34 * x1169 * x19;
  const amrex::Real x1172 =
    30000000.0 * sc[4] * x197 - 30000000.0 * sc[4] * x201 -
    20000000.0 * sc[4] * x336 + 20000000.0 * sc[4] * x371 + x107 * x777 +
    x1171 + x181 * x243 + x311 * x471;
  const amrex::Real x1179 =
    0.56 * x136 * ((x397) * (x397)) / ((x401) * (x401) * (x401)) +
    4.0 * x136 * x397 / ((x401) * (x401));
  const amrex::Real x1181 = sc[1] * x412 * x777;
  const amrex::Real x1184 =
    1350000000000.0 * x1181 * x15 * x76 / ((x407) * (x407));
  const amrex::Real x1186 = exp(M_LN10 * (0.43429448190325176 * x76 / x407)) /
                            ((x71 + 1.0) * (x71 + 1.0));
  const amrex::Real x1188 =
    x15 * x281 *
    exp(
      g_RT[11] - g_RT[1] - g_RT_qss[2] - 1303.3385917618034 * invT -
      4.66 * logT - 2 * x396);
  x825 = exp(M_LN10 * (0.43429448190325176 * x127 / x1065)) /
         ((x825 + 1.0) * (x825 + 1.0));
  const amrex::Real x1193 =
    sc[1] * x15 * x55 * exp(-1237.9200524069638 * invT - 5.48 * logT);
  const amrex::Real x1197 =
    ((x1061) * (x1061)) * x136 /
    ((-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75) *
     (-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75) *
     (-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75));
  x1061 = x1061 * x136 /
          ((-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75) *
           (-0.14 * x1061 - 0.55155399201712974 * x127 + 0.75));
  const amrex::Real x1203 =
    sc[1] * x1069 * x127 * x15 * x55 / ((x1065) * (x1065));
  const amrex::Real x1206 =
    sc[1] * x1068 * x55 * exp(-618.9600262034819 * invT - 3.14 * logT);
  const amrex::Real x1208 =
    sc[1] * x15 * x777 *
    exp(-1303.3385917618034 * invT - 4.66 * logT - 2 * x396);
  x396 = exp(M_LN10 * (0.43429448190325176 * x76 / x407)) *
         exp(
           g_RT[11] - g_RT[1] - g_RT_qss[2] - 586.25075652606222 * invT -
           2.09 * logT - x396) /
         (x71 + 1.0);
  x76 = 1350000000000.0 * x15 * x281 * x396 * x76 / ((x407) * (x407));
  x71 = sc[7] * x200 * exp(-1237.9200524069638 * invT - 5.48 * logT + x326);
  x407 = 3199999999999999.5 * x1068 * x200 *
         exp(-618.9600262034819 * invT - 3.14 * logT + x326);
  const amrex::Real x1224 = sc[7] * x127 * x407 / ((x1065) * (x1065));
  x326 =
    refC * sc[7] * x1068 * exp(-618.9600262034819 * invT - 3.14 * logT + x326);
  x1068 = refC * exp(-g_RT[1] - g_RT[2] + g_RT[4] - logT);
  const amrex::Real x1230 = sc[4] * x1068;
  const amrex::Real x1233 = sc[1] * sc[2] * x862;
  amrex::Real x1236 = exp(g_RT[1] - 8554.7320694790178 * invT - logT - x277);
  const amrex::Real x1239 =
    -374000000000.0 * sc[9] * x1236 * x257 + 374000000000.0 * x431 * x777;
  const amrex::Real x1240 =
    x1179 * x1184 - x1179 * x76 - 2700000000000.0 * x1181 -
    3.3440366972477061e+18 * x1186 * x1188 +
    3.3440366972477061e+18 * x1186 * x1208 + 8.192e+20 * x1193 * x825 +
    x1203 * (4.0 * x1061 + 0.56 * x1197) - 6399999999999999.0 * x1206 -
    x1224 * (4.0 * x1061 + 0.56 * x1197) + 1000000.0 * x1230 -
    1000000.0 * x1233 + x1239 + 2700000000000.0 * x281 * x396 +
    6399999999999999.0 * x326 - 8.192e+20 * x71 * x825;
  const amrex::Real x1246 = 28000000.0 * refCinv * sc[4] * sc[9] * x255;
  const amrex::Real x1263 = 47.6 * exp(
                                     g_RT[10] + g_RT[1] - g_RT[4] - g_RT[9] -
                                     35.225367344913607 * invT + 1.228 * logT);
  const amrex::Real x1271 = 3970000.0 * exp(-337.66030697767184 * invT);
  const amrex::Real x1273 =
    -sc[6] * x1271 - sc[6] * x332 -
    134000000.0 * sc[6] * exp(-319.5444037717163 * invT);
  const amrex::Real x1275 = 83000000.0 * exp(-7252.9031363177119 * invT);
  const amrex::Real x1277 = sc[0] + 1.5 * sc[10] + sc[11] + sc[1] + sc[2] +
                            sc[4] + sc[6] + sc[7] + sc[8] + 0.75 * sc[9];
  const amrex::Real x1281 = exp(-1.72 * logT);
  const amrex::Real x1287 = 9380000.0 * exp(-0.76 * logT);
  const amrex::Real x1290 = -375000000.0 * sc[12] * sc[3] * x1281 -
                            300000000.0 * ((sc[3]) * (sc[3])) * x1281 -
                            sc[3] * sc[5] * x1287 -
                            2800000.0 * sc[3] * x1076 * x1277 - sc[3] * x1275;
  const amrex::Real x1293 = -2244000000000.0 * refCinv * sc[5] * sc[9] * x1236 -
                            187000000000.0 * refCinv * sc[9] * x1236 * x14 +
                            x210 * x434 + x210 * x436;
  const amrex::Real x1296 =
    -70000000.0 * sc[0] * x215 + 70000000.0 * sc[0] * x404 -
    2.477e+21 * sc[7] * x1097 * x15 * exp(x1113) - 70000000.0 * sc[7] * x247 -
    sc[7] * x874 + x124 * x198 - x198 * x389;
  const amrex::Real x1297 = 16060000000.0 * sc[0] + 22000000000.0 * sc[10] +
                            22000000000.0 * sc[3] + 80300000000.0 * sc[5] +
                            22000000000.0 * sc[9] + 22000000000.0 * x10;
  const amrex::Real x1299 = -28000000.0 * sc[3] * x215 +
                            28000000.0 * sc[3] * x404 - sc[4] * x1297 * x878 -
                            sc[4] * x855;
  const amrex::Real x1308 =
    84300000.0 * exp(g_RT[11] + g_RT[1] - g_RT[2] - g_RT[7]);
  const amrex::Real x1310 =
    -sc[11] * x1308 - 30000000.0 * sc[11] * x265 - 20000000.0 * sc[11] * x323 -
    sc[11] * x876 + 20000000.0 * sc[4] * x124 - 30000000.0 * sc[4] * x215 -
    20000000.0 * sc[4] * x389 + 30000000.0 * sc[4] * x404 - x1161 * x466 +
    x210 * x243 + x23 * x471;
  amrex::Real x1314 =
    x1098 * (2.0 * x1100 * x136 / ((x1102) * (x1102)) + 0.28 * x1122 * x136);
  const amrex::Real x1318 =
    2.477e+21 * refC * sc[8] * x1097 * x1114 - 2.477e+21 * x1097 * x1131 -
    4.8311251968503929e+32 * x1107 * x1111 +
    4.8311251968503929e+32 * x1107 * x1127 - x1119 * x1314 + x1138 * x1314;
  amrex::Real x1322 = sc[1] * x1161 * x25 * x466 / ((x462) * (x462));
  const amrex::Real x1323 =
    -1.27e+20 * sc[1] * x1161 * x463 -
    x1157 * x25 * x466 * (2.0 * x1150 + 0.28 * x1152) / ((x462) * (x462)) +
    1.27e+20 * x1157 * x463 - 2.986851851851852e+34 * x1166 * x19 +
    2.986851851851852e+34 * x1169 * x19 + x1322 * (2.0 * x1150 + 0.28 * x1152);
  const amrex::Real x1330 =
    0.28 * x136 * ((x397) * (x397)) / ((x401) * (x401) * (x401)) +
    2.0 * x136 * x397 / ((x401) * (x401));
  const amrex::Real x1340 =
    -187000000000.0 * sc[9] * x1236 * x257 + 187000000000.0 * x431 * x777;
  const amrex::Real x1343 = -22000000000.0 * x1088 + 22000000000.0 * x1091;
  const amrex::Real x1345 =
    -2000000.0 * ((sc[1]) * (sc[1])) * x862 - sc[1] * x1069 * x55 -
    1350000000000.0 * x1181 + x1184 * x1330 -
    1.6720183486238531e+18 * x1186 * x1188 +
    1.6720183486238531e+18 * x1186 * x1208 + 4.096e+20 * x1193 * x825 +
    x1203 * (2.0 * x1061 + 0.28 * x1197) -
    x1224 * (2.0 * x1061 + 0.28 * x1197) + 500000.0 * x1230 - 500000.0 * x1233 -
    x1330 * x76 + x1340 + x1343 + 1350000000000.0 * x281 * x396 +
    3199999999999999.5 * x326 + 2000000.0 * x386 * x772 -
    4.096e+20 * x71 * x825;
  const amrex::Real x1350 =
    3970000.0 *
    exp(-g_RT[1] + g_RT[2] + g_RT[5] - g_RT[6] - 337.66030697767184 * invT);
  const amrex::Real x1353 =
    83000000.0 *
    exp(-g_RT[1] + g_RT[2] - g_RT[3] + g_RT[4] - 7252.9031363177119 * invT);
  const amrex::Real x1366 =
    30000000.0 * sc[2] * x361 - 30000000.0 * x312 - 30000000.0 * x776;
  const amrex::Real x1375 =
    30000000.0 * sc[4] * x219 - 30000000.0 * sc[4] * x283 -
    20000000.0 * sc[4] * x413 + 20000000.0 * sc[4] * x421 + 84300000.0 * sc[7] +
    x243 * x361 + x36 * x471;
  const amrex::Real x1392 = exp(-g_RT[1] - 1.72 * logT - x103);
  const amrex::Real x1395 =
    300000000.0 * refC * sc[6] * x1392 - 375000000.0 * sc[12] * sc[1] * x1281 -
    sc[1] * sc[5] * x1287 - 2800000.0 * sc[1] * x1076 * x1277 - sc[1] * x1275 -
    600000000.0 * x1074 * x1281;
  const amrex::Real x1402 =
    30000000.0 * sc[4] * x288 - 30000000.0 * sc[4] * x335 -
    20000000.0 * sc[4] * x427 + 20000000.0 * sc[4] * x432 + x243 * x275 +
    x381 * x471;
  const amrex::Real x1404 =
    47.6 * sc[9] * exp(-35.225367344913607 * invT + 1.228 * logT);
  const amrex::Real x1406 =
    sc[4] * exp(-g_RT[1] + 2.0 * g_RT[4] - g_RT[6] - 319.5444037717163 * invT);
  const amrex::Real x1432 =
    20000000.0 * sc[4] * x113 - 30000000.0 * sc[4] * x130 +
    30000000.0 * sc[4] * x337 - 20000000.0 * sc[4] * x437 + x243 * x368 +
    x387 * x471 + 30000000.0 * x51 + 20000000.0 * x55;
  const amrex::Real x1434 = -sc[1] * x1297 * x878 - sc[1] * x855 -
                            28000000.0 * sc[3] * x130 +
                            28000000.0 * sc[3] * x337;
  const amrex::Real x1447 =
    1.68 * x136 * ((x397) * (x397)) / ((x401) * (x401) * (x401)) +
    12.0 * x136 * x397 / ((x401) * (x401));
  const amrex::Real x1464 = 9380000.0 * exp(-g_RT[1] - 0.76 * logT - x103);
  const amrex::Real x1471 =
    30000000.0 * sc[2] * x369 - 2244000000000.0 * sc[9] * x1236 * x257 +
    x369 * x434 + x369 * x436 + 2244000000000.0 * x431 * x777;
  const amrex::Real x1477 =
    x1098 * (12.0 * x1100 * x136 / ((x1102) * (x1102)) + 1.68 * x1122 * x136);
  const amrex::Real x1481 =
    70000000.0 * sc[0] * x341 - 70000000.0 * sc[0] * x343 -
    1.4862e+22 * x1097 * x1131 + 1.4862e+22 * x1097 * x1135 -
    2.8986751181102357e+33 * x1107 * x1111 +
    2.8986751181102357e+33 * x1107 * x1127 - x1119 * x1477 + x1138 * x1477 +
    x198 * x456 - x198 * x464;
  const amrex::Real x1485 = refC * x1090 * x1297 + 28000000.0 * sc[3] * x341 -
                            28000000.0 * sc[3] * x343 - 80300000000.0 * x1088 +
                            80300000000.0 * x1091;
  x18 = 7.62e+20 * refC * x1155 * x463 * exp(x18 + x445) -
        7.62e+20 * sc[1] * x1161 * x463 + 30000000.0 * sc[4] * x341 -
        30000000.0 * sc[4] * x343 + 20000000.0 * sc[4] * x456 -
        20000000.0 * sc[4] * x464 -
        x1157 * x25 * x466 *
          (12.0 * x1150 +
           1.68 * x136 * ((x451) * (x451)) / ((x461) * (x461) * (x461))) /
          ((x462) * (x462)) -
        1.7921111111111108e+35 * x1166 * x19 +
        1.7921111111111108e+35 * x1169 * x19 +
        x1322 * (12.0 * x1150 +
                 1.68 * x136 * ((x451) * (x451)) / ((x461) * (x461) * (x461))) +
        x243 * x369 + x388 * x471;
  x1150 = -sc[1] * x1271 - sc[1] * x332 -
          134000000.0 * sc[1] * exp(-319.5444037717163 * invT);
  const amrex::Real x1507 =
    375000000.0 * refC * sc[12] * x1392 + 300000000.0 * refC * sc[3] * x1392 +
    refC * sc[5] * x1464 +
    2800000.0 * refC * x1277 * exp(-g_RT[1] - 0.86 * logT - x103);
  const amrex::Real x1511 = -28000000.0 * sc[3] * x84;
  const amrex::Real x1516 =
    -20000000.0 * sc[4] * x478 + 30000000.0 * sc[4] * x486 +
    20000000.0 * sc[4] * x487 + x223 * x471 + x243 * x279;
  const amrex::Real x1521 = -70000000.0 * sc[0] * x84 -
                            30000000.0 * sc[4] * x84 + x1084 + x1318 + x1323 +
                            x1345 - x426 * x84;
  const amrex::Real x1537 =
    84300000.0 * sc[2] + 20000000.0 * sc[4] * x316 - 20000000.0 * sc[4] * x490 +
    30000000.0 * sc[4] * x495 + x243 * x377 + x390 * x471;
  const amrex::Real x1539 =
    70000000.0 * sc[0] * x495 - 2.477e+21 * sc[1] * x1097 * x15 * exp(x1113) -
    70000000.0 * sc[1] * x247 - sc[1] * x874 + x198 * x316 - x198 * x490;
  const amrex::Real x1559 =
    30000000.0 * sc[4] * x346 - 30000000.0 * sc[4] * x349 -
    20000000.0 * sc[4] * x501 + 20000000.0 * sc[4] * x507 + x1171 +
    x203 * x471 + x243 * x380;
  const amrex::Real x1560 =
    70000000.0 * sc[0] * x346 - 70000000.0 * sc[0] * x349 +
    2.477e+21 * x1097 * x1114 * x200 + x1140 - x198 * x501 + x198 * x507;
  const amrex::Real x1562 =
    47.6 * sc[4] * exp(-35.225367344913607 * invT + 1.228 * logT);
  x127 = x127 * (3.0 * x1061 + 0.42 * x1197) / ((x1065) * (x1065));
  x397 = 0.42 * x136 * ((x397) * (x397)) / ((x401) * (x401) * (x401)) +
         3.0 * x136 * x397 / ((x401) * (x401));
  x401 =
    x1098 * (3.0 * x1100 * x136 / ((x1102) * (x1102)) + 0.42 * x1122 * x136);
  x1065 = 70000000.0 * sc[0] * x353 - 70000000.0 * sc[0] * x354 -
          3.7155e+21 * x1097 * x1131 + 3.7155e+21 * x1097 * x1135 -
          7.2466877952755894e+32 * x1107 * x1111 +
          7.2466877952755894e+32 * x1107 * x1127 - x1119 * x401 + x1138 * x401 +
          x122 * x198 - x157 * x198;
  x25 = -1.905e+20 * sc[1] * x1161 * x463 + 20000000.0 * sc[4] * x122 -
        20000000.0 * sc[4] * x157 + 30000000.0 * sc[4] * x353 -
        30000000.0 * sc[4] * x354 -
        x1157 * x25 * x466 *
          (0.42 * x1152 + 3.0 * x136 * x451 / ((x461) * (x461))) /
          ((x462) * (x462)) +
        1.905e+20 * x1157 * x463 - 4.4802777777777771e+34 * x1166 * x19 +
        4.4802777777777771e+34 * x1169 * x19 +
        x1322 * (0.42 * x1152 + 3.0 * x136 * x451 / ((x461) * (x461))) +
        x205 * x471 + x243 * x73;
  x136 = 30000000.0 * sc[2] * x73 - 2244000000000.0 * sc[5] * x1236 * x257 -
         280500000000.0 * sc[9] * x1236 * x257 -
         187000000000.0 * x1236 * x14 * x257 + 280500000000.0 * x431 * x777 +
         x434 * x73 + x436 * x73;
  x451 = 70000000.0 * sc[0] * x33 - 70000000.0 * sc[0] * x359 + x1140 -
         x145 * x198 + x153 * x198;
  x461 = -20000000.0 * sc[4] * x145 + 20000000.0 * sc[4] * x153 +
         30000000.0 * sc[4] * x33 - 30000000.0 * sc[4] * x359 + x1171 +
         x180 * x243 + x203 * x471;
  x445 = -sc[1] * x1308 - 30000000.0 * sc[1] * x265 -
         20000000.0 * sc[1] * x323 - sc[1] * x466 * exp(x445) - sc[1] * x876 -
         20000000.0 * sc[4] * x158 + 20000000.0 * sc[4] * x187 +
         30000000.0 * sc[4] * x191 + x243 * x347 + x362 * x471;
  x462 = 70000000.0 * sc[0] * x54 - 70000000.0 * sc[0] * x58 + x1318 -
         x166 * x198 + x186 * x198;
  x463 = -20000000.0 * sc[4] * x166 + 20000000.0 * sc[4] * x186 +
         30000000.0 * sc[4] * x54 - 30000000.0 * sc[4] * x58 + x115 * x243 +
         x1323 + x40 * x471;
  x466 = refC * exp(-2.0 * g_RT[2] + g_RT[3] - logT);
  x1100 = sc[3] * x466;
  x1102 = ((sc[2]) * (sc[2])) * x862;
  x1122 = refC * exp(g_RT[10] - g_RT[2] - g_RT[9] - 1509.6586004962974 * invT);
  x1098 = sc[10] * x1122;
  x1140 = exp(-1509.6586004962974 * invT);
  x1152 = sc[2] * sc[9] * x1140;
  x1157 = 602.0 * x1098 + 240000.0 * x1100 - 240000.0 * x1102 - 602.0 * x1152 +
          500000.0 * x1230 - 500000.0 * x1233;
  x1161 =
    2500000.0 *
    exp(g_RT[10] + g_RT[2] - g_RT[3] - g_RT[9] - 24053.893701241006 * invT);
  x19 = 1020.0 * exp(-4327.6879880893857 * invT + 1.5 * logT);
  x1166 = 1204.0 * sc[0] + 2107.0 * sc[10] + 3612.0 * sc[3] + 3612.0 * sc[5] +
          903.0 * sc[9] + 602.0 * x10;
  x1169 =
    2.4 * sc[0] + 3.6 * sc[10] + sc[3] + 15.4 * sc[5] + 1.75 * sc[9] + x10;
  x1171 = exp(
    g_RT[2] - 2.0 * g_RT[4] + g_RT[5] + 1061.7932156823958 * invT + 2.4 * logT);
  x1236 = 39000000.0 * exp(-1781.3971485856309 * invT);
  x1322 = 2500000.0 * sc[9] * exp(-24053.893701241006 * invT);
  const amrex::Real x1732 =
    20000000.0 * sc[4] * exp(-g_RT[2] + g_RT[3] + g_RT[4] - g_RT[6]);
  const amrex::Real x1739 =
    20000000.0 * sc[3] * exp(-g_RT[2] + g_RT[3] + g_RT[4] - g_RT[6]);
  const amrex::Real x1741 = 1020.0 * exp(
                                       -g_RT[2] + g_RT[4] + g_RT[7] - g_RT[8] -
                                       4327.6879880893857 * invT + 1.5 * logT);
  const amrex::Real x1748 = sc[4] * exp(1061.7932156823958 * invT + 2.4 * logT);
  const amrex::Real x1770 = 2500000.0 * sc[3] * exp(-24053.893701241006 * invT);
  const amrex::Real x1794 =
    13200000.0 * sc[3] * exp(-754.82930024814868 * invT);
  const amrex::Real x1810 = -120000.0 * x1100 + 120000.0 * x1102;
  x66 = 1000000.0 * exp(g_RT[3] - g_RT[6] - x66);
  const amrex::Real x1824 =
    29000000.0 * exp(g_RT[3] - g_RT[6] + 251.60976674938291 * invT - x45);
  const amrex::Real x1838 = 36000.0 * exp(-4498.7826294789666 * invT);
  const amrex::Real x1844 = 100000000.0 * exp(-20128.78133995063 * invT);
  const amrex::Real x1853 = 29000000.0 * sc[6] * exp(251.60976674938291 * invT);
  const amrex::Real x1855 =
    36000.0 *
    exp(g_RT[11] - g_RT[3] + g_RT[4] - g_RT[7] - 4498.7826294789666 * invT);
  const amrex::Real x1874 = 29000000.0 * sc[4] * exp(251.60976674938291 * invT);
  x277 = 7600000.0 * exp(-201.28781339950632 * invT - x103 - x277);
  const amrex::Real x1882 =
    18000000.0 * exp(g_RT[11] - g_RT_qss[3] - 452.89758014888923 * invT - x103);
  const amrex::Real x1957 =
    56.0 *
    exp(-g_RT[7] + g_RT_qss[0] - 2727.4498715633108 * invT + 1.6 * logT - x45);
  const amrex::Real x1958 = sc[5] * x1957;
  const amrex::Real x1963 = 12000000.0 * sc[1] * x311 - x1958 * x336 +
                            x1958 * x371 + x197 * x38 - x201 * x38;
  const amrex::Real x1967 = -500000.0 * x1230 + 500000.0 * x1233 + x1343;
  const amrex::Real x1973 = 12000000.0 * sc[1] * x23 + x124 * x1958 -
                            x1958 * x389 - x215 * x38 - 12000000.0 * x244 +
                            x38 * x404 - 12000000.0 * x900;
  const amrex::Real x1985 = 12000000.0 * sc[1] * x36 + sc[8] * x19 -
                            x1958 * x413 + x1958 * x421 + x219 * x38 -
                            x283 * x38;
  const amrex::Real x1989 = 10000000.0 * sc[2] * x36 -
                            20000000.0 * sc[6] * x413 +
                            20000000.0 * sc[6] * x421 - 10000000.0 * x244 +
                            x361 * x79 - 10000000.0 * x900;
  const amrex::Real x1996 = 12000000.0 * sc[1] * x381 - x1958 * x427 +
                            x1958 * x432 + x288 * x38 - x335 * x38;
  const amrex::Real x2000 =
    10000000.0 * sc[2] * x381 - 20000000.0 * sc[6] * x427 +
    20000000.0 * sc[6] * x432 + sc[7] * x1838 + x275 * x79;
  const amrex::Real x2004 =
    100.0 * sc[8] * exp(-1570.0449445161494 * invT + 1.6 * logT);
  const amrex::Real x2014 =
    150000000.0 *
    exp(g_RT[10] + g_RT[4] - g_RT[6] - g_RT[9] - 11875.980990570873 * invT);
  const amrex::Real x2020 = 56.0 * exp(-2727.4498715633108 * invT + 1.6 * logT);
  const amrex::Real x2025 = 12000000.0 * sc[1] * x387 - sc[7] * x1741 -
                            sc[7] * x2020 - 12000000.0 * sc[7] * x230 -
                            25010000.0 * sc[7] + x113 * x1958 - x130 * x38 -
                            x1958 * x437 + x337 * x38;
  const amrex::Real x2028 =
    3430.0 * exp(224.93913147394832 * invT + 1.18 * logT);
  const amrex::Real x2032 =
    -sc[11] * x1855 - sc[11] * x2028 - 10000000.0 * sc[11] * x237 -
    20000000.0 * sc[11] * x319 + 10000000.0 * sc[2] * x387 +
    20000000.0 * sc[6] * x113 - 20000000.0 * sc[6] * x437 + x368 * x79;
  x45 = 100.0 *
        exp(g_RT[7] - g_RT[8] - 1570.0449445161494 * invT + 1.6 * logT - x45);
  const amrex::Real x2046 = 12000000.0 * sc[1] * x388 + x1957 * x55 +
                            x1958 * x456 - x1958 * x464 + x341 * x38 -
                            x343 * x38 + 25010000.0 * x47 * x51;
  const amrex::Real x2051 =
    10000000.0 * sc[2] * x388 + 20000000.0 * sc[6] * x456 -
    20000000.0 * sc[6] * x464 + x169 * x777 + x369 * x79;
  const amrex::Real x2055 = 150000000.0 * exp(-11875.980990570873 * invT);
  const amrex::Real x2063 = 12000000.0 * sc[1] * x223 - x1958 * x478 +
                            x1958 * x487 + x38 * x486 - x38 * x84;
  const amrex::Real x2068 =
    10000000.0 * sc[2] * x223 - 20000000.0 * sc[6] * x478 +
    20000000.0 * sc[6] * x487 + x279 * x79 + 20000000.0 * x55;
  const amrex::Real x2076 = 10000000.0 * sc[2] * x390 + sc[3] * x1838 +
                            20000000.0 * sc[6] * x316 -
                            20000000.0 * sc[6] * x490 + x377 * x79;
  const amrex::Real x2082 = 12000000.0 * sc[1] * x390 - sc[4] * x1741 -
                            sc[4] * x2020 - 12000000.0 * sc[4] * x230 -
                            25010000.0 * sc[4] + x1958 * x316 - x1958 * x490 +
                            x38 * x495;
  const amrex::Real x2083 =
    100.0 * sc[4] * exp(-1570.0449445161494 * invT + 1.6 * logT);
  const amrex::Real x2097 =
    sc[2] * x19 - x1958 * x501 + x1958 * x507 + x346 * x38 - x349 * x38;
  const amrex::Real x2107 = 12000000.0 * sc[1] * x205 + x122 * x1958 -
                            x157 * x1958 + x353 * x38 - x354 * x38;
  const amrex::Real x2137 =
    10000000.0 * sc[2] * x362 - sc[4] * x1855 - sc[4] * x2028 -
    10000000.0 * sc[4] * x237 - 20000000.0 * sc[4] * x319 -
    20000000.0 * sc[6] * x158 + 20000000.0 * sc[6] * x187 + x347 * x79;
  const amrex::Real x2148 = 12000000.0 * sc[1] * x40 - x166 * x1958 +
                            x186 * x1958 + x38 * x54 - x38 * x58;
  const amrex::Real x2149 = 22000000000.0 * x1088 - 22000000000.0 * x1091;
  const amrex::Real x2155 =
    -12000000.0 * sc[3] * x84 + x2149 + x38 * x84 + x426 * x84;
  const amrex::Real x2160 = 2800000.0 * x1074 * x1076 - 2800000.0 * x1082;
  const amrex::Real x2173 = -4161.6255420347934 * invT + 2.0 * logT;
  const amrex::Real x2176 = 4.92 * sc[8] * exp(x2173);
  const amrex::Real x2177 =
    -8.192e+20 * x1193 * x825 - x1203 * (4.0 * x1061 + 0.56 * x1197) +
    6399999999999999.0 * x1206 + x1224 * (4.0 * x1061 + 0.56 * x1197) -
    6399999999999999.0 * x326 + 8.192e+20 * x71 * x825;
  const amrex::Real x2180 = sc[1] * x1069 * x55 - 4.096e+20 * x1193 * x825 -
                            x1203 * (2.0 * x1061 + 0.28 * x1197) +
                            x1224 * (2.0 * x1061 + 0.28 * x1197) -
                            3199999999999999.5 * x326 + 4.096e+20 * x71 * x825;
  const amrex::Real x2192 =
    -70000000.0 * sc[0] * x84 + x1318 - x173 * x84 + x2180;
  const amrex::Real x2200 =
    0.00332 * exp(-2948.8664663027675 * invT + 2.81 * logT);
  const amrex::Real x2223 = 2.46 * sc[8] * exp(x2173);
  x1125 = 4.954e+21 * x1097 * x1131 - 4.954e+21 * x1097 * x1135 +
          9.6622503937007858e+32 * x1107 * x1111 -
          9.6622503937007858e+32 * x1107 * x1127 + x1119 * x1125 -
          x1125 * x1138;
  x1314 = -2.477e+21 * refC * sc[8] * x1097 * x1114 +
          2.477e+21 * x1097 * x1131 + 4.8311251968503929e+32 * x1107 * x1111 -
          4.8311251968503929e+32 * x1107 * x1127 + x1119 * x1314 -
          x1138 * x1314;
  const amrex::Real x2236 = 602.0 * x1098 - 602.0 * x1152 + x1340 + x892;
  const amrex::Real x2253 = -14000000.0 * sc[10] * x84;
  const amrex::Real x2256 =
    -15000000.0 * sc[2] * x84 - 40000000.0 * sc[3] * x84 + x2236;
  const amrex::Real x2278 = -602.0 * x1098 + 602.0 * x1152;
  x826 = -x1179 * x1184 + x1179 * x76 + 2700000000000.0 * x1181 +
         3.3440366972477061e+18 * x1186 * x1188 -
         3.3440366972477061e+18 * x1186 * x1208 + x183 * x815 * x826 -
         x183 * x826 * x832 - 2700000000000.0 * x281 * x396 - 1.014e+16 * x815 -
         1.1955767441860465e+30 * x817 * x820 +
         1.1955767441860465e+30 * x817 * x837 + 1.014e+16 * x832;
  x888 = 1350000000000.0 * x1181 - x1184 * x1330 +
         1.6720183486238531e+18 * x1186 * x1188 -
         1.6720183486238531e+18 * x1186 * x1208 + x1330 * x76 +
         x183 * x815 * x888 - x183 * x832 * x888 -
         1350000000000.0 * x281 * x396 - 5070000000000000.0 * x815 -
         5.9778837209302323e+29 * x817 * x820 +
         5.9778837209302323e+29 * x817 * x837 + 5070000000000000.0 * x832;
  // Write the full Jacobian expression...
  J[0] = -550000000.0 * refC * sc[10] * exp(-2.0 * logT + x206) -
         60000000.0 * refC * sc[5] * exp(-1.25 * logT + x206) -
         1000000.0 * refC * x386 * (sc[3] + sc[9] + x10) -
         70000000.0 * sc[0] * x197 + 70000000.0 * sc[0] * x201 -
         20000000.0 * sc[11] * x234 +
         90000.0 * ((sc[1]) * (sc[1])) * exp(-0.6 * logT) +
         20000000.0 * sc[1] * x311 - sc[2] * x176 - sc[3] * x165 -
         sc[7] * x781 - x107 * x777 + x162 - x181 * x243 - x189 * x55 +
         x198 * x336 - x198 * x371 - x28 - 70000000.0 * x51 -
         180000.0 * x772 * exp(-0.6 * logT + x206) + x840 +
         (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
          15000000.0 * sc[2] * x65 + x120 * x243) *
           (-x336 + x371) +
         (-20000000.0 * sc[1] * x42) * (x197 - x201 + (-x65) * (-x336 + x371));
  J[14] = 180000.0 * sc[0] * sc[1] * exp(-0.6 * logT) +
          70000000.0 * sc[0] * x215 - 70000000.0 * sc[0] * x404 +
          1100000000.0 * sc[10] * sc[1] * x878 + sc[11] * x876 +
          120000000.0 * sc[1] * sc[5] * exp(-1.25 * logT) +
          20000000.0 * sc[1] * x23 +
          2000000.0 * sc[1] * x862 * (sc[3] + sc[9] + x10) + sc[4] * x855 +
          sc[5] * x857 + sc[6] * x332 + 70000000.0 * sc[7] * x247 +
          sc[7] * x874 - x124 * x198 + x198 * x389 - x210 * x243 -
          20000000.0 * x244 + x866 + x893 + x899 - 20000000.0 * x900 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (x124 - x389) +
          (-20000000.0 * sc[1] * x42) * (-x215 + x404 + (-x65) * (x124 - x389));
  J[28] = -sc[0] * x176 - 70000000.0 * sc[0] * x219 +
          70000000.0 * sc[0] * x283 + 20000000.0 * sc[1] * x36 +
          73400000.0 * sc[1] * x361 + 15000000.0 * sc[2] * x219 -
          15000000.0 * sc[2] * x283 + x198 * x413 - x198 * x421 - x243 * x361 +
          15000000.0 * x51 + x893 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (-x413 + x421) +
          (-20000000.0 * sc[1] * x42) * (x219 - x283 + (-x65) * (-x413 + x421));
  J[42] = -sc[0] * x165 - 70000000.0 * sc[0] * x288 +
          70000000.0 * sc[0] * x335 + 73400000.0 * sc[1] * x275 +
          20000000.0 * sc[1] * x381 + 15000000.0 * sc[2] * x288 -
          15000000.0 * sc[2] * x335 + x198 * x427 - x198 * x432 - x243 * x275 +
          x893 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (-x427 + x432) +
          (-20000000.0 * sc[1] * x42) * (x288 - x335 + (-x65) * (-x427 + x432));
  J[56] = 70000000.0 * sc[0] * x130 - 70000000.0 * sc[0] * x337 +
          73400000.0 * sc[1] * x368 + 20000000.0 * sc[1] * x387 + sc[1] * x855 -
          15000000.0 * sc[2] * x130 + 15000000.0 * sc[2] * x337 - x113 * x198 +
          x198 * x437 - x243 * x368 + x893 - x931 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (x113 - x437) +
          (-20000000.0 * sc[1] * x42) * (-x130 + x337 + (-x65) * (x113 - x437));
  J[70] = -70000000.0 * sc[0] * x341 + 70000000.0 * sc[0] * x343 +
          60000000.0 * ((sc[1]) * (sc[1])) * exp(-1.25 * logT) +
          20000000.0 * sc[1] * x388 + sc[1] * x857 - x198 * x456 + x198 * x464 -
          x243 * x369 - 60000000.0 * x772 * exp(-1.25 * logT + x206) + x959 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (x456 - x464) +
          (-20000000.0 * sc[1] * x42) * (x341 - x343 + (-x65) * (x456 - x464));
  J[84] = -70000000.0 * sc[0] * x486 + 20000000.0 * sc[1] * x223 +
          73400000.0 * sc[1] * x279 + sc[1] * x332 + 15000000.0 * sc[2] * x486 +
          x198 * x478 - x198 * x487 - x243 * x279 + x969 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (-x478 + x487) +
          (-20000000.0 * sc[1] * x42) * (x486 - x84 + (-x65) * (-x478 + x487));
  J[98] = -70000000.0 * sc[0] * x495 - sc[0] * x781 +
          70000000.0 * sc[1] * x247 + 73400000.0 * sc[1] * x377 +
          20000000.0 * sc[1] * x390 + sc[1] * x874 + 15000000.0 * sc[2] * x495 -
          x198 * x316 + x198 * x490 - x243 * x377 + x969 +
          (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
           15000000.0 * sc[2] * x65 + x120 * x243) *
            (x316 - x490) +
          (-20000000.0 * sc[1] * x42) * (x495 - x84 + (-x65) * (x316 - x490));
  J[112] =
    -70000000.0 * sc[0] * x346 + 70000000.0 * sc[0] * x349 +
    2000000.0 * ((sc[1]) * (sc[1])) * x862 + 20000000.0 * sc[1] * x203 +
    73400000.0 * sc[1] * x380 + 15000000.0 * sc[2] * x346 -
    15000000.0 * sc[2] * x349 + x198 * x501 - x198 * x507 - x243 * x380 -
    2000000.0 * x386 * x772 + x840 + x989 +
    (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
     15000000.0 * sc[2] * x65 + x120 * x243) *
      (-x501 + x507) +
    (-20000000.0 * sc[1] * x42) * (x346 - x349 + (-x65) * (-x501 + x507));
  J[126] = -70000000.0 * sc[0] * x353 + 70000000.0 * sc[0] * x354 +
           1000000.0 * ((sc[1]) * (sc[1])) * x862 + 20000000.0 * sc[1] * x205 -
           x122 * x198 + x157 * x198 - x243 * x73 + x276 -
           1000000.0 * x386 * x772 +
           (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
            15000000.0 * sc[2] * x65 + x120 * x243) *
             (x122 - x157) +
           (-20000000.0 * sc[1] * x42) * (x353 - x354 + (-x65) * (x122 - x157));
  J[140] = -70000000.0 * sc[0] * x33 + 70000000.0 * sc[0] * x359 +
           550000000.0 * ((sc[1]) * (sc[1])) * x878 +
           73400000.0 * sc[1] * x180 + 20000000.0 * sc[1] * x203 +
           15000000.0 * sc[2] * x33 - 15000000.0 * sc[2] * x359 + x145 * x198 -
           x153 * x198 - x180 * x243 -
           550000000.0 * x772 * exp(-2.0 * logT + x206) + x840 +
           (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
            15000000.0 * sc[2] * x65 + x120 * x243) *
             (-x145 + x153) +
           (-20000000.0 * sc[1] * x42) * (x33 - x359 + (-x65) * (-x145 + x153));
  J[154] = -70000000.0 * sc[0] * x191 - 20000000.0 * sc[0] * x234 +
           73400000.0 * sc[1] * x347 + 20000000.0 * sc[1] * x362 +
           sc[1] * x876 + 15000000.0 * sc[2] * x191 + x158 * x198 -
           x187 * x198 + 5070000000000000.0 * x200 * x370 - x243 * x347 + x969 +
           (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
            15000000.0 * sc[2] * x65 + x120 * x243) *
             (-x158 + x187) +
           (-20000000.0 * sc[1] * x42) * (x191 - x84 + (-x65) * (-x158 + x187));
  J[168] = -70000000.0 * sc[0] * x54 + 70000000.0 * sc[0] * x58 +
           73400000.0 * sc[1] * x115 + 20000000.0 * sc[1] * x40 +
           15000000.0 * sc[2] * x54 - 15000000.0 * sc[2] * x58 - x115 * x243 +
           x166 * x198 - x186 * x198 + x893 +
           (70000000.0 * sc[0] * x65 - 73400000.0 * sc[1] * x120 -
            15000000.0 * sc[2] * x65 + x120 * x243) *
             (-x166 + x186) +
           (-20000000.0 * sc[1] * x42) * (x54 - x58 + (-x65) * (-x166 + x186));
  J[1] = 1100000000.0 * refC * sc[10] * exp(-2.0 * logT + x206) +
         120000000.0 * refC * sc[5] * exp(-1.25 * logT + x206) +
         2000000.0 * refC * x386 * (sc[3] + sc[9] + x10) +
         20000000.0 * sc[11] * x234 -
         180000.0 * ((sc[1]) * (sc[1])) * exp(-0.6 * logT) -
         73400000.0 * sc[1] * x181 - 38000000.0 * sc[1] * x311 +
         30000000.0 * sc[2] * x181 - 80000000.0 * sc[2] * x336 +
         80000000.0 * sc[2] * x371 + sc[3] * x165 +
         2244000000000.0 * sc[5] * x181 * x431 + sc[7] * x781 +
         73400000.0 * sc[9] * x303 + x1070 * x336 - x1070 * x371 + x1084 +
         x1093 + x1141 + x1172 + x1240 + 187000000000.0 * x14 * x181 * x431 -
         x181 * x420 - x181 * x424 + x197 * x426 - x201 * x426 + x28 +
         360000.0 * x772 * exp(-0.6 * logT + x206) +
         (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
          30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
          30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
          x120 * x434 - x120 * x436 - x426 * x65) *
           (-x336 + x371) +
         (38000000.0 * sc[1] * x42 - x42 * x471) *
           (x197 - x201 + (-x65) * (-x336 + x371));
  J[15] = -360000.0 * sc[0] * sc[1] * exp(-0.6 * logT) -
          2200000000.0 * sc[10] * sc[1] * x878 - sc[10] * x1263 -
          30000000.0 * sc[10] * x294 -
          240000000.0 * sc[1] * sc[5] * exp(-1.25 * logT) -
          73400000.0 * sc[1] * x210 - 38000000.0 * sc[1] * x23 -
          4000000.0 * sc[1] * x862 * (sc[3] + sc[9] + x10) +
          80000000.0 * sc[2] * x124 - 500000.0 * sc[2] * x15 * x862 +
          30000000.0 * sc[2] * x210 - 80000000.0 * sc[2] * x389 - sc[5] * x857 -
          x1069 * x15 * x55 - x1070 * x124 + x1070 * x389 + x1084 - x1246 +
          x1273 + x1290 + x1293 + x1296 + x1299 + x1310 + x1318 + x1323 +
          x1345 - 1350000000000.0 * x15 * x412 * x777 - x210 * x420 -
          x210 * x424 - x215 * x426 + 38000000.0 * x244 + 73400000.0 * x312 +
          x404 * x426 + 73400000.0 * x776 - 80000000.0 * x777 * x95 - x866 +
          38000000.0 * x900 +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (x124 - x389) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (-x215 + x404 + (-x65) * (x124 - x389));
  J[29] = sc[0] * x176 + 70000000.0 * sc[0] * x219 - 70000000.0 * sc[0] * x283 -
          500000.0 * sc[1] * x15 * x862 - 38000000.0 * sc[1] * x36 -
          73400000.0 * sc[1] * x361 - 80000000.0 * sc[2] * x413 +
          80000000.0 * sc[2] * x421 + 28000000.0 * sc[3] * x219 -
          28000000.0 * sc[3] * x283 + sc[4] * x1353 + sc[5] * x1350 +
          x1070 * x413 - x1070 * x421 + x1084 + x1318 + x1323 + x1345 + x1366 +
          x1375 - x198 * x413 + x198 * x421 + x219 * x426 - x283 * x426 -
          x361 * x420 - x361 * x424 + x361 * x434 + x361 * x436 +
          80000000.0 * x55 +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (-x413 + x421) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (x219 - x283 + (-x65) * (-x413 + x421));
  J[43] = sc[0] * x165 + 70000000.0 * sc[0] * x288 - 70000000.0 * sc[0] * x335 -
          73400000.0 * sc[1] * x275 - 38000000.0 * sc[1] * x381 +
          30000000.0 * sc[2] * x275 - 80000000.0 * sc[2] * x427 +
          80000000.0 * sc[2] * x432 + 28000000.0 * sc[3] * x288 -
          28000000.0 * sc[3] * x335 + x1070 * x427 - x1070 * x432 + x1318 +
          x1323 + x1345 + x1395 + x1402 - x198 * x427 + x198 * x432 -
          x275 * x420 - x275 * x424 + x275 * x434 + x275 * x436 + x288 * x426 -
          x335 * x426 + 28000000.0 * x51 +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (-x427 + x432) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (x288 - x335 + (-x65) * (-x427 + x432));
  J[57] = -70000000.0 * sc[0] * x130 + 70000000.0 * sc[0] * x337 -
          73400000.0 * sc[1] * x368 - 38000000.0 * sc[1] * x387 +
          80000000.0 * sc[2] * x113 + sc[2] * x1353 +
          30000000.0 * sc[2] * x368 - 80000000.0 * sc[2] * x437 +
          12000000.0 * sc[7] * x230 - 28000000.0 * sc[9] * x255 * x257 +
          500000.0 * x1068 * x15 - x1070 * x113 + x1070 * x437 + x1084 +
          x113 * x198 - x130 * x426 + x1318 + x1323 + x1345 + x1404 +
          268000000.0 * x1406 + x1432 + x1434 - x198 * x437 + x337 * x426 -
          x368 * x420 - x368 * x424 + x368 * x434 + x368 * x436 + x931 +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (x113 - x437) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (-x130 + x337 + (-x65) * (x113 - x437));
  J[71] = refC * sc[6] * x1464 -
          120000000.0 * ((sc[1]) * (sc[1])) * exp(-1.25 * logT) -
          73400000.0 * sc[1] * x369 - 38000000.0 * sc[1] * x388 -
          8100000000000.0 * sc[1] * x412 * x777 - sc[1] * x857 + sc[2] * x1350 +
          80000000.0 * sc[2] * x456 - 80000000.0 * sc[2] * x464 - x1070 * x456 +
          x1070 * x464 - x1074 * x1287 + x1184 * x1447 -
          1.0032110091743119e+19 * x1186 * x1188 +
          1.0032110091743119e+19 * x1186 * x1208 + 2.4576e+21 * x1193 * x825 +
          x1203 * (12.0 * x1061 + 1.68 * x1197) -
          1.9199999999999996e+16 * x1206 -
          x1224 * (12.0 * x1061 + 1.68 * x1197) + 3000000.0 * x1230 -
          3000000.0 * x1233 - x1447 * x76 + x1471 + x1481 + x1485 + x18 +
          8100000000000.0 * x281 * x396 + 6000000.0 * x3 * x51 +
          1.9199999999999996e+16 * x326 + x341 * x426 - x343 * x426 -
          x369 * x420 - x369 * x424 - 2.4576e+21 * x71 * x825 +
          120000000.0 * x772 * exp(-1.25 * logT + x206) +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (x456 - x464) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (x341 - x343 + (-x65) * (x456 - x464));
  J[85] = 70000000.0 * sc[0] * x486 - 38000000.0 * sc[1] * x223 -
          73400000.0 * sc[1] * x279 + 30000000.0 * sc[2] * x279 -
          80000000.0 * sc[2] * x478 + 80000000.0 * sc[2] * x487 +
          28000000.0 * sc[3] * x486 + x1070 * x478 - x1070 * x487 + x1150 +
          x1507 + x1511 + x1516 + x1521 - x198 * x478 + x198 * x487 -
          x279 * x420 - x279 * x424 + x279 * x434 + x279 * x436 + x426 * x486 +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (-x478 + x487) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (x486 - x84 + (-x65) * (-x478 + x487));
  J[99] = sc[0] * x781 - 73400000.0 * sc[1] * x377 - 38000000.0 * sc[1] * x390 +
          80000000.0 * sc[2] * x316 + 30000000.0 * sc[2] * x377 -
          80000000.0 * sc[2] * x490 + 28000000.0 * sc[3] * x495 +
          12000000.0 * sc[4] * x230 - x1070 * x316 + x1070 * x490 + x1511 +
          x1521 + x1537 + x1539 - x377 * x420 - x377 * x424 + x377 * x434 +
          x377 * x436 + x407 + x426 * x495 +
          (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
           30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
           30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
           x120 * x434 - x120 * x436 - x426 * x65) *
            (x316 - x490) +
          (38000000.0 * sc[1] * x42 - x42 * x471) *
            (x495 - x84 + (-x65) * (x316 - x490));
  J[113] = -4000000.0 * ((sc[1]) * (sc[1])) * x862 - 38000000.0 * sc[1] * x203 -
           73400000.0 * sc[1] * x380 + 30000000.0 * sc[2] * x380 -
           80000000.0 * sc[2] * x501 + 80000000.0 * sc[2] * x507 +
           28000000.0 * sc[3] * x346 - 28000000.0 * sc[3] * x349 +
           x1070 * x501 - x1070 * x507 + x1084 - 44000000000.0 * x1088 +
           44000000000.0 * x1091 + x1240 + x1559 + x1560 + x346 * x426 -
           x349 * x426 - x380 * x420 - x380 * x424 + x380 * x434 + x380 * x436 +
           4000000.0 * x386 * x772 - x989 +
           (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
            30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
            30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
            x120 * x434 - x120 * x436 - x426 * x65) *
             (-x501 + x507) +
           (38000000.0 * sc[1] * x42 - x42 * x471) *
             (x346 - x349 + (-x65) * (-x501 + x507));
  J[127] = 73400000.0 * sc[0] * x303 - 2000000.0 * ((sc[1]) * (sc[1])) * x862 +
           sc[1] * x1069 * x127 * x15 * x55 - 38000000.0 * sc[1] * x205 -
           73400000.0 * sc[1] * x73 + 80000000.0 * sc[2] * x122 -
           80000000.0 * sc[2] * x157 + 28000000.0 * sc[3] * x353 -
           28000000.0 * sc[3] * x354 - 28000000.0 * sc[4] * x255 * x257 -
           sc[7] * x127 * x407 + x1065 - x1070 * x122 + x1070 * x157 -
           2100000.0 * x1074 * x1076 + 2100000.0 * x1082 -
           2025000000000.0 * x1181 + x1184 * x397 -
           2.5080275229357798e+18 * x1186 * x1188 +
           2.5080275229357798e+18 * x1186 * x1208 + 6.144e+20 * x1193 * x825 -
           4799999999999999.0 * x1206 + 750000.0 * x1230 - 750000.0 * x1233 +
           x1343 + x136 + x1562 + x25 + 2025000000000.0 * x281 * x396 +
           4799999999999999.0 * x326 + x353 * x426 - x354 * x426 +
           2000000.0 * x386 * x772 - x397 * x76 - x420 * x73 - x424 * x73 -
           6.144e+20 * x71 * x825 +
           (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
            30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
            30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
            x120 * x434 - x120 * x436 - x426 * x65) *
             (x122 - x157) +
           (38000000.0 * sc[1] * x42 - x42 * x471) *
             (x353 - x354 + (-x65) * (x122 - x157));
  J[141] = -1100000000.0 * ((sc[1]) * (sc[1])) * x878 - sc[1] * x1263 -
           73400000.0 * sc[1] * x180 - 38000000.0 * sc[1] * x203 -
           30000000.0 * sc[1] * x294 - 80000000.0 * sc[2] * x145 +
           80000000.0 * sc[2] * x153 + 30000000.0 * sc[2] * x180 +
           28000000.0 * sc[3] * x33 - 28000000.0 * sc[3] * x359 + x1070 * x145 -
           x1070 * x153 - 4200000.0 * x1074 * x1076 + 4200000.0 * x1082 +
           x1240 + x1343 - x180 * x420 - x180 * x424 + x180 * x434 +
           x180 * x436 + x33 * x426 - x359 * x426 + x451 + x461 +
           1100000000.0 * x772 * exp(-2.0 * logT + x206) +
           (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
            30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
            30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
            x120 * x434 - x120 * x436 - x426 * x65) *
             (-x145 + x153) +
           (38000000.0 * sc[1] * x42 - x42 * x471) *
             (x33 - x359 + (-x65) * (-x145 + x153));
  J[155] = 70000000.0 * sc[0] * x191 + 20000000.0 * sc[0] * x234 -
           73400000.0 * sc[1] * x347 - 38000000.0 * sc[1] * x362 -
           80000000.0 * sc[2] * x158 + 80000000.0 * sc[2] * x187 +
           30000000.0 * sc[2] * x347 + 28000000.0 * sc[3] * x191 +
           x1070 * x158 - x1070 * x187 + x1511 + x1521 - x158 * x198 +
           x187 * x198 + x191 * x426 + 1350000000000.0 * x200 * x396 -
           x347 * x420 - x347 * x424 + x347 * x434 + x347 * x436 + x445 +
           (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
            30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
            30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
            x120 * x434 - x120 * x436 - x426 * x65) *
             (-x158 + x187) +
           (38000000.0 * sc[1] * x42 - x42 * x471) *
             (x191 - x84 + (-x65) * (-x158 + x187));
  J[169] = 375000000.0 * refC * sc[6] * x1392 - 73400000.0 * sc[1] * x115 -
           38000000.0 * sc[1] * x40 + 30000000.0 * sc[2] * x115 -
           80000000.0 * sc[2] * x166 + 80000000.0 * sc[2] * x186 +
           28000000.0 * sc[3] * x54 - 28000000.0 * sc[3] * x58 + x1070 * x166 -
           x1070 * x186 - 375000000.0 * x1074 * x1281 - x115 * x420 -
           x115 * x424 + x115 * x434 + x115 * x436 + x1345 + x426 * x54 -
           x426 * x58 + x462 + x463 +
           (-70000000.0 * sc[0] * x65 + 73400000.0 * sc[1] * x120 -
            30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 -
            30000000.0 * sc[4] * x65 - x120 * x243 + x120 * x420 + x120 * x424 -
            x120 * x434 - x120 * x436 - x426 * x65) *
             (-x166 + x186) +
           (38000000.0 * sc[1] * x42 - x42 * x471) *
             (x54 - x58 + (-x65) * (-x166 + x186));
  J[2] = -sc[2] * x176 - 60000000.0 * sc[2] * x181 - 15000000.0 * sc[2] * x197 +
         15000000.0 * sc[2] * x201 - 10000000.0 * sc[2] * x311 +
         80000000.0 * sc[2] * x336 - 80000000.0 * sc[2] * x371 +
         15000000.0 * sc[9] * x272 + 1204.0 * x1098 + 576000.0 * x1100 -
         576000.0 * x1102 - 1204.0 * x1152 + 1000000.0 * x1230 -
         1000000.0 * x1233 + x181 * x424 + x181 * x476 +
         (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
          x120 * x476) *
           (-x336 + x371) +
         (10000000.0 * sc[2] * x42) * (x197 - x201 + (-x65) * (-x336 + x371));
  J[16] = 30000000.0 * sc[10] * x294 + sc[11] * x1308 -
          80000000.0 * sc[2] * x124 - 500000.0 * sc[2] * x15 * x862 -
          60000000.0 * sc[2] * x210 + 15000000.0 * sc[2] * x215 -
          10000000.0 * sc[2] * x23 + 80000000.0 * sc[2] * x389 -
          15000000.0 * sc[2] * x404 + sc[3] * x1275 + sc[4] * x855 +
          sc[6] * x1271 + x1157 + x210 * x424 + x210 * x476 +
          80000000.0 * x777 * x95 +
          (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
           x120 * x476) *
            (x124 - x389) +
          (10000000.0 * sc[2] * x42) * (-x215 + x404 + (-x65) * (x124 - x389));
  J[30] = -sc[0] * x176 - sc[10] * x1161 - sc[11] * x1236 -
          500000.0 * sc[1] * x15 * x862 - 480000.0 * sc[2] * x1169 * x862 -
          15000000.0 * sc[2] * x219 + 15000000.0 * sc[2] * x283 -
          10000000.0 * sc[2] * x36 - 60000000.0 * sc[2] * x361 +
          80000000.0 * sc[2] * x413 - 80000000.0 * sc[2] * x421 -
          sc[4] * x1353 - 0.0357 * sc[5] * x1171 - sc[5] * x1350 -
          20000000.0 * sc[6] - 84300000.0 * sc[7] - sc[8] * x19 -
          sc[9] * x1140 * x1166 + x1157 + 10000000.0 * x244 +
          60000000.0 * x312 + x361 * x424 + x361 * x476 - 15000000.0 * x51 -
          80000000.0 * x55 + 60000000.0 * x776 + 10000000.0 * x900 +
          (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
           x120 * x476) *
            (-x413 + x421) +
          (10000000.0 * sc[2] * x42) * (x219 - x283 + (-x65) * (-x413 + x421));
  J[44] = sc[1] * x1275 - 60000000.0 * sc[2] * x275 -
          15000000.0 * sc[2] * x288 + 15000000.0 * sc[2] * x335 -
          10000000.0 * sc[2] * x381 + 80000000.0 * sc[2] * x427 -
          80000000.0 * sc[2] * x432 + 3612.0 * x1098 + 240000.0 * x1100 -
          240000.0 * x1102 - 3612.0 * x1152 + 240000.0 * x1169 * x466 +
          500000.0 * x1230 - 500000.0 * x1233 + x1322 + x1732 + x275 * x424 +
          x275 * x476 +
          (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
           x120 * x476) *
            (-x427 + x432) +
          (10000000.0 * sc[2] * x42) * (x288 - x335 + (-x65) * (-x427 + x432));
  J[58] = 10000000.0 * sc[11] * x237 + sc[1] * x855 -
          80000000.0 * sc[2] * x113 + 15000000.0 * sc[2] * x130 -
          sc[2] * x1353 - 15000000.0 * sc[2] * x337 -
          60000000.0 * sc[2] * x368 - 10000000.0 * sc[2] * x387 +
          80000000.0 * sc[2] * x437 + sc[7] * x1741 +
          30000000.0 * sc[9] * x290 + 500000.0 * x1068 * x15 + x1157 + x1739 +
          0.0714 * x1748 + x368 * x424 + x368 * x476 + x473 * x777 +
          (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
           x120 * x476) *
            (x113 - x437) +
          (10000000.0 * sc[2] * x42) * (-x130 + x337 + (-x65) * (x113 - x437));
  J[72] = -0.0357 * sc[2] * x1171 - sc[2] * x1350 - 15000000.0 * sc[2] * x341 +
          15000000.0 * sc[2] * x343 - 60000000.0 * sc[2] * x369 -
          10000000.0 * sc[2] * x388 - 80000000.0 * sc[2] * x456 +
          80000000.0 * sc[2] * x464 + 3612.0 * x1098 + 3696000.0 * x1100 -
          3696000.0 * x1102 - 3612.0 * x1152 + 3000000.0 * x1230 -
          3000000.0 * x1233 + x369 * x424 + x369 * x476 +
          (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
           x120 * x476) *
            (x456 - x464) +
          (10000000.0 * sc[2] * x42) * (x341 - x343 + (-x65) * (x456 - x464));
  J[86] = sc[1] * x1271 - 10000000.0 * sc[2] * x223 -
          60000000.0 * sc[2] * x279 + 80000000.0 * sc[2] * x478 -
          15000000.0 * sc[2] * x486 - 80000000.0 * sc[2] * x487 +
          15000000.0 * sc[2] * x84 - 20000000.0 * sc[2] + x1157 + x279 * x424 +
          x279 * x476 +
          (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
           x120 * x476) *
            (-x478 + x487) +
          (10000000.0 * sc[2] * x42) * (x486 - x84 + (-x65) * (-x478 + x487));
  J[100] = -80000000.0 * sc[2] * x316 - 60000000.0 * sc[2] * x377 -
           10000000.0 * sc[2] * x390 + 80000000.0 * sc[2] * x490 -
           15000000.0 * sc[2] * x495 + 15000000.0 * sc[2] * x84 -
           84300000.0 * sc[2] + sc[4] * x1741 + x1157 + x377 * x424 +
           x377 * x476 +
           (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
            x120 * x476) *
             (x316 - x490) +
           (10000000.0 * sc[2] * x42) * (x495 - x84 + (-x65) * (x316 - x490));
  J[114] = -sc[2] * x19 - 10000000.0 * sc[2] * x203 -
           15000000.0 * sc[2] * x346 + 15000000.0 * sc[2] * x349 -
           60000000.0 * sc[2] * x380 + 80000000.0 * sc[2] * x501 -
           80000000.0 * sc[2] * x507 + 1204.0 * x1098 + 480000.0 * x1100 -
           480000.0 * x1102 - 1204.0 * x1152 + 1000000.0 * x1230 -
           1000000.0 * x1233 + x380 * x424 + x380 * x476 +
           (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
            x120 * x476) *
             (-x501 + x507) +
           (10000000.0 * sc[2] * x42) * (x346 - x349 + (-x65) * (-x501 + x507));
  J[128] = 15000000.0 * sc[0] * x272 - sc[2] * x1140 * x1166 -
           80000000.0 * sc[2] * x122 + 80000000.0 * sc[2] * x157 -
           10000000.0 * sc[2] * x205 - 15000000.0 * sc[2] * x353 +
           15000000.0 * sc[2] * x354 - 60000000.0 * sc[2] * x73 +
           30000000.0 * sc[4] * x290 + 903.0 * x1098 + 420000.0 * x1100 -
           420000.0 * x1102 - 903.0 * x1152 + 750000.0 * x1230 -
           750000.0 * x1233 + x1770 + x424 * x73 + x476 * x73 +
           (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
            x120 * x476) *
             (x122 - x157) +
           (10000000.0 * sc[2] * x42) * (x353 - x354 + (-x65) * (x122 - x157));
  J[142] = 30000000.0 * sc[1] * x294 - sc[2] * x1161 +
           80000000.0 * sc[2] * x145 - 80000000.0 * sc[2] * x153 -
           60000000.0 * sc[2] * x180 - 10000000.0 * sc[2] * x203 -
           15000000.0 * sc[2] * x33 + 15000000.0 * sc[2] * x359 +
           2107.0 * x1098 + 864000.0 * x1100 - 864000.0 * x1102 +
           x1122 * x1166 - 2107.0 * x1152 + 1000000.0 * x1230 -
           1000000.0 * x1233 + x180 * x424 + x180 * x476 +
           (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
            x120 * x476) *
             (-x145 + x153) +
           (10000000.0 * sc[2] * x42) * (x33 - x359 + (-x65) * (-x145 + x153));
  J[156] = sc[1] * x1308 - sc[2] * x1236 + 80000000.0 * sc[2] * x158 -
           80000000.0 * sc[2] * x187 - 15000000.0 * sc[2] * x191 -
           60000000.0 * sc[2] * x347 - 10000000.0 * sc[2] * x362 +
           15000000.0 * sc[2] * x84 + 10000000.0 * sc[4] * x237 + x1157 +
           x347 * x424 + x347 * x476 +
           (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
            x120 * x476) *
             (-x158 + x187) +
           (10000000.0 * sc[2] * x42) * (x191 - x84 + (-x65) * (-x158 + x187));
  J[170] = -60000000.0 * sc[2] * x115 + 80000000.0 * sc[2] * x166 -
           80000000.0 * sc[2] * x186 - 10000000.0 * sc[2] * x40 -
           15000000.0 * sc[2] * x54 + 15000000.0 * sc[2] * x58 + x115 * x424 +
           x115 * x476 + x1157 +
           (60000000.0 * sc[2] * x120 + 15000000.0 * sc[2] * x65 - x120 * x424 -
            x120 * x476) *
             (-x166 + x186) +
           (10000000.0 * sc[2] * x42) * (x54 - x58 + (-x65) * (-x166 + x186));
  J[3] = -sc[3] * x165 - 40000000.0 * sc[3] * x197 + 40000000.0 * sc[3] * x201 +
         x1084 - 288000.0 * x1100 + 288000.0 * x1102 - x150 * x181 +
         x1794 * x336 - x1794 * x371 + x181 * x485 + x181 * x505 - x311 * x87 +
         (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
           (-x336 + x371) +
         (x42 * x87) * (x197 - x201 + (-x65) * (-x336 + x371));
  J[17] = 40000000.0 * sc[3] * x215 - 40000000.0 * sc[3] * x404 + sc[6] * x332 +
          x1084 - x124 * x1794 + x1246 + x1290 - x150 * x210 + x1794 * x389 +
          x1810 + x210 * x485 + x210 * x505 - x23 * x87 +
          (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
            (x124 - x389) +
          (x42 * x87) * (-x215 + x404 + (-x65) * (x124 - x389));
  J[31] = sc[10] * x1161 + 240000.0 * sc[2] * x1169 * x862 -
          40000000.0 * sc[3] * x219 + 40000000.0 * sc[3] * x283 +
          sc[4] * x1353 + 20000000.0 * sc[6] + x1084 - x150 * x361 +
          x1794 * x413 - x1794 * x421 + x1810 - x36 * x87 + x361 * x485 +
          x361 * x505 +
          (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
            (-x413 + x421) +
          (x42 * x87) * (x219 - x283 + (-x65) * (-x413 + x421));
  J[45] = -sc[0] * x165 - sc[11] * x1844 - 40000000.0 * sc[3] * x288 +
          40000000.0 * sc[3] * x335 - sc[5] * x1824 - sc[7] * x1838 -
          sc[8] * x66 - 18000000.0 * x1155 * exp(-452.89758014888923 * invT) -
          120000.0 * x1169 * x466 - x1322 + x1395 - x150 * x275 - x1732 +
          x1794 * x427 - x1794 * x432 + x1810 + x275 * x485 + x275 * x505 -
          x381 * x87 - 40000000.0 * x51 -
          13200000.0 * x55 * exp(-754.82930024814868 * invT) -
          7600000.0 * x777 * exp(-201.28781339950632 * invT) +
          (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
            (-x427 + x432) +
          (x42 * x87) * (x288 - x335 + (-x65) * (-x427 + x432));
  J[59] = sc[11] * x1855 + sc[2] * x1353 + 40000000.0 * sc[3] * x130 -
          40000000.0 * sc[3] * x337 + 28000000.0 * sc[9] * x255 * x257 + x1084 -
          x113 * x1794 - x150 * x368 - x1739 + x1794 * x437 + x1810 + x1853 +
          x329 * x777 + x368 * x485 + x368 * x505 - x387 * x87 +
          (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
            (x113 - x437) +
          (x42 * x87) * (-x130 + x337 + (-x65) * (x113 - x437));
  J[73] = refC * sc[6] * x1464 - sc[3] * x1824 - 40000000.0 * sc[3] * x341 +
          40000000.0 * sc[3] * x343 + 12000000.0 * sc[9] * x252 -
          x1074 * x1287 - 1848000.0 * x1100 + 1848000.0 * x1102 - x150 * x369 -
          x1794 * x456 + x1794 * x464 + x369 * x485 + x369 * x505 - x388 * x87 +
          (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
            (x456 - x464) +
          (x42 * x87) * (x341 - x343 + (-x65) * (x456 - x464));
  J[87] = sc[11] * x1882 + sc[1] * x332 + 20000000.0 * sc[2] -
          40000000.0 * sc[3] * x486 + 40000000.0 * sc[3] * x84 +
          1000000.0 * sc[7] + sc[9] * x277 + x1084 - x150 * x279 + x1507 +
          x1794 * x478 - x1794 * x487 + x1810 + x1874 - x223 * x87 +
          x279 * x485 + x279 * x505 + x53 * x777 +
          (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
            (-x478 + x487) +
          (x42 * x87) * (x486 - x84 + (-x65) * (-x478 + x487));
  J[101] =
    -sc[3] * x1838 - 40000000.0 * sc[3] * x495 + 40000000.0 * sc[3] * x84 +
    1000000.0 * sc[6] + x1084 - x150 * x377 - x1794 * x316 + x1794 * x490 +
    x1810 + x377 * x485 + x377 * x505 - x390 * x87 +
    (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
      (x316 - x490) +
    (x42 * x87) * (x495 - x84 + (-x65) * (x316 - x490));
  J[115] =
    -40000000.0 * sc[3] * x346 + 40000000.0 * sc[3] * x349 - sc[3] * x66 +
    x1084 - 240000.0 * x1100 + 240000.0 * x1102 - x150 * x380 + x1794 * x501 -
    x1794 * x507 - x203 * x87 + x380 * x485 + x380 * x505 +
    (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
      (-x501 + x507) +
    (x42 * x87) * (x346 - x349 + (-x65) * (-x501 + x507));
  J[129] =
    -40000000.0 * sc[3] * x353 + 40000000.0 * sc[3] * x354 +
    28000000.0 * sc[4] * x255 * x257 + 12000000.0 * sc[5] * x252 +
    sc[6] * x277 - 2100000.0 * x1074 * x1076 + 2100000.0 * x1082 -
    210000.0 * x1100 + 210000.0 * x1102 - x122 * x1794 - x150 * x73 +
    x157 * x1794 - x1770 - x205 * x87 + x485 * x73 + x505 * x73 +
    (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
      (x122 - x157) +
    (x42 * x87) * (x353 - x354 + (-x65) * (x122 - x157));
  J[143] =
    sc[2] * x1161 - 40000000.0 * sc[3] * x33 + 40000000.0 * sc[3] * x359 -
    4200000.0 * x1074 * x1076 + 4200000.0 * x1082 - 432000.0 * x1100 +
    432000.0 * x1102 + x145 * x1794 - x150 * x180 - x153 * x1794 + x180 * x485 +
    x180 * x505 - x203 * x87 +
    (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
      (-x145 + x153) +
    (x42 * x87) * (x33 - x359 + (-x65) * (-x145 + x153));
  J[157] =
    -sc[3] * x1844 - 40000000.0 * sc[3] * x191 + 40000000.0 * sc[3] * x84 +
    sc[4] * x1855 + sc[6] * x1882 + x1084 - x150 * x347 + x158 * x1794 -
    x1794 * x187 + x1810 + x347 * x485 + x347 * x505 - x362 * x87 +
    (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
      (-x158 + x187) +
    (x42 * x87) * (x191 - x84 + (-x65) * (-x158 + x187));
  J[171] =
    375000000.0 * refC * sc[6] * x1392 - 40000000.0 * sc[3] * x54 +
    40000000.0 * sc[3] * x58 - 375000000.0 * x1074 * x1281 - x115 * x150 +
    x115 * x485 + x115 * x505 + x166 * x1794 - x1794 * x186 + x1810 -
    x40 * x87 +
    (40000000.0 * sc[3] * x65 + x120 * x150 - x120 * x485 - x120 * x505) *
      (-x166 + x186) +
    (x42 * x87) * (x54 - x58 + (-x65) * (-x166 + x186));
  J[4] = 30000000.0 * sc[2] * x181 + 10000000.0 * sc[2] * x311 -
         50000000.0 * sc[4] * x181 - 30000000.0 * sc[4] * x197 +
         30000000.0 * sc[4] * x201 - 5000000.0 * sc[4] * x311 +
         20000000.0 * sc[4] * x336 - 20000000.0 * sc[4] * x371 -
         20000000.0 * sc[6] * x336 + 20000000.0 * sc[6] * x371 + x1093 -
         1000000.0 * x1230 + 1000000.0 * x1233 - x1794 * x336 + x1794 * x371 -
         x181 * x476 - x181 * x505 + x181 * x79 + x1963 - x28 +
         (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
          50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
          x120 * x505 - x120 * x79 - x38 * x65) *
           (-x336 + x371) +
         (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
          5000000.0 * sc[4] * x42) *
           (x197 - x201 + (-x65) * (-x336 + x371));
  J[18] = sc[10] * x1263 + 30000000.0 * sc[11] * x265 +
          20000000.0 * sc[11] * x323 + 500000.0 * sc[2] * x15 * x862 +
          30000000.0 * sc[2] * x210 + 10000000.0 * sc[2] * x23 + sc[3] * x1275 -
          20000000.0 * sc[4] * x124 - 50000000.0 * sc[4] * x210 +
          30000000.0 * sc[4] * x215 - 5000000.0 * sc[4] * x23 +
          20000000.0 * sc[4] * x389 - 30000000.0 * sc[4] * x404 + sc[5] * x857 +
          20000000.0 * sc[6] * x124 - 20000000.0 * sc[6] * x389 +
          268000000.0 * sc[6] * exp(-319.5444037717163 * invT) + x124 * x1794 -
          x1246 + x1299 - x1794 * x389 + x1967 + x1973 - x210 * x476 -
          x210 * x505 + x210 * x79 +
          (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
           50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
           x120 * x505 - x120 * x79 - x38 * x65) *
            (x124 - x389) +
          (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
           5000000.0 * sc[4] * x42) *
            (-x215 + x404 + (-x65) * (x124 - x389));
  J[32] = sc[0] * x176 + sc[11] * x1236 + 500000.0 * sc[1] * x15 * x862 +
          28000000.0 * sc[3] * x219 - 28000000.0 * sc[3] * x283 -
          sc[4] * x1353 - 30000000.0 * sc[4] * x219 +
          30000000.0 * sc[4] * x283 - 5000000.0 * sc[4] * x36 -
          50000000.0 * sc[4] * x361 + 20000000.0 * sc[4] * x413 -
          20000000.0 * sc[4] * x421 + 0.0714 * sc[5] * x1171 +
          20000000.0 * sc[6] + x1366 - x1794 * x413 + x1794 * x421 + x1967 +
          x1985 + x1989 - x361 * x476 - x361 * x505 +
          (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
           50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
           x120 * x505 - x120 * x79 - x38 * x65) *
            (-x413 + x421) +
          (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
           5000000.0 * sc[4] * x42) *
            (x219 - x283 + (-x65) * (-x413 + x421));
  J[46] = sc[1] * x1275 + 30000000.0 * sc[2] * x275 +
          28000000.0 * sc[3] * x288 - 28000000.0 * sc[3] * x335 -
          50000000.0 * sc[4] * x275 - 30000000.0 * sc[4] * x288 +
          30000000.0 * sc[4] * x335 - 5000000.0 * sc[4] * x381 +
          20000000.0 * sc[4] * x427 - 20000000.0 * sc[4] * x432 +
          sc[5] * x1824 - x1732 - x1794 * x427 + x1794 * x432 + x1967 + x1996 +
          x2000 - x275 * x476 - x275 * x505 + 28000000.0 * x51 +
          13200000.0 * x55 * exp(-754.82930024814868 * invT) +
          (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
           50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
           x120 * x505 - x120 * x79 - x38 * x65) *
            (-x427 + x432) +
          (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
           5000000.0 * sc[4] * x42) *
            (x288 - x335 + (-x65) * (-x427 + x432));
  J[60] = -sc[10] * x2014 - sc[2] * x1353 + 30000000.0 * sc[2] * x368 -
          20000000.0 * sc[4] * x113 + 30000000.0 * sc[4] * x130 -
          30000000.0 * sc[4] * x337 - 50000000.0 * sc[4] * x368 -
          5000000.0 * sc[4] * x387 + 20000000.0 * sc[4] * x437 -
          28000000.0 * sc[9] * x255 * x257 - 30000000.0 * sc[9] * x290 -
          500000.0 * x1068 * x15 + x113 * x1794 - x1404 - 536000000.0 * x1406 +
          x1434 - x1739 - 0.1428 * x1748 - x1794 * x437 - x1853 + x1967 -
          x2004 + x2025 + x2032 + 5000000.0 * x244 + 50000000.0 * x312 -
          x329 * x777 - x368 * x476 - x368 * x505 - x473 * x777 -
          30000000.0 * x51 - 20000000.0 * x55 + 50000000.0 * x776 +
          5000000.0 * x900 - x931 +
          (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
           50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
           x120 * x505 - x120 * x79 - x38 * x65) *
            (x113 - x437) +
          (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
           5000000.0 * sc[4] * x42) *
            (-x130 + x337 + (-x65) * (x113 - x437));
  J[74] = 5000000.0 * sc[11] * x225 + sc[1] * x857 + 0.0714 * sc[2] * x1171 +
          30000000.0 * sc[2] * x369 + sc[3] * x1824 -
          30000000.0 * sc[4] * x341 + 30000000.0 * sc[4] * x343 -
          50000000.0 * sc[4] * x369 - 5000000.0 * sc[4] * x388 -
          20000000.0 * sc[4] * x456 + 20000000.0 * sc[4] * x464 + sc[7] * x45 +
          50000000.0 * sc[9] * x298 - 3000000.0 * x1230 + 3000000.0 * x1233 +
          x1485 + x1794 * x456 - x1794 * x464 + x2046 + x2051 - x369 * x476 -
          x369 * x505 +
          (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
           50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
           x120 * x505 - x120 * x79 - x38 * x65) *
            (x456 - x464) +
          (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
           5000000.0 * sc[4] * x42) *
            (x341 - x343 + (-x65) * (x456 - x464));
  J[88] = 268000000.0 * sc[1] * exp(-319.5444037717163 * invT) +
          30000000.0 * sc[2] * x279 + 20000000.0 * sc[2] +
          28000000.0 * sc[3] * x486 - 5000000.0 * sc[4] * x223 -
          50000000.0 * sc[4] * x279 + 20000000.0 * sc[4] * x478 -
          30000000.0 * sc[4] * x486 - 20000000.0 * sc[4] * x487 +
          30000000.0 * sc[4] * x84 + sc[9] * x2055 + x1511 - x1794 * x478 +
          x1794 * x487 - x1874 + x1967 + x2063 + x2068 - x279 * x476 -
          x279 * x505 +
          (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
           50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
           x120 * x505 - x120 * x79 - x38 * x65) *
            (-x478 + x487) +
          (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
           5000000.0 * sc[4] * x42) *
            (x486 - x84 + (-x65) * (-x478 + x487));
  J[102] = 30000000.0 * sc[2] * x377 + 28000000.0 * sc[3] * x495 -
           20000000.0 * sc[4] * x316 - 50000000.0 * sc[4] * x377 -
           5000000.0 * sc[4] * x390 + 20000000.0 * sc[4] * x490 -
           30000000.0 * sc[4] * x495 + 30000000.0 * sc[4] * x84 + sc[5] * x45 +
           x1511 + x1794 * x316 - x1794 * x490 + x1967 + x2076 + x2082 -
           x377 * x476 - x377 * x505 - x38 * x84 +
           (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
            50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
            x120 * x505 - x120 * x79 - x38 * x65) *
             (x316 - x490) +
           (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
            5000000.0 * sc[4] * x42) *
             (x495 - x84 + (-x65) * (x316 - x490));
  J[116] = 12000000.0 * sc[1] * x203 + 10000000.0 * sc[2] * x203 +
           30000000.0 * sc[2] * x380 + 28000000.0 * sc[3] * x346 -
           28000000.0 * sc[3] * x349 - 5000000.0 * sc[4] * x203 -
           30000000.0 * sc[4] * x346 + 30000000.0 * sc[4] * x349 -
           50000000.0 * sc[4] * x380 + 20000000.0 * sc[4] * x501 -
           20000000.0 * sc[4] * x507 - 20000000.0 * sc[6] * x501 +
           20000000.0 * sc[6] * x507 - 44000000000.0 * x1088 +
           44000000000.0 * x1091 - 1000000.0 * x1230 + 1000000.0 * x1233 -
           x1794 * x501 + x1794 * x507 - x2083 + x2097 - x380 * x476 -
           x380 * x505 + x380 * x79 +
           (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
            50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
            x120 * x505 - x120 * x79 - x38 * x65) *
             (-x501 + x507) +
           (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
            5000000.0 * sc[4] * x42) *
             (x346 - x349 + (-x65) * (-x501 + x507));
  J[130] = 10000000.0 * sc[2] * x205 + 30000000.0 * sc[2] * x73 +
           28000000.0 * sc[3] * x353 - 28000000.0 * sc[3] * x354 -
           20000000.0 * sc[4] * x122 + 20000000.0 * sc[4] * x157 -
           5000000.0 * sc[4] * x205 - 28000000.0 * sc[4] * x255 * x257 -
           30000000.0 * sc[4] * x290 - 30000000.0 * sc[4] * x353 +
           30000000.0 * sc[4] * x354 - 50000000.0 * sc[4] * x73 +
           50000000.0 * sc[5] * x298 + 20000000.0 * sc[6] * x122 -
           20000000.0 * sc[6] * x157 + sc[6] * x2055 + x122 * x1794 -
           750000.0 * x1230 + 750000.0 * x1233 + x1343 - x1562 - x157 * x1794 +
           x2107 - x476 * x73 - x505 * x73 + x73 * x79 +
           (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
            50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
            x120 * x505 - x120 * x79 - x38 * x65) *
             (x122 - x157) +
           (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
            5000000.0 * sc[4] * x42) *
             (x353 - x354 + (-x65) * (x122 - x157));
  J[144] = sc[1] * x1263 + 12000000.0 * sc[1] * x203 +
           30000000.0 * sc[2] * x180 + 10000000.0 * sc[2] * x203 +
           28000000.0 * sc[3] * x33 - 28000000.0 * sc[3] * x359 +
           20000000.0 * sc[4] * x145 - 20000000.0 * sc[4] * x153 -
           50000000.0 * sc[4] * x180 - sc[4] * x2014 -
           5000000.0 * sc[4] * x203 - 30000000.0 * sc[4] * x33 +
           30000000.0 * sc[4] * x359 - 20000000.0 * sc[6] * x145 +
           20000000.0 * sc[6] * x153 - 1000000.0 * x1230 + 1000000.0 * x1233 +
           x1343 - x145 * x1794 - x145 * x1958 + x153 * x1794 + x153 * x1958 -
           x180 * x476 - x180 * x505 + x180 * x79 + x33 * x38 - x359 * x38 +
           (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
            50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
            x120 * x505 - x120 * x79 - x38 * x65) *
             (-x145 + x153) +
           (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
            5000000.0 * sc[4] * x42) *
             (x33 - x359 + (-x65) * (-x145 + x153));
  J[158] = 30000000.0 * sc[1] * x265 + 20000000.0 * sc[1] * x323 +
           12000000.0 * sc[1] * x362 + sc[2] * x1236 +
           30000000.0 * sc[2] * x347 + 28000000.0 * sc[3] * x191 +
           20000000.0 * sc[4] * x158 - 20000000.0 * sc[4] * x187 -
           30000000.0 * sc[4] * x191 - 50000000.0 * sc[4] * x347 -
           5000000.0 * sc[4] * x362 + 30000000.0 * sc[4] * x84 +
           5000000.0 * sc[5] * x225 + x1511 - x158 * x1794 - x158 * x1958 +
           x1794 * x187 + x187 * x1958 + x191 * x38 + x1967 + x2137 -
           x347 * x476 - x347 * x505 - x38 * x84 +
           (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
            50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
            x120 * x505 - x120 * x79 - x38 * x65) *
             (-x158 + x187) +
           (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
            5000000.0 * sc[4] * x42) *
             (x191 - x84 + (-x65) * (-x158 + x187));
  J[172] = 30000000.0 * sc[2] * x115 + 10000000.0 * sc[2] * x40 +
           28000000.0 * sc[3] * x54 - 28000000.0 * sc[3] * x58 -
           50000000.0 * sc[4] * x115 + 20000000.0 * sc[4] * x166 -
           20000000.0 * sc[4] * x186 - 5000000.0 * sc[4] * x40 -
           30000000.0 * sc[4] * x54 + 30000000.0 * sc[4] * x58 -
           20000000.0 * sc[6] * x166 + 20000000.0 * sc[6] * x186 - x115 * x476 -
           x115 * x505 + x115 * x79 - x166 * x1794 + x1794 * x186 + x1967 +
           x2148 +
           (-30000000.0 * sc[2] * x120 - 28000000.0 * sc[3] * x65 +
            50000000.0 * sc[4] * x120 + 30000000.0 * sc[4] * x65 + x120 * x476 +
            x120 * x505 - x120 * x79 - x38 * x65) *
             (-x166 + x186) +
           (-12000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 +
            5000000.0 * sc[4] * x42) *
             (x54 - x58 + (-x65) * (-x166 + x186));
  J[5] = 6000000.0 * sc[1] * x311 + 12000000.0 * sc[3] * x197 -
         12000000.0 * sc[3] * x201 + 50000000.0 * sc[4] * x181 +
         5000000.0 * sc[4] * x311 + 16060000000.0 * x1088 -
         16060000000.0 * x1091 - x181 * x79 + x1958 * x336 - x1958 * x371 -
         x197 * x38 - x197 * x426 + x201 * x38 + x201 * x426 + x28 +
         (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
          x38 * x65 + x426 * x65) *
           (-x336 + x371) +
         (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
           (x197 - x201 + (-x65) * (-x336 + x371));
  J[19] = 6000000.0 * sc[1] * x23 - 12000000.0 * sc[3] * x215 +
          12000000.0 * sc[3] * x404 + sc[4] * x1297 * x878 +
          50000000.0 * sc[4] * x210 + 5000000.0 * sc[4] * x23 - sc[5] * x857 +
          sc[6] * x1271 - x124 * x1958 + x1958 * x389 - x210 * x79 + x2149 +
          x215 * x38 + x215 * x426 - 6000000.0 * x244 - x38 * x404 -
          x404 * x426 - 6000000.0 * x900 +
          (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
           x38 * x65 + x426 * x65) *
            (x124 - x389) +
          (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
            (-x215 + x404 + (-x65) * (x124 - x389));
  J[33] = 6000000.0 * sc[1] * x36 + 12000000.0 * sc[3] * x219 -
          12000000.0 * sc[3] * x283 + 5000000.0 * sc[4] * x36 +
          50000000.0 * sc[4] * x361 - 0.0357 * sc[5] * x1171 - sc[5] * x1350 +
          x1958 * x413 - x1958 * x421 + x2149 - x219 * x38 - x219 * x426 +
          x283 * x38 + x283 * x426 - x361 * x79 +
          (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
           x38 * x65 + x426 * x65) *
            (-x413 + x421) +
          (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
            (x219 - x283 + (-x65) * (-x413 + x421));
  J[47] = 6000000.0 * sc[1] * x381 + 12000000.0 * sc[3] * x288 -
          12000000.0 * sc[3] * x335 + 50000000.0 * sc[4] * x275 +
          5000000.0 * sc[4] * x381 - sc[5] * x1824 + x1958 * x427 -
          x1958 * x432 + x2149 - x275 * x79 - x288 * x38 - x288 * x426 +
          x335 * x38 + x335 * x426 + 12000000.0 * x51 +
          (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
           x38 * x65 + x426 * x65) *
            (-x427 + x432) +
          (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
            (x288 - x335 + (-x65) * (-x427 + x432));
  J[61] = sc[11] * x2028 + sc[1] * x1297 * x878 + 6000000.0 * sc[1] * x387 -
          12000000.0 * sc[3] * x130 + 12000000.0 * sc[3] * x337 +
          50000000.0 * sc[4] * x368 + 5000000.0 * sc[4] * x387 + sc[7] * x2020 +
          25010000.0 * sc[7] - x113 * x1958 + x130 * x38 + x130 * x426 +
          0.0714 * x1748 + x1853 + x1958 * x437 + x2004 + x2149 -
          5000000.0 * x244 - 50000000.0 * x312 - x337 * x38 - x337 * x426 -
          x368 * x79 - 50000000.0 * x776 - 5000000.0 * x900 + x931 +
          (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
           x38 * x65 + x426 * x65) *
            (x113 - x437) +
          (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
            (-x130 + x337 + (-x65) * (x113 - x437));
  J[75] = -refC * x1090 * x1297 - 5000000.0 * sc[11] * x225 +
          6000000.0 * sc[1] * x388 - sc[1] * x857 - 0.0357 * sc[2] * x1171 -
          sc[2] * x1350 - sc[3] * x1824 + 12000000.0 * sc[3] * x341 -
          12000000.0 * sc[3] * x343 + 50000000.0 * sc[4] * x369 +
          5000000.0 * sc[4] * x388 - sc[7] * x45 - 12000000.0 * sc[9] * x252 -
          50000000.0 * sc[9] * x298 + 80300000000.0 * x1088 -
          80300000000.0 * x1091 - x169 * x777 - x1957 * x55 - x1958 * x456 +
          x1958 * x464 - 6000000.0 * x3 * x51 - x341 * x38 - x341 * x426 +
          x343 * x38 + x343 * x426 - x369 * x79 - 25010000.0 * x47 * x51 +
          (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
           x38 * x65 + x426 * x65) *
            (x456 - x464) +
          (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
            (x341 - x343 + (-x65) * (x456 - x464));
  J[89] = sc[1] * x1271 + 6000000.0 * sc[1] * x223 + 12000000.0 * sc[3] * x486 +
          5000000.0 * sc[4] * x223 + 50000000.0 * sc[4] * x279 + x1874 +
          x1958 * x478 - x1958 * x487 + x2155 - x279 * x79 - x38 * x486 -
          x426 * x486 +
          (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
           x38 * x65 + x426 * x65) *
            (-x478 + x487) +
          (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
            (x486 - x84 + (-x65) * (-x478 + x487));
  J[103] = 6000000.0 * sc[1] * x390 + 12000000.0 * sc[3] * x495 +
           sc[4] * x2020 + 50000000.0 * sc[4] * x377 +
           5000000.0 * sc[4] * x390 + 25010000.0 * sc[4] - sc[5] * x45 -
           x1958 * x316 + x1958 * x490 + x2155 - x377 * x79 - x38 * x495 -
           x426 * x495 +
           (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
            x38 * x65 + x426 * x65) *
             (x316 - x490) +
           (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
             (x495 - x84 + (-x65) * (x316 - x490));
  J[117] = 6000000.0 * sc[1] * x203 + 12000000.0 * sc[3] * x346 -
           12000000.0 * sc[3] * x349 + 5000000.0 * sc[4] * x203 +
           50000000.0 * sc[4] * x380 + 44000000000.0 * x1088 -
           44000000000.0 * x1091 + x1958 * x501 - x1958 * x507 + x2083 -
           x346 * x38 - x346 * x426 + x349 * x38 + x349 * x426 - x380 * x79 +
           (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
            x38 * x65 + x426 * x65) *
             (-x501 + x507) +
           (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
             (x346 - x349 + (-x65) * (-x501 + x507));
  J[131] = 6000000.0 * sc[1] * x205 + 12000000.0 * sc[3] * x353 -
           12000000.0 * sc[3] * x354 + 5000000.0 * sc[4] * x205 +
           50000000.0 * sc[4] * x73 - 12000000.0 * sc[5] * x252 -
           50000000.0 * sc[5] * x298 - x122 * x1958 + x157 * x1958 + x2149 -
           x353 * x38 - x353 * x426 + x354 * x38 + x354 * x426 - x73 * x79 +
           (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
            x38 * x65 + x426 * x65) *
             (x122 - x157) +
           (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
             (x353 - x354 + (-x65) * (x122 - x157));
  J[145] = 6000000.0 * sc[1] * x203 + 12000000.0 * sc[3] * x33 -
           12000000.0 * sc[3] * x359 + 50000000.0 * sc[4] * x180 +
           5000000.0 * sc[4] * x203 + x145 * x1958 - x153 * x1958 - x180 * x79 +
           x2149 - x33 * x38 - x33 * x426 + x359 * x38 + x359 * x426 +
           (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
            x38 * x65 + x426 * x65) *
             (-x145 + x153) +
           (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
             (x33 - x359 + (-x65) * (-x145 + x153));
  J[159] = 6000000.0 * sc[1] * x362 + 12000000.0 * sc[3] * x191 +
           sc[4] * x2028 + 50000000.0 * sc[4] * x347 +
           5000000.0 * sc[4] * x362 - 5000000.0 * sc[5] * x225 + x158 * x1958 -
           x187 * x1958 - x191 * x38 - x191 * x426 + x2155 - x347 * x79 +
           (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
            x38 * x65 + x426 * x65) *
             (-x158 + x187) +
           (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
             (x191 - x84 + (-x65) * (-x158 + x187));
  J[173] = 6000000.0 * sc[1] * x40 + 12000000.0 * sc[3] * x54 -
           12000000.0 * sc[3] * x58 + 50000000.0 * sc[4] * x115 +
           5000000.0 * sc[4] * x40 - x115 * x79 + x166 * x1958 - x186 * x1958 +
           x2149 - x38 * x54 + x38 * x58 - x426 * x54 + x426 * x58 +
           (-12000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 + x120 * x79 +
            x38 * x65 + x426 * x65) *
             (-x166 + x186) +
           (-6000000.0 * sc[1] * x42 - 5000000.0 * sc[4] * x42) *
             (x54 - x58 + (-x65) * (-x166 + x186));
  J[6] = sc[3] * x165 + 20000000.0 * sc[6] * x336 - 20000000.0 * sc[6] * x371 +
         x150 * x181 - x181 * x485 + x2160 + x311 * x87 +
         (-x120 * x150 + x120 * x485) * (-x336 + x371) +
         (-x42 * x87) * (x197 - x201 + (-x65) * (-x336 + x371));
  J[20] = 375000000.0 * sc[12] * sc[3] * x1281 +
          300000000.0 * ((sc[3]) * (sc[3])) * x1281 + sc[3] * sc[5] * x1287 +
          2800000.0 * sc[3] * x1076 * x1277 - 20000000.0 * sc[6] * x124 +
          20000000.0 * sc[6] * x389 + x1273 + x150 * x210 - x210 * x485 +
          x2160 + x23 * x87 + (-x120 * x150 + x120 * x485) * (x124 - x389) +
          (-x42 * x87) * (-x215 + x404 + (-x65) * (x124 - x389));
  J[34] = sc[5] * x1350 + 20000000.0 * sc[6] * x413 -
          20000000.0 * sc[6] * x421 - 20000000.0 * sc[6] + x150 * x361 + x2160 +
          x36 * x87 - x361 * x485 +
          (-x120 * x150 + x120 * x485) * (-x413 + x421) +
          (-x42 * x87) * (x219 - x283 + (-x65) * (-x413 + x421));
  J[48] = -300000000.0 * refC * sc[6] * x1392 + sc[0] * x165 + sc[11] * x1844 +
          375000000.0 * sc[12] * sc[1] * x1281 + sc[1] * sc[5] * x1287 +
          2800000.0 * sc[1] * x1076 * x1277 + sc[5] * x1824 +
          20000000.0 * sc[6] * x427 - 20000000.0 * sc[6] * x432 + sc[8] * x66 +
          600000000.0 * x1074 * x1281 +
          18000000.0 * x1155 * exp(-452.89758014888923 * invT) + x150 * x275 +
          x1732 - x275 * x485 + x381 * x87 +
          7600000.0 * x777 * exp(-201.28781339950632 * invT) +
          (-x120 * x150 + x120 * x485) * (-x427 + x432) +
          (-x42 * x87) * (x288 - x335 + (-x65) * (-x427 + x432));
  J[62] = sc[10] * x2014 + 20000000.0 * sc[11] * x319 -
          20000000.0 * sc[6] * x113 + 20000000.0 * sc[6] * x437 +
          268000000.0 * x1406 + x150 * x368 + x1739 - x1853 + x2160 -
          x368 * x485 + x387 * x87 +
          (-x120 * x150 + x120 * x485) * (x113 - x437) +
          (-x42 * x87) * (-x130 + x337 + (-x65) * (x113 - x437));
  J[76] = -refC * sc[6] * x1464 + sc[2] * x1350 + sc[3] * x1824 -
          20000000.0 * sc[6] * x456 + 20000000.0 * sc[6] * x464 +
          x1074 * x1287 + x150 * x369 - x369 * x485 + x388 * x87 +
          (-x120 * x150 + x120 * x485) * (x456 - x464) +
          (-x42 * x87) * (x341 - x343 + (-x65) * (x456 - x464));
  J[90] = -375000000.0 * refC * sc[12] * x1392 -
          300000000.0 * refC * sc[3] * x1392 - refC * sc[5] * x1464 -
          2800000.0 * refC * x1277 * exp(-g_RT[1] - 0.86 * logT - x103) -
          sc[11] * x1882 - 20000000.0 * sc[2] + 20000000.0 * sc[6] * x478 -
          20000000.0 * sc[6] * x487 - 1000000.0 * sc[7] - sc[9] * x2055 -
          sc[9] * x277 + x1150 + x150 * x279 - x1874 + x2160 + x223 * x87 -
          x279 * x485 - x53 * x777 - 20000000.0 * x55 +
          (-x120 * x150 + x120 * x485) * (-x478 + x487) +
          (-x42 * x87) * (x486 - x84 + (-x65) * (-x478 + x487));
  J[104] = -20000000.0 * sc[6] * x316 + 20000000.0 * sc[6] * x490 -
           1000000.0 * sc[6] + x150 * x377 + x2160 - x377 * x485 + x390 * x87 +
           (-x120 * x150 + x120 * x485) * (x316 - x490) +
           (-x42 * x87) * (x495 - x84 + (-x65) * (x316 - x490));
  J[118] = sc[3] * x66 + 20000000.0 * sc[6] * x501 - 20000000.0 * sc[6] * x507 +
           x150 * x380 + x203 * x87 + x2160 - x380 * x485 +
           (-x120 * x150 + x120 * x485) * (-x501 + x507) +
           (-x42 * x87) * (x346 - x349 + (-x65) * (-x501 + x507));
  J[132] = -20000000.0 * sc[6] * x122 + 20000000.0 * sc[6] * x157 -
           sc[6] * x2055 - sc[6] * x277 + 2100000.0 * x1074 * x1076 -
           2100000.0 * x1082 + x150 * x73 + x205 * x87 - x485 * x73 +
           (-x120 * x150 + x120 * x485) * (x122 - x157) +
           (-x42 * x87) * (x353 - x354 + (-x65) * (x122 - x157));
  J[146] = sc[4] * x2014 + 20000000.0 * sc[6] * x145 -
           20000000.0 * sc[6] * x153 + 4200000.0 * x1074 * x1076 -
           4200000.0 * x1082 + x150 * x180 - x180 * x485 + x203 * x87 +
           (-x120 * x150 + x120 * x485) * (-x145 + x153) +
           (-x42 * x87) * (x33 - x359 + (-x65) * (-x145 + x153));
  J[160] = sc[3] * x1844 + 20000000.0 * sc[4] * x319 +
           20000000.0 * sc[6] * x158 - 20000000.0 * sc[6] * x187 -
           sc[6] * x1882 + x150 * x347 + x2160 - x347 * x485 + x362 * x87 +
           (-x120 * x150 + x120 * x485) * (-x158 + x187) +
           (-x42 * x87) * (x191 - x84 + (-x65) * (-x158 + x187));
  J[174] = -375000000.0 * refC * sc[6] * x1392 + 20000000.0 * sc[6] * x166 -
           20000000.0 * sc[6] * x186 + 375000000.0 * x1074 * x1281 +
           x115 * x150 - x115 * x485 + x40 * x87 +
           (-x120 * x150 + x120 * x485) * (-x166 + x186) +
           (-x42 * x87) * (x54 - x58 + (-x65) * (-x166 + x186));
  J[7] = -26480000.0 * sc[7] * x181 - sc[7] * x781 - x1070 * x336 +
         x1070 * x371 + x1141 + x135 * x181 + x173 * x197 - x173 * x201 +
         x1963 - x2176 * x336 + x2176 * x371 + x2177 +
         (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
          x173 * x65 - x38 * x65) *
           (-x336 + x371) +
         (-12000000.0 * sc[1] * x42) * (x197 - x201 + (-x65) * (-x336 + x371));
  J[21] = sc[11] * x1308 - 26480000.0 * sc[7] * x210 + x1069 * x15 * x55 +
          x1070 * x124 - x1070 * x389 + x124 * x2176 + x1296 + x1318 +
          x135 * x210 - x173 * x215 + x173 * x404 + x1973 - x2176 * x389 +
          x2180 + x866 +
          (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
           x173 * x65 - x38 * x65) *
            (x124 - x389) +
          (-12000000.0 * sc[1] * x42) * (-x215 + x404 + (-x65) * (x124 - x389));
  J[35] = 70000000.0 * sc[0] * x219 - 70000000.0 * sc[0] * x283 -
          26480000.0 * sc[7] * x361 - 84300000.0 * sc[7] - x1070 * x413 +
          x1070 * x421 + x1318 + x135 * x361 + x173 * x219 - x173 * x283 -
          x198 * x413 + x198 * x421 + x1985 - x2176 * x413 + x2176 * x421 +
          x2180 +
          (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
           x173 * x65 - x38 * x65) *
            (-x413 + x421) +
          (-12000000.0 * sc[1] * x42) * (x219 - x283 + (-x65) * (-x413 + x421));
  J[49] = 70000000.0 * sc[0] * x288 - 70000000.0 * sc[0] * x335 -
          sc[7] * x1838 - 26480000.0 * sc[7] * x275 + sc[8] * x66 -
          x1070 * x427 + x1070 * x432 + x1318 + x135 * x275 + x173 * x288 -
          x173 * x335 - x198 * x427 + x198 * x432 + x1996 - x2176 * x427 +
          x2176 * x432 + x2180 +
          (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
           x173 * x65 - x38 * x65) *
            (-x427 + x432) +
          (-12000000.0 * sc[1] * x42) * (x288 - x335 + (-x65) * (-x427 + x432));
  J[63] = -70000000.0 * sc[0] * x130 + 70000000.0 * sc[0] * x337 +
          sc[11] * x1855 - 26480000.0 * sc[7] * x368 + x1070 * x113 -
          x1070 * x437 + x113 * x198 + x113 * x2176 - x130 * x173 + x1318 +
          x135 * x368 + x173 * x337 - x198 * x437 + x2004 + x2025 -
          x2176 * x437 + x2180 +
          (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
           x173 * x65 - x38 * x65) *
            (x113 - x437) +
          (-12000000.0 * sc[1] * x42) * (-x130 + x337 + (-x65) * (x113 - x437));
  J[77] =
    -26480000.0 * sc[7] * x369 - sc[7] * x45 + x1070 * x456 - x1070 * x464 -
    2.4576e+21 * x1193 * x825 - x1203 * (12.0 * x1061 + 1.68 * x1197) +
    1.9199999999999996e+16 * x1206 + x1224 * (12.0 * x1061 + 1.68 * x1197) +
    x135 * x369 + x1481 + x173 * x341 - x173 * x343 + x2046 + x2176 * x456 -
    x2176 * x464 - 1.9199999999999996e+16 * x326 + 2.4576e+21 * x71 * x825 +
    (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
     x173 * x65 - x38 * x65) *
      (x456 - x464) +
    (-12000000.0 * sc[1] * x42) * (x341 - x343 + (-x65) * (x456 - x464));
  J[91] = 70000000.0 * sc[0] * x486 - 26480000.0 * sc[7] * x279 -
          1000000.0 * sc[7] - x1070 * x478 + x1070 * x487 + x135 * x279 +
          x173 * x486 - x198 * x478 + x198 * x487 + x2063 - x2176 * x478 +
          x2176 * x487 + x2192 +
          (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
           x173 * x65 - x38 * x65) *
            (-x478 + x487) +
          (-12000000.0 * sc[1] * x42) * (x486 - x84 + (-x65) * (-x478 + x487));
  J[105] =
    -sc[0] * x781 - sc[11] * x2200 - 84300000.0 * sc[2] - sc[3] * x1838 -
    sc[5] * x45 - 1000000.0 * sc[6] - 26480000.0 * sc[7] * x377 -
    9.84 * sc[7] * exp(-g_RT_qss[0] + x2173 - x269) -
    64000000.0 * sc[7] * exp(-g_RT_qss[1] + 286.83513409429651 * invT - x269) +
    x1070 * x316 - x1070 * x490 + x135 * x377 + x1539 + x173 * x495 + x2082 +
    x2176 * x316 - x2176 * x490 + x2192 + 26480000.0 * x312 - x38 * x84 - x407 +
    26480000.0 * x776 +
    (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
     x173 * x65 - x38 * x65) *
      (x316 - x490) +
    (-12000000.0 * sc[1] * x42) * (x495 - x84 + (-x65) * (x316 - x490));
  J[119] =
    12000000.0 * sc[1] * x203 + sc[3] * x66 - 26480000.0 * sc[7] * x380 +
    26480000.0 * sc[9] * x307 - x1070 * x501 + x1070 * x507 + x135 * x380 +
    x1560 + x173 * x346 - x173 * x349 + x2083 + x2097 - x2176 * x501 +
    x2176 * x507 + x2177 + 32000000.0 * x51 * exp(286.83513409429651 * invT) +
    4.92 * x55 * exp(x2173) + x68 * x777 + x989 +
    (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 - x120 * x135 -
     x173 * x65 - x38 * x65) *
      (-x501 + x507) +
    (-12000000.0 * sc[1] * x42) * (x346 - x349 + (-x65) * (-x501 + x507));
  J[133] = -sc[1] * x1069 * x127 * x15 * x55 + sc[7] * x127 * x407 -
           26480000.0 * sc[7] * x73 + 26480000.0 * sc[8] * x307 + x1065 +
           x1070 * x122 - x1070 * x157 - 6.144e+20 * x1193 * x825 +
           4799999999999999.0 * x1206 + x122 * x2176 + x135 * x73 -
           x157 * x2176 + x173 * x353 - x173 * x354 + x2107 -
           4799999999999999.0 * x326 + 6.144e+20 * x71 * x825 +
           (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 -
            x120 * x135 - x173 * x65 - x38 * x65) *
             (x122 - x157) +
           (-12000000.0 * sc[1] * x42) * (x353 - x354 + (-x65) * (x122 - x157));
  J[147] = 12000000.0 * sc[1] * x203 - 26480000.0 * sc[7] * x180 -
           x1070 * x145 + x1070 * x153 + x135 * x180 - x145 * x1958 -
           x145 * x2176 + x153 * x1958 + x153 * x2176 + x173 * x33 -
           x173 * x359 + x2177 + x33 * x38 - x359 * x38 + x451 +
           (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 -
            x120 * x135 - x173 * x65 - x38 * x65) *
             (-x145 + x153) +
           (-12000000.0 * sc[1] * x42) * (x33 - x359 + (-x65) * (-x145 + x153));
  J[161] = 70000000.0 * sc[0] * x191 + sc[1] * x1308 +
           12000000.0 * sc[1] * x362 + sc[4] * x1855 - sc[7] * x2200 -
           26480000.0 * sc[7] * x347 - x1070 * x158 + x1070 * x187 +
           x135 * x347 - x158 * x1958 - x158 * x198 - x158 * x2176 +
           x173 * x191 + x187 * x1958 + x187 * x198 + x187 * x2176 +
           x191 * x38 + x2192 - x38 * x84 +
           (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 -
            x120 * x135 - x173 * x65 - x38 * x65) *
             (-x158 + x187) +
           (-12000000.0 * sc[1] * x42) * (x191 - x84 + (-x65) * (-x158 + x187));
  J[175] = -26480000.0 * sc[7] * x115 - x1070 * x166 + x1070 * x186 +
           x115 * x135 - x166 * x2176 + x173 * x54 - x173 * x58 + x186 * x2176 +
           x2148 + x2180 + x462 +
           (-70000000.0 * sc[0] * x65 + 26480000.0 * sc[7] * x120 -
            x120 * x135 - x173 * x65 - x38 * x65) *
             (-x166 + x186) +
           (-12000000.0 * sc[1] * x42) * (x54 - x58 + (-x65) * (-x166 + x186));
  J[8] =
    26480000.0 * sc[7] * x181 + sc[7] * x781 + x1125 - x135 * x181 -
    x139 * x197 + x139 * x201 + x2223 * x336 - x2223 * x371 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x336 + x371);
  J[22] =
    2.477e+21 * sc[7] * x1097 * x15 * exp(x1113) + 26480000.0 * sc[7] * x210 -
    x124 * x2223 + x1314 - x135 * x210 + x139 * x215 - x139 * x404 +
    x2223 * x389 - x866 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (x124 - x389);
  J[36] =
    26480000.0 * sc[7] * x361 - sc[8] * x19 + x1314 - x135 * x361 -
    x139 * x219 + x139 * x283 + x2223 * x413 - x2223 * x421 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x413 + x421);
  J[50] =
    26480000.0 * sc[7] * x275 - sc[8] * x66 + x1314 - x135 * x275 -
    x139 * x288 + x139 * x335 + x2223 * x427 - x2223 * x432 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x427 + x432);
  J[64] =
    sc[7] * x1741 + 26480000.0 * sc[7] * x368 - x113 * x2223 + x130 * x139 +
    x1314 - x135 * x368 - x139 * x337 - x2004 + x2223 * x437 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (x113 - x437);
  J[78] =
    26480000.0 * sc[7] * x369 + sc[7] * x45 + 1.4862e+22 * x1097 * x1131 -
    1.4862e+22 * x1097 * x1135 + 2.8986751181102357e+33 * x1107 * x1111 -
    2.8986751181102357e+33 * x1107 * x1127 + x1119 * x1477 - x1138 * x1477 -
    x135 * x369 - x139 * x341 + x139 * x343 - x2223 * x456 + x2223 * x464 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (x456 - x464);
  J[92] =
    26480000.0 * sc[7] * x279 + 1000000.0 * sc[7] + x1314 - x135 * x279 -
    x139 * x486 + x139 * x84 + x2223 * x478 - x2223 * x487 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x478 + x487);
  J[106] =
    sc[0] * x781 + sc[11] * x2200 +
    2.477e+21 * sc[1] * x1097 * x15 * exp(x1113) + sc[4] * x1741 + sc[5] * x45 +
    1000000.0 * sc[6] + 26480000.0 * sc[7] * x377 +
    4.92 * sc[7] * exp(-g_RT_qss[0] + x2173 - x269) +
    32000000.0 * sc[7] * exp(-g_RT_qss[1] + 286.83513409429651 * invT - x269) +
    x1314 - x135 * x377 - x139 * x495 + x139 * x84 - x2223 * x316 +
    x2223 * x490 - 26480000.0 * x312 - 26480000.0 * x776 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (x316 - x490);
  J[120] =
    -sc[2] * x19 - sc[3] * x66 + 26480000.0 * sc[7] * x380 -
    26480000.0 * sc[9] * x307 - 2.477e+21 * x1097 * x1114 * x200 + x1125 -
    x135 * x380 - x139 * x346 + x139 * x349 - x2083 + x2223 * x501 -
    x2223 * x507 - 16000000.0 * x51 * exp(286.83513409429651 * invT) -
    2.46 * x55 * exp(x2173) - x68 * x777 - x989 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x501 + x507);
  J[134] =
    26480000.0 * sc[7] * x73 - 26480000.0 * sc[8] * x307 +
    3.7155e+21 * x1097 * x1131 - 3.7155e+21 * x1097 * x1135 +
    7.2466877952755894e+32 * x1107 * x1111 -
    7.2466877952755894e+32 * x1107 * x1127 + x1119 * x401 - x1138 * x401 -
    x122 * x2223 - x135 * x73 - x139 * x353 + x139 * x354 + x157 * x2223 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (x122 - x157);
  J[148] =
    26480000.0 * sc[7] * x180 + x1125 - x135 * x180 - x139 * x33 + x139 * x359 +
    x145 * x2223 - x153 * x2223 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x145 + x153);
  J[162] =
    sc[7] * x2200 + 26480000.0 * sc[7] * x347 + x1314 - x135 * x347 -
    x139 * x191 + x139 * x84 + x158 * x2223 - x187 * x2223 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x158 + x187);
  J[176] =
    26480000.0 * sc[7] * x115 - x115 * x135 + x1314 - x139 * x54 + x139 * x58 +
    x166 * x2223 - x186 * x2223 +
    (-26480000.0 * sc[7] * x120 + x120 * x135 + x139 * x65) * (-x166 + x186);
  J[9] = 14000000.0 * sc[10] * x197 - 14000000.0 * sc[10] * x201 +
         30000000.0 * sc[2] * x181 + 40000000.0 * sc[3] * x197 -
         40000000.0 * sc[3] * x201 + 50000000.0 * sc[4] * x181 +
         2244000000000.0 * sc[5] * x181 * x431 + 26480000.0 * sc[7] * x181 +
         1204.0 * x1098 - 1204.0 * x1152 + x1239 +
         187000000000.0 * x14 * x181 * x431 + x150 * x181 + x162 + x840 +
         (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
          30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
          40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
          26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
           (-x336 + x371);
  J[23] =
    sc[10] * x1263 - 14000000.0 * sc[10] * x215 + 14000000.0 * sc[10] * x404 +
    30000000.0 * sc[2] * x210 - 40000000.0 * sc[3] * x215 +
    40000000.0 * sc[3] * x404 + 50000000.0 * sc[4] * x210 +
    26480000.0 * sc[7] * x210 - x1246 + x1293 + x150 * x210 + x2236 + x899 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (x124 - x389);
  J[37] =
    sc[10] * x1161 + 14000000.0 * sc[10] * x219 - 14000000.0 * sc[10] * x283 +
    73400000.0 * sc[1] * x361 + 15000000.0 * sc[2] * x219 -
    15000000.0 * sc[2] * x283 + 40000000.0 * sc[3] * x219 -
    40000000.0 * sc[3] * x283 + 50000000.0 * sc[4] * x361 +
    26480000.0 * sc[7] * x361 - sc[9] * x1140 * x1166 + x1366 + x150 * x361 +
    x2236 + x361 * x434 + x361 * x436 + 15000000.0 * x51 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x413 + x421);
  J[51] =
    14000000.0 * sc[10] * x288 - 14000000.0 * sc[10] * x335 +
    73400000.0 * sc[1] * x275 + 30000000.0 * sc[2] * x275 +
    15000000.0 * sc[2] * x288 - 15000000.0 * sc[2] * x335 +
    40000000.0 * sc[3] * x288 - 40000000.0 * sc[3] * x335 +
    50000000.0 * sc[4] * x275 + 26480000.0 * sc[7] * x275 + 3612.0 * x1098 -
    3612.0 * x1152 - x1322 + x1340 + x150 * x275 + x275 * x434 + x275 * x436 +
    40000000.0 * x51 + 7600000.0 * x777 * exp(-201.28781339950632 * invT) +
    x892 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x427 + x432);
  J[65] =
    -14000000.0 * sc[10] * x130 + sc[10] * x2014 + 14000000.0 * sc[10] * x337 +
    73400000.0 * sc[1] * x368 - 15000000.0 * sc[2] * x130 +
    15000000.0 * sc[2] * x337 + 30000000.0 * sc[2] * x368 -
    40000000.0 * sc[3] * x130 + 40000000.0 * sc[3] * x337 +
    50000000.0 * sc[4] * x368 + 26480000.0 * sc[7] * x368 -
    28000000.0 * sc[9] * x255 * x257 - 30000000.0 * sc[9] * x290 - x1404 +
    x150 * x368 + x2236 - 50000000.0 * x312 + x368 * x434 + x368 * x436 -
    50000000.0 * x776 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (x113 - x437);
  J[79] =
    14000000.0 * sc[10] * x341 - 14000000.0 * sc[10] * x343 +
    40000000.0 * sc[3] * x341 - 40000000.0 * sc[3] * x343 +
    50000000.0 * sc[4] * x369 + 26480000.0 * sc[7] * x369 -
    12000000.0 * sc[9] * x252 - 50000000.0 * sc[9] * x298 + 3612.0 * x1098 -
    3612.0 * x1152 + x1471 + x150 * x369 + x959 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (x456 - x464);
  J[93] =
    14000000.0 * sc[10] * x486 + 73400000.0 * sc[1] * x279 +
    30000000.0 * sc[2] * x279 + 15000000.0 * sc[2] * x486 +
    40000000.0 * sc[3] * x486 + 50000000.0 * sc[4] * x279 +
    26480000.0 * sc[7] * x279 - sc[9] * x2055 - sc[9] * x277 + x150 * x279 +
    x2253 + x2256 + x279 * x434 + x279 * x436 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x478 + x487);
  J[107] =
    14000000.0 * sc[10] * x495 + 73400000.0 * sc[1] * x377 +
    30000000.0 * sc[2] * x377 + 15000000.0 * sc[2] * x495 +
    40000000.0 * sc[3] * x495 + 50000000.0 * sc[4] * x377 +
    26480000.0 * sc[7] * x377 + x150 * x377 + x2253 + x2256 -
    26480000.0 * x312 + x377 * x434 + x377 * x436 - 26480000.0 * x776 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (x316 - x490);
  J[121] =
    14000000.0 * sc[10] * x346 - 14000000.0 * sc[10] * x349 +
    73400000.0 * sc[1] * x380 + 15000000.0 * sc[2] * x346 -
    15000000.0 * sc[2] * x349 + 30000000.0 * sc[2] * x380 +
    40000000.0 * sc[3] * x346 - 40000000.0 * sc[3] * x349 +
    50000000.0 * sc[4] * x380 + 26480000.0 * sc[7] * x380 -
    26480000.0 * sc[9] * x307 + 1204.0 * x1098 - 1204.0 * x1152 + x1239 +
    x150 * x380 + x380 * x434 + x380 * x436 + x840 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x501 + x507);
  J[135] =
    14000000.0 * sc[10] * x353 - 14000000.0 * sc[10] * x354 -
    14000000.0 * sc[11] * x260 - sc[2] * x1140 * x1166 +
    40000000.0 * sc[3] * x353 - 40000000.0 * sc[3] * x354 -
    28000000.0 * sc[4] * x255 * x257 - 30000000.0 * sc[4] * x290 +
    50000000.0 * sc[4] * x73 - 12000000.0 * sc[5] * x252 -
    50000000.0 * sc[5] * x298 - sc[6] * x2055 - sc[6] * x277 +
    26480000.0 * sc[7] * x73 - 26480000.0 * sc[8] * x307 + 903.0 * x1098 -
    903.0 * x1152 + x136 + x150 * x73 - x1562 - x1770 + x276 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (x122 - x157);
  J[149] =
    14000000.0 * sc[10] * x33 - 14000000.0 * sc[10] * x359 + sc[1] * x1263 +
    73400000.0 * sc[1] * x180 + sc[2] * x1161 + 30000000.0 * sc[2] * x180 +
    15000000.0 * sc[2] * x33 - 15000000.0 * sc[2] * x359 +
    40000000.0 * sc[3] * x33 - 40000000.0 * sc[3] * x359 +
    50000000.0 * sc[4] * x180 + sc[4] * x2014 + 26480000.0 * sc[7] * x180 +
    2107.0 * x1098 + x1122 * x1166 - 2107.0 * x1152 + x1239 + x150 * x180 +
    x180 * x434 + x180 * x436 + 14000000.0 * x51 + x840 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x145 + x153);
  J[163] =
    14000000.0 * sc[10] * x191 + 73400000.0 * sc[1] * x347 +
    15000000.0 * sc[2] * x191 + 30000000.0 * sc[2] * x347 +
    40000000.0 * sc[3] * x191 + 50000000.0 * sc[4] * x347 +
    26480000.0 * sc[7] * x347 - 14000000.0 * sc[9] * x260 + x150 * x347 +
    5070000000000000.0 * x200 * x370 + x2253 + x2256 + x347 * x434 +
    x347 * x436 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x158 + x187);
  J[177] =
    14000000.0 * sc[10] * x54 - 14000000.0 * sc[10] * x58 +
    73400000.0 * sc[1] * x115 + 30000000.0 * sc[2] * x115 +
    15000000.0 * sc[2] * x54 - 15000000.0 * sc[2] * x58 +
    40000000.0 * sc[3] * x54 - 40000000.0 * sc[3] * x58 +
    50000000.0 * sc[4] * x115 + 26480000.0 * sc[7] * x115 + x115 * x150 +
    x115 * x434 + x115 * x436 + x2236 +
    (-14000000.0 * sc[10] * x65 - 73400000.0 * sc[1] * x120 -
     30000000.0 * sc[2] * x120 - 15000000.0 * sc[2] * x65 -
     40000000.0 * sc[3] * x65 - 50000000.0 * sc[4] * x120 -
     26480000.0 * sc[7] * x120 - x120 * x150 - x120 * x434 - x120 * x436) *
      (-x166 + x186);
  J[10] =
    -14000000.0 * sc[10] * x197 + 14000000.0 * sc[10] * x201 +
    30000000.0 * sc[2] * x181 - 1204.0 * x1098 + 1204.0 * x1152 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x336 + x371);
  J[24] =
    -sc[10] * x1263 + 14000000.0 * sc[10] * x215 - 30000000.0 * sc[10] * x294 -
    14000000.0 * sc[10] * x404 + 30000000.0 * sc[2] * x210 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (x124 - x389);
  J[38] =
    -sc[10] * x1161 - 14000000.0 * sc[10] * x219 + 14000000.0 * sc[10] * x283 +
    sc[9] * x1140 * x1166 + x1366 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x413 + x421);
  J[52] =
    -14000000.0 * sc[10] * x288 + 14000000.0 * sc[10] * x335 +
    30000000.0 * sc[2] * x275 - 3612.0 * x1098 + 3612.0 * x1152 + x1322 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x427 + x432);
  J[66] =
    14000000.0 * sc[10] * x130 - sc[10] * x2014 - 14000000.0 * sc[10] * x337 +
    30000000.0 * sc[2] * x368 + x1404 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (x113 - x437);
  J[80] =
    -14000000.0 * sc[10] * x341 + 14000000.0 * sc[10] * x343 +
    30000000.0 * sc[2] * x369 - 3612.0 * x1098 + 3612.0 * x1152 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (x456 - x464);
  J[94] =
    -14000000.0 * sc[10] * x486 + 14000000.0 * sc[10] * x84 +
    30000000.0 * sc[2] * x279 + sc[9] * x2055 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x478 + x487);
  J[108] =
    -14000000.0 * sc[10] * x495 + 14000000.0 * sc[10] * x84 +
    30000000.0 * sc[2] * x377 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (x316 - x490);
  J[122] =
    -14000000.0 * sc[10] * x346 + 14000000.0 * sc[10] * x349 +
    30000000.0 * sc[2] * x380 - 1204.0 * x1098 + 1204.0 * x1152 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x501 + x507);
  J[136] =
    -14000000.0 * sc[10] * x353 + 14000000.0 * sc[10] * x354 +
    14000000.0 * sc[11] * x260 + sc[2] * x1140 * x1166 +
    30000000.0 * sc[2] * x73 + sc[6] * x2055 - 903.0 * x1098 + 903.0 * x1152 +
    x1562 + x1770 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (x122 - x157);
  J[150] =
    -14000000.0 * sc[10] * x33 + 14000000.0 * sc[10] * x359 - sc[1] * x1263 -
    30000000.0 * sc[1] * x294 - sc[2] * x1161 + 30000000.0 * sc[2] * x180 -
    sc[4] * x2014 - 2107.0 * x1098 - x1122 * x1166 + 2107.0 * x1152 -
    14000000.0 * x51 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x145 + x153);
  J[164] =
    -14000000.0 * sc[10] * x191 + 14000000.0 * sc[10] * x84 +
    30000000.0 * sc[2] * x347 + 14000000.0 * sc[9] * x260 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x158 + x187);
  J[178] =
    -14000000.0 * sc[10] * x54 + 14000000.0 * sc[10] * x58 +
    30000000.0 * sc[2] * x115 + x2278 +
    (14000000.0 * sc[10] * x65 - 30000000.0 * sc[2] * x120) * (-x166 + x186);
  J[11] = 14000000.0 * sc[10] * x197 - 14000000.0 * sc[10] * x201 -
          20000000.0 * sc[11] * x234 + 20000000.0 * sc[1] * x311 +
          10000000.0 * sc[2] * x311 + 5000000.0 * sc[4] * x311 -
          20000000.0 * sc[6] * x336 + 20000000.0 * sc[6] * x371 + sc[9] * x63 +
          x1172 + x135 * x181 + x181 * x420 + x181 * x476 + x181 * x485 +
          x181 * x79 + x311 * x87 + x826 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (-x336 + x371) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (x197 - x201 + (-x65) * (-x336 + x371));
  J[25] = -14000000.0 * sc[10] * x215 + 14000000.0 * sc[10] * x404 +
          20000000.0 * sc[1] * x23 + 10000000.0 * sc[2] * x23 +
          5000000.0 * sc[4] * x23 + 20000000.0 * sc[6] * x124 -
          20000000.0 * sc[6] * x389 + x1310 + x1323 + x135 * x210 +
          1350000000000.0 * x15 * x412 * x777 + x210 * x420 + x210 * x476 +
          x210 * x485 + x210 * x79 + x23 * x87 - 20000000.0 * x244 + x888 -
          20000000.0 * x900 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (x124 - x389) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (-x215 + x404 + (-x65) * (x124 - x389));
  J[39] = 14000000.0 * sc[10] * x219 - 14000000.0 * sc[10] * x283 -
          sc[11] * x1236 + 20000000.0 * sc[1] * x36 + 5000000.0 * sc[4] * x36 +
          x1323 + x135 * x361 + x1375 + x1989 + x36 * x87 + x361 * x420 +
          x361 * x476 + x361 * x485 + x888 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (-x413 + x421) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (x219 - x283 + (-x65) * (-x413 + x421));
  J[53] = 14000000.0 * sc[10] * x288 - 14000000.0 * sc[10] * x335 -
          sc[11] * x1844 + 20000000.0 * sc[1] * x381 +
          5000000.0 * sc[4] * x381 +
          18000000.0 * x1155 * exp(-452.89758014888923 * invT) + x1323 +
          x135 * x275 + x1402 + x2000 + x275 * x420 + x275 * x476 +
          x275 * x485 + x381 * x87 + x888 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (-x427 + x432) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (x288 - x335 + (-x65) * (-x427 + x432));
  J[67] = -14000000.0 * sc[10] * x130 + 14000000.0 * sc[10] * x337 +
          20000000.0 * sc[1] * x387 + 5000000.0 * sc[4] * x387 + x1323 +
          x135 * x368 + x1432 + x2032 - 5000000.0 * x244 + x368 * x420 +
          x368 * x476 + x368 * x485 + x387 * x87 + x473 * x777 + x888 -
          5000000.0 * x900 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (x113 - x437) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (-x130 + x337 + (-x65) * (x113 - x437));
  J[81] = 14000000.0 * sc[10] * x341 - 14000000.0 * sc[10] * x343 -
          5000000.0 * sc[11] * x225 + 20000000.0 * sc[1] * x388 +
          8100000000000.0 * sc[1] * x412 * x777 + 5000000.0 * sc[4] * x388 -
          x1184 * x1447 + 1.0032110091743119e+19 * x1186 * x1188 -
          1.0032110091743119e+19 * x1186 * x1208 + x135 * x369 + x1447 * x76 +
          x18 + x183 * x815 * x955 - x183 * x832 * x955 + x2051 -
          8100000000000.0 * x281 * x396 + x369 * x420 + x369 * x476 +
          x369 * x485 + x388 * x87 - 3.042e+16 * x815 -
          3.5867302325581395e+30 * x817 * x820 +
          3.5867302325581395e+30 * x817 * x837 + 3.042e+16 * x832 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (x456 - x464) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (x341 - x343 + (-x65) * (x456 - x464));
  J[95] = 14000000.0 * sc[10] * x486 - sc[11] * x1882 +
          20000000.0 * sc[1] * x223 + 5000000.0 * sc[4] * x223 -
          30000000.0 * sc[4] * x84 + x1323 + x135 * x279 + x1516 + x2068 +
          x223 * x87 + x2253 + x279 * x420 + x279 * x476 + x279 * x485 +
          x53 * x777 + x888 +
          (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
           x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
            (-x478 + x487) +
          (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
           5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
            (x486 - x84 + (-x65) * (-x478 + x487));
  J[109] =
    14000000.0 * sc[10] * x495 - sc[11] * x2200 + 20000000.0 * sc[1] * x390 +
    5000000.0 * sc[4] * x390 - 30000000.0 * sc[4] * x84 + x1323 + x135 * x377 +
    x1537 + x2076 + x2253 + x377 * x420 + x377 * x476 + x377 * x485 +
    x390 * x87 + x888 +
    (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
     x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
      (x316 - x490) +
    (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
     5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
      (x495 - x84 + (-x65) * (x316 - x490));
  J[123] =
    14000000.0 * sc[10] * x346 - 14000000.0 * sc[10] * x349 +
    20000000.0 * sc[1] * x203 + 10000000.0 * sc[2] * x203 +
    5000000.0 * sc[4] * x203 - 20000000.0 * sc[6] * x501 +
    20000000.0 * sc[6] * x507 + x135 * x380 + x1559 + x203 * x87 + x380 * x420 +
    x380 * x476 + x380 * x485 + x380 * x79 + x68 * x777 + x826 +
    (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
     x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
      (-x501 + x507) +
    (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
     5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
      (x346 - x349 + (-x65) * (-x501 + x507));
  J[137] =
    sc[0] * x63 + 14000000.0 * sc[10] * x353 - 14000000.0 * sc[10] * x354 -
    14000000.0 * sc[11] * x260 + 20000000.0 * sc[1] * x205 +
    10000000.0 * sc[2] * x205 + 5000000.0 * sc[4] * x205 +
    20000000.0 * sc[6] * x122 - 20000000.0 * sc[6] * x157 +
    2025000000000.0 * x1181 - x1184 * x397 +
    2.5080275229357798e+18 * x1186 * x1188 -
    2.5080275229357798e+18 * x1186 * x1208 + x135 * x73 + x183 * x217 * x815 -
    x183 * x217 * x832 + x205 * x87 + x25 - 2025000000000.0 * x281 * x396 +
    x397 * x76 + x420 * x73 + x476 * x73 + x485 * x73 + x73 * x79 -
    7605000000000000.0 * x815 - 8.9668255813953487e+29 * x817 * x820 +
    8.9668255813953487e+29 * x817 * x837 + 7605000000000000.0 * x832 +
    (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
     x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
      (x122 - x157) +
    (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
     5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
      (x353 - x354 + (-x65) * (x122 - x157));
  J[151] =
    14000000.0 * sc[10] * x33 - 14000000.0 * sc[10] * x359 +
    20000000.0 * sc[1] * x203 + 10000000.0 * sc[2] * x203 +
    5000000.0 * sc[4] * x203 - 20000000.0 * sc[6] * x145 +
    20000000.0 * sc[6] * x153 + x135 * x180 + x180 * x420 + x180 * x476 +
    x180 * x485 + x180 * x79 + x203 * x87 + x461 + 14000000.0 * x51 + x826 +
    (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
     x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
      (-x145 + x153) +
    (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
     5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
      (x33 - x359 + (-x65) * (-x145 + x153));
  J[165] =
    -20000000.0 * sc[0] * x234 + 14000000.0 * sc[10] * x191 +
    20000000.0 * sc[1] * x362 - sc[2] * x1236 - sc[3] * x1844 +
    5000000.0 * sc[4] * x362 - 30000000.0 * sc[4] * x84 -
    5000000.0 * sc[5] * x225 - sc[6] * x1882 - sc[7] * x2200 -
    14000000.0 * sc[9] * x260 + x1323 + x135 * x347 -
    5070000000000000.0 * x200 * x370 - 1350000000000.0 * x200 * x396 + x2137 +
    x2253 + x347 * x420 + x347 * x476 + x347 * x485 + x362 * x87 + x445 + x888 +
    (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
     x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
      (-x158 + x187) +
    (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
     5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
      (x191 - x84 + (-x65) * (-x158 + x187));
  J[179] =
    14000000.0 * sc[10] * x54 - 14000000.0 * sc[10] * x58 +
    20000000.0 * sc[1] * x40 + 10000000.0 * sc[2] * x40 +
    5000000.0 * sc[4] * x40 - 20000000.0 * sc[6] * x166 +
    20000000.0 * sc[6] * x186 + x115 * x135 + x115 * x420 + x115 * x476 +
    x115 * x485 + x115 * x79 + x40 * x87 + x463 + x888 +
    (-14000000.0 * sc[10] * x65 - 30000000.0 * sc[4] * x65 - x120 * x135 -
     x120 * x243 - x120 * x420 - x120 * x476 - x120 * x485 - x120 * x79) *
      (-x166 + x186) +
    (-20000000.0 * sc[1] * x42 - 10000000.0 * sc[2] * x42 -
     5000000.0 * sc[4] * x42 - x42 * x471 - x42 * x87) *
      (x54 - x58 + (-x65) * (-x166 + x186));
  J[12] = 0;
  J[26] = 0;
  J[40] = 0;
  J[54] = 0;
  J[68] = 0;
  J[82] = 0;
  J[96] = 0;
  J[110] = 0;
  J[124] = 0;
  J[138] = 0;
  J[152] = 0;
  J[166] = 0;
  J[180] = 0;

  for (int k = 0; k < 13; k++) {
    J[182 + k] = (wdot_pert1[k] - wdot[k]) / (pertT);
  }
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
  for (int k = 0; k < 13; ++k) {
    cmix += c_R[k] * sc[k];
    dcmixdT += dcRdT[k] * sc[k];
    ehmix += eh_RT[k] * wdot[k];
    dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[182 + k];
  }

  amrex::Real cmixinv = 1.0 / cmix;
  amrex::Real tmp1 = ehmix * cmixinv;
  amrex::Real tmp3 = cmixinv * T;
  amrex::Real tmp2 = tmp1 * tmp3;
  amrex::Real dehmixdc;
  // dTdot/d[X]
  for (int k = 0; k < 13; ++k) {
    dehmixdc = 0.0;
    for (int m = 0; m < 13; ++m) {
      dehmixdc += eh_RT[m] * J[k * 14 + m];
    }
    J[k * 14 + 13] = tmp2 * c_R[k] - tmp3 * dehmixdc;
  }
  // dTdot/dT
  J[195] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
#else
  amrex::Abort();
#endif
}

// aJacobian, only the entries in aJacobian_csr_pattern, in compressed sparse
// row (CSR) order
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_csr(
  amrex::Real* /*Jv*/,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*consP*/)
{
  amrex::Abort("aJacobian_csr is not available for this mechanism");
}

// the compressed sparse row (CSR) pattern of aJacobian_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_csr, and col_idx holds the column of each. Rows dwdot[k]/dt then
// dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_JAC_ENTRIES = 196;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[15] = {0,   14,  28,  42,  56,  70,  84, 98,
                          112, 126, 140, 154, 168, 182, 196};
  constexpr int ci[196] = {
    0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,
    7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13,
    0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,
    7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13,
    0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,
    7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13,
    0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,
    7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13,
    0, 1, 2, 3,  4,  5,  6,  7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3,  4,  5,  6,
    7, 8, 9, 10, 11, 12, 13};
  for (int i = 0; i < 15; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 196; ++i) {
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
  *LENIMC = 54;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 3666;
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
  EPS[8] = 1.41400000E+02;
  EPS[9] = 9.81000000E+01;
  EPS[10] = 2.44000000E+02;
  EPS[11] = 4.98000000E+02;
  EPS[12] = 9.75300000E+01;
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
  SIG[8] = 3.74600000E+00;
  SIG[9] = 3.65000000E+00;
  SIG[10] = 3.76300000E+00;
  SIG[11] = 3.59000000E+00;
  SIG[12] = 3.62100000E+00;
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
  POL[8] = 2.60000000E+00;
  POL[9] = 1.95000000E+00;
  POL[10] = 2.65000000E+00;
  POL[11] = 0.00000000E+00;
  POL[12] = 1.76000000E+00;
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
  ZROT[8] = 1.30000000E+01;
  ZROT[9] = 1.80000000E+00;
  ZROT[10] = 2.10000000E+00;
  ZROT[11] = 2.00000000E+00;
  ZROT[12] = 4.00000000E+00;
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
  NLIN[8] = 2;
  NLIN[9] = 1;
  NLIN[10] = 1;
  NLIN[11] = 2;
  NLIN[12] = 1;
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
  COFETA[28] = -2.02818263E+01;
  COFETA[29] = 3.64300047E+00;
  COFETA[30] = -3.95397047E-01;
  COFETA[31] = 1.73786355E-02;
  COFETA[32] = -2.00787693E+01;
  COFETA[33] = 3.59166834E+00;
  COFETA[34] = -3.89117421E-01;
  COFETA[35] = 1.71236768E-02;
  COFETA[36] = -1.66554379E+01;
  COFETA[37] = 2.41275472E+00;
  COFETA[38] = -2.36590412E-01;
  COFETA[39] = 1.05422004E-02;
  COFETA[40] = -2.38575564E+01;
  COFETA[41] = 5.07472310E+00;
  COFETA[42] = -5.63400391E-01;
  COFETA[43] = 2.39279367E-02;
  COFETA[44] = -1.94988036E+01;
  COFETA[45] = 2.57529286E+00;
  COFETA[46] = -1.52695010E-01;
  COFETA[47] = 2.72072746E-03;
  COFETA[48] = -1.66091126E+01;
  COFETA[49] = 2.40153089E+00;
  COFETA[50] = -2.35164458E-01;
  COFETA[51] = 1.04818039E-02;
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
  COFLAM[28] = 1.20494997E+01;
  COFLAM[29] = -3.76614344E+00;
  COFLAM[30] = 7.76834451E-01;
  COFLAM[31] = -4.12502110E-02;
  COFLAM[32] = 1.28823920E+01;
  COFLAM[33] = -4.68358305E+00;
  COFLAM[34] = 9.78698425E-01;
  COFLAM[35] = -5.30333702E-02;
  COFLAM[36] = 1.07693097E+01;
  COFLAM[37] = -2.63761853E+00;
  COFLAM[38] = 5.22230696E-01;
  COFLAM[39] = -2.62543565E-02;
  COFLAM[40] = -1.15090990E+01;
  COFLAM[41] = 5.96351283E+00;
  COFLAM[42] = -5.83372723E-01;
  COFLAM[43] = 2.12079443E-02;
  COFLAM[44] = 5.95069553E+00;
  COFLAM[45] = -2.53093652E+00;
  COFLAM[46] = 7.43218355E-01;
  COFLAM[47] = -4.51955448E-02;
  COFLAM[48] = 1.15083669E+01;
  COFLAM[49] = -2.88590379E+00;
  COFLAM[50] = 5.49477563E-01;
  COFLAM[51] = -2.71842677E-02;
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
  COFD[112] = -1.24465883E+01;
  COFD[113] = 2.74395468E+00;
  COFD[114] = -1.44816789E-01;
  COFD[115] = 6.40923160E-03;
  COFD[116] = -1.58250249E+01;
  COFD[117] = 4.22424999E+00;
  COFD[118] = -3.34065524E-01;
  COFD[119] = 1.44899166E-02;
  COFD[120] = -1.50765022E+01;
  COFD[121] = 3.47529865E+00;
  COFD[122] = -2.39459410E-01;
  COFD[123] = 1.04982068E-02;
  COFD[124] = -1.63266075E+01;
  COFD[125] = 3.80888426E+00;
  COFD[126] = -2.81518975E-01;
  COFD[127] = 1.22683779E-02;
  COFD[128] = -1.50910695E+01;
  COFD[129] = 3.47529865E+00;
  COFD[130] = -2.39459410E-01;
  COFD[131] = 1.04982068E-02;
  COFD[132] = -2.11595239E+01;
  COFD[133] = 5.55326346E+00;
  COFD[134] = -4.81367060E-01;
  COFD[135] = 1.98777985E-02;
  COFD[136] = -1.63315128E+01;
  COFD[137] = 3.80888426E+00;
  COFD[138] = -2.81518975E-01;
  COFD[139] = 1.22683779E-02;
  COFD[140] = -1.73757634E+01;
  COFD[141] = 4.22173009E+00;
  COFD[142] = -3.33873676E-01;
  COFD[143] = 1.44873144E-02;
  COFD[144] = -1.24017835E+01;
  COFD[145] = 2.73189589E+00;
  COFD[146] = -1.43247253E-01;
  COFD[147] = 6.34092566E-03;
  COFD[148] = -1.57745921E+01;
  COFD[149] = 4.21409920E+00;
  COFD[150] = -3.33062255E-01;
  COFD[151] = 1.44597583E-02;
  COFD[152] = -1.49995879E+01;
  COFD[153] = 3.44541570E+00;
  COFD[154] = -2.35504279E-01;
  COFD[155] = 1.03234710E-02;
  COFD[156] = -1.62632517E+01;
  COFD[157] = 3.78232327E+00;
  COFD[158] = -2.78091020E-01;
  COFD[159] = 1.21204556E-02;
  COFD[160] = -1.50146503E+01;
  COFD[161] = 3.44541570E+00;
  COFD[162] = -2.35504279E-01;
  COFD[163] = 1.03234710E-02;
  COFD[164] = -2.09468921E+01;
  COFD[165] = 5.38953715E+00;
  COFD[166] = -4.50408675E-01;
  COFD[167] = 1.81529802E-02;
  COFD[168] = -1.62683772E+01;
  COFD[169] = 3.78232327E+00;
  COFD[170] = -2.78091020E-01;
  COFD[171] = 1.21204556E-02;
  COFD[172] = -1.73307748E+01;
  COFD[173] = 4.20606890E+00;
  COFD[174] = -3.32089585E-01;
  COFD[175] = 1.44206159E-02;
  COFD[176] = -1.72735143E+01;
  COFD[177] = 4.18497513E+00;
  COFD[178] = -3.29539027E-01;
  COFD[179] = 1.43182112E-02;
  COFD[180] = -1.15390117E+01;
  COFD[181] = 2.39766432E+00;
  COFD[182] = -9.82793103E-02;
  COFD[183] = 4.32017385E-03;
  COFD[184] = -1.44167015E+01;
  COFD[185] = 3.71828459E+00;
  COFD[186] = -2.70283303E-01;
  COFD[187] = 1.18033669E-02;
  COFD[188] = -1.40404440E+01;
  COFD[189] = 3.05140842E+00;
  COFD[190] = -1.84733119E-01;
  COFD[191] = 8.13948922E-03;
  COFD[192] = -1.52655779E+01;
  COFD[193] = 3.36052328E+00;
  COFD[194] = -2.24561609E-01;
  COFD[195] = 9.85226394E-03;
  COFD[196] = -1.40596703E+01;
  COFD[197] = 3.05140842E+00;
  COFD[198] = -1.84733119E-01;
  COFD[199] = 8.13948922E-03;
  COFD[200] = -2.08190297E+01;
  COFD[201] = 5.43015948E+00;
  COFD[202] = -4.69521166E-01;
  COFD[203] = 1.95260663E-02;
  COFD[204] = -1.52727568E+01;
  COFD[205] = 3.36052328E+00;
  COFD[206] = -2.24561609E-01;
  COFD[207] = 9.85226394E-03;
  COFD[208] = -1.60949759E+01;
  COFD[209] = 3.71484610E+00;
  COFD[210] = -2.69931604E-01;
  COFD[211] = 1.17921826E-02;
  COFD[212] = -1.60731016E+01;
  COFD[213] = 3.70643306E+00;
  COFD[214] = -2.69098650E-01;
  COFD[215] = 1.17672122E-02;
  COFD[216] = -1.50704901E+01;
  COFD[217] = 3.28270831E+00;
  COFD[218] = -2.14919154E-01;
  COFD[219] = 9.45426015E-03;
  COFD[220] = -1.38334846E+01;
  COFD[221] = 3.25876188E+00;
  COFD[222] = -2.12025538E-01;
  COFD[223] = 9.33788540E-03;
  COFD[224] = -1.76350845E+01;
  COFD[225] = 4.86306236E+00;
  COFD[226] = -4.11591341E-01;
  COFD[227] = 1.76374697E-02;
  COFD[228] = -1.71054606E+01;
  COFD[229] = 4.15727089E+00;
  COFD[230] = -3.26197712E-01;
  COFD[231] = 1.41845166E-02;
  COFD[232] = -1.83320058E+01;
  COFD[233] = 4.42763083E+00;
  COFD[234] = -3.57799694E-01;
  COFD[235] = 1.54119802E-02;
  COFD[236] = -1.71276808E+01;
  COFD[237] = 4.15727089E+00;
  COFD[238] = -3.26197712E-01;
  COFD[239] = 1.41845166E-02;
  COFD[240] = -2.04711744E+01;
  COFD[241] = 4.90612781E+00;
  COFD[242] = -3.64461703E-01;
  COFD[243] = 1.35314079E-02;
  COFD[244] = -1.83409264E+01;
  COFD[245] = 4.42763083E+00;
  COFD[246] = -3.57799694E-01;
  COFD[247] = 1.54119802E-02;
  COFD[248] = -1.93498229E+01;
  COFD[249] = 4.85326981E+00;
  COFD[250] = -4.10383457E-01;
  COFD[251] = 1.75874668E-02;
  COFD[252] = -1.92858700E+01;
  COFD[253] = 4.82656474E+00;
  COFD[254] = -4.07065338E-01;
  COFD[255] = 1.74490450E-02;
  COFD[256] = -1.80746607E+01;
  COFD[257] = 4.33375078E+00;
  COFD[258] = -3.46613360E-01;
  COFD[259] = 1.49664854E-02;
  COFD[260] = -2.12741450E+01;
  COFD[261] = 5.36983045E+00;
  COFD[262] = -4.66949298E-01;
  COFD[263] = 1.96230747E-02;
  COFD[264] = -1.60933178E+01;
  COFD[265] = 4.12239975E+00;
  COFD[266] = -3.21967435E-01;
  COFD[267] = 1.40137861E-02;
  COFD[268] = -1.94975069E+01;
  COFD[269] = 5.45465813E+00;
  COFD[270] = -4.72191282E-01;
  COFD[271] = 1.96222670E-02;
  COFD[272] = -1.93451923E+01;
  COFD[273] = 4.98023556E+00;
  COFD[274] = -4.24662415E-01;
  COFD[275] = 1.81182271E-02;
  COFD[276] = -2.07961757E+01;
  COFD[277] = 5.33167186E+00;
  COFD[278] = -4.64969079E-01;
  COFD[279] = 1.96541793E-02;
  COFD[280] = -1.93649094E+01;
  COFD[281] = 4.98023556E+00;
  COFD[282] = -4.24662415E-01;
  COFD[283] = 1.81182271E-02;
  COFD[284] = -1.74864760E+01;
  COFD[285] = 3.47858122E+00;
  COFD[286] = -1.45832160E-01;
  COFD[287] = 2.78394781E-03;
  COFD[288] = -2.08036231E+01;
  COFD[289] = 5.33167186E+00;
  COFD[290] = -4.64969079E-01;
  COFD[291] = 1.96541793E-02;
  COFD[292] = -2.11796367E+01;
  COFD[293] = 5.44727373E+00;
  COFD[294] = -4.71391887E-01;
  COFD[295] = 1.95937212E-02;
  COFD[296] = -2.11237647E+01;
  COFD[297] = 5.42708301E+00;
  COFD[298] = -4.69182457E-01;
  COFD[299] = 1.95137032E-02;
  COFD[300] = -2.04192662E+01;
  COFD[301] = 5.19184762E+00;
  COFD[302] = -4.48214261E-01;
  COFD[303] = 1.89828776E-02;
  COFD[304] = -2.15520811E+01;
  COFD[305] = 5.29044987E+00;
  COFD[306] = -4.30176835E-01;
  COFD[307] = 1.69893929E-02;
  COFD[308] = -1.89129476E+01;
  COFD[309] = 3.94989870E+00;
  COFD[310] = -2.16444590E-01;
  COFD[311] = 6.20106378E-03;
  COFD[312] = -1.15142749E+01;
  COFD[313] = 2.39129029E+00;
  COFD[314] = -9.74011757E-02;
  COFD[315] = 4.27981872E-03;
  COFD[316] = -1.43969980E+01;
  COFD[317] = 3.71538010E+00;
  COFD[318] = -2.69985830E-01;
  COFD[319] = 1.17938854E-02;
  COFD[320] = -1.40128425E+01;
  COFD[321] = 3.04430574E+00;
  COFD[322] = -1.83804326E-01;
  COFD[323] = 8.09903794E-03;
  COFD[324] = -1.52405047E+01;
  COFD[325] = 3.35424451E+00;
  COFD[326] = -2.23763317E-01;
  COFD[327] = 9.81839474E-03;
  COFD[328] = -1.40320699E+01;
  COFD[329] = 3.04430574E+00;
  COFD[330] = -1.83804326E-01;
  COFD[331] = 8.09903794E-03;
  COFD[332] = -2.07446991E+01;
  COFD[333] = 5.40970250E+00;
  COFD[334] = -4.67408342E-01;
  COFD[335] = 1.94554134E-02;
  COFD[336] = -1.52476841E+01;
  COFD[337] = 3.35424451E+00;
  COFD[338] = -2.23763317E-01;
  COFD[339] = 9.81839474E-03;
  COFD[340] = -1.60779565E+01;
  COFD[341] = 3.71205615E+00;
  COFD[342] = -2.69650779E-01;
  COFD[343] = 1.17835023E-02;
  COFD[344] = -1.60555728E+01;
  COFD[345] = 3.70344461E+00;
  COFD[346] = -2.68789275E-01;
  COFD[347] = 1.17571822E-02;
  COFD[348] = -1.50514837E+01;
  COFD[349] = 3.27883501E+00;
  COFD[350] = -2.14449247E-01;
  COFD[351] = 9.43528002E-03;
  COFD[352] = -1.80463808E+01;
  COFD[353] = 4.32625410E+00;
  COFD[354] = -3.45671307E-01;
  COFD[355] = 1.49267419E-02;
  COFD[356] = -2.03877648E+01;
  COFD[357] = 5.18377705E+00;
  COFD[358] = -4.47275096E-01;
  COFD[359] = 1.89465872E-02;
  COFD[360] = -1.50325607E+01;
  COFD[361] = 3.27500874E+00;
  COFD[362] = -2.13985695E-01;
  COFD[363] = 9.41658443E-03;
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
  COFTD[28] = 3.28376576E-01;
  COFTD[29] = 1.63281054E-04;
  COFTD[30] = -8.53639868E-08;
  COFTD[31] = 1.36609647E-11;
  COFTD[32] = 3.36611429E-01;
  COFTD[33] = 1.61517586E-04;
  COFTD[34] = -8.45005044E-08;
  COFTD[35] = 1.35503199E-11;
  COFTD[36] = 4.25669899E-01;
  COFTD[37] = 8.57080839E-05;
  COFTD[38] = -4.40938041E-08;
  COFTD[39] = 7.44327050E-12;
  COFTD[40] = 2.93003439E-01;
  COFTD[41] = 3.61965587E-04;
  COFTD[42] = -1.82569446E-07;
  COFTD[43] = 2.78232356E-11;
  COFTD[44] = 1.27212495E-01;
  COFTD[45] = 5.64490080E-04;
  COFTD[46] = -2.67236602E-07;
  COFTD[47] = 3.87296021E-11;
  COFTD[48] = 4.26375047E-01;
  COFTD[49] = 8.43531681E-05;
  COFTD[50] = -4.33421152E-08;
  COFTD[51] = 7.32435551E-12;
  COFTD[52] = 1.42938361E-01;
  COFTD[53] = 7.20339571E-05;
  COFTD[54] = -3.76490844E-08;
  COFTD[55] = 6.02045275E-12;
  COFTD[56] = 0.00000000E+00;
  COFTD[57] = 0.00000000E+00;
  COFTD[58] = 0.00000000E+00;
  COFTD[59] = 0.00000000E+00;
  COFTD[60] = 2.36553509E-01;
  COFTD[61] = 4.20793242E-04;
  COFTD[62] = -2.08228234E-07;
  COFTD[63] = 3.11985904E-11;
  COFTD[64] = 1.83297235E-01;
  COFTD[65] = 5.45489977E-04;
  COFTD[66] = -2.62927358E-07;
  COFTD[67] = 3.85957579E-11;
  COFTD[68] = 2.38333491E-01;
  COFTD[69] = 4.23959563E-04;
  COFTD[70] = -2.09795078E-07;
  COFTD[71] = 3.14333488E-11;
  COFTD[72] = -1.62004323E-01;
  COFTD[73] = 7.99240856E-04;
  COFTD[74] = -3.19961609E-07;
  COFTD[75] = 4.17818927E-11;
  COFTD[76] = 1.83650603E-01;
  COFTD[77] = 5.46541596E-04;
  COFTD[78] = -2.63434241E-07;
  COFTD[79] = 3.86701645E-11;
  COFTD[80] = 1.05208775E-01;
  COFTD[81] = 5.91703451E-04;
  COFTD[82] = -2.77538602E-07;
  COFTD[83] = 3.99692258E-11;
  COFTD[84] = 1.10217028E-01;
  COFTD[85] = 5.91754604E-04;
  COFTD[86] = -2.78041731E-07;
  COFTD[87] = 4.00883897E-11;
  COFTD[88] = 2.02900996E-01;
  COFTD[89] = 5.11489444E-04;
  COFTD[90] = -2.48569774E-07;
  COFTD[91] = 3.67121815E-11;
  COFTD[92] = -1.08255079E-02;
  COFTD[93] = 7.78686183E-04;
  COFTD[94] = -3.46573249E-07;
  COFTD[95] = 4.82597196E-11;
  COFTD[96] = -1.48883849E-01;
  COFTD[97] = 8.37847629E-04;
  COFTD[98] = -3.42317799E-07;
  COFTD[99] = 4.52591744E-11;
  COFTD[100] = 2.04261935E-01;
  COFTD[101] = 5.09601696E-04;
  COFTD[102] = -2.47782296E-07;
  COFTD[103] = 3.66104608E-11;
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

  // species 7: CH3
  Tci[7] = 1.316 * EPS[7];
  ai[7] = (5.55 * avogadro * avogadro * EPS[7] * boltzmann * 1e-24 * SIG[7] *
           SIG[7] * SIG[7]) /
          (wt[7] * wt[7]);
  bi[7] = 0.855 * avogadro * 1e-24 * SIG[7] * SIG[7] * SIG[7] / (wt[7]);
  acentric_i[7] = 0.0;

  // species 8: CH4
  // Imported from NIST
  Tci[8] = 190.560000;
  ai[8] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[8] * Tci[8] / (wt[8] * wt[8] * 45.990000);
  bi[8] = 0.08664 * Rcst * Tci[8] / (wt[8] * 45.990000);
  acentric_i[8] = 0.011000;

  // species 9: CO
  // Imported from NIST
  Tci[9] = 132.850000;
  ai[9] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[9] * Tci[9] / (wt[9] * wt[9] * 34.940000);
  bi[9] = 0.08664 * Rcst * Tci[9] / (wt[9] * 34.940000);
  acentric_i[9] = 0.045000;

  // species 10: CO2
  // Imported from NIST
  Tci[10] = 304.120000;
  ai[10] = 1e6 * 0.42748 * Rcst * Rcst * Tci[10] * Tci[10] /
           (wt[10] * wt[10] * 73.740000);
  bi[10] = 0.08664 * Rcst * Tci[10] / (wt[10] * 73.740000);
  acentric_i[10] = 0.225000;

  // species 11: CH2O
  Tci[11] = 1.316 * EPS[11];
  ai[11] = (5.55 * avogadro * avogadro * EPS[11] * boltzmann * 1e-24 * SIG[11] *
            SIG[11] * SIG[11]) /
           (wt[11] * wt[11]);
  bi[11] = 0.855 * avogadro * 1e-24 * SIG[11] * SIG[11] * SIG[11] / (wt[11]);
  acentric_i[11] = 0.0;

  // species 12: N2
  // Imported from NIST
  Tci[12] = 126.192000;
  ai[12] = 1e6 * 0.42748 * Rcst * Rcst * Tci[12] * Tci[12] /
           (wt[12] * wt[12] * 33.958000);
  bi[12] = 0.08664 * Rcst * Tci[12] / (wt[12] * 33.958000);
  acentric_i[12] = 0.037200;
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

  // species 7: CH3
  // Computed from Lennard-Jones
  sqrtOneOverTc[7] = 7.2642504557751e-02;
  sqrtAsti[7] = 9.8558148656101e+04;
  Bi[7] = 1.8791630452967e+00;
  Fomega[7] = 4.8508000000000e-01;

  // species 8: CH4
  // Imported from NIST
  sqrtOneOverTc[8] = 7.2440948474968e-02;
  sqrtAsti[8] = 9.5215224135411e+04;
  Bi[8] = 1.8605238111914e+00;
  Fomega[8] = 5.0213035482700e-01;

  // species 9: CO
  // Imported from NIST
  sqrtOneOverTc[9] = 8.6759935530451e-02;
  sqrtAsti[9] = 4.3619324712923e+04;
  Bi[9] = 9.7786303823350e-01;
  Fomega[9] = 5.5459948367500e-01;

  // species 10: CO2
  // Imported from NIST
  sqrtOneOverTc[10] = 5.7342616962522e-02;
  sqrtAsti[10] = 4.3746554457255e+04;
  Bi[10] = 6.7507625063210e-01;
  Fomega[10] = 8.2653709187500e-01;

  // species 11: CH2O
  // Computed from Lennard-Jones
  sqrtOneOverTc[11] = 3.9062261583604e-02;
  sqrtAsti[11] = 8.4274889632487e+04;
  Bi[11] = 7.9341968505345e-01;
  Fomega[11] = 4.8508000000000e-01;

  // species 12: N2
  // Imported from NIST
  sqrtOneOverTc[12] = 8.9019282240563e-02;
  sqrtAsti[12] = 4.2022083887070e+04;
  Bi[12] = 9.5558005529504e-01;
  Fomega[12] = 5.4259343186608e-01;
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
