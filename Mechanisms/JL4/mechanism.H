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
1  O
2  H
3  N
*/

// Species
#define CH4_ID 0
#define O2_ID 1
#define H2O_ID 2
#define N2_ID 3
#define CO_ID 4
#define CO2_ID 5
#define H2_ID 6

#define NUM_GAS_ELEMENTS 4  // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 7   // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 4 // Reactions in the homogeneous phase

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
  kk = 7;
  ii = 4;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 12.011000; // C
  awt[1] = 15.999000; // O
  awt[2] = 1.008000;  // H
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
  for (int id = 0; id < kd * 7; ++id) {
    ncf[id] = 0;
  }

  // CH4
  ncf[0 * kd + 0] = 1; // C
  ncf[0 * kd + 2] = 4; // H

  // O2
  ncf[1 * kd + 1] = 2; // O

  // H2O
  ncf[2 * kd + 2] = 2; // H
  ncf[2 * kd + 1] = 1; // O

  // N2
  ncf[3 * kd + 3] = 2; // N

  // CO
  ncf[4 * kd + 0] = 1; // C
  ncf[4 * kd + 1] = 1; // O

  // CO2
  ncf[5 * kd + 0] = 1; // C
  ncf[5 * kd + 1] = 2; // O

  // H2
  ncf[6 * kd + 2] = 2; // H
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[7] = {
  6.2332481456086768e-02, // CH4
  3.1251953247077940e-02, // O2
  5.5509297807382736e-02, // H2O
  3.5696437495537948e-02, // N2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  4.9603174603174605e-01, // H2
};
#endif
const amrex::Real h_global_imw[7] = {
  6.2332481456086768e-02, // CH4
  3.1251953247077940e-02, // O2
  5.5509297807382736e-02, // H2O
  3.5696437495537948e-02, // N2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
  4.9603174603174605e-01, // H2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[7] = {
  1.6042999999999999e+01, // CH4
  3.1998000000000001e+01, // O2
  1.8015000000000001e+01, // H2O
  2.8013999999999999e+01, // N2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  2.0160000000000000e+00, // H2
};
#endif
const amrex::Real h_global_mw[7] = {
  1.6042999999999999e+01, // CH4
  3.1998000000000001e+01, // O2
  1.8015000000000001e+01, // H2O
  2.8013999999999999e+01, // N2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
  2.0160000000000000e+00, // H2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 6.2332481456086768e-02; // CH4
  imw_new[1] = 3.1251953247077940e-02; // O2
  imw_new[2] = 5.5509297807382736e-02; // H2O
  imw_new[3] = 3.5696437495537948e-02; // N2
  imw_new[4] = 3.5701535166012141e-02; // CO
  imw_new[5] = 2.2722624917630486e-02; // CO2
  imw_new[6] = 4.9603174603174605e-01; // H2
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
  mw_new[0] = 1.6042999999999999e+01; // CH4
  mw_new[1] = 3.1998000000000001e+01; // O2
  mw_new[2] = 1.8015000000000001e+01; // H2O
  mw_new[3] = 2.8013999999999999e+01; // N2
  mw_new[4] = 2.8009999999999998e+01; // CO
  mw_new[5] = 4.4009000000000000e+01; // CO2
  mw_new[6] = 2.0160000000000000e+00; // H2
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
    // species 0: CH4
    species[0] =
      +(+5.149876130000000e+00 - Shift) +
      T * (-1.367097880000000e-02 +
           T * (4.918005990000000e-05 +
                T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))));
    // species 1: O2
    species[1] =
      +(+3.782456360000000e+00 - Shift) +
      T * (-2.996734160000000e-03 +
           T * (9.847302010000000e-06 +
                T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))));
    // species 2: H2O
    species[2] =
      +(+4.198640560000000e+00 - Shift) +
      T * (-2.036434100000000e-03 +
           T * (6.520402110000000e-06 +
                T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))));
    // species 3: N2
    species[3] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240400000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))));
    // species 4: CO
    species[4] =
      +(+3.579533470000000e+00 - Shift) +
      T * (-6.103536800000000e-04 +
           T * (1.016814330000000e-06 +
                T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))));
    // species 5: CO2
    species[5] =
      +(+2.356773520000000e+00 - Shift) +
      T * (8.984596770000000e-03 +
           T * (-7.123562690000000e-06 +
                T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))));
    // species 6: H2
    species[6] =
      +(+2.344331120000000e+00 - Shift) +
      T * (7.980520749999999e-03 +
           T * (-1.947815100000000e-05 +
                T * (2.015720940000000e-08 + T * (-7.376117610000001e-12))));
  } else {
    // species 0: CH4
    species[0] =
      +(+7.485149500000000e-02 - Shift) +
      T * (1.339094670000000e-02 +
           T * (-5.732858090000000e-06 +
                T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))));
    // species 1: O2
    species[1] =
      +(+3.282537840000000e+00 - Shift) +
      T * (1.483087540000000e-03 +
           T * (-7.579666690000000e-07 +
                T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))));
    // species 2: H2O
    species[2] =
      +(+3.033992490000000e+00 - Shift) +
      T * (2.176918040000000e-03 +
           T * (-1.640725180000000e-07 +
                T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))));
    // species 3: N2
    species[3] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487976800000000e-03 +
           T * (-5.684760000000000e-07 +
                T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))));
    // species 4: CO
    species[4] =
      +(+2.715185610000000e+00 - Shift) +
      T * (2.062527430000000e-03 +
           T * (-9.988257710000001e-07 +
                T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))));
    // species 5: CO2
    species[5] =
      +(+3.857460290000000e+00 - Shift) +
      T * (4.414370260000000e-03 +
           T * (-2.214814040000000e-06 +
                T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))));
    // species 6: H2
    species[6] =
      +(+3.337279200000000e+00 - Shift) +
      T * (-4.940247310000000e-05 +
           T * (4.994567780000000e-07 +
                T * (-1.795663940000000e-10 + T * (2.002553760000000e-14))));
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
    // species 0: CH4
    species[0] =
      -1.024664760000000e+04 * invT + (+9.791179889999999e+00 - Shift) -
      5.149876130000000e+00 * logT +
      T * (6.835489400000000e-03 +
           T * (-8.196676650000000e-06 +
                T * (4.039525216666667e-09 + T * (-8.334697800000000e-13))));
    // species 1: O2
    species[1] =
      -1.063943560000000e+03 * invT + (+1.247806300000001e-01 - Shift) -
      3.782456360000000e+00 * logT +
      T * (1.498367080000000e-03 +
           T * (-1.641217001666667e-06 +
                T * (8.067745908333334e-10 + T * (-1.621864185000000e-13))));
    // species 2: H2O
    species[2] =
      -3.029372670000000e+04 * invT + (+5.047672768000000e+00 - Shift) -
      4.198640560000000e+00 * logT +
      T * (1.018217050000000e-03 +
           T * (-1.086733685000000e-06 +
                T * (4.573308850000000e-10 + T * (-8.859890850000000e-14))));
    // species 3: N2
    species[3] =
      -1.020899900000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041202000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427000000000e-13))));
    // species 4: CO
    species[4] =
      -1.434408600000000e+04 * invT + (+7.112418999999992e-02 - Shift) -
      3.579533470000000e+00 * logT +
      T * (3.051768400000000e-04 +
           T * (-1.694690550000000e-07 +
                T * (-7.558382366666667e-11 + T * (4.522122495000000e-14))));
    // species 5: CO2
    species[5] =
      -4.837196970000000e+04 * invT + (-7.544278700000000e+00 - Shift) -
      2.356773520000000e+00 * logT +
      T * (-4.492298385000000e-03 +
           T * (1.187260448333333e-06 +
                T * (-2.049325183333333e-10 + T * (7.184977399999999e-15))));
    // species 6: H2
    species[6] =
      -9.179351730000000e+02 * invT + (+1.661320882000000e+00 - Shift) -
      2.344331120000000e+00 * logT +
      T * (-3.990260375000000e-03 +
           T * (3.246358500000000e-06 +
                T * (-1.679767450000000e-09 + T * (3.688058805000000e-13))));
  } else {
    // species 0: CH4
    species[0] =
      -9.468344590000001e+03 * invT + (-1.836246650500000e+01 - Shift) -
      7.485149500000000e-02 * logT +
      T * (-6.695473350000000e-03 +
           T * (9.554763483333333e-07 +
                T * (-1.019104458333333e-10 + T * (5.090761500000000e-15))));
    // species 1: O2
    species[1] =
      -1.088457720000000e+03 * invT + (-2.170693450000000e+00 - Shift) -
      3.282537840000000e+00 * logT +
      T * (-7.415437700000000e-04 +
           T * (1.263277781666667e-07 +
                T * (-1.745587958333333e-11 + T * (1.083588970000000e-15))));
    // species 2: H2O
    species[2] =
      -3.000429710000000e+04 * invT + (-1.932777610000000e+00 - Shift) -
      3.033992490000000e+00 * logT +
      T * (-1.088459020000000e-03 +
           T * (2.734541966666666e-08 +
                T * (8.086832250000000e-12 + T * (-8.410049600000000e-16))));
    // species 3: N2
    species[3] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439884000000000e-04 +
           T * (9.474600000000001e-08 +
                T * (-8.414198333333333e-12 + T * (3.376675500000000e-16))));
    // species 4: CO
    species[4] =
      -1.415187240000000e+04 * invT + (-5.103502110000000e+00 - Shift) -
      2.715185610000000e+00 * logT +
      T * (-1.031263715000000e-03 +
           T * (1.664709618333334e-07 +
                T * (-1.917108400000000e-11 + T * (1.018238580000000e-15))));
    // species 5: CO2
    species[5] =
      -4.875916600000000e+04 * invT + (+1.585822230000000e+00 - Shift) -
      3.857460290000000e+00 * logT +
      T * (-2.207185130000000e-03 +
           T * (3.691356733333334e-07 +
                T * (-4.362418233333334e-11 + T * (2.360420820000000e-15))));
    // species 6: H2
    species[6] =
      -9.501589220000000e+02 * invT + (+6.542302510000000e+00 - Shift) -
      3.337279200000000e+00 * logT +
      T * (2.470123655000000e-05 +
           T * (-8.324279633333333e-08 +
                T * (1.496386616666667e-11 + T * (-1.001276880000000e-15))));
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
    // species 0: CH4
    species[0] =
      +(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
      T * (-6.835489400000000e-03 +
           T * (1.639335330000000e-05 +
                T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))));
    // species 1: O2
    species[1] =
      +(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
      T * (-1.498367080000000e-03 +
           T * (3.282434003333333e-06 +
                T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))));
    // species 2: H2O
    species[2] =
      +(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
      T * (-1.018217050000000e-03 +
           T * (2.173467370000000e-06 +
                T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))));
    // species 3: N2
    species[3] =
      +(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
      T * (7.041202000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))));
    // species 4: CO
    species[4] =
      +(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
      T * (-3.051768400000000e-04 +
           T * (3.389381100000000e-07 +
                T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))));
    // species 5: CO2
    species[5] =
      +(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
      T * (4.492298385000000e-03 +
           T * (-2.374520896666666e-06 +
                T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))));
    // species 6: H2
    species[6] =
      +(+2.344331120000000e+00 - Shift) - 9.179351730000000e+02 * invT +
      T * (3.990260375000000e-03 +
           T * (-6.492717000000000e-06 +
                T * (5.039302350000000e-09 + T * (-1.475223522000000e-12))));
  } else {
    // species 0: CH4
    species[0] =
      +(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
      T * (6.695473350000000e-03 +
           T * (-1.910952696666667e-06 +
                T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))));
    // species 1: O2
    species[1] =
      +(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
      T * (7.415437700000000e-04 +
           T * (-2.526555563333333e-07 +
                T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))));
    // species 2: H2O
    species[2] =
      +(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
      T * (1.088459020000000e-03 +
           T * (-5.469083933333333e-08 +
                T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))));
    // species 3: N2
    species[3] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439884000000000e-04 +
           T * (-1.894920000000000e-07 +
                T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))));
    // species 4: CO
    species[4] =
      +(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
      T * (1.031263715000000e-03 +
           T * (-3.329419236666667e-07 +
                T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))));
    // species 5: CO2
    species[5] =
      +(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
      T * (2.207185130000000e-03 +
           T * (-7.382713466666667e-07 +
                T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))));
    // species 6: H2
    species[6] =
      +(+3.337279200000000e+00 - Shift) - 9.501589220000000e+02 * invT +
      T * (-2.470123655000000e-05 +
           T * (1.664855926666667e-07 +
                T * (-4.489159850000000e-11 + T * (4.005107520000000e-15))));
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
    // species 0: CH4
    species[0] =
      +5.149876130000000e+00 * logT - 4.641303760000000e+00 +
      T * (-1.367097880000000e-02 +
           T * (2.459002995000000e-05 +
                T * (-1.615810086666667e-08 + T * (4.167348900000000e-12))));
    // species 1: O2
    species[1] =
      +3.782456360000000e+00 * logT + 3.657675730000000e+00 +
      T * (-2.996734160000000e-03 +
           T * (4.923651005000000e-06 +
                T * (-3.227098363333333e-09 + T * (8.109320925000000e-13))));
    // species 2: H2O
    species[2] =
      +4.198640560000000e+00 * logT - 8.490322080000000e-01 +
      T * (-2.036434100000000e-03 +
           T * (3.260201055000000e-06 +
                T * (-1.829323540000000e-09 + T * (4.429945425000000e-13))));
    // species 3: N2
    species[3] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240400000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112135000000000e-13))));
    // species 4: CO
    species[4] =
      +3.579533470000000e+00 * logT + 3.508409280000000e+00 +
      T * (-6.103536800000000e-04 +
           T * (5.084071650000000e-07 +
                T * (3.023352946666667e-10 + T * (-2.261061247500000e-13))));
    // species 5: CO2
    species[5] =
      +2.356773520000000e+00 * logT + 9.901052220000000e+00 +
      T * (8.984596770000000e-03 +
           T * (-3.561781345000000e-06 +
                T * (8.197300733333333e-10 + T * (-3.592488700000000e-14))));
    // species 6: H2
    species[6] =
      +2.344331120000000e+00 * logT + 6.830102380000000e-01 +
      T * (7.980520749999999e-03 +
           T * (-9.739075499999999e-06 +
                T * (6.719069800000000e-09 + T * (-1.844029402500000e-12))));
  } else {
    // species 0: CH4
    species[0] =
      +7.485149500000000e-02 * logT + 1.843731800000000e+01 +
      T * (1.339094670000000e-02 +
           T * (-2.866429045000000e-06 +
                T * (4.076417833333333e-10 + T * (-2.545380750000000e-14))));
    // species 1: O2
    species[1] =
      +3.282537840000000e+00 * logT + 5.453231290000000e+00 +
      T * (1.483087540000000e-03 +
           T * (-3.789833345000000e-07 +
                T * (6.982351833333333e-11 + T * (-5.417944850000000e-15))));
    // species 2: H2O
    species[2] =
      +3.033992490000000e+00 * logT + 4.966770100000000e+00 +
      T * (2.176918040000000e-03 +
           T * (-8.203625899999999e-08 +
                T * (-3.234732900000000e-11 + T * (4.205024800000000e-15))));
    // species 3: N2
    species[3] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487976800000000e-03 +
           T * (-2.842380000000000e-07 +
                T * (3.365679333333333e-11 + T * (-1.688337750000000e-15))));
    // species 4: CO
    species[4] =
      +2.715185610000000e+00 * logT + 7.818687720000000e+00 +
      T * (2.062527430000000e-03 +
           T * (-4.994128855000000e-07 +
                T * (7.668433600000000e-11 + T * (-5.091192900000000e-15))));
    // species 5: CO2
    species[5] =
      +3.857460290000000e+00 * logT + 2.271638060000000e+00 +
      T * (4.414370260000000e-03 +
           T * (-1.107407020000000e-06 +
                T * (1.744967293333334e-10 + T * (-1.180210410000000e-14))));
    // species 6: H2
    species[6] =
      +3.337279200000000e+00 * logT - 3.205023310000000e+00 +
      T * (-4.940247310000000e-05 +
           T * (2.497283890000000e-07 +
                T * (-5.985546466666667e-11 + T * (5.006384400000000e-15))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: CH4
    species[0] =
      -1.367097880000000e-02 +
      T * (9.836011980000000e-05 +
           T * (-1.454229078000000e-07 + T * (6.667758240000000e-11)));
    // species 1: O2
    species[1] =
      -2.996734160000000e-03 +
      T * (1.969460402000000e-05 +
           T * (-2.904388527000000e-08 + T * (1.297491348000000e-11)));
    // species 2: H2O
    species[2] =
      -2.036434100000000e-03 +
      T * (1.304080422000000e-05 +
           T * (-1.646391186000000e-08 + T * (7.087912680000000e-12)));
    // species 3: N2
    species[3] =
      +1.408240400000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779416000000000e-12)));
    // species 4: CO
    species[4] =
      -6.103536800000000e-04 +
      T * (2.033628660000000e-06 +
           T * (2.721017652000000e-09 + T * (-3.617697996000000e-12)));
    // species 5: CO2
    species[5] =
      +8.984596770000000e-03 +
      T * (-1.424712538000000e-05 +
           T * (7.377570659999999e-09 + T * (-5.747981920000000e-13)));
    // species 6: H2
    species[6] =
      +7.980520749999999e-03 +
      T * (-3.895630200000000e-05 +
           T * (6.047162820000000e-08 + T * (-2.950447044000000e-11)));
  } else {
    // species 0: CH4
    species[0] =
      +1.339094670000000e-02 +
      T * (-1.146571618000000e-05 +
           T * (3.668776050000000e-09 + T * (-4.072609200000000e-13)));
    // species 1: O2
    species[1] =
      +1.483087540000000e-03 +
      T * (-1.515933338000000e-06 +
           T * (6.284116650000000e-10 + T * (-8.668711760000000e-14)));
    // species 2: H2O
    species[2] =
      +2.176918040000000e-03 +
      T * (-3.281450360000000e-07 +
           T * (-2.911259610000000e-10 + T * (6.728039680000000e-14)));
    // species 3: N2
    species[3] =
      +1.487976800000000e-03 +
      T * (-1.136952000000000e-06 +
           T * (3.029111400000000e-10 + T * (-2.701340400000000e-14)));
    // species 4: CO
    species[4] =
      +2.062527430000000e-03 +
      T * (-1.997651542000000e-06 +
           T * (6.901590240000000e-10 + T * (-8.145908640000000e-14)));
    // species 5: CO2
    species[5] =
      +4.414370260000000e-03 +
      T * (-4.429628080000000e-06 +
           T * (1.570470564000000e-09 + T * (-1.888336656000000e-13)));
    // species 6: H2
    species[6] =
      -4.940247310000000e-05 +
      T * (9.989135559999999e-07 +
           T * (-5.386991820000000e-10 + T * (8.010215040000000e-14)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[7]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 7; ++id) {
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
    // species 0: CH4
    result +=
      y[0] *
      (+(+5.149876130000000e+00 - Shift) +
       T * (-1.367097880000000e-02 +
            T * (4.918005990000000e-05 +
                 T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))))) *
      0.0623324814560868;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
    // species 3: N2
    result +=
      y[3] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
    // species 4: CO
    result +=
      y[4] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 5: CO2
    result +=
      y[5] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
    // species 6: H2
    result +=
      y[6] *
      (+(+2.344331120000000e+00 - Shift) +
       T * (7.980520749999999e-03 +
            T * (-1.947815100000000e-05 +
                 T * (2.015720940000000e-08 + T * (-7.376117610000001e-12))))) *
      0.4960317460317460;
  } else {
    // species 0: CH4
    result +=
      y[0] *
      (+(+7.485149500000000e-02 - Shift) +
       T * (1.339094670000000e-02 +
            T * (-5.732858090000000e-06 +
                 T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))))) *
      0.0623324814560868;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
    // species 3: N2
    result +=
      y[3] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 4: CO
    result +=
      y[4] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 5: CO2
    result +=
      y[5] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
    // species 6: H2
    result +=
      y[6] *
      (+(+3.337279200000000e+00 - Shift) +
       T * (-4.940247310000000e-05 +
            T * (4.994567780000000e-07 +
                 T * (-1.795663940000000e-10 + T * (2.002553760000000e-14))))) *
      0.4960317460317460;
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
  amrex::Real cvor[7]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 7; ++id) {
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
  amrex::Real hml[7];                        //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 7; ++id) {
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
    // species 0: CH4
    result +=
      y[0] *
      (+(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
       T * (-6.835489400000000e-03 +
            T * (1.639335330000000e-05 +
                 T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))))) *
      0.0623324814560868;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    // species 3: N2
    result +=
      y[3] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    // species 4: CO
    result +=
      y[4] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    // species 5: CO2
    result +=
      y[5] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    // species 6: H2
    result +=
      y[6] *
      (+(+2.344331120000000e+00 - Shift) - 9.179351730000000e+02 * invT +
       T * (3.990260375000000e-03 +
            T * (-6.492717000000000e-06 +
                 T * (5.039302350000000e-09 + T * (-1.475223522000000e-12))))) *
      0.4960317460317460;
  } else {
    // species 0: CH4
    result +=
      y[0] *
      (+(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
       T * (6.695473350000000e-03 +
            T * (-1.910952696666667e-06 +
                 T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))))) *
      0.0623324814560868;
    // species 1: O2
    result +=
      y[1] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    // species 2: H2O
    result +=
      y[2] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    // species 3: N2
    result +=
      y[3] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    // species 4: CO
    result +=
      y[4] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    // species 5: CO2
    result +=
      y[5] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    // species 6: H2
    result +=
      y[6] *
      (+(+3.337279200000000e+00 - Shift) - 9.501589220000000e+02 * invT +
       T * (-2.470123655000000e-05 +
            T * (1.664855926666667e-07 +
                 T * (-4.489159850000000e-11 + T * (4.005107520000000e-15))))) *
      0.4960317460317460;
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
  amrex::Real uml[7];                        //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 7; ++id) {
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
    // species 0: CH4
    result_mean +=
      y[0] *
      (+(+5.149876130000000e+00 - Shift) - 1.024664760000000e+04 * invT +
       T * (-6.835489400000000e-03 +
            T * (1.639335330000000e-05 +
                 T * (-1.211857565000000e-08 + T * (3.333879120000000e-12))))) *
      0.0623324814560868;
    result_cap +=
      y[0] *
      (+(+5.149876130000000e+00 - Shift) +
       T * (-1.367097880000000e-02 +
            T * (4.918005990000000e-05 +
                 T * (-4.847430260000000e-08 + T * (1.666939560000000e-11))))) *
      0.0623324814560868;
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
    // species 2: H2O
    result_mean +=
      y[2] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[2] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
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
    // species 4: CO
    result_mean +=
      y[4] *
      (+(+3.579533470000000e+00 - Shift) - 1.434408600000000e+04 * invT +
       T * (-3.051768400000000e-04 +
            T * (3.389381100000000e-07 +
                 T * (2.267514710000000e-10 + T * (-1.808848998000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[4] *
      (+(+3.579533470000000e+00 - Shift) +
       T * (-6.103536800000000e-04 +
            T * (1.016814330000000e-06 +
                 T * (9.070058840000000e-10 + T * (-9.044244990000000e-13))))) *
      0.0357015351660121;
    // species 5: CO2
    result_mean +=
      y[5] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[5] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
    // species 6: H2
    result_mean +=
      y[6] *
      (+(+2.344331120000000e+00 - Shift) - 9.179351730000000e+02 * invT +
       T * (3.990260375000000e-03 +
            T * (-6.492717000000000e-06 +
                 T * (5.039302350000000e-09 + T * (-1.475223522000000e-12))))) *
      0.4960317460317460;
    result_cap +=
      y[6] *
      (+(+2.344331120000000e+00 - Shift) +
       T * (7.980520749999999e-03 +
            T * (-1.947815100000000e-05 +
                 T * (2.015720940000000e-08 + T * (-7.376117610000001e-12))))) *
      0.4960317460317460;
  } else {
    // species 0: CH4
    result_mean +=
      y[0] *
      (+(+7.485149500000000e-02 - Shift) - 9.468344590000001e+03 * invT +
       T * (6.695473350000000e-03 +
            T * (-1.910952696666667e-06 +
                 T * (3.057313375000000e-10 + T * (-2.036304600000000e-14))))) *
      0.0623324814560868;
    result_cap +=
      y[0] *
      (+(+7.485149500000000e-02 - Shift) +
       T * (1.339094670000000e-02 +
            T * (-5.732858090000000e-06 +
                 T * (1.222925350000000e-09 + T * (-1.018152300000000e-13))))) *
      0.0623324814560868;
    // species 1: O2
    result_mean +=
      y[1] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    result_cap +=
      y[1] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 2: H2O
    result_mean +=
      y[2] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    result_cap +=
      y[2] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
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
    // species 4: CO
    result_mean +=
      y[4] *
      (+(+2.715185610000000e+00 - Shift) - 1.415187240000000e+04 * invT +
       T * (1.031263715000000e-03 +
            T * (-3.329419236666667e-07 +
                 T * (5.751325200000000e-11 + T * (-4.072954320000000e-15))))) *
      0.0357015351660121;
    result_cap +=
      y[4] *
      (+(+2.715185610000000e+00 - Shift) +
       T * (2.062527430000000e-03 +
            T * (-9.988257710000001e-07 +
                 T * (2.300530080000000e-10 + T * (-2.036477160000000e-14))))) *
      0.0357015351660121;
    // species 5: CO2
    result_mean +=
      y[5] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[5] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
    // species 6: H2
    result_mean +=
      y[6] *
      (+(+3.337279200000000e+00 - Shift) - 9.501589220000000e+02 * invT +
       T * (-2.470123655000000e-05 +
            T * (1.664855926666667e-07 +
                 T * (-4.489159850000000e-11 + T * (4.005107520000000e-15))))) *
      0.4960317460317460;
    result_cap +=
      y[6] *
      (+(+3.337279200000000e+00 - Shift) +
       T * (-4.940247310000000e-05 +
            T * (4.994567780000000e-07 +
                 T * (-1.795663940000000e-10 + T * (2.002553760000000e-14))))) *
      0.4960317460317460;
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
  amrex::Real sor[7]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 7; ++id) {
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
  amrex::Real sor[7];  //  temporary storage
  amrex::Real x[7];    //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 7; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (1.6042999999999999e+01 * YOW);
  x[1] = y[1] / (3.1998000000000001e+01 * YOW);
  x[2] = y[2] / (1.8015000000000001e+01 * YOW);
  x[3] = y[3] / (2.8013999999999999e+01 * YOW);
  x[4] = y[4] / (2.8009999999999998e+01 * YOW);
  x[5] = y[5] / (4.4009000000000000e+01 * YOW);
  x[6] = y[6] / (2.0160000000000000e+00 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 7; i++) {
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
  const amrex::Real tmin = 200.0;  // max lower bound for thermo def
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
  const amrex::Real tmin = 200.0;  // max lower bound for thermo def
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
  XW += x[0] * 1.6042999999999999e+01;     // CH4
  XW += x[1] * 3.1998000000000001e+01;     // O2
  XW += x[2] * 1.8015000000000001e+01;     // H2O
  XW += x[3] * 2.8013999999999999e+01;     // N2
  XW += x[4] * 2.8009999999999998e+01;     // CO
  XW += x[5] * 4.4009000000000000e+01;     // CO2
  XW += x[6] * 2.0160000000000000e+00;     // H2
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

  for (int i = 0; i < 7; i++) {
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
  W += c[0] * 1.6042999999999999e+01; // CH4
  W += c[1] * 3.1998000000000001e+01; // O2
  W += c[2] * 1.8015000000000001e+01; // H2O
  W += c[3] * 2.8013999999999999e+01; // N2
  W += c[4] * 2.8009999999999998e+01; // CO
  W += c[5] * 4.4009000000000000e+01; // CO2
  W += c[6] * 2.0160000000000000e+00; // H2

  for (int id = 0; id < 7; ++id) {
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
  XW += x[0] * 1.6042999999999999e+01;       // CH4
  XW += x[1] * 3.1998000000000001e+01;       // O2
  XW += x[2] * 1.8015000000000001e+01;       // H2O
  XW += x[3] * 2.8013999999999999e+01;       // N2
  XW += x[4] * 2.8009999999999998e+01;       // CO
  XW += x[5] * 4.4009000000000000e+01;       // CO2
  XW += x[6] * 2.0160000000000000e+00;       // H2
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

  for (int i = 0; i < 7; i++) {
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
  W += c[0] * 1.6042999999999999e+01; // CH4
  W += c[1] * 3.1998000000000001e+01; // O2
  W += c[2] * 1.8015000000000001e+01; // H2O
  W += c[3] * 2.8013999999999999e+01; // N2
  W += c[4] * 2.8009999999999998e+01; // CO
  W += c[5] * 4.4009000000000000e+01; // CO2
  W += c[6] * 2.0160000000000000e+00; // H2

  for (int id = 0; id < 7; ++id) {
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

  for (int i = 0; i < 7; i++) {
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
  XW += x[0] * 1.6042999999999999e+01; // CH4
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 2.8013999999999999e+01; // N2
  XW += x[4] * 2.8009999999999998e+01; // CO
  XW += x[5] * 4.4009000000000000e+01; // CO2
  XW += x[6] * 2.0160000000000000e+00; // H2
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
  W += c[0] * 1.6042999999999999e+01; // CH4
  W += c[1] * 3.1998000000000001e+01; // O2
  W += c[2] * 1.8015000000000001e+01; // H2O
  W += c[3] * 2.8013999999999999e+01; // N2
  W += c[4] * 2.8009999999999998e+01; // CO
  W += c[5] * 4.4009000000000000e+01; // CO2
  W += c[6] * 2.0160000000000000e+00; // H2

  for (int id = 0; id < 7; ++id) {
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

  for (int i = 0; i < 7; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 7; i++) {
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
  for (int i = 0; i < 7; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 7; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 7; i++) {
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

  for (int i = 0; i < 7; i++) {
    c[i] = rho * y[i] * imw(i);
  }
}

// convert x[species] (mole fracs) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKXTY(const amrex::Real x[], amrex::Real y[])
{
  amrex::Real XW = 0; // See Eq 4, 9 in CK Manual
  // Compute mean molecular wt first
  XW += x[0] * 1.6042999999999999e+01; // CH4
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 2.8013999999999999e+01; // N2
  XW += x[4] * 2.8009999999999998e+01; // CO
  XW += x[5] * 4.4009000000000000e+01; // CO2
  XW += x[6] * 2.0160000000000000e+00; // H2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 1.6042999999999999e+01 * XWinv;
  y[1] = x[1] * 3.1998000000000001e+01 * XWinv;
  y[2] = x[2] * 1.8015000000000001e+01 * XWinv;
  y[3] = x[3] * 2.8013999999999999e+01 * XWinv;
  y[4] = x[4] * 2.8009999999999998e+01 * XWinv;
  y[5] = x[5] * 4.4009000000000000e+01 * XWinv;
  y[6] = x[6] * 2.0160000000000000e+00 * XWinv;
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
  for (int id = 0; id < 7; ++id) {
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
  XW += x[0] * 1.6042999999999999e+01; // CH4
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 2.8013999999999999e+01; // N2
  XW += x[4] * 2.8009999999999998e+01; // CO
  XW += x[5] * 4.4009000000000000e+01; // CO2
  XW += x[6] * 2.0160000000000000e+00; // H2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 7; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 7; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 7; ++id) {
    x[id] = c[id] * sumCinv;
  }
}

// convert c[species] (molar conc) to y[species] (mass fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTY(const amrex::Real c[], amrex::Real y[])
{
  amrex::Real CW = 0; // See Eq 12 in CK Manual
  // compute denominator in eq 12 first
  CW += c[0] * 1.6042999999999999e+01; // CH4
  CW += c[1] * 3.1998000000000001e+01; // O2
  CW += c[2] * 1.8015000000000001e+01; // H2O
  CW += c[3] * 2.8013999999999999e+01; // N2
  CW += c[4] * 2.8009999999999998e+01; // CO
  CW += c[5] * 4.4009000000000000e+01; // CO2
  CW += c[6] * 2.0160000000000000e+00; // H2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 1.6042999999999999e+01 * CWinv;
  y[1] = c[1] * 3.1998000000000001e+01 * CWinv;
  y[2] = c[2] * 1.8015000000000001e+01 * CWinv;
  y[3] = c[3] * 2.8013999999999999e+01 * CWinv;
  y[4] = c[4] * 2.8009999999999998e+01 * CWinv;
  y[5] = c[5] * 4.4009000000000000e+01 * CWinv;
  y[6] = c[6] * 2.0160000000000000e+00 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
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
  for (int id = 0; id < 7; ++id) {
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
  for (int id = 0; id < 7; ++id) {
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
  for (int id = 0; id < 7; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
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
  cvms[0] *= 5.182610869633635e+06; // CH4
  cvms[1] *= 2.598431970171023e+06; // O2
  cvms[2] *= 4.615299815794193e+06; // H2O
  cvms[3] *= 2.967966951578939e+06; // N2
  cvms[4] *= 2.968390795484913e+06; // CO
  cvms[5] *= 1.889264154639560e+06; // CO2
  cvms[6] *= 4.124237409798234e+07; // H2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 5.182610869633635e+06; // CH4
  cpms[1] *= 2.598431970171023e+06; // O2
  cpms[2] *= 4.615299815794193e+06; // H2O
  cpms[3] *= 2.967966951578939e+06; // N2
  cpms[4] *= 2.968390795484913e+06; // CO
  cpms[5] *= 1.889264154639560e+06; // CO2
  cpms[6] *= 4.124237409798234e+07; // H2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 7; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 7; i++) {
    hms[i] *= RT * imw(i);
  }
}

// Returns the entropies in mass units (Eq 28.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSMS(const amrex::Real T, amrex::Real sms[])
{
  speciesEntropy(sms, T);
  // multiply by R/molecularweight
  sms[0] *= 5.182610869633635e+06; // CH4
  sms[1] *= 2.598431970171023e+06; // O2
  sms[2] *= 4.615299815794193e+06; // H2O
  sms[3] *= 2.967966951578939e+06; // N2
  sms[4] *= 2.968390795484913e+06; // CO
  sms[5] *= 1.889264154639560e+06; // CO2
  sms[6] *= 4.124237409798234e+07; // H2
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

  // reaction 0: 2 CH4 + O2 => 2 CO + 4 H2
  qf[0] = std::sqrt(amrex::max(sc[0], amrex::Real(0.0))) *
          pow(amrex::max(sc[1], amrex::Real(0.0)), 1.25);
  qr[0] = 0.0;

  // reaction 1: CH4 + H2O <=> CO + 3 H2
  qf[1] = sc[0] * sc[2];
  qr[1] = sc[4] * sc[6] * sc[6] * sc[6];

  // reaction 2: 2 H2 + O2 => 2 H2O
  qf[2] = pow(amrex::max(sc[1], amrex::Real(0.0)), 1.5) *
          pow(amrex::max(sc[6], amrex::Real(0.0)), 0.25);
  qr[2] = 0.0;

  // reaction 3: CO + H2O <=> CO2 + H2
  qf[3] = sc[2] * sc[4];
  qr[3] = sc[5] * sc[6];

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 7; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[7];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[7] = {}, inv_ge[7] = {};
  if (kc_fast) {
    for (int i = 0; i < 7; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // reference concentration: P_atm / (RT) in inverse mol/m^3
  amrex::Real refC = 101325 / 8.31446261815324 * invT;
  [[maybe_unused]] amrex::Real refCinv = 1 / refC;

  // Evaluate the kfs
  [[maybe_unused]] amrex::Real k_f, Corr;

  // reaction 0:  2 CH4 + O2 => 2 CO + 4 H2
  k_f = 1236450565.12584 * exp(-(15096.586004963) * invT);
  qf[0] *= k_f;
  // reaction 1:  CH4 + H2O <=> CO + 3 H2
  k_f = 300000.0 * exp(-(15096.586004963) * invT);
  qf[1] *= k_f;
  qr[1] *=
    k_f *
    (kc_fast ? (inv_ge[6] * ge[0] * inv_ge[6] * inv_ge[6] * inv_ge[4] * ge[2])
             : exp(-(g_RT[0] + g_RT[2] - g_RT[4] - 3.000000 * g_RT[6]))) *
    ((refCinv * refCinv));
  // reaction 2:  2 H2 + O2 => 2 H2O
  k_f = 191159684557179.0 * (invT)*exp(-(20128.7813399506) * invT);
  qf[2] *= k_f;
  // reaction 3:  CO + H2O <=> CO2 + H2
  k_f = 2750000.0 * exp(-(10064.3906699753) * invT);
  qf[3] *= k_f;
  qr[3] *= k_f * (kc_fast ? (inv_ge[6] * ge[4] * inv_ge[5] * ge[2])
                          : exp(-(g_RT[2] + g_RT[4] - g_RT[5] - g_RT[6])));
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

  for (int i = 0; i < 7; ++i) {
    wdot[i] = 0.0;
  }

  // compute the mixture concentration
  [[maybe_unused]] amrex::Real mixture = 0.0;
  for (int i = 0; i < 7; ++i) {
    mixture += sc[i];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[7];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[7] = {}, inv_ge[7] = {};
  if (kc_fast) {
    for (int i = 0; i < 7; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  {
    // reaction 0:  2 CH4 + O2 => 2 CO + 4 H2
    const amrex::Real k_f = 1236450565.12584 * exp(-(15096.586004963) * invT);
    const amrex::Real qf =
      k_f * (std::sqrt(amrex::max(sc[0], amrex::Real(0.0))) *
             pow(amrex::max(sc[1], amrex::Real(0.0)), 1.25));
    const amrex::Real qr = 0.0;
    const amrex::Real qdot = qf - qr;
    wdot[0] -= 2.000000 * qdot;
    wdot[1] -= qdot;
    wdot[4] += 2.000000 * qdot;
    wdot[6] += 4.000000 * qdot;
  }

  {
    // reaction 1:  CH4 + H2O <=> CO + 3 H2
    const amrex::Real k_f = 300000.0 * exp(-(15096.586004963) * invT);
    const amrex::Real qf = k_f * (sc[0] * sc[2]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[0] * inv_ge[6] * inv_ge[6] * inv_ge[4] * ge[2])
               : exp(-(g_RT[0] + g_RT[2] - g_RT[4] - 3.000000 * g_RT[6]))) *
      ((refCinv * refCinv)) * (sc[4] * sc[6] * sc[6] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[0] -= qdot;
    wdot[2] -= qdot;
    wdot[4] += qdot;
    wdot[6] += 3.000000 * qdot;
  }

  {
    // reaction 2:  2 H2 + O2 => 2 H2O
    const amrex::Real k_f =
      191159684557179.0 * (invT)*exp(-(20128.7813399506) * invT);
    const amrex::Real qf =
      k_f * (pow(amrex::max(sc[1], amrex::Real(0.0)), 1.5) *
             pow(amrex::max(sc[6], amrex::Real(0.0)), 0.25));
    const amrex::Real qr = 0.0;
    const amrex::Real qdot = qf - qr;
    wdot[1] -= qdot;
    wdot[2] += 2.000000 * qdot;
    wdot[6] -= 2.000000 * qdot;
  }

  {
    // reaction 3:  CO + H2O <=> CO2 + H2
    const amrex::Real k_f = 2750000.0 * exp(-(10064.3906699753) * invT);
    const amrex::Real qf = k_f * (sc[2] * sc[4]);
    const amrex::Real qr =
      k_f *
      (kc_fast ? (inv_ge[6] * ge[4] * inv_ge[5] * ge[2])
               : exp(-(g_RT[2] + g_RT[4] - g_RT[5] - g_RT[6]))) *
      (sc[5] * sc[6]);
    const amrex::Real qdot = qf - qr;
    wdot[2] -= qdot;
    wdot[4] -= qdot;
    wdot[5] += qdot;
    wdot[6] += qdot;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 7; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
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
  amrex::Real c[7]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 7; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 7; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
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
  amrex::Real c[7]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 7; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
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
  amrex::Real c[7]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 7; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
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
  amrex::Real c[7];   // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 1.6042999999999999e+01; // CH4
  XW += x[1] * 3.1998000000000001e+01; // O2
  XW += x[2] * 1.8015000000000001e+01; // H2O
  XW += x[3] * 2.8013999999999999e+01; // N2
  XW += x[4] * 2.8009999999999998e+01; // CO
  XW += x[5] * 4.4009000000000000e+01; // CO2
  XW += x[6] * 2.0160000000000000e+00; // H2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 7; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 7; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0; // CH4
  kcharge[1] = 0; // O2
  kcharge[2] = 0; // H2O
  kcharge[3] = 0; // N2
  kcharge[4] = 0; // CO
  kcharge[5] = 0; // CO2
  kcharge[6] = 0; // H2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[7];
  CKCHRG(kchrg);

  for (int id = 0; id < 7; ++id) {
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
  constexpr int n_entries = jacobian_entry<Precond, Csr>(64, 46, 46);
  for (int i = 0; i < n_entries; i++) {
    J[i] = 0.0;
  }

  amrex::Real wdot[7];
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
  for (int k = 0; k < 7; ++k) {
    mixture += sc[k];
  }

  // compute the Gibbs free energy
  amrex::Real g_RT[7];
  gibbs(g_RT, T);
  // Kc from shared exp(-g/RT) factors where no factor or partial product can
  // overflow (checked by CEPTR on this T range); exp of the sum otherwise and
  // in single precision
  const bool kc_fast =
    sizeof(amrex::Real) == sizeof(double) && T >= 200.0 && T <= 10000.0;
  [[maybe_unused]] amrex::Real ge[7] = {}, inv_ge[7] = {};
  if (kc_fast) {
    for (int i = 0; i < 7; ++i) {
      ge[i] = exp(-g_RT[i]);
      inv_ge[i] = 1.0 / ge[i];
    }
  }

  // compute the species enthalpy
  amrex::Real h_RT[7];
  speciesEnthalpy(h_RT, T);

  [[maybe_unused]] amrex::Real phi_f, k_f, k_r, phi_r, Kc, q, q_nocor, Corr,
    alpha;
  [[maybe_unused]] amrex::Real dlnkfdT, dlnk0dT, dlnKcdT, dkrdT, dqdT;
  [[maybe_unused]] amrex::Real dqdci, dcdc_fac, dqdc[7];
  [[maybe_unused]] amrex::Real Pr, fPr, F, k_0, lnPr;
  [[maybe_unused]] amrex::Real lnFcent, troe_c, troe_n, troePr_den, troePr,
    troe;
  [[maybe_unused]] amrex::Real Fcent1, Fcent2, Fcent3, Fcent;
  [[maybe_unused]] amrex::Real dlnFdc, dlnFdn, dlnFdcn_fac;
  [[maybe_unused]] amrex::Real dlnPrdT, dlnfPrdT, dlnFdT, dlnFcentdT, dlnFdlnPr,
    dlnCorrdT;
  // reaction 0: 2 CH4 + O2 => 2 CO + 4 H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = std::sqrt(amrex::max(sc[0], amrex::Real(0.0))) *
          pow(amrex::max(sc[1], amrex::Real(0.0)), 1.25);
  k_f = 1236450565.12584 * exp(-(15096.586004963) * invT);
  dlnkfdT = (15096.586004963) * invT2;
  // rate of progress
  q = k_f * phi_f;
  dqdT = dlnkfdT * k_f * phi_f;
  // update wdot
  wdot[0] -= 2 * q; // CH4
  wdot[1] -= q;     // O2
  wdot[4] += 2 * q; // CO
  wdot[6] += 4 * q; // H2
  dqdci = +k_f * 0.5 * pow(amrex::max(sc[0], amrex::Real(1e-16)), -0.5) *
          pow(amrex::max(sc[1], amrex::Real(0.0)), 1.25);
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] += -2 * dqdci;  // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(1, 6, 6)] -= dqdci;       // dwdot[O2]/d[CH4]
  J[jacobian_entry<Precond, Csr>(4, 19, 19)] += 2 * dqdci; // dwdot[CO]/d[CH4]
  J[jacobian_entry<Precond, Csr>(6, 31, 31)] += 4 * dqdci; // dwdot[H2]/d[CH4]
  dqdci = +k_f * std::sqrt(amrex::max(sc[0], amrex::Real(0.0))) * 1.25 *
          pow(amrex::max(sc[1], amrex::Real(0.0)), 0.25);
  J[jacobian_entry<Precond, Csr>(8, 1, 1)] += -2 * dqdci;   // dwdot[CH4]/d[O2]
  J[jacobian_entry<Precond, Csr>(9, 7, 7)] -= dqdci;        // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(12, 20, 20)] += 2 * dqdci; // dwdot[CO]/d[O2]
  J[jacobian_entry<Precond, Csr>(14, 32, 32)] += 4 * dqdci; // dwdot[H2]/d[O2]
  J[jacobian_entry<Precond, Csr>(56, 5, 5)] += -2 * dqdT;   // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(57, 9, 9)] -= dqdT;        // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(60, 25, 25)] += 2 * dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(62, 37, 37)] += 4 * dqdT;  // dwdot[H2]/dT

  // reaction 1: CH4 + H2O <=> CO + 3 H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[0] * sc[2];
  k_f = 300000.0 * exp(-(15096.586004963) * invT);
  dlnkfdT = (15096.586004963) * invT2;
  // reverse
  phi_r = sc[4] * sc[6] * sc[6] * sc[6];
  Kc = (refC * refC) *
       (kc_fast ? (ge[6] * inv_ge[0] * ge[6] * ge[6] * ge[4] * inv_ge[2])
                : exp(g_RT[0] + g_RT[2] - g_RT[4] - 3.000000 * g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT =
    invT * (-(h_RT[0] + h_RT[2]) + (h_RT[4] + 3.000000 * h_RT[6]) - 2.000000);
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[0] -= q;     // CH4
  wdot[2] -= q;     // H2O
  wdot[4] += q;     // CO
  wdot[6] += 3 * q; // H2
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(0, 0, 0)] -= dqdci;       // dwdot[CH4]/d[CH4]
  J[jacobian_entry<Precond, Csr>(2, 10, 10)] -= dqdci;     // dwdot[H2O]/d[CH4]
  J[jacobian_entry<Precond, Csr>(4, 19, 19)] += dqdci;     // dwdot[CO]/d[CH4]
  J[jacobian_entry<Precond, Csr>(6, 31, 31)] += 3 * dqdci; // dwdot[H2]/d[CH4]
  dqdci = +k_f * sc[0];
  J[jacobian_entry<Precond, Csr>(16, 2, 2)] -= dqdci;       // dwdot[CH4]/d[H2O]
  J[jacobian_entry<Precond, Csr>(18, 12, 12)] -= dqdci;     // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(20, 21, 21)] += dqdci;     // dwdot[CO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(22, 33, 33)] += 3 * dqdci; // dwdot[H2]/d[H2O]
  dqdci = -k_r * sc[6] * sc[6] * sc[6];
  J[jacobian_entry<Precond, Csr>(32, 3, 3)] -= dqdci;       // dwdot[CH4]/d[CO]
  J[jacobian_entry<Precond, Csr>(34, 13, 13)] -= dqdci;     // dwdot[H2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(36, 22, 22)] += dqdci;     // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(38, 34, 34)] += 3 * dqdci; // dwdot[H2]/d[CO]
  dqdci = -k_r * sc[4] * 3.000000 * sc[6] * sc[6];
  J[jacobian_entry<Precond, Csr>(48, 4, 4)] -= dqdci;       // dwdot[CH4]/d[H2]
  J[jacobian_entry<Precond, Csr>(50, 15, 15)] -= dqdci;     // dwdot[H2O]/d[H2]
  J[jacobian_entry<Precond, Csr>(52, 24, 24)] += dqdci;     // dwdot[CO]/d[H2]
  J[jacobian_entry<Precond, Csr>(54, 36, 36)] += 3 * dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(56, 5, 5)] -= dqdT;        // dwdot[CH4]/dT
  J[jacobian_entry<Precond, Csr>(58, 16, 16)] -= dqdT;      // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(60, 25, 25)] += dqdT;      // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(62, 37, 37)] += 3 * dqdT;  // dwdot[H2]/dT

  // reaction 2: 2 H2 + O2 => 2 H2O
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = pow(amrex::max(sc[1], amrex::Real(0.0)), 1.5) *
          pow(amrex::max(sc[6], amrex::Real(0.0)), 0.25);
  k_f = 191159684557179.0 * (invT)*exp(-(20128.7813399506) * invT);
  dlnkfdT = -1 * invT + (20128.7813399506) * invT2;
  // rate of progress
  q = k_f * phi_f;
  dqdT = dlnkfdT * k_f * phi_f;
  // update wdot
  wdot[1] -= q;     // O2
  wdot[2] += 2 * q; // H2O
  wdot[6] -= 2 * q; // H2
  dqdci = +k_f * 1.5 * std::sqrt(amrex::max(sc[1], amrex::Real(0.0))) *
          pow(amrex::max(sc[6], amrex::Real(0.0)), 0.25);
  J[jacobian_entry<Precond, Csr>(9, 7, 7)] -= dqdci;         // dwdot[O2]/d[O2]
  J[jacobian_entry<Precond, Csr>(10, 11, 11)] += 2 * dqdci;  // dwdot[H2O]/d[O2]
  J[jacobian_entry<Precond, Csr>(14, 32, 32)] += -2 * dqdci; // dwdot[H2]/d[O2]
  dqdci = +k_f * pow(amrex::max(sc[1], amrex::Real(0.0)), 1.5) * 0.25 *
          pow(amrex::max(sc[6], amrex::Real(1e-16)), -0.75);
  J[jacobian_entry<Precond, Csr>(49, 8, 8)] -= dqdci;        // dwdot[O2]/d[H2]
  J[jacobian_entry<Precond, Csr>(50, 15, 15)] += 2 * dqdci;  // dwdot[H2O]/d[H2]
  J[jacobian_entry<Precond, Csr>(54, 36, 36)] += -2 * dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(57, 9, 9)] -= dqdT;         // dwdot[O2]/dT
  J[jacobian_entry<Precond, Csr>(58, 16, 16)] += 2 * dqdT;   // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(62, 37, 37)] += -2 * dqdT;  // dwdot[H2]/dT

  // reaction 3: CO + H2O <=> CO2 + H2
  // a non-third-body and non-pressure-fall-off reaction
  // forward
  phi_f = sc[2] * sc[4];
  k_f = 2750000.0 * exp(-(10064.3906699753) * invT);
  dlnkfdT = (10064.3906699753) * invT2;
  // reverse
  phi_r = sc[5] * sc[6];
  Kc =
    (kc_fast ? (ge[6] * inv_ge[4] * ge[5] * inv_ge[2])
             : exp(g_RT[2] + g_RT[4] - g_RT[5] - g_RT[6]));
  k_r = k_f / Kc;
  dlnKcdT = invT * (-(h_RT[2] + h_RT[4]) + (h_RT[5] + h_RT[6]));
  dkrdT = (dlnkfdT - dlnKcdT) * k_r;
  // rate of progress
  q = k_f * phi_f - k_r * phi_r;
  dqdT = (dlnkfdT * k_f * phi_f - dkrdT * phi_r);
  // update wdot
  wdot[2] -= q; // H2O
  wdot[4] -= q; // CO
  wdot[5] += q; // CO2
  wdot[6] += q; // H2
  dqdci = +k_f * sc[4];
  J[jacobian_entry<Precond, Csr>(18, 12, 12)] -= dqdci; // dwdot[H2O]/d[H2O]
  J[jacobian_entry<Precond, Csr>(20, 21, 21)] -= dqdci; // dwdot[CO]/d[H2O]
  J[jacobian_entry<Precond, Csr>(21, 26, 26)] += dqdci; // dwdot[CO2]/d[H2O]
  J[jacobian_entry<Precond, Csr>(22, 33, 33)] += dqdci; // dwdot[H2]/d[H2O]
  dqdci = +k_f * sc[2];
  J[jacobian_entry<Precond, Csr>(34, 13, 13)] -= dqdci; // dwdot[H2O]/d[CO]
  J[jacobian_entry<Precond, Csr>(36, 22, 22)] -= dqdci; // dwdot[CO]/d[CO]
  J[jacobian_entry<Precond, Csr>(37, 27, 27)] += dqdci; // dwdot[CO2]/d[CO]
  J[jacobian_entry<Precond, Csr>(38, 34, 34)] += dqdci; // dwdot[H2]/d[CO]
  dqdci = -k_r * sc[6];
  J[jacobian_entry<Precond, Csr>(42, 14, 14)] -= dqdci; // dwdot[H2O]/d[CO2]
  J[jacobian_entry<Precond, Csr>(44, 23, 23)] -= dqdci; // dwdot[CO]/d[CO2]
  J[jacobian_entry<Precond, Csr>(45, 28, 28)] += dqdci; // dwdot[CO2]/d[CO2]
  J[jacobian_entry<Precond, Csr>(46, 35, 35)] += dqdci; // dwdot[H2]/d[CO2]
  dqdci = -k_r * sc[5];
  J[jacobian_entry<Precond, Csr>(50, 15, 15)] -= dqdci; // dwdot[H2O]/d[H2]
  J[jacobian_entry<Precond, Csr>(52, 24, 24)] -= dqdci; // dwdot[CO]/d[H2]
  J[jacobian_entry<Precond, Csr>(53, 29, 29)] += dqdci; // dwdot[CO2]/d[H2]
  J[jacobian_entry<Precond, Csr>(54, 36, 36)] += dqdci; // dwdot[H2]/d[H2]
  J[jacobian_entry<Precond, Csr>(58, 16, 16)] -= dqdT;  // dwdot[H2O]/dT
  J[jacobian_entry<Precond, Csr>(60, 25, 25)] -= dqdT;  // dwdot[CO]/dT
  J[jacobian_entry<Precond, Csr>(61, 30, 30)] += dqdT;  // dwdot[CO2]/dT
  J[jacobian_entry<Precond, Csr>(62, 37, 37)] += dqdT;  // dwdot[H2]/dT

  amrex::Real c_R[7], dcRdT[7], e_RT[7];
  amrex::Real* eh_RT;
  if (consP == 1) {
    cp_R(c_R, T);
    dcvpRdT(dcRdT, T);
    eh_RT = &h_RT[0];
  } else {
    cv_R(c_R, T);
    dcvpRdT(dcRdT, T);
    for (int k = 0; k < 7; ++k) {
      e_RT[k] = h_RT[k] - 1.0;
    }
    eh_RT = &e_RT[0];
  }

  amrex::Real cmix = 0.0, ehmix = 0.0, dcmixdT = 0.0, dehmixdT = 0.0;
  if constexpr (Csr) {
    for (int k = 0; k < 7; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
    }
    if constexpr (Precond) {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[5];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[9];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[16];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[18];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[25];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[30];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[37];
    } else {
      dehmixdT += invT * (c_R[0] - eh_RT[0]) * wdot[0] + eh_RT[0] * J[5];
      dehmixdT += invT * (c_R[1] - eh_RT[1]) * wdot[1] + eh_RT[1] * J[9];
      dehmixdT += invT * (c_R[2] - eh_RT[2]) * wdot[2] + eh_RT[2] * J[16];
      dehmixdT += invT * (c_R[3] - eh_RT[3]) * wdot[3] + eh_RT[3] * J[18];
      dehmixdT += invT * (c_R[4] - eh_RT[4]) * wdot[4] + eh_RT[4] * J[25];
      dehmixdT += invT * (c_R[5] - eh_RT[5]) * wdot[5] + eh_RT[5] * J[30];
      dehmixdT += invT * (c_R[6] - eh_RT[6]) * wdot[6] + eh_RT[6] * J[37];
    }
  } else {
    for (int k = 0; k < 7; ++k) {
      cmix += c_R[k] * sc[k];
      dcmixdT += dcRdT[k] * sc[k];
      ehmix += eh_RT[k] * wdot[k];
      dehmixdT += invT * (c_R[k] - eh_RT[k]) * wdot[k] + eh_RT[k] * J[56 + k];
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
      dehmixdc += eh_RT[1] * J[6];
      dehmixdc += eh_RT[2] * J[10];
      dehmixdc += eh_RT[4] * J[19];
      dehmixdc += eh_RT[6] * J[31];
      J[38] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[7];
      dehmixdc += eh_RT[2] * J[11];
      dehmixdc += eh_RT[4] * J[20];
      dehmixdc += eh_RT[6] * J[32];
      J[39] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[2] * J[12];
      dehmixdc += eh_RT[4] * J[21];
      dehmixdc += eh_RT[5] * J[26];
      dehmixdc += eh_RT[6] * J[33];
      J[40] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[3] * J[17];
      J[41] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[2] * J[13];
      dehmixdc += eh_RT[4] * J[22];
      dehmixdc += eh_RT[5] * J[27];
      dehmixdc += eh_RT[6] * J[34];
      J[42] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[2] * J[14];
      dehmixdc += eh_RT[4] * J[23];
      dehmixdc += eh_RT[5] * J[28];
      dehmixdc += eh_RT[6] * J[35];
      J[43] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[8];
      dehmixdc += eh_RT[2] * J[15];
      dehmixdc += eh_RT[4] * J[24];
      dehmixdc += eh_RT[5] * J[29];
      dehmixdc += eh_RT[6] * J[36];
      J[44] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      // dTdot/dT
      J[45] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    } else {
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[0];
      dehmixdc += eh_RT[1] * J[6];
      dehmixdc += eh_RT[2] * J[10];
      dehmixdc += eh_RT[4] * J[19];
      dehmixdc += eh_RT[6] * J[31];
      J[38] = tmp2 * c_R[0] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[1];
      dehmixdc += eh_RT[1] * J[7];
      dehmixdc += eh_RT[2] * J[11];
      dehmixdc += eh_RT[4] * J[20];
      dehmixdc += eh_RT[6] * J[32];
      J[39] = tmp2 * c_R[1] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[2];
      dehmixdc += eh_RT[2] * J[12];
      dehmixdc += eh_RT[4] * J[21];
      dehmixdc += eh_RT[5] * J[26];
      dehmixdc += eh_RT[6] * J[33];
      J[40] = tmp2 * c_R[2] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[3] * J[17];
      J[41] = tmp2 * c_R[3] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[3];
      dehmixdc += eh_RT[2] * J[13];
      dehmixdc += eh_RT[4] * J[22];
      dehmixdc += eh_RT[5] * J[27];
      dehmixdc += eh_RT[6] * J[34];
      J[42] = tmp2 * c_R[4] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[2] * J[14];
      dehmixdc += eh_RT[4] * J[23];
      dehmixdc += eh_RT[5] * J[28];
      dehmixdc += eh_RT[6] * J[35];
      J[43] = tmp2 * c_R[5] - tmp3 * dehmixdc;
      dehmixdc = 0.0;
      dehmixdc += eh_RT[0] * J[4];
      dehmixdc += eh_RT[1] * J[8];
      dehmixdc += eh_RT[2] * J[15];
      dehmixdc += eh_RT[4] * J[24];
      dehmixdc += eh_RT[5] * J[29];
      dehmixdc += eh_RT[6] * J[36];
      J[44] = tmp2 * c_R[6] - tmp3 * dehmixdc;
      // dTdot/dT
      J[45] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
    }
  } else {
    for (int k = 0; k < 7; ++k) {
      dehmixdc = 0.0;
      for (int m = 0; m < 7; ++m) {
        dehmixdc += eh_RT[m] * J[k * 8 + m];
      }
      J[k * 8 + 7] = tmp2 * c_R[k] - tmp3 * dehmixdc;
    }
    // dTdot/dT
    J[63] = -tmp1 + tmp2 * dcmixdT - tmp3 * dehmixdT;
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
constexpr int NUM_PRECOND_JAC_ENTRIES = 46;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[9] = {0, 6, 10, 17, 19, 26, 31, 38, 46};
  constexpr int ci[46] = {0, 1, 2, 4, 6, 7, 0, 1, 6, 7, 0, 1, 2, 4, 5, 6,
                          7, 3, 7, 0, 1, 2, 4, 5, 6, 7, 2, 4, 5, 6, 7, 0,
                          1, 2, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
  for (int i = 0; i < 9; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 46; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[7];

  for (int k = 0; k < 7; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 7; k++) {
    J[56 + k] *= 1.e-6;
    J[k * 8 + 7] *= 1.e6;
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
constexpr int NUM_JAC_ENTRIES = 46;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[9] = {0, 6, 10, 17, 19, 26, 31, 38, 46};
  constexpr int ci[46] = {0, 1, 2, 4, 6, 7, 0, 1, 6, 7, 0, 1, 2, 4, 5, 6,
                          7, 3, 7, 0, 1, 2, 4, 5, 6, 7, 2, 4, 5, 6, 7, 0,
                          1, 2, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
  for (int i = 0; i < 9; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 46; ++i) {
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
  amrex::Real c[7];

  for (int k = 0; k < 7; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 7; k++) {
    J[56 + k] *= 1.e-6;
    J[k * 8 + 7] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 29;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 1148;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 7;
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
  EPS[0] = 1.41400000E+02;
  EPS[1] = 1.07400000E+02;
  EPS[2] = 5.72400000E+02;
  EPS[3] = 9.75300000E+01;
  EPS[4] = 9.81000000E+01;
  EPS[5] = 2.44000000E+02;
  EPS[6] = 3.80000000E+01;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 3.74600000E+00;
  SIG[1] = 3.45800000E+00;
  SIG[2] = 2.60500000E+00;
  SIG[3] = 3.62100000E+00;
  SIG[4] = 3.65000000E+00;
  SIG[5] = 3.76300000E+00;
  SIG[6] = 2.92000000E+00;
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
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 2.60000000E+00;
  POL[1] = 1.60000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 1.76000000E+00;
  POL[4] = 1.95000000E+00;
  POL[5] = 2.65000000E+00;
  POL[6] = 7.90000000E-01;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 1.30000000E+01;
  ZROT[1] = 3.80000000E+00;
  ZROT[2] = 4.00000000E+00;
  ZROT[3] = 4.00000000E+00;
  ZROT[4] = 1.80000000E+00;
  ZROT[5] = 2.10000000E+00;
  ZROT[6] = 2.80000000E+02;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 2;
  NLIN[1] = 1;
  NLIN[2] = 2;
  NLIN[3] = 1;
  NLIN[4] = 1;
  NLIN[5] = 1;
  NLIN[6] = 1;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -2.09479685E+01;
  COFETA[1] = 3.96773775E+00;
  COFETA[2] = -4.42939346E-01;
  COFETA[3] = 1.96727248E-02;
  COFETA[4] = -1.83717066E+01;
  COFETA[5] = 3.19580582E+00;
  COFETA[6] = -3.45122283E-01;
  COFETA[7] = 1.55404335E-02;
  COFETA[8] = -1.13740695E+01;
  COFETA[9] = -9.89884172E-01;
  COFETA[10] = 3.60728919E-01;
  COFETA[11] = -2.10186812E-02;
  COFETA[12] = -1.78667409E+01;
  COFETA[13] = 2.94340422E+00;
  COFETA[14] = -3.12450152E-01;
  COFETA[15] = 1.41317594E-02;
  COFETA[16] = -1.79131830E+01;
  COFETA[17] = 2.95436292E+00;
  COFETA[18] = -3.13795789E-01;
  COFETA[19] = 1.41864945E-02;
  COFETA[20] = -2.24288432E+01;
  COFETA[21] = 4.45492214E+00;
  COFETA[22] = -4.74471889E-01;
  COFETA[23] = 1.97062264E-02;
  COFETA[24] = -1.41296628E+01;
  COFETA[25] = 1.12707933E+00;
  COFETA[26] = -6.76135808E-02;
  COFETA[27] = 3.14657343E-03;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = 2.14313711E+01;
  COFLAM[1] = -8.36021799E+00;
  COFLAM[2] = 1.50212333E+00;
  COFLAM[3] = -7.77088519E-02;
  COFLAM[4] = 2.11428830E+00;
  COFLAM[5] = 1.16822542E+00;
  COFLAM[6] = -2.89216355E-02;
  COFLAM[7] = 2.78631917E-04;
  COFLAM[8] = 1.60863603E+01;
  COFLAM[9] = -5.80530144E+00;
  COFLAM[10] = 1.07473022E+00;
  COFLAM[11] = -5.43039588E-02;
  COFLAM[12] = 6.14249652E+00;
  COFLAM[13] = -5.71232241E-01;
  COFLAM[14] = 2.19051552E-01;
  COFLAM[15] = -1.15689830E-02;
  COFLAM[16] = 7.42409006E+00;
  COFLAM[17] = -1.19267325E+00;
  COFLAM[18] = 3.15696354E-01;
  COFLAM[19] = -1.64820468E-02;
  COFLAM[20] = -7.24808873E+00;
  COFLAM[21] = 4.12234255E+00;
  COFLAM[22] = -3.20132831E-01;
  COFLAM[23] = 8.75017757E-03;
  COFLAM[24] = 1.29346605E+00;
  COFLAM[25] = 2.90866364E+00;
  COFLAM[26] = -3.58576928E-01;
  COFLAM[27] = 1.94276974E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -1.79555725E+01;
  COFD[1] = 4.48053576E+00;
  COFD[2] = -3.71895089E-01;
  COFD[3] = 1.63265151E-02;
  COFD[4] = -1.71076876E+01;
  COFD[5] = 4.14585464E+00;
  COFD[6] = -3.29898602E-01;
  COFD[7] = 1.45652484E-02;
  COFD[8] = -1.64447244E+01;
  COFD[9] = 3.86181540E+00;
  COFD[10] = -2.94561253E-01;
  COFD[11] = 1.30983290E-02;
  COFD[12] = -1.87527415E+01;
  COFD[13] = 4.43899507E+00;
  COFD[14] = -3.14168979E-01;
  COFD[15] = 1.16904538E-02;
  COFD[16] = -1.95241074E+01;
  COFD[17] = 4.86008309E+00;
  COFD[18] = -3.85467438E-01;
  COFD[19] = 1.54564567E-02;
  COFD[20] = -1.10282894E+01;
  COFD[21] = 5.74642415E-01;
  COFD[22] = 2.88330160E-01;
  COFD[23] = -1.79486894E-02;
  COFD[24] = -1.68664558E+01;
  COFD[25] = 4.05268868E+00;
  COFD[26] = -3.18588628E-01;
  COFD[27] = 1.41087228E-02;
  COFD[28] = -1.61422635E+01;
  COFD[29] = 3.74134570E+00;
  COFD[30] = -2.78765470E-01;
  COFD[31] = 1.24062215E-02;
  COFD[32] = -1.95449102E+01;
  COFD[33] = 4.89012739E+00;
  COFD[34] = -3.92953754E-01;
  COFD[35] = 1.59239317E-02;
  COFD[36] = -1.59474286E+01;
  COFD[37] = 3.66892283E+00;
  COFD[38] = -2.70137833E-01;
  COFD[39] = 1.20673546E-02;
  COFD[40] = -1.68902966E+01;
  COFD[41] = 4.05841103E+00;
  COFD[42] = -3.19289417E-01;
  COFD[43] = 1.41372883E-02;
  COFD[44] = -1.61673333E+01;
  COFD[45] = 3.74764893E+00;
  COFD[46] = -2.79568578E-01;
  COFD[47] = 1.24402999E-02;
  COFD[48] = -1.95640400E+01;
  COFD[49] = 4.88746867E+00;
  COFD[50] = -3.91852824E-01;
  COFD[51] = 1.58462484E-02;
  COFD[52] = -1.59659450E+01;
  COFD[53] = 3.67241809E+00;
  COFD[54] = -2.70533101E-01;
  COFD[55] = 1.20818973E-02;
  COFD[56] = -1.59844796E+01;
  COFD[57] = 3.67593533E+00;
  COFD[58] = -2.70931503E-01;
  COFD[59] = 1.20965858E-02;
  COFD[60] = -1.95656113E+01;
  COFD[61] = 4.94591312E+00;
  COFD[62] = -4.23938109E-01;
  COFD[63] = 1.82395192E-02;
  COFD[64] = -1.90190435E+01;
  COFD[65] = 4.72253042E+00;
  COFD[66] = -3.99709433E-01;
  COFD[67] = 1.73845578E-02;
  COFD[68] = -1.69402208E+01;
  COFD[69] = 3.37935696E+00;
  COFD[70] = -1.46024465E-01;
  COFD[71] = 3.18740198E-03;
  COFD[72] = -1.87580285E+01;
  COFD[73] = 4.63218799E+00;
  COFD[74] = -3.89218644E-01;
  COFD[75] = 1.69796651E-02;
  COFD[76] = -1.87828193E+01;
  COFD[77] = 4.63800788E+00;
  COFD[78] = -3.89898539E-01;
  COFD[79] = 1.70060283E-02;
  COFD[80] = -2.03129749E+01;
  COFD[81] = 4.95233811E+00;
  COFD[82] = -4.06980602E-01;
  COFD[83] = 1.67733160E-02;
  COFD[84] = -1.32359782E+01;
  COFD[85] = 3.09348217E+00;
  COFD[86] = -1.95107266E-01;
  COFD[87] = 8.80258829E-03;
  COFD[88] = -1.24458957E+01;
  COFD[89] = 2.80504873E+00;
  COFD[90] = -1.55929461E-01;
  COFD[91] = 7.02646006E-03;
  COFD[92] = -1.76109226E+01;
  COFD[93] = 4.83221281E+00;
  COFD[94] = -4.12889473E-01;
  COFD[95] = 1.79149329E-02;
  COFD[96] = -1.22718357E+01;
  COFD[97] = 2.71839894E+00;
  COFD[98] = -1.44137064E-01;
  COFD[99] = 6.49004282E-03;
  COFD[100] = -1.22941147E+01;
  COFD[101] = 2.72368399E+00;
  COFD[102] = -1.44856164E-01;
  COFD[103] = 6.52273861E-03;
  COFD[104] = -1.47486024E+01;
  COFD[105] = 3.65347795E+00;
  COFD[106] = -2.68385485E-01;
  COFD[107] = 1.20025669E-02;
  COFD[108] = -1.04690000E+01;
  COFD[109] = 2.25250373E+00;
  COFD[110] = -8.37319704E-02;
  COFD[111] = 3.89429927E-03;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* KTDIF)
{
  KTDIF[0] = 6;
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* COFTD)
{
  COFTD[0] = 2.64864326E-01;
  COFTD[1] = 2.98731651E-04;
  COFTD[2] = -1.56581654E-07;
  COFTD[3] = 2.47580680E-11;
  COFTD[4] = 3.47704275E-01;
  COFTD[5] = 2.51400782E-04;
  COFTD[6] = -1.31638898E-07;
  COFTD[7] = 2.10822600E-11;
  COFTD[8] = -3.47928925E-02;
  COFTD[9] = 7.37216209E-04;
  COFTD[10] = -3.43487604E-07;
  COFTD[11] = 4.93635634E-11;
  COFTD[12] = 3.56385443E-01;
  COFTD[13] = 2.18268098E-04;
  COFTD[14] = -1.13707033E-07;
  COFTD[15] = 1.82668377E-11;
  COFTD[16] = 3.55499608E-01;
  COFTD[17] = 2.19967651E-04;
  COFTD[18] = -1.14639516E-07;
  COFTD[19] = 1.84138404E-11;
  COFTD[20] = 2.00823659E-01;
  COFTD[21] = 5.38152810E-04;
  COFTD[22] = -2.75095738E-07;
  COFTD[23] = 4.22073030E-11;
  COFTD[24] = 0.00000000E+00;
  COFTD[25] = 0.00000000E+00;
  COFTD[26] = 0.00000000E+00;
  COFTD[27] = 0.00000000E+00;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[7];
  amrex::Real SIG[7];
  amrex::Real wt[7];
  amrex::Real Rcst = 83.144598; // in bar [CGS] !

  egtransetEPS(EPS);
  egtransetSIG(SIG);
  get_mw(wt);

  // species 0: CH4
  // Imported from NIST
  Tci[0] = 190.560000;
  ai[0] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[0] * Tci[0] / (wt[0] * wt[0] * 45.990000);
  bi[0] = 0.08664 * Rcst * Tci[0] / (wt[0] * 45.990000);
  acentric_i[0] = 0.011000;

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

  // species 3: N2
  // Imported from NIST
  Tci[3] = 126.192000;
  ai[3] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[3] * Tci[3] / (wt[3] * wt[3] * 33.958000);
  bi[3] = 0.08664 * Rcst * Tci[3] / (wt[3] * 33.958000);
  acentric_i[3] = 0.037200;

  // species 4: CO
  // Imported from NIST
  Tci[4] = 132.850000;
  ai[4] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[4] * Tci[4] / (wt[4] * wt[4] * 34.940000);
  bi[4] = 0.08664 * Rcst * Tci[4] / (wt[4] * 34.940000);
  acentric_i[4] = 0.045000;

  // species 5: CO2
  // Imported from NIST
  Tci[5] = 304.120000;
  ai[5] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[5] * Tci[5] / (wt[5] * wt[5] * 73.740000);
  bi[5] = 0.08664 * Rcst * Tci[5] / (wt[5] * 73.740000);
  acentric_i[5] = 0.225000;

  // species 6: H2
  // Imported from NIST
  Tci[6] = 33.145000;
  ai[6] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[6] * Tci[6] / (wt[6] * wt[6] * 12.964000);
  bi[6] = 0.08664 * Rcst * Tci[6] / (wt[6] * 12.964000);
  acentric_i[6] = -0.219000;
}

// compute the critical parameter quantities for each species for SRK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS_SRK(
  amrex::Real* sqrtOneOverTc,
  amrex::Real* sqrtAsti,
  amrex::Real* Bi,
  amrex::Real* Fomega)
{

  // species 0: CH4
  // Imported from NIST
  sqrtOneOverTc[0] = 7.2440948474968e-02;
  sqrtAsti[0] = 9.5215224135411e+04;
  Bi[0] = 1.8605238111914e+00;
  Fomega[0] = 5.0213035482700e-01;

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

  // species 3: N2
  // Imported from NIST
  sqrtOneOverTc[3] = 8.9019282240563e-02;
  sqrtAsti[3] = 4.2022083887070e+04;
  Bi[3] = 9.5558005529504e-01;
  Fomega[3] = 5.4259343186608e-01;

  // species 4: CO
  // Imported from NIST
  sqrtOneOverTc[4] = 8.6759935530451e-02;
  sqrtAsti[4] = 4.3619324712923e+04;
  Bi[4] = 9.7786303823350e-01;
  Fomega[4] = 5.5459948367500e-01;

  // species 5: CO2
  // Imported from NIST
  sqrtOneOverTc[5] = 5.7342616962522e-02;
  sqrtAsti[5] = 4.3746554457255e+04;
  Bi[5] = 6.7507625063210e-01;
  Fomega[5] = 8.2653709187500e-01;

  // species 6: H2
  // Imported from NIST
  sqrtOneOverTc[6] = 1.7369646834812e-01;
  sqrtAsti[6] = 2.4822751673214e+05;
  Bi[6] = 9.1356815940508e+00;
  Fomega[6] = 1.3798618890700e-01;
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
