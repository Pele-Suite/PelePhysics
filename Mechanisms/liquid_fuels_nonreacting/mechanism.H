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
#define POSF10264_ID 0
#define POSF10289_ID 1
#define POSF10325_ID 2
#define POSF11498_ID 3
#define NC7H16_ID 4
#define NC10H22_ID 5
#define NC12H26_ID 6
#define IC8H18_ID 7
#define O2_ID 8
#define N2_ID 9
#define H2O_ID 10
#define CO2_ID 11

#define NUM_GAS_ELEMENTS 6  // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 12  // Species in the homogeneous phase
#define NUM_GAS_REACTIONS 0 // Reactions in the homogeneous phase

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
  kk = 12;
  ii = 0;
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
  for (int id = 0; id < kd * 12; ++id) {
    ncf[id] = 0;
  }

  // POSF10264
  ncf[0 * kd + 2] = 11; // C
  ncf[0 * kd + 1] = 22; // H

  // POSF10289
  ncf[1 * kd + 2] = 12; // C
  ncf[1 * kd + 1] = 23; // H

  // POSF10325
  ncf[2 * kd + 2] = 11; // C
  ncf[2 * kd + 1] = 22; // H

  // POSF11498
  ncf[3 * kd + 2] = 13; // C
  ncf[3 * kd + 1] = 28; // H

  // NC7H16
  ncf[4 * kd + 2] = 7;  // C
  ncf[4 * kd + 1] = 16; // H

  // NC10H22
  ncf[5 * kd + 2] = 10; // C
  ncf[5 * kd + 1] = 22; // H

  // NC12H26
  ncf[6 * kd + 2] = 12; // C
  ncf[6 * kd + 1] = 26; // H

  // IC8H18
  ncf[7 * kd + 2] = 8;  // C
  ncf[7 * kd + 1] = 18; // H

  // O2
  ncf[8 * kd + 0] = 2; // O

  // N2
  ncf[9 * kd + 3] = 2; // N

  // H2O
  ncf[10 * kd + 1] = 2; // H
  ncf[10 * kd + 0] = 1; // O

  // CO2
  ncf[11 * kd + 2] = 1; // C
  ncf[11 * kd + 0] = 2; // O
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[12] = {
  6.4810074077914686e-03, // POSF10264
  5.9767147194530112e-03, // POSF10289
  6.4810074077914686e-03, // POSF10325
  5.4239641584448413e-03, // POSF11498
  9.9795419390249981e-03, // NC7H16
  7.0280983371519331e-03, // NC10H22
  5.8706117177409886e-03, // NC12H26
  8.7541144337838789e-03, // IC8H18
  3.1251953247077940e-02, // O2
  3.5696437495537948e-02, // N2
  5.5509297807382736e-02, // H2O
  2.2722624917630486e-02, // CO2
};
#endif
const amrex::Real h_global_imw[12] = {
  6.4810074077914686e-03, // POSF10264
  5.9767147194530112e-03, // POSF10289
  6.4810074077914686e-03, // POSF10325
  5.4239641584448413e-03, // POSF11498
  9.9795419390249981e-03, // NC7H16
  7.0280983371519331e-03, // NC10H22
  5.8706117177409886e-03, // NC12H26
  8.7541144337838789e-03, // IC8H18
  3.1251953247077940e-02, // O2
  3.5696437495537948e-02, // N2
  5.5509297807382736e-02, // H2O
  2.2722624917630486e-02, // CO2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[12] = {
  1.5429699999999997e+02, // POSF10264
  1.6731600000000000e+02, // POSF10289
  1.5429699999999997e+02, // POSF10325
  1.8436699999999999e+02, // POSF11498
  1.0020500000000000e+02, // NC7H16
  1.4228600000000000e+02, // NC10H22
  1.7034000000000000e+02, // NC12H26
  1.1423200000000000e+02, // IC8H18
  3.1998000000000001e+01, // O2
  2.8013999999999999e+01, // N2
  1.8015000000000001e+01, // H2O
  4.4009000000000000e+01, // CO2
};
#endif
const amrex::Real h_global_mw[12] = {
  1.5429699999999997e+02, // POSF10264
  1.6731600000000000e+02, // POSF10289
  1.5429699999999997e+02, // POSF10325
  1.8436699999999999e+02, // POSF11498
  1.0020500000000000e+02, // NC7H16
  1.4228600000000000e+02, // NC10H22
  1.7034000000000000e+02, // NC12H26
  1.1423200000000000e+02, // IC8H18
  3.1998000000000001e+01, // O2
  2.8013999999999999e+01, // N2
  1.8015000000000001e+01, // H2O
  4.4009000000000000e+01, // CO2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 6.4810074077914686e-03;  // POSF10264
  imw_new[1] = 5.9767147194530112e-03;  // POSF10289
  imw_new[2] = 6.4810074077914686e-03;  // POSF10325
  imw_new[3] = 5.4239641584448413e-03;  // POSF11498
  imw_new[4] = 9.9795419390249981e-03;  // NC7H16
  imw_new[5] = 7.0280983371519331e-03;  // NC10H22
  imw_new[6] = 5.8706117177409886e-03;  // NC12H26
  imw_new[7] = 8.7541144337838789e-03;  // IC8H18
  imw_new[8] = 3.1251953247077940e-02;  // O2
  imw_new[9] = 3.5696437495537948e-02;  // N2
  imw_new[10] = 5.5509297807382736e-02; // H2O
  imw_new[11] = 2.2722624917630486e-02; // CO2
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
  mw_new[0] = 1.5429699999999997e+02;  // POSF10264
  mw_new[1] = 1.6731600000000000e+02;  // POSF10289
  mw_new[2] = 1.5429699999999997e+02;  // POSF10325
  mw_new[3] = 1.8436699999999999e+02;  // POSF11498
  mw_new[4] = 1.0020500000000000e+02;  // NC7H16
  mw_new[5] = 1.4228600000000000e+02;  // NC10H22
  mw_new[6] = 1.7034000000000000e+02;  // NC12H26
  mw_new[7] = 1.1423200000000000e+02;  // IC8H18
  mw_new[8] = 3.1998000000000001e+01;  // O2
  mw_new[9] = 2.8013999999999999e+01;  // N2
  mw_new[10] = 1.8015000000000001e+01; // H2O
  mw_new[11] = 4.4009000000000000e+01; // CO2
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
    // species 0: POSF10264
    species[0] =
      +(+4.704912700000000e+00 - Shift) +
      T * (5.891132700000000e-02 +
           T * (1.050001400000000e-04 +
                T * (-1.850108800000000e-07 + T * (8.223843100000000e-11))));
    // species 1: POSF10289
    species[1] =
      +(+4.026460600000000e-02 - Shift) +
      T * (8.874934199999999e-02 +
           T * (4.272427800000000e-05 +
                T * (-1.171635400000000e-07 + T * (5.399690400000000e-11))));
    // species 2: POSF10325
    species[2] =
      +(+2.578551800000000e+00 - Shift) +
      T * (7.262483200000000e-02 +
           T * (7.323637000000000e-05 +
                T * (-1.511544400000000e-07 + T * (6.893557900000000e-11))));
    // species 3: POSF11498
    species[3] =
      +(+4.217775300000000e+00 - Shift) +
      T * (9.308420100000001e-02 +
           T * (8.071074300000000e-05 +
                T * (-1.745308400000000e-07 + T * (7.997050900000000e-11))));
    // species 8: O2
    species[8] =
      +(+3.782456360000000e+00 - Shift) +
      T * (-2.996734160000000e-03 +
           T * (9.847302010000000e-06 +
                T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))));
    // species 9: N2
    species[9] =
      +(+3.298677000000000e+00 - Shift) +
      T * (1.408240400000000e-03 +
           T * (-3.963222000000000e-06 +
                T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))));
    // species 10: H2O
    species[10] =
      +(+4.198640560000000e+00 - Shift) +
      T * (-2.036434100000000e-03 +
           T * (6.520402110000000e-06 +
                T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))));
    // species 11: CO2
    species[11] =
      +(+2.356773520000000e+00 - Shift) +
      T * (8.984596770000000e-03 +
           T * (-7.123562690000000e-06 +
                T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))));
  } else {
    // species 0: POSF10264
    species[0] =
      +(+2.589742300000000e+01 - Shift) +
      T * (5.546209200000000e-02 +
           T * (-1.733773800000000e-05 +
                T * (1.758245200000000e-09 + T * (6.397189900000000e-14))));
    // species 1: POSF10289
    species[1] =
      +(+2.011505300000000e+01 - Shift) +
      T * (6.918181499999999e-02 +
           T * (-2.317199700000000e-05 +
                T * (1.951978100000000e-09 + T * (2.704186400000000e-13))));
    // species 2: POSF10325
    species[2] =
      +(+2.135789100000000e+01 - Shift) +
      T * (6.658908700000001e-02 +
           T * (-2.596746900000000e-05 +
                T * (4.477500100000000e-09 + T * (-2.360715200000000e-13))));
    // species 3: POSF11498
    species[3] =
      +(+3.364304000000000e+01 - Shift) +
      T * (6.792809100000000e-02 +
           T * (-2.054600000000000e-05 +
                T * (2.496956400000000e-09 + T * (-6.963205100000001e-14))));
    // species 8: O2
    species[8] =
      +(+3.282537840000000e+00 - Shift) +
      T * (1.483087540000000e-03 +
           T * (-7.579666690000000e-07 +
                T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))));
    // species 9: N2
    species[9] =
      +(+2.926640000000000e+00 - Shift) +
      T * (1.487976800000000e-03 +
           T * (-5.684760000000000e-07 +
                T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))));
    // species 10: H2O
    species[10] =
      +(+3.033992490000000e+00 - Shift) +
      T * (2.176918040000000e-03 +
           T * (-1.640725180000000e-07 +
                T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))));
    // species 11: CO2
    species[11] =
      +(+3.857460290000000e+00 - Shift) +
      T * (4.414370260000000e-03 +
           T * (-2.214814040000000e-06 +
                T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))));
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    species[4] =
      +(-1.268361870000000e+00 - Shift) +
      T * (8.543558200000000e-02 +
           T * (-5.253467860000000e-05 +
                T * (1.629457210000000e-08 + T * (-2.023949250000000e-12))));
    // species 5: NC10H22
    species[5] =
      +(-2.084169690000000e+00 - Shift) +
      T * (1.225350120000000e-01 +
           T * (-7.768157390000000e-05 +
                T * (2.498348770000000e-08 + T * (-3.235480380000000e-12))));
    // species 6: NC12H26
    species[6] =
      +(-2.621815940000000e+00 - Shift) +
      T * (1.472377110000000e-01 +
           T * (-9.439702710000000e-05 +
                T * (3.074412680000000e-08 + T * (-4.036022300000000e-12))));
  } else {
    // species 4: NC7H16
    species[4] =
      +(+2.221489690000000e+01 - Shift) +
      T * (3.476757500000000e-02 +
           T * (-1.184071290000000e-05 +
                T * (1.832984780000000e-09 + T * (-1.061302660000000e-13))));
    // species 5: NC10H22
    species[5] =
      +(+3.198822390000000e+01 - Shift) +
      T * (4.772449220000000e-02 +
           T * (-1.622763910000000e-05 +
                T * (2.509632590000000e-09 + T * (-1.452157720000000e-13))));
    // species 6: NC12H26
    species[6] =
      +(+3.850950370000000e+01 - Shift) +
      T * (5.635500480000000e-02 +
           T * (-1.914932000000000e-05 +
                T * (2.960248620000000e-09 + T * (-1.712441500000000e-13))));
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    species[7] =
      +(-4.208688930000000e+00 - Shift) +
      T * (1.114405810000000e-01 +
           T * (-7.913465820000000e-05 +
                T * (2.924062420000000e-08 + T * (-4.437431910000000e-12))));
  } else {
    // species 7: IC8H18
    species[7] =
      +(+2.713735900000000e+01 - Shift) +
      T * (3.790048900000000e-02 +
           T * (-1.294373580000000e-05 +
                T * (2.007603720000000e-09 + T * (-1.164005800000000e-13))));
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
    // species 0: POSF10264
    species[0] =
      -3.739186300000000e+04 * invT + (-8.734536299999998e+00 - Shift) -
      4.704912700000000e+00 * logT +
      T * (-2.945566350000000e-02 +
           T * (-1.750002333333333e-05 +
                T * (1.541757333333333e-08 + T * (-4.111921550000000e-12))));
    // species 1: POSF10289
    species[1] =
      -3.519053500000000e+04 * invT + (-3.243793839400000e+01 - Shift) -
      4.026460600000000e-02 * logT +
      T * (-4.437467100000000e-02 +
           T * (-7.120713000000000e-06 +
                T * (9.763628333333333e-09 + T * (-2.699845200000000e-12))));
    // species 2: POSF10325
    species[2] =
      -3.802985500000000e+04 * invT + (-1.995518320000000e+01 - Shift) -
      2.578551800000000e+00 * logT +
      T * (-3.631241600000000e-02 +
           T * (-1.220606166666667e-05 +
                T * (1.259620333333333e-08 + T * (-3.446778950000000e-12))));
    // species 3: POSF11498
    species[3] =
      -4.701783600000000e+04 * invT + (-1.421897370000000e+01 - Shift) -
      4.217775300000000e+00 * logT +
      T * (-4.654210050000000e-02 +
           T * (-1.345179050000000e-05 +
                T * (1.454423666666667e-08 + T * (-3.998525450000000e-12))));
    // species 8: O2
    species[8] =
      -1.063943560000000e+03 * invT + (+1.247806300000001e-01 - Shift) -
      3.782456360000000e+00 * logT +
      T * (1.498367080000000e-03 +
           T * (-1.641217001666667e-06 +
                T * (8.067745908333334e-10 + T * (-1.621864185000000e-13))));
    // species 9: N2
    species[9] =
      -1.020899900000000e+03 * invT + (-6.516950000000001e-01 - Shift) -
      3.298677000000000e+00 * logT +
      T * (-7.041202000000000e-04 +
           T * (6.605369999999999e-07 +
                T * (-4.701262500000001e-10 + T * (1.222427000000000e-13))));
    // species 10: H2O
    species[10] =
      -3.029372670000000e+04 * invT + (+5.047672768000000e+00 - Shift) -
      4.198640560000000e+00 * logT +
      T * (1.018217050000000e-03 +
           T * (-1.086733685000000e-06 +
                T * (4.573308850000000e-10 + T * (-8.859890850000000e-14))));
    // species 11: CO2
    species[11] =
      -4.837196970000000e+04 * invT + (-7.544278700000000e+00 - Shift) -
      2.356773520000000e+00 * logT +
      T * (-4.492298385000000e-03 +
           T * (1.187260448333333e-06 +
                T * (-2.049325183333333e-10 + T * (7.184977399999999e-15))));
  } else {
    // species 0: POSF10264
    species[0] =
      -4.633780500000000e+04 * invT + (+1.359452230000000e+02 - Shift) -
      2.589742300000000e+01 * logT +
      T * (-2.773104600000000e-02 +
           T * (2.889623000000000e-06 +
                T * (-1.465204333333333e-10 + T * (-3.198594950000000e-15))));
    // species 1: POSF10289
    species[1] =
      -4.254968400000000e+04 * invT + (+1.000664460000000e+02 - Shift) -
      2.011505300000000e+01 * logT +
      T * (-3.459090750000000e-02 +
           T * (3.861999500000000e-06 +
                T * (-1.626648416666667e-10 + T * (-1.352093200000000e-14))));
    // species 2: POSF10325
    species[2] =
      -4.579699600000000e+04 * invT + (+1.074939770000000e+02 - Shift) -
      2.135789100000000e+01 * logT +
      T * (-3.329454350000000e-02 +
           T * (4.327911500000000e-06 +
                T * (-3.731250083333333e-10 + T * (1.180357600000000e-14))));
    // species 3: POSF11498
    species[3] =
      -5.836167200000000e+04 * invT + (+1.816835200000000e+02 - Shift) -
      3.364304000000000e+01 * logT +
      T * (-3.396404550000000e-02 +
           T * (3.424333333333333e-06 +
                T * (-2.080797000000000e-10 + T * (3.481602550000000e-15))));
    // species 8: O2
    species[8] =
      -1.088457720000000e+03 * invT + (-2.170693450000000e+00 - Shift) -
      3.282537840000000e+00 * logT +
      T * (-7.415437700000000e-04 +
           T * (1.263277781666667e-07 +
                T * (-1.745587958333333e-11 + T * (1.083588970000000e-15))));
    // species 9: N2
    species[9] =
      -9.227977000000000e+02 * invT + (-3.053888000000000e+00 - Shift) -
      2.926640000000000e+00 * logT +
      T * (-7.439884000000000e-04 +
           T * (9.474600000000001e-08 +
                T * (-8.414198333333333e-12 + T * (3.376675500000000e-16))));
    // species 10: H2O
    species[10] =
      -3.000429710000000e+04 * invT + (-1.932777610000000e+00 - Shift) -
      3.033992490000000e+00 * logT +
      T * (-1.088459020000000e-03 +
           T * (2.734541966666666e-08 +
                T * (8.086832250000000e-12 + T * (-8.410049600000000e-16))));
    // species 11: CO2
    species[11] =
      -4.875916600000000e+04 * invT + (+1.585822230000000e+00 - Shift) -
      3.857460290000000e+00 * logT +
      T * (-2.207185130000000e-03 +
           T * (3.691356733333334e-07 +
                T * (-4.362418233333334e-11 + T * (2.360420820000000e-15))));
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    species[4] =
      -2.565865650000000e+04 * invT + (-3.664165307000000e+01 - Shift) +
      1.268361870000000e+00 * logT +
      T * (-4.271779100000000e-02 +
           T * (8.755779766666667e-06 +
                T * (-1.357881008333333e-09 + T * (1.011974625000000e-13))));
    // species 5: NC10H22
    species[5] =
      -3.430218630000000e+04 * invT + (-4.631018369000000e+01 - Shift) +
      2.084169690000000e+00 * logT +
      T * (-6.126750600000000e-02 +
           T * (1.294692898333333e-05 +
                T * (-2.081957308333334e-09 + T * (1.617740190000000e-13))));
    // species 6: NC12H26
    species[6] =
      -4.006542530000000e+04 * invT + (-5.272127854000000e+01 - Shift) +
      2.621815940000000e+00 * logT +
      T * (-7.361885550000000e-02 +
           T * (1.573283785000000e-05 +
                T * (-2.562010566666667e-09 + T * (2.018011150000000e-13))));
  } else {
    // species 4: NC7H16
    species[4] =
      -3.427600810000000e+04 * invT + (+1.145189165000000e+02 - Shift) -
      2.221489690000000e+01 * logT +
      T * (-1.738378750000000e-02 +
           T * (1.973452150000000e-06 +
                T * (-1.527487316666667e-10 + T * (5.306513300000000e-15))));
    // species 5: NC10H22
    species[5] =
      -4.663928400000000e+04 * invT + (+1.724923449000000e+02 - Shift) -
      3.198822390000000e+01 * logT +
      T * (-2.386224610000000e-02 +
           T * (2.704606516666666e-06 +
                T * (-2.091360491666667e-10 + T * (7.260788599999999e-15))));
    // species 6: NC12H26
    species[6] =
      -5.488434650000000e+04 * invT + (+2.111804257000000e+02 - Shift) -
      3.850950370000000e+01 * logT +
      T * (-2.817750240000000e-02 +
           T * (3.191553333333333e-06 +
                T * (-2.466873850000000e-10 + T * (8.562207500000000e-15))));
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    species[7] =
      -2.994468750000000e+04 * invT + (-4.916085903000000e+01 - Shift) +
      4.208688930000000e+00 * logT +
      T * (-5.572029050000000e-02 +
           T * (1.318910970000000e-05 +
                T * (-2.436718683333333e-09 + T * (2.218715955000000e-13))));
  } else {
    // species 7: IC8H18
    species[7] =
      -4.079581770000000e+04 * invT + (+1.504148540000000e+02 - Shift) -
      2.713735900000000e+01 * logT +
      T * (-1.895024450000000e-02 +
           T * (2.157289300000000e-06 +
                T * (-1.673003100000000e-10 + T * (5.820029000000000e-15))));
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
    // species 0: POSF10264
    species[0] =
      +(+4.704912700000000e+00 - Shift) - 3.739186300000000e+04 * invT +
      T * (2.945566350000000e-02 +
           T * (3.500004666666667e-05 +
                T * (-4.625272000000000e-08 + T * (1.644768620000000e-11))));
    // species 1: POSF10289
    species[1] =
      +(+4.026460600000000e-02 - Shift) - 3.519053500000000e+04 * invT +
      T * (4.437467100000000e-02 +
           T * (1.424142600000000e-05 +
                T * (-2.929088500000000e-08 + T * (1.079938080000000e-11))));
    // species 2: POSF10325
    species[2] =
      +(+2.578551800000000e+00 - Shift) - 3.802985500000000e+04 * invT +
      T * (3.631241600000000e-02 +
           T * (2.441212333333333e-05 +
                T * (-3.778861000000000e-08 + T * (1.378711580000000e-11))));
    // species 3: POSF11498
    species[3] =
      +(+4.217775300000000e+00 - Shift) - 4.701783600000000e+04 * invT +
      T * (4.654210050000000e-02 +
           T * (2.690358100000000e-05 +
                T * (-4.363271000000000e-08 + T * (1.599410180000000e-11))));
    // species 8: O2
    species[8] =
      +(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
      T * (-1.498367080000000e-03 +
           T * (3.282434003333333e-06 +
                T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))));
    // species 9: N2
    species[9] =
      +(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
      T * (7.041202000000000e-04 +
           T * (-1.321074000000000e-06 +
                T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))));
    // species 10: H2O
    species[10] =
      +(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
      T * (-1.018217050000000e-03 +
           T * (2.173467370000000e-06 +
                T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))));
    // species 11: CO2
    species[11] =
      +(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
      T * (4.492298385000000e-03 +
           T * (-2.374520896666666e-06 +
                T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))));
  } else {
    // species 0: POSF10264
    species[0] =
      +(+2.589742300000000e+01 - Shift) - 4.633780500000000e+04 * invT +
      T * (2.773104600000000e-02 +
           T * (-5.779246000000000e-06 +
                T * (4.395613000000000e-10 + T * (1.279437980000000e-14))));
    // species 1: POSF10289
    species[1] =
      +(+2.011505300000000e+01 - Shift) - 4.254968400000000e+04 * invT +
      T * (3.459090750000000e-02 +
           T * (-7.723999000000000e-06 +
                T * (4.879945250000000e-10 + T * (5.408372800000001e-14))));
    // species 2: POSF10325
    species[2] =
      +(+2.135789100000000e+01 - Shift) - 4.579699600000000e+04 * invT +
      T * (3.329454350000000e-02 +
           T * (-8.655823000000001e-06 +
                T * (1.119375025000000e-09 + T * (-4.721430400000000e-14))));
    // species 3: POSF11498
    species[3] =
      +(+3.364304000000000e+01 - Shift) - 5.836167200000000e+04 * invT +
      T * (3.396404550000000e-02 +
           T * (-6.848666666666667e-06 +
                T * (6.242391000000000e-10 + T * (-1.392641020000000e-14))));
    // species 8: O2
    species[8] =
      +(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
      T * (7.415437700000000e-04 +
           T * (-2.526555563333333e-07 +
                T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))));
    // species 9: N2
    species[9] =
      +(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
      T * (7.439884000000000e-04 +
           T * (-1.894920000000000e-07 +
                T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))));
    // species 10: H2O
    species[10] =
      +(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
      T * (1.088459020000000e-03 +
           T * (-5.469083933333333e-08 +
                T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))));
    // species 11: CO2
    species[11] =
      +(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
      T * (2.207185130000000e-03 +
           T * (-7.382713466666667e-07 +
                T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))));
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    species[4] =
      +(-1.268361870000000e+00 - Shift) - 2.565865650000000e+04 * invT +
      T * (4.271779100000000e-02 +
           T * (-1.751155953333333e-05 +
                T * (4.073643025000000e-09 + T * (-4.047898500000000e-13))));
    // species 5: NC10H22
    species[5] =
      +(-2.084169690000000e+00 - Shift) - 3.430218630000000e+04 * invT +
      T * (6.126750600000000e-02 +
           T * (-2.589385796666667e-05 +
                T * (6.245871925000000e-09 + T * (-6.470960760000000e-13))));
    // species 6: NC12H26
    species[6] =
      +(-2.621815940000000e+00 - Shift) - 4.006542530000000e+04 * invT +
      T * (7.361885550000000e-02 +
           T * (-3.146567570000000e-05 +
                T * (7.686031700000000e-09 + T * (-8.072044600000001e-13))));
  } else {
    // species 4: NC7H16
    species[4] =
      +(+2.221489690000000e+01 - Shift) - 3.427600810000000e+04 * invT +
      T * (1.738378750000000e-02 +
           T * (-3.946904300000000e-06 +
                T * (4.582461950000000e-10 + T * (-2.122605320000000e-14))));
    // species 5: NC10H22
    species[5] =
      +(+3.198822390000000e+01 - Shift) - 4.663928400000000e+04 * invT +
      T * (2.386224610000000e-02 +
           T * (-5.409213033333333e-06 +
                T * (6.274081475000000e-10 + T * (-2.904315440000000e-14))));
    // species 6: NC12H26
    species[6] =
      +(+3.850950370000000e+01 - Shift) - 5.488434650000000e+04 * invT +
      T * (2.817750240000000e-02 +
           T * (-6.383106666666667e-06 +
                T * (7.400621550000000e-10 + T * (-3.424883000000000e-14))));
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    species[7] =
      +(-4.208688930000000e+00 - Shift) - 2.994468750000000e+04 * invT +
      T * (5.572029050000000e-02 +
           T * (-2.637821940000000e-05 +
                T * (7.310156050000000e-09 + T * (-8.874863820000000e-13))));
  } else {
    // species 7: IC8H18
    species[7] =
      +(+2.713735900000000e+01 - Shift) - 4.079581770000000e+04 * invT +
      T * (1.895024450000000e-02 +
           T * (-4.314578600000000e-06 +
                T * (5.019009300000000e-10 + T * (-2.328011600000000e-14))));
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
    // species 0: POSF10264
    species[0] =
      +4.704912700000000e+00 * logT + 1.343944900000000e+01 +
      T * (5.891132700000000e-02 +
           T * (5.250007000000000e-05 +
                T * (-6.167029333333334e-08 + T * (2.055960775000000e-11))));
    // species 1: POSF10289
    species[1] =
      +4.026460600000000e-02 * logT + 3.247820300000000e+01 +
      T * (8.874934199999999e-02 +
           T * (2.136213900000000e-05 +
                T * (-3.905451333333333e-08 + T * (1.349922600000000e-11))));
    // species 2: POSF10325
    species[2] =
      +2.578551800000000e+00 * logT + 2.253373500000000e+01 +
      T * (7.262483200000000e-02 +
           T * (3.661818500000000e-05 +
                T * (-5.038481333333334e-08 + T * (1.723389475000000e-11))));
    // species 3: POSF11498
    species[3] =
      +4.217775300000000e+00 * logT + 1.843674900000000e+01 +
      T * (9.308420100000001e-02 +
           T * (4.035537150000000e-05 +
                T * (-5.817694666666667e-08 + T * (1.999262725000000e-11))));
    // species 8: O2
    species[8] =
      +3.782456360000000e+00 * logT + 3.657675730000000e+00 +
      T * (-2.996734160000000e-03 +
           T * (4.923651005000000e-06 +
                T * (-3.227098363333333e-09 + T * (8.109320925000000e-13))));
    // species 9: N2
    species[9] =
      +3.298677000000000e+00 * logT + 3.950372000000000e+00 +
      T * (1.408240400000000e-03 +
           T * (-1.981611000000000e-06 +
                T * (1.880505000000000e-09 + T * (-6.112135000000000e-13))));
    // species 10: H2O
    species[10] =
      +4.198640560000000e+00 * logT - 8.490322080000000e-01 +
      T * (-2.036434100000000e-03 +
           T * (3.260201055000000e-06 +
                T * (-1.829323540000000e-09 + T * (4.429945425000000e-13))));
    // species 11: CO2
    species[11] =
      +2.356773520000000e+00 * logT + 9.901052220000000e+00 +
      T * (8.984596770000000e-03 +
           T * (-3.561781345000000e-06 +
                T * (8.197300733333333e-10 + T * (-3.592488700000000e-14))));
  } else {
    // species 0: POSF10264
    species[0] =
      +2.589742300000000e+01 * logT - 1.100478000000000e+02 +
      T * (5.546209200000000e-02 +
           T * (-8.668868999999999e-06 +
                T * (5.860817333333333e-10 + T * (1.599297475000000e-14))));
    // species 1: POSF10289
    species[1] =
      +2.011505300000000e+01 * logT - 7.995139300000000e+01 +
      T * (6.918181499999999e-02 +
           T * (-1.158599850000000e-05 +
                T * (6.506593666666666e-10 + T * (6.760466000000000e-14))));
    // species 2: POSF10325
    species[2] =
      +2.135789100000000e+01 * logT - 8.613608600000001e+01 +
      T * (6.658908700000001e-02 +
           T * (-1.298373450000000e-05 +
                T * (1.492500033333333e-09 + T * (-5.901788000000000e-14))));
    // species 3: POSF11498
    species[3] =
      +3.364304000000000e+01 * logT - 1.480404800000000e+02 +
      T * (6.792809100000000e-02 +
           T * (-1.027300000000000e-05 +
                T * (8.323188000000000e-10 + T * (-1.740801275000000e-14))));
    // species 8: O2
    species[8] =
      +3.282537840000000e+00 * logT + 5.453231290000000e+00 +
      T * (1.483087540000000e-03 +
           T * (-3.789833345000000e-07 +
                T * (6.982351833333333e-11 + T * (-5.417944850000000e-15))));
    // species 9: N2
    species[9] =
      +2.926640000000000e+00 * logT + 5.980528000000000e+00 +
      T * (1.487976800000000e-03 +
           T * (-2.842380000000000e-07 +
                T * (3.365679333333333e-11 + T * (-1.688337750000000e-15))));
    // species 10: H2O
    species[10] =
      +3.033992490000000e+00 * logT + 4.966770100000000e+00 +
      T * (2.176918040000000e-03 +
           T * (-8.203625899999999e-08 +
                T * (-3.234732900000000e-11 + T * (4.205024800000000e-15))));
    // species 11: CO2
    species[11] =
      +3.857460290000000e+00 * logT + 2.271638060000000e+00 +
      T * (4.414370260000000e-03 +
           T * (-1.107407020000000e-06 +
                T * (1.744967293333334e-10 + T * (-1.180210410000000e-14))));
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    species[4] =
      -1.268361870000000e+00 * logT + 3.537329120000000e+01 +
      T * (8.543558200000000e-02 +
           T * (-2.626733930000000e-05 +
                T * (5.431524033333333e-09 + T * (-5.059873125000000e-13))));
    // species 5: NC10H22
    species[5] =
      -2.084169690000000e+00 * logT + 4.422601400000000e+01 +
      T * (1.225350120000000e-01 +
           T * (-3.884078695000000e-05 +
                T * (8.327829233333334e-09 + T * (-8.088700950000000e-13))));
    // species 6: NC12H26
    species[6] =
      -2.621815940000000e+00 * logT + 5.009946260000000e+01 +
      T * (1.472377110000000e-01 +
           T * (-4.719851355000000e-05 +
                T * (1.024804226666667e-08 + T * (-1.009005575000000e-12))));
  } else {
    // species 4: NC7H16
    species[4] =
      +2.221489690000000e+01 * logT - 9.230401960000000e+01 +
      T * (3.476757500000000e-02 +
           T * (-5.920356450000000e-06 +
                T * (6.109949266666667e-10 + T * (-2.653256650000000e-14))));
    // species 5: NC10H22
    species[5] =
      +3.198822390000000e+01 * logT - 1.405041210000000e+02 +
      T * (4.772449220000000e-02 +
           T * (-8.113819549999999e-06 +
                T * (8.365441966666666e-10 + T * (-3.630394300000000e-14))));
    // species 6: NC12H26
    species[6] =
      +3.850950370000000e+01 * logT - 1.726709220000000e+02 +
      T * (5.635500480000000e-02 +
           T * (-9.574660000000001e-06 +
                T * (9.867495399999999e-10 + T * (-4.281103750000000e-14))));
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    species[7] =
      -4.208688930000000e+00 * logT + 4.495217010000000e+01 +
      T * (1.114405810000000e-01 +
           T * (-3.956732910000000e-05 +
                T * (9.746874733333333e-09 + T * (-1.109357977500000e-12))));
  } else {
    // species 7: IC8H18
    species[7] =
      +2.713735900000000e+01 * logT - 1.232774950000000e+02 +
      T * (3.790048900000000e-02 +
           T * (-6.471867900000000e-06 +
                T * (6.692012400000000e-10 + T * (-2.910014500000000e-14))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: POSF10264
    species[0] =
      +5.891132700000000e-02 +
      T * (2.100002800000000e-04 +
           T * (-5.550326400000000e-07 + T * (3.289537240000000e-10)));
    // species 1: POSF10289
    species[1] =
      +8.874934199999999e-02 +
      T * (8.544855600000000e-05 +
           T * (-3.514906200000000e-07 + T * (2.159876160000000e-10)));
    // species 2: POSF10325
    species[2] =
      +7.262483200000000e-02 +
      T * (1.464727400000000e-04 +
           T * (-4.534633200000000e-07 + T * (2.757423160000000e-10)));
    // species 3: POSF11498
    species[3] =
      +9.308420100000001e-02 +
      T * (1.614214860000000e-04 +
           T * (-5.235925199999999e-07 + T * (3.198820360000000e-10)));
    // species 8: O2
    species[8] =
      -2.996734160000000e-03 +
      T * (1.969460402000000e-05 +
           T * (-2.904388527000000e-08 + T * (1.297491348000000e-11)));
    // species 9: N2
    species[9] =
      +1.408240400000000e-03 +
      T * (-7.926444000000000e-06 +
           T * (1.692454500000000e-08 + T * (-9.779416000000000e-12)));
    // species 10: H2O
    species[10] =
      -2.036434100000000e-03 +
      T * (1.304080422000000e-05 +
           T * (-1.646391186000000e-08 + T * (7.087912680000000e-12)));
    // species 11: CO2
    species[11] =
      +8.984596770000000e-03 +
      T * (-1.424712538000000e-05 +
           T * (7.377570659999999e-09 + T * (-5.747981920000000e-13)));
  } else {
    // species 0: POSF10264
    species[0] =
      +5.546209200000000e-02 +
      T * (-3.467547600000000e-05 +
           T * (5.274735599999999e-09 + T * (2.558875960000000e-13)));
    // species 1: POSF10289
    species[1] =
      +6.918181499999999e-02 +
      T * (-4.634399400000000e-05 +
           T * (5.855934300000000e-09 + T * (1.081674560000000e-12)));
    // species 2: POSF10325
    species[2] =
      +6.658908700000001e-02 +
      T * (-5.193493800000000e-05 +
           T * (1.343250030000000e-08 + T * (-9.442860800000000e-13)));
    // species 3: POSF11498
    species[3] =
      +6.792809100000000e-02 +
      T * (-4.109200000000000e-05 +
           T * (7.490869200000000e-09 + T * (-2.785282040000000e-13)));
    // species 8: O2
    species[8] =
      +1.483087540000000e-03 +
      T * (-1.515933338000000e-06 +
           T * (6.284116650000000e-10 + T * (-8.668711760000000e-14)));
    // species 9: N2
    species[9] =
      +1.487976800000000e-03 +
      T * (-1.136952000000000e-06 +
           T * (3.029111400000000e-10 + T * (-2.701340400000000e-14)));
    // species 10: H2O
    species[10] =
      +2.176918040000000e-03 +
      T * (-3.281450360000000e-07 +
           T * (-2.911259610000000e-10 + T * (6.728039680000000e-14)));
    // species 11: CO2
    species[11] =
      +4.414370260000000e-03 +
      T * (-4.429628080000000e-06 +
           T * (1.570470564000000e-09 + T * (-1.888336656000000e-13)));
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    species[4] =
      +8.543558200000000e-02 +
      T * (-1.050693572000000e-04 +
           T * (4.888371630000000e-08 + T * (-8.095797000000000e-12)));
    // species 5: NC10H22
    species[5] =
      +1.225350120000000e-01 +
      T * (-1.553631478000000e-04 +
           T * (7.495046310000000e-08 + T * (-1.294192152000000e-11)));
    // species 6: NC12H26
    species[6] =
      +1.472377110000000e-01 +
      T * (-1.887940542000000e-04 +
           T * (9.223238040000001e-08 + T * (-1.614408920000000e-11)));
  } else {
    // species 4: NC7H16
    species[4] =
      +3.476757500000000e-02 +
      T * (-2.368142580000000e-05 +
           T * (5.498954340000000e-09 + T * (-4.245210640000000e-13)));
    // species 5: NC10H22
    species[5] =
      +4.772449220000000e-02 +
      T * (-3.245527820000000e-05 +
           T * (7.528897770000000e-09 + T * (-5.808630880000000e-13)));
    // species 6: NC12H26
    species[6] =
      +5.635500480000000e-02 +
      T * (-3.829864000000000e-05 +
           T * (8.880745859999999e-09 + T * (-6.849766000000000e-13)));
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    species[7] =
      +1.114405810000000e-01 +
      T * (-1.582693164000000e-04 +
           T * (8.772187260000001e-08 + T * (-1.774972764000000e-11)));
  } else {
    // species 7: IC8H18
    species[7] =
      +3.790048900000000e-02 +
      T * (-2.588747160000000e-05 +
           T * (6.022811160000000e-09 + T * (-4.656023200000000e-13)));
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

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: POSF10264
    result +=
      y[0] *
      (+(+4.704912700000000e+00 - Shift) +
       T * (5.891132700000000e-02 +
            T * (1.050001400000000e-04 +
                 T * (-1.850108800000000e-07 + T * (8.223843100000000e-11))))) *
      0.0064810074077915;
    // species 1: POSF10289
    result +=
      y[1] *
      (+(+4.026460600000000e-02 - Shift) +
       T * (8.874934199999999e-02 +
            T * (4.272427800000000e-05 +
                 T * (-1.171635400000000e-07 + T * (5.399690400000000e-11))))) *
      0.0059767147194530;
    // species 2: POSF10325
    result +=
      y[2] *
      (+(+2.578551800000000e+00 - Shift) +
       T * (7.262483200000000e-02 +
            T * (7.323637000000000e-05 +
                 T * (-1.511544400000000e-07 + T * (6.893557900000000e-11))))) *
      0.0064810074077915;
    // species 3: POSF11498
    result +=
      y[3] *
      (+(+4.217775300000000e+00 - Shift) +
       T * (9.308420100000001e-02 +
            T * (8.071074300000000e-05 +
                 T * (-1.745308400000000e-07 + T * (7.997050900000000e-11))))) *
      0.0054239641584448;
    // species 8: O2
    result +=
      y[8] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 9: N2
    result +=
      y[9] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
    // species 10: H2O
    result +=
      y[10] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
    // species 11: CO2
    result +=
      y[11] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
  } else {
    // species 0: POSF10264
    result +=
      y[0] *
      (+(+2.589742300000000e+01 - Shift) +
       T * (5.546209200000000e-02 +
            T * (-1.733773800000000e-05 +
                 T * (1.758245200000000e-09 + T * (6.397189900000000e-14))))) *
      0.0064810074077915;
    // species 1: POSF10289
    result +=
      y[1] *
      (+(+2.011505300000000e+01 - Shift) +
       T * (6.918181499999999e-02 +
            T * (-2.317199700000000e-05 +
                 T * (1.951978100000000e-09 + T * (2.704186400000000e-13))))) *
      0.0059767147194530;
    // species 2: POSF10325
    result +=
      y[2] *
      (+(+2.135789100000000e+01 - Shift) +
       T * (6.658908700000001e-02 +
            T * (-2.596746900000000e-05 +
                 T * (4.477500100000000e-09 + T * (-2.360715200000000e-13))))) *
      0.0064810074077915;
    // species 3: POSF11498
    result +=
      y[3] *
      (+(+3.364304000000000e+01 - Shift) +
       T * (6.792809100000000e-02 +
            T * (-2.054600000000000e-05 +
                 T * (2.496956400000000e-09 + T * (-6.963205100000001e-14))))) *
      0.0054239641584448;
    // species 8: O2
    result +=
      y[8] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 9: N2
    result +=
      y[9] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 10: H2O
    result +=
      y[10] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
    // species 11: CO2
    result +=
      y[11] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    result +=
      y[4] *
      (+(-1.268361870000000e+00 - Shift) +
       T * (8.543558200000000e-02 +
            T * (-5.253467860000000e-05 +
                 T * (1.629457210000000e-08 + T * (-2.023949250000000e-12))))) *
      0.0099795419390250;
    // species 5: NC10H22
    result +=
      y[5] *
      (+(-2.084169690000000e+00 - Shift) +
       T * (1.225350120000000e-01 +
            T * (-7.768157390000000e-05 +
                 T * (2.498348770000000e-08 + T * (-3.235480380000000e-12))))) *
      0.0070280983371519;
    // species 6: NC12H26
    result +=
      y[6] *
      (+(-2.621815940000000e+00 - Shift) +
       T * (1.472377110000000e-01 +
            T * (-9.439702710000000e-05 +
                 T * (3.074412680000000e-08 + T * (-4.036022300000000e-12))))) *
      0.0058706117177410;
  } else {
    // species 4: NC7H16
    result +=
      y[4] *
      (+(+2.221489690000000e+01 - Shift) +
       T * (3.476757500000000e-02 +
            T * (-1.184071290000000e-05 +
                 T * (1.832984780000000e-09 + T * (-1.061302660000000e-13))))) *
      0.0099795419390250;
    // species 5: NC10H22
    result +=
      y[5] *
      (+(+3.198822390000000e+01 - Shift) +
       T * (4.772449220000000e-02 +
            T * (-1.622763910000000e-05 +
                 T * (2.509632590000000e-09 + T * (-1.452157720000000e-13))))) *
      0.0070280983371519;
    // species 6: NC12H26
    result +=
      y[6] *
      (+(+3.850950370000000e+01 - Shift) +
       T * (5.635500480000000e-02 +
            T * (-1.914932000000000e-05 +
                 T * (2.960248620000000e-09 + T * (-1.712441500000000e-13))))) *
      0.0058706117177410;
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    result +=
      y[7] *
      (+(-4.208688930000000e+00 - Shift) +
       T * (1.114405810000000e-01 +
            T * (-7.913465820000000e-05 +
                 T * (2.924062420000000e-08 + T * (-4.437431910000000e-12))))) *
      0.0087541144337839;
  } else {
    // species 7: IC8H18
    result +=
      y[7] *
      (+(+2.713735900000000e+01 - Shift) +
       T * (3.790048900000000e-02 +
            T * (-1.294373580000000e-05 +
                 T * (2.007603720000000e-09 + T * (-1.164005800000000e-13))))) *
      0.0087541144337839;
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

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: POSF10264
    result +=
      y[0] *
      (+(+4.704912700000000e+00 - Shift) - 3.739186300000000e+04 * invT +
       T * (2.945566350000000e-02 +
            T * (3.500004666666667e-05 +
                 T * (-4.625272000000000e-08 + T * (1.644768620000000e-11))))) *
      0.0064810074077915;
    // species 1: POSF10289
    result +=
      y[1] *
      (+(+4.026460600000000e-02 - Shift) - 3.519053500000000e+04 * invT +
       T * (4.437467100000000e-02 +
            T * (1.424142600000000e-05 +
                 T * (-2.929088500000000e-08 + T * (1.079938080000000e-11))))) *
      0.0059767147194530;
    // species 2: POSF10325
    result +=
      y[2] *
      (+(+2.578551800000000e+00 - Shift) - 3.802985500000000e+04 * invT +
       T * (3.631241600000000e-02 +
            T * (2.441212333333333e-05 +
                 T * (-3.778861000000000e-08 + T * (1.378711580000000e-11))))) *
      0.0064810074077915;
    // species 3: POSF11498
    result +=
      y[3] *
      (+(+4.217775300000000e+00 - Shift) - 4.701783600000000e+04 * invT +
       T * (4.654210050000000e-02 +
            T * (2.690358100000000e-05 +
                 T * (-4.363271000000000e-08 + T * (1.599410180000000e-11))))) *
      0.0054239641584448;
    // species 8: O2
    result +=
      y[8] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    // species 9: N2
    result +=
      y[9] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    // species 10: H2O
    result +=
      y[10] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    // species 11: CO2
    result +=
      y[11] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
  } else {
    // species 0: POSF10264
    result +=
      y[0] *
      (+(+2.589742300000000e+01 - Shift) - 4.633780500000000e+04 * invT +
       T * (2.773104600000000e-02 +
            T * (-5.779246000000000e-06 +
                 T * (4.395613000000000e-10 + T * (1.279437980000000e-14))))) *
      0.0064810074077915;
    // species 1: POSF10289
    result +=
      y[1] *
      (+(+2.011505300000000e+01 - Shift) - 4.254968400000000e+04 * invT +
       T * (3.459090750000000e-02 +
            T * (-7.723999000000000e-06 +
                 T * (4.879945250000000e-10 + T * (5.408372800000001e-14))))) *
      0.0059767147194530;
    // species 2: POSF10325
    result +=
      y[2] *
      (+(+2.135789100000000e+01 - Shift) - 4.579699600000000e+04 * invT +
       T * (3.329454350000000e-02 +
            T * (-8.655823000000001e-06 +
                 T * (1.119375025000000e-09 + T * (-4.721430400000000e-14))))) *
      0.0064810074077915;
    // species 3: POSF11498
    result +=
      y[3] *
      (+(+3.364304000000000e+01 - Shift) - 5.836167200000000e+04 * invT +
       T * (3.396404550000000e-02 +
            T * (-6.848666666666667e-06 +
                 T * (6.242391000000000e-10 + T * (-1.392641020000000e-14))))) *
      0.0054239641584448;
    // species 8: O2
    result +=
      y[8] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    // species 9: N2
    result +=
      y[9] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    // species 10: H2O
    result +=
      y[10] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    // species 11: CO2
    result +=
      y[11] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    result +=
      y[4] *
      (+(-1.268361870000000e+00 - Shift) - 2.565865650000000e+04 * invT +
       T * (4.271779100000000e-02 +
            T * (-1.751155953333333e-05 +
                 T * (4.073643025000000e-09 + T * (-4.047898500000000e-13))))) *
      0.0099795419390250;
    // species 5: NC10H22
    result +=
      y[5] *
      (+(-2.084169690000000e+00 - Shift) - 3.430218630000000e+04 * invT +
       T * (6.126750600000000e-02 +
            T * (-2.589385796666667e-05 +
                 T * (6.245871925000000e-09 + T * (-6.470960760000000e-13))))) *
      0.0070280983371519;
    // species 6: NC12H26
    result +=
      y[6] *
      (+(-2.621815940000000e+00 - Shift) - 4.006542530000000e+04 * invT +
       T * (7.361885550000000e-02 +
            T * (-3.146567570000000e-05 +
                 T * (7.686031700000000e-09 + T * (-8.072044600000001e-13))))) *
      0.0058706117177410;
  } else {
    // species 4: NC7H16
    result +=
      y[4] *
      (+(+2.221489690000000e+01 - Shift) - 3.427600810000000e+04 * invT +
       T * (1.738378750000000e-02 +
            T * (-3.946904300000000e-06 +
                 T * (4.582461950000000e-10 + T * (-2.122605320000000e-14))))) *
      0.0099795419390250;
    // species 5: NC10H22
    result +=
      y[5] *
      (+(+3.198822390000000e+01 - Shift) - 4.663928400000000e+04 * invT +
       T * (2.386224610000000e-02 +
            T * (-5.409213033333333e-06 +
                 T * (6.274081475000000e-10 + T * (-2.904315440000000e-14))))) *
      0.0070280983371519;
    // species 6: NC12H26
    result +=
      y[6] *
      (+(+3.850950370000000e+01 - Shift) - 5.488434650000000e+04 * invT +
       T * (2.817750240000000e-02 +
            T * (-6.383106666666667e-06 +
                 T * (7.400621550000000e-10 + T * (-3.424883000000000e-14))))) *
      0.0058706117177410;
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    result +=
      y[7] *
      (+(-4.208688930000000e+00 - Shift) - 2.994468750000000e+04 * invT +
       T * (5.572029050000000e-02 +
            T * (-2.637821940000000e-05 +
                 T * (7.310156050000000e-09 + T * (-8.874863820000000e-13))))) *
      0.0087541144337839;
  } else {
    // species 7: IC8H18
    result +=
      y[7] *
      (+(+2.713735900000000e+01 - Shift) - 4.079581770000000e+04 * invT +
       T * (1.895024450000000e-02 +
            T * (-4.314578600000000e-06 +
                 T * (5.019009300000000e-10 + T * (-2.328011600000000e-14))))) *
      0.0087541144337839;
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

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: POSF10264
    result_mean +=
      y[0] *
      (+(+4.704912700000000e+00 - Shift) - 3.739186300000000e+04 * invT +
       T * (2.945566350000000e-02 +
            T * (3.500004666666667e-05 +
                 T * (-4.625272000000000e-08 + T * (1.644768620000000e-11))))) *
      0.0064810074077915;
    result_cap +=
      y[0] *
      (+(+4.704912700000000e+00 - Shift) +
       T * (5.891132700000000e-02 +
            T * (1.050001400000000e-04 +
                 T * (-1.850108800000000e-07 + T * (8.223843100000000e-11))))) *
      0.0064810074077915;
    // species 1: POSF10289
    result_mean +=
      y[1] *
      (+(+4.026460600000000e-02 - Shift) - 3.519053500000000e+04 * invT +
       T * (4.437467100000000e-02 +
            T * (1.424142600000000e-05 +
                 T * (-2.929088500000000e-08 + T * (1.079938080000000e-11))))) *
      0.0059767147194530;
    result_cap +=
      y[1] *
      (+(+4.026460600000000e-02 - Shift) +
       T * (8.874934199999999e-02 +
            T * (4.272427800000000e-05 +
                 T * (-1.171635400000000e-07 + T * (5.399690400000000e-11))))) *
      0.0059767147194530;
    // species 2: POSF10325
    result_mean +=
      y[2] *
      (+(+2.578551800000000e+00 - Shift) - 3.802985500000000e+04 * invT +
       T * (3.631241600000000e-02 +
            T * (2.441212333333333e-05 +
                 T * (-3.778861000000000e-08 + T * (1.378711580000000e-11))))) *
      0.0064810074077915;
    result_cap +=
      y[2] *
      (+(+2.578551800000000e+00 - Shift) +
       T * (7.262483200000000e-02 +
            T * (7.323637000000000e-05 +
                 T * (-1.511544400000000e-07 + T * (6.893557900000000e-11))))) *
      0.0064810074077915;
    // species 3: POSF11498
    result_mean +=
      y[3] *
      (+(+4.217775300000000e+00 - Shift) - 4.701783600000000e+04 * invT +
       T * (4.654210050000000e-02 +
            T * (2.690358100000000e-05 +
                 T * (-4.363271000000000e-08 + T * (1.599410180000000e-11))))) *
      0.0054239641584448;
    result_cap +=
      y[3] *
      (+(+4.217775300000000e+00 - Shift) +
       T * (9.308420100000001e-02 +
            T * (8.071074300000000e-05 +
                 T * (-1.745308400000000e-07 + T * (7.997050900000000e-11))))) *
      0.0054239641584448;
    // species 8: O2
    result_mean +=
      y[8] *
      (+(+3.782456360000000e+00 - Shift) - 1.063943560000000e+03 * invT +
       T * (-1.498367080000000e-03 +
            T * (3.282434003333333e-06 +
                 T * (-2.420323772500000e-09 + T * (6.487456740000000e-13))))) *
      0.0312519532470779;
    result_cap +=
      y[8] *
      (+(+3.782456360000000e+00 - Shift) +
       T * (-2.996734160000000e-03 +
            T * (9.847302010000000e-06 +
                 T * (-9.681295090000001e-09 + T * (3.243728370000000e-12))))) *
      0.0312519532470779;
    // species 9: N2
    result_mean +=
      y[9] *
      (+(+3.298677000000000e+00 - Shift) - 1.020899900000000e+03 * invT +
       T * (7.041202000000000e-04 +
            T * (-1.321074000000000e-06 +
                 T * (1.410378750000000e-09 + T * (-4.889707999999999e-13))))) *
      0.0356964374955379;
    result_cap +=
      y[9] *
      (+(+3.298677000000000e+00 - Shift) +
       T * (1.408240400000000e-03 +
            T * (-3.963222000000000e-06 +
                 T * (5.641515000000000e-09 + T * (-2.444854000000000e-12))))) *
      0.0356964374955379;
    // species 10: H2O
    result_mean +=
      y[10] *
      (+(+4.198640560000000e+00 - Shift) - 3.029372670000000e+04 * invT +
       T * (-1.018217050000000e-03 +
            T * (2.173467370000000e-06 +
                 T * (-1.371992655000000e-09 + T * (3.543956340000000e-13))))) *
      0.0555092978073827;
    result_cap +=
      y[10] *
      (+(+4.198640560000000e+00 - Shift) +
       T * (-2.036434100000000e-03 +
            T * (6.520402110000000e-06 +
                 T * (-5.487970620000000e-09 + T * (1.771978170000000e-12))))) *
      0.0555092978073827;
    // species 11: CO2
    result_mean +=
      y[11] *
      (+(+2.356773520000000e+00 - Shift) - 4.837196970000000e+04 * invT +
       T * (4.492298385000000e-03 +
            T * (-2.374520896666666e-06 +
                 T * (6.147975550000000e-10 + T * (-2.873990960000000e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[11] *
      (+(+2.356773520000000e+00 - Shift) +
       T * (8.984596770000000e-03 +
            T * (-7.123562690000000e-06 +
                 T * (2.459190220000000e-09 + T * (-1.436995480000000e-13))))) *
      0.0227226249176305;
  } else {
    // species 0: POSF10264
    result_mean +=
      y[0] *
      (+(+2.589742300000000e+01 - Shift) - 4.633780500000000e+04 * invT +
       T * (2.773104600000000e-02 +
            T * (-5.779246000000000e-06 +
                 T * (4.395613000000000e-10 + T * (1.279437980000000e-14))))) *
      0.0064810074077915;
    result_cap +=
      y[0] *
      (+(+2.589742300000000e+01 - Shift) +
       T * (5.546209200000000e-02 +
            T * (-1.733773800000000e-05 +
                 T * (1.758245200000000e-09 + T * (6.397189900000000e-14))))) *
      0.0064810074077915;
    // species 1: POSF10289
    result_mean +=
      y[1] *
      (+(+2.011505300000000e+01 - Shift) - 4.254968400000000e+04 * invT +
       T * (3.459090750000000e-02 +
            T * (-7.723999000000000e-06 +
                 T * (4.879945250000000e-10 + T * (5.408372800000001e-14))))) *
      0.0059767147194530;
    result_cap +=
      y[1] *
      (+(+2.011505300000000e+01 - Shift) +
       T * (6.918181499999999e-02 +
            T * (-2.317199700000000e-05 +
                 T * (1.951978100000000e-09 + T * (2.704186400000000e-13))))) *
      0.0059767147194530;
    // species 2: POSF10325
    result_mean +=
      y[2] *
      (+(+2.135789100000000e+01 - Shift) - 4.579699600000000e+04 * invT +
       T * (3.329454350000000e-02 +
            T * (-8.655823000000001e-06 +
                 T * (1.119375025000000e-09 + T * (-4.721430400000000e-14))))) *
      0.0064810074077915;
    result_cap +=
      y[2] *
      (+(+2.135789100000000e+01 - Shift) +
       T * (6.658908700000001e-02 +
            T * (-2.596746900000000e-05 +
                 T * (4.477500100000000e-09 + T * (-2.360715200000000e-13))))) *
      0.0064810074077915;
    // species 3: POSF11498
    result_mean +=
      y[3] *
      (+(+3.364304000000000e+01 - Shift) - 5.836167200000000e+04 * invT +
       T * (3.396404550000000e-02 +
            T * (-6.848666666666667e-06 +
                 T * (6.242391000000000e-10 + T * (-1.392641020000000e-14))))) *
      0.0054239641584448;
    result_cap +=
      y[3] *
      (+(+3.364304000000000e+01 - Shift) +
       T * (6.792809100000000e-02 +
            T * (-2.054600000000000e-05 +
                 T * (2.496956400000000e-09 + T * (-6.963205100000001e-14))))) *
      0.0054239641584448;
    // species 8: O2
    result_mean +=
      y[8] *
      (+(+3.282537840000000e+00 - Shift) - 1.088457720000000e+03 * invT +
       T * (7.415437700000000e-04 +
            T * (-2.526555563333333e-07 +
                 T * (5.236763875000000e-11 + T * (-4.334355880000000e-15))))) *
      0.0312519532470779;
    result_cap +=
      y[8] *
      (+(+3.282537840000000e+00 - Shift) +
       T * (1.483087540000000e-03 +
            T * (-7.579666690000000e-07 +
                 T * (2.094705550000000e-10 + T * (-2.167177940000000e-14))))) *
      0.0312519532470779;
    // species 9: N2
    result_mean +=
      y[9] *
      (+(+2.926640000000000e+00 - Shift) - 9.227977000000000e+02 * invT +
       T * (7.439884000000000e-04 +
            T * (-1.894920000000000e-07 +
                 T * (2.524259500000000e-11 + T * (-1.350670200000000e-15))))) *
      0.0356964374955379;
    result_cap +=
      y[9] *
      (+(+2.926640000000000e+00 - Shift) +
       T * (1.487976800000000e-03 +
            T * (-5.684760000000000e-07 +
                 T * (1.009703800000000e-10 + T * (-6.753351000000000e-15))))) *
      0.0356964374955379;
    // species 10: H2O
    result_mean +=
      y[10] *
      (+(+3.033992490000000e+00 - Shift) - 3.000429710000000e+04 * invT +
       T * (1.088459020000000e-03 +
            T * (-5.469083933333333e-08 +
                 T * (-2.426049675000000e-11 + T * (3.364019840000000e-15))))) *
      0.0555092978073827;
    result_cap +=
      y[10] *
      (+(+3.033992490000000e+00 - Shift) +
       T * (2.176918040000000e-03 +
            T * (-1.640725180000000e-07 +
                 T * (-9.704198700000000e-11 + T * (1.682009920000000e-14))))) *
      0.0555092978073827;
    // species 11: CO2
    result_mean +=
      y[11] *
      (+(+3.857460290000000e+00 - Shift) - 4.875916600000000e+04 * invT +
       T * (2.207185130000000e-03 +
            T * (-7.382713466666667e-07 +
                 T * (1.308725470000000e-10 + T * (-9.441683280000000e-15))))) *
      0.0227226249176305;
    result_cap +=
      y[11] *
      (+(+3.857460290000000e+00 - Shift) +
       T * (4.414370260000000e-03 +
            T * (-2.214814040000000e-06 +
                 T * (5.234901880000001e-10 + T * (-4.720841640000000e-14))))) *
      0.0227226249176305;
  }

  // species with midpoint at T=1391 kelvin
  if (T < 1391) {
    // species 4: NC7H16
    result_mean +=
      y[4] *
      (+(-1.268361870000000e+00 - Shift) - 2.565865650000000e+04 * invT +
       T * (4.271779100000000e-02 +
            T * (-1.751155953333333e-05 +
                 T * (4.073643025000000e-09 + T * (-4.047898500000000e-13))))) *
      0.0099795419390250;
    result_cap +=
      y[4] *
      (+(-1.268361870000000e+00 - Shift) +
       T * (8.543558200000000e-02 +
            T * (-5.253467860000000e-05 +
                 T * (1.629457210000000e-08 + T * (-2.023949250000000e-12))))) *
      0.0099795419390250;
    // species 5: NC10H22
    result_mean +=
      y[5] *
      (+(-2.084169690000000e+00 - Shift) - 3.430218630000000e+04 * invT +
       T * (6.126750600000000e-02 +
            T * (-2.589385796666667e-05 +
                 T * (6.245871925000000e-09 + T * (-6.470960760000000e-13))))) *
      0.0070280983371519;
    result_cap +=
      y[5] *
      (+(-2.084169690000000e+00 - Shift) +
       T * (1.225350120000000e-01 +
            T * (-7.768157390000000e-05 +
                 T * (2.498348770000000e-08 + T * (-3.235480380000000e-12))))) *
      0.0070280983371519;
    // species 6: NC12H26
    result_mean +=
      y[6] *
      (+(-2.621815940000000e+00 - Shift) - 4.006542530000000e+04 * invT +
       T * (7.361885550000000e-02 +
            T * (-3.146567570000000e-05 +
                 T * (7.686031700000000e-09 + T * (-8.072044600000001e-13))))) *
      0.0058706117177410;
    result_cap +=
      y[6] *
      (+(-2.621815940000000e+00 - Shift) +
       T * (1.472377110000000e-01 +
            T * (-9.439702710000000e-05 +
                 T * (3.074412680000000e-08 + T * (-4.036022300000000e-12))))) *
      0.0058706117177410;
  } else {
    // species 4: NC7H16
    result_mean +=
      y[4] *
      (+(+2.221489690000000e+01 - Shift) - 3.427600810000000e+04 * invT +
       T * (1.738378750000000e-02 +
            T * (-3.946904300000000e-06 +
                 T * (4.582461950000000e-10 + T * (-2.122605320000000e-14))))) *
      0.0099795419390250;
    result_cap +=
      y[4] *
      (+(+2.221489690000000e+01 - Shift) +
       T * (3.476757500000000e-02 +
            T * (-1.184071290000000e-05 +
                 T * (1.832984780000000e-09 + T * (-1.061302660000000e-13))))) *
      0.0099795419390250;
    // species 5: NC10H22
    result_mean +=
      y[5] *
      (+(+3.198822390000000e+01 - Shift) - 4.663928400000000e+04 * invT +
       T * (2.386224610000000e-02 +
            T * (-5.409213033333333e-06 +
                 T * (6.274081475000000e-10 + T * (-2.904315440000000e-14))))) *
      0.0070280983371519;
    result_cap +=
      y[5] *
      (+(+3.198822390000000e+01 - Shift) +
       T * (4.772449220000000e-02 +
            T * (-1.622763910000000e-05 +
                 T * (2.509632590000000e-09 + T * (-1.452157720000000e-13))))) *
      0.0070280983371519;
    // species 6: NC12H26
    result_mean +=
      y[6] *
      (+(+3.850950370000000e+01 - Shift) - 5.488434650000000e+04 * invT +
       T * (2.817750240000000e-02 +
            T * (-6.383106666666667e-06 +
                 T * (7.400621550000000e-10 + T * (-3.424883000000000e-14))))) *
      0.0058706117177410;
    result_cap +=
      y[6] *
      (+(+3.850950370000000e+01 - Shift) +
       T * (5.635500480000000e-02 +
            T * (-1.914932000000000e-05 +
                 T * (2.960248620000000e-09 + T * (-1.712441500000000e-13))))) *
      0.0058706117177410;
  }

  // species with midpoint at T=1396 kelvin
  if (T < 1396) {
    // species 7: IC8H18
    result_mean +=
      y[7] *
      (+(-4.208688930000000e+00 - Shift) - 2.994468750000000e+04 * invT +
       T * (5.572029050000000e-02 +
            T * (-2.637821940000000e-05 +
                 T * (7.310156050000000e-09 + T * (-8.874863820000000e-13))))) *
      0.0087541144337839;
    result_cap +=
      y[7] *
      (+(-4.208688930000000e+00 - Shift) +
       T * (1.114405810000000e-01 +
            T * (-7.913465820000000e-05 +
                 T * (2.924062420000000e-08 + T * (-4.437431910000000e-12))))) *
      0.0087541144337839;
  } else {
    // species 7: IC8H18
    result_mean +=
      y[7] *
      (+(+2.713735900000000e+01 - Shift) - 4.079581770000000e+04 * invT +
       T * (1.895024450000000e-02 +
            T * (-4.314578600000000e-06 +
                 T * (5.019009300000000e-10 + T * (-2.328011600000000e-14))))) *
      0.0087541144337839;
    result_cap +=
      y[7] *
      (+(+2.713735900000000e+01 - Shift) +
       T * (3.790048900000000e-02 +
            T * (-1.294373580000000e-05 +
                 T * (2.007603720000000e-09 + T * (-1.164005800000000e-13))))) *
      0.0087541144337839;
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
  x[0] = y[0] / (1.5429699999999997e+02 * YOW);
  x[1] = y[1] / (1.6731600000000000e+02 * YOW);
  x[2] = y[2] / (1.5429699999999997e+02 * YOW);
  x[3] = y[3] / (1.8436699999999999e+02 * YOW);
  x[4] = y[4] / (1.0020500000000000e+02 * YOW);
  x[5] = y[5] / (1.4228600000000000e+02 * YOW);
  x[6] = y[6] / (1.7034000000000000e+02 * YOW);
  x[7] = y[7] / (1.1423200000000000e+02 * YOW);
  x[8] = y[8] / (3.1998000000000001e+01 * YOW);
  x[9] = y[9] / (2.8013999999999999e+01 * YOW);
  x[10] = y[10] / (1.8015000000000001e+01 * YOW);
  x[11] = y[11] / (4.4009000000000000e+01 * YOW);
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
  XW += x[0] * 1.5429699999999997e+02;     // POSF10264
  XW += x[1] * 1.6731600000000000e+02;     // POSF10289
  XW += x[2] * 1.5429699999999997e+02;     // POSF10325
  XW += x[3] * 1.8436699999999999e+02;     // POSF11498
  XW += x[4] * 1.0020500000000000e+02;     // NC7H16
  XW += x[5] * 1.4228600000000000e+02;     // NC10H22
  XW += x[6] * 1.7034000000000000e+02;     // NC12H26
  XW += x[7] * 1.1423200000000000e+02;     // IC8H18
  XW += x[8] * 3.1998000000000001e+01;     // O2
  XW += x[9] * 2.8013999999999999e+01;     // N2
  XW += x[10] * 1.8015000000000001e+01;    // H2O
  XW += x[11] * 4.4009000000000000e+01;    // CO2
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
  W += c[0] * 1.5429699999999997e+02;  // POSF10264
  W += c[1] * 1.6731600000000000e+02;  // POSF10289
  W += c[2] * 1.5429699999999997e+02;  // POSF10325
  W += c[3] * 1.8436699999999999e+02;  // POSF11498
  W += c[4] * 1.0020500000000000e+02;  // NC7H16
  W += c[5] * 1.4228600000000000e+02;  // NC10H22
  W += c[6] * 1.7034000000000000e+02;  // NC12H26
  W += c[7] * 1.1423200000000000e+02;  // IC8H18
  W += c[8] * 3.1998000000000001e+01;  // O2
  W += c[9] * 2.8013999999999999e+01;  // N2
  W += c[10] * 1.8015000000000001e+01; // H2O
  W += c[11] * 4.4009000000000000e+01; // CO2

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
  XW += x[0] * 1.5429699999999997e+02;       // POSF10264
  XW += x[1] * 1.6731600000000000e+02;       // POSF10289
  XW += x[2] * 1.5429699999999997e+02;       // POSF10325
  XW += x[3] * 1.8436699999999999e+02;       // POSF11498
  XW += x[4] * 1.0020500000000000e+02;       // NC7H16
  XW += x[5] * 1.4228600000000000e+02;       // NC10H22
  XW += x[6] * 1.7034000000000000e+02;       // NC12H26
  XW += x[7] * 1.1423200000000000e+02;       // IC8H18
  XW += x[8] * 3.1998000000000001e+01;       // O2
  XW += x[9] * 2.8013999999999999e+01;       // N2
  XW += x[10] * 1.8015000000000001e+01;      // H2O
  XW += x[11] * 4.4009000000000000e+01;      // CO2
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
  W += c[0] * 1.5429699999999997e+02;  // POSF10264
  W += c[1] * 1.6731600000000000e+02;  // POSF10289
  W += c[2] * 1.5429699999999997e+02;  // POSF10325
  W += c[3] * 1.8436699999999999e+02;  // POSF11498
  W += c[4] * 1.0020500000000000e+02;  // NC7H16
  W += c[5] * 1.4228600000000000e+02;  // NC10H22
  W += c[6] * 1.7034000000000000e+02;  // NC12H26
  W += c[7] * 1.1423200000000000e+02;  // IC8H18
  W += c[8] * 3.1998000000000001e+01;  // O2
  W += c[9] * 2.8013999999999999e+01;  // N2
  W += c[10] * 1.8015000000000001e+01; // H2O
  W += c[11] * 4.4009000000000000e+01; // CO2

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
  XW += x[0] * 1.5429699999999997e+02;  // POSF10264
  XW += x[1] * 1.6731600000000000e+02;  // POSF10289
  XW += x[2] * 1.5429699999999997e+02;  // POSF10325
  XW += x[3] * 1.8436699999999999e+02;  // POSF11498
  XW += x[4] * 1.0020500000000000e+02;  // NC7H16
  XW += x[5] * 1.4228600000000000e+02;  // NC10H22
  XW += x[6] * 1.7034000000000000e+02;  // NC12H26
  XW += x[7] * 1.1423200000000000e+02;  // IC8H18
  XW += x[8] * 3.1998000000000001e+01;  // O2
  XW += x[9] * 2.8013999999999999e+01;  // N2
  XW += x[10] * 1.8015000000000001e+01; // H2O
  XW += x[11] * 4.4009000000000000e+01; // CO2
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
  W += c[0] * 1.5429699999999997e+02;  // POSF10264
  W += c[1] * 1.6731600000000000e+02;  // POSF10289
  W += c[2] * 1.5429699999999997e+02;  // POSF10325
  W += c[3] * 1.8436699999999999e+02;  // POSF11498
  W += c[4] * 1.0020500000000000e+02;  // NC7H16
  W += c[5] * 1.4228600000000000e+02;  // NC10H22
  W += c[6] * 1.7034000000000000e+02;  // NC12H26
  W += c[7] * 1.1423200000000000e+02;  // IC8H18
  W += c[8] * 3.1998000000000001e+01;  // O2
  W += c[9] * 2.8013999999999999e+01;  // N2
  W += c[10] * 1.8015000000000001e+01; // H2O
  W += c[11] * 4.4009000000000000e+01; // CO2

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
  XW += x[0] * 1.5429699999999997e+02;  // POSF10264
  XW += x[1] * 1.6731600000000000e+02;  // POSF10289
  XW += x[2] * 1.5429699999999997e+02;  // POSF10325
  XW += x[3] * 1.8436699999999999e+02;  // POSF11498
  XW += x[4] * 1.0020500000000000e+02;  // NC7H16
  XW += x[5] * 1.4228600000000000e+02;  // NC10H22
  XW += x[6] * 1.7034000000000000e+02;  // NC12H26
  XW += x[7] * 1.1423200000000000e+02;  // IC8H18
  XW += x[8] * 3.1998000000000001e+01;  // O2
  XW += x[9] * 2.8013999999999999e+01;  // N2
  XW += x[10] * 1.8015000000000001e+01; // H2O
  XW += x[11] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 1.5429699999999997e+02 * XWinv;
  y[1] = x[1] * 1.6731600000000000e+02 * XWinv;
  y[2] = x[2] * 1.5429699999999997e+02 * XWinv;
  y[3] = x[3] * 1.8436699999999999e+02 * XWinv;
  y[4] = x[4] * 1.0020500000000000e+02 * XWinv;
  y[5] = x[5] * 1.4228600000000000e+02 * XWinv;
  y[6] = x[6] * 1.7034000000000000e+02 * XWinv;
  y[7] = x[7] * 1.1423200000000000e+02 * XWinv;
  y[8] = x[8] * 3.1998000000000001e+01 * XWinv;
  y[9] = x[9] * 2.8013999999999999e+01 * XWinv;
  y[10] = x[10] * 1.8015000000000001e+01 * XWinv;
  y[11] = x[11] * 4.4009000000000000e+01 * XWinv;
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
  XW += x[0] * 1.5429699999999997e+02;  // POSF10264
  XW += x[1] * 1.6731600000000000e+02;  // POSF10289
  XW += x[2] * 1.5429699999999997e+02;  // POSF10325
  XW += x[3] * 1.8436699999999999e+02;  // POSF11498
  XW += x[4] * 1.0020500000000000e+02;  // NC7H16
  XW += x[5] * 1.4228600000000000e+02;  // NC10H22
  XW += x[6] * 1.7034000000000000e+02;  // NC12H26
  XW += x[7] * 1.1423200000000000e+02;  // IC8H18
  XW += x[8] * 3.1998000000000001e+01;  // O2
  XW += x[9] * 2.8013999999999999e+01;  // N2
  XW += x[10] * 1.8015000000000001e+01; // H2O
  XW += x[11] * 4.4009000000000000e+01; // CO2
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
  CW += c[0] * 1.5429699999999997e+02;  // POSF10264
  CW += c[1] * 1.6731600000000000e+02;  // POSF10289
  CW += c[2] * 1.5429699999999997e+02;  // POSF10325
  CW += c[3] * 1.8436699999999999e+02;  // POSF11498
  CW += c[4] * 1.0020500000000000e+02;  // NC7H16
  CW += c[5] * 1.4228600000000000e+02;  // NC10H22
  CW += c[6] * 1.7034000000000000e+02;  // NC12H26
  CW += c[7] * 1.1423200000000000e+02;  // IC8H18
  CW += c[8] * 3.1998000000000001e+01;  // O2
  CW += c[9] * 2.8013999999999999e+01;  // N2
  CW += c[10] * 1.8015000000000001e+01; // H2O
  CW += c[11] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 1.5429699999999997e+02 * CWinv;
  y[1] = c[1] * 1.6731600000000000e+02 * CWinv;
  y[2] = c[2] * 1.5429699999999997e+02 * CWinv;
  y[3] = c[3] * 1.8436699999999999e+02 * CWinv;
  y[4] = c[4] * 1.0020500000000000e+02 * CWinv;
  y[5] = c[5] * 1.4228600000000000e+02 * CWinv;
  y[6] = c[6] * 1.7034000000000000e+02 * CWinv;
  y[7] = c[7] * 1.1423200000000000e+02 * CWinv;
  y[8] = c[8] * 3.1998000000000001e+01 * CWinv;
  y[9] = c[9] * 2.8013999999999999e+01 * CWinv;
  y[10] = c[10] * 1.8015000000000001e+01 * CWinv;
  y[11] = c[11] * 4.4009000000000000e+01 * CWinv;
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
  cvms[0] *= 5.388609382005639e+05;  // POSF10264
  cvms[1] *= 4.969317111425829e+05;  // POSF10289
  cvms[2] *= 5.388609382005639e+05;  // POSF10325
  cvms[3] *= 4.509734723759263e+05;  // POSF11498
  cvms[4] *= 8.297452839831585e+05;  // NC7H16
  cvms[5] *= 5.843486090095469e+05;  // NC10H22
  cvms[6] *= 4.881098167284983e+05;  // NC12H26
  cvms[7] *= 7.278575721473177e+05;  // IC8H18
  cvms[8] *= 2.598431970171023e+06;  // O2
  cvms[9] *= 2.967966951578939e+06;  // N2
  cvms[10] *= 4.615299815794193e+06; // H2O
  cvms[11] *= 1.889264154639560e+06; // CO2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 5.388609382005639e+05;  // POSF10264
  cpms[1] *= 4.969317111425829e+05;  // POSF10289
  cpms[2] *= 5.388609382005639e+05;  // POSF10325
  cpms[3] *= 4.509734723759263e+05;  // POSF11498
  cpms[4] *= 8.297452839831585e+05;  // NC7H16
  cpms[5] *= 5.843486090095469e+05;  // NC10H22
  cpms[6] *= 4.881098167284983e+05;  // NC12H26
  cpms[7] *= 7.278575721473177e+05;  // IC8H18
  cpms[8] *= 2.598431970171023e+06;  // O2
  cpms[9] *= 2.967966951578939e+06;  // N2
  cpms[10] *= 4.615299815794193e+06; // H2O
  cpms[11] *= 1.889264154639560e+06; // CO2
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
  sms[0] *= 5.388609382005639e+05;  // POSF10264
  sms[1] *= 4.969317111425829e+05;  // POSF10289
  sms[2] *= 5.388609382005639e+05;  // POSF10325
  sms[3] *= 4.509734723759263e+05;  // POSF11498
  sms[4] *= 8.297452839831585e+05;  // NC7H16
  sms[5] *= 5.843486090095469e+05;  // NC10H22
  sms[6] *= 4.881098167284983e+05;  // NC12H26
  sms[7] *= 7.278575721473177e+05;  // IC8H18
  sms[8] *= 2.598431970171023e+06;  // O2
  sms[9] *= 2.967966951578939e+06;  // N2
  sms[10] *= 4.615299815794193e+06; // H2O
  sms[11] *= 1.889264154639560e+06; // CO2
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

  for (int i = 0; i < 12; ++i) {
    wdot[i] = 0.0;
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
  XW += x[0] * 1.5429699999999997e+02;  // POSF10264
  XW += x[1] * 1.6731600000000000e+02;  // POSF10289
  XW += x[2] * 1.5429699999999997e+02;  // POSF10325
  XW += x[3] * 1.8436699999999999e+02;  // POSF11498
  XW += x[4] * 1.0020500000000000e+02;  // NC7H16
  XW += x[5] * 1.4228600000000000e+02;  // NC10H22
  XW += x[6] * 1.7034000000000000e+02;  // NC12H26
  XW += x[7] * 1.1423200000000000e+02;  // IC8H18
  XW += x[8] * 3.1998000000000001e+01;  // O2
  XW += x[9] * 2.8013999999999999e+01;  // N2
  XW += x[10] * 1.8015000000000001e+01; // H2O
  XW += x[11] * 4.4009000000000000e+01; // CO2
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
  kcharge[0] = 0;  // POSF10264
  kcharge[1] = 0;  // POSF10289
  kcharge[2] = 0;  // POSF10325
  kcharge[3] = 0;  // POSF11498
  kcharge[4] = 0;  // NC7H16
  kcharge[5] = 0;  // NC10H22
  kcharge[6] = 0;  // NC12H26
  kcharge[7] = 0;  // IC8H18
  kcharge[8] = 0;  // O2
  kcharge[9] = 0;  // N2
  kcharge[10] = 0; // H2O
  kcharge[11] = 0; // CO2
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

// compute an approx to the reaction Jacobian
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
aJacobian_precond(
  amrex::Real* J,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*HP*/)
{

#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  for (int i = 0; i < 169; i++) {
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
  for (int i = 0; i < 37; i++) {
    Jv[i] = 0.0;
  }
}

// the compressed sparse row (CSR) pattern of aJacobian_precond_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_precond_csr, and col_idx holds the column of each. Rows dwdot[k]/dt
// then dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_PRECOND_JAC_ENTRIES = 37;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[14] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 37};
  constexpr int ci[37] = {0,  12, 1,  12, 2,  12, 3,  12, 4,  12, 5,  12, 6,
                          12, 7,  12, 8,  12, 9,  12, 10, 12, 11, 12, 0,  1,
                          2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12};
  for (int i = 0; i < 14; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 37; ++i) {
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
  amrex::Real* J,
  const amrex::Real* /*sc*/,
  const amrex::Real /*T*/,
  const int /*consP*/)
{

#if defined(PELE_COMPILE_AJACOBIAN) || !defined(AMREX_USE_HIP)
  for (int i = 0; i < 169; i++) {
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
  for (int i = 0; i < 37; i++) {
    Jv[i] = 0.0;
  }
}

// the compressed sparse row (CSR) pattern of aJacobian_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_csr, and col_idx holds the column of each. Rows dwdot[k]/dt then
// dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_JAC_ENTRIES = 37;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[14] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 37};
  constexpr int ci[37] = {0,  12, 1,  12, 2,  12, 3,  12, 4,  12, 5,  12, 6,
                          12, 7,  12, 8,  12, 9,  12, 10, 12, 11, 12, 0,  1,
                          2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12};
  for (int i = 0; i < 14; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 37; ++i) {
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
  *LENIMC = 48;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 3060;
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
  *NLITE = 0;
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
  EPS[0] = 1.77645000E+02;
  EPS[1] = 1.78548000E+02;
  EPS[2] = 1.77645000E+02;
  EPS[3] = 1.79321000E+02;
  EPS[4] = 4.59600000E+02;
  EPS[5] = 7.04917000E+02;
  EPS[6] = 7.89980000E+02;
  EPS[7] = 4.58500000E+02;
  EPS[8] = 1.07400000E+02;
  EPS[9] = 9.75300000E+01;
  EPS[10] = 5.72400000E+02;
  EPS[11] = 2.44000000E+02;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 9.60500000E+00;
  SIG[1] = 1.01150000E+01;
  SIG[2] = 9.60500000E+00;
  SIG[3] = 1.06070000E+01;
  SIG[4] = 6.25300000E+00;
  SIG[5] = 6.67500000E+00;
  SIG[6] = 7.04700000E+00;
  SIG[7] = 6.41400000E+00;
  SIG[8] = 3.45800000E+00;
  SIG[9] = 3.62100000E+00;
  SIG[10] = 2.60500000E+00;
  SIG[11] = 3.76300000E+00;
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
  DIP[9] = 0.00000000E+00;
  DIP[10] = 1.84400000E+00;
  DIP[11] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 0.00000000E+00;
  POL[1] = 0.00000000E+00;
  POL[2] = 0.00000000E+00;
  POL[3] = 0.00000000E+00;
  POL[4] = 0.00000000E+00;
  POL[5] = 0.00000000E+00;
  POL[6] = 0.00000000E+00;
  POL[7] = 0.00000000E+00;
  POL[8] = 1.60000000E+00;
  POL[9] = 1.76000000E+00;
  POL[10] = 0.00000000E+00;
  POL[11] = 2.65000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 1.00000000E+00;
  ZROT[1] = 1.00000000E+00;
  ZROT[2] = 1.00000000E+00;
  ZROT[3] = 1.00000000E+00;
  ZROT[4] = 1.00000000E+00;
  ZROT[5] = 1.00000000E+00;
  ZROT[6] = 1.00000000E+00;
  ZROT[7] = 1.00000000E+00;
  ZROT[8] = 3.80000000E+00;
  ZROT[9] = 4.00000000E+00;
  ZROT[10] = 4.00000000E+00;
  ZROT[11] = 2.10000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 2;
  NLIN[1] = 2;
  NLIN[2] = 2;
  NLIN[3] = 2;
  NLIN[4] = 2;
  NLIN[5] = 2;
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
  COFETA[0] = -2.31029132E+01;
  COFETA[1] = 4.45105207E+00;
  COFETA[2] = -4.99712620E-01;
  COFETA[3] = 2.18970078E-02;
  COFETA[4] = -2.32244309E+01;
  COFETA[5] = 4.47327650E+00;
  COFETA[6] = -5.02578193E-01;
  COFETA[7] = 2.20208830E-02;
  COFETA[8] = -2.31029132E+01;
  COFETA[9] = 4.45105207E+00;
  COFETA[10] = -4.99712620E-01;
  COFETA[11] = 2.18970078E-02;
  COFETA[12] = -2.33188926E+01;
  COFETA[13] = 4.49135266E+00;
  COFETA[14] = -5.04890249E-01;
  COFETA[15] = 2.21199653E-02;
  COFETA[16] = -2.06107521E+01;
  COFETA[17] = 2.86807635E+00;
  COFETA[18] = -1.95140415E-01;
  COFETA[19] = 4.65221712E-03;
  COFETA[20] = -8.86048637E+00;
  COFETA[21] = -2.40660320E+00;
  COFETA[22] = 5.70307203E-01;
  COFETA[23] = -3.16364478E-02;
  COFETA[24] = -5.25395315E+00;
  COFETA[25] = -3.97818567E+00;
  COFETA[26] = 7.90546420E-01;
  COFETA[27] = -4.17383694E-02;
  COFETA[28] = -2.06393628E+01;
  COFETA[29] = 2.88856352E+00;
  COFETA[30] = -1.98217309E-01;
  COFETA[31] = 4.80205167E-03;
  COFETA[32] = -1.75192471E+01;
  COFETA[33] = 2.83544546E+00;
  COFETA[34] = -2.94814925E-01;
  COFETA[35] = 1.32204282E-02;
  COFETA[36] = -1.68857592E+01;
  COFETA[37] = 2.52787515E+00;
  COFETA[38] = -2.54282238E-01;
  COFETA[39] = 1.14399816E-02;
  COFETA[40] = -1.03862507E+01;
  COFETA[41] = -1.43983260E+00;
  COFETA[42] = 4.28570390E-01;
  COFETA[43] = -2.44042384E-02;
  COFETA[44] = -2.40686695E+01;
  COFETA[45] = 5.17216304E+00;
  COFETA[46] = -5.78292924E-01;
  COFETA[47] = 2.46811976E-02;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = -1.99455072E+01;
  COFLAM[1] = 8.47515345E+00;
  COFLAM[2] = -8.24422023E-01;
  COFLAM[3] = 2.85475422E-02;
  COFLAM[4] = -2.47331616E+01;
  COFLAM[5] = 1.04581282E+01;
  COFLAM[6] = -1.10379892E+00;
  COFLAM[7] = 4.16427293E-02;
  COFLAM[8] = -2.12906853E+01;
  COFLAM[9] = 9.03995193E+00;
  COFLAM[10] = -9.02523805E-01;
  COFLAM[11] = 3.21167950E-02;
  COFLAM[12] = -1.87239786E+01;
  COFLAM[13] = 7.97565956E+00;
  COFLAM[14] = -7.60687464E-01;
  COFLAM[15] = 2.59342747E-02;
  COFLAM[16] = -1.55438646E+01;
  COFLAM[17] = 6.23061542E+00;
  COFLAM[18] = -4.38895549E-01;
  COFLAM[19] = 7.88004904E-03;
  COFLAM[20] = -8.57250862E+00;
  COFLAM[21] = 3.00805639E+00;
  COFLAM[22] = 3.54082027E-02;
  COFLAM[23] = -1.47868937E-02;
  COFLAM[24] = -6.24977427E+00;
  COFLAM[25] = 1.97300328E+00;
  COFLAM[26] = 1.81500805E-01;
  COFLAM[27] = -2.15116207E-02;
  COFLAM[28] = -2.04244090E+01;
  COFLAM[29] = 8.34644113E+00;
  COFLAM[30] = -7.39858328E-01;
  COFLAM[31] = 2.19970392E-02;
  COFLAM[32] = 2.69565156E-01;
  COFLAM[33] = 1.93533248E+00;
  COFLAM[34] = -1.34124879E-01;
  COFLAM[35] = 5.03699817E-03;
  COFLAM[36] = 1.23482031E+01;
  COFLAM[37] = -3.26540298E+00;
  COFLAM[38] = 6.06288685E-01;
  COFLAM[39] = -3.00019038E-02;
  COFLAM[40] = 2.15037463E+01;
  COFLAM[41] = -8.14869065E+00;
  COFLAM[42] = 1.41020210E+00;
  COFLAM[43] = -7.02024675E-02;
  COFLAM[44] = -1.05962853E+01;
  COFLAM[45] = 5.55084249E+00;
  COFLAM[46] = -5.21559876E-01;
  COFLAM[47] = 1.81401194E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -2.20794694E+01;
  COFD[1] = 4.84780284E+00;
  COFD[2] = -4.13680421E-01;
  COFD[3] = 1.79096205E-02;
  COFD[4] = -2.21767107E+01;
  COFD[5] = 4.85725493E+00;
  COFD[6] = -4.14902327E-01;
  COFD[7] = 1.79627289E-02;
  COFD[8] = -2.22729845E+01;
  COFD[9] = 4.86650370E+00;
  COFD[10] = -4.16093749E-01;
  COFD[11] = 1.80143228E-02;
  COFD[12] = -2.20794694E+01;
  COFD[13] = 4.84780284E+00;
  COFD[14] = -4.13680421E-01;
  COFD[15] = 1.79096205E-02;
  COFD[16] = -2.21767107E+01;
  COFD[17] = 4.85725493E+00;
  COFD[18] = -4.14902327E-01;
  COFD[19] = 1.79627289E-02;
  COFD[20] = -2.20794694E+01;
  COFD[21] = 4.84780284E+00;
  COFD[22] = -4.13680421E-01;
  COFD[23] = 1.79096205E-02;
  COFD[24] = -2.22697289E+01;
  COFD[25] = 4.86519268E+00;
  COFD[26] = -4.15926184E-01;
  COFD[27] = 1.80071276E-02;
  COFD[28] = -2.23648543E+01;
  COFD[29] = 4.87403016E+00;
  COFD[30] = -4.17055371E-01;
  COFD[31] = 1.80555996E-02;
  COFD[32] = -2.22697289E+01;
  COFD[33] = 4.86519268E+00;
  COFD[34] = -4.15926184E-01;
  COFD[35] = 1.80071276E-02;
  COFD[36] = -2.24566887E+01;
  COFD[37] = 4.88151977E+00;
  COFD[38] = -4.18011684E-01;
  COFD[39] = 1.80966242E-02;
  COFD[40] = -2.40475317E+01;
  COFD[41] = 5.59232549E+00;
  COFD[42] = -4.87900745E-01;
  COFD[43] = 2.02296379E-02;
  COFD[44] = -2.41167911E+01;
  COFD[45] = 5.58626933E+00;
  COFD[46] = -4.86850876E-01;
  COFD[47] = 2.01734311E-02;
  COFD[48] = -2.40475317E+01;
  COFD[49] = 5.59232549E+00;
  COFD[50] = -4.87900745E-01;
  COFD[51] = 2.02296379E-02;
  COFD[52] = -2.41871725E+01;
  COFD[53] = 5.58176648E+00;
  COFD[54] = -4.86040003E-01;
  COFD[55] = 2.01290609E-02;
  COFD[56] = -2.09452698E+01;
  COFD[57] = 4.12727093E+00;
  COFD[58] = -2.43725037E-01;
  COFD[59] = 7.48905094E-03;
  COFD[60] = -2.36292383E+01;
  COFD[61] = 5.17684207E+00;
  COFD[62] = -4.12037608E-01;
  COFD[63] = 1.60533652E-02;
  COFD[64] = -2.37012007E+01;
  COFD[65] = 5.17115216E+00;
  COFD[66] = -4.11050832E-01;
  COFD[67] = 1.60009707E-02;
  COFD[68] = -2.36292383E+01;
  COFD[69] = 5.17684207E+00;
  COFD[70] = -4.12037608E-01;
  COFD[71] = 1.60533652E-02;
  COFD[72] = -2.37732652E+01;
  COFD[73] = 5.16633773E+00;
  COFD[74] = -4.10217228E-01;
  COFD[75] = 1.59567806E-02;
  COFD[76] = -1.79659904E+01;
  COFD[77] = 2.63435773E+00;
  COFD[78] = -1.93800499E-02;
  COFD[79] = -3.41466415E-03;
  COFD[80] = -1.37672547E+01;
  COFD[81] = 6.47472167E-01;
  COFD[82] = 2.69697711E-01;
  COFD[83] = -1.71064169E-02;
  COFD[84] = -2.34516416E+01;
  COFD[85] = 5.01808700E+00;
  COFD[86] = -3.85397308E-01;
  COFD[87] = 1.46616741E-02;
  COFD[88] = -2.35164796E+01;
  COFD[89] = 5.00903564E+00;
  COFD[90] = -3.83916945E-01;
  COFD[91] = 1.45852364E-02;
  COFD[92] = -2.34516416E+01;
  COFD[93] = 5.01808700E+00;
  COFD[94] = -3.85397308E-01;
  COFD[95] = 1.46616741E-02;
  COFD[96] = -2.35828999E+01;
  COFD[97] = 5.00129088E+00;
  COFD[98] = -3.82651187E-01;
  COFD[99] = 1.45199147E-02;
  COFD[100] = -1.68109751E+01;
  COFD[101] = 2.06339815E+00;
  COFD[102] = 6.42489173E-02;
  COFD[103] = -7.40608492E-03;
  COFD[104] = -1.25837471E+01;
  COFD[105] = 7.86960324E-02;
  COFD[106] = 3.50532059E-01;
  COFD[107] = -2.08510150E-02;
  COFD[108] = -1.13370100E+01;
  COFD[109] = -5.18756395E-01;
  COFD[110] = 4.35523244E-01;
  COFD[111] = -2.47973094E-02;
  COFD[112] = -2.41083919E+01;
  COFD[113] = 5.59404452E+00;
  COFD[114] = -4.88228742E-01;
  COFD[115] = 2.02480275E-02;
  COFD[116] = -2.41807645E+01;
  COFD[117] = 5.58909384E+00;
  COFD[118] = -4.87342231E-01;
  COFD[119] = 2.01997910E-02;
  COFD[120] = -2.41083919E+01;
  COFD[121] = 5.59404452E+00;
  COFD[122] = -4.88228742E-01;
  COFD[123] = 2.02480275E-02;
  COFD[124] = -2.42512233E+01;
  COFD[125] = 5.58426422E+00;
  COFD[126] = -4.86489770E-01;
  COFD[127] = 2.01536709E-02;
  COFD[128] = -2.10148597E+01;
  COFD[129] = 4.13345594E+00;
  COFD[130] = -2.44680280E-01;
  COFD[131] = 7.53632608E-03;
  COFD[132] = -1.80511446E+01;
  COFD[133] = 2.64491802E+00;
  COFD[134] = -2.09228771E-02;
  COFD[135] = -3.34140628E-03;
  COFD[136] = -1.69038880E+01;
  COFD[137] = 2.07645813E+00;
  COFD[138] = 6.23358343E-02;
  COFD[139] = -7.31460852E-03;
  COFD[140] = -2.10843301E+01;
  COFD[141] = 4.13879247E+00;
  COFD[142] = -2.45512965E-01;
  COFD[143] = 7.57774736E-03;
  COFD[144] = -1.91667323E+01;
  COFD[145] = 4.28235467E+00;
  COFD[146] = -3.45621007E-01;
  COFD[147] = 1.51753726E-02;
  COFD[148] = -1.92636446E+01;
  COFD[149] = 4.28703288E+00;
  COFD[150] = -3.46173369E-01;
  COFD[151] = 1.51970998E-02;
  COFD[152] = -1.91667323E+01;
  COFD[153] = 4.28235467E+00;
  COFD[154] = -3.45621007E-01;
  COFD[155] = 1.51753726E-02;
  COFD[156] = -1.93539280E+01;
  COFD[157] = 4.29102554E+00;
  COFD[158] = -3.46645054E-01;
  COFD[159] = 1.52156659E-02;
  COFD[160] = -2.16479113E+01;
  COFD[161] = 5.35963592E+00;
  COFD[162] = -4.72671645E-01;
  COFD[163] = 2.01681988E-02;
  COFD[164] = -2.26898879E+01;
  COFD[165] = 5.60206366E+00;
  COFD[166] = -4.91857804E-01;
  COFD[167] = 2.05062705E-02;
  COFD[168] = -2.27610238E+01;
  COFD[169] = 5.55304182E+00;
  COFD[170] = -4.80818738E-01;
  COFD[171] = 1.98419755E-02;
  COFD[172] = -2.16886434E+01;
  COFD[173] = 5.35730564E+00;
  COFD[174] = -4.72417310E-01;
  COFD[175] = 2.01590566E-02;
  COFD[176] = -1.58284122E+01;
  COFD[177] = 3.60117328E+00;
  COFD[178] = -2.58160015E-01;
  COFD[179] = 1.14189167E-02;
  COFD[180] = -1.87705690E+01;
  COFD[181] = 4.14603934E+00;
  COFD[182] = -3.28227078E-01;
  COFD[183] = 1.44320132E-02;
  COFD[184] = -1.88716135E+01;
  COFD[185] = 4.15319670E+00;
  COFD[186] = -3.29128402E-01;
  COFD[187] = 1.44698869E-02;
  COFD[188] = -1.87705690E+01;
  COFD[189] = 4.14603934E+00;
  COFD[190] = -3.28227078E-01;
  COFD[191] = 1.44320132E-02;
  COFD[192] = -1.89651698E+01;
  COFD[193] = 4.15929847E+00;
  COFD[194] = -3.29897244E-01;
  COFD[195] = 1.45022170E-02;
  COFD[196] = -2.12455599E+01;
  COFD[197] = 5.22527624E+00;
  COFD[198] = -4.56625651E-01;
  COFD[199] = 1.95260789E-02;
  COFD[200] = -2.22722508E+01;
  COFD[201] = 5.46630880E+00;
  COFD[202] = -4.75831592E-01;
  COFD[203] = 1.98687162E-02;
  COFD[204] = -2.27798603E+01;
  COFD[205] = 5.60815955E+00;
  COFD[206] = -4.92151597E-01;
  COFD[207] = 2.05001576E-02;
  COFD[208] = -2.12830838E+01;
  COFD[209] = 5.22242828E+00;
  COFD[210] = -4.56298864E-01;
  COFD[211] = 1.95136571E-02;
  COFD[212] = -1.54340557E+01;
  COFD[213] = 3.44231968E+00;
  COFD[214] = -2.37045344E-01;
  COFD[215] = 1.04820534E-02;
  COFD[216] = -1.52239669E+01;
  COFD[217] = 3.36266996E+00;
  COFD[218] = -2.27287676E-01;
  COFD[219] = 1.00851099E-02;
  COFD[220] = -2.25517471E+01;
  COFD[221] = 5.37227462E+00;
  COFD[222] = -4.47999757E-01;
  COFD[223] = 1.80381664E-02;
  COFD[224] = -2.26331523E+01;
  COFD[225] = 5.36827646E+00;
  COFD[226] = -4.47225704E-01;
  COFD[227] = 1.79941936E-02;
  COFD[228] = -2.25517471E+01;
  COFD[229] = 5.37227462E+00;
  COFD[230] = -4.47999757E-01;
  COFD[231] = 1.80381664E-02;
  COFD[232] = -2.27096994E+01;
  COFD[233] = 5.36486220E+00;
  COFD[234] = -4.46565053E-01;
  COFD[235] = 1.79566724E-02;
  COFD[236] = -1.79479618E+01;
  COFD[237] = 3.30727987E+00;
  COFD[238] = -1.19890535E-01;
  COFD[239] = 1.43335770E-03;
  COFD[240] = -1.42496583E+01;
  COFD[241] = 1.53483711E+00;
  COFD[242] = 1.41615752E-01;
  COFD[243] = -1.10967142E-02;
  COFD[244] = -1.32770611E+01;
  COFD[245] = 1.05000263E+00;
  COFD[246] = 2.12116364E-01;
  COFD[247] = -1.44292319E-02;
  COFD[248] = -1.80132348E+01;
  COFD[249] = 3.31675275E+00;
  COFD[250] = -1.21323153E-01;
  COFD[251] = 1.50357214E-03;
  COFD[252] = -2.12461166E+01;
  COFD[253] = 5.60527508E+00;
  COFD[254] = -4.92206046E-01;
  COFD[255] = 2.05189436E-02;
  COFD[256] = -2.08806383E+01;
  COFD[257] = 5.46941770E+00;
  COFD[258] = -4.76092871E-01;
  COFD[259] = 1.98741919E-02;
  COFD[260] = -1.13650456E+01;
  COFD[261] = 6.94804364E-01;
  COFD[262] = 2.74988998E-01;
  COFD[263] = -1.75082433E-02;
  COFD[264] = -2.19556802E+01;
  COFD[265] = 5.18468352E+00;
  COFD[266] = -4.51940401E-01;
  COFD[267] = 1.93466745E-02;
  COFD[268] = -2.20575419E+01;
  COFD[269] = 5.19092149E+00;
  COFD[270] = -4.52664228E-01;
  COFD[271] = 1.93745722E-02;
  COFD[272] = -2.19556802E+01;
  COFD[273] = 5.18468352E+00;
  COFD[274] = -4.51940401E-01;
  COFD[275] = 1.93466745E-02;
  COFD[276] = -2.21524395E+01;
  COFD[277] = 5.19620479E+00;
  COFD[278] = -4.53276194E-01;
  COFD[279] = 1.93981076E-02;
  COFD[280] = -2.23631305E+01;
  COFD[281] = 5.28377023E+00;
  COFD[282] = -4.31396867E-01;
  COFD[283] = 1.71095124E-02;
  COFD[284] = -2.12868756E+01;
  COFD[285] = 4.59321958E+00;
  COFD[286] = -3.16877596E-01;
  COFD[287] = 1.11533671E-02;
  COFD[288] = -2.08163986E+01;
  COFD[289] = 4.30753401E+00;
  COFD[290] = -2.72164872E-01;
  COFD[291] = 8.91274937E-03;
  COFD[292] = -2.24144777E+01;
  COFD[293] = 5.28486974E+00;
  COFD[294] = -4.31645118E-01;
  COFD[295] = 1.71244837E-02;
  COFD[296] = -1.85902454E+01;
  COFD[297] = 4.54483440E+00;
  COFD[298] = -3.75437354E-01;
  COFD[299] = 1.62919127E-02;
  COFD[300] = -1.84212623E+01;
  COFD[301] = 4.49664694E+00;
  COFD[302] = -3.71321008E-01;
  COFD[303] = 1.62053383E-02;
  COFD[304] = -1.99078785E+01;
  COFD[305] = 4.65052112E+00;
  COFD[306] = -3.26054854E-01;
  COFD[307] = 1.16208112E-02;
  COFD[308] = -2.14279768E+01;
  COFD[309] = 5.44136466E+00;
  COFD[310] = -4.77961234E-01;
  COFD[311] = 2.01837835E-02;
}

// List of specs with small weight, dim NLITE
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKTDIF(int* /*KTDIF*/)
{
}

// Poly fits for thermal diff ratios, dim NO*NLITE*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFTD(amrex::Real* /*COFTD*/)
{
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

  // species 0: POSF10264
  Tci[0] = 1.316 * EPS[0];
  ai[0] = (5.55 * avogadro * avogadro * EPS[0] * boltzmann * 1e-24 * SIG[0] *
           SIG[0] * SIG[0]) /
          (wt[0] * wt[0]);
  bi[0] = 0.855 * avogadro * 1e-24 * SIG[0] * SIG[0] * SIG[0] / (wt[0]);
  acentric_i[0] = 0.0;

  // species 1: POSF10289
  Tci[1] = 1.316 * EPS[1];
  ai[1] = (5.55 * avogadro * avogadro * EPS[1] * boltzmann * 1e-24 * SIG[1] *
           SIG[1] * SIG[1]) /
          (wt[1] * wt[1]);
  bi[1] = 0.855 * avogadro * 1e-24 * SIG[1] * SIG[1] * SIG[1] / (wt[1]);
  acentric_i[1] = 0.0;

  // species 2: POSF10325
  Tci[2] = 1.316 * EPS[2];
  ai[2] = (5.55 * avogadro * avogadro * EPS[2] * boltzmann * 1e-24 * SIG[2] *
           SIG[2] * SIG[2]) /
          (wt[2] * wt[2]);
  bi[2] = 0.855 * avogadro * 1e-24 * SIG[2] * SIG[2] * SIG[2] / (wt[2]);
  acentric_i[2] = 0.0;

  // species 3: POSF11498
  Tci[3] = 1.316 * EPS[3];
  ai[3] = (5.55 * avogadro * avogadro * EPS[3] * boltzmann * 1e-24 * SIG[3] *
           SIG[3] * SIG[3]) /
          (wt[3] * wt[3]);
  bi[3] = 0.855 * avogadro * 1e-24 * SIG[3] * SIG[3] * SIG[3] / (wt[3]);
  acentric_i[3] = 0.0;

  // species 4: NC7H16
  Tci[4] = 1.316 * EPS[4];
  ai[4] = (5.55 * avogadro * avogadro * EPS[4] * boltzmann * 1e-24 * SIG[4] *
           SIG[4] * SIG[4]) /
          (wt[4] * wt[4]);
  bi[4] = 0.855 * avogadro * 1e-24 * SIG[4] * SIG[4] * SIG[4] / (wt[4]);
  acentric_i[4] = 0.0;

  // species 5: NC10H22
  Tci[5] = 1.316 * EPS[5];
  ai[5] = (5.55 * avogadro * avogadro * EPS[5] * boltzmann * 1e-24 * SIG[5] *
           SIG[5] * SIG[5]) /
          (wt[5] * wt[5]);
  bi[5] = 0.855 * avogadro * 1e-24 * SIG[5] * SIG[5] * SIG[5] / (wt[5]);
  acentric_i[5] = 0.0;

  // species 6: NC12H26
  Tci[6] = 1.316 * EPS[6];
  ai[6] = (5.55 * avogadro * avogadro * EPS[6] * boltzmann * 1e-24 * SIG[6] *
           SIG[6] * SIG[6]) /
          (wt[6] * wt[6]);
  bi[6] = 0.855 * avogadro * 1e-24 * SIG[6] * SIG[6] * SIG[6] / (wt[6]);
  acentric_i[6] = 0.0;

  // species 7: IC8H18
  Tci[7] = 1.316 * EPS[7];
  ai[7] = (5.55 * avogadro * avogadro * EPS[7] * boltzmann * 1e-24 * SIG[7] *
           SIG[7] * SIG[7]) /
          (wt[7] * wt[7]);
  bi[7] = 0.855 * avogadro * 1e-24 * SIG[7] * SIG[7] * SIG[7] / (wt[7]);
  acentric_i[7] = 0.0;

  // species 8: O2
  // Imported from NIST
  Tci[8] = 154.581000;
  ai[8] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[8] * Tci[8] / (wt[8] * wt[8] * 50.430466);
  bi[8] = 0.08664 * Rcst * Tci[8] / (wt[8] * 50.430466);
  acentric_i[8] = 0.022200;

  // species 9: N2
  // Imported from NIST
  Tci[9] = 126.192000;
  ai[9] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[9] * Tci[9] / (wt[9] * wt[9] * 33.958000);
  bi[9] = 0.08664 * Rcst * Tci[9] / (wt[9] * 33.958000);
  acentric_i[9] = 0.037200;

  // species 10: H2O
  // Imported from NIST
  Tci[10] = 647.096000;
  ai[10] = 1e6 * 0.42748 * Rcst * Rcst * Tci[10] * Tci[10] /
           (wt[10] * wt[10] * 220.640000);
  bi[10] = 0.08664 * Rcst * Tci[10] / (wt[10] * 220.640000);
  acentric_i[10] = 0.344300;

  // species 11: CO2
  // Imported from NIST
  Tci[11] = 304.120000;
  ai[11] = 1e6 * 0.42748 * Rcst * Rcst * Tci[11] * Tci[11] /
           (wt[11] * wt[11] * 73.740000);
  bi[11] = 0.08664 * Rcst * Tci[11] / (wt[11] * 73.740000);
  acentric_i[11] = 0.225000;
}

// compute the critical parameter quantities for each species for SRK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS_SRK(
  amrex::Real* sqrtOneOverTc,
  amrex::Real* sqrtAsti,
  amrex::Real* Bi,
  amrex::Real* Fomega)
{

  // species 0: POSF10264
  // Computed from Lennard-Jones
  sqrtOneOverTc[0] = 6.5402682478301e-02;
  sqrtAsti[0] = 4.2865154585193e+04;
  Bi[0] = 2.9570027693584e+00;
  Fomega[0] = 4.8508000000000e-01;

  // species 1: POSF10289
  // Computed from Lennard-Jones
  sqrtOneOverTc[1] = 6.5237086998630e-02;
  sqrtAsti[1] = 4.2828038124846e+04;
  Bi[1] = 3.1847642808904e+00;
  Fomega[1] = 4.8508000000000e-01;

  // species 2: POSF10325
  // Computed from Lennard-Jones
  sqrtOneOverTc[2] = 6.5402682478301e-02;
  sqrtAsti[2] = 4.2865154585193e+04;
  Bi[2] = 2.9570027693584e+00;
  Fomega[2] = 4.8508000000000e-01;

  // species 3: POSF11498
  // Computed from Lennard-Jones
  sqrtOneOverTc[3] = 6.5096326209175e-02;
  sqrtAsti[3] = 4.1827371033283e+04;
  Bi[3] = 3.3328181938405e+00;
  Fomega[3] = 4.8508000000000e-01;

  // species 4: NC7H16
  // Computed from Lennard-Jones
  sqrtOneOverTc[4] = 4.0661373572610e-02;
  sqrtAsti[4] = 5.5766397379575e+04;
  Bi[4] = 1.2562989577857e+00;
  Fomega[4] = 4.8508000000000e-01;

  // species 5: NC10H22
  // Computed from Lennard-Jones
  sqrtOneOverTc[5] = 3.2832432738125e-02;
  sqrtAsti[5] = 5.3644234851217e+04;
  Bi[5] = 1.0762390490260e+00;
  Fomega[5] = 4.8508000000000e-01;

  // species 6: NC12H26
  // Computed from Lennard-Jones
  sqrtOneOverTc[6] = 3.1014444518975e-02;
  sqrtAsti[6] = 5.1456132490395e+04;
  Bi[6] = 1.0578236621500e+00;
  Fomega[6] = 4.8508000000000e-01;

  // species 7: IC8H18
  // Computed from Lennard-Jones
  sqrtOneOverTc[7] = 4.0710120264334e-02;
  sqrtAsti[7] = 5.0759186273762e+04;
  Bi[7] = 1.1893678422487e+00;
  Fomega[7] = 4.8508000000000e-01;

  // species 8: O2
  // Imported from NIST
  sqrtOneOverTc[8] = 8.0430717653241e-02;
  sqrtAsti[8] = 3.6981006484573e+04;
  Bi[8] = 6.9006941683238e-01;
  Fomega[8] = 5.1945301904908e-01;

  // species 9: N2
  // Imported from NIST
  sqrtOneOverTc[9] = 8.9019282240563e-02;
  sqrtAsti[9] = 4.2022083887070e+04;
  Bi[9] = 9.5558005529504e-01;
  Fomega[9] = 5.4259343186608e-01;

  // species 10: H2O
  // Imported from NIST
  sqrtOneOverTc[10] = 3.9311140369715e-02;
  sqrtAsti[10] = 1.3145716516138e+05;
  Bi[10] = 1.1727425465638e+00;
  Fomega[10] = 1.0013577274636e+00;

  // species 11: CO2
  // Imported from NIST
  sqrtOneOverTc[11] = 5.7342616962522e-02;
  sqrtAsti[11] = 4.3746554457255e+04;
  Bi[11] = 6.7507625063210e-01;
  Fomega[11] = 8.2653709187500e-01;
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
