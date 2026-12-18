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
1  C
2  O
*/

// Species
#define H2_ID 0
#define CO_ID 1
#define CO2_ID 2

#define NUM_GAS_ELEMENTS 3  // Elements in the homogeneous phase
#define NUM_GAS_SPECIES 3   // Species in the homogeneous phase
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
  mm = 3;
  kk = 3;
  ii = 0;
  nfit = -1; // Why do you need this anyway ?
}

// save atomic weights into array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
atomicWeight(amrex::Real* awt)
{
  awt[0] = 1.008000;  // H
  awt[1] = 12.011000; // C
  awt[2] = 15.999000; // O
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
  for (int id = 0; id < kd * 3; ++id) {
    ncf[id] = 0;
  }

  // H2
  ncf[0 * kd + 0] = 2; // H

  // CO
  ncf[1 * kd + 1] = 1; // C
  ncf[1 * kd + 2] = 1; // O

  // CO2
  ncf[2 * kd + 1] = 1; // C
  ncf[2 * kd + 2] = 2; // O
}

//  inverse molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_imw[3] = {
  4.9603174603174605e-01, // H2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
};
#endif
const amrex::Real h_global_imw[3] = {
  4.9603174603174605e-01, // H2
  3.5701535166012141e-02, // CO
  2.2722624917630486e-02, // CO2
};

//  molecular weights
#ifdef AMREX_USE_GPU
AMREX_GPU_CONSTANT const amrex::Real global_mw[3] = {
  2.0160000000000000e+00, // H2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
};
#endif
const amrex::Real h_global_mw[3] = {
  2.0160000000000000e+00, // H2
  2.8009999999999998e+01, // CO
  4.4009000000000000e+01, // CO2
};

//  inverse molecular weights
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
get_imw(amrex::Real* imw_new)
{
  imw_new[0] = 4.9603174603174605e-01; // H2
  imw_new[1] = 3.5701535166012141e-02; // CO
  imw_new[2] = 2.2722624917630486e-02; // CO2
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
  mw_new[1] = 2.8009999999999998e+01; // CO
  mw_new[2] = 4.4009000000000000e+01; // CO2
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
  const amrex::Real invT = 1.0 / T;
  const amrex::Real invT2 = invT * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+3.298124310000000e+00 - Shift) +
      T * (8.249441740000000e-04 +
           T * (-8.143015290000000e-07 +
                T * (-9.475434330000001e-11 + T * (4.134872240000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      +(+2.991423370000000e+00 - Shift) +
      T * (7.000644110000000e-04 +
           T * (-5.633828690000000e-08 +
                T * (-9.231578180000001e-12 + T * (1.582751790000000e-15))));
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    species[1] =
      +1.489045326000000e+04 * invT2 - 2.922285939000000e+02 * invT +
      (+5.724527170000000e+00 - Shift) +
      T * (-8.176235029999999e-03 +
           T * (1.456903469000000e-05 +
                T * (-1.087746302000000e-08 + T * (3.027941827000000e-12))));
    // species 2: CO2
    species[2] =
      +4.943650540000000e+04 * invT2 - 6.264116010000000e+02 * invT +
      (+5.301725240000000e+00 - Shift) +
      T * (2.503813816000000e-03 +
           T * (-2.127308728000000e-07 +
                T * (-7.689988780000000e-10 + T * (2.849677801000000e-13))));
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    species[1] =
      +4.619197250000000e+05 * invT2 - 1.944704863000000e+03 * invT +
      (+5.916714180000000e+00 - Shift) +
      T * (-5.664282830000000e-04 +
           T * (1.398814540000000e-07 +
                T * (-1.787680361000000e-11 + T * (9.620935570000000e-16))));
    // species 2: CO2
    species[2] =
      +1.176962419000000e+05 * invT2 - 1.788791477000000e+03 * invT +
      (+8.291523189999999e+00 - Shift) +
      T * (-9.223156780000000e-05 +
           T * (4.863676880000000e-09 +
                T * (-1.891053312000000e-12 + T * (6.330036590000000e-16))));
  } else {
    // species 1: CO
    species[1] =
      +8.868662960000000e+08 * invT2 - 7.500377840000000e+05 * invT +
      (+2.495474979000000e+02 - Shift) +
      T * (-3.956351100000000e-02 +
           T * (3.297772080000000e-06 +
                T * (-1.318409933000000e-10 + T * (1.998937948000000e-15))));
    // species 2: CO2
    species[2] =
      -1.544423287000000e+09 * invT2 + 1.016847056000000e+06 * invT +
      (-2.561405230000000e+02 - Shift) +
      T * (3.369401080000000e-02 +
           T * (-2.181184337000000e-06 +
                T * (6.991420839999999e-11 + T * (-8.842351500000000e-16))));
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
  const amrex::Real invT2 = invT * invT;
  const amrex::Real logT = log(T);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      -1.012520870000000e+03 * invT + (+6.592218400000000e+00 - Shift) -
      3.298124310000000e+00 * logT +
      T * (-4.124720870000000e-04 +
           T * (1.357169215000000e-07 +
                T * (7.896195275000000e-12 + T * (-2.067436120000000e-14))));
  } else {
    // species 0: H2
    species[0] =
      -8.350339970000000e+02 * invT + (+4.346533540000000e+00 - Shift) -
      2.991423370000000e+00 * logT +
      T * (-3.500322055000000e-04 +
           T * (9.389714483333333e-09 +
                T * (7.692981816666667e-13 + T * (-7.913758950000000e-17))));
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    species[1] =
      -7.445226630000000e+03 * invT2 - 1.332354737390000e+04 * invT -
      2.922285939000000e+02 * logT * invT - 5.724527170000000e+00 * logT +
      (+1.358376852000000e+01 - Shift) +
      T * (4.088117515000000e-03 +
           T * (-2.428172448333333e-06 +
                T * (9.064552516666667e-10 + T * (-1.513970913500000e-13))));
    // species 2: CO2
    species[2] =
      -2.471825270000000e+04 * invT2 - 4.590839620100000e+04 * invT -
      6.264116010000000e+02 * logT * invT - 5.301725240000000e+00 * logT +
      (+1.235000468000000e+01 - Shift) +
      T * (-1.251906908000000e-03 +
           T * (3.545514546666667e-08 +
                T * (6.408323983333334e-11 + T * (-1.424838900500000e-14))));
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    species[1] =
      -2.309598625000000e+05 * invT2 - 4.410965947000001e+03 * invT -
      1.944704863000000e+03 * logT * invT - 5.916714180000000e+00 * logT +
      (+1.979084526000000e+01 - Shift) +
      T * (2.832141415000000e-04 +
           T * (-2.331357566666667e-08 +
                T * (1.489733634166667e-12 + T * (-4.810467785000000e-17))));
    // species 2: CO2
    species[2] =
      -5.884812095000000e+04 * invT2 - 4.087229737700000e+04 * invT -
      1.788791477000000e+03 * logT * invT - 8.291523189999999e+00 * logT +
      (+3.481821600000000e+01 - Shift) +
      T * (4.611578390000000e-05 +
           T * (-8.106128133333333e-10 +
                T * (1.575877760000000e-13 + T * (-3.165018295000000e-17))));
  } else {
    // species 1: CO
    species[1] =
      -4.434331480000000e+08 * invT2 + 4.951383346000000e+06 * invT -
      7.500377840000000e+05 * logT * invT - 2.495474979000000e+02 * logT +
      (+2.310252283900000e+03 - Shift) +
      T * (1.978175550000000e-02 +
           T * (-5.496286800000000e-07 +
                T * (1.098674944166667e-11 + T * (-9.994689739999999e-17))));
    // species 2: CO2
    species[2] =
      +7.722116435000000e+08 * invT2 - 7.026367454000000e+06 * invT +
      1.016847056000000e+06 * logT * invT + 2.561405230000000e+02 * logT +
      (-2.510318016000000e+03 - Shift) +
      T * (-1.684700540000000e-02 +
           T * (3.635307228333333e-07 +
                T * (-5.826184033333333e-12 + T * (4.421175750000000e-17))));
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
  const amrex::Real invT2 = invT * invT;
  const amrex::Real logT = log(T);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +(+3.298124310000000e+00 - Shift) - 1.012520870000000e+03 * invT +
      T * (4.124720870000000e-04 +
           T * (-2.714338430000000e-07 +
                T * (-2.368858582500000e-11 + T * (8.269744480000000e-14))));
  } else {
    // species 0: H2
    species[0] =
      +(+2.991423370000000e+00 - Shift) - 8.350339970000000e+02 * invT +
      T * (3.500322055000000e-04 +
           T * (-1.877942896666667e-08 +
                T * (-2.307894545000000e-12 + T * (3.165503580000000e-16))));
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    species[1] =
      -1.489045326000000e+04 * invT2 - 2.922285939000000e+02 * logT * invT +
      (+5.724527170000000e+00 - Shift) - 1.303131878000000e+04 * invT +
      T * (-4.088117515000000e-03 +
           T * (4.856344896666666e-06 +
                T * (-2.719365755000000e-09 + T * (6.055883654000000e-13))));
    // species 2: CO2
    species[2] =
      -4.943650540000000e+04 * invT2 - 6.264116010000000e+02 * logT * invT +
      (+5.301725240000000e+00 - Shift) - 4.528198460000000e+04 * invT +
      T * (1.251906908000000e-03 +
           T * (-7.091029093333333e-08 +
                T * (-1.922497195000000e-10 + T * (5.699355602000001e-14))));
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    species[1] =
      -4.619197250000000e+05 * invT2 - 1.944704863000000e+03 * logT * invT +
      (+5.916714180000000e+00 - Shift) - 2.466261084000000e+03 * invT +
      T * (-2.832141415000000e-04 +
           T * (4.662715133333334e-08 +
                T * (-4.469200902500000e-12 + T * (1.924187114000000e-16))));
    // species 2: CO2
    species[2] =
      -1.176962419000000e+05 * invT2 - 1.788791477000000e+03 * logT * invT +
      (+8.291523189999999e+00 - Shift) - 3.908350590000000e+04 * invT +
      T * (-4.611578390000000e-05 +
           T * (1.621225626666667e-09 +
                T * (-4.727633280000000e-13 + T * (1.266007318000000e-16))));
  } else {
    // species 1: CO
    species[1] =
      -8.868662960000000e+08 * invT2 - 7.500377840000000e+05 * logT * invT +
      (+2.495474979000000e+02 - Shift) + 5.701421130000000e+06 * invT +
      T * (-1.978175550000000e-02 +
           T * (1.099257360000000e-06 +
                T * (-3.296024832500000e-11 + T * (3.997875896000000e-16))));
    // species 2: CO2
    species[2] =
      +1.544423287000000e+09 * invT2 + 1.016847056000000e+06 * logT * invT +
      (-2.561405230000000e+02 - Shift) - 8.043214510000000e+06 * invT +
      T * (1.684700540000000e-02 +
           T * (-7.270614456666666e-07 +
                T * (1.747855210000000e-11 + T * (-1.768470300000000e-16))));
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
  const amrex::Real invT = 1.0 / T;
  const amrex::Real invT2 = invT * invT;
  const amrex::Real logT = log(T);

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +3.298124310000000e+00 * logT - 3.294094090000000e+00 +
      T * (8.249441740000000e-04 +
           T * (-4.071507645000000e-07 +
                T * (-3.158478110000000e-11 + T * (1.033718060000000e-13))));
  } else {
    // species 0: H2
    species[0] =
      +2.991423370000000e+00 * logT - 1.355110170000000e+00 +
      T * (7.000644110000000e-04 +
           T * (-2.816914345000000e-08 +
                T * (-3.077192726666667e-12 + T * (3.956879475000000e-16))));
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    species[1] =
      -7.445226630000000e+03 * invT2 + 2.922285939000000e+02 * invT +
      5.724527170000000e+00 * logT - 7.859241350000000e+00 +
      T * (-8.176235029999999e-03 +
           T * (7.284517345000000e-06 +
                T * (-3.625821006666667e-09 + T * (7.569854567500000e-13))));
    // species 2: CO2
    species[2] =
      -2.471825270000000e+04 * invT2 + 6.264116010000000e+02 * invT +
      5.301725240000000e+00 * logT - 7.048279440000000e+00 +
      T * (2.503813816000000e-03 +
           T * (-1.063654364000000e-07 +
                T * (-2.563329593333334e-10 + T * (7.124194502500000e-14))));
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    species[1] =
      -2.309598625000000e+05 * invT2 + 1.944704863000000e+03 * invT +
      5.916714180000000e+00 * logT - 1.387413108000000e+01 +
      T * (-5.664282830000000e-04 +
           T * (6.994072700000001e-08 +
                T * (-5.958934536666667e-12 + T * (2.405233892500000e-16))));
    // species 2: CO2
    species[2] =
      -5.884812095000000e+04 * invT2 + 1.788791477000000e+03 * invT +
      8.291523189999999e+00 * logT - 2.652669281000000e+01 +
      T * (-9.223156780000000e-05 +
           T * (2.431838440000000e-09 +
                T * (-6.303511040000000e-13 + T * (1.582509147500000e-16))));
  } else {
    // species 1: CO
    species[1] =
      -4.434331480000000e+08 * invT2 + 7.500377840000000e+05 * invT +
      2.495474979000000e+02 * logT - 2.060704786000000e+03 +
      T * (-3.956351100000000e-02 +
           T * (1.648886040000000e-06 +
                T * (-4.394699776666667e-11 + T * (4.997344870000000e-16))));
    // species 2: CO2
    species[2] =
      +7.722116435000000e+08 * invT2 - 1.016847056000000e+06 * invT -
      2.561405230000000e+02 * logT + 2.254177493000000e+03 +
      T * (3.369401080000000e-02 +
           T * (-1.090592168500000e-06 +
                T * (2.330473613333333e-11 + T * (-2.210587875000000e-16))));
  }
}

// compute d(Cp/R)/dT and d(Cv/R)/dT at the given temperature
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
dcvpRdT(amrex::Real* species, const amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;
  const amrex::Real invT2 = invT * invT;
  const amrex::Real invT3 = invT * invT * invT;

  // species with midpoint at T=1000 kelvin
  if (T < 1000) {
    // species 0: H2
    species[0] =
      +8.249441740000000e-04 +
      T * (-1.628603058000000e-06 +
           T * (-2.842630299000000e-10 + T * (1.653948896000000e-12)));
  } else {
    // species 0: H2
    species[0] =
      +7.000644110000000e-04 +
      T * (-1.126765738000000e-07 +
           T * (-2.769473454000000e-11 + T * (6.331007160000000e-15)));
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    species[1] =
      -2.978090652000000e+04 * invT3 + 2.922285939000000e+02 * invT2 -
      8.176235029999999e-03 +
      T * (2.913806938000000e-05 +
           T * (-3.263238906000000e-08 + T * (1.211176730800000e-11)));
    // species 2: CO2
    species[2] =
      -9.887301080000000e+04 * invT3 + 6.264116010000000e+02 * invT2 +
      2.503813816000000e-03 +
      T * (-4.254617456000000e-07 +
           T * (-2.306996634000000e-09 + T * (1.139871120400000e-12)));
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    species[1] =
      -9.238394500000000e+05 * invT3 + 1.944704863000000e+03 * invT2 -
      5.664282830000000e-04 +
      T * (2.797629080000000e-07 +
           T * (-5.363041083000000e-11 + T * (3.848374228000000e-15)));
    // species 2: CO2
    species[2] =
      -2.353924838000000e+05 * invT3 + 1.788791477000000e+03 * invT2 -
      9.223156780000000e-05 +
      T * (9.727353759999999e-09 +
           T * (-5.673159936000000e-12 + T * (2.532014636000000e-15)));
  } else {
    // species 1: CO
    species[1] =
      -1.773732592000000e+09 * invT3 + 7.500377840000000e+05 * invT2 -
      3.956351100000000e-02 +
      T * (6.595544160000000e-06 +
           T * (-3.955229799000000e-10 + T * (7.995751791999999e-15)));
    // species 2: CO2
    species[2] =
      +3.088846574000000e+09 * invT3 - 1.016847056000000e+06 * invT2 +
      3.369401080000000e-02 +
      T * (-4.362368674000000e-06 +
           T * (2.097426252000000e-10 + T * (-3.536940600000000e-15)));
  }
}

// Returns the mean specific heat at CP (Eq. 33)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPBL(const amrex::Real T, const amrex::Real x[], amrex::Real& cpbl)
{
  amrex::Real result = 0;
  amrex::Real cpor[3]; //  temporary storage
  cp_R(cpor, T);

  // perform dot product
  for (int id = 0; id < 3; ++id) {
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
  const amrex::Real invT = 1.0 / T;
  const amrex::Real invT2 = invT * invT;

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
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.991423370000000e+00 - Shift) +
       T * (7.000644110000000e-04 +
            T * (-5.633828690000000e-08 +
                 T * (-9.231578180000001e-12 + T * (1.582751790000000e-15))))) *
      0.4960317460317460;
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    result +=
      y[1] *
      (+1.489045326000000e+04 * invT2 - 2.922285939000000e+02 * invT +
       (+5.724527170000000e+00 - Shift) +
       T * (-8.176235029999999e-03 +
            T * (1.456903469000000e-05 +
                 T * (-1.087746302000000e-08 + T * (3.027941827000000e-12))))) *
      0.0357015351660121;
    // species 2: CO2
    result +=
      y[2] *
      (+4.943650540000000e+04 * invT2 - 6.264116010000000e+02 * invT +
       (+5.301725240000000e+00 - Shift) +
       T * (2.503813816000000e-03 +
            T * (-2.127308728000000e-07 +
                 T * (-7.689988780000000e-10 + T * (2.849677801000000e-13))))) *
      0.0227226249176305;
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    result +=
      y[1] *
      (+4.619197250000000e+05 * invT2 - 1.944704863000000e+03 * invT +
       (+5.916714180000000e+00 - Shift) +
       T * (-5.664282830000000e-04 +
            T * (1.398814540000000e-07 +
                 T * (-1.787680361000000e-11 + T * (9.620935570000000e-16))))) *
      0.0357015351660121;
    // species 2: CO2
    result +=
      y[2] *
      (+1.176962419000000e+05 * invT2 - 1.788791477000000e+03 * invT +
       (+8.291523189999999e+00 - Shift) +
       T * (-9.223156780000000e-05 +
            T * (4.863676880000000e-09 +
                 T * (-1.891053312000000e-12 + T * (6.330036590000000e-16))))) *
      0.0227226249176305;
  } else {
    // species 1: CO
    result +=
      y[1] *
      (+8.868662960000000e+08 * invT2 - 7.500377840000000e+05 * invT +
       (+2.495474979000000e+02 - Shift) +
       T * (-3.956351100000000e-02 +
            T * (3.297772080000000e-06 +
                 T * (-1.318409933000000e-10 + T * (1.998937948000000e-15))))) *
      0.0357015351660121;
    // species 2: CO2
    result +=
      y[2] *
      (-1.544423287000000e+09 * invT2 + 1.016847056000000e+06 * invT +
       (-2.561405230000000e+02 - Shift) +
       T * (3.369401080000000e-02 +
            T * (-2.181184337000000e-06 +
                 T * (6.991420839999999e-11 + T * (-8.842351500000000e-16))))) *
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
  amrex::Real cvor[3]; //  temporary storage
  cv_R(cvor, T);

  // perform dot product
  for (int id = 0; id < 3; ++id) {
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
  amrex::Real hml[3];                        //  temporary storage
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesEnthalpy(hml, T);

  // perform dot product
  for (int id = 0; id < 3; ++id) {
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
  const amrex::Real invT2 = invT * invT;
  const amrex::Real logT = log(T);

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
  } else {
    // species 0: H2
    result +=
      y[0] *
      (+(+2.991423370000000e+00 - Shift) - 8.350339970000000e+02 * invT +
       T * (3.500322055000000e-04 +
            T * (-1.877942896666667e-08 +
                 T * (-2.307894545000000e-12 + T * (3.165503580000000e-16))))) *
      0.4960317460317460;
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    result +=
      y[1] *
      (-1.489045326000000e+04 * invT2 - 2.922285939000000e+02 * logT * invT +
       (+5.724527170000000e+00 - Shift) - 1.303131878000000e+04 * invT +
       T * (-4.088117515000000e-03 +
            T * (4.856344896666666e-06 +
                 T * (-2.719365755000000e-09 + T * (6.055883654000000e-13))))) *
      0.0357015351660121;
    // species 2: CO2
    result +=
      y[2] *
      (-4.943650540000000e+04 * invT2 - 6.264116010000000e+02 * logT * invT +
       (+5.301725240000000e+00 - Shift) - 4.528198460000000e+04 * invT +
       T * (1.251906908000000e-03 +
            T * (-7.091029093333333e-08 +
                 T * (-1.922497195000000e-10 + T * (5.699355602000001e-14))))) *
      0.0227226249176305;
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    result +=
      y[1] *
      (-4.619197250000000e+05 * invT2 - 1.944704863000000e+03 * logT * invT +
       (+5.916714180000000e+00 - Shift) - 2.466261084000000e+03 * invT +
       T * (-2.832141415000000e-04 +
            T * (4.662715133333334e-08 +
                 T * (-4.469200902500000e-12 + T * (1.924187114000000e-16))))) *
      0.0357015351660121;
    // species 2: CO2
    result +=
      y[2] *
      (-1.176962419000000e+05 * invT2 - 1.788791477000000e+03 * logT * invT +
       (+8.291523189999999e+00 - Shift) - 3.908350590000000e+04 * invT +
       T * (-4.611578390000000e-05 +
            T * (1.621225626666667e-09 +
                 T * (-4.727633280000000e-13 + T * (1.266007318000000e-16))))) *
      0.0227226249176305;
  } else {
    // species 1: CO
    result +=
      y[1] *
      (-8.868662960000000e+08 * invT2 - 7.500377840000000e+05 * logT * invT +
       (+2.495474979000000e+02 - Shift) + 5.701421130000000e+06 * invT +
       T * (-1.978175550000000e-02 +
            T * (1.099257360000000e-06 +
                 T * (-3.296024832500000e-11 + T * (3.997875896000000e-16))))) *
      0.0357015351660121;
    // species 2: CO2
    result +=
      y[2] *
      (+1.544423287000000e+09 * invT2 + 1.016847056000000e+06 * logT * invT +
       (-2.561405230000000e+02 - Shift) - 8.043214510000000e+06 * invT +
       T * (1.684700540000000e-02 +
            T * (-7.270614456666666e-07 +
                 T * (1.747855210000000e-11 + T * (-1.768470300000000e-16))))) *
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
  amrex::Real uml[3];                        //  temporary energy array
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T
  speciesInternalEnergy(uml, T);

  // perform dot product
  for (int id = 0; id < 3; ++id) {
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
  const amrex::Real invT2 = invT * invT;
  const amrex::Real logT = log(T);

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
  }

  // species with inflection points at T = (1000.0, 6000.0) kelvin
  if (T < 1000) {
    // species 1: CO
    result_mean +=
      y[1] *
      (-1.489045326000000e+04 * invT2 - 2.922285939000000e+02 * logT * invT +
       (+5.724527170000000e+00 - Shift) - 1.303131878000000e+04 * invT +
       T * (-4.088117515000000e-03 +
            T * (4.856344896666666e-06 +
                 T * (-2.719365755000000e-09 + T * (6.055883654000000e-13))))) *
      0.0357015351660121;
    result_cap +=
      y[1] *
      (+1.489045326000000e+04 * invT2 - 2.922285939000000e+02 * invT +
       (+5.724527170000000e+00 - Shift) +
       T * (-8.176235029999999e-03 +
            T * (1.456903469000000e-05 +
                 T * (-1.087746302000000e-08 + T * (3.027941827000000e-12))))) *
      0.0357015351660121;
    // species 2: CO2
    result_mean +=
      y[2] *
      (-4.943650540000000e+04 * invT2 - 6.264116010000000e+02 * logT * invT +
       (+5.301725240000000e+00 - Shift) - 4.528198460000000e+04 * invT +
       T * (1.251906908000000e-03 +
            T * (-7.091029093333333e-08 +
                 T * (-1.922497195000000e-10 + T * (5.699355602000001e-14))))) *
      0.0227226249176305;
    result_cap +=
      y[2] *
      (+4.943650540000000e+04 * invT2 - 6.264116010000000e+02 * invT +
       (+5.301725240000000e+00 - Shift) +
       T * (2.503813816000000e-03 +
            T * (-2.127308728000000e-07 +
                 T * (-7.689988780000000e-10 + T * (2.849677801000000e-13))))) *
      0.0227226249176305;
  } else if ((1000 <= T) && (T < 6000)) {
    // species 1: CO
    result_mean +=
      y[1] *
      (-4.619197250000000e+05 * invT2 - 1.944704863000000e+03 * logT * invT +
       (+5.916714180000000e+00 - Shift) - 2.466261084000000e+03 * invT +
       T * (-2.832141415000000e-04 +
            T * (4.662715133333334e-08 +
                 T * (-4.469200902500000e-12 + T * (1.924187114000000e-16))))) *
      0.0357015351660121;
    result_cap +=
      y[1] *
      (+4.619197250000000e+05 * invT2 - 1.944704863000000e+03 * invT +
       (+5.916714180000000e+00 - Shift) +
       T * (-5.664282830000000e-04 +
            T * (1.398814540000000e-07 +
                 T * (-1.787680361000000e-11 + T * (9.620935570000000e-16))))) *
      0.0357015351660121;
    // species 2: CO2
    result_mean +=
      y[2] *
      (-1.176962419000000e+05 * invT2 - 1.788791477000000e+03 * logT * invT +
       (+8.291523189999999e+00 - Shift) - 3.908350590000000e+04 * invT +
       T * (-4.611578390000000e-05 +
            T * (1.621225626666667e-09 +
                 T * (-4.727633280000000e-13 + T * (1.266007318000000e-16))))) *
      0.0227226249176305;
    result_cap +=
      y[2] *
      (+1.176962419000000e+05 * invT2 - 1.788791477000000e+03 * invT +
       (+8.291523189999999e+00 - Shift) +
       T * (-9.223156780000000e-05 +
            T * (4.863676880000000e-09 +
                 T * (-1.891053312000000e-12 + T * (6.330036590000000e-16))))) *
      0.0227226249176305;
  } else {
    // species 1: CO
    result_mean +=
      y[1] *
      (-8.868662960000000e+08 * invT2 - 7.500377840000000e+05 * logT * invT +
       (+2.495474979000000e+02 - Shift) + 5.701421130000000e+06 * invT +
       T * (-1.978175550000000e-02 +
            T * (1.099257360000000e-06 +
                 T * (-3.296024832500000e-11 + T * (3.997875896000000e-16))))) *
      0.0357015351660121;
    result_cap +=
      y[1] *
      (+8.868662960000000e+08 * invT2 - 7.500377840000000e+05 * invT +
       (+2.495474979000000e+02 - Shift) +
       T * (-3.956351100000000e-02 +
            T * (3.297772080000000e-06 +
                 T * (-1.318409933000000e-10 + T * (1.998937948000000e-15))))) *
      0.0357015351660121;
    // species 2: CO2
    result_mean +=
      y[2] *
      (+1.544423287000000e+09 * invT2 + 1.016847056000000e+06 * logT * invT +
       (-2.561405230000000e+02 - Shift) - 8.043214510000000e+06 * invT +
       T * (1.684700540000000e-02 +
            T * (-7.270614456666666e-07 +
                 T * (1.747855210000000e-11 + T * (-1.768470300000000e-16))))) *
      0.0227226249176305;
    result_cap +=
      y[2] *
      (-1.544423287000000e+09 * invT2 + 1.016847056000000e+06 * invT +
       (-2.561405230000000e+02 - Shift) +
       T * (3.369401080000000e-02 +
            T * (-2.181184337000000e-06 +
                 T * (6.991420839999999e-11 + T * (-8.842351500000000e-16))))) *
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
  amrex::Real sor[3]; //  temporary storage
  speciesEntropy(sor, T);

  // Compute Eq 42
  for (int id = 0; id < 3; ++id) {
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
  amrex::Real sor[3];  //  temporary storage
  amrex::Real x[3];    //  need a ytx conversion
  amrex::Real YOW = 0; // See Eq 4, 6 in CK Manual

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 3; i++) {
    YOW += y[i] * imw(i);
  }
  // Now compute y to x conversion
  x[0] = y[0] / (2.0160000000000000e+00 * YOW);
  x[1] = y[1] / (2.8009999999999998e+01 * YOW);
  x[2] = y[2] / (4.4009000000000000e+01 * YOW);
  speciesEntropy(sor, T);
  // Perform computation in Eq 42 and 43
  for (int i = 0; i < 3; i++) {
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
  XW += x[0] * 2.0160000000000000e+00;     // H2
  XW += x[1] * 2.8009999999999998e+01;     // CO
  XW += x[2] * 4.4009000000000000e+01;     // CO2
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

  for (int i = 0; i < 3; i++) {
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
  W += c[1] * 2.8009999999999998e+01; // CO
  W += c[2] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 3; ++id) {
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
  XW += x[1] * 2.8009999999999998e+01;       // CO
  XW += x[2] * 4.4009000000000000e+01;       // CO2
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

  for (int i = 0; i < 3; i++) {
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
  W += c[1] * 2.8009999999999998e+01; // CO
  W += c[2] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 3; ++id) {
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

  for (int i = 0; i < 3; i++) {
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
  XW += x[1] * 2.8009999999999998e+01; // CO
  XW += x[2] * 4.4009000000000000e+01; // CO2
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
  W += c[1] * 2.8009999999999998e+01; // CO
  W += c[2] * 4.4009000000000000e+01; // CO2

  for (int id = 0; id < 3; ++id) {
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

  for (int i = 0; i < 3; i++) {
    YOW += y[i] * imw(i);
  }

  amrex::Real YOWINV = 1.0 / YOW;

  for (int i = 0; i < 3; i++) {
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
  for (int i = 0; i < 3; i++) {
    c[i] = y[i] * imw(i);
  }
  for (int i = 0; i < 3; i++) {
    YOW += c[i];
  }

  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // Now compute conversion

  for (int i = 0; i < 3; i++) {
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

  for (int i = 0; i < 3; i++) {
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
  XW += x[1] * 2.8009999999999998e+01; // CO
  XW += x[2] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real XWinv = 1.0 / XW;
  y[0] = x[0] * 2.0160000000000000e+00 * XWinv;
  y[1] = x[1] * 2.8009999999999998e+01 * XWinv;
  y[2] = x[2] * 4.4009000000000000e+01 * XWinv;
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
  for (int id = 0; id < 3; ++id) {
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
  XW += x[1] * 2.8009999999999998e+01; // CO
  XW += x[2] * 4.4009000000000000e+01; // CO2
  ROW = rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 3; ++id) {
    c[id] = x[id] * ROW;
  }
}

// convert c[species] (molar conc) to x[species] (mole fracs)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCTX(const amrex::Real c[], amrex::Real x[])
{
  amrex::Real sumC = 0;

  // compute sum of c
  for (int id = 0; id < 3; ++id) {
    sumC += c[id];
  }

  //  See Eq 13
  amrex::Real sumCinv = 1.0 / sumC;
  for (int id = 0; id < 3; ++id) {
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
  CW += c[1] * 2.8009999999999998e+01; // CO
  CW += c[2] * 4.4009000000000000e+01; // CO2
  // Now compute conversion
  amrex::Real CWinv = 1.0 / CW;
  y[0] = c[0] * 2.0160000000000000e+00 * CWinv;
  y[1] = c[1] * 2.8009999999999998e+01 * CWinv;
  y[2] = c[2] * 4.4009000000000000e+01 * CWinv;
}

// get specific heat at constant volume as a function
// of T for all species (molar units)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCVML(const amrex::Real T, amrex::Real cvml[])
{
  cv_R(cvml, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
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
  for (int id = 0; id < 3; ++id) {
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
  for (int id = 0; id < 3; ++id) {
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
  for (int id = 0; id < 3; ++id) {
    hml[id] *= RT;
  }
}

// Returns the standard-state entropies in molar units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKSML(const amrex::Real T, amrex::Real sml[])
{
  speciesEntropy(sml, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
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
  cvms[1] *= 2.968390795484913e+06; // CO
  cvms[2] *= 1.889264154639560e+06; // CO2
}

// Returns the specific heats at constant pressure
// in mass units (Eq. 26)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCPMS(const amrex::Real T, amrex::Real cpms[])
{
  cp_R(cpms, T);
  // multiply by R/molecularweight
  cpms[0] *= 4.124237409798234e+07; // H2
  cpms[1] *= 2.968390795484913e+06; // CO
  cpms[2] *= 1.889264154639560e+06; // CO2
}

// Returns internal energy in mass units (Eq 30.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKUMS(const amrex::Real T, amrex::Real ums[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesInternalEnergy(ums, T);

  for (int i = 0; i < 3; i++) {
    ums[i] *= RT * imw(i);
  }
}

// Returns enthalpy in mass units (Eq 27.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKHMS(const amrex::Real T, amrex::Real hms[])
{
  amrex::Real RT = 8.31446261815324e+07 * T; // R*T

  speciesEnthalpy(hms, T);

  for (int i = 0; i < 3; i++) {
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
  sms[1] *= 2.968390795484913e+06; // CO
  sms[2] *= 1.889264154639560e+06; // CO2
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

  for (int i = 0; i < 3; ++i) {
    wdot[i] = 0.0;
  }
}

// compute the production rate for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKWC(const amrex::Real T, amrex::Real C[], amrex::Real wdot[])
{

  // convert to SI
  for (int id = 0; id < 3; ++id) {
    C[id] *= 1.0e6;
  }

  // convert to chemkin units
  productionRate(wdot, C, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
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
  amrex::Real c[3]; // temporary storage
  amrex::Real YOW = 0;
  amrex::Real PWORT;

  // Compute inverse of mean molecular wt first
  for (int i = 0; i < 3; i++) {
    YOW += y[i] * imw(i);
  }
  // PW/RT (see Eq. 7)
  PWORT = P / (YOW * 8.31446261815324e+07 * T);
  // multiply by 1e6 so c goes to SI
  PWORT *= 1e6;
  // Now compute conversion (and go to SI)
  for (int i = 0; i < 3; i++) {
    c[i] = PWORT * y[i] * imw(i);
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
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
  amrex::Real c[3]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 3; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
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
  amrex::Real c[3]; // temporary storage

  // See Eq 8 with an extra 1e6 so c goes to SI
  for (int i = 0; i < 3; i++) {
    c[i] = 1e6 * rho * y[i] * imw(i);
  }

  // call productionRate
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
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
  amrex::Real c[3];   // temporary storage
  amrex::Real XW = 0; // See Eq 4, 11 in CK Manual
  amrex::Real ROW;
  // Compute mean molecular wt first
  XW += x[0] * 2.0160000000000000e+00; // H2
  XW += x[1] * 2.8009999999999998e+01; // CO
  XW += x[2] * 4.4009000000000000e+01; // CO2
  // Extra 1e6 factor to take c to SI
  ROW = 1e6 * rho / XW;

  // Compute conversion, see Eq 11
  for (int id = 0; id < 3; ++id) {
    c[id] = x[id] * ROW;
  }

  // convert to chemkin units
  productionRate(wdot, c, T);

  // convert to chemkin units
  for (int id = 0; id < 3; ++id) {
    wdot[id] *= 1.0e-6;
  }
}

//  species unit charge number
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRG(int kcharge[])
{
  kcharge[0] = 0; // H2
  kcharge[1] = 0; // CO
  kcharge[2] = 0; // CO2
}

//  species charge per unit mass
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
CKCHRGMASS(amrex::Real zk[])
{

  int kchrg[3];
  CKCHRG(kchrg);

  for (int id = 0; id < 3; ++id) {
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
  for (int i = 0; i < 16; i++) {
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
  for (int i = 0; i < 10; i++) {
    Jv[i] = 0.0;
  }
}

// the compressed sparse row (CSR) pattern of aJacobian_precond_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_precond_csr, and col_idx holds the column of each. Rows dwdot[k]/dt
// then dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_PRECOND_JAC_ENTRIES = 10;
inline void
aJacobian_precond_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[5] = {0, 2, 4, 6, 10};
  constexpr int ci[10] = {0, 3, 1, 3, 2, 3, 0, 1, 2, 3};
  for (int i = 0; i < 5; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 10; ++i) {
    col_idx[i] = ci[i];
  }
}

// compute an approx to the reaction Jacobian (for preconditioning)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
DWDOT_SIMPLIFIED(
  amrex::Real* J, const amrex::Real* sc, const amrex::Real* Tp, const int* HP)
{
  amrex::Real c[3];

  for (int k = 0; k < 3; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian_precond(J, c, *Tp, *HP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 3; k++) {
    J[12 + k] *= 1.e-6;
    J[k * 4 + 3] *= 1.e6;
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
  for (int i = 0; i < 16; i++) {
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
  for (int i = 0; i < 10; i++) {
    Jv[i] = 0.0;
  }
}

// the compressed sparse row (CSR) pattern of aJacobian_csr, base 0:
// the values of row i are entries row_ptr[i] to row_ptr[i+1]-1 of
// aJacobian_csr, and col_idx holds the column of each. Rows dwdot[k]/dt then
// dTdot, columns d/d[k] then d/dT; row_ptr has NUM_SPECIES+2 entries.
constexpr int NUM_JAC_ENTRIES = 10;
inline void
aJacobian_csr_pattern(int* row_ptr, int* col_idx)
{
  constexpr int rp[5] = {0, 2, 4, 6, 10};
  constexpr int ci[10] = {0, 3, 1, 3, 2, 3, 0, 1, 2, 3};
  for (int i = 0; i < 5; ++i) {
    row_ptr[i] = rp[i];
  }
  for (int i = 0; i < 10; ++i) {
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
  amrex::Real c[3];

  for (int k = 0; k < 3; k++) {
    c[k] = 1.e6 * sc[k];
  }

  aJacobian(J, c, *Tp, *consP);

  // dwdot[k]/dT
  // dTdot/d[X]
  for (int k = 0; k < 3; k++) {
    J[12 + k] *= 1.e-6;
    J[k * 4 + 3] *= 1.e6;
  }
}

// Transport function declarations

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENIMC(int* LENIMC)
{
  *LENIMC = 13;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetLENRMC(int* LENRMC)
{
  *LENRMC = 264;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNO(int* NO)
{
  *NO = 4;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetKK(int* KK)
{
  *KK = 3;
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
  EPS[0] = 3.80000000E+01;
  EPS[1] = 9.81000000E+01;
  EPS[2] = 2.44000000E+02;
}

// the lennard-jones collision diameter in Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetSIG(amrex::Real* SIG)
{
  SIG[0] = 2.92000000E+00;
  SIG[1] = 3.65000000E+00;
  SIG[2] = 3.76300000E+00;
}

// the dipole moment in Debye
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetDIP(amrex::Real* DIP)
{
  DIP[0] = 0.00000000E+00;
  DIP[1] = 0.00000000E+00;
  DIP[2] = 0.00000000E+00;
}

// the polarizability in cubic Angstroms
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetPOL(amrex::Real* POL)
{
  POL[0] = 7.90000000E-01;
  POL[1] = 1.95000000E+00;
  POL[2] = 2.65000000E+00;
}

// the rotational relaxation collision number at 298 K
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetZROT(amrex::Real* ZROT)
{
  ZROT[0] = 2.80000000E+02;
  ZROT[1] = 1.80000000E+00;
  ZROT[2] = 2.10000000E+00;
}

// 0: monoatomic, 1: linear, 2: nonlinear
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetNLIN(int* NLIN)
{
  NLIN[0] = 1;
  NLIN[1] = 1;
  NLIN[2] = 1;
}

// Poly fits for the viscosities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFETA(amrex::Real* COFETA)
{
  COFETA[0] = -1.35548919E+01;
  COFETA[1] = 8.76870335E-01;
  COFETA[2] = -3.15635642E-02;
  COFETA[3] = 1.42687622E-03;
  COFETA[4] = -1.59445383E+01;
  COFETA[5] = 2.09465787E+00;
  COFETA[6] = -1.89493645E-01;
  COFETA[7] = 8.23501304E-03;
  COFETA[8] = -2.31254477E+01;
  COFETA[9] = 4.74718632E+00;
  COFETA[10] = -5.14919063E-01;
  COFETA[11] = 2.15536002E-02;
}

// Poly fits for the conductivities, dim NO*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFLAM(amrex::Real* COFLAM)
{
  COFLAM[0] = 1.08526349E+01;
  COFLAM[1] = -1.25945860E+00;
  COFLAM[2] = 2.43005699E-01;
  COFLAM[3] = -9.31886142E-03;
  COFLAM[4] = 7.67062640E+00;
  COFLAM[5] = -1.25246572E+00;
  COFLAM[6] = 3.17264826E-01;
  COFLAM[7] = -1.62154111E-02;
  COFLAM[8] = -1.37269180E+01;
  COFLAM[9] = 6.95765164E+00;
  COFLAM[10] = -7.30790391E-01;
  COFLAM[11] = 2.84391624E-02;
}

// Poly fits for the diffusion coefficients, dim NO*KK*KK
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
egtransetCOFD(amrex::Real* COFD)
{
  COFD[0] = -9.66314918E+00;
  COFD[1] = 1.89783363E+00;
  COFD[2] = -3.20604273E-02;
  COFD[3] = 1.40194092E-03;
  COFD[4] = -1.16819542E+01;
  COFD[5] = 2.46109624E+00;
  COFD[6] = -1.07576722E-01;
  COFD[7] = 4.77008834E-03;
  COFD[8] = -1.45166577E+01;
  COFD[9] = 3.03496144E+00;
  COFD[10] = -1.78250501E-01;
  COFD[11] = 7.65863018E-03;
  COFD[12] = -1.32317344E+01;
  COFD[13] = 2.99030924E+00;
  COFD[14] = -1.72407056E-01;
  COFD[15] = 7.40351648E-03;
  COFD[16] = -1.74265355E+01;
  COFD[17] = 4.04323591E+00;
  COFD[18] = -3.03537064E-01;
  COFD[19] = 1.28536899E-02;
  COFD[20] = -2.07036644E+01;
  COFD[21] = 5.11474619E+00;
  COFD[22] = -4.29215099E-01;
  COFD[23] = 1.77761707E-02;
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
  COFTD[4] = 4.46462724E-01;
  COFTD[5] = 2.50780359E-05;
  COFTD[6] = -3.53115775E-09;
  COFTD[7] = 1.23065772E-13;
  COFTD[8] = 3.51582932E-01;
  COFTD[9] = 1.92661489E-04;
  COFTD[10] = -7.07083646E-08;
  COFTD[11] = 7.90102291E-12;
}

// compute the critical parameters for each species
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
GET_CRITPARAMS(
  amrex::Real* Tci, amrex::Real* ai, amrex::Real* bi, amrex::Real* acentric_i)
{

  amrex::Real EPS[3];
  amrex::Real SIG[3];
  amrex::Real wt[3];
  amrex::Real Rcst = 83.144598; // in bar [CGS] !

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

  // species 1: CO
  // Imported from NIST
  Tci[1] = 132.850000;
  ai[1] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[1] * Tci[1] / (wt[1] * wt[1] * 34.940000);
  bi[1] = 0.08664 * Rcst * Tci[1] / (wt[1] * 34.940000);
  acentric_i[1] = 0.045000;

  // species 2: CO2
  // Imported from NIST
  Tci[2] = 304.120000;
  ai[2] =
    1e6 * 0.42748 * Rcst * Rcst * Tci[2] * Tci[2] / (wt[2] * wt[2] * 73.740000);
  bi[2] = 0.08664 * Rcst * Tci[2] / (wt[2] * 73.740000);
  acentric_i[2] = 0.225000;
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

  // species 1: CO
  // Imported from NIST
  sqrtOneOverTc[1] = 8.6759935530451e-02;
  sqrtAsti[1] = 4.3619324712923e+04;
  Bi[1] = 9.7786303823350e-01;
  Fomega[1] = 5.5459948367500e-01;

  // species 2: CO2
  // Imported from NIST
  sqrtOneOverTc[2] = 5.7342616962522e-02;
  sqrtAsti[2] = 4.3746554457255e+04;
  Bi[2] = 6.7507625063210e-01;
  Fomega[2] = 8.2653709187500e-01;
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
