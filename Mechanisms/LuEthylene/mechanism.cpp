#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  15,  30,  38,  40,  47,  55,  70,  77,  88,  92,  114, 125, 131, 144, 147,
  154, 155, 169, 184, 189, 113, 4,   5,   6,   7,   8,   9,   10,  11,  12,
  13,  14,  28,  45,  120, 0,   1,   2,   3,   16,  17,  18,  19,  20,  21,
  22,  23,  24,  25,  26,  27,  29,  31,  32,  33,  34,  35,  36,  37,  39,
  41,  42,  43,  44,  46,  48,  49,  50,  51,  52,  53,  54,  56,  57,  58,
  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  71,  72,  73,  74,
  75,  76,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  89,  90,  91,
  93,  94,  95,  96,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107,
  108, 109, 110, 111, 112, 115, 116, 117, 118, 119, 121, 122, 123, 124, 126,
  127, 128, 129, 130, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142,
  143, 145, 146, 148, 149, 150, 151, 152, 153, 156, 157, 158, 159, 160, 161,
  162, 163, 164, 165, 166, 167, 168, 170, 171, 172, 173, 174, 175, 176, 177,
  178, 179, 180, 181, 182, 183, 185, 186, 187, 188, 190, 191, 192, 193, 194,
  195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205};

// Returns 0-based map of reaction order
void
GET_RMAP(int* _rmap)
{
  for (int j = 0; j < NUM_REACTIONS; ++j) {
    _rmap[j] = rmap[j];
  }
}

// Returns a count of gas species in a gas reaction, and their indices
// and stoichiometric coefficients. (Eq 50)
void
CKINU(const int i, int& nspec, int ki[], int nu[])
{
  const int ns[NUM_GAS_REACTIONS] = {
    4, 4, 4, 3, 2, 2, 2, 2, 3, 3, 2, 3, 3, 3, 3, 2, 4, 4, 3, 4, 4, 3, 3,
    4, 4, 4, 4, 4, 3, 4, 3, 4, 4, 4, 4, 4, 4, 4, 3, 4, 3, 4, 4, 4, 4, 3,
    4, 3, 4, 4, 4, 4, 4, 4, 4, 3, 4, 3, 4, 4, 4, 4, 4, 4, 5, 4, 4, 4, 4,
    4, 3, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4,
    2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 3, 2, 3,
    4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 3, 4, 3, 3, 4, 4, 4, 4, 4, 5, 3, 3, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 4,
    3, 4, 4, 5, 4, 3, 4, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 4, 4};
  const int kiv[NUM_GAS_REACTIONS * 5] = {
    1,  3,  2,  4,  0, 0,  2,  1,  4,  0, 0,  4,  1,  5,  0, 4,  5,  2,  0,  0,
    1,  0,  0,  0,  0, 1,  0,  0,  0,  0, 1,  0,  0,  0,  0, 1,  0,  0,  0,  0,
    1,  4,  5,  0,  0, 1,  2,  4,  0,  0, 2,  3,  0,  0,  0, 1,  3,  6,  0,  0,
    1,  3,  6,  0,  0, 1,  3,  6,  0,  0, 1,  3,  6,  0,  0, 4,  7,  0,  0,  0,
    1,  6,  5,  2,  0, 1,  6,  0,  3,  0, 1,  6,  4,  0,  0, 6,  2,  3,  4,  0,
    6,  4,  5,  3,  0, 6,  7,  3,  0,  0, 6,  7,  3,  0,  0, 1,  7,  0,  6,  0,
    1,  7,  5,  4,  0, 7,  2,  6,  4,  0, 7,  4,  5,  6,  0, 7,  4,  5,  6,  0,
    13, 2,  14, 0,  0, 13, 4,  14, 1,  0, 13, 0,  16, 0,  0, 13, 3,  14, 2,  0,
    13, 6,  14, 4,  0, 8,  2,  13, 1,  0, 8,  4,  1,  15, 0, 8,  0,  9,  1,  0,
    8,  5,  16, 1,  0, 8,  3,  15, 2,  0, 8,  13, 24, 0,  0, 8,  14, 13, 15, 0,
    1,  15, 16, 0,  0, 1,  15, 13, 0,  0, 15, 2,  13, 4,  0, 15, 2,  14, 1,  0,
    15, 4,  13, 5,  0, 15, 13, 1,  0,  0, 15, 3,  13, 6,  0, 9,  1,  11, 0,  0,
    9,  0,  11, 1,  0, 9,  2,  1,  15, 0, 9,  3,  15, 4,  0, 9,  3,  14, 1,  0,
    9,  4,  16, 1,  0, 9,  4,  8,  5,  0, 9,  6,  16, 4,  0, 9,  13, 25, 0,  0,
    8,  9,  18, 1,  0, 9,  18, 0,  0,  0, 10, 31, 9,  31, 0, 10, 1,  8,  0,  0,
    10, 2,  13, 0,  0, 10, 2,  1,  15, 0, 10, 4,  16, 1,  0, 10, 0,  11, 1,  0,
    10, 3,  13, 1,  4, 10, 3,  13, 5,  0, 10, 5,  9,  5,  0, 10, 13, 9,  13, 0,
    10, 14, 9,  14, 0, 10, 14, 16, 13, 0, 16, 1,  17, 0,  0, 16, 1,  0,  15, 0,
    16, 2,  15, 4,  0, 16, 4,  5,  15, 0, 16, 3,  15, 6,  0, 16, 6,  7,  15, 0,
    8,  16, 25, 1,  0, 11, 1,  12, 0,  0, 11, 2,  16, 1,  0, 11, 4,  9,  5,  0,
    11, 4,  10, 5,  0, 11, 3,  17, 2,  0, 11, 3,  16, 4,  0, 11, 6,  12, 3,  0,
    11, 6,  17, 4,  0, 11, 7,  12, 6,  0, 8,  11, 20, 1,  0, 11, 15, 12, 13, 0,
    11, 15, 27, 0,  0, 16, 11, 12, 15, 0, 9,  11, 21, 1,  0, 10, 11, 21, 1,  0,
    11, 23, 0,  0,  0, 11, 22, 1,  0,  0, 11, 24, 21, 13, 0, 17, 1,  16, 0,  0,
    17, 1,  11, 4,  0, 17, 1,  10, 5,  0, 17, 2,  16, 4,  0, 17, 4,  16, 5,  0,
    17, 3,  16, 6,  0, 12, 1,  11, 0,  0, 12, 2,  11, 4,  0, 12, 4,  11, 5,  0,
    8,  12, 21, 1,  0, 9,  12, 11, 0,  0, 10, 12, 11, 0,  0, 1,  24, 10, 13, 0,
    24, 2,  13, 1,  0, 24, 3,  13, 4,  0, 8,  24, 18, 13, 0, 9,  24, 20, 13, 0,
    24, 18, 13, 0,  0, 18, 19, 0,  0,  0, 20, 18, 1,  0,  0, 18, 2,  1,  24, 0,
    18, 2,  9,  13, 0, 18, 4,  25, 1,  0, 18, 4,  11, 13, 0, 18, 15, 20, 13, 0,
    18, 11, 28, 0,  0, 1,  19, 18, 1,  0, 19, 2,  9,  13, 0, 19, 4,  25, 1,  0,
    19, 3,  9,  14, 0, 25, 1,  26, 0,  0, 25, 1,  0,  24, 0, 25, 1,  11, 13, 0,
    25, 2,  24, 4,  0, 25, 2,  9,  14, 0, 25, 4,  5,  24, 0, 20, 1,  21, 0,  0,
    20, 1,  18, 0,  0, 20, 1,  0,  19, 0, 20, 2,  25, 1,  0, 20, 2,  11, 13, 0,
    20, 4,  18, 5,  0, 20, 3,  18, 6,  0, 20, 3,  26, 2,  0, 20, 3,  16, 15, 0,
    20, 6,  26, 4,  0, 20, 7,  21, 6,  0, 20, 15, 21, 13, 0, 20, 11, 18, 12, 0,
    20, 11, 29, 0,  0, 20, 11, 1,  28, 0, 26, 11, 13, 0,  0, 26, 1,  27, 0,  0,
    26, 1,  11, 15, 0, 26, 1,  25, 0,  0, 26, 2,  25, 4,  0, 26, 4,  25, 5,  0,
    26, 3,  25, 6,  0, 26, 3,  16, 13, 4, 21, 0,  19, 0,  0, 21, 1,  22, 0,  0,
    21, 1,  20, 0,  0, 21, 2,  20, 4,  0, 21, 2,  11, 15, 0, 21, 2,  9,  16, 0,
    21, 4,  20, 5,  0, 21, 3,  20, 6,  0, 21, 6,  27, 4,  0, 21, 15, 22, 13, 0,
    21, 9,  1,  28, 0, 21, 10, 12, 19, 0, 21, 10, 1,  28, 0, 21, 11, 20, 12, 0,
    21, 11, 30, 0,  0, 22, 1,  23, 0,  0, 22, 1,  21, 0,  0, 22, 2,  16, 11, 0,
    22, 2,  27, 1,  0, 22, 3,  21, 6,  0, 22, 6,  23, 3,  0, 22, 6,  21, 7,  0,
    22, 6,  16, 11, 4, 22, 7,  23, 6,  0, 22, 15, 23, 13, 0, 23, 1,  22, 0,  0,
    23, 2,  22, 4,  0, 23, 4,  22, 5,  0, 23, 10, 22, 11, 0, 23, 11, 22, 12, 0,
    1,  28, 29, 0,  0, 1,  28, 12, 19, 0, 6,  28, 29, 3,  0, 6,  28, 20, 16, 4,
    15, 28, 29, 13, 0, 29, 1,  30, 0,  0, 29, 1,  21, 11, 0, 29, 1,  0,  28, 0,
    29, 2,  25, 11, 1, 29, 2,  22, 15, 0, 29, 2,  4,  28, 0, 29, 4,  5,  28, 0,
    29, 6,  7,  28, 0, 29, 11, 12, 28, 0, 1,  30, 22, 11, 0, 1,  30, 29, 0,  0,
    2,  30, 22, 16, 0, 4,  30, 29, 5,  0, 3,  30, 29, 6,  0, 6,  30, 22, 16, 4,
    11, 30, 29, 12, 0, 20, 22, 11, 28, 0};
  const int nuv[NUM_GAS_REACTIONS * 5] = {
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  1, 0, 0,
    -2, 1,  0, 0, 0, -2, 1,  0, 0, 0, -2, 1,  0, 0, 0, -2, 1,  0, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -2, 1,  0, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -2, 1,  0, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 2, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  0, 0, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 1, 0, -1, -1, 2, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  2, 0, 0, -1, 1,  0, 0, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 1, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0};
  if (i < 1) {
    // Return max num species per reaction
    nspec = 5;
  } else {
    if (i > NUM_GAS_REACTIONS) {
      nspec = -1;
    } else {
      nspec = ns[i - 1];
      for (int j = 0; j < nspec; ++j) {
        ki[j] = kiv[(i - 1) * 5 + j] + 1;
        nu[j] = nuv[(i - 1) * 5 + j];
      }
    }
  }
}

// Returns the progress rates of each reactions
// Given P, T, and mole fractions
void
CKKFKR(
  const amrex::Real P,
  const amrex::Real T,
  const amrex::Real x[],
  amrex::Real q_f[],
  amrex::Real q_r[])
{
  amrex::Real c[32]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 32; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 206; ++id) {
    q_f[id] *= 1.0e-6;
    q_r[id] *= 1.0e-6;
  }
}

// compute the progress rate for each reaction
// USES progressRate : todo switch to GPU
void
progressRateFR(
  amrex::Real* q_f, amrex::Real* q_r, amrex::Real* sc, amrex::Real T)
{
  const amrex::Real invT = 1.0 / T;
  [[maybe_unused]] const amrex::Real logT = log(T);
  // compute the Gibbs free energy
  amrex::Real g_RT[32];
  gibbs(g_RT, T);

  amrex::Real sc_qss[1];
  comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);
}

// Returns the vector of strings of element names
void
CKSYME_STR(amrex::Vector<std::string>& ename)
{
  ename.resize(5);
  ename[0] = "O";
  ename[1] = "H";
  ename[2] = "C";
  ename[3] = "N";
  ename[4] = "Ar";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(32);
  kname[0] = "H2";
  kname[1] = "H";
  kname[2] = "O";
  kname[3] = "O2";
  kname[4] = "OH";
  kname[5] = "H2O";
  kname[6] = "HO2";
  kname[7] = "H2O2";
  kname[8] = "CH";
  kname[9] = "CH2";
  kname[10] = "CH2*";
  kname[11] = "CH3";
  kname[12] = "CH4";
  kname[13] = "CO";
  kname[14] = "CO2";
  kname[15] = "HCO";
  kname[16] = "CH2O";
  kname[17] = "CH3O";
  kname[18] = "C2H2";
  kname[19] = "H2CC";
  kname[20] = "C2H3";
  kname[21] = "C2H4";
  kname[22] = "C2H5";
  kname[23] = "C2H6";
  kname[24] = "HCCO";
  kname[25] = "CH2CO";
  kname[26] = "CH2CHO";
  kname[27] = "CH3CHO";
  kname[28] = "aC3H5";
  kname[29] = "C3H6";
  kname[30] = "nC3H7";
  kname[31] = "N2";
}

namespace {
// a compressed sparse row (CSR) pattern (base 0) of one cell's Jacobian
struct JacobianPattern
{
  amrex::Vector<int> row_ptr, col_idx;
};

// the pattern of aJacobian, or with precond aJacobian_precond
JacobianPattern
jacobian_pattern(const bool precond, const int /*consP*/)
{
  JacobianPattern p;
  if (precond) {
    p.row_ptr.resize(34);
    p.col_idx.resize(NUM_PRECOND_JAC_ENTRIES);
    aJacobian_precond_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  } else {
    p.row_ptr.resize(34);
    p.col_idx.resize(NUM_JAC_ENTRIES);
    aJacobian_csr_pattern(p.row_ptr.data(), p.col_idx.data());
  }
  return p;
}

// the CSR pattern of NCELLS cells, block diagonal, from base
void
write_csr(
  const JacobianPattern& p,
  int* colVals,
  int* rowPtrs,
  const int NCELLS,
  const int base)
{
  const int nnz = static_cast<int>(p.col_idx.size());
  rowPtrs[0] = base;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int m = 0; m < 33; m++) {
      rowPtrs[nc * 33 + m + 1] = base + nc * nnz + p.row_ptr[m + 1];
    }
    for (int i = 0; i < nnz; i++) {
      colVals[nc * nnz + i] = base + nc * 33 + p.col_idx[i];
    }
  }
}

// the CSC pattern (base 0) of NCELLS cells, block diagonal, and the dense
// position (column-major) of each entry of one cell
void
write_csc(
  const JacobianPattern& p,
  int* rowVals,
  int* colPtrs,
  int* dense,
  const int NCELLS)
{
  const int nnz = static_cast<int>(p.col_idx.size());
  amrex::Vector<int> col_ptr(34, 0);
  for (int i = 0; i < nnz; i++) {
    col_ptr[p.col_idx[i] + 1]++;
  }
  for (int k = 0; k < 33; k++) {
    col_ptr[k + 1] += col_ptr[k];
  }
  // the rows of each column, in order
  amrex::Vector<int> row_idx(nnz);
  amrex::Vector<int> next(col_ptr);
  for (int m = 0; m < 33; m++) {
    for (int i = p.row_ptr[m]; i < p.row_ptr[m + 1]; i++) {
      row_idx[next[p.col_idx[i]]++] = m;
    }
  }
  colPtrs[0] = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    for (int k = 0; k < 33; k++) {
      colPtrs[nc * 33 + k + 1] = nc * nnz + col_ptr[k + 1];
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        rowVals[nc * nnz + i] = nc * 33 + row_idx[i];
      }
    }
  }
  if (dense != nullptr) {
    for (int k = 0; k < 33; k++) {
      for (int i = col_ptr[k]; i < col_ptr[k + 1]; i++) {
        dense[i] = 33 * k + row_idx[i];
      }
    }
  }
}
} // namespace

// the number of entries of the chemistry Jacobian (the same as the system
// Jacobian's: the patterns include the diagonal)
void
SPARSITY_INFO(int* nJdata, const int* consP, int NCELLS)
{
  *nJdata =
    NCELLS * static_cast<int>(jacobian_pattern(false, *consP).col_idx.size());
}

// the number of entries of the system Jacobian
void
SPARSITY_INFO_SYST(int* nJdata, const int* consP, int NCELLS)
{
  SPARSITY_INFO(nJdata, consP, NCELLS);
}

// the number of entries of the simplified (for preconditioning) system Jacobian
void
SPARSITY_INFO_SYST_SIMPLIFIED(int* nJdata, const int* consP)
{
  nJdata[0] = static_cast<int>(jacobian_pattern(true, *consP).col_idx.size());
}

// the sparsity pattern of the chemistry Jacobian in CSC format -- base 0
void
SPARSITY_PREPROC_CSC(int* rowVals, int* colPtrs, const int* consP, int NCELLS)
{
  write_csc(jacobian_pattern(false, *consP), rowVals, colPtrs, nullptr, NCELLS);
}

// the sparsity pattern of the chemistry Jacobian in CSR format, base 0 or 1
void
SPARSITY_PREPROC_CSR(
  int* colVals, int* rowPtrs, const int* consP, int NCELLS, int base)
{
  write_csr(jacobian_pattern(false, *consP), colVals, rowPtrs, NCELLS, base);
}

// the sparsity pattern of the system Jacobian in CSR format, base 0 or 1
void
SPARSITY_PREPROC_SYST_CSR(
  int* colVals, int* rowPtr, const int* consP, int NCELLS, int base)
{
  SPARSITY_PREPROC_CSR(colVals, rowPtr, consP, NCELLS, base);
}

// the sparsity pattern of the simplified (for precond) system Jacobian in CSC
// format -- base 0, with the dense position of each entry in indx
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(
  int* rowVals, int* colPtrs, int* indx, const int* consP)
{
  write_csc(jacobian_pattern(true, *consP), rowVals, colPtrs, indx, 1);
}

// the sparsity pattern of the simplified (for precond) system Jacobian in CSR
// format, base 0 or 1
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
  int* colVals, int* rowPtr, const int* consP, int base)
{
  write_csr(jacobian_pattern(true, *consP), colVals, rowPtr, 1, base);
}
