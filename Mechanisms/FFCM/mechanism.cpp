#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  14,  23,  46,  52,  54,  77,  84,  85,  96,  99,  111, 115, 116, 126, 127,
  163, 176, 185, 196, 207, 208, 216, 217, 237, 248, 226, 227, 29,  175, 236,
  5,   6,   7,   8,   9,   10,  11,  12,  13,  34,  222, 269, 0,   1,   2,
  3,   4,   15,  16,  17,  18,  19,  20,  21,  22,  24,  25,  26,  27,  28,
  30,  31,  32,  33,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,
  47,  48,  49,  50,  51,  53,  55,  56,  57,  58,  59,  60,  61,  62,  63,
  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  78,  79,
  80,  81,  82,  83,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  97,
  98,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 114,
  117, 118, 119, 120, 121, 122, 123, 124, 125, 128, 129, 130, 131, 132, 133,
  134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148,
  149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 164,
  165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 177, 178, 179, 180, 181,
  182, 183, 184, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 197, 198,
  199, 200, 201, 202, 203, 204, 205, 206, 209, 210, 211, 212, 213, 214, 215,
  218, 219, 220, 221, 223, 224, 225, 228, 229, 230, 231, 232, 233, 234, 235,
  238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 249, 250, 251, 252, 253,
  254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268,
  270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284,
  285, 286, 287, 288, 289, 290};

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
    4, 4, 4, 4, 3, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 3, 4, 4, 4, 4, 3, 3, 2, 4,
    4, 4, 4, 4, 3, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4,
    4, 5, 3, 4, 3, 4, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4,
    4, 4, 3, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 5, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 3, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3,
    2, 3, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 3, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 5, 4, 4, 5, 3, 3, 4, 4, 4, 4, 3, 5, 4,
    4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 2, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4};
  const int kiv[NUM_GAS_REACTIONS * 5] = {
    4,  6,  5,  7,  0, 3,  5,  4,  7,  0, 3,  5,  4,  7,  0, 3,  7,  4,  8,  0,
    7,  8,  5,  0,  0, 3,  4,  0,  0,  0, 3,  4,  0,  0,  0, 3,  4,  0,  0,  0,
    5,  6,  0,  0,  0, 5,  6,  0,  0,  0, 5,  6,  0,  0,  0, 4,  5,  7,  0,  0,
    8,  4,  7,  0,  0, 8,  4,  7,  0,  0, 4,  6,  9,  0,  0, 4,  9,  3,  6,  0,
    4,  9,  7,  0,  0, 4,  9,  8,  5,  0, 9,  5,  6,  7,  0, 9,  7,  8,  6,  0,
    9,  7,  8,  6,  0, 9,  10, 6,  0,  0, 9,  10, 6,  0,  0, 10, 7,  0,  0,  0,
    4,  10, 8,  7,  0, 4,  10, 3,  9,  0, 10, 5,  9,  7,  0, 10, 7,  8,  9,  0,
    10, 7,  8,  9,  0, 11, 5,  12, 0,  0, 11, 6,  12, 5,  0, 11, 7,  12, 4,  0,
    11, 7,  12, 4,  0, 11, 9,  12, 7,  0, 19, 11, 4,  0,  0, 4,  19, 11, 3,  0,
    19, 5,  11, 7,  0, 19, 5,  12, 4,  0, 19, 7,  11, 8,  0, 19, 6,  11, 9,  0,
    13, 7,  11, 4,  0, 13, 6,  11, 5,  0, 14, 4,  13, 3,  0, 14, 5,  11, 4,  0,
    14, 7,  4,  19, 0, 14, 3,  15, 4,  0, 14, 3,  17, 0,  0, 14, 8,  20, 4,  0,
    14, 6,  19, 5,  0, 14, 6,  12, 4,  0, 14, 6,  11, 7,  0, 14, 6,  11, 4,  5,
    14, 11, 30, 0,  0, 14, 12, 11, 19, 0, 15, 4,  17, 0,  0, 15, 5,  11, 4,  0,
    15, 7,  20, 4,  0, 15, 7,  14, 8,  0, 15, 9,  20, 7,  0, 15, 3,  17, 4,  0,
    15, 6,  11, 4,  7, 15, 6,  12, 4,  0, 15, 6,  20, 5,  0, 15, 6,  12, 3,  0,
    15, 6,  11, 8,  0, 13, 15, 24, 4,  0, 14, 15, 25, 4,  0, 15, 25, 4,  0,  0,
    15, 3,  35, 0,  0, 16, 2,  15, 2,  0, 0,  16, 0,  15, 0, 16, 1,  15, 1,  0,
    16, 4,  14, 3,  0, 16, 5,  11, 4,  0, 16, 7,  20, 4,  0, 16, 3,  17, 4,  0,
    16, 6,  15, 6,  0, 16, 8,  23, 0,  0, 16, 8,  15, 8,  0, 16, 8,  20, 3,  0,
    16, 10, 22, 7,  0, 16, 11, 15, 11, 0, 16, 12, 15, 12, 0, 16, 12, 20, 11, 0,
    4,  19, 20, 0,  0, 20, 11, 3,  0,  0, 20, 4,  3,  19, 0, 20, 5,  19, 7,  0,
    20, 7,  8,  19, 0, 20, 6,  19, 9,  0, 20, 9,  10, 19, 0, 14, 20, 31, 4,  0,
    15, 20, 17, 19, 0, 16, 20, 17, 19, 0, 24, 20, 25, 19, 0, 26, 20, 27, 19, 0,
    17, 4,  18, 0,  0, 17, 5,  20, 4,  0, 17, 5,  11, 4,  3, 17, 7,  23, 0,  0,
    17, 7,  15, 8,  0, 17, 7,  16, 8,  0, 17, 7,  20, 3,  0, 17, 9,  18, 6,  0,
    17, 9,  22, 7,  0, 17, 6,  22, 5,  0, 17, 6,  20, 7,  0, 13, 17, 25, 4,  0,
    14, 17, 26, 4,  0, 15, 17, 27, 4,  0, 16, 17, 27, 4,  0, 17, 29, 0,  0,  0,
    17, 28, 4,  0,  0, 17, 19, 18, 11, 0, 20, 17, 18, 19, 0, 22, 20, 4,  0,  0,
    22, 4,  23, 0,  0, 22, 4,  21, 4,  0, 22, 4,  20, 3,  0, 22, 4,  17, 7,  0,
    22, 4,  16, 8,  0, 22, 5,  20, 7,  0, 22, 7,  20, 8,  0, 22, 6,  20, 9,  0,
    17, 22, 20, 18, 0, 22, 11, 17, 12, 0, 21, 20, 4,  0,  0, 21, 4,  23, 0,  0,
    21, 4,  20, 3,  0, 21, 4,  17, 7,  0, 21, 4,  16, 8,  0, 21, 5,  20, 7,  0,
    21, 7,  20, 8,  0, 21, 6,  20, 9,  0, 21, 17, 20, 18, 0, 18, 4,  17, 3,  0,
    18, 5,  17, 7,  0, 18, 7,  17, 8,  0, 18, 9,  17, 10, 0, 14, 18, 27, 4,  0,
    15, 18, 17, 0,  0, 16, 18, 17, 0,  0, 24, 18, 25, 17, 0, 23, 4,  21, 3,  0,
    23, 4,  22, 3,  0, 23, 5,  21, 7,  0, 23, 5,  22, 7,  0, 23, 7,  21, 8,  0,
    23, 7,  22, 8,  0, 23, 6,  21, 9,  0, 23, 9,  21, 10, 0, 23, 9,  22, 10, 0,
    14, 23, 20, 17, 0, 15, 23, 21, 17, 0, 15, 23, 17, 22, 0, 16, 23, 17, 22, 0,
    16, 23, 21, 17, 0, 17, 23, 21, 18, 0, 17, 23, 22, 18, 0, 24, 23, 25, 21, 0,
    24, 23, 25, 22, 0, 26, 23, 27, 21, 0, 26, 23, 27, 22, 0, 24, 4,  25, 0,  0,
    24, 5,  14, 11, 0, 24, 7,  4,  30, 0, 24, 3,  25, 4,  0, 24, 6,  11, 19, 0,
    4,  30, 16, 11, 0, 30, 5,  11, 4,  0, 30, 5,  14, 12, 0, 30, 6,  11, 7,  0,
    14, 30, 25, 11, 0, 15, 30, 26, 11, 0, 30, 25, 11, 0,  0, 25, 35, 0,  0,  0,
    25, 4,  26, 0,  0, 25, 5,  4,  30, 0, 25, 5,  15, 11, 0, 25, 7,  31, 4,  0,
    25, 7,  24, 8,  0, 25, 7,  17, 11, 0, 4,  35, 25, 4,  0, 35, 7,  31, 4,  0,
    35, 6,  19, 0,  0, 15, 11, 31, 0,  0, 31, 4,  3,  30, 0, 31, 4,  17, 11, 0,
    31, 5,  30, 7,  0, 31, 5,  15, 12, 0, 31, 5,  19, 0,  0, 31, 5,  20, 11, 0,
    31, 7,  8,  30, 0, 31, 7,  17, 12, 0, 31, 7,  21, 11, 0, 14, 31, 26, 11, 0,
    26, 4,  27, 0,  0, 26, 4,  25, 3,  0, 26, 4,  3,  35, 0, 26, 5,  31, 4,  0,
    26, 7,  25, 8,  0, 26, 7,  17, 19, 0, 26, 7,  34, 4,  0, 26, 6,  20, 19, 0,
    26, 6,  32, 5,  0, 26, 6,  25, 9,  0, 26, 17, 25, 18, 0, 32, 31, 4,  0,  0,
    32, 17, 11, 0,  0, 32, 4,  17, 19, 0, 32, 4,  31, 3,  0, 32, 4,  34, 4,  0,
    32, 5,  15, 12, 4, 32, 7,  31, 8,  0, 32, 7,  21, 19, 0, 32, 6,  20, 11, 7,
    34, 17, 11, 0,  0, 34, 4,  33, 0,  0, 34, 4,  17, 19, 0, 34, 5,  31, 7,  0,
    34, 5,  17, 12, 0, 34, 7,  31, 8,  0, 34, 17, 11, 0,  0, 34, 9,  17, 12, 7,
    34, 6,  31, 9,  0, 17, 34, 31, 18, 0, 33, 18, 11, 0,  0, 33, 17, 19, 0,  0,
    33, 4,  32, 3,  0, 33, 4,  34, 3,  0, 33, 5,  32, 7,  0, 33, 5,  34, 7,  0,
    33, 7,  34, 8,  0, 33, 6,  34, 9,  0, 33, 9,  34, 10, 0, 17, 33, 34, 18, 0,
    27, 3,  35, 0,  0, 27, 4,  28, 0,  0, 27, 4,  26, 3,  0, 27, 5,  17, 19, 0,
    27, 5,  32, 4,  0, 27, 5,  15, 20, 0, 27, 7,  26, 8,  0, 27, 7,  20, 17, 0,
    27, 7,  33, 4,  0, 27, 7,  33, 4,  0, 27, 17, 26, 18, 0, 27, 6,  26, 9,  0,
    28, 4,  29, 0,  0, 28, 4,  27, 3,  0, 28, 5,  20, 17, 0, 28, 5,  33, 4,  0,
    28, 5,  27, 7,  0, 28, 6,  27, 9,  0, 28, 17, 27, 18, 0, 28, 20, 29, 19, 0,
    28, 23, 29, 21, 0, 29, 4,  28, 3,  0, 29, 5,  28, 7,  0, 29, 7,  28, 8,  0,
    29, 14, 27, 17, 0, 29, 16, 28, 17, 0, 29, 17, 28, 18, 0, 29, 17, 28, 18, 0,
    29, 6,  28, 9,  0, 29, 9,  28, 10, 0, 14, 6,  11, 36, 0, 24, 5,  37, 11, 0,
    24, 6,  37, 12, 0, 4,  5,  36, 0,  0, 4,  7,  8,  36, 0, 37, 14, 0,  0,  0,
    37, 2,  14, 2,  0, 37, 6,  14, 6,  0, 37, 8,  14, 8,  0, 37, 3,  14, 3,  0,
    37, 12, 14, 12, 0, 37, 11, 14, 11, 0, 37, 18, 14, 18, 0, 0,  37, 0,  14, 0,
    37, 1,  14, 1,  0, 36, 7,  0,  0,  0, 2,  36, 2,  7,  0, 6,  36, 6,  7,  0,
    8,  36, 8,  7,  0, 3,  36, 3,  7,  0, 12, 36, 12, 7,  0, 11, 36, 11, 7,  0,
    18, 36, 18, 7,  0, 0,  36, 0,  7,  0, 1,  36, 1,  7,  0};
  const int nuv[NUM_GAS_REACTIONS * 5] = {
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  1, 0, 0, -1, 2,  0, 0, 0, -1, 2,  0, 0, 0, -1, 2,  0, 0, 0,
    -2, 1,  0, 0, 0, -2, 1,  0, 0, 0, -2, 1,  0, 0, 0, -1, -1, 1, 0, 0,
    -1, 1,  1, 0, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -2, 1,  1, 0, 0, -1, 2,  0, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 2, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 2, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  2, 0, 0,
    -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 2, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  0, 0, 0,
    -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 2, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -2, 1,  2, 0, 0, -1, 1,  0, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -2, 1, 1, 0, -1, 1,  0, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  0, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0};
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
  amrex::Real c[38]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 38; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 291; ++id) {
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
  amrex::Real g_RT[38];
  gibbs(g_RT, T);

  amrex::Real sc_qss[1];
  comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);
}

// Returns the vector of strings of element names
void
CKSYME_STR(amrex::Vector<std::string>& ename)
{
  ename.resize(6);
  ename[0] = "O";
  ename[1] = "H";
  ename[2] = "C";
  ename[3] = "N";
  ename[4] = "Ar";
  ename[5] = "He";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(38);
  kname[0] = "AR";
  kname[1] = "HE";
  kname[2] = "N2";
  kname[3] = "H2";
  kname[4] = "H";
  kname[5] = "O";
  kname[6] = "O2";
  kname[7] = "OH";
  kname[8] = "H2O";
  kname[9] = "HO2";
  kname[10] = "H2O2";
  kname[11] = "CO";
  kname[12] = "CO2";
  kname[13] = "C";
  kname[14] = "CH";
  kname[15] = "CH2";
  kname[16] = "CH2(S)";
  kname[17] = "CH3";
  kname[18] = "CH4";
  kname[19] = "HCO";
  kname[20] = "CH2O";
  kname[21] = "CH2OH";
  kname[22] = "CH3O";
  kname[23] = "CH3OH";
  kname[24] = "C2H";
  kname[25] = "C2H2";
  kname[26] = "C2H3";
  kname[27] = "C2H4";
  kname[28] = "C2H5";
  kname[29] = "C2H6";
  kname[30] = "HCCO";
  kname[31] = "CH2CO";
  kname[32] = "CH2CHO";
  kname[33] = "CH3CHO";
  kname[34] = "CH3CO";
  kname[35] = "H2CC";
  kname[36] = "OH*";
  kname[37] = "CH*";
}

// the chemistry Jacobian (with precond its approximation) at 1500 K and uniform
// concentrations, whose nonzeros are the sparsity pattern
namespace {
AMREX_NO_INLINE amrex::GpuArray<amrex::Real, 1521>
sparsity_jacobian(const int consP, const bool precond)
{
  amrex::GpuArray<amrex::Real, 1521> Jac = {0.0};
  amrex::GpuArray<amrex::Real, 38> conc = {0.0};
  for (int n = 0; n < 38; n++) {
    conc[n] = 1.0 / 38.000000;
  }
  if (precond) {
    aJacobian_precond(Jac.data(), conc.data(), 1500.0, consP);
  } else {
    aJacobian(Jac.data(), conc.data(), 1500.0, consP);
  }
  return Jac;
}
} // namespace

// compute the sparsity pattern of the chemistry Jacobian
void
SPARSITY_INFO(int* nJdata, const int* consP, int NCELLS)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  int nJdata_tmp = 0;
  for (int k = 0; k < 39; k++) {
    for (int l = 0; l < 39; l++) {
      if (Jac[39 * k + l] != 0.0) {
        nJdata_tmp = nJdata_tmp + 1;
      }
    }
  }

  *nJdata = NCELLS * nJdata_tmp;
}

// compute the sparsity pattern of the system Jacobian
void
SPARSITY_INFO_SYST(int* nJdata, const int* consP, int NCELLS)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  int nJdata_tmp = 0;
  for (int k = 0; k < 39; k++) {
    for (int l = 0; l < 39; l++) {
      if (k == l) {
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[39 * k + l] != 0.0) {
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
    }
  }

  *nJdata = NCELLS * nJdata_tmp;
}

// compute the sparsity pattern of the simplified (for preconditioning) system
// Jacobian
void
SPARSITY_INFO_SYST_SIMPLIFIED(int* nJdata, const int* consP)
{
  const auto Jac = sparsity_jacobian(*consP, true);

  int nJdata_tmp = 0;
  for (int k = 0; k < 39; k++) {
    for (int l = 0; l < 39; l++) {
      if (k == l) {
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[39 * k + l] != 0.0) {
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
    }
  }

  nJdata[0] = nJdata_tmp;
}

// compute the sparsity pattern of the chemistry Jacobian in CSC format -- base
// 0
void
SPARSITY_PREPROC_CSC(int* rowVals, int* colPtrs, const int* consP, int NCELLS)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  colPtrs[0] = 0;
  int nJdata_tmp = 0;
  for (int nc = 0; nc < NCELLS; nc++) {
    int offset_row = nc * 39;
    int offset_col = nc * 39;
    for (int k = 0; k < 39; k++) {
      for (int l = 0; l < 39; l++) {
        if (Jac[39 * k + l] != 0.0) {
          rowVals[nJdata_tmp] = l + offset_row;
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
      colPtrs[offset_col + (k + 1)] = nJdata_tmp;
    }
  }
}

// compute the sparsity pattern of the chemistry Jacobian in CSR format -- base
// 0
void
SPARSITY_PREPROC_CSR(
  int* colVals, int* rowPtrs, const int* consP, int NCELLS, int base)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  if (base == 1) {
    rowPtrs[0] = 1;
    int nJdata_tmp = 1;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 39;
      for (int l = 0; l < 39; l++) {
        for (int k = 0; k < 39; k++) {
          if (Jac[39 * k + l] != 0.0) {
            colVals[nJdata_tmp - 1] = k + 1 + offset;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
        rowPtrs[offset + (l + 1)] = nJdata_tmp;
      }
    }
  } else {
    rowPtrs[0] = 0;
    int nJdata_tmp = 0;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 39;
      for (int l = 0; l < 39; l++) {
        for (int k = 0; k < 39; k++) {
          if (Jac[39 * k + l] != 0.0) {
            colVals[nJdata_tmp] = k + offset;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
        rowPtrs[offset + (l + 1)] = nJdata_tmp;
      }
    }
  }
}

// compute the sparsity pattern of the system Jacobian
// CSR format BASE is user choice
void
SPARSITY_PREPROC_SYST_CSR(
  int* colVals, int* rowPtr, const int* consP, int NCELLS, int base)
{
  const auto Jac = sparsity_jacobian(*consP, false);

  if (base == 1) {
    rowPtr[0] = 1;
    int nJdata_tmp = 1;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 39;
      for (int l = 0; l < 39; l++) {
        for (int k = 0; k < 39; k++) {
          if (k == l) {
            colVals[nJdata_tmp - 1] = l + 1 + offset;
            nJdata_tmp = nJdata_tmp + 1;
          } else {
            if (Jac[39 * k + l] != 0.0) {
              colVals[nJdata_tmp - 1] = k + 1 + offset;
              nJdata_tmp = nJdata_tmp + 1;
            }
          }
        }
        rowPtr[offset + (l + 1)] = nJdata_tmp;
      }
    }
  } else {
    rowPtr[0] = 0;
    int nJdata_tmp = 0;
    for (int nc = 0; nc < NCELLS; nc++) {
      int offset = nc * 39;
      for (int l = 0; l < 39; l++) {
        for (int k = 0; k < 39; k++) {
          if (k == l) {
            colVals[nJdata_tmp] = l + offset;
            nJdata_tmp = nJdata_tmp + 1;
          } else {
            if (Jac[39 * k + l] != 0.0) {
              colVals[nJdata_tmp] = k + offset;
              nJdata_tmp = nJdata_tmp + 1;
            }
          }
        }
        rowPtr[offset + (l + 1)] = nJdata_tmp;
      }
    }
  }
}

// compute the sparsity pattern of the simplified (for precond) system Jacobian
// on CPU BASE 0
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSC(
  int* rowVals, int* colPtrs, int* indx, const int* consP)
{
  const auto Jac = sparsity_jacobian(*consP, true);

  colPtrs[0] = 0;
  int nJdata_tmp = 0;
  for (int k = 0; k < 39; k++) {
    for (int l = 0; l < 39; l++) {
      if (k == l) {
        rowVals[nJdata_tmp] = l;
        indx[nJdata_tmp] = 39 * k + l;
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[39 * k + l] != 0.0) {
          rowVals[nJdata_tmp] = l;
          indx[nJdata_tmp] = 39 * k + l;
          nJdata_tmp = nJdata_tmp + 1;
        }
      }
    }
    colPtrs[k + 1] = nJdata_tmp;
  }
}

// compute the sparsity pattern of the simplified (for precond) system Jacobian
// CSR format BASE is under choice
void
SPARSITY_PREPROC_SYST_SIMPLIFIED_CSR(
  int* colVals, int* rowPtr, const int* consP, int base)
{
  const auto Jac = sparsity_jacobian(*consP, true);

  if (base == 1) {
    rowPtr[0] = 1;
    int nJdata_tmp = 1;
    for (int l = 0; l < 39; l++) {
      for (int k = 0; k < 39; k++) {
        if (k == l) {
          colVals[nJdata_tmp - 1] = l + 1;
          nJdata_tmp = nJdata_tmp + 1;
        } else {
          if (Jac[39 * k + l] != 0.0) {
            colVals[nJdata_tmp - 1] = k + 1;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
      }
      rowPtr[l + 1] = nJdata_tmp;
    }
  } else {
    rowPtr[0] = 0;
    int nJdata_tmp = 0;
    for (int l = 0; l < 39; l++) {
      for (int k = 0; k < 39; k++) {
        if (k == l) {
          colVals[nJdata_tmp] = l;
          nJdata_tmp = nJdata_tmp + 1;
        } else {
          if (Jac[39 * k + l] != 0.0) {
            colVals[nJdata_tmp] = k;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
      }
      rowPtr[l + 1] = nJdata_tmp;
    }
  }
}
