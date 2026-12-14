#include "mechanism.H"
#include <AMReX_Array.H>
const int rmap[NUM_REACTIONS] = {
  28,  34,  57,  124, 167, 174, 188, 194, 217, 233, 234, 235, 242, 42,  43,
  137, 199, 260, 6,   7,   8,   9,   10,  24,  26,  27,  46,  69,  97,  147,
  193, 264, 0,   1,   2,   3,   4,   5,   11,  12,  13,  14,  15,  16,  17,
  18,  19,  20,  21,  22,  23,  25,  29,  30,  31,  32,  33,  35,  36,  37,
  38,  39,  40,  41,  44,  45,  47,  48,  49,  50,  51,  52,  53,  54,  55,
  56,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  70,  71,  72,
  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,
  88,  89,  90,  91,  92,  93,  94,  95,  96,  98,  99,  100, 101, 102, 103,
  104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
  119, 120, 121, 122, 123, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134,
  135, 136, 138, 139, 140, 141, 142, 143, 144, 145, 146, 148, 149, 150, 151,
  152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166,
  168, 169, 170, 171, 172, 173, 175, 176, 177, 178, 179, 180, 181, 182, 183,
  184, 185, 186, 187, 189, 190, 191, 192, 195, 196, 197, 198, 200, 201, 202,
  203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 218,
  219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 236,
  237, 238, 239, 240, 241, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252,
  253, 254, 255, 256, 257, 258, 259, 261, 262, 263, 265, 266, 267, 268, 269,
  270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280};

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
    4, 4, 4, 4, 3, 3, 2, 2, 3, 2, 3, 4, 3, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4,
    2, 3, 3, 3, 3, 4, 3, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 3, 4,
    4, 5, 4, 5, 4, 5, 4, 4, 5, 3, 4, 4, 4, 4, 4, 5, 3, 4, 4, 4, 4, 3, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 3, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 2, 4, 4, 4, 4, 4,
    4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 3,
    4, 4, 4, 4, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2, 3, 4, 4, 4, 4, 4, 3, 4, 4, 4,
    5, 3, 3, 4, 4, 4, 4, 3, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 3, 4, 4, 4, 3, 4, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 3, 4, 4, 4, 4,
    4, 4, 3, 4, 4, 3, 3, 2, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 3, 4, 4, 4,
    3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 2, 3, 2, 3};
  const int kiv[NUM_GAS_REACTIONS * 5] = {
    7,  5,  8,  9,  0,  4,  8,  7,  9,  0,  4,  8,  7,  9,  0,  4,  9,  7,  11,
    0,  9,  11, 8,  0,  0,  9,  11, 8,  0,  0,  4,  7,  0,  0,  0,  4,  7,  0,
    0,  0,  7,  8,  9,  0,  0,  8,  5,  0,  0,  0,  11, 7,  9,  0,  0,  7,  10,
    4,  5,  0,  7,  10, 9,  0,  0,  7,  10, 11, 8,  0,  10, 8,  5,  9,  0,  10,
    9,  11, 5,  0,  10, 9,  11, 5,  0,  10, 12, 5,  0,  0,  10, 5,  9,  0,  0,
    7,  12, 11, 9,  0,  7,  12, 4,  10, 0,  12, 8,  10, 9,  0,  12, 9,  11, 10,
    0,  12, 9,  11, 10, 0,  7,  4,  0,  0,  0,  7,  5,  9,  0,  0,  7,  8,  9,
    0,  0,  7,  9,  11, 0,  0,  13, 8,  14, 0,  0,  13, 9,  14, 7,  0,  13, 9,
    15, 0,  0,  13, 10, 14, 9,  0,  13, 5,  14, 8,  0,  13, 12, 15, 9,  0,  15,
    14, 7,  0,  0,  7,  15, 14, 4,  0,  7,  15, 13, 11, 0,  15, 8,  14, 9,  0,
    15, 9,  14, 11, 0,  15, 9,  14, 11, 0,  10, 15, 14, 12, 0,  15, 5,  14, 10,
    0,  16, 7,  17, 0,  0,  16, 13, 4,  0,  0,  16, 7,  4,  17, 0,  16, 7,  4,
    17, 0,  16, 13, 4,  0,  0,  16, 8,  17, 9,  0,  16, 8,  17, 9,  0,  16, 8,
    13, 7,  9,  16, 9,  11, 17, 0,  16, 9,  13, 7,  11, 16, 10, 12, 17, 0,  16,
    10, 13, 7,  12, 16, 5,  17, 10, 0,  16, 5,  17, 10, 0,  16, 5,  13, 7,  10,
    17, 13, 7,  0,  0,  7,  17, 13, 4,  0,  17, 8,  13, 9,  0,  17, 8,  14, 7,
    0,  17, 9,  13, 11, 0,  17, 5,  13, 10, 0,  17, 10, 14, 7,  9,  17, 16, 13,
    0,  0,  7,  0,  4,  18, 0,  0,  8,  18, 9,  0,  0,  9,  11, 18, 0,  10, 0,
    12, 18, 0,  7,  19, 18, 0,  0,  7,  18, 4,  19, 0,  18, 8,  7,  30, 0,  18,
    8,  19, 9,  0,  18, 8,  19, 9,  0,  18, 9,  11, 19, 0,  10, 18, 0,  5,  0,
    10, 18, 0,  5,  0,  10, 18, 28, 9,  0,  10, 18, 11, 30, 0,  18, 5,  28, 8,
    0,  18, 5,  30, 9,  0,  18, 19, 0,  0,  0,  18, 4,  24, 0,  0,  18, 4,  26,
    0,  0,  19, 18, 7,  24, 0,  19, 18, 7,  25, 0,  19, 18, 20, 0,  0,  20, 18,
    7,  41, 0,  30, 18, 0,  2,  0,  18, 2,  11, 41, 0,  18, 2,  21, 9,  0,  32,
    18, 0,  1,  0,  32, 18, 27, 2,  0,  33, 18, 0,  1,  0,  18, 1,  28, 2,  0,
    18, 1,  28, 2,  0,  18, 1,  11, 3,  0,  19, 7,  20, 0,  0,  7,  19, 4,  20,
    0,  19, 8,  7,  2,  0,  19, 9,  7,  30, 0,  19, 9,  11, 20, 0,  19, 5,  30,
    8,  0,  19, 5,  2,  9,  0,  19, 7,  21, 0,  0,  19, 20, 18, 0,  0,  20, 19,
    7,  41, 0,  19, 2,  7,  3,  0,  19, 2,  41, 9,  0,  19, 1,  3,  9,  0,  19,
    1,  30, 2,  0,  20, 9,  7,  2,  0,  20, 5,  2,  8,  0,  20, 2,  41, 8,  0,
    21, 7,  41, 0,  0,  7,  21, 4,  41, 0,  21, 8,  7,  3,  0,  21, 8,  41, 9,
    0,  21, 8,  19, 2,  0,  21, 9,  11, 41, 0,  21, 5,  10, 41, 0,  19, 21, 41,
    18, 0,  18, 21, 41, 0,  0,  21, 2,  30, 41, 0,  27, 18, 9,  0,  0,  7,  27,
    4,  29, 0,  7,  27, 4,  28, 0,  27, 8,  29, 9,  0,  27, 8,  28, 9,  0,  27,
    9,  11, 29, 0,  27, 9,  28, 11, 0,  18, 27, 29, 0,  0,  18, 27, 28, 0,  0,
    19, 27, 29, 18, 0,  19, 27, 28, 18, 0,  10, 27, 12, 29, 0,  10, 27, 28, 12,
    0,  7,  30, 28, 0,  0,  28, 29, 0,  0,  0,  7,  28, 4,  30, 0,  7,  28, 18,
    9,  0,  28, 8,  30, 9,  0,  28, 9,  11, 30, 0,  28, 10, 12, 30, 0,  28, 5,
    30, 10, 0,  28, 18, 30, 0,  0,  28, 1,  30, 32, 0,  29, 7,  30, 0,  0,  7,
    29, 18, 9,  0,  7,  29, 4,  30, 0,  29, 8,  30, 9,  0,  29, 8,  30, 9,  0,
    29, 9,  11, 30, 0,  29, 10, 12, 30, 0,  29, 10, 27, 5,  0,  29, 5,  30, 10,
    0,  29, 18, 30, 0,  0,  29, 1,  30, 32, 0,  7,  30, 4,  2,  0,  30, 8,  2,
    9,  0,  30, 9,  7,  32, 0,  30, 9,  11, 2,  0,  30, 10, 33, 9,  0,  30, 5,
    10, 2,  0,  30, 11, 3,  0,  0,  30, 1,  32, 2,  0,  10, 2,  1,  9,  0,  2,
    8,  1,  0,  0,  7,  1,  2,  9,  0,  1,  8,  2,  5,  0,  10, 1,  32, 5,  0,
    10, 1,  33, 5,  0,  1,  2,  5,  0,  0,  1,  2,  34, 0,  0,  2,  9,  32, 0,
    0,  7,  32, 4,  1,  0,  7,  32, 11, 2,  0,  32, 8,  1,  9,  0,  32, 9,  11,
    1,  0,  32, 1,  35, 2,  0,  32, 11, 2,  1,  0,  33, 32, 0,  0,  0,  2,  9,
    33, 0,  0,  7,  33, 11, 2,  0,  7,  33, 30, 9,  0,  7,  33, 4,  1,  0,  33,
    8,  1,  9,  0,  33, 9,  11, 1,  0,  1,  8,  34, 0,  0,  7,  34, 1,  9,  0,
    34, 8,  1,  5,  0,  34, 9,  10, 1,  0,  10, 34, 1,  5,  9,  34, 2,  5,  0,
    0,  1,  9,  35, 0,  0,  7,  35, 4,  34, 0,  7,  35, 11, 1,  0,  7,  35, 32,
    9,  0,  35, 9,  11, 34, 0,  3,  41, 8,  0,  0,  7,  3,  41, 9,  0,  3,  8,
    2,  0,  0,  3,  8,  41, 5,  0,  3,  9,  10, 41, 0,  3,  9,  30, 2,  0,  3,
    2,  41, 1,  0,  29, 18, 23, 9,  0,  29, 18, 26, 11, 0,  7,  22, 4,  23, 0,
    7,  22, 18, 0,  0,  22, 8,  23, 9,  0,  22, 8,  11, 24, 0,  22, 9,  11, 23,
    0,  22, 18, 23, 0,  0,  22, 2,  30, 23, 0,  22, 1,  32, 23, 0,  22, 1,  33,
    23, 0,  23, 7,  24, 0,  0,  7,  23, 4,  24, 0,  7,  23, 4,  25, 0,  7,  23,
    4,  26, 0,  7,  23, 18, 0,  0,  23, 8,  9,  24, 0,  23, 8,  30, 18, 0,  23,
    8,  7,  18, 2,  23, 9,  11, 24, 0,  23, 9,  26, 11, 0,  23, 9,  30, 0,  0,
    10, 23, 12, 24, 0,  10, 23, 22, 5,  0,  23, 18, 0,  24, 0,  23, 18, 26, 0,
    0,  23, 19, 18, 24, 0,  24, 25, 0,  0,  0,  24, 25, 0,  0,  0,  24, 7,  21,
    0,  0,  7,  24, 4,  21, 0,  8,  24, 21, 9,  0,  8,  24, 18, 2,  0,  9,  24,
    11, 21, 0,  18, 24, 0,  21, 0,  19, 24, 18, 21, 0,  25, 7,  21, 0,  0,  7,
    25, 4,  21, 0,  7,  25, 7,  24, 0,  26, 7,  21, 0,  0,  26, 4,  41, 0,  0,
    26, 24, 0,  0,  0,  7,  26, 4,  21, 0,  7,  26, 7,  24, 0,  26, 8,  21, 9,
    0,  26, 8,  18, 2,  0,  26, 9,  11, 21, 0,  26, 9,  7,  18, 2,  26, 10, 18,
    2,  9,  26, 10, 12, 21, 0,  26, 5,  18, 1,  0,  26, 18, 0,  21, 0,  15, 2,
    14, 30, 0,  15, 18, 14, 0,  0,  36, 13, 18, 0,  0,  7,  36, 4,  37, 0,  36,
    8,  37, 9,  0,  36, 9,  11, 37, 0,  37, 13, 19, 0,  0,  7,  37, 13, 18, 0,
    7,  37, 4,  38, 0,  37, 8,  38, 9,  0,  37, 8,  14, 19, 0,  37, 8,  13, 30,
    0,  37, 9,  11, 38, 0,  37, 10, 12, 38, 0,  37, 5,  14, 30, 0,  11, 37, 14,
    0,  0,  37, 19, 38, 18, 0,  7,  9,  11, 0,  0,  7,  5,  10, 0,  0,  12, 9,
    0,  0,  0,  0,  7,  18, 0,  0,  18, 22, 0,  0,  0,  30, 7,  2,  0,  0};
  const int nuv[NUM_GAS_REACTIONS * 5] = {
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  1, 0, 0, -2, 1,  1, 0, 0, -1, 2,  0, 0, 0, -1, 2,  0, 0, 0,
    -1, -1, 1, 0, 0, -2, 1,  0, 0, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -2, 1,  2, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  0, 0, 0, -2, -1, 2, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 1,
    -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -2, 1,  1, 0, 0, -2, 1,  1, 0, 0, -2, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 2, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  1, 0, 0, -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 0, 0, -1, 1,  0, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 2,  1, 0, 0, -2, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -2, 1,  1, 1, 0, -1, 1,  0, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, 1,  1, 0, 0, -1, -1, 1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 2, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 1, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  0, 0, 0, -1, 1,  0, 0, 0, -1, 1,  1, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, 1,  1, 0, 0, -1, 1,  1, 0, 0, -1, 1,  0, 0, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 1, -1, -1, 1, 1, 1, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, 1,  1, 0, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0,
    -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 1, 0, -1, -1, 1, 0, 0,
    -1, -1, 1, 0, 0, -1, 2,  0, 0, 0, -1, 1,  1, 0, 0, -2, 1,  0, 0, 0,
    -1, 1,  1, 0, 0};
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
  amrex::Real c[42]; // temporary storage
  amrex::Real PORT =
    1e6 * P / (8.31446261815324e+07 * T); // 1e6 * P/RT so c goes to SI units

  // Compute conversion, see Eq 10
  for (int id = 0; id < 42; ++id) {
    c[id] = x[id] * PORT;
  }

  // convert to chemkin units
  progressRateFR(q_f, q_r, c, T);

  // convert to chemkin units
  for (int id = 0; id < 281; ++id) {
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
  amrex::Real g_RT[42];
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
  ename[4] = "He";
  ename[5] = "Ar";
}

// Returns the vector of strings of species names
void
CKSYMS_STR(amrex::Vector<std::string>& kname)
{
  kname.resize(42);
  kname[0] = "NH3";
  kname[1] = "NO2";
  kname[2] = "NO";
  kname[3] = "N2O";
  kname[4] = "H2";
  kname[5] = "O2";
  kname[6] = "O3";
  kname[7] = "H";
  kname[8] = "O";
  kname[9] = "OH";
  kname[10] = "HO2";
  kname[11] = "H2O";
  kname[12] = "H2O2";
  kname[13] = "CO";
  kname[14] = "CO2";
  kname[15] = "HOCO";
  kname[16] = "CH2O";
  kname[17] = "HCO";
  kname[18] = "NH2";
  kname[19] = "NH";
  kname[20] = "N";
  kname[21] = "NNH";
  kname[22] = "N2H4";
  kname[23] = "N2H3";
  kname[24] = "tHNNH";
  kname[25] = "cHNNH";
  kname[26] = "H2NN";
  kname[27] = "NH2OH";
  kname[28] = "H2NO";
  kname[29] = "HNOH";
  kname[30] = "HNO";
  kname[31] = "HON";
  kname[32] = "HONO";
  kname[33] = "HNO2";
  kname[34] = "NO3";
  kname[35] = "HONO2";
  kname[36] = "H2NCO";
  kname[37] = "HNCO";
  kname[38] = "NCO";
  kname[39] = "AR";
  kname[40] = "HE";
  kname[41] = "N2";
}

// the chemistry Jacobian (with precond its approximation) at 1500 K and uniform
// concentrations, whose nonzeros are the sparsity pattern
namespace {
AMREX_NO_INLINE amrex::GpuArray<amrex::Real, 1849>
sparsity_jacobian(const int consP, const bool precond)
{
  amrex::GpuArray<amrex::Real, 1849> Jac = {0.0};
  amrex::GpuArray<amrex::Real, 42> conc = {0.0};
  for (int n = 0; n < 42; n++) {
    conc[n] = 1.0 / 42.000000;
  }
  if (precond) {
    aJacobian_precond(Jac.data(), conc.data(), 1500.0, consP);
  } else {
    aJacobian(Jac.data(), conc.data(), 1500.0, consP);
  }
  // the LMR-R rates through the effective pressure, in every column
  if (!precond) {
    const int lmrr_rows[11] = {0, 2, 5, 7, 9, 10, 11, 12, 18, 22, 30};
    for (int k = 0; k < 42; ++k) {
      for (const int m : lmrr_rows) {
        Jac[43 * k + m] = 1.0;
      }
    }
  }
  // the PLOG rates through the pressure, in every column
  if (!precond && consP == 0) {
    const int plog_rows[15] = {2,  4,  7,  9,  11, 13, 14, 15,
                               16, 17, 28, 29, 30, 32, 33};
    for (int k = 0; k < 42; ++k) {
      for (const int m : plog_rows) {
        Jac[43 * k + m] = 1.0;
      }
    }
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
  for (int k = 0; k < 43; k++) {
    for (int l = 0; l < 43; l++) {
      if (Jac[43 * k + l] != 0.0) {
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
  for (int k = 0; k < 43; k++) {
    for (int l = 0; l < 43; l++) {
      if (k == l) {
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[43 * k + l] != 0.0) {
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
  for (int k = 0; k < 43; k++) {
    for (int l = 0; l < 43; l++) {
      if (k == l) {
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[43 * k + l] != 0.0) {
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
    int offset_row = nc * 43;
    int offset_col = nc * 43;
    for (int k = 0; k < 43; k++) {
      for (int l = 0; l < 43; l++) {
        if (Jac[43 * k + l] != 0.0) {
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
      int offset = nc * 43;
      for (int l = 0; l < 43; l++) {
        for (int k = 0; k < 43; k++) {
          if (Jac[43 * k + l] != 0.0) {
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
      int offset = nc * 43;
      for (int l = 0; l < 43; l++) {
        for (int k = 0; k < 43; k++) {
          if (Jac[43 * k + l] != 0.0) {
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
      int offset = nc * 43;
      for (int l = 0; l < 43; l++) {
        for (int k = 0; k < 43; k++) {
          if (k == l) {
            colVals[nJdata_tmp - 1] = l + 1 + offset;
            nJdata_tmp = nJdata_tmp + 1;
          } else {
            if (Jac[43 * k + l] != 0.0) {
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
      int offset = nc * 43;
      for (int l = 0; l < 43; l++) {
        for (int k = 0; k < 43; k++) {
          if (k == l) {
            colVals[nJdata_tmp] = l + offset;
            nJdata_tmp = nJdata_tmp + 1;
          } else {
            if (Jac[43 * k + l] != 0.0) {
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
  for (int k = 0; k < 43; k++) {
    for (int l = 0; l < 43; l++) {
      if (k == l) {
        rowVals[nJdata_tmp] = l;
        indx[nJdata_tmp] = 43 * k + l;
        nJdata_tmp = nJdata_tmp + 1;
      } else {
        if (Jac[43 * k + l] != 0.0) {
          rowVals[nJdata_tmp] = l;
          indx[nJdata_tmp] = 43 * k + l;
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
    for (int l = 0; l < 43; l++) {
      for (int k = 0; k < 43; k++) {
        if (k == l) {
          colVals[nJdata_tmp - 1] = l + 1;
          nJdata_tmp = nJdata_tmp + 1;
        } else {
          if (Jac[43 * k + l] != 0.0) {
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
    for (int l = 0; l < 43; l++) {
      for (int k = 0; k < 43; k++) {
        if (k == l) {
          colVals[nJdata_tmp] = l;
          nJdata_tmp = nJdata_tmp + 1;
        } else {
          if (Jac[43 * k + l] != 0.0) {
            colVals[nJdata_tmp] = k;
            nJdata_tmp = nJdata_tmp + 1;
          }
        }
      }
      rowPtr[l + 1] = nJdata_tmp;
    }
  }
}
