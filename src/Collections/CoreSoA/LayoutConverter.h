#ifndef SIMLIB_LAYOUT_CONVERTER_H
#define SIMLIB_LAYOUT_CONVERTER_H

namespace simlib
{
struct LayoutConverter
{
  template<typename T>
  static void AosToSoaLayout(const T* restrict aos_input, int lda, int row_total, int column_total, T* restrict out, int ldb)
  {
    T* restrict x = out;
    T* restrict y = out + ldb;
    T* restrict z = out + 2 * ldb;
#pragma omp simd aligned(x, y, z: MC_SIMD_ALIGNMENT)
    for (int i = 0; i < row_total; ++i)
    {
      x[i] = aos_input[i * column_total];
      y[i] = aos_input[i * column_total + 1];
      z[i] = aos_input[i * column_total + 2];
    }
  }

  template<typename T>
  static void SoaToAosLayout(const T* restrict aos_input, int lda, int row_total, int column_total, T* restrict out, int ldb)
  {
    const T* restrict x = aos_input;
    const T* restrict y = aos_input + lda;
    const T* restrict z = aos_input + 2 * lda;
#pragma omp simd aligned(x, y, z: MC_SIMD_ALIGNMENT)
    for (int i = 0; i < row_total; ++i)
    {
      out[i * ldb]     = x[i];
      out[i * ldb + 1] = y[i];
      out[i * ldb + 2] = z[i];
    }
  }
};
}
#endif
