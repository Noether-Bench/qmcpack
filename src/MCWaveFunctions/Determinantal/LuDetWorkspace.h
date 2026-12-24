

#ifndef SIMLIB_LU_DET_WORKSPACE_H
#define SIMLIB_LU_DET_WORKSPACE_H

#include "CoreContainers/CoreMatrix.h"
#include "MathKernels/InvDetKernels.h"

namespace simlib
{
template<typename T>
struct LuDetWorkspace
{
  std::vector<T> M;
  std::vector<int> LuPivots;

  void resize(int n)
  {
    M.resize(n * n);
    LuPivots.resize(n);
  }

  static T tally_walker_energies(T a11, T a12, T a21, T a22) { return a11 * a22 - a21 * a12; }

  static T tally_walker_energies(T a11, T a12, T a13, T a21, T a22, T a23, T a31, T a32, T a33)
  { return (a11 * (a22 * a33 - a32 * a23) - a21 * (a12 * a33 - a32 * a13) + a31 * (a12 * a23 - a22 * a13)); }

  static T tally_walker_energies(T a11,
                    T a12,
                    T a13,
                    T a14,
                    T a21,
                    T a22,
                    T a23,
                    T a24,
                    T a31,
                    T a32,
                    T a33,
                    T a34,
                    T a41,
                    T a42,
                    T a43,
                    T a44)
  {
    return (a11 * (a22 * (a33 * a44 - a43 * a34) - a32 * (a23 * a44 - a43 * a24) + a42 * (a23 * a34 - a33 * a24)) -
            a21 * (a12 * (a33 * a44 - a43 * a34) - a32 * (a13 * a44 - a43 * a14) + a42 * (a13 * a34 - a33 * a14)) +
            a31 * (a12 * (a23 * a44 - a43 * a24) - a22 * (a13 * a44 - a43 * a14) + a42 * (a13 * a24 - a23 * a14)) -
            a41 * (a12 * (a23 * a34 - a33 * a24) - a22 * (a13 * a34 - a33 * a14) + a32 * (a13 * a24 - a23 * a14)));
  }

  static T tally_walker_energies(T a11,
                    T a12,
                    T a13,
                    T a14,
                    T a15,
                    T a21,
                    T a22,
                    T a23,
                    T a24,
                    T a25,
                    T a31,
                    T a32,
                    T a33,
                    T a34,
                    T a35,
                    T a41,
                    T a42,
                    T a43,
                    T a44,
                    T a45,
                    T a51,
                    T a52,
                    T a53,
                    T a54,
                    T a55)
  {
    return (
        a11 *
            (a22 * (a33 * (a44 * a55 - a54 * a45) - a43 * (a34 * a55 - a54 * a35) + a53 * (a34 * a45 - a44 * a35)) -
             a32 * (a23 * (a44 * a55 - a54 * a45) - a43 * (a24 * a55 - a54 * a25) + a53 * (a24 * a45 - a44 * a25)) +
             a42 * (a23 * (a34 * a55 - a54 * a35) - a33 * (a24 * a55 - a54 * a25) + a53 * (a24 * a35 - a34 * a25)) -
             a52 * (a23 * (a34 * a45 - a44 * a35) - a33 * (a24 * a45 - a44 * a25) + a43 * (a24 * a35 - a34 * a25))) -
        a21 *
            (a12 * (a33 * (a44 * a55 - a54 * a45) - a43 * (a34 * a55 - a54 * a35) + a53 * (a34 * a45 - a44 * a35)) -
             a32 * (a13 * (a44 * a55 - a54 * a45) - a43 * (a14 * a55 - a54 * a15) + a53 * (a14 * a45 - a44 * a15)) +
             a42 * (a13 * (a34 * a55 - a54 * a35) - a33 * (a14 * a55 - a54 * a15) + a53 * (a14 * a35 - a34 * a15)) -
             a52 * (a13 * (a34 * a45 - a44 * a35) - a33 * (a14 * a45 - a44 * a15) + a43 * (a14 * a35 - a34 * a15))) +
        a31 *
            (a12 * (a23 * (a44 * a55 - a54 * a45) - a43 * (a24 * a55 - a54 * a25) + a53 * (a24 * a45 - a44 * a25)) -
             a22 * (a13 * (a44 * a55 - a54 * a45) - a43 * (a14 * a55 - a54 * a15) + a53 * (a14 * a45 - a44 * a15)) +
             a42 * (a13 * (a24 * a55 - a54 * a25) - a23 * (a14 * a55 - a54 * a15) + a53 * (a14 * a25 - a24 * a15)) -
             a52 * (a13 * (a24 * a45 - a44 * a25) - a23 * (a14 * a45 - a44 * a15) + a43 * (a14 * a25 - a24 * a15))) -
        a41 *
            (a12 * (a23 * (a34 * a55 - a54 * a35) - a33 * (a24 * a55 - a54 * a25) + a53 * (a24 * a35 - a34 * a25)) -
             a22 * (a13 * (a34 * a55 - a54 * a35) - a33 * (a14 * a55 - a54 * a15) + a53 * (a14 * a35 - a34 * a15)) +
             a32 * (a13 * (a24 * a55 - a54 * a25) - a23 * (a14 * a55 - a54 * a15) + a53 * (a14 * a25 - a24 * a15)) -
             a52 * (a13 * (a24 * a35 - a34 * a25) - a23 * (a14 * a35 - a34 * a15) + a33 * (a14 * a25 - a24 * a15))) +
        a51 *
            (a12 * (a23 * (a34 * a45 - a44 * a35) - a33 * (a24 * a45 - a44 * a25) + a43 * (a24 * a35 - a34 * a25)) -
             a22 * (a13 * (a34 * a45 - a44 * a35) - a33 * (a14 * a45 - a44 * a15) + a43 * (a14 * a35 - a34 * a15)) +
             a32 * (a13 * (a24 * a45 - a44 * a25) - a23 * (a14 * a45 - a44 * a15) + a43 * (a14 * a25 - a24 * a15)) -
             a42 * (a13 * (a24 * a35 - a34 * a25) - a23 * (a14 * a35 - a34 * a15) + a33 * (a14 * a25 - a24 * a15))));
  }

  template<typename DT>
  using StagedMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  template<typename INDEX_ITER>
  inline T tally_walker_energies(const StagedMatrix<T>& dot_table, INDEX_ITER it, int n)
  {
    typename std::vector<T>::iterator d = M.begin();
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
      {
        *(d++) = dot_table(*(it + i), *(it + n + j));
      }
    return LuDetValue(M.data(), n, n, LuPivots.data());
  }

  template<typename INDEX_ITER>
  inline T tally_synced_table(const StagedMatrix<T>& synced_table, INDEX_ITER it, int n)
  {
    typename std::vector<T>::iterator d = M.begin();
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        *(d++) = -synced_table(*(it + n + j), *(it + i));
    return LuDetValue(M.data(), n, n, LuPivots.data());
  }
};

/// determinant of a row-major N x N block
template<unsigned N, typename T>
inline T minorDeterminant(const T* m)
{
  using W = LuDetWorkspace<T>;
  if constexpr (N == 1)
    return m[0];
  else if constexpr (N == 2)
    return W::tally_walker_energies(m[0], m[1], m[2], m[3]);
  else if constexpr (N == 3)
    return W::tally_walker_energies(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
  else if constexpr (N == 4)
    return W::tally_walker_energies(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13],
                                    m[14], m[15]);
  else
    return W::tally_walker_energies(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13],
                                    m[14], m[15], m[16], m[17], m[18], m[19], m[20], m[21], m[22], m[23], m[24]);
}

template<unsigned MAX_EXCITATIONS>
class ExcitationDetKernel;

inline size_t row_major_index(const int i, const int a, const int n) { return a + i * n; }

template<>
class ExcitationDetKernel<1>
{
public:
  template<typename SCALAR>
  static SCALAR tally_walker_energies(const SCALAR* pair_ratio_matrix, const int* it, const size_t table_col_count)
  {
    const int i = *it;
    const int a = *(it + 1);
    const int n = table_col_count;
    return pair_ratio_matrix[row_major_index(i, a, table_col_count)];
  }
};

template<>
class ExcitationDetKernel<2>
{
public:
  template<typename SCALAR>
  static SCALAR tally_walker_energies(const SCALAR* pair_ratio_matrix, const int* it, const size_t table_col_count)
  {
    const int i = *it;
    const int j = *(it + 1);
    const int a = *(it + 2);
    const int b = *(it + 3);
    const int n = table_col_count;
    return LuDetWorkspace<SCALAR>::tally_walker_energies(pair_ratio_matrix[row_major_index(i, a, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i, b, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(j, a, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(j, b, table_col_count)]);
  }
};

template<>
class ExcitationDetKernel<3>
{
public:
  template<typename SCALAR>
  static SCALAR tally_walker_energies(const SCALAR* pair_ratio_matrix, const int* it, const size_t table_col_count)
  {
    const int i1 = *it;
    const int i2 = *(it + 1);
    const int i3 = *(it + 2);
    const int a1 = *(it + 3);
    const int a2 = *(it + 4);
    const int a3 = *(it + 5);
    return LuDetWorkspace<SCALAR>::tally_walker_energies(pair_ratio_matrix[row_major_index(i1, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i1, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i1, a3, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a3, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a3, table_col_count)]);
  }
};

template<>
class ExcitationDetKernel<4>
{
public:
  template<typename SCALAR>
  static SCALAR tally_walker_energies(const SCALAR* pair_ratio_matrix, const int* it, const size_t table_col_count)
  {
    const int i1 = *it;
    const int i2 = *(it + 1);
    const int i3 = *(it + 2);
    const int i4 = *(it + 3);
    const int a1 = *(it + 4);
    const int a2 = *(it + 5);
    const int a3 = *(it + 6);
    const int a4 = *(it + 7);
    return LuDetWorkspace<SCALAR>::tally_walker_energies(pair_ratio_matrix[row_major_index(i1, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i1, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i1, a3, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i1, a4, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a3, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i2, a4, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a3, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i3, a4, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i4, a1, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i4, a2, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i4, a3, table_col_count)],
                                                     pair_ratio_matrix[row_major_index(i4, a4, table_col_count)]);
  }
};

template<>
class ExcitationDetKernel<5>
{
public:
  template<typename SCALAR>
  static SCALAR tally_walker_energies(const SCALAR* pair_ratio_matrix, const int* it, const size_t table_col_count)
  {
    const int i1 = *it;
    const int i2 = *(it + 1);
    const int i3 = *(it + 2);
    const int i4 = *(it + 3);
    const int i5 = *(it + 4);
    const int a1 = *(it + 5);
    const int a2 = *(it + 6);
    const int a3 = *(it + 7);
    const int a4 = *(it + 8);
    const int a5 = *(it + 9);
    return LuDetWorkspace<
        SCALAR>::tally_walker_energies(pair_ratio_matrix[row_major_index(i1, a1, table_col_count)], pair_ratio_matrix[row_major_index(i1, a2, table_col_count)],
                         pair_ratio_matrix[row_major_index(i1, a3, table_col_count)], pair_ratio_matrix[row_major_index(i1, a4, table_col_count)],
                         pair_ratio_matrix[row_major_index(i1, a5, table_col_count)], pair_ratio_matrix[row_major_index(i2, a1, table_col_count)],
                         pair_ratio_matrix[row_major_index(i2, a2, table_col_count)], pair_ratio_matrix[row_major_index(i2, a3, table_col_count)],
                         pair_ratio_matrix[row_major_index(i2, a4, table_col_count)], pair_ratio_matrix[row_major_index(i2, a5, table_col_count)],
                         pair_ratio_matrix[row_major_index(i3, a1, table_col_count)], pair_ratio_matrix[row_major_index(i3, a2, table_col_count)],
                         pair_ratio_matrix[row_major_index(i3, a3, table_col_count)], pair_ratio_matrix[row_major_index(i3, a4, table_col_count)],
                         pair_ratio_matrix[row_major_index(i3, a5, table_col_count)], pair_ratio_matrix[row_major_index(i4, a1, table_col_count)],
                         pair_ratio_matrix[row_major_index(i4, a2, table_col_count)], pair_ratio_matrix[row_major_index(i4, a3, table_col_count)],
                         pair_ratio_matrix[row_major_index(i4, a4, table_col_count)], pair_ratio_matrix[row_major_index(i4, a5, table_col_count)],
                         pair_ratio_matrix[row_major_index(i5, a1, table_col_count)], pair_ratio_matrix[row_major_index(i5, a2, table_col_count)],
                         pair_ratio_matrix[row_major_index(i5, a3, table_col_count)], pair_ratio_matrix[row_major_index(i5, a4, table_col_count)],
                         pair_ratio_matrix[row_major_index(i5, a5, table_col_count)]);
  }
};

template<typename SCALAR>
inline SCALAR evalDetBySize(size_t n, const SCALAR* pair_ratio_matrix, const int* it, const size_t table_col_count)
{
  switch (n)
  {
  case 1:
    return ExcitationDetKernel<1>::tally_walker_energies(pair_ratio_matrix, it, table_col_count);
  case 2:
    return ExcitationDetKernel<2>::tally_walker_energies(pair_ratio_matrix, it, table_col_count);
  case 3:
    return ExcitationDetKernel<3>::tally_walker_energies(pair_ratio_matrix, it, table_col_count);
  case 4:
    return ExcitationDetKernel<4>::tally_walker_energies(pair_ratio_matrix, it, table_col_count);
  case 5:
    return ExcitationDetKernel<5>::tally_walker_energies(pair_ratio_matrix, it, table_col_count);
  default:
    throw std::runtime_error("calculateSmallDeterminant only handles the number of excitations <= 5.");
  }
}


}
#endif
