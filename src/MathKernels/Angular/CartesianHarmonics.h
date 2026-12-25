



#ifndef SIMLIB_CARTESIAN_HARMONICS_H
#define SIMLIB_CARTESIAN_HARMONICS_H

#include <array>
#include <cstdint>
#include <stdexcept>
#include "CoreSoA/SoaStorage.h"
#include "CoreContainers/CoreArray.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
template<class T>
class CartesianHarmonics
{
private:
  using value_type     = T;
  using grad_hess_type       = FixedVector<FullTensor<T, 3>, 3>;
  using DeviceVector  = Vector<T, PageLockedMappedAllocator<T>>;
  using DeviceArray2D = NdArray<T, 2, PageLockedMappedAllocator<T>>;
  using DeviceArray3D = NdArray<T, 3, PageLockedMappedAllocator<T>>;
  using DeviceArray4D = NdArray<T, 4, PageLockedMappedAllocator<T>>;

  struct MonomialPowers
  {
    T x[6];
    T y[6];
    T z[6];
  };

  int MaxAngular;
  const std::shared_ptr<DeviceVector> norm_scale_ptr_;
  DeviceVector& normalization_;
  SoaStorage<T, 20> harmonicStore;

public:
  explicit CartesianHarmonics(const int angular_max, bool with_sign = false);

  auto& getHarmonicStore() const { return harmonicStore; }

  static MonomialPowers monomial_powers(T x, T y, T z);

  static void fill_shell_values(int l, const MonomialPowers& p, T* restrict XYZ);

  static void fill_shell_derivatives(int l,
                                     const MonomialPowers& p,
                                     T* restrict gr0,
                                     T* restrict gr1,
                                     T* restrict gr2,
                                     T* restrict lap);

  static void evaluate_unnormalized(T x, T y, T z, T* XYZ, int max_l);

  static void apply_normalization(T* restrict XYZ, const T* restrict scale, size_t count);

  static void clear_derivatives(T* restrict values, size_t plane_stride, size_t count);

  static void evaluateVdl_impl(T x,
                               T y,
                               T z,
                               T* restrict XYZ,
                               T* restrict gr0,
                               T* restrict gr1,
                               T* restrict gr2,
                               T* restrict lap,
                               int max_l,
                               const T* norm_scale,
                               int norm_count);
  inline void sumPairValues(T x, T y, T z, T* XYZ) const
  {
    evaluate_unnormalized(x, y, z, XYZ, MaxAngular);
    apply_normalization(XYZ, normalization_.data(), harmonicStore.size());
  }

  inline void sumPairValues(T x, T y, T z, T* XYZ)
  {
    evaluate_unnormalized(x, y, z, XYZ, MaxAngular);
    apply_normalization(XYZ, normalization_.data(), harmonicStore.size());
  }

  inline void sumPairValues(T x, T y, T z) { sumPairValues(x, y, z, harmonicStore.data(0)); }

  inline void batched_evaluateValues(const DeviceArray3D& xyz, DeviceArray3D& XYZ) const
  {
    const size_t electronTotal = xyz.size(0);
    const size_t ImagesPerElec  = xyz.size(1);
    assert(xyz.size(2) == 3);

    assert(XYZ.size(0) == electronTotal);
    assert(XYZ.size(1) == ImagesPerElec);
    const size_t Nlm = XYZ.size(2);

    size_t nR = electronTotal * ImagesPerElec;

    auto* coord_ptr          = xyz.offload_pointer();
    auto* harm_ptr          = XYZ.offload_pointer();
    auto* norm_scale_ptr = normalization_.offload_pointer();

    #pragma omp target teams distribute parallel for \
        is_device_ptr(norm_scale_ptr, coord_ptr, harm_ptr)
    for (std::uint32_t ir = 0; ir < nR; ir++)
    {
      const T* point = coord_ptr + 3 * ir;
      T* values      = harm_ptr + ir * Nlm;
      evaluate_unnormalized(-point[0], -point[1], -point[2], values, MaxAngular);
      apply_normalization(values, norm_scale_ptr, Nlm);
    }
  }

  inline void batched_evaluateVdl(const DeviceArray3D& xyz, DeviceArray4D& harm_vdl) const
  {
    const size_t electronTotal = xyz.size(0);
    const size_t ImagesPerElec  = xyz.size(1);
    assert(xyz.size(2) == 3);

    assert(harm_vdl.size(0) == 5);
    assert(harm_vdl.size(1) == electronTotal);
    assert(harm_vdl.size(2) == ImagesPerElec);
    const size_t Nlm = harm_vdl.size(3);
    assert(normalization_.size() == Nlm);

    size_t nR     = electronTotal * ImagesPerElec;
    size_t offset = Nlm * nR;

    auto* coord_ptr          = xyz.offload_pointer();
    auto* harm_vdl_ptr      = harm_vdl.offload_pointer();
    auto* norm_scale_ptr = normalization_.offload_pointer();

    #pragma omp target teams distribute parallel for \
        is_device_ptr(norm_scale_ptr, coord_ptr, harm_vdl_ptr)
    for (std::uint32_t ir = 0; ir < nR; ir++)
    {
      const T* point = coord_ptr + 3 * ir;
      T* values      = harm_vdl_ptr + ir * Nlm;
      T* dx_row      = values + offset;
      T* dy_row      = values + offset * 2;
      T* dz_row      = values + offset * 3;
      T* d2_row      = values + offset * 4;
      clear_derivatives(values, offset, Nlm);
      evaluateVdl_impl(-point[0], -point[1], -point[2], values, dx_row, dy_row, dz_row, d2_row, MaxAngular, norm_scale_ptr, Nlm);
      for (size_t i = 0; i < Nlm; i++)
        d2_row[i] = -d2_row[i];
    }
  }

  void evaluateVdl(T x, T y, T z);

  void evaluateVDH(T x, T y, T z);

  void evaluateVDHDH(T x, T y, T z);
  inline int index(int l, int m) const { return (l * (l + 1)) + m; }

  inline const T* operator[](size_t axis_coord) const { return harmonicStore.data(axis_coord); }

  inline size_t size() const { return harmonicStore.size(); }

  inline int max_l() const { return MaxAngular; }

  inline std::array<int, 3> getExponents(int n);

  int DoubleFactorial(int num) { return (num < 2) ? 1 : num * DoubleFactorial(num - 2); }
};

template<class T>
CartesianHarmonics<T>::CartesianHarmonics(const int angular_max, bool with_sign)
    : MaxAngular(angular_max), norm_scale_ptr_(std::make_shared<DeviceVector>()), normalization_(*norm_scale_ptr_)

{
  if (MaxAngular > 6)
    throw std::runtime_error("CartesianTensor can't handle MaxAngular > 6.\n");

  int component_total = 0;
  for (int i = 0; i <= MaxAngular; i++)
    component_total += (i + 1) * (i + 2) / 2;
  harmonicStore.resize(component_total);
  normalization_.resize(component_total, 1);
  int p = 0;
  const double pi = 4.0 * std::atan(1.0);
  for (int l = 0; l <= MaxAngular; l++)
  {
    int n = (l + 1) * (l + 2) / 2;
    for (int k = 0; k < n; k++)
    {
      const auto [a, b, c] = getExponents(p);
      double L = static_cast<T>(l);
      double AngularNorm =
          std::pow(2, L + 1) * std::sqrt(2.0 / static_cast<double>(DoubleFactorial(2 * l + 1))) * std::pow(2.0 / pi, 0.25);
      normalization_[p++] = static_cast<T>(
          std::pow(2.0 / pi, 0.75) * std::pow(4.0, 0.5 * (a + b + c)) *
          std::sqrt(1.0 /
                    static_cast<double>((DoubleFactorial(2 * a - 1) * DoubleFactorial(2 * b - 1) * DoubleFactorial(2 * c - 1)))) /
          AngularNorm);
    }
  }
  normalization_.syncToDevice();
}

template<class T>
void CartesianHarmonics<T>::evaluateVdl(T x, T y, T z)
{
  constexpr T cnil(0);
  harmonicStore = cnil;
  evaluateVdl_impl(x, y, z, harmonicStore.data(0), harmonicStore.data(1), harmonicStore.data(2), harmonicStore.data(3), harmonicStore.data(4), MaxAngular,
                   normalization_.data(), normalization_.size());
}

#pragma omp declare target
template<class T>
typename CartesianHarmonics<T>::MonomialPowers CartesianHarmonics<T>::monomial_powers(T x, T y, T z)
{
  MonomialPowers p;
  p.x[0] = p.y[0] = p.z[0] = 1;
  p.x[1] = x;
  p.y[1] = y;
  p.z[1] = z;
  for (int n = 2; n < 6; n++)
  {
    p.x[n] = p.x[n - 1] * x;
    p.y[n] = p.y[n - 1] * y;
    p.z[n] = p.z[n - 1] * z;
  }
  return p;
}

template<class T>
void CartesianHarmonics<T>::fill_shell_values(int l, const MonomialPowers& p, T* restrict XYZ)
{
  switch (l)
  {
  case 0:
    XYZ[0] = 1;
    break;
  case 1:
    XYZ[1] = p.x[1];
    XYZ[2] = p.y[1];
    XYZ[3] = p.z[1];
    break;
  case 2:
    XYZ[4] = p.x[2];
    XYZ[5] = p.y[2];
    XYZ[6] = p.z[2];
    XYZ[7] = p.x[1] * p.y[1];
    XYZ[8] = p.x[1] * p.z[1];
    XYZ[9] = p.y[1] * p.z[1];
    break;
  case 3:
    XYZ[10] = p.x[3];
    XYZ[11] = p.y[3];
    XYZ[12] = p.z[3];
    XYZ[13] = p.x[2] * p.y[1];
    XYZ[14] = p.x[2] * p.z[1];
    XYZ[15] = p.x[1] * p.y[2];
    XYZ[16] = p.y[2] * p.z[1];
    XYZ[17] = p.x[1] * p.z[2];
    XYZ[18] = p.y[1] * p.z[2];
    XYZ[19] = p.x[1] * p.y[1] * p.z[1];
    break;
  case 4:
    XYZ[20] = p.x[4];
    XYZ[21] = p.y[4];
    XYZ[22] = p.z[4];
    XYZ[23] = p.x[3] * p.y[1];
    XYZ[24] = p.x[3] * p.z[1];
    XYZ[25] = p.x[1] * p.y[3];
    XYZ[26] = p.y[3] * p.z[1];
    XYZ[27] = p.x[1] * p.z[3];
    XYZ[28] = p.y[1] * p.z[3];
    XYZ[29] = p.x[2] * p.y[2];
    XYZ[30] = p.x[2] * p.z[2];
    XYZ[31] = p.y[2] * p.z[2];
    XYZ[32] = p.x[2] * p.y[1] * p.z[1];
    XYZ[33] = p.x[1] * p.y[2] * p.z[1];
    XYZ[34] = p.x[1] * p.y[1] * p.z[2];
    break;
  case 5:
    XYZ[35] = p.x[1] * p.x[4];
    XYZ[36] = p.y[1] * p.y[4];
    XYZ[37] = p.z[1] * p.z[4];
    XYZ[38] = p.x[4] * p.y[1];
    XYZ[39] = p.x[4] * p.z[1];
    XYZ[40] = p.x[1] * p.y[4];
    XYZ[41] = p.y[4] * p.z[1];
    XYZ[42] = p.x[1] * p.z[4];
    XYZ[43] = p.y[1] * p.z[4];
    XYZ[44] = p.x[3] * p.y[2];
    XYZ[45] = p.x[3] * p.z[2];
    XYZ[46] = p.x[2] * p.y[3];
    XYZ[47] = p.y[3] * p.z[2];
    XYZ[48] = p.x[2] * p.z[3];
    XYZ[49] = p.y[2] * p.z[3];
    XYZ[50] = p.x[3] * p.y[1] * p.z[1];
    XYZ[51] = p.x[1] * p.y[3] * p.z[1];
    XYZ[52] = p.x[1] * p.y[1] * p.z[3];
    XYZ[53] = p.x[2] * p.y[2] * p.z[1];
    XYZ[54] = p.x[2] * p.y[1] * p.z[2];
    XYZ[55] = p.x[1] * p.y[2] * p.z[2];
    break;
  case 6:
    XYZ[56] = p.x[1] * p.x[5];
    XYZ[57] = p.y[1] * p.y[5];
    XYZ[58] = p.z[1] * p.z[5];
    XYZ[59] = p.x[1] * p.x[4] * p.y[1];
    XYZ[60] = p.x[1] * p.x[4] * p.z[1];
    XYZ[61] = p.x[1] * p.y[1] * p.y[4];
    XYZ[62] = p.y[1] * p.y[4] * p.z[1];
    XYZ[63] = p.x[1] * p.z[1] * p.z[4];
    XYZ[64] = p.y[1] * p.z[1] * p.z[4];
    XYZ[65] = p.x[4] * p.y[2];
    XYZ[66] = p.x[4] * p.z[2];
    XYZ[67] = p.x[2] * p.y[4];
    XYZ[68] = p.y[4] * p.z[2];
    XYZ[69] = p.x[2] * p.z[4];
    XYZ[70] = p.y[2] * p.z[4];
    XYZ[71] = p.x[4] * p.y[1] * p.z[1];
    XYZ[72] = p.x[1] * p.y[4] * p.z[1];
    XYZ[73] = p.x[1] * p.y[1] * p.z[4];
    XYZ[74] = p.x[3] * p.y[3];
    XYZ[75] = p.x[3] * p.z[3];
    XYZ[76] = p.y[3] * p.z[3];
    XYZ[77] = p.x[3] * p.y[2] * p.z[1];
    XYZ[78] = p.x[3] * p.y[1] * p.z[2];
    XYZ[79] = p.x[2] * p.y[3] * p.z[1];
    XYZ[80] = p.x[1] * p.y[3] * p.z[2];
    XYZ[81] = p.x[2] * p.y[1] * p.z[3];
    XYZ[82] = p.x[1] * p.y[2] * p.z[3];
    XYZ[83] = p.x[2] * p.y[2] * p.z[2];
    break;
  }
}

template<class T>
void CartesianHarmonics<T>::fill_shell_derivatives(int l,
                                                   const MonomialPowers& p,
                                                   T* restrict gr0,
                                                   T* restrict gr1,
                                                   T* restrict gr2,
                                                   T* restrict lap)
{
  switch (l)
  {
  case 1:
    gr0[1] = 1;
    gr1[2] = 1;
    gr2[3] = 1;
    break;
  case 2:
    gr0[4] = 2 * p.x[1];
    lap[4] = 2;
    gr1[5] = 2 * p.y[1];
    lap[5] = 2;
    gr2[6] = 2 * p.z[1];
    lap[6] = 2;
    gr0[7] = p.y[1];
    gr1[7] = p.x[1];
    gr0[8] = p.z[1];
    gr2[8] = p.x[1];
    gr1[9] = p.z[1];
    gr2[9] = p.y[1];
    break;
  case 3:
    gr0[10] = 3 * p.x[2];
    lap[10] = 6 * p.x[1];
    gr1[11] = 3 * p.y[2];
    lap[11] = 6 * p.y[1];
    gr2[12] = 3 * p.z[2];
    lap[12] = 6 * p.z[1];
    gr0[13] = 2 * p.x[1] * p.y[1];
    gr1[13] = p.x[2];
    lap[13] = 2 * p.y[1];
    gr0[14] = 2 * p.x[1] * p.z[1];
    gr2[14] = p.x[2];
    lap[14] = 2 * p.z[1];
    gr0[15] = p.y[2];
    gr1[15] = 2 * p.x[1] * p.y[1];
    lap[15] = 2 * p.x[1];
    gr1[16] = 2 * p.y[1] * p.z[1];
    gr2[16] = p.y[2];
    lap[16] = 2 * p.z[1];
    gr0[17] = p.z[2];
    gr2[17] = 2 * p.x[1] * p.z[1];
    lap[17] = 2 * p.x[1];
    gr1[18] = p.z[2];
    gr2[18] = 2 * p.y[1] * p.z[1];
    lap[18] = 2 * p.y[1];
    gr0[19] = p.y[1] * p.z[1];
    gr1[19] = p.x[1] * p.z[1];
    gr2[19] = p.x[1] * p.y[1];
    break;
  case 4:
    gr0[20] = 4 * p.x[3];
    lap[20] = 12 * p.x[2];
    gr1[21] = 4 * p.y[3];
    lap[21] = 12 * p.y[2];
    gr2[22] = 4 * p.z[3];
    lap[22] = 12 * p.z[2];
    gr0[23] = 3 * p.x[2] * p.y[1];
    gr1[23] = p.x[3];
    lap[23] = 6 * p.x[1] * p.y[1];
    gr0[24] = 3 * p.x[2] * p.z[1];
    gr2[24] = p.x[3];
    lap[24] = 6 * p.x[1] * p.z[1];
    gr0[25] = p.y[3];
    gr1[25] = 3 * p.x[1] * p.y[2];
    lap[25] = 6 * p.x[1] * p.y[1];
    gr1[26] = 3 * p.y[2] * p.z[1];
    gr2[26] = p.y[3];
    lap[26] = 6 * p.y[1] * p.z[1];
    gr0[27] = p.z[3];
    gr2[27] = 3 * p.x[1] * p.z[2];
    lap[27] = 6 * p.x[1] * p.z[1];
    gr1[28] = p.z[3];
    gr2[28] = 3 * p.y[1] * p.z[2];
    lap[28] = 6 * p.y[1] * p.z[1];
    gr0[29] = 2 * p.x[1] * p.y[2];
    gr1[29] = 2 * p.x[2] * p.y[1];
    lap[29] = 2 * p.x[2] + 2 * p.y[2];
    gr0[30] = 2 * p.x[1] * p.z[2];
    gr2[30] = 2 * p.x[2] * p.z[1];
    lap[30] = 2 * p.x[2] + 2 * p.z[2];
    gr1[31] = 2 * p.y[1] * p.z[2];
    gr2[31] = 2 * p.y[2] * p.z[1];
    lap[31] = 2 * p.y[2] + 2 * p.z[2];
    gr0[32] = 2 * p.x[1] * p.y[1] * p.z[1];
    gr1[32] = p.x[2] * p.z[1];
    gr2[32] = p.x[2] * p.y[1];
    lap[32] = 2 * p.y[1] * p.z[1];
    gr0[33] = p.y[2] * p.z[1];
    gr1[33] = 2 * p.x[1] * p.y[1] * p.z[1];
    gr2[33] = p.x[1] * p.y[2];
    lap[33] = 2 * p.x[1] * p.z[1];
    gr0[34] = p.y[1] * p.z[2];
    gr1[34] = p.x[1] * p.z[2];
    gr2[34] = 2 * p.x[1] * p.y[1] * p.z[1];
    lap[34] = 2 * p.x[1] * p.y[1];
    break;
  case 5:
    gr0[35] = 5 * p.x[4];
    lap[35] = 20 * p.x[3];
    gr1[36] = 5 * p.y[4];
    lap[36] = 20 * p.y[3];
    gr2[37] = 5 * p.z[4];
    lap[37] = 20 * p.z[3];
    gr0[38] = 4 * p.x[3] * p.y[1];
    gr1[38] = p.x[4];
    lap[38] = 12 * p.x[2] * p.y[1];
    gr0[39] = 4 * p.x[3] * p.z[1];
    gr2[39] = p.x[4];
    lap[39] = 12 * p.x[2] * p.z[1];
    gr0[40] = p.y[4];
    gr1[40] = 4 * p.x[1] * p.y[3];
    lap[40] = 12 * p.x[1] * p.y[2];
    gr1[41] = 4 * p.y[3] * p.z[1];
    gr2[41] = p.y[4];
    lap[41] = 12 * p.y[2] * p.z[1];
    gr0[42] = p.z[4];
    gr2[42] = 4 * p.x[1] * p.z[3];
    lap[42] = 12 * p.x[1] * p.z[2];
    gr1[43] = p.z[4];
    gr2[43] = 4 * p.y[1] * p.z[3];
    lap[43] = 12 * p.y[1] * p.z[2];
    gr0[44] = 3 * p.x[2] * p.y[2];
    gr1[44] = 2 * p.x[3] * p.y[1];
    lap[44] = 6 * p.x[1] * p.y[2] + 2 * p.x[3];
    gr0[45] = 3 * p.x[2] * p.z[2];
    gr2[45] = 2 * p.x[3] * p.z[1];
    lap[45] = 6 * p.x[1] * p.z[2] + 2 * p.x[3];
    gr0[46] = 2 * p.x[1] * p.y[3];
    gr1[46] = 3 * p.x[2] * p.y[2];
    lap[46] = 6 * p.x[2] * p.y[1] + 2 * p.y[3];
    gr1[47] = 3 * p.y[2] * p.z[2];
    gr2[47] = 2 * p.y[3] * p.z[1];
    lap[47] = 6 * p.y[1] * p.z[2] + 2 * p.y[3];
    gr0[48] = 2 * p.x[1] * p.z[3];
    gr2[48] = 3 * p.x[2] * p.z[2];
    lap[48] = 6 * p.x[2] * p.z[1] + 2 * p.z[3];
    gr1[49] = 2 * p.y[1] * p.z[3];
    gr2[49] = 3 * p.y[2] * p.z[2];
    lap[49] = 6 * p.y[2] * p.z[1] + 2 * p.z[3];
    gr0[50] = 3 * p.x[2] * p.y[1] * p.z[1];
    gr1[50] = p.x[3] * p.z[1];
    gr2[50] = p.x[3] * p.y[1];
    lap[50] = 6 * p.x[1] * p.y[1] * p.z[1];
    gr0[51] = p.y[3] * p.z[1];
    gr1[51] = 3 * p.x[1] * p.y[2] * p.z[1];
    gr2[51] = p.x[1] * p.y[3];
    lap[51] = 6 * p.x[1] * p.y[1] * p.z[1];
    gr0[52] = p.y[1] * p.z[3];
    gr1[52] = p.x[1] * p.z[3];
    gr2[52] = 3 * p.x[1] * p.y[1] * p.z[2];
    lap[52] = 6 * p.x[1] * p.y[1] * p.z[1];
    gr0[53] = 2 * p.x[1] * p.y[2] * p.z[1];
    gr1[53] = 2 * p.x[2] * p.y[1] * p.z[1];
    gr2[53] = p.x[2] * p.y[2];
    lap[53] = 2 * p.x[2] * p.z[1] + 2 * p.y[2] * p.z[1];
    gr0[54] = 2 * p.x[1] * p.y[1] * p.z[2];
    gr1[54] = p.x[2] * p.z[2];
    gr2[54] = 2 * p.x[2] * p.y[1] * p.z[1];
    lap[54] = 2 * p.x[2] * p.y[1] + 2 * p.y[1] * p.z[2];
    gr0[55] = p.y[2] * p.z[2];
    gr1[55] = 2 * p.x[1] * p.y[1] * p.z[2];
    gr2[55] = 2 * p.x[1] * p.y[2] * p.z[1];
    lap[55] = 2 * p.x[1] * p.y[2] + 2 * p.x[1] * p.z[2];
    break;
  case 6:
    gr0[56] = 6 * p.x[1] * p.x[4];
    lap[56] = 30 * p.x[4];
    gr1[57] = 6 * p.y[1] * p.y[4];
    lap[57] = 30 * p.y[4];
    gr2[58] = 6 * p.z[1] * p.z[4];
    lap[58] = 30 * p.z[4];
    gr0[59] = 5 * p.x[4] * p.y[1];
    gr1[59] = p.x[1] * p.x[4];
    lap[59] = 20 * p.x[3] * p.y[1];
    gr0[60] = 5 * p.x[4] * p.z[1];
    gr2[60] = p.x[1] * p.x[4];
    lap[60] = 20 * p.x[3] * p.z[1];
    gr0[61] = p.y[1] * p.y[4];
    gr1[61] = 5 * p.x[1] * p.y[4];
    lap[61] = 20 * p.x[1] * p.y[3];
    gr1[62] = 5 * p.y[4] * p.z[1];
    gr2[62] = p.y[1] * p.y[4];
    lap[62] = 20 * p.y[3] * p.z[1];
    gr0[63] = p.z[1] * p.z[4];
    gr2[63] = 5 * p.x[1] * p.z[4];
    lap[63] = 20 * p.x[1] * p.z[3];
    gr1[64] = p.z[1] * p.z[4];
    gr2[64] = 5 * p.y[1] * p.z[4];
    lap[64] = 20 * p.y[1] * p.z[3];
    gr0[65] = 4 * p.x[3] * p.y[2];
    gr1[65] = 2 * p.x[4] * p.y[1];
    lap[65] = 12 * p.x[2] * p.y[2] + 2 * p.x[4];
    gr0[66] = 4 * p.x[3] * p.z[2];
    gr2[66] = 2 * p.x[4] * p.z[1];
    lap[66] = 12 * p.x[2] * p.z[2] + 2 * p.x[4];
    gr0[67] = 2 * p.x[1] * p.y[4];
    gr1[67] = 4 * p.x[2] * p.y[3];
    lap[67] = 12 * p.x[2] * p.y[2] + 2 * p.y[4];
    gr1[68] = 4 * p.y[3] * p.z[2];
    gr2[68] = 2 * p.y[4] * p.z[1];
    lap[68] = 12 * p.y[2] * p.z[2] + 2 * p.y[4];
    gr0[69] = 2 * p.x[1] * p.z[4];
    gr2[69] = 4 * p.x[2] * p.z[3];
    lap[69] = 12 * p.x[2] * p.z[2] + 2 * p.z[4];
    gr1[70] = 2 * p.y[1] * p.z[4];
    gr2[70] = 4 * p.y[2] * p.z[3];
    lap[70] = 12 * p.y[2] * p.z[2] + 2 * p.z[4];
    gr0[71] = 4 * p.x[3] * p.y[1] * p.z[1];
    gr1[71] = p.x[4] * p.z[1];
    gr2[71] = p.x[4] * p.y[1];
    lap[71] = 12 * p.x[2] * p.y[1] * p.z[1];
    gr0[72] = p.y[4] * p.z[1];
    gr1[72] = 4 * p.x[1] * p.y[3] * p.z[1];
    gr2[72] = p.x[1] * p.y[4];
    lap[72] = 12 * p.x[1] * p.y[2] * p.z[1];
    gr0[73] = p.y[1] * p.z[4];
    gr1[73] = p.x[1] * p.z[4];
    gr2[73] = 4 * p.x[1] * p.y[1] * p.z[3];
    lap[73] = 12 * p.x[1] * p.y[1] * p.z[2];
    gr0[74] = 3 * p.x[2] * p.y[3];
    gr1[74] = 3 * p.x[3] * p.y[2];
    lap[74] = 6 * p.x[1] * p.y[3] + 6 * p.x[3] * p.y[1];
    gr0[75] = 3 * p.x[2] * p.z[3];
    gr2[75] = 3 * p.x[3] * p.z[2];
    lap[75] = 6 * p.x[1] * p.z[3] + 6 * p.x[3] * p.z[1];
    gr1[76] = 3 * p.y[2] * p.z[3];
    gr2[76] = 3 * p.y[3] * p.z[2];
    lap[76] = 6 * p.y[1] * p.z[3] + 6 * p.y[3] * p.z[1];
    gr0[77] = 3 * p.x[2] * p.y[2] * p.z[1];
    gr1[77] = 2 * p.x[3] * p.y[1] * p.z[1];
    gr2[77] = p.x[3] * p.y[2];
    lap[77] = 6 * p.x[1] * p.y[2] * p.z[1] + 2 * p.x[3] * p.z[1];
    gr0[78] = 3 * p.x[2] * p.y[1] * p.z[2];
    gr1[78] = p.x[3] * p.z[2];
    gr2[78] = 2 * p.x[3] * p.y[1] * p.z[1];
    lap[78] = 6 * p.x[1] * p.y[1] * p.z[2] + 2 * p.x[3] * p.y[1];
    gr0[79] = 2 * p.x[1] * p.y[3] * p.z[1];
    gr1[79] = 3 * p.x[2] * p.y[2] * p.z[1];
    gr2[79] = p.x[2] * p.y[3];
    lap[79] = 6 * p.x[2] * p.y[1] * p.z[1] + 2 * p.y[3] * p.z[1];
    gr0[80] = p.y[3] * p.z[2];
    gr1[80] = 3 * p.x[1] * p.y[2] * p.z[2];
    gr2[80] = 2 * p.x[1] * p.y[3] * p.z[1];
    lap[80] = 6 * p.x[1] * p.y[1] * p.z[2] + 2 * p.x[1] * p.y[3];
    gr0[81] = 2 * p.x[1] * p.y[1] * p.z[3];
    gr1[81] = p.x[2] * p.z[3];
    gr2[81] = 3 * p.x[2] * p.y[1] * p.z[2];
    lap[81] = 6 * p.x[2] * p.y[1] * p.z[1] + 2 * p.y[1] * p.z[3];
    gr0[82] = p.y[2] * p.z[3];
    gr1[82] = 2 * p.x[1] * p.y[1] * p.z[3];
    gr2[82] = 3 * p.x[1] * p.y[2] * p.z[2];
    lap[82] = 6 * p.x[1] * p.y[2] * p.z[1] + 2 * p.x[1] * p.z[3];
    gr0[83] = 2 * p.x[1] * p.y[2] * p.z[2];
    gr1[83] = 2 * p.x[2] * p.y[1] * p.z[2];
    gr2[83] = 2 * p.x[2] * p.y[2] * p.z[1];
    lap[83] = 2 * p.x[2] * p.y[2] + 2 * p.x[2] * p.z[2] + 2 * p.y[2] * p.z[2];
    break;
  }
}

template<class T>
void CartesianHarmonics<T>::evaluate_unnormalized(T x, T y, T z, T* restrict XYZ, int max_l)
{
  const MonomialPowers p = monomial_powers(x, y, z);
  for (int l = 0; l <= max_l; l++)
    fill_shell_values(l, p, XYZ);
}

template<class T>
void CartesianHarmonics<T>::apply_normalization(T* restrict XYZ, const T* restrict scale, size_t count)
{
  for (size_t i = 0; i < count; i++)
    XYZ[i] *= scale[i];
}

template<class T>
void CartesianHarmonics<T>::clear_derivatives(T* restrict values, size_t plane_stride, size_t count)
{
  constexpr T cnil(0);
  for (int plane = 1; plane < 5; plane++)
  {
    T* restrict target = values + plane_stride * plane;
    for (size_t i = 0; i < count; i++)
      target[i] = cnil;
  }
}
#pragma omp end declare target


#pragma omp declare target
template<class T>
void CartesianHarmonics<T>::evaluateVdl_impl(T x,
                                             T y,
                                             T z,
                                             T* restrict XYZ,
                                             T* restrict gr0,
                                             T* restrict gr1,
                                             T* restrict gr2,
                                             T* restrict lap,
                                             int max_l,
                                             const T* norm_scale,
                                             int norm_count)
{
  const MonomialPowers p = monomial_powers(x, y, z);
  for (int l = 0; l <= max_l; l++)
  {
    fill_shell_values(l, p, XYZ);
    fill_shell_derivatives(l, p, gr0, gr1, gr2, lap);
  }

  T* const planes[] = {XYZ, gr0, gr1, gr2, lap};
  for (T* plane : planes)
    apply_normalization(plane, norm_scale, norm_count);
}
#pragma omp end declare target


template<class T>
void CartesianHarmonics<T>::evaluateVDH(T x, T y, T z)
{
  constexpr T cnil(0);
  harmonicStore = cnil;

  const T x2 = x * x, y2 = y * y, z2 = z * z;
  const T x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;
  const T x4 = x3 * x, y4 = y3 * y, z4 = z3 * z;
  const T x5 = x4 * x, y5 = y4 * y, z5 = z4 * z;

  T* restrict XYZ = harmonicStore.data(0);
  T* restrict gr0 = harmonicStore.data(1);
  T* restrict gr1 = harmonicStore.data(2);
  T* restrict gr2 = harmonicStore.data(3);
  T* restrict h00 = harmonicStore.data(4);
  T* restrict h01 = harmonicStore.data(5);
  T* restrict h02 = harmonicStore.data(6);
  T* restrict h11 = harmonicStore.data(7);
  T* restrict h12 = harmonicStore.data(8);
  T* restrict h22 = harmonicStore.data(9);


  switch (MaxAngular)
  {
  case 6:
    XYZ[83] = x2 * y2 * z2;
    gr0[83] = 2 * x * y2 * z2;
    gr1[83] = 2 * x2 * y * z2;
    gr2[83] = 2 * x2 * y2 * z;
    h00[83] = 2 * y2 * z2;
    h01[83] = 4 * x * y * z2;
    h02[83] = 4 * x * y2 * z;
    h11[83] = 2 * x2 * z2;
    h12[83] = 4 * x2 * y * z;
    h22[83] = 2 * x2 * y2;
    XYZ[82] = x * y2 * z3;
    gr0[82] = y2 * z3;
    gr1[82] = 2 * x * y * z3;
    gr2[82] = 3 * x * y2 * z2;
    h01[82] = 2 * y * z3;
    h02[82] = 3 * y2 * z2;
    h11[82] = 2 * x * z3;
    h12[82] = 6 * x * y * z2;
    h22[82] = 6 * x * y2 * z;
    XYZ[81] = x2 * y * z3;
    gr0[81] = 2 * x * y * z3;
    gr1[81] = x2 * z3;
    gr2[81] = 3 * x2 * y * z2;
    h00[81] = 2 * y * z3;
    h01[81] = 2 * x * z3;
    h02[81] = 6 * x * y * z2;
    h12[81] = 3 * x2 * z2;
    h22[81] = 6 * x2 * y * z;
    XYZ[80] = x * y3 * z2;
    gr0[80] = y3 * z2;
    gr1[80] = 3 * x * y2 * z2;
    gr2[80] = 2 * x * y3 * z;
    h01[80] = 3 * y2 * z2;
    h02[80] = 2 * y3 * z;
    h11[80] = 6 * x * y * z2;
    h12[80] = 6 * x * y2 * z;
    h22[80] = 2 * x * y3;
    XYZ[79] = x2 * y3 * z;
    gr0[79] = 2 * x * y3 * z;
    gr1[79] = 3 * x2 * y2 * z;
    gr2[79] = x2 * y3;
    h00[79] = 2 * y3 * z;
    h01[79] = 6 * x * y2 * z;
    h02[79] = 2 * x * y3;
    h11[79] = 6 * x2 * y * z;
    h12[79] = 3 * x2 * y2;
    XYZ[78] = x3 * y * z2;
    gr0[78] = 3 * x2 * y * z2;
    gr1[78] = x3 * z2;
    gr2[78] = 2 * x3 * y * z;
    h00[78] = 6 * x * y * z2;
    h01[78] = 3 * x2 * z2;
    h02[78] = 6 * x2 * y * z;
    h12[78] = 2 * x3 * z;
    h22[78] = 2 * x3 * y;
    XYZ[77] = x3 * y2 * z;
    gr0[77] = 3 * x2 * y2 * z;
    gr1[77] = 2 * x3 * y * z;
    gr2[77] = x3 * y2;
    h00[77] = 6 * x * y2 * z;
    h01[77] = 6 * x2 * y * z;
    h02[77] = 3 * x2 * y2;
    h11[77] = 2 * x3 * z;
    h12[77] = 2 * x3 * y;
    XYZ[76] = y3 * z3;
    gr1[76] = 3 * y2 * z3;
    gr2[76] = 3 * y3 * z2;
    h11[76] = 6 * y * z3;
    h12[76] = 9 * y2 * z2;
    h22[76] = 6 * y3 * z;
    XYZ[75] = x3 * z3;
    gr0[75] = 3 * x2 * z3;
    gr2[75] = 3 * x3 * z2;
    h00[75] = 6 * x * z3;
    h02[75] = 9 * x2 * z2;
    h22[75] = 6 * x3 * z;
    XYZ[74] = x3 * y3;
    gr0[74] = 3 * x2 * y3;
    gr1[74] = 3 * x3 * y2;
    h00[74] = 6 * x * y3;
    h01[74] = 9 * x2 * y2;
    h11[74] = 6 * x3 * y;
    XYZ[73] = x * y * z4;
    gr0[73] = y * z4;
    gr1[73] = x * z4;
    gr2[73] = 4 * x * y * z3;
    h01[73] = z4;
    h02[73] = 4 * y * z3;
    h12[73] = 4 * x * z3;
    h22[73] = 12 * x * y * z2;
    XYZ[72] = x * y4 * z;
    gr0[72] = y4 * z;
    gr1[72] = 4 * x * y3 * z;
    gr2[72] = x * y4;
    h01[72] = 4 * y3 * z;
    h02[72] = y4;
    h11[72] = 12 * x * y2 * z;
    h12[72] = 4 * x * y3;
    XYZ[71] = x4 * y * z;
    gr0[71] = 4 * x3 * y * z;
    gr1[71] = x4 * z;
    gr2[71] = x4 * y;
    h00[71] = 12 * x2 * y * z;
    h01[71] = 4 * x3 * z;
    h02[71] = 4 * x3 * y;
    h12[71] = x4;
    XYZ[70] = y2 * z4;
    gr1[70] = 2 * y * z4;
    gr2[70] = 4 * y2 * z3;
    h11[70] = 2 * z4;
    h12[70] = 8 * y * z3;
    h22[70] = 12 * y2 * z2;
    XYZ[69] = x2 * z4;
    gr0[69] = 2 * x * z4;
    gr2[69] = 4 * x2 * z3;
    h00[69] = 2 * z4;
    h02[69] = 8 * x * z3;
    h22[69] = 12 * x2 * z2;
    XYZ[68] = y4 * z2;
    gr1[68] = 4 * y3 * z2;
    gr2[68] = 2 * y4 * z;
    h11[68] = 12 * y2 * z2;
    h12[68] = 8 * y3 * z;
    h22[68] = 2 * y4;
    XYZ[67] = x2 * y4;
    gr0[67] = 2 * x * y4;
    gr1[67] = 4 * x2 * y3;
    h00[67] = 2 * y4;
    h01[67] = 8 * x * y3;
    h11[67] = 12 * x2 * y2;
    XYZ[66] = x4 * z2;
    gr0[66] = 4 * x3 * z2;
    gr2[66] = 2 * x4 * z;
    h00[66] = 12 * x2 * z2;
    h02[66] = 8 * x3 * z;
    h22[66] = 2 * x4;
    XYZ[65] = x4 * y2;
    gr0[65] = 4 * x3 * y2;
    gr1[65] = 2 * x4 * y;
    h00[65] = 12 * x2 * y2;
    h01[65] = 8 * x3 * y;
    h11[65] = 2 * x4;
    XYZ[64] = y * z * z4;
    gr1[64] = z * z4;
    gr2[64] = 5 * y * z4;
    h12[64] = 5 * z4;
    h22[64] = 20 * y * z3;
    XYZ[63] = x * z * z4;
    gr0[63] = z * z4;
    gr2[63] = 5 * x * z4;
    h02[63] = 5 * z4;
    h22[63] = 20 * x * z3;
    XYZ[62] = y * y4 * z;
    gr1[62] = 5 * y4 * z;
    gr2[62] = y * y4;
    h11[62] = 20 * y3 * z;
    h12[62] = 5 * y4;
    XYZ[61] = x * y * y4;
    gr0[61] = y * y4;
    gr1[61] = 5 * x * y4;
    h01[61] = 5 * y4;
    h11[61] = 20 * x * y3;
    XYZ[60] = x * x4 * z;
    gr0[60] = 5 * x4 * z;
    gr2[60] = x * x4;
    h00[60] = 20 * x3 * z;
    h02[60] = 5 * x4;
    XYZ[59] = x * x4 * y;
    gr0[59] = 5 * x4 * y;
    gr1[59] = x * x4;
    h00[59] = 20 * x3 * y;
    h01[59] = 5 * x4;
    XYZ[58] = z * z5;
    gr2[58] = 6 * z * z4;
    h22[58] = 30 * z4;
    XYZ[57] = y * y5;
    gr1[57] = 6 * y * y4;
    h11[57] = 30 * y4;
    XYZ[56] = x * x5;
    gr0[56] = 6 * x * x4;
    h00[56] = 30 * x4;
  case 5:
    XYZ[55] = x * y2 * z2;
    gr0[55] = y2 * z2;
    gr1[55] = 2 * x * y * z2;
    gr2[55] = 2 * x * y2 * z;
    h01[55] = 2 * y * z2;
    h02[55] = 2 * y2 * z;
    h11[55] = 2 * x * z2;
    h12[55] = 4 * x * y * z;
    h22[55] = 2 * x * y2;
    XYZ[54] = x2 * y * z2;
    gr0[54] = 2 * x * y * z2;
    gr1[54] = x2 * z2;
    gr2[54] = 2 * x2 * y * z;
    h00[54] = 2 * y * z2;
    h01[54] = 2 * x * z2;
    h02[54] = 4 * x * y * z;
    h12[54] = 2 * x2 * z;
    h22[54] = 2 * x2 * y;
    XYZ[53] = x2 * y2 * z;
    gr0[53] = 2 * x * y2 * z;
    gr1[53] = 2 * x2 * y * z;
    gr2[53] = x2 * y2;
    h00[53] = 2 * y2 * z;
    h01[53] = 4 * x * y * z;
    h02[53] = 2 * x * y2;
    h11[53] = 2 * x2 * z;
    h12[53] = 2 * x2 * y;
    XYZ[52] = x * y * z3;
    gr0[52] = y * z3;
    gr1[52] = x * z3;
    gr2[52] = 3 * x * y * z2;
    h01[52] = z3;
    h02[52] = 3 * y * z2;
    h12[52] = 3 * x * z2;
    h22[52] = 6 * x * y * z;
    XYZ[51] = x * y3 * z;
    gr0[51] = y3 * z;
    gr1[51] = 3 * x * y2 * z;
    gr2[51] = x * y3;
    h01[51] = 3 * y2 * z;
    h02[51] = y3;
    h11[51] = 6 * x * y * z;
    h12[51] = 3 * x * y2;
    XYZ[50] = x3 * y * z;
    gr0[50] = 3 * x2 * y * z;
    gr1[50] = x3 * z;
    gr2[50] = x3 * y;
    h00[50] = 6 * x * y * z;
    h01[50] = 3 * x2 * z;
    h02[50] = 3 * x2 * y;
    h12[50] = x3;
    XYZ[49] = y2 * z3;
    gr1[49] = 2 * y * z3;
    gr2[49] = 3 * y2 * z2;
    h11[49] = 2 * z3;
    h12[49] = 6 * y * z2;
    h22[49] = 6 * y2 * z;
    XYZ[48] = x2 * z3;
    gr0[48] = 2 * x * z3;
    gr2[48] = 3 * x2 * z2;
    h00[48] = 2 * z3;
    h02[48] = 6 * x * z2;
    h22[48] = 6 * x2 * z;
    XYZ[47] = y3 * z2;
    gr1[47] = 3 * y2 * z2;
    gr2[47] = 2 * y3 * z;
    h11[47] = 6 * y * z2;
    h12[47] = 6 * y2 * z;
    h22[47] = 2 * y3;
    XYZ[46] = x2 * y3;
    gr0[46] = 2 * x * y3;
    gr1[46] = 3 * x2 * y2;
    h00[46] = 2 * y3;
    h01[46] = 6 * x * y2;
    h11[46] = 6 * x2 * y;
    XYZ[45] = x3 * z2;
    gr0[45] = 3 * x2 * z2;
    gr2[45] = 2 * x3 * z;
    h00[45] = 6 * x * z2;
    h02[45] = 6 * x2 * z;
    h22[45] = 2 * x3;
    XYZ[44] = x3 * y2;
    gr0[44] = 3 * x2 * y2;
    gr1[44] = 2 * x3 * y;
    h00[44] = 6 * x * y2;
    h01[44] = 6 * x2 * y;
    h11[44] = 2 * x3;
    XYZ[43] = y * z4;
    gr1[43] = z4;
    gr2[43] = 4 * y * z3;
    h12[43] = 4 * z3;
    h22[43] = 12 * y * z2;
    XYZ[42] = x * z4;
    gr0[42] = z4;
    gr2[42] = 4 * x * z3;
    h02[42] = 4 * z3;
    h22[42] = 12 * x * z2;
    XYZ[41] = y4 * z;
    gr1[41] = 4 * y3 * z;
    gr2[41] = y4;
    h11[41] = 12 * y2 * z;
    h12[41] = 4 * y3;
    XYZ[40] = x * y4;
    gr0[40] = y4;
    gr1[40] = 4 * x * y3;
    h01[40] = 4 * y3;
    h11[40] = 12 * x * y2;
    XYZ[39] = x4 * z;
    gr0[39] = 4 * x3 * z;
    gr2[39] = x4;
    h00[39] = 12 * x2 * z;
    h02[39] = 4 * x3;
    XYZ[38] = x4 * y;
    gr0[38] = 4 * x3 * y;
    gr1[38] = x4;
    h00[38] = 12 * x2 * y;
    h01[38] = 4 * x3;
    XYZ[37] = z * z4;
    gr2[37] = 5 * z4;
    h22[37] = 20 * z3;
    XYZ[36] = y * y4;
    gr1[36] = 5 * y4;
    h11[36] = 20 * y3;
    XYZ[35] = x * x4;
    gr0[35] = 5 * x4;
    h00[35] = 20 * x3;
  case 4:
    XYZ[34] = x * y * z2;
    gr0[34] = y * z2;
    gr1[34] = x * z2;
    gr2[34] = 2 * x * y * z;
    h01[34] = z2;
    h02[34] = 2 * y * z;
    h12[34] = 2 * x * z;
    h22[34] = 2 * x * y;
    XYZ[33] = x * y2 * z;
    gr0[33] = y2 * z;
    gr1[33] = 2 * x * y * z;
    gr2[33] = x * y2;
    h01[33] = 2 * y * z;
    h02[33] = y2;
    h11[33] = 2 * x * z;
    h12[33] = 2 * x * y;
    XYZ[32] = x2 * y * z;
    gr0[32] = 2 * x * y * z;
    gr1[32] = x2 * z;
    gr2[32] = x2 * y;
    h00[32] = 2 * y * z;
    h01[32] = 2 * x * z;
    h02[32] = 2 * x * y;
    h12[32] = x2;
    XYZ[31] = y2 * z2;
    gr1[31] = 2 * y * z2;
    gr2[31] = 2 * y2 * z;
    h11[31] = 2 * z2;
    h12[31] = 4 * y * z;
    h22[31] = 2 * y2;
    XYZ[30] = x2 * z2;
    gr0[30] = 2 * x * z2;
    gr2[30] = 2 * x2 * z;
    h00[30] = 2 * z2;
    h02[30] = 4 * x * z;
    h22[30] = 2 * x2;
    XYZ[29] = x2 * y2;
    gr0[29] = 2 * x * y2;
    gr1[29] = 2 * x2 * y;
    h00[29] = 2 * y2;
    h01[29] = 4 * x * y;
    h11[29] = 2 * x2;
    XYZ[28] = y * z3;
    gr1[28] = z3;
    gr2[28] = 3 * y * z2;
    h12[28] = 3 * z2;
    h22[28] = 6 * y * z;
    XYZ[27] = x * z3;
    gr0[27] = z3;
    gr2[27] = 3 * x * z2;
    h02[27] = 3 * z2;
    h22[27] = 6 * x * z;
    XYZ[26] = y3 * z;
    gr1[26] = 3 * y2 * z;
    gr2[26] = y3;
    h11[26] = 6 * y * z;
    h12[26] = 3 * y2;
    XYZ[25] = x * y3;
    gr0[25] = y3;
    gr1[25] = 3 * x * y2;
    h01[25] = 3 * y2;
    h11[25] = 6 * x * y;
    XYZ[24] = x3 * z;
    gr0[24] = 3 * x2 * z;
    gr2[24] = x3;
    h00[24] = 6 * x * z;
    h02[24] = 3 * x2;
    XYZ[23] = x3 * y;
    gr0[23] = 3 * x2 * y;
    gr1[23] = x3;
    h00[23] = 6 * x * y;
    h01[23] = 3 * x2;
    XYZ[22] = z4;
    gr2[22] = 4 * z3;
    h22[22] = 12 * z2;
    XYZ[21] = y4;
    gr1[21] = 4 * y3;
    h11[21] = 12 * y2;
    XYZ[20] = x4;
    gr0[20] = 4 * x3;
    h00[20] = 12 * x2;
  case 3:
    XYZ[19] = x * y * z;
    gr0[19] = y * z;
    gr1[19] = x * z;
    gr2[19] = x * y;
    h01[19] = z;
    h02[19] = y;
    h12[19] = x;
    XYZ[18] = y * z2;
    gr1[18] = z2;
    gr2[18] = 2 * y * z;
    h12[18] = 2 * z;
    h22[18] = 2 * y;
    XYZ[17] = x * z2;
    gr0[17] = z2;
    gr2[17] = 2 * x * z;
    h02[17] = 2 * z;
    h22[17] = 2 * x;
    XYZ[16] = y2 * z;
    gr1[16] = 2 * y * z;
    gr2[16] = y2;
    h11[16] = 2 * z;
    h12[16] = 2 * y;
    XYZ[15] = x * y2;
    gr0[15] = y2;
    gr1[15] = 2 * x * y;
    h01[15] = 2 * y;
    h11[15] = 2 * x;
    XYZ[14] = x2 * z;
    gr0[14] = 2 * x * z;
    gr2[14] = x2;
    h00[14] = 2 * z;
    h02[14] = 2 * x;
    XYZ[13] = x2 * y;
    gr0[13] = 2 * x * y;
    gr1[13] = x2;
    h00[13] = 2 * y;
    h01[13] = 2 * x;
    XYZ[12] = z3;
    gr2[12] = 3 * z2;
    h22[12] = 6 * z;
    XYZ[11] = y3;
    gr1[11] = 3 * y2;
    h11[11] = 6 * y;
    XYZ[10] = x3;
    gr0[10] = 3 * x2;
    h00[10] = 6 * x;
  case 2:
    XYZ[9] = y * z;
    gr1[9] = z;
    gr2[9] = y;
    h12[9] = 1;
    XYZ[8] = x * z;
    gr0[8] = z;
    gr2[8] = x;
    h02[8] = 1;
    XYZ[7] = x * y;
    gr0[7] = y;
    gr1[7] = x;
    h01[7] = 1;
    XYZ[6] = z2;
    gr2[6] = 2 * z;
    h22[6] = 2;
    XYZ[5] = y2;
    gr1[5] = 2 * y;
    h11[5] = 2;
    XYZ[4] = x2;
    gr0[4] = 2 * x;
    h00[4] = 2;
  case 1:
    XYZ[3] = z;
    gr2[3] = 1;
    XYZ[2] = y;
    gr1[2] = 1;
    XYZ[1] = x;
    gr0[1] = 1;
  case 0:
    XYZ[0] = 1;
  }

  const size_t component_total = harmonicStore.size();
  for (size_t i = 0; i < component_total; ++i)
  {
    XYZ[i] *= normalization_[i];
    gr0[i] *= normalization_[i];
    gr1[i] *= normalization_[i];
    gr2[i] *= normalization_[i];
    h00[i] *= normalization_[i];
    h01[i] *= normalization_[i];
    h02[i] *= normalization_[i];
    h11[i] *= normalization_[i];
    h12[i] *= normalization_[i];
    h22[i] *= normalization_[i];
  }
}


template<class T>
void CartesianHarmonics<T>::evaluateVDHDH(T x, T y, T z)
{
  constexpr T cnil(0);
  harmonicStore = cnil;

  const T x2 = x * x, y2 = y * y, z2 = z * z;
  const T x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;
  const T x4 = x3 * x, y4 = y3 * y, z4 = z3 * z;
  const T x5 = x4 * x, y5 = y4 * y, z5 = z4 * z;

  T* restrict XYZ   = harmonicStore.data(0);
  T* restrict gr0   = harmonicStore.data(1);
  T* restrict gr1   = harmonicStore.data(2);
  T* restrict gr2   = harmonicStore.data(3);
  T* restrict h00   = harmonicStore.data(4);
  T* restrict h01   = harmonicStore.data(5);
  T* restrict h02   = harmonicStore.data(6);
  T* restrict h11   = harmonicStore.data(7);
  T* restrict h12   = harmonicStore.data(8);
  T* restrict h22   = harmonicStore.data(9);
  T* restrict gradhess000 = harmonicStore.data(10);
  T* restrict gradhess001 = harmonicStore.data(11);
  T* restrict gradhess002 = harmonicStore.data(12);
  T* restrict gradhess011 = harmonicStore.data(13);
  T* restrict gradhess012 = harmonicStore.data(14);
  T* restrict gradhess022 = harmonicStore.data(15);
  T* restrict gradhess111 = harmonicStore.data(16);
  T* restrict gradhess112 = harmonicStore.data(17);
  T* restrict gradhess122 = harmonicStore.data(18);
  T* restrict gradhess222 = harmonicStore.data(19);

  switch (MaxAngular)
  {
  case 6:
    XYZ[83]   = x2 * y2 * z2;
    gr0[83]   = 2 * x * y2 * z2;
    gr1[83]   = 2 * x2 * y * z2;
    gr2[83]   = 2 * x2 * y2 * z;
    h00[83]   = 2 * y2 * z2;
    h01[83]   = 4 * x * y * z2;
    h02[83]   = 4 * x * y2 * z;
    h11[83]   = 2 * x2 * z2;
    h12[83]   = 4 * x2 * y * z;
    h22[83]   = 2 * x2 * y2;
    gradhess001[83] = 4 * y * z2;
    gradhess002[83] = 4 * y2 * z;
    gradhess011[83] = 4 * x * z2;
    gradhess012[83] = 8 * x * y * z;
    gradhess022[83] = 4 * x * y2;
    gradhess112[83] = 4 * x2 * z;
    gradhess122[83] = 4 * x2 * y;
    XYZ[82]   = x * y2 * z3;
    gr0[82]   = y2 * z3;
    gr1[82]   = 2 * x * y * z3;
    gr2[82]   = 3 * x * y2 * z2;
    h01[82]   = 2 * y * z3;
    h02[82]   = 3 * y2 * z2;
    h11[82]   = 2 * x * z3;
    h12[82]   = 6 * x * y * z2;
    h22[82]   = 6 * x * y2 * z;
    gradhess011[82] = 2 * z3;
    gradhess012[82] = 6 * y * z2;
    gradhess022[82] = 6 * y2 * z;
    gradhess112[82] = 6 * x * z2;
    gradhess122[82] = 12 * x * y * z;
    gradhess222[82] = 6 * x * y2;
    XYZ[81]   = x2 * y * z3;
    gr0[81]   = 2 * x * y * z3;
    gr1[81]   = x2 * z3;
    gr2[81]   = 3 * x2 * y * z2;
    h00[81]   = 2 * y * z3;
    h01[81]   = 2 * x * z3;
    h02[81]   = 6 * x * y * z2;
    h12[81]   = 3 * x2 * z2;
    h22[81]   = 6 * x2 * y * z;
    gradhess001[81] = 2 * z3;
    gradhess002[81] = 6 * y * z2;
    gradhess012[81] = 6 * x * z2;
    gradhess022[81] = 12 * x * y * z;
    gradhess122[81] = 6 * x2 * z;
    gradhess222[81] = 6 * x2 * y;
    XYZ[80]   = x * y3 * z2;
    gr0[80]   = y3 * z2;
    gr1[80]   = 3 * x * y2 * z2;
    gr2[80]   = 2 * x * y3 * z;
    h01[80]   = 3 * y2 * z2;
    h02[80]   = 2 * y3 * z;
    h11[80]   = 6 * x * y * z2;
    h12[80]   = 6 * x * y2 * z;
    h22[80]   = 2 * x * y3;
    gradhess011[80] = 6 * y * z2;
    gradhess012[80] = 6 * y2 * z;
    gradhess022[80] = 2 * y3;
    gradhess111[80] = 6 * x * z2;
    gradhess112[80] = 12 * x * y * z;
    gradhess122[80] = 6 * x * y2;
    XYZ[79]   = x2 * y3 * z;
    gr0[79]   = 2 * x * y3 * z;
    gr1[79]   = 3 * x2 * y2 * z;
    gr2[79]   = x2 * y3;
    h00[79]   = 2 * y3 * z;
    h01[79]   = 6 * x * y2 * z;
    h02[79]   = 2 * x * y3;
    h11[79]   = 6 * x2 * y * z;
    h12[79]   = 3 * x2 * y2;
    gradhess001[79] = 6 * y2 * z;
    gradhess002[79] = 2 * y3;
    gradhess011[79] = 12 * x * y * z;
    gradhess012[79] = 6 * x * y2;
    gradhess111[79] = 6 * x2 * z;
    gradhess112[79] = 6 * x2 * y;
    XYZ[78]   = x3 * y * z2;
    gr0[78]   = 3 * x2 * y * z2;
    gr1[78]   = x3 * z2;
    gr2[78]   = 2 * x3 * y * z;
    h00[78]   = 6 * x * y * z2;
    h01[78]   = 3 * x2 * z2;
    h02[78]   = 6 * x2 * y * z;
    h12[78]   = 2 * x3 * z;
    h22[78]   = 2 * x3 * y;
    gradhess000[78] = 6 * y * z2;
    gradhess001[78] = 6 * x * z2;
    gradhess002[78] = 12 * x * y * z;
    gradhess012[78] = 6 * x2 * z;
    gradhess022[78] = 6 * x2 * y;
    gradhess122[78] = 2 * x3;
    XYZ[77]   = x3 * y2 * z;
    gr0[77]   = 3 * x2 * y2 * z;
    gr1[77]   = 2 * x3 * y * z;
    gr2[77]   = x3 * y2;
    h00[77]   = 6 * x * y2 * z;
    h01[77]   = 6 * x2 * y * z;
    h02[77]   = 3 * x2 * y2;
    h11[77]   = 2 * x3 * z;
    h12[77]   = 2 * x3 * y;
    gradhess000[77] = 6 * y2 * z;
    gradhess001[77] = 12 * x * y * z;
    gradhess002[77] = 6 * x * y2;
    gradhess011[77] = 6 * x2 * z;
    gradhess012[77] = 6 * x2 * y;
    gradhess112[77] = 2 * x3;
    XYZ[76]   = y3 * z3;
    gr1[76]   = 3 * y2 * z3;
    gr2[76]   = 3 * y3 * z2;
    h11[76]   = 6 * y * z3;
    h12[76]   = 9 * y2 * z2;
    h22[76]   = 6 * y3 * z;
    gradhess111[76] = 6 * z3;
    gradhess112[76] = 18 * y * z2;
    gradhess122[76] = 18 * y2 * z;
    gradhess222[76] = 6 * y3;
    XYZ[75]   = x3 * z3;
    gr0[75]   = 3 * x2 * z3;
    gr2[75]   = 3 * x3 * z2;
    h00[75]   = 6 * x * z3;
    h02[75]   = 9 * x2 * z2;
    h22[75]   = 6 * x3 * z;
    gradhess000[75] = 6 * z3;
    gradhess002[75] = 18 * x * z2;
    gradhess022[75] = 18 * x2 * z;
    gradhess222[75] = 6 * x3;
    XYZ[74]   = x3 * y3;
    gr0[74]   = 3 * x2 * y3;
    gr1[74]   = 3 * x3 * y2;
    h00[74]   = 6 * x * y3;
    h01[74]   = 9 * x2 * y2;
    h11[74]   = 6 * x3 * y;
    gradhess000[74] = 6 * y3;
    gradhess001[74] = 18 * x * y2;
    gradhess011[74] = 18 * x2 * y;
    gradhess111[74] = 6 * x3;
    XYZ[73]   = x * y * z4;
    gr0[73]   = y * z4;
    gr1[73]   = x * z4;
    gr2[73]   = 4 * x * y * z3;
    h01[73]   = z4;
    h02[73]   = 4 * y * z3;
    h12[73]   = 4 * x * z3;
    h22[73]   = 12 * x * y * z2;
    gradhess012[73] = 4 * z3;
    gradhess022[73] = 12 * y * z2;
    gradhess122[73] = 12 * x * z2;
    gradhess222[73] = 24 * x * y * z;
    XYZ[72]   = x * y4 * z;
    gr0[72]   = y4 * z;
    gr1[72]   = 4 * x * y3 * z;
    gr2[72]   = x * y4;
    h01[72]   = 4 * y3 * z;
    h02[72]   = y4;
    h11[72]   = 12 * x * y2 * z;
    h12[72]   = 4 * x * y3;
    gradhess011[72] = 12 * y2 * z;
    gradhess012[72] = 4 * y3;
    gradhess111[72] = 24 * x * y * z;
    gradhess112[72] = 12 * x * y2;
    XYZ[71]   = x4 * y * z;
    gr0[71]   = 4 * x3 * y * z;
    gr1[71]   = x4 * z;
    gr2[71]   = x4 * y;
    h00[71]   = 12 * x2 * y * z;
    h01[71]   = 4 * x3 * z;
    h02[71]   = 4 * x3 * y;
    h12[71]   = x4;
    gradhess000[71] = 24 * x * y * z;
    gradhess001[71] = 12 * x2 * z;
    gradhess002[71] = 12 * x2 * y;
    gradhess012[71] = 4 * x3;
    XYZ[70]   = y2 * z4;
    gr1[70]   = 2 * y * z4;
    gr2[70]   = 4 * y2 * z3;
    h11[70]   = 2 * z4;
    h12[70]   = 8 * y * z3;
    h22[70]   = 12 * y2 * z2;
    gradhess112[70] = 8 * z3;
    gradhess122[70] = 24 * y * z2;
    gradhess222[70] = 24 * y2 * z;
    XYZ[69]   = x2 * z4;
    gr0[69]   = 2 * x * z4;
    gr2[69]   = 4 * x2 * z3;
    h00[69]   = 2 * z4;
    h02[69]   = 8 * x * z3;
    h22[69]   = 12 * x2 * z2;
    gradhess002[69] = 8 * z3;
    gradhess022[69] = 24 * x * z2;
    gradhess222[69] = 24 * x2 * z;
    XYZ[68]   = y4 * z2;
    gr1[68]   = 4 * y3 * z2;
    gr2[68]   = 2 * y4 * z;
    h11[68]   = 12 * y2 * z2;
    h12[68]   = 8 * y3 * z;
    h22[68]   = 2 * y4;
    gradhess111[68] = 24 * y * z2;
    gradhess112[68] = 24 * y2 * z;
    gradhess122[68] = 8 * y3;
    XYZ[67]   = x2 * y4;
    gr0[67]   = 2 * x * y4;
    gr1[67]   = 4 * x2 * y3;
    h00[67]   = 2 * y4;
    h01[67]   = 8 * x * y3;
    h11[67]   = 12 * x2 * y2;
    gradhess001[67] = 8 * y3;
    gradhess011[67] = 24 * x * y2;
    gradhess111[67] = 24 * x2 * y;
    XYZ[66]   = x4 * z2;
    gr0[66]   = 4 * x3 * z2;
    gr2[66]   = 2 * x4 * z;
    h00[66]   = 12 * x2 * z2;
    h02[66]   = 8 * x3 * z;
    h22[66]   = 2 * x4;
    gradhess000[66] = 24 * x * z2;
    gradhess002[66] = 24 * x2 * z;
    gradhess022[66] = 8 * x3;
    XYZ[65]   = x4 * y2;
    gr0[65]   = 4 * x3 * y2;
    gr1[65]   = 2 * x4 * y;
    h00[65]   = 12 * x2 * y2;
    h01[65]   = 8 * x3 * y;
    h11[65]   = 2 * x4;
    gradhess000[65] = 24 * x * y2;
    gradhess001[65] = 24 * x2 * y;
    gradhess011[65] = 8 * x3;
    XYZ[64]   = y * z * z4;
    gr1[64]   = z * z4;
    gr2[64]   = 5 * y * z4;
    h12[64]   = 5 * z4;
    h22[64]   = 20 * y * z3;
    gradhess122[64] = 20 * z3;
    gradhess222[64] = 60 * y * z2;
    XYZ[63]   = x * z * z4;
    gr0[63]   = z * z4;
    gr2[63]   = 5 * x * z4;
    h02[63]   = 5 * z4;
    h22[63]   = 20 * x * z3;
    gradhess022[63] = 20 * z3;
    gradhess222[63] = 60 * x * z2;
    XYZ[62]   = y * y4 * z;
    gr1[62]   = 5 * y4 * z;
    gr2[62]   = y * y4;
    h11[62]   = 20 * y3 * z;
    h12[62]   = 5 * y4;
    gradhess111[62] = 60 * y2 * z;
    gradhess112[62] = 20 * y3;
    XYZ[61]   = x * y * y4;
    gr0[61]   = y * y4;
    gr1[61]   = 5 * x * y4;
    h01[61]   = 5 * y4;
    h11[61]   = 20 * x * y3;
    gradhess011[61] = 20 * y3;
    gradhess111[61] = 60 * x * y2;
    XYZ[60]   = x * x4 * z;
    gr0[60]   = 5 * x4 * z;
    gr2[60]   = x * x4;
    h00[60]   = 20 * x3 * z;
    h02[60]   = 5 * x4;
    gradhess000[60] = 60 * x2 * z;
    gradhess002[60] = 20 * x3;
    XYZ[59]   = x * x4 * y;
    gr0[59]   = 5 * x4 * y;
    gr1[59]   = x * x4;
    h00[59]   = 20 * x3 * y;
    h01[59]   = 5 * x4;
    gradhess000[59] = 60 * x2 * y;
    gradhess001[59] = 20 * x3;
    XYZ[58]   = z * z5;
    gr2[58]   = 6 * z * z4;
    h22[58]   = 30 * z4;
    gradhess222[58] = 120 * z3;
    XYZ[57]   = y * y5;
    gr1[57]   = 6 * y * y4;
    h11[57]   = 30 * y4;
    gradhess111[57] = 120 * y3;
    XYZ[56]   = x * x5;
    gr0[56]   = 6 * x * x4;
    h00[56]   = 30 * x4;
    gradhess000[56] = 120 * x3;
  case 5:
    XYZ[55]   = x * y2 * z2;
    gr0[55]   = y2 * z2;
    gr1[55]   = 2 * x * y * z2;
    gr2[55]   = 2 * x * y2 * z;
    h01[55]   = 2 * y * z2;
    h02[55]   = 2 * y2 * z;
    h11[55]   = 2 * x * z2;
    h12[55]   = 4 * x * y * z;
    h22[55]   = 2 * x * y2;
    gradhess011[55] = 2 * z2;
    gradhess012[55] = 4 * y * z;
    gradhess022[55] = 2 * y2;
    gradhess112[55] = 4 * x * z;
    gradhess122[55] = 4 * x * y;
    XYZ[54]   = x2 * y * z2;
    gr0[54]   = 2 * x * y * z2;
    gr1[54]   = x2 * z2;
    gr2[54]   = 2 * x2 * y * z;
    h00[54]   = 2 * y * z2;
    h01[54]   = 2 * x * z2;
    h02[54]   = 4 * x * y * z;
    h12[54]   = 2 * x2 * z;
    h22[54]   = 2 * x2 * y;
    gradhess001[54] = 2 * z2;
    gradhess002[54] = 4 * y * z;
    gradhess012[54] = 4 * x * z;
    gradhess022[54] = 4 * x * y;
    gradhess122[54] = 2 * x2;
    XYZ[53]   = x2 * y2 * z;
    gr0[53]   = 2 * x * y2 * z;
    gr1[53]   = 2 * x2 * y * z;
    gr2[53]   = x2 * y2;
    h00[53]   = 2 * y2 * z;
    h01[53]   = 4 * x * y * z;
    h02[53]   = 2 * x * y2;
    h11[53]   = 2 * x2 * z;
    h12[53]   = 2 * x2 * y;
    gradhess001[53] = 4 * y * z;
    gradhess002[53] = 2 * y2;
    gradhess011[53] = 4 * x * z;
    gradhess012[53] = 4 * x * y;
    gradhess112[53] = 2 * x2;
    XYZ[52]   = x * y * z3;
    gr0[52]   = y * z3;
    gr1[52]   = x * z3;
    gr2[52]   = 3 * x * y * z2;
    h01[52]   = z3;
    h02[52]   = 3 * y * z2;
    h12[52]   = 3 * x * z2;
    h22[52]   = 6 * x * y * z;
    gradhess012[52] = 3 * z2;
    gradhess022[52] = 6 * y * z;
    gradhess122[52] = 6 * x * z;
    gradhess222[52] = 6 * x * y;
    XYZ[51]   = x * y3 * z;
    gr0[51]   = y3 * z;
    gr1[51]   = 3 * x * y2 * z;
    gr2[51]   = x * y3;
    h01[51]   = 3 * y2 * z;
    h02[51]   = y3;
    h11[51]   = 6 * x * y * z;
    h12[51]   = 3 * x * y2;
    gradhess011[51] = 6 * y * z;
    gradhess012[51] = 3 * y2;
    gradhess111[51] = 6 * x * z;
    gradhess112[51] = 6 * x * y;
    XYZ[50]   = x3 * y * z;
    gr0[50]   = 3 * x2 * y * z;
    gr1[50]   = x3 * z;
    gr2[50]   = x3 * y;
    h00[50]   = 6 * x * y * z;
    h01[50]   = 3 * x2 * z;
    h02[50]   = 3 * x2 * y;
    h12[50]   = x3;
    gradhess000[50] = 6 * y * z;
    gradhess001[50] = 6 * x * z;
    gradhess002[50] = 6 * x * y;
    gradhess012[50] = 3 * x2;
    XYZ[49]   = y2 * z3;
    gr1[49]   = 2 * y * z3;
    gr2[49]   = 3 * y2 * z2;
    h11[49]   = 2 * z3;
    h12[49]   = 6 * y * z2;
    h22[49]   = 6 * y2 * z;
    gradhess112[49] = 6 * z2;
    gradhess122[49] = 12 * y * z;
    gradhess222[49] = 6 * y2;
    XYZ[48]   = x2 * z3;
    gr0[48]   = 2 * x * z3;
    gr2[48]   = 3 * x2 * z2;
    h00[48]   = 2 * z3;
    h02[48]   = 6 * x * z2;
    h22[48]   = 6 * x2 * z;
    gradhess002[48] = 6 * z2;
    gradhess022[48] = 12 * x * z;
    gradhess222[48] = 6 * x2;
    XYZ[47]   = y3 * z2;
    gr1[47]   = 3 * y2 * z2;
    gr2[47]   = 2 * y3 * z;
    h11[47]   = 6 * y * z2;
    h12[47]   = 6 * y2 * z;
    h22[47]   = 2 * y3;
    gradhess111[47] = 6 * z2;
    gradhess112[47] = 12 * y * z;
    gradhess122[47] = 6 * y2;
    XYZ[46]   = x2 * y3;
    gr0[46]   = 2 * x * y3;
    gr1[46]   = 3 * x2 * y2;
    h00[46]   = 2 * y3;
    h01[46]   = 6 * x * y2;
    h11[46]   = 6 * x2 * y;
    gradhess001[46] = 6 * y2;
    gradhess011[46] = 12 * x * y;
    gradhess111[46] = 6 * x2;
    XYZ[45]   = x3 * z2;
    gr0[45]   = 3 * x2 * z2;
    gr2[45]   = 2 * x3 * z;
    h00[45]   = 6 * x * z2;
    h02[45]   = 6 * x2 * z;
    h22[45]   = 2 * x3;
    gradhess000[45] = 6 * z2;
    gradhess002[45] = 12 * x * z;
    gradhess022[45] = 6 * x2;
    XYZ[44]   = x3 * y2;
    gr0[44]   = 3 * x2 * y2;
    gr1[44]   = 2 * x3 * y;
    h00[44]   = 6 * x * y2;
    h01[44]   = 6 * x2 * y;
    h11[44]   = 2 * x3;
    gradhess000[44] = 6 * y2;
    gradhess001[44] = 12 * x * y;
    gradhess011[44] = 6 * x2;
    XYZ[43]   = y * z4;
    gr1[43]   = z4;
    gr2[43]   = 4 * y * z3;
    h12[43]   = 4 * z3;
    h22[43]   = 12 * y * z2;
    gradhess122[43] = 12 * z2;
    gradhess222[43] = 24 * y * z;
    XYZ[42]   = x * z4;
    gr0[42]   = z4;
    gr2[42]   = 4 * x * z3;
    h02[42]   = 4 * z3;
    h22[42]   = 12 * x * z2;
    gradhess022[42] = 12 * z2;
    gradhess222[42] = 24 * x * z;
    XYZ[41]   = y4 * z;
    gr1[41]   = 4 * y3 * z;
    gr2[41]   = y4;
    h11[41]   = 12 * y2 * z;
    h12[41]   = 4 * y3;
    gradhess111[41] = 24 * y * z;
    gradhess112[41] = 12 * y2;
    XYZ[40]   = x * y4;
    gr0[40]   = y4;
    gr1[40]   = 4 * x * y3;
    h01[40]   = 4 * y3;
    h11[40]   = 12 * x * y2;
    gradhess011[40] = 12 * y2;
    gradhess111[40] = 24 * x * y;
    XYZ[39]   = x4 * z;
    gr0[39]   = 4 * x3 * z;
    gr2[39]   = x4;
    h00[39]   = 12 * x2 * z;
    h02[39]   = 4 * x3;
    gradhess000[39] = 24 * x * z;
    gradhess002[39] = 12 * x2;
    XYZ[38]   = x4 * y;
    gr0[38]   = 4 * x3 * y;
    gr1[38]   = x4;
    h00[38]   = 12 * x2 * y;
    h01[38]   = 4 * x3;
    gradhess000[38] = 24 * x * y;
    gradhess001[38] = 12 * x2;
    XYZ[37]   = z * z4;
    gr2[37]   = 5 * z4;
    h22[37]   = 20 * z3;
    gradhess222[37] = 60 * z2;
    XYZ[36]   = y * y4;
    gr1[36]   = 5 * y4;
    h11[36]   = 20 * y3;
    gradhess111[36] = 60 * y2;
    XYZ[35]   = x * x4;
    gr0[35]   = 5 * x4;
    h00[35]   = 20 * x3;
    gradhess000[35] = 60 * x2;
  case 4:
    XYZ[34]   = x * y * z2;
    gr0[34]   = y * z2;
    gr1[34]   = x * z2;
    gr2[34]   = 2 * x * y * z;
    h01[34]   = z2;
    h02[34]   = 2 * y * z;
    h12[34]   = 2 * x * z;
    h22[34]   = 2 * x * y;
    gradhess012[34] = 2 * z;
    gradhess022[34] = 2 * y;
    gradhess122[34] = 2 * x;
    XYZ[33]   = x * y2 * z;
    gr0[33]   = y2 * z;
    gr1[33]   = 2 * x * y * z;
    gr2[33]   = x * y2;
    h01[33]   = 2 * y * z;
    h02[33]   = y2;
    h11[33]   = 2 * x * z;
    h12[33]   = 2 * x * y;
    gradhess011[33] = 2 * z;
    gradhess012[33] = 2 * y;
    gradhess112[33] = 2 * x;
    XYZ[32]   = x2 * y * z;
    gr0[32]   = 2 * x * y * z;
    gr1[32]   = x2 * z;
    gr2[32]   = x2 * y;
    h00[32]   = 2 * y * z;
    h01[32]   = 2 * x * z;
    h02[32]   = 2 * x * y;
    h12[32]   = x2;
    gradhess001[32] = 2 * z;
    gradhess002[32] = 2 * y;
    gradhess012[32] = 2 * x;
    XYZ[31]   = y2 * z2;
    gr1[31]   = 2 * y * z2;
    gr2[31]   = 2 * y2 * z;
    h11[31]   = 2 * z2;
    h12[31]   = 4 * y * z;
    h22[31]   = 2 * y2;
    gradhess112[31] = 4 * z;
    gradhess122[31] = 4 * y;
    XYZ[30]   = x2 * z2;
    gr0[30]   = 2 * x * z2;
    gr2[30]   = 2 * x2 * z;
    h00[30]   = 2 * z2;
    h02[30]   = 4 * x * z;
    h22[30]   = 2 * x2;
    gradhess002[30] = 4 * z;
    gradhess022[30] = 4 * x;
    XYZ[29]   = x2 * y2;
    gr0[29]   = 2 * x * y2;
    gr1[29]   = 2 * x2 * y;
    h00[29]   = 2 * y2;
    h01[29]   = 4 * x * y;
    h11[29]   = 2 * x2;
    gradhess001[29] = 4 * y;
    gradhess011[29] = 4 * x;
    XYZ[28]   = y * z3;
    gr1[28]   = z3;
    gr2[28]   = 3 * y * z2;
    h12[28]   = 3 * z2;
    h22[28]   = 6 * y * z;
    gradhess122[28] = 6 * z;
    gradhess222[28] = 6 * y;
    XYZ[27]   = x * z3;
    gr0[27]   = z3;
    gr2[27]   = 3 * x * z2;
    h02[27]   = 3 * z2;
    h22[27]   = 6 * x * z;
    gradhess022[27] = 6 * z;
    gradhess222[27] = 6 * x;
    XYZ[26]   = y3 * z;
    gr1[26]   = 3 * y2 * z;
    gr2[26]   = y3;
    h11[26]   = 6 * y * z;
    h12[26]   = 3 * y2;
    gradhess111[26] = 6 * z;
    gradhess112[26] = 6 * y;
    XYZ[25]   = x * y3;
    gr0[25]   = y3;
    gr1[25]   = 3 * x * y2;
    h01[25]   = 3 * y2;
    h11[25]   = 6 * x * y;
    gradhess011[25] = 6 * y;
    gradhess111[25] = 6 * x;
    XYZ[24]   = x3 * z;
    gr0[24]   = 3 * x2 * z;
    gr2[24]   = x3;
    h00[24]   = 6 * x * z;
    h02[24]   = 3 * x2;
    gradhess000[24] = 6 * z;
    gradhess002[24] = 6 * x;
    XYZ[23]   = x3 * y;
    gr0[23]   = 3 * x2 * y;
    gr1[23]   = x3;
    h00[23]   = 6 * x * y;
    h01[23]   = 3 * x2;
    gradhess000[23] = 6 * y;
    gradhess001[23] = 6 * x;
    XYZ[22]   = z4;
    gr2[22]   = 4 * z3;
    h22[22]   = 12 * z2;
    gradhess222[22] = 24 * z;
    XYZ[21]   = y4;
    gr1[21]   = 4 * y3;
    h11[21]   = 12 * y2;
    gradhess111[21] = 24 * y;
    XYZ[20]   = x4;
    gr0[20]   = 4 * x3;
    h00[20]   = 12 * x2;
    gradhess000[20] = 24 * x;
  case 3:
    XYZ[19]   = x * y * z;
    gr0[19]   = y * z;
    gr1[19]   = x * z;
    gr2[19]   = x * y;
    h01[19]   = z;
    h02[19]   = y;
    h12[19]   = x;
    gradhess012[19] = 1;
    XYZ[18]   = y * z2;
    gr1[18]   = z2;
    gr2[18]   = 2 * y * z;
    h12[18]   = 2 * z;
    h22[18]   = 2 * y;
    gradhess122[18] = 2;
    XYZ[17]   = x * z2;
    gr0[17]   = z2;
    gr2[17]   = 2 * x * z;
    h02[17]   = 2 * z;
    h22[17]   = 2 * x;
    gradhess022[17] = 2;
    XYZ[16]   = y2 * z;
    gr1[16]   = 2 * y * z;
    gr2[16]   = y2;
    h11[16]   = 2 * z;
    h12[16]   = 2 * y;
    gradhess112[16] = 2;
    XYZ[15]   = x * y2;
    gr0[15]   = y2;
    gr1[15]   = 2 * x * y;
    h01[15]   = 2 * y;
    h11[15]   = 2 * x;
    gradhess011[15] = 2;
    XYZ[14]   = x2 * z;
    gr0[14]   = 2 * x * z;
    gr2[14]   = x2;
    h00[14]   = 2 * z;
    h02[14]   = 2 * x;
    gradhess002[14] = 2;
    XYZ[13]   = x2 * y;
    gr0[13]   = 2 * x * y;
    gr1[13]   = x2;
    h00[13]   = 2 * y;
    h01[13]   = 2 * x;
    gradhess001[13] = 2;
    XYZ[12]   = z3;
    gr2[12]   = 3 * z2;
    h22[12]   = 6 * z;
    gradhess222[12] = 6;
    XYZ[11]   = y3;
    gr1[11]   = 3 * y2;
    h11[11]   = 6 * y;
    gradhess111[11] = 6;
    XYZ[10]   = x3;
    gr0[10]   = 3 * x2;
    h00[10]   = 6 * x;
    gradhess000[10] = 6;
  case 2:
    XYZ[9] = y * z;
    gr1[9] = z;
    gr2[9] = y;
    h12[9] = 1;
    XYZ[8] = x * z;
    gr0[8] = z;
    gr2[8] = x;
    h02[8] = 1;
    XYZ[7] = x * y;
    gr0[7] = y;
    gr1[7] = x;
    h01[7] = 1;
    XYZ[6] = z2;
    gr2[6] = 2 * z;
    h22[6] = 2;
    XYZ[5] = y2;
    gr1[5] = 2 * y;
    h11[5] = 2;
    XYZ[4] = x2;
    gr0[4] = 2 * x;
    h00[4] = 2;
  case 1:
    XYZ[3] = z;
    gr2[3] = 1;
    XYZ[2] = y;
    gr1[2] = 1;
    XYZ[1] = x;
    gr0[1] = 1;
  case 0:
    XYZ[0] = 1;
  }

  const size_t component_total = harmonicStore.size();
  for (size_t i = 0; i < component_total; ++i)
  {
    XYZ[i] *= normalization_[i];
    gr0[i] *= normalization_[i];
    gr1[i] *= normalization_[i];
    gr2[i] *= normalization_[i];
    h00[i] *= normalization_[i];
    h01[i] *= normalization_[i];
    h02[i] *= normalization_[i];
    h11[i] *= normalization_[i];
    h12[i] *= normalization_[i];
    h22[i] *= normalization_[i];
    gradhess000[i] *= normalization_[i];
    gradhess001[i] *= normalization_[i];
    gradhess002[i] *= normalization_[i];
    gradhess011[i] *= normalization_[i];
    gradhess012[i] *= normalization_[i];
    gradhess022[i] *= normalization_[i];
    gradhess111[i] *= normalization_[i];
    gradhess112[i] *= normalization_[i];
    gradhess122[i] *= normalization_[i];
    gradhess222[i] *= normalization_[i];
  }
}

template<class T>
std::array<int, 3> CartesianHarmonics<T>::getExponents(int n)
{
  switch (n)
  {
  case 0:
    return {0, 0, 0};
  case 1:
    return {1, 0, 0};
  case 2:
    return {0, 1, 0};
  case 3:
    return {0, 0, 1};
  case 4:
    return {2, 0, 0};
  case 5:
    return {0, 2, 0};
  case 6:
    return {0, 0, 2};
  case 7:
    return {1, 1, 0};
  case 8:
    return {1, 0, 1};
  case 9:
    return {0, 1, 1};
  case 10:
    return {3, 0, 0};
  case 11:
    return {0, 3, 0};
  case 12:
    return {0, 0, 3};
  case 13:
    return {2, 1, 0};
  case 14:
    return {2, 0, 1};
  case 15:
    return {1, 2, 0};
  case 16:
    return {0, 2, 1};
  case 17:
    return {1, 0, 2};
  case 18:
    return {0, 1, 2};
  case 19:
    return {1, 1, 1};
  case 20:
    return {4, 0, 0};
  case 21:
    return {0, 4, 0};
  case 22:
    return {0, 0, 4};
  case 23:
    return {3, 1, 0};
  case 24:
    return {3, 0, 1};
  case 25:
    return {1, 3, 0};
  case 26:
    return {0, 3, 1};
  case 27:
    return {1, 0, 3};
  case 28:
    return {0, 1, 3};
  case 29:
    return {2, 2, 0};
  case 30:
    return {2, 0, 2};
  case 31:
    return {0, 2, 2};
  case 32:
    return {2, 1, 1};
  case 33:
    return {1, 2, 1};
  case 34:
    return {1, 1, 2};
  case 35:
    return {5, 0, 0};
  case 36:
    return {0, 5, 0};
  case 37:
    return {0, 0, 5};
  case 38:
    return {4, 1, 0};
  case 39:
    return {4, 0, 1};
  case 40:
    return {1, 4, 0};
  case 41:
    return {0, 4, 1};
  case 42:
    return {1, 0, 4};
  case 43:
    return {0, 1, 4};
  case 44:
    return {3, 2, 0};
  case 45:
    return {3, 0, 2};
  case 46:
    return {2, 3, 0};
  case 47:
    return {0, 3, 2};
  case 48:
    return {2, 0, 3};
  case 49:
    return {0, 2, 3};
  case 50:
    return {3, 1, 1};
  case 51:
    return {1, 3, 1};
  case 52:
    return {1, 1, 3};
  case 53:
    return {2, 2, 1};
  case 54:
    return {2, 1, 2};
  case 55:
    return {1, 2, 2};
  case 56:
    return {6, 0, 0};
  case 57:
    return {0, 6, 0};
  case 58:
    return {0, 0, 6};
  case 59:
    return {5, 1, 0};
  case 60:
    return {5, 0, 1};
  case 61:
    return {1, 5, 0};
  case 62:
    return {0, 5, 1};
  case 63:
    return {1, 0, 5};
  case 64:
    return {0, 1, 5};
  case 65:
    return {4, 2, 0};
  case 66:
    return {4, 0, 2};
  case 67:
    return {2, 4, 0};
  case 68:
    return {0, 4, 2};
  case 69:
    return {2, 0, 4};
  case 70:
    return {0, 2, 4};
  case 71:
    return {4, 1, 1};
  case 72:
    return {1, 4, 1};
  case 73:
    return {1, 1, 4};
  case 74:
    return {3, 3, 0};
  case 75:
    return {3, 0, 3};
  case 76:
    return {0, 3, 3};
  case 77:
    return {3, 2, 1};
  case 78:
    return {3, 1, 2};
  case 79:
    return {2, 3, 1};
  case 80:
    return {1, 3, 2};
  case 81:
    return {2, 1, 3};
  case 82:
    return {1, 2, 3};
  case 83:
    return {2, 2, 2};
  default:
    throw std::runtime_error("CartesianTensor::getExponents() - Incorrect index.\n");
  }
}

}
#endif
