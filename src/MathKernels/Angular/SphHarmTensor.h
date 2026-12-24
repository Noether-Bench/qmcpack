

#ifndef SIMLIB_SPH_HARM_TENSOR_H
#define SIMLIB_SPH_HARM_TENSOR_H

#include <cstdint>
#include <stdexcept>
#include <limits>
#include "CoreSoA/SoaStorage.h"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"
#include "CoreContainers/CoreArray.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
template<typename T>
class SphHarmTensor
{
private:
  using DeviceVector  = Vector<T, PageLockedMappedAllocator<T>>;
  using DeviceArray2D = NdArray<T, 2, PageLockedMappedAllocator<T>>;
  using DeviceArray3D = NdArray<T, 3, PageLockedMappedAllocator<T>>;
  using DeviceArray4D = NdArray<T, 4, PageLockedMappedAllocator<T>>;

  struct FactorTables
  {
    const T* perL;
    const T* perLm;
    const T* secondL;
  };

  int MaxAngular;
  const std::shared_ptr<DeviceVector> norm_scale_ptr_;
  const std::shared_ptr<DeviceVector> perLmFactor_ptr_;
  const std::shared_ptr<DeviceVector> perLFactor_ptr_;
  const std::shared_ptr<DeviceVector> secondFactorL_ptr_;
  DeviceVector& normalization_;
  DeviceVector& perLmFactor_;
  DeviceVector& perLFactor_;
  DeviceVector& secondFactorL_;
  SoaStorage<T, 20> sphValueStore;

public:
  explicit SphHarmTensor(const int angular_max, bool with_sign = false);

  SphHarmTensor(const SphHarmTensor& rhs) = default;

private:
  #pragma omp begin declare target
  static T polar_frame(T x, T y, T z, T& cosPhi, T& sinPhi, T& polarCos);
  static void legendre_rows(T polarCos, T polarSin, T* restrict Ylm, int max_l);
  static void scale_to_solid_harmonics(T r,
                                       T cosPhi,
                                       T sinPhi,
                                       T* restrict Ylm,
                                       int max_l,
                                       const T* perLFactor,
                                       const T* perLmFactor);
  static void evaluate_unnormalized(T x, T y, T z, T* Ylm, int max_l, const T* perLFactor, const T* perLmFactor);
  static void evaluateVdl_impl(const T x,
                               const T y,
                               const T z,
                               T* restrict sph_harm_vdl,
                               int max_l,
                               const FactorTables& tables,
                               const T* norm_scale,
                               size_t offset);

  static void evaluateVdl_raw(const T x,
                              const T y,
                              const T z,
                              T* restrict sph_harm_vdl,
                              int max_l,
                              const FactorTables& tables,
                              size_t offset);

  static void apply_norm_factors(const T* norm_scale, int nlm, size_t offset, T* restrict sph_harm_vdl);

  static FixedVector<T, 3> gradient_step(const int l, const int m, const T fac, const T* restrict lower);

  static T* component_plane(T* values, size_t stride, int k) { return values + stride * k; }

  static void scale_components(const T* norm_scale, size_t count, T* restrict values)
  {
    for (size_t i = 0; i < count; i++)
      values[i] *= norm_scale[i];
  }
  #pragma omp end declare target

  FactorTables host_tables() const { return {perLFactor_.data(), perLmFactor_.data(), secondFactorL_.data()}; }

public:
  inline void sumPairValues(T x, T y, T z, T* Ylm) const
  {
    evaluate_unnormalized(x, y, z, Ylm, MaxAngular, perLFactor_.data(), perLmFactor_.data());
    scale_components(normalization_.data(), sphValueStore.size(), Ylm);
  }

  inline void batched_evaluateValues(const DeviceArray3D& xyz, DeviceArray3D& Ylm) const
  {
    const size_t electronTotal = xyz.size(0);
    const size_t ImagesPerElec  = xyz.size(1);
    assert(xyz.size(2) == 3);

    assert(Ylm.size(0) == electronTotal);
    assert(Ylm.size(1) == ImagesPerElec);
    const size_t Nlm = Ylm.size(2);

    size_t nR = electronTotal * ImagesPerElec;

    auto* coord_ptr          = xyz.offload_pointer();
    auto* sph_harm_ptr          = Ylm.offload_pointer();
    auto* perLmFactor__ptr    = perLmFactor_.offload_pointer();
    auto* perLFactor__ptr     = perLFactor_.offload_pointer();
    auto* norm_scale_ptr = normalization_.offload_pointer();

    #pragma omp target teams distribute parallel for \
        is_device_ptr(perLmFactor__ptr, perLFactor__ptr, norm_scale_ptr, coord_ptr, sph_harm_ptr)
    for (std::uint32_t ir = 0; ir < nR; ir++)
    {
      const T* pos = coord_ptr + 3 * ir;
      T* row       = sph_harm_ptr + ir * Nlm;
      evaluate_unnormalized(-pos[0], -pos[1], -pos[2], row, MaxAngular, perLFactor__ptr, perLmFactor__ptr);
      scale_components(norm_scale_ptr, Nlm, row);
    }
  }

  inline void sumPairValues(T x, T y, T z)
  {
    T* restrict Ylm = sphValueStore.data(0);
    evaluate_unnormalized(x, y, z, Ylm, MaxAngular, perLFactor_.data(), perLmFactor_.data());
    scale_components(normalization_.data(), sphValueStore.size(), Ylm);
  }

  inline void batched_evaluateVdl(const DeviceArray3D& xyz, DeviceArray4D& sph_harm_vdl) const
  {
    const size_t electronTotal = xyz.size(0);
    const size_t ImagesPerElec  = xyz.size(1);
    assert(xyz.size(2) == 3);

    assert(sph_harm_vdl.size(0) == 5);
    assert(sph_harm_vdl.size(1) == electronTotal);
    assert(sph_harm_vdl.size(2) == ImagesPerElec);
    const size_t Nlm = sph_harm_vdl.size(3);
    assert(normalization_.size() == Nlm);

    const size_t nR     = electronTotal * ImagesPerElec;
    const size_t offset = Nlm * nR;

    auto* coord_ptr          = xyz.offload_pointer();
    auto* sph_harm_vdl_ptr      = sph_harm_vdl.offload_pointer();
    auto* perLmFactor__ptr    = perLmFactor_.offload_pointer();
    auto* perLFactor__ptr     = perLFactor_.offload_pointer();
    auto* secondFactorL__ptr    = secondFactorL_.offload_pointer();
    auto* norm_scale_ptr = normalization_.offload_pointer();

    #pragma omp target teams distribute parallel for \
        is_device_ptr(perLmFactor__ptr, perLFactor__ptr, norm_scale_ptr, secondFactorL__ptr) \
        is_device_ptr(coord_ptr, sph_harm_vdl_ptr)
    for (std::uint32_t ir = 0; ir < nR; ir++)
    {
      const FactorTables tables{perLFactor__ptr, perLmFactor__ptr, secondFactorL__ptr};
      const T* pos = coord_ptr + 3 * ir;
      T* row       = sph_harm_vdl_ptr + (ir * Nlm);
      evaluateVdl_impl(-pos[0], -pos[1], -pos[2], row, MaxAngular, tables, norm_scale_ptr, offset);
      T* lap_row = component_plane(row, offset, 4);
      for (size_t i = 0; i < Nlm; i++)
        lap_row[i] = -lap_row[i];
    }
  }

  void evaluateVdl(T x, T y, T z);

  void evaluateVDH(T x, T y, T z);

  void evaluateVDHDH(T x, T y, T z);

  static inline int index(int l, int m) { return (l * (l + 1)) + m; }

  inline const T* operator[](size_t axis_coord) const { return sphValueStore.data(axis_coord); }

  inline size_t size() const { return sphValueStore.size(); }

  inline int max_l() const { return MaxAngular; }
};

template<typename T>
inline SphHarmTensor<T>::SphHarmTensor(const int angular_max, bool with_sign)
    : MaxAngular(angular_max),
      norm_scale_ptr_(std::make_shared<DeviceVector>()),
      perLmFactor_ptr_(std::make_shared<DeviceVector>()),
      perLFactor_ptr_(std::make_shared<DeviceVector>()),
      secondFactorL_ptr_(std::make_shared<DeviceVector>()),
      normalization_(*norm_scale_ptr_),
      perLmFactor_(*perLmFactor_ptr_),
      perLFactor_(*perLFactor_ptr_),
      secondFactorL_(*secondFactorL_ptr_)
{
  constexpr T cnil(0);
  constexpr T cunit(1);
  const int component_total = (MaxAngular + 1) * (MaxAngular + 1);
  sphValueStore.resize(component_total);
  normalization_.resize(component_total, cunit);
  const T sqrt2 = std::sqrt(2.0);
  if (with_sign)
  {
    for (int l = 0; l <= MaxAngular; l++)
    {
      normalization_[index(l, 0)] = cunit;
      for (int m = 1; m <= l; m++)
      {
        normalization_[index(l, m)]  = std::pow(-cunit, m) * sqrt2;
        normalization_[index(l, -m)] = std::pow(-cunit, -m) * sqrt2;
      }
    }
  }
  else
  {
    for (int l = 0; l <= MaxAngular; l++)
    {
      for (int m = 1; m <= l; m++)
      {
        normalization_[index(l, m)]  = sqrt2;
        normalization_[index(l, -m)] = sqrt2;
      }
    }
  }
  perLFactor_.resize(MaxAngular + 1);
  const T inv_sqrt_norm = 1.0 / std::sqrt(16.0 * std::atan(1.0));
  for (int l = 1; l <= MaxAngular; l++)
    perLFactor_[l] = std::sqrt(static_cast<T>(2 * l + 1)) * inv_sqrt_norm;
  secondFactorL_.resize(MaxAngular + 1);
  for (int l = 1; l <= MaxAngular; l++)
    secondFactorL_[l] = static_cast<T>(2 * l + 1) / static_cast<T>(2 * l - 1);
  perLmFactor_.resize(component_total);
  for (int l = 1; l <= MaxAngular; l++)
    for (int m = 1; m <= l; m++)
    {
      T recurCoeff                  = 1.0 / std::sqrt(static_cast<T>((l + m) * (l + 1 - m)));
      perLmFactor_[index(l, m)]  = recurCoeff;
      perLmFactor_[index(l, -m)] = recurCoeff;
    }
  normalization_.syncToDevice();
  perLmFactor_.syncToDevice();
  perLFactor_.syncToDevice();
  secondFactorL_.syncToDevice();
}
#pragma omp begin declare target
template<typename T>
inline void SphHarmTensor<T>::apply_norm_factors(const T* norm_scale, int nlm, size_t offset, T* restrict sph_harm_vdl)
{
  for (int plane = 0; plane < 4; plane++)
    scale_components(norm_scale, nlm, component_plane(sph_harm_vdl, offset, plane));
}

template<typename T>
inline T SphHarmTensor<T>::polar_frame(T x, T y, T z, T& cosPhi, T& sinPhi, T& polarCos)
{
  constexpr T cnil(0);
  constexpr T cunit(1);
  constexpr T epsSquared = std::numeric_limits<T>::epsilon() * std::numeric_limits<T>::epsilon();

  T rhoSq = x * x + y * y;
  T r    = std::sqrt(rhoSq + z * z);
  if (rhoSq < epsSquared)
  {
    cosPhi   = cnil;
    sinPhi   = cunit;
    polarCos = (z < cnil) ? -cunit : cunit;
  }
  else
  {
    polarCos = z / r;
    if (polarCos > cunit)
      polarCos = cunit;
    if (polarCos < -cunit)
      polarCos = -cunit;
    T invRho = cunit / std::sqrt(rhoSq);
    cosPhi   = x * invRho;
    sinPhi   = y * invRho;
  }
  return r;
}

template<typename T>
inline void SphHarmTensor<T>::legendre_rows(T polarCos, T polarSin, T* restrict Ylm, int max_l)
{
  constexpr T cunit(1);
  Ylm[0] = cunit;
  T fac = cunit;
  int j = -1;
  for (int l = 1; l <= max_l; l++)
  {
    j += 2;
    fac *= -j * polarSin;
    int ll  = index(l, l);
    int l1  = index(l, l - 1);
    int l2  = index(l - 1, l - 1);
    Ylm[ll] = fac;
    Ylm[l1] = j * polarCos * Ylm[l2];
    for (int m = 0; m < l - 1; m++)
    {
      int lm  = index(l, m);
      int lm1 = index(l - 1, m);
      int lm2 = index(l - 2, m);
      Ylm[lm] = (polarCos * j * Ylm[lm1] - (l + m - 1) * Ylm[lm2]) / (l - m);
    }
  }
}

template<typename T>
inline void SphHarmTensor<T>::scale_to_solid_harmonics(T r,
                                                      T cosPhi,
                                                      T sinPhi,
                                                      T* restrict Ylm,
                                                      int max_l,
                                                      const T* perLFactor,
                                                      const T* perLmFactor)
{
  constexpr T cnil(0);
  constexpr T cunit(1);
  const T pi       = 4.0 * std::atan(1.0);
  const T inv_sqrt_norm    = 1.0 / std::sqrt(4.0 * pi);

  T fac;
  T sinMPhi, cosMPhi, workspace_buf;
  Ylm[0] = inv_sqrt_norm;
  T radialPower = 1.0;
  for (int l = 1; l <= max_l; l++)
  {
    radialPower *= r;
    fac    = radialPower * perLFactor[l];
    int l0 = index(l, 0);
    Ylm[l0] *= fac;
    cosMPhi = cunit;
    sinMPhi = cnil;
    for (int m = 1; m <= l; m++)
    {
      workspace_buf   = cosMPhi * cosPhi - sinMPhi * sinPhi;
      sinMPhi  = sinMPhi * cosPhi + cosMPhi * sinPhi;
      cosMPhi  = workspace_buf;
      int lm = index(l, m);
      fac *= perLmFactor[lm];
      workspace_buf    = fac * Ylm[lm];
      Ylm[lm] = workspace_buf * cosMPhi;
      lm      = index(l, -m);
      Ylm[lm] = workspace_buf * sinMPhi;
    }
  }
}

template<typename T>
inline void SphHarmTensor<T>::evaluate_unnormalized(T x,
                                                 T y,
                                                 T z,
                                                 T* restrict Ylm,
                                                 int max_l,
                                                 const T* perLFactor,
                                                 const T* perLmFactor)
{
  constexpr T cunit(1);
  T cosPhi, sinPhi, polarCos;
  const T r = polar_frame(x, y, z, cosPhi, sinPhi, polarCos);
  T polarSin = std::sqrt(cunit - polarCos * polarCos);
  legendre_rows(polarCos, polarSin, Ylm, max_l);
  scale_to_solid_harmonics(r, cosPhi, sinPhi, Ylm, max_l, perLFactor, perLmFactor);
}

template<typename T>
inline void SphHarmTensor<T>::evaluateVdl_raw(const T x,
                                              const T y,
                                              const T z,
                                              T* restrict sph_harm_vdl,
                                              int max_l,
                                              const FactorTables& tables,
                                              size_t offset)
{
  T* restrict Ylm = sph_harm_vdl;
  evaluate_unnormalized(x, y, z, Ylm, max_l, tables.perL, tables.perLm);

  constexpr T cnil(0);
  T* restrict sphGradX = component_plane(sph_harm_vdl, offset, 1);
  T* restrict sphGradY = component_plane(sph_harm_vdl, offset, 2);
  T* restrict sphGradZ = component_plane(sph_harm_vdl, offset, 3);

  sphGradX[0] = cnil;
  sphGradY[0] = cnil;
  sphGradZ[0] = cnil;

  for (int l = 1; l <= max_l; l++)
  {
    const T fac = tables.secondL[l];
    for (int m = -l; m <= l; m++)
    {
      const FixedVector<T, 3> dylm = gradient_step(l, m, fac, Ylm);
      const int lm = index(l, m);
      sphGradX[lm]    = dylm[0];
      sphGradY[lm]    = dylm[1];
      sphGradZ[lm]    = dylm[2];
    }
  }
}

template<typename T>
inline void SphHarmTensor<T>::evaluateVdl_impl(const T x,
                                               const T y,
                                               const T z,
                                               T* restrict sph_harm_vdl,
                                               int max_l,
                                               const FactorTables& tables,
                                               const T* norm_scale,
                                               size_t offset)
{
  const int Nlm = (max_l + 1) * (max_l + 1);
  evaluateVdl_raw(x, y, z, sph_harm_vdl, max_l, tables, offset);
  apply_norm_factors(norm_scale, Nlm, offset, sph_harm_vdl);

  T* restrict laplacianSlot = component_plane(sph_harm_vdl, offset, 4);
  for (int i = 0; i < Nlm; i++)
    laplacianSlot[i] = 0;
}
#pragma omp end declare target
template<typename T>
inline void SphHarmTensor<T>::evaluateVdl(T x, T y, T z)
{
  evaluateVdl_impl(x, y, z, sphValueStore.data(), MaxAngular, host_tables(), normalization_.data(), sphValueStore.capacity());
}


extern template class SphHarmTensor<float>;
extern template class SphHarmTensor<double>;
}
#endif
