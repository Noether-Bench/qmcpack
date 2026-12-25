
#include "SplineBlockBase.hpp"
#include "MultiUsplineEval.hpp"

namespace simlib
{

template<typename T>
typename SplineBlockBase<T>::SplineTable* SplineBlockBase<T>::getSplineHandle()
{
  if (spline_blocks.size() != 1)
    throw std::runtime_error("Bug! Cannot access splime_m. the number of spline_blocks is not 1.");
  return spline_blocks[0];
}

template<typename T>
void SplineBlockBase<T>::zero_denormals(size_t block_rank) const
{ std::fill(spline_blocks[block_rank]->param_vec, spline_blocks[block_rank]->param_vec + spline_blocks[block_rank]->coef_count, T(0)); }

template<typename T>
size_t SplineBlockBase<T>::aligned_spline_count() const
{
  size_t aligned_spline_count = 0;
  for (auto spline_m : spline_blocks)
    aligned_spline_count += spline_m->aligned_spline_count;
  return aligned_spline_count;
}

template<typename T>
size_t SplineBlockBase<T>::padded_spline_total() const
{
  size_t padded_spline_total = 0;
  for (auto spline_m : spline_blocks)
    padded_spline_total += spline_m->z_step;
  return padded_spline_total;
}

template<typename T>
size_t SplineBlockBase<T>::footprintBytes() const
{
  size_t total_coef_count = 0;
  for (auto spline_m : spline_blocks)
    total_coef_count += spline_m->coef_count;
  return total_coef_count * sizeof(T);
}

template<typename T>
template<typename VT>
void SplineBlockBase<T>::interpolate_value_impl(const FixedVector<VT, 3>& r, Vector<VT, simd_default_allocator<VT>>& psi)
{
  for (size_t ib = 0; ib < spline_blocks.size(); ib++)
  {
    const auto* spline_m(spline_blocks[ib]);
    if (spline_m->aligned_spline_count == 0)
      continue;
    spline_kernels::interpolate_value_impl<T, VT>(spline_m, r[0], r[1], r[2], psi.data() + block_starts_[ib], 0, spline_m->aligned_spline_count);
  }
}

template<typename T>
void SplineBlockBase<T>::evaluate_value(const FixedVector<float, 3>& r, Vector<float, simd_default_allocator<float>>& psi)
{ interpolate_value_impl(r, psi); }

template<typename T>
void SplineBlockBase<T>::evaluate_value(const FixedVector<double, 3>& r, Vector<double, simd_default_allocator<double>>& psi)
{ interpolate_value_impl(r, psi); }

template<typename T>
template<typename VT>
void SplineBlockBase<T>::evaluate_vdl_impl(const FixedVector<VT, 3>& r,
                                            Vector<VT, simd_default_allocator<VT>>& psi,
                                            SoaStorage<VT, 3>& per_ion_gradient,
                                            SoaStorage<VT, 3>& lap)
{
  for (size_t ib = 0; ib < spline_blocks.size(); ib++)
  {
    const auto* spline_m(spline_blocks[ib]);
    if (spline_m->aligned_spline_count == 0)
      continue;
    spline_kernels::evaluate_vdl_impl<T, VT>(spline_m, r[0], r[1], r[2], psi.data() + block_starts_[ib], per_ion_gradient.data() + block_starts_[ib],
                                      lap.data() + block_starts_[ib], psi.size(), 0, spline_m->aligned_spline_count);
  }
}

template<typename T>
void SplineBlockBase<T>::evaluate_vdl(const FixedVector<float, 3>& r,
                                       Vector<float, simd_default_allocator<float>>& psi,
                                       SoaStorage<float, 3>& per_ion_gradient,
                                       SoaStorage<float, 3>& lap)
{ evaluate_vdl_impl(r, psi, per_ion_gradient, lap); }

template<typename T>
void SplineBlockBase<T>::evaluate_vdl(const FixedVector<double, 3>& r,
                                       Vector<double, simd_default_allocator<double>>& psi,
                                       SoaStorage<double, 3>& per_ion_gradient,
                                       SoaStorage<double, 3>& lap)
{ evaluate_vdl_impl(r, psi, per_ion_gradient, lap); }

template<typename T>
template<typename VT>
void SplineBlockBase<T>::evaluate_vdh_impl(const FixedVector<VT, 3>& r,
                                            Vector<VT, simd_default_allocator<VT>>& psi,
                                            SoaStorage<VT, 3>& per_ion_gradient,
                                            SoaStorage<VT, 6>& pair_hessian)
{
  for (size_t ib = 0; ib < spline_blocks.size(); ib++)
  {
    const auto* spline_m(spline_blocks[ib]);
    if (spline_m->aligned_spline_count == 0)
      continue;
    spline_kernels::evaluate_vdh_impl<T, VT>(spline_m, r[0], r[1], r[2], psi.data() + block_starts_[ib], per_ion_gradient.data() + block_starts_[ib],
                                      pair_hessian.data() + block_starts_[ib], psi.size(), 0, spline_m->aligned_spline_count);
  }
}

template<typename T>
void SplineBlockBase<T>::evaluate_vdh(const FixedVector<float, 3>& r,
                                       Vector<float, simd_default_allocator<float>>& psi,
                                       SoaStorage<float, 3>& per_ion_gradient,
                                       SoaStorage<float, 6>& pair_hessian)
{ evaluate_vdh_impl(r, psi, per_ion_gradient, pair_hessian); }

template<typename T>
void SplineBlockBase<T>::evaluate_vdh(const FixedVector<double, 3>& r,
                                       Vector<double, simd_default_allocator<double>>& psi,
                                       SoaStorage<double, 3>& per_ion_gradient,
                                       SoaStorage<double, 6>& pair_hessian)
{ evaluate_vdh_impl(r, psi, per_ion_gradient, pair_hessian); }

template<typename T>
template<typename VT>
void SplineBlockBase<T>::evaluate_vdhdh_impl(const FixedVector<VT, 3>& r,
                                              Vector<VT, simd_default_allocator<VT>>& psi,
                                              SoaStorage<VT, 3>& per_ion_gradient,
                                              SoaStorage<VT, 6>& pair_hessian,
                                              SoaStorage<VT, 10>& hess_grad)
{
  for (size_t ib = 0; ib < spline_blocks.size(); ib++)
  {
    const auto* spline_m(spline_blocks[ib]);
    if (spline_m->aligned_spline_count == 0)
      continue;
    spline_kernels::evaluate_vdhdh_impl<T, VT>(spline_m, r[0], r[1], r[2], psi.data() + block_starts_[ib],
                                        per_ion_gradient.data() + block_starts_[ib], pair_hessian.data() + block_starts_[ib],
                                        hess_grad.data() + block_starts_[ib], psi.size(), 0, spline_m->aligned_spline_count);
  }
}

template<typename T>
void SplineBlockBase<T>::evaluate_vdhdh(const FixedVector<float, 3>& r,
                                         Vector<float, simd_default_allocator<float>>& psi,
                                         SoaStorage<float, 3>& per_ion_gradient,
                                         SoaStorage<float, 6>& pair_hessian,
                                         SoaStorage<float, 10>& hess_grad)
{ evaluate_vdhdh_impl(r, psi, per_ion_gradient, pair_hessian, hess_grad); }

template<typename T>
void SplineBlockBase<T>::evaluate_vdhdh(const FixedVector<double, 3>& r,
                                         Vector<double, simd_default_allocator<double>>& psi,
                                         SoaStorage<double, 3>& per_ion_gradient,
                                         SoaStorage<double, 6>& pair_hessian,
                                         SoaStorage<double, 10>& hess_grad)
{ evaluate_vdhdh_impl(r, psi, per_ion_gradient, pair_hessian, hess_grad); }


template<typename T>
void SplineBlockBase<T>::configureSpline(typename SplineBlockBase<T>::SplineTable& spline,
                                      UniformAxis x_axis,
                                      UniformAxis y_axis,
                                      UniformAxis z_axis,
                                      const typename SplineBlockBase<T>::EdgeCondition bc[3],
                                      size_t aligned_spline_count,
                                      size_t padded_spline_total)
{
  auto& xBC          = bc[0];
  auto& yBC          = bc[1];
  auto& zBC          = bc[2];
  spline.spline_kind      = spline_storage_traits<T, 3>::spline_kind;
  spline.scalar_type       = spline_storage_traits<T, 3>::scalar_type;
  spline.xBC         = xBC;
  spline.yBC         = yBC;
  spline.zBC         = zBC;
  spline.aligned_spline_count = aligned_spline_count;

  int Mx = x_axis.num;
  int My = y_axis.num;
  int Mz = z_axis.num;
  int Nx, Ny, Nz;

  if (xBC.left_kind == CYCLIC || xBC.left_kind == SIGN_FLIP_PERIODIC)
    Nx = Mx + 3;
  else
    Nx = Mx + 2;
  x_axis.delta     = (x_axis.end - x_axis.start) / (double)(Nx - 3);
  x_axis.inv_step = 1.0 / x_axis.delta;
  spline.x_axis    = x_axis;

  if (yBC.left_kind == CYCLIC || yBC.left_kind == SIGN_FLIP_PERIODIC)
    Ny = My + 3;
  else
    Ny = My + 2;
  y_axis.delta     = (y_axis.end - y_axis.start) / (double)(Ny - 3);
  y_axis.inv_step = 1.0 / y_axis.delta;
  spline.y_axis    = y_axis;

  if (zBC.left_kind == CYCLIC || zBC.left_kind == SIGN_FLIP_PERIODIC)
    Nz = Mz + 3;
  else
    Nz = Mz + 2;
  z_axis.delta     = (z_axis.end - z_axis.start) / (double)(Nz - 3);
  z_axis.inv_step = 1.0 / z_axis.delta;
  spline.z_axis    = z_axis;

  spline.x_pitch = (size_t)Ny * (size_t)Nz * padded_spline_total;
  spline.y_coef_stride = Nz * padded_spline_total;
  spline.z_step = padded_spline_total;

  spline.coef_count = (size_t)Nx * spline.x_pitch;
}

template class SplineBlockBase<float>;
template class SplineBlockBase<double>;
}
