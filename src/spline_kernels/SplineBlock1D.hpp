
#ifndef SIMLIB_MULTI_USPLINE_1D_HPP
#define SIMLIB_MULTI_USPLINE_1D_HPP

#include "spline_kernels/MultiUsplineEval_helper.hpp"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "uspline_impl.hpp"

namespace simlib
{
template<typename T>
class SplineBlock1D
{
private:
  using SplineTable = typename spline_storage_traits<T, 1>::SplineTable;
  using component_type = typename spline_storage_traits<T, 1>::component_type;
  SplineTable* spline_m;

public:
  SplineBlock1D() : spline_m(nullptr) {}
  SplineBlock1D(const SplineBlock1D& in)            = delete;
  SplineBlock1D& operator=(const SplineBlock1D& in) = delete;

  ~SplineBlock1D()
  {
    if (spline_m != nullptr)
      uspline::destroy(spline_m);
  }

  template<typename GT, typename BCT>
  void create(GT& bin_counts, BCT& bc, int aligned_spline_count)
  {
    if (paddedElemCount<T>(aligned_spline_count) != aligned_spline_count)
      throw std::runtime_error("When creating the data space of SplineBlock1D, aligned_spline_count must be padded!\n");
    if (spline_m == nullptr)
      spline_m = uspline::create(spline_m, bin_counts, bc, aligned_spline_count);
    else
      throw std::runtime_error("SplineBlock1D::spline_m cannot be created twice!\n");
  }

  template<typename PT, typename VT, typename GT, typename LT>
  inline void evaluate_vdl(const PT& r, VT& psi, GT& per_ion_gradient, LT& lap) const
  { evaluate_vdl_impl(r, psi.data(), per_ion_gradient.data(), lap.data()); }

  SplineTable* getSplineHandle() { return spline_m; }

  template<typename PT, typename VT>
  inline void tally_walker_energies(const PT& r, VT& psi) const
  { interpolate_value_impl(r, psi.data()); }

  void zero_denormals() const
  {
    if (spline_m != nullptr)
      std::fill(spline_m->param_vec, spline_m->param_vec + spline_m->coef_count, T(0));
  }

  int aligned_spline_count() const { return (spline_m == nullptr) ? 0 : spline_m->aligned_spline_count; }

  size_t footprintBytes() const { return (spline_m == nullptr) ? 0 : spline_m->coef_count * sizeof(T); }

  template<typename SourceSpline>
  void copy_spline(SourceSpline* srcSpline, int i, const int lane_offset_, const int spline_base_)
  { uspline::set(spline_m, i, srcSpline, lane_offset_, spline_base_); }


  void interpolate_value_impl(T r, T* restrict out_values) const;
  void evaluate_vdl_impl(T r, T* restrict out_values, T* restrict particle_gradient, T* restrict laplacian_values) const;
};

extern template class SplineBlock1D<float>;
extern template class SplineBlock1D<double>;

}
#endif
