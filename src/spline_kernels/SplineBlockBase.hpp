#ifndef SIMLIB_MULTI_USPLINE_BASE_HPP
#define SIMLIB_MULTI_USPLINE_BASE_HPP

#include <array>
#include <cstddef>
#include <vector>
#include <stdexcept>
#include <CoreContainers/CoreVector.h>
#include <CoreSoA/SoaStorage.h>
#include <CPU/VECTORIZED/simd_default_allocator.hpp>
#include "spline_kernels/spline_storage_traits.hpp"

namespace simlib
{

template<typename T>
class SplineBlockBase
{
protected:
  using SplineTable = typename spline_storage_traits<T, 3>::SplineTable;
  using component_type = typename spline_storage_traits<T, 3>::component_type;
  using EdgeCondition = typename spline_storage_traits<T, 3>::BoundaryKind;
  std::vector<SplineTable*> spline_blocks;
  const std::vector<size_t> block_starts_;

  SplineBlockBase(const std::vector<size_t>& offsets) : block_starts_(offsets) {}

  template<typename BCT>
  static auto buildEdgeConditions(const BCT& bc)
  {
    std::array<EdgeCondition, 3> axisConditions;
    axisConditions[0].left_kind = bc[0].left_kind;
    axisConditions[1].left_kind = bc[1].left_kind;
    axisConditions[2].left_kind = bc[2].left_kind;
    axisConditions[0].rBoundCode = bc[0].rBoundCode;
    axisConditions[1].rBoundCode = bc[1].rBoundCode;
    axisConditions[2].rBoundCode = bc[2].rBoundCode;
    axisConditions[0].left_value  = static_cast<T>(bc[0].left_value);
    axisConditions[1].left_value  = static_cast<T>(bc[1].left_value);
    axisConditions[2].left_value  = static_cast<T>(bc[2].left_value);
    axisConditions[0].rightVal  = static_cast<T>(bc[0].rightVal);
    axisConditions[1].rightVal  = static_cast<T>(bc[1].rightVal);
    axisConditions[2].rightVal  = static_cast<T>(bc[2].rightVal);
    return axisConditions;
  }

  void configureSpline(SplineTable& spline,
                   UniformAxis x_axis,
                   UniformAxis y_axis,
                   UniformAxis z_axis,
                   const EdgeCondition bc[3],
                   size_t aligned_spline_count,
                   size_t padded_spline_total);

public:
  SplineBlockBase(const SplineBlockBase& in)            = delete;
  SplineBlockBase& operator=(const SplineBlockBase& in) = delete;

  virtual ~SplineBlockBase() = default;

  size_t splineBlockTotal() const { return spline_blocks.size(); }
  const auto& getBlockStarts() const { return block_starts_; }

  SplineTable* getSplineHandle();

  SplineTable& blockAt(size_t block_rank) { return *spline_blocks[block_rank]; }
  const SplineTable& blockAt(size_t block_rank) const { return *spline_blocks[block_rank]; }

  void zero_denormals(size_t block_rank = 0) const;

  size_t aligned_spline_count() const;

  size_t padded_spline_total() const;

  size_t footprintBytes() const;


  void evaluate_value(const FixedVector<float, 3>& r, Vector<float, simd_default_allocator<float>>& psi);

  void evaluate_value(const FixedVector<double, 3>& r, Vector<double, simd_default_allocator<double>>& psi);

  void evaluate_vdl(const FixedVector<float, 3>& r,
                    Vector<float, simd_default_allocator<float>>& psi,
                    SoaStorage<float, 3>& per_ion_gradient,
                    SoaStorage<float, 3>& lap);

  void evaluate_vdl(const FixedVector<double, 3>& r,
                    Vector<double, simd_default_allocator<double>>& psi,
                    SoaStorage<double, 3>& per_ion_gradient,
                    SoaStorage<double, 3>& lap);

  void evaluate_vdh(const FixedVector<float, 3>& r,
                    Vector<float, simd_default_allocator<float>>& psi,
                    SoaStorage<float, 3>& per_ion_gradient,
                    SoaStorage<float, 6>& pair_hessian);

  void evaluate_vdh(const FixedVector<double, 3>& r,
                    Vector<double, simd_default_allocator<double>>& psi,
                    SoaStorage<double, 3>& per_ion_gradient,
                    SoaStorage<double, 6>& pair_hessian);


  void evaluate_vdhdh(const FixedVector<float, 3>& r,
                      Vector<float, simd_default_allocator<float>>& psi,
                      SoaStorage<float, 3>& per_ion_gradient,
                      SoaStorage<float, 6>& pair_hessian,
                      SoaStorage<float, 10>& hess_grad);

  void evaluate_vdhdh(const FixedVector<double, 3>& r,
                      Vector<double, simd_default_allocator<double>>& psi,
                      SoaStorage<double, 3>& per_ion_gradient,
                      SoaStorage<double, 6>& pair_hessian,
                      SoaStorage<double, 10>& hess_grad);

private:
  template<typename VT>
  void interpolate_value_impl(const FixedVector<VT, 3>& r, Vector<VT, simd_default_allocator<VT>>& psi);

  template<typename VT>
  void evaluate_vdl_impl(const FixedVector<VT, 3>& r,
                         Vector<VT, simd_default_allocator<VT>>& psi,
                         SoaStorage<VT, 3>& per_ion_gradient,
                         SoaStorage<VT, 3>& lap);

  template<typename VT>
  void evaluate_vdh_impl(const FixedVector<VT, 3>& r,
                         Vector<VT, simd_default_allocator<VT>>& psi,
                         SoaStorage<VT, 3>& per_ion_gradient,
                         SoaStorage<VT, 6>& pair_hessian);

  template<typename VT>
  void evaluate_vdhdh_impl(const FixedVector<VT, 3>& r,
                           Vector<VT, simd_default_allocator<VT>>& psi,
                           SoaStorage<VT, 3>& per_ion_gradient,
                           SoaStorage<VT, 6>& pair_hessian,
                           SoaStorage<VT, 10>& hess_grad);
};


extern template class SplineBlockBase<float>;
extern template class SplineBlockBase<double>;

}

#endif
