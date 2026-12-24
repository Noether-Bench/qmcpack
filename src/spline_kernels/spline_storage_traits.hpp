#ifndef SIMLIB_SPLINE_STORAGE_TRAITS_H
#define SIMLIB_SPLINE_STORAGE_TRAITS_H


#include "uspline/spline_base.h"
#include "uspline/uspline_structs.h"
#include "uspline/multi_uniform_spline_structs.h"

namespace simlib
{
template<typename T, unsigned D>
struct spline_storage_traits
{};

template<>
struct spline_storage_traits<float, 3>
{
  using SplineTable                       = multi_UniformSpline_3d_s;
  using BoundaryKind                           = BoundarySpec_s;
  using component_type                        = float;
  using value_type                       = float;
  static const spline_code spline_kind        = PACKED_3D;
  static const spline_code single_precision_layout = U3D;
  static const storage_type scalar_type           = STORE_SINGLE;
};

template<>
struct spline_storage_traits<double, 3>
{
  using SplineTable                       = multi_UniformSpline_3d_d;
  using BoundaryKind                           = BoundarySpec_d;
  using component_type                        = double;
  using value_type                       = double;
  static const spline_code spline_kind        = PACKED_3D;
  static const spline_code single_precision_layout = U3D;
  static const storage_type scalar_type           = STORE_DOUBLE;
};

template<>
struct spline_storage_traits<float, 1>
{
  using SplineTable       = multi_UniformSpline_1d_s;
  using BoundaryKind           = BoundarySpec_s;
  using SplineCoefType         = float;
  using component_type        = float;
  using value_type       = float;
};

template<>
struct spline_storage_traits<double, 1>
{
  using SplineTable       = multi_UniformSpline_1d_d;
  using BoundaryKind           = BoundarySpec_d;
  using SplineCoefType         = double;
  using component_type        = double;
  using value_type       = double;
};

}
#endif
