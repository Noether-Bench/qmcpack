#ifndef SPLINE_KERNELS_MULTI_USPLINE_EVAL_HPP
#define SPLINE_KERNELS_MULTI_USPLINE_EVAL_HPP

#include <algorithm>
#include "spline_kernels/spline_storage_traits.hpp"
#include "spline_kernels/MultiUsplineEval_helper.hpp"

#include "spline_kernels/MultiUsplineHostEval.hpp"



namespace spline_kernels
{
template<typename T>
struct scalar_type_of;
template<>
struct scalar_type_of<multi_UniformSpline_3d_s*>
{
  using type = float;
};
template<>
struct scalar_type_of<multi_UniformSpline_3d_d*>
{
  using type = double;
};

template<typename SPLINE_HANDLE, typename PT, typename VT>
inline void interpolate3d(const SPLINE_HANDLE& spline, const PT& r, VT& psi)
{
  interpolate_value_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2], psi.data(), 0,
                                                                               psi.size());
}

template<typename SPLINE_HANDLE, typename PT, typename VT>
inline void interpolate3d(const SPLINE_HANDLE& spline, const PT& r, VT& psi, int first, int last)
{
  interpolate_value_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2],
                                                                               psi.data() + first, first, last);
}

template<typename SPLINE_HANDLE, typename PT, typename VT, typename GT, typename LT>
inline void interpolate3d_vdl(const SPLINE_HANDLE& spline, const PT& r, VT& psi, GT& per_ion_gradient, LT& lap)
{
  evaluate_vdl_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2], psi.data(),
                                                                                 per_ion_gradient.data(), lap.data(), psi.size(), 0,
                                                                                 psi.size());
}

template<typename SPLINE_HANDLE, typename PT, typename VT, typename GT, typename LT>
inline void interpolate3d_vdl(const SPLINE_HANDLE& spline, const PT& r, VT& psi, GT& per_ion_gradient, LT& lap, int first, int last)
{
  evaluate_vdl_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2],
                                                                                 psi.data() + first,
                                                                                 per_ion_gradient.data() + first,
                                                                                 lap.data() + first, psi.size(), first,
                                                                                 last);
}

template<typename SPLINE_HANDLE, typename PT, typename VT, typename GT, typename HT>
inline void interpolate3d_vdh(const SPLINE_HANDLE& spline, const PT& r, VT& psi, GT& per_ion_gradient, HT& pair_hessian)
{
  evaluate_vdh_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2], psi.data(),
                                                                                 per_ion_gradient.data(), pair_hessian.data(), psi.size(),
                                                                                 0, psi.size());
}

template<typename SPLINE_HANDLE, typename PT, typename VT, typename GT, typename HT>
inline void interpolate3d_vdh(const SPLINE_HANDLE& spline, const PT& r, VT& psi, GT& per_ion_gradient, HT& pair_hessian, int first, int last)
{
  evaluate_vdh_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2],
                                                                                 psi.data() + first,
                                                                                 per_ion_gradient.data() + first,
                                                                                 pair_hessian.data() + first, psi.size(), first,
                                                                                 last);
}

template<typename SPLINE_HANDLE, typename PT, typename VT, typename GT, typename HT, typename GHT>
inline void interpolate3d_vdhdh(const SPLINE_HANDLE& spline, const PT& r, VT& psi, GT& per_ion_gradient, HT& pair_hessian, GHT& hess_grad)
{
  evaluate_vdhdh_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2], psi.data(),
                                                                                   per_ion_gradient.data(), pair_hessian.data(),
                                                                                   hess_grad.data(), psi.size(), 0,
                                                                                   psi.size());
}

template<typename SPLINE_HANDLE, typename PT, typename VT, typename GT, typename HT, typename GHT>
inline void interpolate3d_vdhdh(const SPLINE_HANDLE& spline,
                             const PT& r,
                             VT& psi,
                             GT& per_ion_gradient,
                             HT& pair_hessian,
                             GHT& hess_grad,
                             int first,
                             int last)
{
  evaluate_vdhdh_impl<typename scalar_type_of<SPLINE_HANDLE>::type, typename VT::value_type>(spline, r[0], r[1], r[2],
                                                                                   psi.data() + first,
                                                                                   per_ion_gradient.data() + first,
                                                                                   pair_hessian.data() + first,
                                                                                   hess_grad.data() + first, psi.size(),
                                                                                   first, last);
}

}
#endif
