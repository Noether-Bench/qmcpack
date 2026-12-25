

#include "OmpDevice/DeviceIntrinsics.hpp"

namespace simlib
{
namespace C2R
{
template<typename ST, typename TT>
inline void store_band(TT* restrict out, int index, int complexBandCount, ST re_part, ST im_part)
{
  const size_t out_index = index + device_math::min(index, complexBandCount);
  out[out_index]         = re_part;
  if (index < complexBandCount)
    out[out_index + 1] = im_part;
}

template<typename ST, typename TT>
inline void assign_value(int index,
                         int complexBandCount,
                         ST x,
                         ST y,
                         ST z,
                         const ST* restrict spline_eval_ptr,
                         const ST* restrict band_table,
                         TT* restrict result_buf_ptr)
{
  const ST* restrict band = band_table + 4 * index;

  ST s, c, p = x * band[0] + y * band[1] + z * band[2];
  device_math::sincos(p, &s, &c);

  const ST val_real = spline_eval_ptr[2 * index];
  const ST val_imag = spline_eval_ptr[2 * index + 1];
  store_band(result_buf_ptr, index, complexBandCount, val_real * c - val_imag * s, val_imag * c + val_real * s);
}

template<typename ST, typename TT>
inline void assign_vdl(int index,
                       int complexBandCount,
                       ST x,
                       ST y,
                       ST z,
                       const ST* restrict spline_eval_ptr,
                       size_t spline_padded_size,
                       const ST* restrict frame,
                       const ST* restrict band_table,
                       TT* restrict result_buf_ptr,
                       size_t orbital_padded_size)
{
  constexpr ST two(2);
  const ST* restrict val   = spline_eval_ptr + spline_padded_size * FieldSlots3D::VAL;
  const ST* restrict g0    = spline_eval_ptr + spline_padded_size * FieldSlots3D::DERIV_AXIS0;
  const ST* restrict g1    = spline_eval_ptr + spline_padded_size * FieldSlots3D::DERIV_AXIS1;
  const ST* restrict g2    = spline_eval_ptr + spline_padded_size * FieldSlots3D::DERIV_AXIS2;
  const ST* restrict laplacian_cart = spline_eval_ptr + spline_padded_size * FieldSlots3D::LAPLACIAN;

  const size_t jr = index << 1;
  const size_t ji = jr + 1;

  const ST* restrict band = band_table + 4 * index;
  const ST val_real = val[jr];
  const ST val_imag = val[ji];

  ST s, c, p = x * band[0] + y * band[1] + z * band[2];
  device_math::sincos(p, &s, &c);

  // [0]: real part, [1]: imaginary part
  ST d_cart[2][3];
  const auto lattice_to_cart = [&](size_t j, ST* d) {
    for (int row = 0; row < 3; ++row)
      d[row] = frame[row] * g0[j] + frame[3 + row] * g1[j] + frame[6 + row] * g2[j];
  };
  const auto k_dot = [&](const ST* d) { return band[0] * d[0] + band[1] * d[1] + band[2] * d[2]; };

  lattice_to_cart(jr, d_cart[0]);
  lattice_to_cart(ji, d_cart[1]);

  const ST laplacian_real = laplacian_cart[jr] - band[3] * val_real + two * k_dot(d_cart[1]);
  const ST laplacian_imag = laplacian_cart[ji] - band[3] * val_imag - two * k_dot(d_cart[0]);

  TT* restrict psi           = result_buf_ptr;
  TT* restrict laplacian_psi = result_buf_ptr + orbital_padded_size * 4;

  store_band(psi, index, complexBandCount, c * val_real - s * val_imag, c * val_imag + s * val_real);
  store_band(laplacian_psi, index, complexBandCount, c * laplacian_real - s * laplacian_imag,
             c * laplacian_imag + s * laplacian_real);
  for (int d = 0; d < 3; ++d)
  {
    const ST grad_real = d_cart[0][d] - val_imag * band[d];
    const ST grad_imag = d_cart[1][d] + val_real * band[d];
    store_band(result_buf_ptr + orbital_padded_size * (d + 1), index, complexBandCount, c * grad_real - s * grad_imag,
               c * grad_imag + s * grad_real);
  }
}
}
}
