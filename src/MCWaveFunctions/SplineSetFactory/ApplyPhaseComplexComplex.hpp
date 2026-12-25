

#include "OmpDevice/DeviceIntrinsics.hpp"

namespace simlib
{
namespace C2C
{
template<typename ST>
inline void eval_phase(ST x, ST y, ST z, const ST* restrict band, ST& s, ST& c)
{
  const ST p = x * band[0] + y * band[1] + z * band[2];
  device_math::sincos(p, &s, &c);
}

template<typename ST, typename TT>
inline void assign_value(ST x,
                     ST y,
                     ST z,
                     TT* restrict result_buf_ptr,
                     const ST* restrict spline_eval_ptr,
                     const ST* restrict band_table,
                     int index)
{
  ST s, c;
  eval_phase(x, y, z, band_table + 4 * index, s, c);

  const ST val_real      = spline_eval_ptr[index * 2];
  const ST val_imag      = spline_eval_ptr[index * 2 + 1];
  result_buf_ptr[index] = TT(val_real * c - val_imag * s, val_imag * c + val_real * s);
}

template<typename ST>
inline void cartesian_derivs(const ST* restrict frame,
                             const ST* restrict g0,
                             const ST* restrict g1,
                             const ST* restrict g2,
                             size_t j,
                             ST d[3])
{
  for (int row = 0; row < 3; ++row)
    d[row] = frame[row] * g0[j] + frame[3 + row] * g1[j] + frame[6 + row] * g2[j];
}

/// unphased Laplacian from the spline Laplacian, the value and the transformed derivatives
template<typename ST>
inline void unphased_laplacian(const ST lap[2],
                               ST val_real,
                               ST val_imag,
                               const ST* restrict band,
                               const ST d_re[3],
                               const ST d_im[3],
                               ST& lap_real,
                               ST& lap_imag)
{
  constexpr ST two(2);
  lap_real = lap[0] + band[3] * val_real - two * (band[0] * d_im[0] + band[1] * d_im[1] + band[2] * d_im[2]);
  lap_imag = lap[1] + band[3] * val_imag + two * (band[0] * d_re[0] + band[1] * d_re[1] + band[2] * d_re[2]);
}

template<typename ST, typename TT>
inline TT phased(ST c, ST s, ST re, ST im)
{
  return TT(c * re - s * im, c * im + s * re);
}

template<typename ST, typename TT>
inline void assign_vdl(ST x,
                       ST y,
                       ST z,
                       TT* restrict result_buf_ptr,
                       size_t orbital_padded_size,
                       const ST* restrict spline_eval_ptr,
                       size_t spline_padded_size,
                       const ST* restrict frame,
                       const ST* restrict band_table,
                       int index)
{
  const auto field_row = [=](int field) { return spline_eval_ptr + spline_padded_size * field; };
  const auto spline_at = [=](int field, size_t j) { return spline_eval_ptr[spline_padded_size * field + j]; };

  const size_t jr = index << 1;
  const size_t ji = jr + 1;

  const ST* restrict band = band_table + 4 * index;
  const ST val_real = spline_at(FieldSlots3D::VAL, jr);
  const ST val_imag = spline_at(FieldSlots3D::VAL, ji);

  ST s, c;
  eval_phase(x, y, z, band, s, c);

  ST d_re[3], d_im[3];
  cartesian_derivs(frame, field_row(FieldSlots3D::DERIV_AXIS0), field_row(FieldSlots3D::DERIV_AXIS1),
                   field_row(FieldSlots3D::DERIV_AXIS2), jr, d_re);
  cartesian_derivs(frame, field_row(FieldSlots3D::DERIV_AXIS0), field_row(FieldSlots3D::DERIV_AXIS1),
                   field_row(FieldSlots3D::DERIV_AXIS2), ji, d_im);

  const ST lap_spline[2] = {spline_at(FieldSlots3D::LAPLACIAN, jr), spline_at(FieldSlots3D::LAPLACIAN, ji)};
  ST laplacian_real, laplacian_imag;
  unphased_laplacian(lap_spline, val_real, val_imag, band, d_re, d_im, laplacian_real, laplacian_imag);

  TT* restrict psi           = result_buf_ptr;
  TT* restrict laplacian_psi = result_buf_ptr + orbital_padded_size * 4;

  psi[index]           = phased<ST, TT>(c, s, val_real, val_imag);
  laplacian_psi[index] = phased<ST, TT>(c, s, laplacian_real, laplacian_imag);
  for (int d = 0; d < 3; ++d)
  {
    const ST grad_re = d_re[d] - val_imag * band[d];
    const ST grad_im = d_im[d] + val_real * band[d];
    result_buf_ptr[orbital_padded_size * (d + 1) + index] = phased<ST, TT>(c, s, grad_re, grad_im);
  }
}
}
}
