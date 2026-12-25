

#ifndef SIMLIB_METRIC_PROJECTION_HPP
#define SIMLIB_METRIC_PROJECTION_HPP

namespace simlib
{

enum FieldSlots3D
{
  VAL = 0,
  SECOND_DERIV_00,
  SECOND_DERIV_11,
  SECOND_DERIV_22,
  SECOND_DERIV_01,
  SECOND_DERIV_02,
  SECOND_DERIV_12,
  DERIV_AXIS0,
  DERIV_AXIS1,
  DERIV_AXIS2,
  LAPLACIAN,
  FIELD_COUNT
};

/// entries of the device table of the reciprocal frame
constexpr int FRAME_TABLE_SIZE = 15;

template<typename ST, typename BASIS, typename METRIC>
inline void fill_frame_table(const BASIS& recip_basis, const METRIC& metric, ST* table)
{
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 3; ++col)
      table[3 * col + row] = recip_basis[3 * row + col];
  for (int d = 0; d < 3; ++d)
    table[9 + d] = metric[4 * d];
  table[12] = ST(metric[1]) + ST(metric[3]);
  table[13] = ST(metric[2]) + ST(metric[6]);
  table[14] = ST(metric[5]) + ST(metric[7]);
}

template<typename T>
inline T PackedTrace(T h00, T h01, T h02, T h11, T h12, T h22, const T gg[6])
{ return h00 * gg[0] + h01 * gg[1] + h02 * gg[2] + h11 * gg[3] + h12 * gg[4] + h22 * gg[5]; }

template<typename T>
T bilinear_form(T h00, T h01, T h02, T h11, T h12, T h22, T g1x, T g1y, T g1z, T g2x, T g2y, T g2z)
{
  return g1x * g2x * h00 + g1x * g2y * h01 + g1x * g2z * h02 + g1y * g2x * h01 + g1y * g2y * h11 + g1y * g2z * h12 +
      g1z * g2x * h02 + g1z * g2y * h12 + g1z * g2z * h22;
}
template<typename T>
T contract_third(T third_000,
              T third_001,
              T third_002,
              T third_011,
              T third_012,
              T third_022,
              T third_111,
              T third_112,
              T third_122,
              T third_222,
              T g1x,
              T g1y,
              T g1z,
              T g2x,
              T g2y,
              T g2z,
              T g3x,
              T g3y,
              T g3z)
{
  return third_000 * (g1x * g2x * g3x) + third_001 * (g1x * g2x * g3y + g1x * g2y * g3x + g1y * g2x * g3x) +
      third_002 * (g1x * g2x * g3z + g1x * g2z * g3x + g1z * g2x * g3x) +
      third_011 * (g1x * g2y * g3y + g1y * g2x * g3y + g1y * g2y * g3x) +
      third_012 *
      (g1x * g2y * g3z + g1x * g2z * g3y + g1y * g2x * g3z + g1y * g2z * g3x + g1z * g2x * g3y + g1z * g2y * g3x) +
      third_022 * (g1x * g2z * g3z + g1z * g2x * g3z + g1z * g2z * g3x) + third_111 * (g1y * g2y * g3y) +
      third_112 * (g1y * g2y * g3z + g1y * g2z * g3y + g1z * g2y * g3y) +
      third_122 * (g1y * g2z * g3z + g1z * g2y * g3z + g1z * g2z * g3y) + third_222 * (g1z * g2z * g3z);
}

}

#endif
