
#include "CubicSplineFunctor.h"

namespace simlib
{
namespace
{
template<typename ELEM_TYPE>
struct SplineTableView
{
  ELEM_TYPE** coef_ptrs;
  ELEM_TYPE* inv_grid_step;
  ELEM_TYPE* cutoffs;
  int* top_index;

  SplineTableView(char* buffer, const int group_count)
      : coef_ptrs(reinterpret_cast<ELEM_TYPE**>(buffer)),
        inv_grid_step(reinterpret_cast<ELEM_TYPE*>(buffer + sizeof(ELEM_TYPE*) * group_count)),
        cutoffs(inv_grid_step + group_count),
        top_index(reinterpret_cast<int*>(buffer + (sizeof(ELEM_TYPE*) + sizeof(ELEM_TYPE) * 2) * group_count))
  {}
};

template<typename ELEM_TYPE>
void fill_spline_tables(const SplineTableView<ELEM_TYPE>& tables,
                        const int group_count,
                        const RadialEvaluator<ELEM_TYPE>* const group_functors[])
{
  for (int ig = 0; ig < group_count; ig++)
    if (group_functors[ig])
    {
      const auto& bsp         = dynamic_cast<const CubicSplineFunctor<ELEM_TYPE>&>(*group_functors[ig]);
      tables.coef_ptrs[ig]         = bsp.spline_coefs_->offload_pointer();
      tables.inv_grid_step[ig] = bsp.InvGridStep;
      tables.cutoffs[ig] = bsp.cutoff_distance;
      tables.top_index[ig]     = bsp.getTopIndex();
    }
    else
    {
      tables.coef_ptrs[ig]         = nullptr;
      tables.inv_grid_step[ig] = 0.0;
      tables.cutoffs[ig] = 0.0;
      tables.top_index[ig]     = 0;
    }
}

template<typename ELEM_TYPE>
ELEM_TYPE radial_value_and_derivs(const SplineTableView<ELEM_TYPE>& tables,
                                  const int ig,
                                  const ELEM_TYPE r,
                                  ELEM_TYPE& uFirstDeriv,
                                  ELEM_TYPE& uSecondDeriv)
{
  const ELEM_TYPE* param_vec = tables.coef_ptrs[ig];
  ELEM_TYPE InvGridStep      = tables.inv_grid_step[ig];
  ELEM_TYPE cutoff_distance  = tables.cutoffs[ig];
  const int top_index        = tables.top_index[ig];

  ELEM_TYPE u(0);
  uFirstDeriv  = ELEM_TYPE(0);
  uSecondDeriv = ELEM_TYPE(0);
  if (r < cutoff_distance)
  {
    u = CubicSplineFunctor<ELEM_TYPE>::evaluate_spline(r, param_vec, InvGridStep, top_index, uFirstDeriv, uSecondDeriv);
    uFirstDeriv *= ELEM_TYPE(1) / r;
  }
  return u;
}
} // namespace

template<typename ELEM_TYPE>
void CubicSplineFunctor<ELEM_TYPE>::batch_evaluateVDL(const int iat,
                                          const int radial_group_total,
                                          const RadialEvaluator<ELEM_TYPE>* const radial_function_ptrs[],
                                          const int source_point_total,
                                          const int* source_species_ids,
                                          const int nw,
                                          ELEM_TYPE* batch_vdl,
                                          const int padded_row_length,
                                          const ELEM_TYPE* batch_separations,
                                          ELEM_TYPE* batch_currentU,
                                          TransferBuffer& host_device_xfer) const
{
  constexpr unsigned DIM = CORE_DIM;
  static_assert(DIM == 3, "only support 3D due to explicit x,y,z coded.");
  const size_t row_stride = padded_row_length * (DIM + 1);

  host_device_xfer.resize((sizeof(ELEM_TYPE*) + sizeof(ELEM_TYPE) * 2 + sizeof(int)) * radial_group_total);
  const SplineTableView<ELEM_TYPE> host_tables(host_device_xfer.data(), radial_group_total);
  fill_spline_tables(host_tables, radial_group_total, radial_function_ptrs);

  auto* staging_buf_ptr = host_device_xfer.data();

  #pragma omp target teams distribute map(always, to: staging_buf_ptr[:host_device_xfer.size()]) \
      map(to: source_species_ids[:source_point_total]) \
      map(to: batch_separations[:row_stride*nw]) \
      map(from: batch_currentU[:padded_row_length*3*nw]) \
      map(always, from: batch_vdl[:(DIM+2)*nw])
  for (int ip = 0; ip < nw; ip++)
  {
    ELEM_TYPE u_total(0);
    ELEM_TYPE gradient_sum_x(0);
    ELEM_TYPE gradient_sum_y(0);
    ELEM_TYPE gradient_sum_z(0);
    ELEM_TYPE laplacian_values(0);

    const ELEM_TYPE* pair_separation   = batch_separations + ip * row_stride;
    const ELEM_TYPE* disp_x = pair_separation + padded_row_length;
    const ELEM_TYPE* disp_y = pair_separation + padded_row_length * 2;
    const ELEM_TYPE* disp_z = pair_separation + padded_row_length * 3;

    const SplineTableView<ELEM_TYPE> tables(staging_buf_ptr, radial_group_total);

    ELEM_TYPE* u_row   = batch_currentU + ip * padded_row_length * 3;
    ELEM_TYPE* d2u_row = u_row + padded_row_length;
    ELEM_TYPE* du_row  = u_row + padded_row_length * 2;

    #pragma omp parallel for reduction(+: u_total, gradient_sum_x, gradient_sum_y, gradient_sum_z, laplacian_values)
    for (int j = 0; j < source_point_total; j++)
    {
      if (j == iat)
        continue;
      ELEM_TYPE uFirstDeriv;
      ELEM_TYPE uSecondDeriv;
      const ELEM_TYPE u = radial_value_and_derivs(tables, source_species_ids[j], pair_separation[j], uFirstDeriv, uSecondDeriv);
      u_row[j]   = u;
      du_row[j]  = uFirstDeriv;
      d2u_row[j] = uSecondDeriv;
      u_total += u;
      laplacian_values += uSecondDeriv + (DIM - 1) * uFirstDeriv;
      gradient_sum_x += uFirstDeriv * disp_x[j];
      gradient_sum_y += uFirstDeriv * disp_y[j];
      gradient_sum_z += uFirstDeriv * disp_z[j];
    }

    ELEM_TYPE* vgl = batch_vdl + ip * (DIM + 2);
    vgl[0]    = u_total;
    vgl[1]    = -gradient_sum_x;
    vgl[2]    = -gradient_sum_y;
    vgl[3]    = -gradient_sum_z;
    vgl[4]    = -laplacian_values;
  }
}

template<typename ELEM_TYPE>
void CubicSplineFunctor<ELEM_TYPE>::batch_evaluateV(const int radial_group_total,
                                        const RadialEvaluator<ELEM_TYPE>* const radial_function_ptrs[],
                                        const int source_point_total,
                                        const int* source_species_ids,
                                        const int pair_total,
                                        const int* pair_anchor_index,
                                        const ELEM_TYPE* batch_separations,
                                        const int row_stride,
                                        ELEM_TYPE* batch_output_values,
                                        TransferBuffer& host_device_xfer) const
{
  host_device_xfer.resize((sizeof(ELEM_TYPE*) + sizeof(ELEM_TYPE) * 2 + sizeof(int)) * radial_group_total);
  const SplineTableView<ELEM_TYPE> host_tables(host_device_xfer.data(), radial_group_total);
  fill_spline_tables(host_tables, radial_group_total, radial_function_ptrs);

  auto* staging_buf_ptr = host_device_xfer.data();

  #pragma omp target teams distribute map(always, to:staging_buf_ptr[:host_device_xfer.size()]) \
      map(to: source_species_ids[:source_point_total]) \
      map(to:pair_anchor_index[:pair_total], batch_separations[:row_stride*pair_total]) \
      map(always, from:batch_output_values[:pair_total])
  for (int ip = 0; ip < pair_total; ip++)
  {
    ELEM_TYPE sum               = 0;
    const ELEM_TYPE* pair_separation       = batch_separations + ip * row_stride;
    const SplineTableView<ELEM_TYPE> tables(staging_buf_ptr, radial_group_total);
    const int self_index = pair_anchor_index[ip];
    #pragma omp parallel for reduction(+: sum)
    for (int j = 0; j < source_point_total; j++)
    {
      const int ig        = source_species_ids[j];
      const ELEM_TYPE* param_vec   = tables.coef_ptrs[ig];
      ELEM_TYPE InvGridStep      = tables.inv_grid_step[ig];
      ELEM_TYPE cutoff_distance  = tables.cutoffs[ig];
      const int top_index = tables.top_index[ig];

      ELEM_TYPE r = pair_separation[j];
      if (j != self_index && r < cutoff_distance)
        sum += evaluate_spline(r, param_vec, InvGridStep, top_index);
    }
    batch_output_values[ip] = -sum;
  }
}

template<typename ELEM_TYPE>
void CubicSplineFunctor<ELEM_TYPE>::batch_updateVDL(const int iat,
                                        const int radial_group_total,
                                        const RadialEvaluator<ELEM_TYPE>* const radial_function_ptrs[],
                                        const int source_point_total,
                                        const int* source_species_ids,
                                        const int nw,
                                        ELEM_TYPE* batch_vdl,
                                        const int padded_row_length,
                                        const ELEM_TYPE* batch_separations,
                                        const std::vector<bool>& accepted_flags,
                                        ELEM_TYPE* batch_proposedU,
                                        ELEM_TYPE* batch_currentU,
                                        TransferBuffer& host_device_xfer) const
{
  constexpr unsigned DIM = CORE_DIM;
  static_assert(DIM == 3, "only support 3D due to explicit x,y,z coded.");
  const size_t row_stride = padded_row_length * (DIM + 1);

  host_device_xfer.resize((sizeof(ELEM_TYPE*) + sizeof(ELEM_TYPE) * 2 + sizeof(int)) * radial_group_total + nw * sizeof(int));
  const SplineTableView<ELEM_TYPE> host_tables(host_device_xfer.data(), radial_group_total);
  int* moved_walker_slots = host_tables.top_index + radial_group_total;

  fill_spline_tables(host_tables, radial_group_total, radial_function_ptrs);

  int accepted_walker_total = 0;
  for (int iw = 0; iw < nw; iw++)
    if (accepted_flags[iw])
      moved_walker_slots[accepted_walker_total++] = iw;

  auto* staging_buf_ptr = host_device_xfer.data();

  #pragma omp target teams distribute map(always, to: staging_buf_ptr[:host_device_xfer.size()]) \
      map(to: source_species_ids[:source_point_total]) \
      map(to: batch_separations[:2 * row_stride * nw]) \
      map(to: batch_vdl[:(DIM+2)*nw]) \
      map(always, from: batch_proposedU[:nw * padded_row_length * (DIM + 2)])
  for (int iw = 0; iw < accepted_walker_total; iw++)
  {
    const SplineTableView<ELEM_TYPE> tables(staging_buf_ptr, radial_group_total);
    int* moved_walker_slots = tables.top_index + radial_group_total;
    const int ip          = moved_walker_slots[iw];

    const ELEM_TYPE* dist_trial   = batch_separations + ip * row_stride;
    const ELEM_TYPE* disp_x_trial = dist_trial + padded_row_length;
    const ELEM_TYPE* disp_y_trial = dist_trial + padded_row_length * 2;
    const ELEM_TYPE* disp_z_trial = dist_trial + padded_row_length * 3;

    const ELEM_TYPE* dist_current   = batch_separations + (ip + nw) * row_stride;
    const ELEM_TYPE* disp_x_current = dist_current + padded_row_length;
    const ELEM_TYPE* disp_y_current = dist_current + padded_row_length * 2;
    const ELEM_TYPE* disp_z_current = dist_current + padded_row_length * 3;

    ELEM_TYPE* Uat    = batch_proposedU + ip * padded_row_length;
    ELEM_TYPE* gradU_x = batch_proposedU + padded_row_length * nw + ip * padded_row_length * DIM;
    ELEM_TYPE* gradU_y = gradU_x + padded_row_length;
    ELEM_TYPE* gradU_z = gradU_y + padded_row_length;
    ELEM_TYPE* lapU  = batch_proposedU + padded_row_length * (DIM + 1) * nw + ip * padded_row_length;

    ELEM_TYPE* proposed_u_table = batch_currentU + ip * padded_row_length * 3;

    #pragma omp parallel for
    for (int j = 0; j < source_point_total; j++)
    {
      if (j == iat)
        continue;
      ELEM_TYPE uFirstDeriv;
      ELEM_TYPE uSecondDeriv;
      const ELEM_TYPE u = radial_value_and_derivs(tables, source_species_ids[j], dist_current[j], uFirstDeriv, uSecondDeriv);
      ELEM_TYPE proposed_value      = proposed_u_table[j];
      ELEM_TYPE proposed_radial_deriv   = proposed_u_table[j + padded_row_length * 2];
      ELEM_TYPE proposed_radial_lapl = proposed_u_table[j + padded_row_length];
      Uat[j] += proposed_value - u;
      gradU_x[j] -= disp_x_trial[j] * proposed_radial_deriv + disp_x_current[j] * uFirstDeriv;
      gradU_y[j] -= disp_y_trial[j] * proposed_radial_deriv + disp_y_current[j] * uFirstDeriv;
      gradU_z[j] -= disp_z_trial[j] * proposed_radial_deriv + disp_z_current[j] * uFirstDeriv;
      constexpr ELEM_TYPE lap_factor(DIM - 1);
      lapU[j] -= proposed_radial_lapl + lap_factor * proposed_radial_deriv - (uSecondDeriv + lap_factor * uFirstDeriv);
    }
    ELEM_TYPE* vgl   = batch_vdl + ip * (DIM + 2);
    Uat[iat]    = vgl[0];
    gradU_x[iat] = -vgl[1];
    gradU_y[iat] = -vgl[2];
    gradU_z[iat] = -vgl[3];
    lapU[iat]  = vgl[4];
  }
}

template struct CubicSplineFunctor<float>;
template struct CubicSplineFunctor<double>;

}
