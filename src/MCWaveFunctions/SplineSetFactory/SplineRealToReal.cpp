

#include "SplineRealToReal.h"
#include "Threading/OmpSupport.h"
#include "spline_kernels/SplineBlock.hpp"
#include "spline_kernels/MultiUsplineOffloadMapper.hpp"
#include "MCWaveFunctions/SplineSetFactory/metric_projection.hpp"
#include "Backends/CPU/BLAS.hpp"
#include "CPU/VECTORIZED/inner_product.hpp"
#include "OmpDevice/DeviceIntrinsics.hpp"
#include <algorithm>
#include <cstdint>

namespace simlib
{
namespace
{
/// +1 for an even and -1 for an odd sign flag
template<typename ST>
inline ST image_sign_factor(int image_sign)
{
  return (image_sign & 1) ? ST(-1) : ST(1);
}

/// sign followed by the wrapped fractional coordinates, four consecutive values
template<typename ST, typename POS>
inline void stage_signed_position(int image_sign, const POS& ru, ST* dst)
{
  dst[0] = image_sign_factor<ST>(image_sign);
  dst[1] = ru[0];
  dst[2] = ru[1];
  dst[3] = ru[2];
}

inline int clamp_band_end(int last, size_t band_count) { return last > band_count ? band_count : last; }

/// range one team reduces over: its chunk of the padded range, cut at the requested count
struct TeamChunk
{
  size_t begin;
  size_t end;
};

inline TeamChunk team_chunk_range(size_t items_per_team, int team, size_t padded_count, size_t wanted_count)
{
  const size_t begin = items_per_team * team;
  const size_t last  = device_math::min(begin + items_per_team, padded_count);
  return {begin, device_math::min(last, wanted_count)};
}

/// add one row of per-team partials in team order
template<typename T, typename ROW>
inline T sum_team_partials(const ROW& partials, int team_count)
{
  T total(0);
  for (int team = 0; team < team_count; ++team)
    total += partials[team];
  return total;
}
} // namespace

template<typename ST>
SplineRealToReal<ST>::SplineRealToReal(const std::string& buffer_label,
                         size_t size,
                         const PeriodicCell& unit_lattice,
                         std::unique_ptr<SplineBlockBase<ST>>&& multi_spline,
                         std::unique_ptr<MultiUsplineOffloadMapperBase<ST>> offload_evaluator)
    : SplineOrbitalSet(buffer_label, size, unit_lattice),
      offload_stopwatch_(allocGlobalTimer("SplineComplexToReal::offload", timer_level_detailed)),
      GGt(dot(swapped_axes(unit_lattice.G), unit_lattice.G)),
      frame_table_offload(std::make_shared<DeviceVector<ST>>(FRAME_TABLE_SIZE)),
      SplineStore(std::move(multi_spline)),
      device_mirror_(std::move(offload_evaluator))
{
  fill_frame_table(cell_lattice_.G, GGt, frame_table_offload->data());
  frame_table_offload->syncToDevice();
}

template<typename ST>
SplineRealToReal<ST>::SplineRealToReal(const SplineRealToReal& in) = default;

template<typename ST>
void SplineRealToReal<ST>::finishConstruction()
{
  if (device_mirror_)
    device_mirror_->pushToDevice();
}

template<typename ST>
void SplineRealToReal<ST>::evaluateValuesOnly(const ParticleSystem& P, const int iat, OrbitalValues& psi)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru;
  int image_sign = mapToUnitCell(r, ru);

  SplineStore->evaluate_value(ru, myV);
  assign_value(image_sign, myV, psi, 0, psi.size());
}

template<typename ST>
void SplineRealToReal<ST>::computeDetRatios(const ProbeParticleSet& VP,
                                      OrbitalValues& psi,
                                      const OrbitalValues& inverse_vec,
                                      std::vector<ValueType>& ratio_values)
{
  for (int iat = 0; iat < VP.particleCount(); ++iat)
  {
    const SpaceVec& r = VP.effectivePos(iat);
    SpaceVec ru;
    int image_sign = mapToUnitCell(r, ru);
    SplineStore->evaluate_value(ru, myV);
    assign_value(image_sign, myV, psi, 0, psi.size());
    ratio_values[iat] = simd::dot(psi.data(), inverse_vec.data(), psi.size());
  }
}

template<typename ST>
void SplineRealToReal<ST>::batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                         const RefListWithHead<const ProbeParticleSet>& vp_group,
                                         const RefList<OrbitalValues>& trial_wf_list,
                                         const std::vector<const ValueType*>& inverseRowPtrs,
                                         std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  if (!device_mirror_)
  {
    SplineOrbitalSet::batch_computeDetRatios(orbital_list, vp_group, trial_wf_list, inverseRowPtrs, ratio_vec_list);
    return;
  }

  assert(this == &orbital_list.getHead());
  auto& phi_head                = orbital_list.getDowncastHead<SplineRealToReal>();
  auto& batch_buffers                    = phi_head.batch_mem_handle_.fetchResource();
  auto& det_ratios_staging     = batch_buffers.det_ratios_staging;
  auto& batch_partial_ratios         = batch_buffers.batch_partial_ratios;
  auto& batch_device_scratch        = batch_buffers.batch_device_scratch;
  auto& batch_eval_scratch        = batch_buffers.batch_eval_scratch;
  const size_t nw                 = orbital_list.size();
  const size_t wanted_orbital_count = trial_wf_list.size() ? trial_wf_list[0].get().size() : phi_head.size();

  size_t batch_virtual_total = 0;
  for (const ProbeParticleSet& VP : vp_group)
    batch_virtual_total += VP.particleCount();

  const size_t packed_byte_count = nw * sizeof(ValueType*) + batch_virtual_total * (4 * sizeof(ST) + sizeof(int));
  det_ratios_staging.resize(packed_byte_count);

  Vector<const ValueType*> row_ptr_table(reinterpret_cast<const ValueType**>(det_ratios_staging.data()), nw);
  auto* staging_pos_ptr = reinterpret_cast<ST*>(det_ratios_staging.data() + nw * sizeof(ValueType*));
  auto* walker_index_ptr =
      reinterpret_cast<int*>(det_ratios_staging.data() + nw * sizeof(ValueType*) + batch_virtual_total * 4 * sizeof(ST));
  size_t iVP = 0;
  for (size_t iw = 0; iw < nw; iw++)
  {
    row_ptr_table[iw]          = inverseRowPtrs[iw];
    const ProbeParticleSet& VP = vp_group[iw];
    assert(ratio_vec_list[iw].size() == VP.particleCount());
    for (size_t iat = 0; iat < VP.particleCount(); ++iat, ++iVP)
    {
      walker_index_ptr[iVP]    = iw;
      const SpaceVec& r = VP.effectivePos(iat);
      SpaceVec ru;
      stage_signed_position(phi_head.mapToUnitCell(r, ru), ru, staging_pos_ptr);
      staging_pos_ptr += 4;
    }
  }

  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;
  batch_partial_ratios.resize(batch_virtual_total, ChunkTeamCount);
  const auto spline_padded_size = myV.size();
  batch_device_scratch.resize(spline_padded_size * batch_virtual_total);

  auto* spline_eval_ptr = batch_device_scratch.data();
  auto* staging_buffer_ptr      = det_ratios_staging.data();
  auto* partial_ratios_ptr  = batch_partial_ratios.data();

  {
    ScopedWallTimer offload(offload_stopwatch_);
    det_ratios_staging.syncToDevice();

    {
      auto* pos_workspace = reinterpret_cast<ST*>(staging_buffer_ptr + nw * sizeof(ValueType*));
      device_mirror_->batch_evaluate_v(batch_virtual_total, pos_workspace + 1, 4, spline_eval_ptr, spline_padded_size);
    }

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount*batch_virtual_total) \
        map(always, from: partial_ratios_ptr[0:ChunkTeamCount*batch_virtual_total])
    for (int iat = 0; iat < batch_virtual_total; iat++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const TeamChunk chunk =
            team_chunk_range(ItemsPerTeam, offload_team_id, spline_padded_size, static_cast<size_t>(wanted_orbital_count));

        auto* restrict device_scratch_iat_ptr = spline_eval_ptr + spline_padded_size * iat;
        auto* walker_index_ptr = reinterpret_cast<int*>(staging_buffer_ptr + nw * sizeof(ValueType*) + batch_virtual_total * 4 * sizeof(ST));
        auto* restrict slater_inverse_ptr  = reinterpret_cast<const ValueType**>(staging_buffer_ptr)[walker_index_ptr[iat]];
        auto* restrict pos_workspace = reinterpret_cast<ST*>(staging_buffer_ptr + nw * sizeof(ValueType*));

        ValueType sum(0);
        #pragma omp parallel for reduction(+:sum)
        for (int index = chunk.begin; index < chunk.end; index++)
        {
          sum += slater_inverse_ptr[index] * device_scratch_iat_ptr[spline_padded_size * FieldSlots3D::VAL + index] *
              pos_workspace[iat * 4];
        }
        partial_ratios_ptr[iat * ChunkTeamCount + offload_team_id] = sum;
      }
  }

  iVP = 0;
  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& ratio_values = ratio_vec_list[iw];
    for (size_t iat = 0; iat < ratio_values.size(); iat++, iVP++)
      ratio_values[iat] = sum_team_partials<ValueType>(batch_partial_ratios[iVP], ChunkTeamCount);
  }
}

template<typename ST>
void SplineRealToReal<ST>::evaluateVdl(const ParticleSystem& P,
                                const int iat,
                                OrbitalValues& psi,
                                OrbitalGradients& grad_psi,
                                OrbitalValues& laplacian_psi)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru;
  int image_sign = mapToUnitCell(r, ru);

  SplineStore->evaluate_vdh(ru, myV, myG, myH);
  assign_vdl(image_sign, psi, grad_psi, laplacian_psi, 0, psi.size());
}

template<typename ST>
void SplineRealToReal<ST>::batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                                   const RefListWithHead<ParticleSystem>& particle_list,
                                                   int iat,
                                                   const std::vector<const ValueType*>& inverseRowPtrs,
                                                   OffloadBatchVDLArray& batch_vdl_arr,
                                                   std::vector<ValueType>& ratio_values,
                                                   std::vector<SpatialDeriv>& particle_gradient) const
{
  if (!device_mirror_)
  {
    SplineOrbitalSet::batch_evaluateVDLandDetRatioGrads(orbital_list, particle_list, iat, inverseRowPtrs, batch_vdl_arr, ratio_values, particle_gradient);
    return;
  }

  assert(this == &orbital_list.getHead());
  auto& phi_head         = orbital_list.getDowncastHead<SplineRealToReal>();
  auto& batch_buffers             = phi_head.batch_mem_handle_.fetchResource();
  auto& upload_buffer         = batch_buffers.upload_buffer;
  auto& ratio_grad_private         = batch_buffers.ratio_grad_private;
  auto& batch_device_scratch = batch_buffers.batch_device_scratch;
  const int walker_target_count       = orbital_list.size();
  upload_buffer.resize(walker_target_count, sizeof(ST) * 4 + sizeof(ValueType*));

  for (int iw = 0; iw < walker_target_count; ++iw)
  {
    const SpaceVec& r = particle_list[iw].effectivePos(iat);
    SpaceVec ru;
    stage_signed_position(phi_head.mapToUnitCell(r, ru), ru, reinterpret_cast<ST*>(upload_buffer[iw]));

    auto& slaterInverseRow_ptr = *reinterpret_cast<const ValueType**>(upload_buffer[iw] + sizeof(ST) * 4);
    slaterInverseRow_ptr       = inverseRowPtrs[iw];
  }

  const size_t position_count          = walker_target_count;
  const auto spline_padded_size = myV.size();
  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;

  batch_device_scratch.resize(spline_padded_size * position_count * FieldSlots3D::FIELD_COUNT);
  ratio_grad_private.resize(position_count, ChunkTeamCount * 4);

  auto* staging_buffer_ptr           = upload_buffer.data();
  auto* spline_eval_ptr      = batch_device_scratch.data();
  auto* frame_ptr = frame_table_offload->data();
  auto* orbital_vdl_ptr              = batch_vdl_arr.data();
  auto* ratio_grad_private_ptr           = ratio_grad_private.data();
  const size_t staging_buffer_stride = upload_buffer.cols();
  const auto wanted_orbital_count  = batch_vdl_arr.size(2);
  const size_t phi_vdl_stride    = position_count * wanted_orbital_count;

  {
    ScopedWallTimer offload(offload_stopwatch_);
    upload_buffer.syncToDevice();

    {
      assert(upload_buffer.cols() % sizeof(ST) == 0 && "Bug! upload_buffer.cols() not divisible by sizeof(ST)");
      const int pos_record_stride = upload_buffer.cols() / sizeof(ST);
      device_mirror_->batch_evaluate_vdh(position_count, reinterpret_cast<ST*>(upload_buffer.data()) + 1, pos_record_stride,
                                       spline_eval_ptr, spline_padded_size * FieldSlots3D::FIELD_COUNT,
                                       spline_padded_size);
    }

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount*position_count) \
        map(always, from: ratio_grad_private_ptr[:ChunkTeamCount*position_count*4])
    for (int iw = 0; iw < position_count; iw++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const TeamChunk chunk =
            team_chunk_range(ItemsPerTeam, offload_team_id, spline_padded_size, static_cast<size_t>(wanted_orbital_count));

        auto* restrict device_scratch_iw_ptr = spline_eval_ptr + spline_padded_size * iw * FieldSlots3D::FIELD_COUNT;
        const auto* restrict staging_pos_iw_ptr       = reinterpret_cast<ST*>(staging_buffer_ptr + staging_buffer_stride * iw);
        const auto* restrict slaterInverseRow_iw_ptr =
            *reinterpret_cast<ValueType**>(staging_buffer_ptr + staging_buffer_stride * iw + sizeof(ST) * 4);
        const ST sym_recip_metric_device[6] = {frame_ptr[9], frame_ptr[12], frame_ptr[13], frame_ptr[10], frame_ptr[14], frame_ptr[11]};

        auto field_column = [=](int field) { return device_scratch_iw_ptr + spline_padded_size * field; };
        const ST* restrict val = field_column(FieldSlots3D::VAL);
        const ST* restrict g0  = field_column(FieldSlots3D::DERIV_AXIS0);
        const ST* restrict g1  = field_column(FieldSlots3D::DERIV_AXIS1);
        const ST* restrict g2  = field_column(FieldSlots3D::DERIV_AXIS2);
        const ST* restrict h00 = field_column(FieldSlots3D::SECOND_DERIV_00);
        const ST* restrict h01 = field_column(FieldSlots3D::SECOND_DERIV_01);
        const ST* restrict h02 = field_column(FieldSlots3D::SECOND_DERIV_02);
        const ST* restrict h11 = field_column(FieldSlots3D::SECOND_DERIV_11);
        const ST* restrict h12 = field_column(FieldSlots3D::SECOND_DERIV_12);
        const ST* restrict h22 = field_column(FieldSlots3D::SECOND_DERIV_22);

        ST* restrict laplacian_cart = field_column(FieldSlots3D::LAPLACIAN);

        ValueType* restrict walker_phi_ptr    = orbital_vdl_ptr + iw * wanted_orbital_count;
        ValueType* restrict out_laplacian  = walker_phi_ptr + phi_vdl_stride;
        ValueType* restrict out_grad_x = out_laplacian + phi_vdl_stride;
        ValueType* restrict out_grad_y = out_grad_x + phi_vdl_stride;
        ValueType* restrict out_grad_z = out_grad_y + phi_vdl_stride;

        ValueType ratio(0), gradient_sum_x(0), gradient_sum_y(0), gradient_sum_z(0);
        #pragma omp parallel for reduction(+: ratio, gradient_sum_x, gradient_sum_y, gradient_sum_z)
        for (int index = chunk.begin; index < chunk.end; index++)
        {
          laplacian_cart[index] = PackedTrace(h00[index], h01[index], h02[index], h11[index], h12[index], h22[index], sym_recip_metric_device);

          walker_phi_ptr[index]    = staging_pos_iw_ptr[0] * val[index];
          out_grad_x[index] = staging_pos_iw_ptr[0] * (frame_ptr[0] * g0[index] + frame_ptr[3] * g1[index] + frame_ptr[6] * g2[index]);
          out_grad_y[index] = staging_pos_iw_ptr[0] * (frame_ptr[1] * g0[index] + frame_ptr[4] * g1[index] + frame_ptr[7] * g2[index]);
          out_grad_z[index] = staging_pos_iw_ptr[0] * (frame_ptr[2] * g0[index] + frame_ptr[5] * g1[index] + frame_ptr[8] * g2[index]);
          out_laplacian[index]  = -staging_pos_iw_ptr[0] * laplacian_cart[index];

          ratio += walker_phi_ptr[index] * slaterInverseRow_iw_ptr[index];
          gradient_sum_x += out_grad_x[index] * slaterInverseRow_iw_ptr[index];
          gradient_sum_y += out_grad_y[index] * slaterInverseRow_iw_ptr[index];
          gradient_sum_z += out_grad_z[index] * slaterInverseRow_iw_ptr[index];
        }


        ratio_grad_private_ptr[(iw * ChunkTeamCount + offload_team_id) * 4]     = ratio;
        ratio_grad_private_ptr[(iw * ChunkTeamCount + offload_team_id) * 4 + 1] = gradient_sum_x;
        ratio_grad_private_ptr[(iw * ChunkTeamCount + offload_team_id) * 4 + 2] = gradient_sum_y;
        ratio_grad_private_ptr[(iw * ChunkTeamCount + offload_team_id) * 4 + 3] = gradient_sum_z;
      }
  }

  for (int iw = 0; iw < position_count; iw++)
  {
    auto team_partials = ratio_grad_private[iw];
    ValueType ratio(0), gradient_sum_x(0), gradient_sum_y(0), gradient_sum_z(0);
    for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++, team_partials += 4)
    {
      ratio += team_partials[0];
      gradient_sum_x += team_partials[1];
      gradient_sum_y += team_partials[2];
      gradient_sum_z += team_partials[3];
    }
    ratio_values[iw]      = ratio;
    particle_gradient[iw] = SpatialDeriv{gradient_sum_x / ratio, gradient_sum_y / ratio, gradient_sum_z / ratio};
  }
}

template<typename ST>
void SplineRealToReal<ST>::evaluateVDH(const ParticleSystem& P,
                                const int iat,
                                OrbitalValues& psi,
                                OrbitalGradients& grad_psi,
                                SecondDerivVector& hessians_out)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru;
  int image_sign = mapToUnitCell(r, ru);

  SplineStore->evaluate_vdh(ru, myV, myG, myH);
  assign_vdh(image_sign, psi, grad_psi, hessians_out, 0, psi.size());
}

template<typename ST>
void SplineRealToReal<ST>::evaluateVDHDH(const ParticleSystem& P,
                                  const int iat,
                                  OrbitalValues& psi,
                                  OrbitalGradients& grad_psi,
                                  SecondDerivVector& hessians_out,
                                  TripleDerivVector& third_derivs)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru;
  int image_sign = mapToUnitCell(r, ru);

  SplineStore->evaluate_vdhdh(ru, myV, myG, myH, third_deriv_store);
  assign_vdhdh(image_sign, psi, grad_psi, hessians_out, third_derivs, 0, psi.size());
}

template<typename ST>
void SplineRealToReal<ST>::snapshotParamsForRotation()
{
  const auto spline_ptr     = SplineStore->getSplineHandle();
  const auto coef_storage_len = spline_ptr->coef_count;
  saved_coefs_                = std::make_shared<std::vector<ST>>(coef_storage_len);

  std::copy_n(spline_ptr->param_vec, coef_storage_len, saved_coefs_->begin());
}

template<typename ST>
void SplineRealToReal<ST>::rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy)
{
  const auto spline_ptr = SplineStore->getSplineHandle();
  assert(spline_ptr != nullptr);
  const auto coef_ptr      = spline_ptr->param_vec;
  const auto SplineCount       = spline_ptr->aligned_spline_count;
  const auto coef_storage_len = spline_ptr->coef_count;
  const auto AoBasisSize   = coef_storage_len / SplineCount;
  const auto RotOrbitalCount      = rot_unitary.first_dim_size();
  assert(OrbitalSetExtent == rot_unitary.rows());
  assert(OrbitalSetExtent == rot_unitary.cols());

  if (!reuse_saved_copy)
  {
    assert(saved_coefs_ != nullptr);
    std::copy_n(coef_ptr, coef_storage_len, saved_coefs_->begin());
  }


  if constexpr (std::is_same_v<ST, WorkFloatType>)
  {
    BLAS::mat_mat_mul('N', 'N', OrbitalSetExtent, AoBasisSize, OrbitalSetExtent, ST(1.0), rot_unitary.data(), OrbitalSetExtent,
               saved_coefs_->data(), SplineCount, ST(0.0), coef_ptr, SplineCount);
  }
  else
  {
    for (IndexInteger i = 0; i < AoBasisSize; i++)
      for (IndexInteger j = 0; j < OrbitalSetExtent; j++)
      {
        const auto elem_offset = SplineCount * i + j;
        WorkFloatType rot_accum{0.};
        for (IndexInteger k = 0; k < OrbitalSetExtent; k++)
        {
          const auto index = i * SplineCount + k;
          rot_accum += (*saved_coefs_)[index] * rot_unitary[k][j];
        }
        coef_ptr[elem_offset] = rot_accum;
      }
  }

  if (device_mirror_)
    device_mirror_->pushToDevice();
}

template<typename ST>
inline void SplineRealToReal<ST>::assign_value(int image_sign, const alignedVec_type& myV, OrbitalValues& psi, int first, int last)
    const
{
  last                 = clamp_band_end(last, std::min(kCartList.size(), psi.size()));
  const ST sign_factor = image_sign_factor<ST>(image_sign);
  std::transform(myV.data() + first, myV.data() + last, psi.data() + first,
                 [sign_factor](ST v) { return sign_factor * v; });
}

template<typename ST>
inline void SplineRealToReal<ST>::assign_vdl(int image_sign,
                                      OrbitalValues& psi,
                                      OrbitalGradients& grad_psi,
                                      OrbitalValues& laplacian_psi,
                                      int first,
                                      int last) const
{
  last                 = clamp_band_end(last, std::min(kCartList.size(), psi.size()));
  const ST sign_factor = image_sign_factor<ST>(image_sign);
  ST recip_rows[3][3];
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 3; ++col)
      recip_rows[row][col] = cell_lattice_.G(3 * row + col);
  const ST sym_recip_metric[6] = {GGt[0], GGt[1] + GGt[3], GGt[2] + GGt[6], GGt[4], GGt[5] + GGt[7], GGt[8]};

  const ST* restrict g0  = myG.data(0);
  const ST* restrict g1  = myG.data(1);
  const ST* restrict g2  = myG.data(2);

#pragma omp simd
  for (size_t j = first; j < last; ++j)
  {
    psi[j] = sign_factor * myV[j];
    for (int row = 0; row < 3; ++row)
      grad_psi[j][row] = sign_factor * (recip_rows[row][0] * g0[j] + recip_rows[row][1] * g1[j] + recip_rows[row][2] * g2[j]);
  }

  const ST* restrict h00 = myH.data(0);
  const ST* restrict h01 = myH.data(1);
  const ST* restrict h02 = myH.data(2);
  const ST* restrict h11 = myH.data(3);
  const ST* restrict h12 = myH.data(4);
  const ST* restrict h22 = myH.data(5);
#pragma omp simd
  for (size_t j = first; j < last; ++j)
    laplacian_psi[j] = sign_factor * PackedTrace(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], sym_recip_metric);
}

template<typename ST>
inline void SplineRealToReal<ST>::assign_vdl_from_l(int image_sign, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  const ST sign_factor   = (image_sign & 1) ? -1 : 1;
  const ST* restrict g0 = myG.data(0);
  const ST* restrict g1 = myG.data(1);
  const ST* restrict g2 = myG.data(2);

  const size_t real_band_end = OrbitalSetExtent > psi.size() ? psi.size() : OrbitalSetExtent;
#pragma omp simd
  for (int j = 0; j < real_band_end; ++j)
  {
    psi[j]     = sign_factor * myV[j];
    grad_psi[j][0] = sign_factor * g0[j];
    grad_psi[j][1] = sign_factor * g1[j];
    grad_psi[j][2] = sign_factor * g2[j];
    laplacian_psi[j]   = sign_factor * myL[j];
  }
}

template<typename ST>
void SplineRealToReal<ST>::assign_vdh(int image_sign,
                               OrbitalValues& psi,
                               OrbitalGradients& grad_psi,
                               SecondDerivVector& hessians_out,
                               int first,
                               int last) const
{
  const size_t real_band_end = std::min(kCartList.size(), psi.size());
  last                   = last > real_band_end ? real_band_end : last;

  const ST sign_factor = (image_sign & 1) ? -1 : 1;
  const ST g00 = cell_lattice_.G(0), g01 = cell_lattice_.G(1), g02 = cell_lattice_.G(2), g10 = cell_lattice_.G(3),
           g11 = cell_lattice_.G(4), g12 = cell_lattice_.G(5), g20 = cell_lattice_.G(6), g21 = cell_lattice_.G(7),
           g22 = cell_lattice_.G(8);

  const ST* restrict g0  = myG.data(0);
  const ST* restrict g1  = myG.data(1);
  const ST* restrict g2  = myG.data(2);
  const ST* restrict h00 = myH.data(0);
  const ST* restrict h01 = myH.data(1);
  const ST* restrict h02 = myH.data(2);
  const ST* restrict h11 = myH.data(3);
  const ST* restrict h12 = myH.data(4);
  const ST* restrict h22 = myH.data(5);

#pragma omp simd
  for (size_t j = first; j < last; ++j)
  {
    const ST dx_real = g00 * g0[j] + g01 * g1[j] + g02 * g2[j];
    const ST dy_real = g10 * g0[j] + g11 * g1[j] + g12 * g2[j];
    const ST dz_real = g20 * g0[j] + g21 * g1[j] + g22 * g2[j];

    psi[j]     = sign_factor * myV[j];
    grad_psi[j][0] = sign_factor * dx_real;
    grad_psi[j][1] = sign_factor * dy_real;
    grad_psi[j][2] = sign_factor * dz_real;

    const ST cart_hess_xx_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g00, g01, g02, g00, g01, g02);
    const ST cart_hess_xy_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g00, g01, g02, g10, g11, g12);
    const ST cart_hess_xz_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g00, g01, g02, g20, g21, g22);
    const ST cart_hess_yx_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g10, g11, g12, g00, g01, g02);
    const ST cart_hess_yy_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g10, g11, g12, g10, g11, g12);
    const ST cart_hess_yz_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g10, g11, g12, g20, g21, g22);
    const ST cart_hess_zx_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g20, g21, g22, g00, g01, g02);
    const ST cart_hess_zy_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g20, g21, g22, g10, g11, g12);
    const ST cart_hess_zz_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g20, g21, g22, g20, g21, g22);

    hessians_out[j][0] = sign_factor * cart_hess_xx_r;
    hessians_out[j][1] = sign_factor * cart_hess_xy_r;
    hessians_out[j][2] = sign_factor * cart_hess_xz_r;
    hessians_out[j][3] = sign_factor * cart_hess_yx_r;
    hessians_out[j][4] = sign_factor * cart_hess_yy_r;
    hessians_out[j][5] = sign_factor * cart_hess_yz_r;
    hessians_out[j][6] = sign_factor * cart_hess_zx_r;
    hessians_out[j][7] = sign_factor * cart_hess_zy_r;
    hessians_out[j][8] = sign_factor * cart_hess_zz_r;
  }
}

template<typename ST>
void SplineRealToReal<ST>::assign_vdhdh(int image_sign,
                                 OrbitalValues& psi,
                                 OrbitalGradients& grad_psi,
                                 SecondDerivVector& hessians_out,
                                 TripleDerivVector& third_derivs,
                                 int first,
                                 int last) const
{
  const size_t real_band_end = std::min(kCartList.size(), psi.size());
  last                   = last < 0 ? real_band_end : (last > real_band_end ? real_band_end : last);

  const ST sign_factor = (image_sign & 1) ? -1 : 1;
  const ST g00 = cell_lattice_.G(0), g01 = cell_lattice_.G(1), g02 = cell_lattice_.G(2), g10 = cell_lattice_.G(3),
           g11 = cell_lattice_.G(4), g12 = cell_lattice_.G(5), g20 = cell_lattice_.G(6), g21 = cell_lattice_.G(7),
           g22 = cell_lattice_.G(8);

  const ST* restrict g0  = myG.data(0);
  const ST* restrict g1  = myG.data(1);
  const ST* restrict g2  = myG.data(2);
  const ST* restrict h00 = myH.data(0);
  const ST* restrict h01 = myH.data(1);
  const ST* restrict h02 = myH.data(2);
  const ST* restrict h11 = myH.data(3);
  const ST* restrict h12 = myH.data(4);
  const ST* restrict h22 = myH.data(5);

  const ST* restrict gradhess000 = third_deriv_store.data(0);
  const ST* restrict gradhess001 = third_deriv_store.data(1);
  const ST* restrict gradhess002 = third_deriv_store.data(2);
  const ST* restrict gradhess011 = third_deriv_store.data(3);
  const ST* restrict gradhess012 = third_deriv_store.data(4);
  const ST* restrict gradhess022 = third_deriv_store.data(5);
  const ST* restrict gradhess111 = third_deriv_store.data(6);
  const ST* restrict gradhess112 = third_deriv_store.data(7);
  const ST* restrict gradhess122 = third_deriv_store.data(8);
  const ST* restrict gradhess222 = third_deriv_store.data(9);

  for (size_t j = first; j < last; ++j)
  {
    const ST val_real = myV[j];


    const ST dx_real = g00 * g0[j] + g01 * g1[j] + g02 * g2[j];
    const ST dy_real = g10 * g0[j] + g11 * g1[j] + g12 * g2[j];
    const ST dz_real = g20 * g0[j] + g21 * g1[j] + g22 * g2[j];

    psi[j]     = sign_factor * val_real;
    grad_psi[j][0] = sign_factor * dx_real;
    grad_psi[j][1] = sign_factor * dy_real;
    grad_psi[j][2] = sign_factor * dz_real;

    const ST recip_hess_xx_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g00, g01, g02, g00, g01, g02);
    const ST recip_hess_xy_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g00, g01, g02, g10, g11, g12);
    const ST recip_hess_xz_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g00, g01, g02, g20, g21, g22);
    const ST recip_hess_yy_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g10, g11, g12, g10, g11, g12);
    const ST recip_hess_yz_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g10, g11, g12, g20, g21, g22);
    const ST recip_hess_zz_r = bilinear_form(h00[j], h01[j], h02[j], h11[j], h12[j], h22[j], g20, g21, g22, g20, g21, g22);


    hessians_out[j][0] = recip_hess_xx_r * sign_factor;
    hessians_out[j][1] = recip_hess_xy_r * sign_factor;
    hessians_out[j][2] = recip_hess_xz_r * sign_factor;
    hessians_out[j][4] = recip_hess_yy_r * sign_factor;
    hessians_out[j][5] = recip_hess_yz_r * sign_factor;
    hessians_out[j][8] = recip_hess_zz_r * sign_factor;

    hessians_out[j][3] = hessians_out[j][1];
    hessians_out[j][6] = hessians_out[j][2];
    hessians_out[j][7] = hessians_out[j][5];

    const ST recip_third_xxx_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g00, g01, g02, g00, g01, g02, g00, g01, g02);
    const ST recip_third_xxy_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g00, g01, g02, g00, g01, g02, g10, g11, g12);
    const ST recip_third_xxz_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g00, g01, g02, g00, g01, g02, g20, g21, g22);
    const ST recip_third_xyy_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g00, g01, g02, g10, g11, g12, g10, g11, g12);
    const ST recip_third_xyz_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g00, g01, g02, g10, g11, g12, g20, g21, g22);
    const ST recip_third_xzz_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g00, g01, g02, g20, g21, g22, g20, g21, g22);
    const ST recip_third_yyy_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g10, g11, g12, g10, g11, g12, g10, g11, g12);
    const ST recip_third_yyz_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g10, g11, g12, g10, g11, g12, g20, g21, g22);
    const ST recip_third_yzz_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g10, g11, g12, g20, g21, g22, g20, g21, g22);
    const ST recip_third_zzz_r = contract_third(gradhess000[j], gradhess001[j], gradhess002[j], gradhess011[j], gradhess012[j], gradhess022[j], gradhess111[j], gradhess112[j],
                                    gradhess122[j], gradhess222[j], g20, g21, g22, g20, g21, g22, g20, g21, g22);

    third_derivs[j][0][0] = sign_factor * recip_third_xxx_r;
    third_derivs[j][0][1] = sign_factor * recip_third_xxy_r;
    third_derivs[j][0][2] = sign_factor * recip_third_xxz_r;
    third_derivs[j][0][4] = sign_factor * recip_third_xyy_r;
    third_derivs[j][0][5] = sign_factor * recip_third_xyz_r;
    third_derivs[j][0][8] = sign_factor * recip_third_xzz_r;

    third_derivs[j][0][3] = third_derivs[j][0][1];
    third_derivs[j][0][6] = third_derivs[j][0][2];
    third_derivs[j][0][7] = third_derivs[j][0][5];

    third_derivs[j][1][0] = third_derivs[j][0][1];
    third_derivs[j][1][1] = third_derivs[j][0][4];
    third_derivs[j][1][2] = third_derivs[j][0][5];
    third_derivs[j][1][3] = third_derivs[j][0][4];
    third_derivs[j][1][6] = third_derivs[j][0][5];

    third_derivs[j][2][0] = third_derivs[j][0][2];
    third_derivs[j][2][1] = third_derivs[j][0][5];
    third_derivs[j][2][2] = third_derivs[j][0][8];
    third_derivs[j][2][3] = third_derivs[j][0][5];
    third_derivs[j][2][6] = third_derivs[j][0][8];

    third_derivs[j][1][4] = sign_factor * recip_third_yyy_r;
    third_derivs[j][1][5] = sign_factor * recip_third_yyz_r;
    third_derivs[j][1][8] = sign_factor * recip_third_yzz_r;

    third_derivs[j][1][7] = third_derivs[j][1][5];
    third_derivs[j][2][4] = third_derivs[j][1][5];
    third_derivs[j][2][5] = third_derivs[j][1][8];
    third_derivs[j][2][7] = third_derivs[j][1][8];

    third_derivs[j][2][8] = sign_factor * recip_third_zzz_r;
  }
}

template class SplineRealToReal<float>;
template class SplineRealToReal<double>;

}
