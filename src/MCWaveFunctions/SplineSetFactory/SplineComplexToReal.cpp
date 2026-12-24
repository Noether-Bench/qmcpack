

#include "SplineComplexToReal.h"
#include "MCWaveFunctions/SplineSetFactory/metric_projection.hpp"
#include "ApplyPhaseComplexReal.hpp"
#include "CPU/VECTORIZED/inner_product.hpp"
#include <numeric>

namespace simlib
{
namespace
{
/// write a position followed by its wrapped fractional coordinates into six consecutive values
template<typename ST, typename POS>
inline void pack_cart_and_lattice(const POS& r, const POS& ru, ST* dst)
{
  for (int d = 0; d < 3; ++d)
  {
    dst[d]     = static_cast<ST>(r[d]);
    dst[3 + d] = static_cast<ST>(ru[d]);
  }
}

/// Laplacian entry of one spline from its second derivatives and the device frame table
template<typename ST>
inline void trace_second_derivs(ST* fields, size_t stride, int spline_index, const ST* frame)
{
  const auto field_at     = [=](int field) { return fields[stride * field + spline_index]; };
  const ST sym_metric[6] = {frame[9], frame[12], frame[13], frame[10], frame[14], frame[11]};
  fields[stride * FieldSlots3D::LAPLACIAN + spline_index] =
      PackedTrace(field_at(FieldSlots3D::SECOND_DERIV_00), field_at(FieldSlots3D::SECOND_DERIV_01),
                  field_at(FieldSlots3D::SECOND_DERIV_02), field_at(FieldSlots3D::SECOND_DERIV_11),
                  field_at(FieldSlots3D::SECOND_DERIV_12), field_at(FieldSlots3D::SECOND_DERIV_22), sym_metric);
}
} // namespace

template<typename ST>
SplineComplexToReal<ST>::SplineComplexToReal(const std::string& buffer_label,
                         size_t size,
                         const PeriodicCell& unit_lattice,
                         std::unique_ptr<SplineBlockBase<ST>>&& multi_spline,
                         std::unique_ptr<MultiUsplineOffloadMapperBase<ST>> offload_evaluator)
    : SplineOrbitalSet(buffer_label, size, unit_lattice),
      offload_stopwatch_(allocGlobalTimer("SplineComplexToReal::offload", timer_level_detailed)),
      complexBandCount(0),
      recip_metric_offload(std::make_shared<DeviceVector<ST>>(9)),
      frame_table_offload(std::make_shared<DeviceVector<ST>>(FRAME_TABLE_SIZE)),
      SplineStore(std::move(multi_spline)),
      device_mirror_(std::move(offload_evaluator))

{
  auto GGt(dot(swapped_axes(unit_lattice.G), unit_lattice.G));
  for (std::uint32_t i = 0; i < 9; i++)
  {
    (*recip_metric_offload)[i]            = GGt[i];
  }
  fill_frame_table(cell_lattice_.G, GGt, frame_table_offload->data());
  frame_table_offload->syncToDevice();
}

template<typename ST>
SplineComplexToReal<ST>::SplineComplexToReal(const SplineComplexToReal& in) = default;

template<typename ST>
void SplineComplexToReal<ST>::evaluateValuesOnly(const ParticleSystem& P, const int iat, OrbitalValues& psi)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru(cell_lattice_.toLatticeWrapped(r));

  if (true)
  {
    SplineStore->evaluate_value(ru, myV);
    assign_value(r, myV, psi, 0, psi.size());
  }
  else
  {
    const size_t ItemsPerTeam = 512;
    const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;

    const auto spline_padded_size = myV.size();
    const auto orbitalset_padded_size = paddedElemCount<TT>(OrbitalSetExtent);
    device_scratch.resize(spline_padded_size);
    eval_scratch.resize(orbitalset_padded_size);

    auto* spline_eval_ptr = device_scratch.data();
    auto* result_buf_ptr = eval_scratch.data();
    auto* orbital_out_ptr             = psi.data();
    const auto x = r[0], y = r[1], z = r[2];
    const auto rux = ru[0], ruy = ru[1], ruz = ru[2];
    auto* band_table_ptr = band_table_offload->data();
    const size_t local_complex_band_count = complexBandCount;
    const auto wanted_orbital_count    = psi.size();
    const auto complex_spline_count   = kCartList.size();

    {
      ScopedWallTimer offload(offload_stopwatch_);

      packed_pos_buffer.resize(3);
      packed_pos_buffer[0] = rux;
      packed_pos_buffer[1] = ruy;
      packed_pos_buffer[2] = ruz;
      packed_pos_buffer.syncToDevice();

      device_mirror_->batch_evaluate_v(1, packed_pos_buffer.data(), 3, spline_eval_ptr, spline_padded_size);

      #pragma omp target teams distribute num_teams(ChunkTeamCount) \
          map(always, from: result_buf_ptr[0:orbitalset_padded_size])
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const size_t first      = ItemsPerTeam * offload_team_id;
        const size_t last       = device_math::min(first + ItemsPerTeam, spline_padded_size);
        const size_t first_complex_index = first / 2;
        const size_t last_complex_index  = device_math::min(last / 2, complex_spline_count);
        #pragma omp parallel for
        for (int index = first_complex_index; index < last_complex_index; index++)
          C2R::assign_value(index, local_complex_band_count, x, y, z, spline_eval_ptr, band_table_ptr,
                            result_buf_ptr);
      }

      for (size_t i = 0; i < wanted_orbital_count; i++)
        psi[i] = eval_scratch[i];
    }
  }
}

template<typename ST>
void SplineComplexToReal<ST>::computeDetRatios(const ProbeParticleSet& VP,
                                      OrbitalValues& psi,
                                      const OrbitalValues& inverse_vec,
                                      std::vector<ValueType>& ratio_values)
{
  if (!device_mirror_)
  {
    for (int iat = 0; iat < VP.particleCount(); ++iat)
    {
      const SpaceVec& r = VP.effectivePos(iat);
      SpaceVec ru(cell_lattice_.toLatticeWrapped(r));
      SplineStore->evaluate_value(ru, myV);
      assign_value(r, myV, psi, 0, psi.size());
      ratio_values[iat] = simd::dot(psi.data(), inverse_vec.data(), psi.size());
    }
    return;
  }

  const int nVP = VP.particleCount();
  inverse_pos_buffer.resize(inverse_vec.size() + nVP * 6);

  std::copy_n(inverse_vec.data(), inverse_vec.size(), inverse_pos_buffer.data());

  auto* restrict pos_workspace = reinterpret_cast<ST*>(inverse_pos_buffer.data() + inverse_vec.size());
  for (int iat = 0; iat < nVP; ++iat)
  {
    const SpaceVec& r = VP.effectivePos(iat);
    pack_cart_and_lattice(r, SpaceVec(cell_lattice_.toLatticeWrapped(r)), pos_workspace + iat * 6);
  }

  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;
  team_ratio_buffer.resize(nVP, ChunkTeamCount);
  const auto spline_padded_size = myV.size();
  const auto orbitalset_padded_size = paddedElemCount<TT>(OrbitalSetExtent);
  device_scratch.resize(spline_padded_size * nVP);
  eval_scratch.resize(orbitalset_padded_size * nVP);

  auto* spline_eval_ptr        = device_scratch.data();
  auto* result_buf_ptr        = eval_scratch.data();
  auto* band_table_ptr = band_table_offload->data();
  auto* slater_inverse_ptr                 = inverse_pos_buffer.data();
  auto* partial_ratios_ptr         = team_ratio_buffer.data();
  const size_t local_complex_band_count = complexBandCount;
  const auto wanted_orbital_count    = inverse_vec.size();
  const auto complex_spline_count   = kCartList.size();

  {
    ScopedWallTimer offload(offload_stopwatch_);
    inverse_pos_buffer.syncToDevice();

    device_mirror_->batch_evaluate_v(nVP, pos_workspace + 3, 6, spline_eval_ptr, spline_padded_size);

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount*nVP) \
        map(always, from: partial_ratios_ptr[0:ChunkTeamCount*nVP])
    for (int iat = 0; iat < nVP; iat++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const size_t first = ItemsPerTeam * offload_team_id;
        const size_t last  = device_math::min(first + ItemsPerTeam, spline_padded_size);

        auto* restrict device_scratch_iat_ptr = spline_eval_ptr + spline_padded_size * iat;
        auto* restrict orbital_iat_ptr             = result_buf_ptr + orbitalset_padded_size * iat;
        auto* restrict pos_region_ptr        = reinterpret_cast<ST*>(slater_inverse_ptr + wanted_orbital_count);
        const size_t first_complex_index                = first / 2;
        const size_t last_complex_index                 = device_math::min(last / 2, complex_spline_count);
        #pragma omp parallel for
        for (int index = first_complex_index; index < last_complex_index; index++)
          C2R::assign_value(index, local_complex_band_count, pos_region_ptr[iat * 6], pos_region_ptr[iat * 6 + 1],
                            pos_region_ptr[iat * 6 + 2], device_scratch_iat_ptr, band_table_ptr,
                            orbital_iat_ptr);

        const size_t real_begin = first_complex_index + device_math::min(local_complex_band_count, first_complex_index);
        const size_t real_band_end =
            device_math::min(last_complex_index + device_math::min(local_complex_band_count, last_complex_index), wanted_orbital_count);
        TT sum(0);
        #pragma omp parallel for simd reduction(+:sum)
        for (int i = real_begin; i < real_band_end; i++)
          sum += orbital_iat_ptr[i] * slater_inverse_ptr[i];
        partial_ratios_ptr[iat * ChunkTeamCount + offload_team_id] = sum;
      }
  }

  for (int iat = 0; iat < nVP; ++iat)
    ratio_values[iat] = std::accumulate(team_ratio_buffer[iat], team_ratio_buffer[iat] + ChunkTeamCount, TT(0));
}

template<typename ST>
void SplineComplexToReal<ST>::batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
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
  auto& phi_head                = orbital_list.getDowncastHead<SplineComplexToReal<ST>>();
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

  const size_t packed_byte_count = nw * sizeof(ValueType*) + batch_virtual_total * (6 * sizeof(ST) + sizeof(int));
  det_ratios_staging.resize(packed_byte_count);

  Vector<const ValueType*> row_ptr_table(reinterpret_cast<const ValueType**>(det_ratios_staging.data()), nw);
  for (size_t iw = 0; iw < nw; iw++)
    row_ptr_table[iw] = inverseRowPtrs[iw];

  auto* staging_pos_ptr = reinterpret_cast<ST*>(det_ratios_staging.data() + nw * sizeof(ValueType*));
  auto* walker_index_ptr =
      reinterpret_cast<int*>(det_ratios_staging.data() + nw * sizeof(ValueType*) + batch_virtual_total * 6 * sizeof(ST));
  size_t iVP = 0;
  for (size_t iw = 0; iw < nw; iw++)
  {
    const ProbeParticleSet& VP = vp_group[iw];
    assert(ratio_vec_list[iw].size() == VP.particleCount());
    for (size_t iat = 0; iat < VP.particleCount(); ++iat, ++iVP)
    {
      walker_index_ptr[iVP]    = iw;
      const SpaceVec& r = VP.effectivePos(iat);
      pack_cart_and_lattice(r, SpaceVec(cell_lattice_.toLatticeWrapped(r)), staging_pos_ptr);
      staging_pos_ptr += 6;
    }
  }

  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;
  batch_partial_ratios.resize(batch_virtual_total, ChunkTeamCount);
  const auto spline_padded_size = myV.size();
  const auto orbitalset_padded_size = paddedElemCount<TT>(OrbitalSetExtent);
  batch_device_scratch.resize(spline_padded_size * batch_virtual_total);
  batch_eval_scratch.resize(orbitalset_padded_size * batch_virtual_total);

  auto* spline_eval_ptr        = batch_device_scratch.data();
  auto* result_buf_ptr        = batch_eval_scratch.data();
  auto* band_table_ptr = band_table_offload->data();
  auto* staging_buffer_ptr             = det_ratios_staging.data();
  auto* partial_ratios_ptr         = batch_partial_ratios.data();
  const size_t local_complex_band_count = complexBandCount;
  const auto complex_spline_count   = kCartList.size();

  {
    ScopedWallTimer offload(offload_stopwatch_);
    det_ratios_staging.syncToDevice();

    device_mirror_->batch_evaluate_v(batch_virtual_total,
                                   reinterpret_cast<ST*>(det_ratios_staging.data() + nw * sizeof(ValueType*)) + 3, 6,
                                   spline_eval_ptr, spline_padded_size);

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount*batch_virtual_total) \
        map(always, from: partial_ratios_ptr[0:ChunkTeamCount*batch_virtual_total])
    for (int iat = 0; iat < batch_virtual_total; iat++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const size_t first = ItemsPerTeam * offload_team_id;
        const size_t last  = device_math::min(first + ItemsPerTeam, spline_padded_size);

        auto* restrict device_scratch_iat_ptr = spline_eval_ptr + spline_padded_size * iat;
        auto* restrict orbital_iat_ptr             = result_buf_ptr + orbitalset_padded_size * iat;
        auto* walker_index_ptr = reinterpret_cast<int*>(staging_buffer_ptr + nw * sizeof(ValueType*) + batch_virtual_total * 6 * sizeof(ST));
        auto* restrict slater_inverse_ptr  = reinterpret_cast<const ValueType**>(staging_buffer_ptr)[walker_index_ptr[iat]];
        auto* restrict pos_workspace = reinterpret_cast<ST*>(staging_buffer_ptr + nw * sizeof(ValueType*));
        const size_t first_complex_index    = first / 2;
        const size_t last_complex_index     = device_math::min(last / 2, complex_spline_count);
        #pragma omp parallel for
        for (int index = first_complex_index; index < last_complex_index; index++)
          C2R::assign_value(index, local_complex_band_count, pos_workspace[iat * 6], pos_workspace[iat * 6 + 1],
                            pos_workspace[iat * 6 + 2], device_scratch_iat_ptr, band_table_ptr,
                            orbital_iat_ptr);

        const size_t real_begin = first_complex_index + device_math::min(local_complex_band_count, first_complex_index);
        const size_t real_band_end =
            device_math::min(last_complex_index + device_math::min(local_complex_band_count, last_complex_index), wanted_orbital_count);
        TT sum(0);
        #pragma omp parallel for simd reduction(+:sum)
        for (int i = real_begin; i < real_band_end; i++)
          sum += orbital_iat_ptr[i] * slater_inverse_ptr[i];
        partial_ratios_ptr[iat * ChunkTeamCount + offload_team_id] = sum;
      }
  }

  iVP = 0;
  for (size_t iw = 0; iw < nw; iw++)
  {
    auto& ratio_values = ratio_vec_list[iw];
    for (size_t iat = 0; iat < ratio_values.size(); iat++, iVP++)
      ratio_values[iat] = std::accumulate(batch_partial_ratios[iVP], batch_partial_ratios[iVP] + ChunkTeamCount, TT(0));
  }
}

template<typename ST>
void SplineComplexToReal<ST>::finishConstruction()
{
  band_table_offload->syncToDevice();
  if (device_mirror_)
    device_mirror_->pushToDevice();
}

template<typename ST>
void SplineComplexToReal<ST>::borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  assert(this == &orbital_list.getHead());
  auto& phi_head          = orbital_list.getDowncastHead<SplineComplexToReal<ST>>();
  phi_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<OffloadBatchBuffers<ST, TT>>();
}

template<typename ST>
void SplineComplexToReal<ST>::returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  assert(this == &orbital_list.getHead());
  auto& phi_head = orbital_list.getDowncastHead<SplineComplexToReal<ST>>();
  resource_bundle.returnWorkspace(phi_head.batch_mem_handle_);
}

template<typename ST>
void SplineComplexToReal<ST>::reserveBandStorage(size_t n)
{
  size_kpoint_arrays(n);
  size_t aligned_extent = paddedElemCount<ST>(2 * n);
  myV.resize(aligned_extent);
  myG.resize(aligned_extent);
  myL.resize(aligned_extent);
  myH.resize(aligned_extent);
  third_deriv_store.resize(aligned_extent);
}

template<typename ST>
void SplineComplexToReal<ST>::resize_kpoint_storage()
{
  complexBandCount   = this->partition_kpoints();
  const int nk    = kCartList.size();
  kvec_gram_offload     = std::make_shared<DeviceVector<ST>>(nk);
  kvec_cart_offload = std::make_shared<DevicePosVector<ST>>(nk);
  band_table_offload = std::make_shared<DeviceVector<ST>>(4 * nk);
  for (size_t i = 0; i < nk; ++i)
  {
    (*kvec_gram_offload)[i]     = -dot(kCartList[i], kCartList[i]);
    (*kvec_cart_offload)(i) = kCartList[i];
    for (int d = 0; d < 3; ++d)
      (*band_table_offload)[4 * i + d] = -ST(kCartList[i][d]);
    (*band_table_offload)[4 * i + 3] = (*kvec_gram_offload)[i];
  }
}

template<typename ST>
inline void SplineComplexToReal<ST>::assign_value(const SpaceVec& r,
                                    const alignedVec_type& myV,
                                    OrbitalValues& psi,
                                    int first,
                                    int last) const
{
  last = last > kCartList.size() ? kCartList.size() : last;

  const ST x = r[0], y = r[1], z = r[2];
  const ST* restrict kx = kvec_cart_offload->data(0);
  const ST* restrict ky = kvec_cart_offload->data(1);
  const ST* restrict kz = kvec_cart_offload->data(2);

  TT* restrict psi_out              = psi.data();
  const size_t wanted_orbital_count = psi.size();
  const auto complex_end            = std::min(complexBandCount, last);
  const auto real_begin             = std::max(complexBandCount, first);

  const auto phase_at = [=](size_t j, ST& s, ST& c) { device_math::sincos(-(x * kx[j] + y * ky[j] + z * kz[j]), &s, &c); };
  const auto rotated_re = [](ST re, ST im, ST c, ST s) { return re * c - im * s; };

#pragma omp simd
  for (size_t j = first; j < complex_end; j++)
  {
    ST s, c;
    const size_t jr = j << 1;
    const size_t ji = jr + 1;
    const ST val_real  = myV[jr];
    const ST val_imag  = myV[ji];
    phase_at(j, s, c);
    if (jr < wanted_orbital_count)
      psi_out[jr] = rotated_re(val_real, val_imag, c, s);
    if (ji < wanted_orbital_count)
      psi_out[ji] = val_imag * c + val_real * s;
  }

  psi_out += complexBandCount;
#pragma omp simd
  for (size_t j = real_begin; j < last; j++)
  {
    ST s, c;
    phase_at(j, s, c);
    if (j + complexBandCount < wanted_orbital_count)
      psi_out[j] = rotated_re(myV[2 * j], myV[2 * j + 1], c, s);
  }
}

template<typename ST>
inline void SplineComplexToReal<ST>::assign_vdl(const SpaceVec& r,
                                      OrbitalValues& psi,
                                      OrbitalGradients& grad_psi,
                                      OrbitalValues& laplacian_psi,
                                      int first,
                                      int last) const
{
  last = last > kCartList.size() ? kCartList.size() : last;

  constexpr ST two(2);
  const ST g00 = cell_lattice_.G(0), g01 = cell_lattice_.G(1), g02 = cell_lattice_.G(2), g10 = cell_lattice_.G(3),
           g11 = cell_lattice_.G(4), g12 = cell_lattice_.G(5), g20 = cell_lattice_.G(6), g21 = cell_lattice_.G(7),
           g22 = cell_lattice_.G(8);
  const ST x = r[0], y = r[1], z = r[2];
  const auto& GGt(*recip_metric_offload);
  const ST sym_recip_metric[6] = {GGt[0], GGt[1] + GGt[3], GGt[2] + GGt[6], GGt[4], GGt[5] + GGt[7], GGt[8]};

  const ST* restrict k0 = kvec_cart_offload->data(0);
  HINT_ALIGNED(k0);
  const ST* restrict k1 = kvec_cart_offload->data(1);
  HINT_ALIGNED(k1);
  const ST* restrict k2 = kvec_cart_offload->data(2);
  HINT_ALIGNED(k2);

  const ST* restrict g0 = myG.data(0);
  HINT_ALIGNED(g0);
  const ST* restrict g1 = myG.data(1);
  HINT_ALIGNED(g1);
  const ST* restrict g2 = myG.data(2);
  HINT_ALIGNED(g2);
  const ST* restrict h00 = myH.data(0);
  HINT_ALIGNED(h00);
  const ST* restrict h01 = myH.data(1);
  HINT_ALIGNED(h01);
  const ST* restrict h02 = myH.data(2);
  HINT_ALIGNED(h02);
  const ST* restrict h11 = myH.data(3);
  HINT_ALIGNED(h11);
  const ST* restrict h12 = myH.data(4);
  HINT_ALIGNED(h12);
  const ST* restrict h22 = myH.data(5);
  HINT_ALIGNED(h22);

  const auto& mKK(*kvec_gram_offload);
  const size_t wanted_orbital_count = psi.size();
#pragma omp simd
  for (size_t j = first; j < std::min(complexBandCount, last); j++)
  {
    const size_t jr = j << 1;
    const size_t ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g00 * g0[jr] + g01 * g1[jr] + g02 * g2[jr];
    const ST dy_real = g10 * g0[jr] + g11 * g1[jr] + g12 * g2[jr];
    const ST dz_real = g20 * g0[jr] + g21 * g1[jr] + g22 * g2[jr];

    const ST dx_imag = g00 * g0[ji] + g01 * g1[ji] + g02 * g2[ji];
    const ST dy_imag = g10 * g0[ji] + g11 * g1[ji] + g12 * g2[ji];
    const ST dz_imag = g20 * g0[ji] + g21 * g1[ji] + g22 * g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    const ST hess_trace_r = PackedTrace(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], sym_recip_metric);
    const ST hess_trace_i = PackedTrace(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], sym_recip_metric);
    const ST laplacian_real   = hess_trace_r + mKK[j] * val_real + two * (kX * dx_imag + kY * dy_imag + kZ * dz_imag);
    const ST laplacian_imag   = hess_trace_i + mKK[j] * val_imag - two * (kX * dx_real + kY * dy_real + kZ * dz_real);

    if (jr < wanted_orbital_count)
    {
      psi[jr]     = c * val_real - s * val_imag;
      grad_psi[jr][0] = c * gx_real - s * gx_imag;
      grad_psi[jr][1] = c * gy_real - s * gy_imag;
      grad_psi[jr][2] = c * gz_real - s * gz_imag;
      laplacian_psi[jr]   = c * laplacian_real - s * laplacian_imag;
    }
    if (ji < wanted_orbital_count)
    {
      psi[ji]     = c * val_imag + s * val_real;
      grad_psi[ji][0] = c * gx_imag + s * gx_real;
      grad_psi[ji][1] = c * gy_imag + s * gy_real;
      grad_psi[ji][2] = c * gz_imag + s * gz_real;
      laplacian_psi[ji]   = c * laplacian_imag + s * laplacian_real;
    }
  }

#pragma omp simd
  for (size_t j = std::max(complexBandCount, first); j < last; j++)
  {
    const size_t jr = j << 1;
    const size_t ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g00 * g0[jr] + g01 * g1[jr] + g02 * g2[jr];
    const ST dy_real = g10 * g0[jr] + g11 * g1[jr] + g12 * g2[jr];
    const ST dz_real = g20 * g0[jr] + g21 * g1[jr] + g22 * g2[jr];

    const ST dx_imag = g00 * g0[ji] + g01 * g1[ji] + g02 * g2[ji];
    const ST dy_imag = g10 * g0[ji] + g11 * g1[ji] + g12 * g2[ji];
    const ST dz_imag = g20 * g0[ji] + g21 * g1[ji] + g22 * g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    if (const size_t psiOutIndex = complexBandCount + j; psiOutIndex < wanted_orbital_count)
    {
      psi[psiOutIndex]     = c * val_real - s * val_imag;
      grad_psi[psiOutIndex][0] = c * gx_real - s * gx_imag;
      grad_psi[psiOutIndex][1] = c * gy_real - s * gy_imag;
      grad_psi[psiOutIndex][2] = c * gz_real - s * gz_imag;

      const ST hess_trace_r = PackedTrace(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], sym_recip_metric);
      const ST hess_trace_i = PackedTrace(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], sym_recip_metric);
      const ST laplacian_real   = hess_trace_r + mKK[j] * val_real + two * (kX * dx_imag + kY * dy_imag + kZ * dz_imag);
      const ST laplacian_imag   = hess_trace_i + mKK[j] * val_imag - two * (kX * dx_real + kY * dy_real + kZ * dz_real);
      laplacian_psi[psiOutIndex]  = c * laplacian_real - s * laplacian_imag;
    }
  }
}

template<typename ST>
void SplineComplexToReal<ST>::evaluateVdl(const ParticleSystem& P,
                                const int iat,
                                OrbitalValues& psi,
                                OrbitalGradients& grad_psi,
                                OrbitalValues& laplacian_psi)
{
  if (!device_mirror_)
  {
    const SpaceVec& r = P.effectivePos(iat);
    SpaceVec ru(cell_lattice_.toLatticeWrapped(r));

    SplineStore->evaluate_vdh(ru, myV, myG, myH);
    assign_vdl(r, psi, grad_psi, laplacian_psi, 0, psi.size());
    return;
  }

  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru(cell_lattice_.toLatticeWrapped(r));

  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;

  const auto spline_padded_size = myV.size();
  const auto orbitalset_padded_size = paddedElemCount<TT>(OrbitalSetExtent);
  device_scratch.resize(spline_padded_size * FieldSlots3D::FIELD_COUNT);
  eval_scratch.resize(orbitalset_padded_size * 5);

  auto* spline_eval_ptr = device_scratch.data();
  auto* result_buf_ptr = eval_scratch.data();
  const auto x = r[0], y = r[1], z = r[2];
  const auto rux = ru[0], ruy = ru[1], ruz = ru[2];
  auto* frame_ptr = frame_table_offload->data();
  auto* band_table_ptr = band_table_offload->data();
  const size_t local_complex_band_count = complexBandCount;
  const auto wanted_orbital_count    = psi.size();
  const auto complex_spline_count   = kCartList.size();

  {
    ScopedWallTimer offload(offload_stopwatch_);
    packed_pos_buffer.resize(3);
    packed_pos_buffer[0] = rux;
    packed_pos_buffer[1] = ruy;
    packed_pos_buffer[2] = ruz;
    packed_pos_buffer.syncToDevice();

    device_mirror_->batch_evaluate_vdh(1, packed_pos_buffer.data(), 3, spline_eval_ptr,
                                     spline_padded_size * FieldSlots3D::FIELD_COUNT, spline_padded_size);

    #pragma omp target teams distribute num_teams(ChunkTeamCount) \
        map(always, from: result_buf_ptr[0:orbitalset_padded_size*5])
    for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
    {
      const size_t first = ItemsPerTeam * offload_team_id;
      const size_t last  = device_math::min(first + ItemsPerTeam, spline_padded_size);

      #pragma omp parallel for
      for (int index = 0; index < last - first; index++)
        trace_second_derivs(spline_eval_ptr, spline_padded_size, first + index, frame_ptr);
      const size_t first_complex_index = first / 2;
      const size_t last_complex_index  = device_math::min(last / 2, complex_spline_count);
      #pragma omp parallel for
      for (int index = first_complex_index; index < last_complex_index; index++)
        C2R::assign_vdl(index, local_complex_band_count, x, y, z, spline_eval_ptr, spline_padded_size, frame_ptr,
                        band_table_ptr, result_buf_ptr, orbitalset_padded_size);
    }
  }

  for (size_t i = 0; i < wanted_orbital_count; i++)
    psi[i] = eval_scratch[i];
  for (size_t i = 0; i < wanted_orbital_count; i++)
    for (int d = 0; d < 3; d++)
      grad_psi[i][d] = eval_scratch[i + orbitalset_padded_size * (d + 1)];
  for (size_t i = 0; i < wanted_orbital_count; i++)
    laplacian_psi[i] = -eval_scratch[i + orbitalset_padded_size * 4];
}

template<typename ST>
void SplineComplexToReal<ST>::evaluateVdlMultiPos(const PinnedCoefVector& batch_positions,
                                        const RefList<OrbitalValues>& value_vec_list,
                                        const RefList<OrbitalGradients>& psi_gradient_refs,
                                        const RefList<OrbitalValues>& hess_vec_list,
                                        PinnedCoefVector& device_scratch,
                                        PinnedValueVector& eval_scratch) const
{
  const size_t position_count          = value_vec_list.size();
  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;
  const auto spline_padded_size = myV.size();
  const auto orbitalset_padded_size = paddedElemCount<TT>(OrbitalSetExtent);
  device_scratch.resize(spline_padded_size * position_count * FieldSlots3D::FIELD_COUNT);
  eval_scratch.resize(orbitalset_padded_size * position_count * 5);

  auto* batch_positions_ptr               = const_cast<ST*>(batch_positions.data());
  auto* spline_eval_ptr        = device_scratch.data();
  auto* result_buf_ptr        = eval_scratch.data();
  auto* frame_ptr = frame_table_offload->data();
  auto* band_table_ptr = band_table_offload->data();
  const size_t local_complex_band_count = complexBandCount;
  const auto wanted_orbital_count    = value_vec_list[0].get().size();
  const auto complex_spline_count   = kCartList.size();

  {
    ScopedWallTimer offload(offload_stopwatch_);
    const_cast<PinnedCoefVector&>(batch_positions).syncToDevice();

    device_mirror_->batch_evaluate_vdh(position_count, batch_positions_ptr + 3, 6, spline_eval_ptr,
                                     spline_padded_size * FieldSlots3D::FIELD_COUNT, spline_padded_size);

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount*position_count) \
        map(always, from: result_buf_ptr[0:orbitalset_padded_size*position_count*5])
    for (int iw = 0; iw < position_count; iw++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const size_t first = ItemsPerTeam * offload_team_id;
        const size_t last  = device_math::min(first + ItemsPerTeam, spline_padded_size);

        auto* restrict device_scratch_iw_ptr = spline_eval_ptr + spline_padded_size * iw * FieldSlots3D::FIELD_COUNT;
        auto* restrict orbital_iw_ptr             = result_buf_ptr + orbitalset_padded_size * iw * 5;

        #pragma omp parallel for
        for (int index = 0; index < last - first; index++)
          trace_second_derivs(device_scratch_iw_ptr, spline_padded_size, first + index, frame_ptr);
        const size_t first_complex_index = first / 2;
        const size_t last_complex_index  = device_math::min(last / 2, complex_spline_count);
        #pragma omp parallel for
        for (int index = first_complex_index; index < last_complex_index; index++)
          C2R::assign_vdl(index, local_complex_band_count, batch_positions_ptr[iw * 6], batch_positions_ptr[iw * 6 + 1],
                          batch_positions_ptr[iw * 6 + 2], device_scratch_iw_ptr, spline_padded_size, frame_ptr,
                          band_table_ptr, orbital_iw_ptr, orbitalset_padded_size);
      }
  }

  for (int iw = 0; iw < position_count; ++iw)
  {
    auto* restrict eval_iw_ptr = result_buf_ptr + orbitalset_padded_size * iw * 5;
    OrbitalValues& orbital_values(value_vec_list[iw]);
    OrbitalGradients& orbital_gradients(psi_gradient_refs[iw]);
    OrbitalValues& orbital_laplacians(hess_vec_list[iw]);
    for (size_t i = 0; i < wanted_orbital_count; i++)
    {
      orbital_values[i]     = eval_iw_ptr[i];
      orbital_gradients[i][0] = eval_iw_ptr[i + orbitalset_padded_size];
      orbital_gradients[i][1] = eval_iw_ptr[i + orbitalset_padded_size * 2];
      orbital_gradients[i][2] = eval_iw_ptr[i + orbitalset_padded_size * 3];
      orbital_laplacians[i]   = -eval_iw_ptr[i + orbitalset_padded_size * 4];
    }
  }
}

template<typename ST>
void SplineComplexToReal<ST>::batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orb_set_list,
                                   const RefListWithHead<ParticleSystem>& particle_list,
                                   int iat,
                                   const RefList<OrbitalValues>& value_vec_list,
                                   const RefList<OrbitalGradients>& psi_gradient_refs,
                                   const RefList<OrbitalValues>& hess_vec_list) const
{
  if (!device_mirror_)
  {
    SplineOrbitalSet::batch_evaluateVDL(orb_set_list, particle_list, iat, value_vec_list, psi_gradient_refs, hess_vec_list);
    return;
  }

  assert(this == &orb_set_list.getHead());
  auto& phi_head         = orb_set_list.getDowncastHead<SplineComplexToReal<ST>>();
  auto& batch_buffers             = phi_head.batch_mem_handle_.fetchResource();
  auto& batch_pos_copy        = batch_buffers.batch_pos_copy;
  auto& batch_device_scratch = batch_buffers.batch_device_scratch;
  auto& batch_eval_scratch = batch_buffers.batch_eval_scratch;
  const int walker_target_count       = orb_set_list.size();
  batch_pos_copy.resize(walker_target_count * 6);

  for (int iw = 0; iw < walker_target_count; ++iw)
  {
    const SpaceVec& r = particle_list[iw].effectivePos(iat);
    pack_cart_and_lattice(r, SpaceVec(cell_lattice_.toLatticeWrapped(r)), batch_pos_copy.data() + iw * 6);
  }

  phi_head.evaluateVdlMultiPos(batch_pos_copy, value_vec_list, psi_gradient_refs, hess_vec_list, batch_device_scratch,
                               batch_eval_scratch);
}

template<typename ST>
void SplineComplexToReal<ST>::batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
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
  auto& phi_head         = orbital_list.getDowncastHead<SplineComplexToReal<ST>>();
  auto& batch_buffers             = phi_head.batch_mem_handle_.fetchResource();
  auto& upload_buffer         = batch_buffers.upload_buffer;
  auto& ratio_grad_private         = batch_buffers.ratio_grad_private;
  auto& batch_device_scratch = batch_buffers.batch_device_scratch;
  auto& batch_eval_scratch = batch_buffers.batch_eval_scratch;
  const int walker_target_count       = orbital_list.size();
  upload_buffer.resize(walker_target_count, sizeof(ST) * 6 + sizeof(ValueType*));

  for (int iw = 0; iw < walker_target_count; ++iw)
  {
    const SpaceVec& r = particle_list[iw].effectivePos(iat);
    pack_cart_and_lattice(r, SpaceVec(cell_lattice_.toLatticeWrapped(r)), reinterpret_cast<ST*>(upload_buffer[iw]));

    auto& slaterInverseRow_ptr = *reinterpret_cast<const ValueType**>(upload_buffer[iw] + sizeof(ST) * 6);
    slaterInverseRow_ptr       = inverseRowPtrs[iw];
  }

  const size_t position_count          = walker_target_count;
  const auto spline_padded_size = myV.size();
  const auto orbitalset_padded_size = paddedElemCount<TT>(OrbitalSetExtent);
  const size_t ItemsPerTeam = 512;
  const int ChunkTeamCount            = (myV.size() + ItemsPerTeam - 1) / ItemsPerTeam;

  batch_device_scratch.resize(spline_padded_size * position_count * FieldSlots3D::FIELD_COUNT);
  batch_eval_scratch.resize(orbitalset_padded_size * position_count * 5);
  ratio_grad_private.resize(position_count, ChunkTeamCount * 4);

  auto* staging_buffer_ptr             = upload_buffer.data();
  auto* spline_eval_ptr        = batch_device_scratch.data();
  auto* result_buf_ptr        = batch_eval_scratch.data();
  auto* frame_ptr = frame_table_offload->data();
  auto* band_table_ptr = band_table_offload->data();
  auto* orbital_vdl_ptr                = batch_vdl_arr.data();
  auto* ratio_grad_private_ptr             = ratio_grad_private.data();
  const size_t staging_buffer_stride   = upload_buffer.cols();
  const auto wanted_orbital_count    = batch_vdl_arr.size(2);
  const size_t phi_vdl_stride      = position_count * wanted_orbital_count;
  const size_t local_complex_band_count = complexBandCount;
  const auto complex_spline_count   = kCartList.size();

  {
    ScopedWallTimer offload(offload_stopwatch_);
    upload_buffer.syncToDevice();

    {
      assert(upload_buffer.cols() % sizeof(ST) == 0 && "Bug! upload_buffer.cols() not divisible by sizeof(ST)");
      const int pos_record_stride = upload_buffer.cols() / sizeof(ST);
      device_mirror_->batch_evaluate_vdh(position_count, reinterpret_cast<ST*>(upload_buffer.data()) + 3, pos_record_stride,
                                       spline_eval_ptr, spline_padded_size * FieldSlots3D::FIELD_COUNT,
                                       spline_padded_size);
    }

    #pragma omp target teams distribute collapse(2) num_teams(ChunkTeamCount*position_count) \
        map(always, from: ratio_grad_private_ptr[0:ratio_grad_private.size()])
    for (int iw = 0; iw < position_count; iw++)
      for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      {
        const size_t first = ItemsPerTeam * offload_team_id;
        const size_t last  = device_math::min(first + ItemsPerTeam, spline_padded_size);

        auto* restrict device_scratch_iw_ptr = spline_eval_ptr + spline_padded_size * iw * FieldSlots3D::FIELD_COUNT;
        auto* restrict orbital_iw_ptr             = result_buf_ptr + orbitalset_padded_size * iw * 5;
        const auto* restrict staging_pos_iw_ptr       = reinterpret_cast<ST*>(staging_buffer_ptr + staging_buffer_stride * iw);
        const auto* restrict slaterInverseRow_iw_ptr =
            *reinterpret_cast<ValueType**>(staging_buffer_ptr + staging_buffer_stride * iw + sizeof(ST) * 6);

        #pragma omp parallel for
        for (int index = 0; index < last - first; index++)
          trace_second_derivs(device_scratch_iw_ptr, spline_padded_size, first + index, frame_ptr);
        const size_t first_complex_index = first / 2;
        const size_t last_complex_index  = device_math::min(last / 2, complex_spline_count);
        #pragma omp parallel for
        for (int index = first_complex_index; index < last_complex_index; index++)
          C2R::assign_vdl(index, local_complex_band_count, staging_pos_iw_ptr[0], staging_pos_iw_ptr[1],
                          staging_pos_iw_ptr[2], device_scratch_iw_ptr, spline_padded_size, frame_ptr,
                          band_table_ptr, orbital_iw_ptr, orbitalset_padded_size);

        ValueType* restrict psi    = orbital_iw_ptr;
        ValueType* restrict psi_gradient_x = orbital_iw_ptr + orbitalset_padded_size;
        ValueType* restrict psi_gradient_y = orbital_iw_ptr + orbitalset_padded_size * 2;
        ValueType* restrict psi_gradient_z = orbital_iw_ptr + orbitalset_padded_size * 3;
        ValueType* restrict laplacian_psi  = orbital_iw_ptr + orbitalset_padded_size * 4;

        ValueType* restrict walker_phi_ptr    = orbital_vdl_ptr + iw * wanted_orbital_count;
        ValueType* restrict out_laplacian  = walker_phi_ptr + phi_vdl_stride;
        ValueType* restrict out_grad_x = out_laplacian + phi_vdl_stride;
        ValueType* restrict out_grad_y = out_grad_x + phi_vdl_stride;
        ValueType* restrict out_grad_z = out_grad_y + phi_vdl_stride;

        const size_t real_begin = first_complex_index + device_math::min(local_complex_band_count, first_complex_index);
        const size_t real_band_end =
            device_math::min(last_complex_index + device_math::min(local_complex_band_count, last_complex_index), wanted_orbital_count);
        ValueType ratio(0), gradient_sum_x(0), gradient_sum_y(0), gradient_sum_z(0);
        #pragma omp parallel for reduction(+: ratio, gradient_sum_x, gradient_sum_y, gradient_sum_z)
        for (int j = real_begin; j < real_band_end; j++)
        {
          walker_phi_ptr[j]    = psi[j];
          out_grad_x[j] = psi_gradient_x[j];
          out_grad_y[j] = psi_gradient_y[j];
          out_grad_z[j] = psi_gradient_z[j];
          out_laplacian[j]  = laplacian_psi[j];

          ratio += psi[j] * slaterInverseRow_iw_ptr[j];
          gradient_sum_x += psi_gradient_x[j] * slaterInverseRow_iw_ptr[j];
          gradient_sum_y += psi_gradient_y[j] * slaterInverseRow_iw_ptr[j];
          gradient_sum_z += psi_gradient_z[j] * slaterInverseRow_iw_ptr[j];
        }

        auto* restrict team_partials = ratio_grad_private_ptr + (iw * ChunkTeamCount + offload_team_id) * 4;
        team_partials[0]             = ratio;
        team_partials[1]             = gradient_sum_x;
        team_partials[2]             = gradient_sum_y;
        team_partials[3]             = gradient_sum_z;
      }
  }

  for (int iw = 0; iw < position_count; iw++)
  {
    ValueType ratio(0);
    for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
      ratio += ratio_grad_private[iw][offload_team_id * 4];
    ratio_values[iw] = ratio;

    ValueType gradient_sum_x(0), gradient_sum_y(0), gradient_sum_z(0);
    for (int offload_team_id = 0; offload_team_id < ChunkTeamCount; offload_team_id++)
    {
      gradient_sum_x += ratio_grad_private[iw][offload_team_id * 4 + 1];
      gradient_sum_y += ratio_grad_private[iw][offload_team_id * 4 + 2];
      gradient_sum_z += ratio_grad_private[iw][offload_team_id * 4 + 3];
    }
    particle_gradient[iw] = SpatialDeriv{gradient_sum_x / ratio, gradient_sum_y / ratio, gradient_sum_z / ratio};
  }
}

template<typename ST>
void SplineComplexToReal<ST>::evaluateVDH(const ParticleSystem& P,
                                const int iat,
                                OrbitalValues& psi,
                                OrbitalGradients& grad_psi,
                                SecondDerivVector& hessians_out)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru(cell_lattice_.toLatticeWrapped(r));
  SplineStore->evaluate_vdh(ru, myV, myG, myH);
  assign_vdh(r, psi, grad_psi, hessians_out, 0, psi.size());
}

template<typename ST>
void SplineComplexToReal<ST>::evaluateVDHDH(const ParticleSystem& P,
                                  const int iat,
                                  OrbitalValues& psi,
                                  OrbitalGradients& grad_psi,
                                  SecondDerivVector& hessians_out,
                                  TripleDerivVector& third_derivs)
{
  const SpaceVec& r = P.effectivePos(iat);
  SpaceVec ru(cell_lattice_.toLatticeWrapped(r));
  SplineStore->evaluate_vdhdh(ru, myV, myG, myH, third_deriv_store);
  assign_vdhdh(r, psi, grad_psi, hessians_out, third_derivs, 0, psi.size());
}

template<typename ST>
void SplineComplexToReal<ST>::evaluate_by_particle(const ParticleSystem& P,
                                         int first,
                                         int last,
                                         OrbitalValueTable& log_slater_value,
                                         OrbitalGradTable& grad_logdet,
                                         OrbitalValueTable& laplacian_logdet)
{
  if (!device_mirror_)
  {
    SplineOrbitalSet::evaluate_by_particle(P, first, last, log_slater_value, grad_logdet, laplacian_logdet);
    return;
  }

  const int block_size = 16;

  std::vector<OrbitalValues> batch_orbital_values;
  std::vector<OrbitalGradients> batch_orbital_gradients;
  std::vector<OrbitalValues> batch_orbital_laplacians;
  RefList<OrbitalValues> value_vec_list;
  RefList<OrbitalGradients> psi_gradient_refs;
  RefList<OrbitalValues> hess_vec_list;

  batch_orbital_values.reserve(block_size);
  batch_orbital_gradients.reserve(block_size);
  batch_orbital_laplacians.reserve(block_size);
  value_vec_list.reserve(block_size);
  psi_gradient_refs.reserve(block_size);
  hess_vec_list.reserve(block_size);

  for (int iat = first, i = 0; iat < last; iat += block_size, i += block_size)
  {
    const int block_particle_count = std::min(last - iat, block_size);
    packed_pos_buffer.resize(block_particle_count * 6);
    batch_orbital_values.clear();
    batch_orbital_gradients.clear();
    batch_orbital_laplacians.clear();
    value_vec_list.clear();
    psi_gradient_refs.clear();
    hess_vec_list.clear();

    for (int block_pos_index = 0; block_pos_index < block_particle_count; ++block_pos_index)
    {
      const SpaceVec& r = P.effectivePos(iat + block_pos_index);
      pack_cart_and_lattice(r, SpaceVec(cell_lattice_.toLatticeWrapped(r)), packed_pos_buffer.data() + block_pos_index * 6);
    }

    for (int block_pos_index = 0; block_pos_index < block_particle_count; ++block_pos_index)
    {
      batch_orbital_values.emplace_back(log_slater_value[i + block_pos_index], OrbitalSetExtent);
      batch_orbital_gradients.emplace_back(grad_logdet[i + block_pos_index], OrbitalSetExtent);
      batch_orbital_laplacians.emplace_back(laplacian_logdet[i + block_pos_index], OrbitalSetExtent);

      value_vec_list.push_back(batch_orbital_values[block_pos_index]);
      psi_gradient_refs.push_back(batch_orbital_gradients[block_pos_index]);
      hess_vec_list.push_back(batch_orbital_laplacians[block_pos_index]);
    }

    evaluateVdlMultiPos(packed_pos_buffer, value_vec_list, psi_gradient_refs, hess_vec_list, device_scratch, eval_scratch);
  }
}

template<typename ST>
inline void SplineComplexToReal<ST>::assign_vdl_from_l(const SpaceVec& r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  constexpr ST two(2);
  const ST x = r[0], y = r[1], z = r[2];

  const ST* restrict k0 = kvec_cart_offload->data(0);
  HINT_ALIGNED(k0);
  const ST* restrict k1 = kvec_cart_offload->data(1);
  HINT_ALIGNED(k1);
  const ST* restrict k2 = kvec_cart_offload->data(2);
  HINT_ALIGNED(k2);

  const ST* restrict g0 = myG.data(0);
  HINT_ALIGNED(g0);
  const ST* restrict g1 = myG.data(1);
  HINT_ALIGNED(g1);
  const ST* restrict g2 = myG.data(2);
  HINT_ALIGNED(g2);

  const size_t N = kCartList.size();

  const size_t wanted_orbital_count = psi.size();
#pragma omp simd
  for (size_t j = 0; j < complexBandCount; j++)
  {
    const size_t jr = j << 1;
    const size_t ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g0[jr];
    const ST dy_real = g1[jr];
    const ST dz_real = g2[jr];

    const ST dx_imag = g0[ji];
    const ST dy_imag = g1[ji];
    const ST dz_imag = g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    const ST laplacian_real = myL[jr] + (*kvec_gram_offload)[j] * val_real + two * (kX * dx_imag + kY * dy_imag + kZ * dz_imag);
    const ST laplacian_imag = myL[ji] + (*kvec_gram_offload)[j] * val_imag - two * (kX * dx_real + kY * dy_real + kZ * dz_real);

    if (jr < wanted_orbital_count)
    {
      psi[jr]     = c * val_real - s * val_imag;
      laplacian_psi[jr]   = c * laplacian_real - s * laplacian_imag;
      grad_psi[jr][0] = c * gx_real - s * gx_imag;
      grad_psi[jr][1] = c * gy_real - s * gy_imag;
      grad_psi[jr][2] = c * gz_real - s * gz_imag;
    }
    if (ji < wanted_orbital_count)
    {
      psi[ji]     = c * val_imag + s * val_real;
      laplacian_psi[ji]   = c * laplacian_imag + s * laplacian_real;
      grad_psi[ji][0] = c * gx_imag + s * gx_real;
      grad_psi[ji][1] = c * gy_imag + s * gy_real;
      grad_psi[ji][2] = c * gz_imag + s * gz_real;
    }
  }

#pragma omp simd
  for (size_t j = complexBandCount; j < N; j++)
  {
    const size_t jr = j << 1;
    const size_t ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g0[jr];
    const ST dy_real = g1[jr];
    const ST dz_real = g2[jr];

    const ST dx_imag = g0[ji];
    const ST dy_imag = g1[ji];
    const ST dz_imag = g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;
    if (const size_t psiOutIndex = complexBandCount + j; psiOutIndex < wanted_orbital_count)
    {
      psi[psiOutIndex]     = c * val_real - s * val_imag;
      grad_psi[psiOutIndex][0] = c * gx_real - s * gx_imag;
      grad_psi[psiOutIndex][1] = c * gy_real - s * gy_imag;
      grad_psi[psiOutIndex][2] = c * gz_real - s * gz_imag;

      const ST laplacian_real  = myL[jr] + (*kvec_gram_offload)[j] * val_real + two * (kX * dx_imag + kY * dy_imag + kZ * dz_imag);
      const ST laplacian_imag  = myL[ji] + (*kvec_gram_offload)[j] * val_imag - two * (kX * dx_real + kY * dy_real + kZ * dz_real);
      laplacian_psi[psiOutIndex] = c * laplacian_real - s * laplacian_imag;
    }
  }
}

template<typename ST>
void SplineComplexToReal<ST>::assign_vdh(const SpaceVec& r,
                               OrbitalValues& psi,
                               OrbitalGradients& grad_psi,
                               SecondDerivVector& hessians_out,
                               int first,
                               int last) const
{
  last = last > kCartList.size() ? kCartList.size() : last;

  const ST g00 = cell_lattice_.G(0), g01 = cell_lattice_.G(1), g02 = cell_lattice_.G(2), g10 = cell_lattice_.G(3),
           g11 = cell_lattice_.G(4), g12 = cell_lattice_.G(5), g20 = cell_lattice_.G(6), g21 = cell_lattice_.G(7),
           g22 = cell_lattice_.G(8);
  const ST x = r[0], y = r[1], z = r[2];

  const ST* restrict k0 = kvec_cart_offload->data(0);
  const ST* restrict k1 = kvec_cart_offload->data(1);
  const ST* restrict k2 = kvec_cart_offload->data(2);

  const ST* restrict g0  = myG.data(0);
  const ST* restrict g1  = myG.data(1);
  const ST* restrict g2  = myG.data(2);
  const ST* restrict h00 = myH.data(0);
  const ST* restrict h01 = myH.data(1);
  const ST* restrict h02 = myH.data(2);
  const ST* restrict h11 = myH.data(3);
  const ST* restrict h12 = myH.data(4);
  const ST* restrict h22 = myH.data(5);

  const size_t wanted_orbital_count = psi.size();
#pragma omp simd
  for (size_t j = first; j < std::min(complexBandCount, last); j++)
  {
    int jr = j << 1;
    int ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g00 * g0[jr] + g01 * g1[jr] + g02 * g2[jr];
    const ST dy_real = g10 * g0[jr] + g11 * g1[jr] + g12 * g2[jr];
    const ST dz_real = g20 * g0[jr] + g21 * g1[jr] + g22 * g2[jr];

    const ST dx_imag = g00 * g0[ji] + g01 * g1[ji] + g02 * g2[ji];
    const ST dy_imag = g10 * g0[ji] + g11 * g1[ji] + g12 * g2[ji];
    const ST dz_imag = g20 * g0[ji] + g21 * g1[ji] + g22 * g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    if (jr < wanted_orbital_count)
    {
      psi[jr]     = c * val_real - s * val_imag;
      grad_psi[jr][0] = c * gx_real - s * gx_imag;
      grad_psi[jr][1] = c * gy_real - s * gy_imag;
      grad_psi[jr][2] = c * gz_real - s * gz_imag;
    }

    if (ji < wanted_orbital_count)
    {
      psi[ji]     = c * val_imag + s * val_real;
      grad_psi[ji][0] = c * gx_imag + s * gx_real;
      grad_psi[ji][1] = c * gy_imag + s * gy_real;
      grad_psi[ji][2] = c * gz_imag + s * gz_real;
    }

    const ST cart_hess_xx_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g00, g01, g02) + kX * (gx_imag + dx_imag);
    const ST cart_hess_xy_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g10, g11, g12) + kX * (gy_imag + dy_imag);
    const ST cart_hess_xz_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g20, g21, g22) + kX * (gz_imag + dz_imag);
    const ST cart_hess_yx_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g00, g01, g02) + kY * (gx_imag + dx_imag);
    const ST cart_hess_yy_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g10, g11, g12) + kY * (gy_imag + dy_imag);
    const ST cart_hess_yz_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g20, g21, g22) + kY * (gz_imag + dz_imag);
    const ST cart_hess_zx_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g00, g01, g02) + kZ * (gx_imag + dx_imag);
    const ST cart_hess_zy_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g10, g11, g12) + kZ * (gy_imag + dy_imag);
    const ST cart_hess_zz_r =
        bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g20, g21, g22) + kZ * (gz_imag + dz_imag);

    const ST cart_hess_xx_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g00, g01, g02) - kX * (gx_real + dx_real);
    const ST cart_hess_xy_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g10, g11, g12) - kX * (gy_real + dy_real);
    const ST cart_hess_xz_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g20, g21, g22) - kX * (gz_real + dz_real);
    const ST cart_hess_yx_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g00, g01, g02) - kY * (gx_real + dx_real);
    const ST cart_hess_yy_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g10, g11, g12) - kY * (gy_real + dy_real);
    const ST cart_hess_yz_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g20, g21, g22) - kY * (gz_real + dz_real);
    const ST cart_hess_zx_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g00, g01, g02) - kZ * (gx_real + dx_real);
    const ST cart_hess_zy_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g10, g11, g12) - kZ * (gy_real + dy_real);
    const ST cart_hess_zz_i =
        bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g20, g21, g22) - kZ * (gz_real + dz_real);

    if (jr < wanted_orbital_count)
    {
      hessians_out[jr][0] = c * cart_hess_xx_r - s * cart_hess_xx_i;
      hessians_out[jr][1] = c * cart_hess_xy_r - s * cart_hess_xy_i;
      hessians_out[jr][2] = c * cart_hess_xz_r - s * cart_hess_xz_i;
      hessians_out[jr][3] = c * cart_hess_yx_r - s * cart_hess_yx_i;
      hessians_out[jr][4] = c * cart_hess_yy_r - s * cart_hess_yy_i;
      hessians_out[jr][5] = c * cart_hess_yz_r - s * cart_hess_yz_i;
      hessians_out[jr][6] = c * cart_hess_zx_r - s * cart_hess_zx_i;
      hessians_out[jr][7] = c * cart_hess_zy_r - s * cart_hess_zy_i;
      hessians_out[jr][8] = c * cart_hess_zz_r - s * cart_hess_zz_i;
    }

    if (ji < wanted_orbital_count)
    {
      hessians_out[ji][0] = c * cart_hess_xx_i + s * cart_hess_xx_r;
      hessians_out[ji][1] = c * cart_hess_xy_i + s * cart_hess_xy_r;
      hessians_out[ji][2] = c * cart_hess_xz_i + s * cart_hess_xz_r;
      hessians_out[ji][3] = c * cart_hess_yx_i + s * cart_hess_yx_r;
      hessians_out[ji][4] = c * cart_hess_yy_i + s * cart_hess_yy_r;
      hessians_out[ji][5] = c * cart_hess_yz_i + s * cart_hess_yz_r;
      hessians_out[ji][6] = c * cart_hess_zx_i + s * cart_hess_zx_r;
      hessians_out[ji][7] = c * cart_hess_zy_i + s * cart_hess_zy_r;
      hessians_out[ji][8] = c * cart_hess_zz_i + s * cart_hess_zz_r;
    }
  }

#pragma omp simd
  for (size_t j = std::max(complexBandCount, first); j < last; j++)
  {
    int jr = j << 1;
    int ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g00 * g0[jr] + g01 * g1[jr] + g02 * g2[jr];
    const ST dy_real = g10 * g0[jr] + g11 * g1[jr] + g12 * g2[jr];
    const ST dz_real = g20 * g0[jr] + g21 * g1[jr] + g22 * g2[jr];

    const ST dx_imag = g00 * g0[ji] + g01 * g1[ji] + g02 * g2[ji];
    const ST dy_imag = g10 * g0[ji] + g11 * g1[ji] + g12 * g2[ji];
    const ST dz_imag = g20 * g0[ji] + g21 * g1[ji] + g22 * g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    if (const size_t psiOutIndex = complexBandCount + j; psiOutIndex < wanted_orbital_count)
    {
      psi[psiOutIndex]     = c * val_real - s * val_imag;
      grad_psi[psiOutIndex][0] = c * gx_real - s * gx_imag;
      grad_psi[psiOutIndex][1] = c * gy_real - s * gy_imag;
      grad_psi[psiOutIndex][2] = c * gz_real - s * gz_imag;

      const ST cart_hess_xx_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g00, g01, g02) +
          kX * (gx_imag + dx_imag);
      const ST cart_hess_xy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g10, g11, g12) +
          kX * (gy_imag + dy_imag);
      const ST cart_hess_xz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g20, g21, g22) +
          kX * (gz_imag + dz_imag);
      const ST cart_hess_yx_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g00, g01, g02) +
          kY * (gx_imag + dx_imag);
      const ST cart_hess_yy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g10, g11, g12) +
          kY * (gy_imag + dy_imag);
      const ST cart_hess_yz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g20, g21, g22) +
          kY * (gz_imag + dz_imag);
      const ST cart_hess_zx_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g00, g01, g02) +
          kZ * (gx_imag + dx_imag);
      const ST cart_hess_zy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g10, g11, g12) +
          kZ * (gy_imag + dy_imag);
      const ST cart_hess_zz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g20, g21, g22) +
          kZ * (gz_imag + dz_imag);

      const ST cart_hess_xx_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g00, g01, g02) -
          kX * (gx_real + dx_real);
      const ST cart_hess_xy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g10, g11, g12) -
          kX * (gy_real + dy_real);
      const ST cart_hess_xz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g20, g21, g22) -
          kX * (gz_real + dz_real);
      const ST cart_hess_yx_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g00, g01, g02) -
          kY * (gx_real + dx_real);
      const ST cart_hess_yy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g10, g11, g12) -
          kY * (gy_real + dy_real);
      const ST cart_hess_yz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g20, g21, g22) -
          kY * (gz_real + dz_real);
      const ST cart_hess_zx_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g00, g01, g02) -
          kZ * (gx_real + dx_real);
      const ST cart_hess_zy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g10, g11, g12) -
          kZ * (gy_real + dy_real);
      const ST cart_hess_zz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g20, g21, g22) -
          kZ * (gz_real + dz_real);

      hessians_out[psiOutIndex][0] = c * cart_hess_xx_r - s * cart_hess_xx_i;
      hessians_out[psiOutIndex][1] = c * cart_hess_xy_r - s * cart_hess_xy_i;
      hessians_out[psiOutIndex][2] = c * cart_hess_xz_r - s * cart_hess_xz_i;
      hessians_out[psiOutIndex][3] = c * cart_hess_yx_r - s * cart_hess_yx_i;
      hessians_out[psiOutIndex][4] = c * cart_hess_yy_r - s * cart_hess_yy_i;
      hessians_out[psiOutIndex][5] = c * cart_hess_yz_r - s * cart_hess_yz_i;
      hessians_out[psiOutIndex][6] = c * cart_hess_zx_r - s * cart_hess_zx_i;
      hessians_out[psiOutIndex][7] = c * cart_hess_zy_r - s * cart_hess_zy_i;
      hessians_out[psiOutIndex][8] = c * cart_hess_zz_r - s * cart_hess_zz_i;
    }
  }
}

template<typename ST>
void SplineComplexToReal<ST>::assign_vdhdh(const SpaceVec& r,
                                 OrbitalValues& psi,
                                 OrbitalGradients& grad_psi,
                                 SecondDerivVector& hessians_out,
                                 TripleDerivVector& third_derivs,
                                 int first,
                                 int last) const
{
  last = last < 0 ? kCartList.size() : (last > kCartList.size() ? kCartList.size() : last);

  const ST g00 = cell_lattice_.G(0), g01 = cell_lattice_.G(1), g02 = cell_lattice_.G(2), g10 = cell_lattice_.G(3),
           g11 = cell_lattice_.G(4), g12 = cell_lattice_.G(5), g20 = cell_lattice_.G(6), g21 = cell_lattice_.G(7),
           g22 = cell_lattice_.G(8);
  const ST x = r[0], y = r[1], z = r[2];

  const ST* restrict k0 = kvec_cart_offload->data(0);
  const ST* restrict k1 = kvec_cart_offload->data(1);
  const ST* restrict k2 = kvec_cart_offload->data(2);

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

  const size_t wanted_orbital_count = psi.size();
#pragma omp simd
  for (size_t j = first; j < std::min(complexBandCount, last); j++)
  {
    int jr = j << 1;
    int ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g00 * g0[jr] + g01 * g1[jr] + g02 * g2[jr];
    const ST dy_real = g10 * g0[jr] + g11 * g1[jr] + g12 * g2[jr];
    const ST dz_real = g20 * g0[jr] + g21 * g1[jr] + g22 * g2[jr];

    const ST dx_imag = g00 * g0[ji] + g01 * g1[ji] + g02 * g2[ji];
    const ST dy_imag = g10 * g0[ji] + g11 * g1[ji] + g12 * g2[ji];
    const ST dz_imag = g20 * g0[ji] + g21 * g1[ji] + g22 * g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    if (jr < wanted_orbital_count)
    {
      psi[jr]     = c * val_real - s * val_imag;
      grad_psi[jr][0] = c * gx_real - s * gx_imag;
      grad_psi[jr][1] = c * gy_real - s * gy_imag;
      grad_psi[jr][2] = c * gz_real - s * gz_imag;
    }

    if (ji < wanted_orbital_count)
    {
      psi[ji]     = c * val_imag + s * val_real;
      grad_psi[ji][0] = c * gx_imag + s * gx_real;
      grad_psi[ji][1] = c * gy_imag + s * gy_real;
      grad_psi[ji][2] = c * gz_imag + s * gz_real;
    }

    const ST recip_hess_xx_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g00, g01, g02);
    const ST recip_hess_xy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g10, g11, g12);
    const ST recip_hess_xz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g20, g21, g22);
    const ST recip_hess_yy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g10, g11, g12);
    const ST recip_hess_yz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g20, g21, g22);
    const ST recip_hess_zz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g20, g21, g22);

    const ST recip_hess_xx_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g00, g01, g02);
    const ST recip_hess_xy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g10, g11, g12);
    const ST recip_hess_xz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g20, g21, g22);
    const ST recip_hess_yy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g10, g11, g12);
    const ST recip_hess_yz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g20, g21, g22);
    const ST recip_hess_zz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g20, g21, g22);

    const ST cart_hess_xx_r = recip_hess_xx_r + 2 * kX * dx_imag - kX * kX * val_real;
    const ST cart_hess_xy_r = recip_hess_xy_r + (kX * dy_imag + kY * dx_imag) - kX * kY * val_real;
    const ST cart_hess_xz_r = recip_hess_xz_r + (kX * dz_imag + kZ * dx_imag) - kX * kZ * val_real;
    const ST cart_hess_yy_r = recip_hess_yy_r + 2 * kY * dy_imag - kY * kY * val_real;
    const ST cart_hess_yz_r = recip_hess_yz_r + (kY * dz_imag + kZ * dy_imag) - kY * kZ * val_real;
    const ST cart_hess_zz_r = recip_hess_zz_r + 2 * kZ * dz_imag - kZ * kZ * val_real;

    const ST cart_hess_xx_i = recip_hess_xx_i - 2 * kX * dx_real - kX * kX * val_imag;
    const ST cart_hess_xy_i = recip_hess_xy_i - (kX * dy_real + kY * dx_real) - kX * kY * val_imag;
    const ST cart_hess_xz_i = recip_hess_xz_i - (kX * dz_real + kZ * dx_real) - kX * kZ * val_imag;
    const ST cart_hess_yy_i = recip_hess_yy_i - 2 * kY * dy_real - kY * kY * val_imag;
    const ST cart_hess_yz_i = recip_hess_yz_i - (kZ * dy_real + kY * dz_real) - kZ * kY * val_imag;
    const ST cart_hess_zz_i = recip_hess_zz_i - 2 * kZ * dz_real - kZ * kZ * val_imag;

    if (jr < wanted_orbital_count)
    {
      hessians_out[jr][0] = c * cart_hess_xx_r - s * cart_hess_xx_i;
      hessians_out[jr][1] = c * cart_hess_xy_r - s * cart_hess_xy_i;
      hessians_out[jr][2] = c * cart_hess_xz_r - s * cart_hess_xz_i;
      hessians_out[jr][3] = c * cart_hess_xy_r - s * cart_hess_xy_i;
      hessians_out[jr][4] = c * cart_hess_yy_r - s * cart_hess_yy_i;
      hessians_out[jr][5] = c * cart_hess_yz_r - s * cart_hess_yz_i;
      hessians_out[jr][6] = c * cart_hess_xz_r - s * cart_hess_xz_i;
      hessians_out[jr][7] = c * cart_hess_yz_r - s * cart_hess_yz_i;
      hessians_out[jr][8] = c * cart_hess_zz_r - s * cart_hess_zz_i;
    }

    if (ji < wanted_orbital_count)
    {
      hessians_out[ji][0] = c * cart_hess_xx_i + s * cart_hess_xx_r;
      hessians_out[ji][1] = c * cart_hess_xy_i + s * cart_hess_xy_r;
      hessians_out[ji][2] = c * cart_hess_xz_i + s * cart_hess_xz_r;
      hessians_out[ji][3] = c * cart_hess_xy_i + s * cart_hess_xy_r;
      hessians_out[ji][4] = c * cart_hess_yy_i + s * cart_hess_yy_r;
      hessians_out[ji][5] = c * cart_hess_yz_i + s * cart_hess_yz_r;
      hessians_out[ji][6] = c * cart_hess_xz_i + s * cart_hess_xz_r;
      hessians_out[ji][7] = c * cart_hess_yz_i + s * cart_hess_yz_r;
      hessians_out[ji][8] = c * cart_hess_zz_i + s * cart_hess_zz_r;
    }


    const ST recip_third_xxx_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g00, g01, g02, g00, g01, g02);
    const ST recip_third_xxy_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g00, g01, g02, g10, g11, g12);
    const ST recip_third_xxz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g00, g01, g02, g20, g21, g22);
    const ST recip_third_xyy_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g10, g11, g12, g10, g11, g12);
    const ST recip_third_xyz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g10, g11, g12, g20, g21, g22);
    const ST recip_third_xzz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g20, g21, g22, g20, g21, g22);
    const ST recip_third_yyy_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g10, g11, g12, g10, g11, g12, g10, g11, g12);
    const ST recip_third_yyz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g10, g11, g12, g10, g11, g12, g20, g21, g22);
    const ST recip_third_yzz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g10, g11, g12, g20, g21, g22, g20, g21, g22);
    const ST recip_third_zzz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                    gradhess112[jr], gradhess122[jr], gradhess222[jr], g20, g21, g22, g20, g21, g22, g20, g21, g22);

    const ST recip_third_xxx_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g00, g01, g02, g00, g01, g02);
    const ST recip_third_xxy_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g00, g01, g02, g10, g11, g12);
    const ST recip_third_xxz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g00, g01, g02, g20, g21, g22);
    const ST recip_third_xyy_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g10, g11, g12, g10, g11, g12);
    const ST recip_third_xyz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g10, g11, g12, g20, g21, g22);
    const ST recip_third_xzz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g20, g21, g22, g20, g21, g22);
    const ST recip_third_yyy_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g10, g11, g12, g10, g11, g12, g10, g11, g12);
    const ST recip_third_yyz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g10, g11, g12, g10, g11, g12, g20, g21, g22);
    const ST recip_third_yzz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g10, g11, g12, g20, g21, g22, g20, g21, g22);
    const ST recip_third_zzz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                    gradhess112[ji], gradhess122[ji], gradhess222[ji], g20, g21, g22, g20, g21, g22, g20, g21, g22);

    const ST cart_third_xxx_r = recip_third_xxx_r + 3 * kX * recip_hess_xx_i - 3 * kX * kX * dx_real - kX * kX * kX * val_imag;
    const ST cart_third_xxx_i = recip_third_xxx_i - 3 * kX * recip_hess_xx_r - 3 * kX * kX * dx_imag + kX * kX * kX * val_real;
    const ST cart_third_xxy_r =
        recip_third_xxy_r + (kY * recip_hess_xx_i + 2 * kX * recip_hess_xy_i) - (kX * kX * dy_real + 2 * kX * kY * dx_real) - kX * kX * kY * val_imag;
    const ST cart_third_xxy_i =
        recip_third_xxy_i - (kY * recip_hess_xx_r + 2 * kX * recip_hess_xy_r) - (kX * kX * dy_imag + 2 * kX * kY * dx_imag) + kX * kX * kY * val_real;
    const ST cart_third_xxz_r =
        recip_third_xxz_r + (kZ * recip_hess_xx_i + 2 * kX * recip_hess_xz_i) - (kX * kX * dz_real + 2 * kX * kZ * dx_real) - kX * kX * kZ * val_imag;
    const ST cart_third_xxz_i =
        recip_third_xxz_i - (kZ * recip_hess_xx_r + 2 * kX * recip_hess_xz_r) - (kX * kX * dz_imag + 2 * kX * kZ * dx_imag) + kX * kX * kZ * val_real;
    const ST cart_third_xyy_r =
        recip_third_xyy_r + (2 * kY * recip_hess_xy_i + kX * recip_hess_yy_i) - (2 * kX * kY * dy_real + kY * kY * dx_real) - kX * kY * kY * val_imag;
    const ST cart_third_xyy_i =
        recip_third_xyy_i - (2 * kY * recip_hess_xy_r + kX * recip_hess_yy_r) - (2 * kX * kY * dy_imag + kY * kY * dx_imag) + kX * kY * kY * val_real;
    const ST cart_third_xyz_r = recip_third_xyz_r + (kX * recip_hess_yz_i + kY * recip_hess_xz_i + kZ * recip_hess_xy_i) -
        (kX * kY * dz_real + kY * kZ * dx_real + kZ * kX * dy_real) - kX * kY * kZ * val_imag;
    const ST cart_third_xyz_i = recip_third_xyz_i - (kX * recip_hess_yz_r + kY * recip_hess_xz_r + kZ * recip_hess_xy_r) -
        (kX * kY * dz_imag + kY * kZ * dx_imag + kZ * kX * dy_imag) + kX * kY * kZ * val_real;
    const ST cart_third_xzz_r =
        recip_third_xzz_r + (2 * kZ * recip_hess_xz_i + kX * recip_hess_zz_i) - (2 * kX * kZ * dz_real + kZ * kZ * dx_real) - kX * kZ * kZ * val_imag;
    const ST cart_third_xzz_i =
        recip_third_xzz_i - (2 * kZ * recip_hess_xz_r + kX * recip_hess_zz_r) - (2 * kX * kZ * dz_imag + kZ * kZ * dx_imag) + kX * kZ * kZ * val_real;
    const ST cart_third_yyy_r = recip_third_yyy_r + 3 * kY * recip_hess_yy_i - 3 * kY * kY * dy_real - kY * kY * kY * val_imag;
    const ST cart_third_yyy_i = recip_third_yyy_i - 3 * kY * recip_hess_yy_r - 3 * kY * kY * dy_imag + kY * kY * kY * val_real;
    const ST cart_third_yyz_r =
        recip_third_yyz_r + (kZ * recip_hess_yy_i + 2 * kY * recip_hess_yz_i) - (kY * kY * dz_real + 2 * kY * kZ * dy_real) - kY * kY * kZ * val_imag;
    const ST cart_third_yyz_i =
        recip_third_yyz_i - (kZ * recip_hess_yy_r + 2 * kY * recip_hess_yz_r) - (kY * kY * dz_imag + 2 * kY * kZ * dy_imag) + kY * kY * kZ * val_real;
    const ST cart_third_yzz_r =
        recip_third_yzz_r + (2 * kZ * recip_hess_yz_i + kY * recip_hess_zz_i) - (2 * kY * kZ * dz_real + kZ * kZ * dy_real) - kY * kZ * kZ * val_imag;
    const ST cart_third_yzz_i =
        recip_third_yzz_i - (2 * kZ * recip_hess_yz_r + kY * recip_hess_zz_r) - (2 * kY * kZ * dz_imag + kZ * kZ * dy_imag) + kY * kZ * kZ * val_real;
    const ST cart_third_zzz_r = recip_third_zzz_r + 3 * kZ * recip_hess_zz_i - 3 * kZ * kZ * dz_real - kZ * kZ * kZ * val_imag;
    const ST cart_third_zzz_i = recip_third_zzz_i - 3 * kZ * recip_hess_zz_r - 3 * kZ * kZ * dz_imag + kZ * kZ * kZ * val_real;

    if (jr < wanted_orbital_count)
    {
      third_derivs[jr][0][0] = c * cart_third_xxx_r - s * cart_third_xxx_i;
      third_derivs[jr][0][1] = c * cart_third_xxy_r - s * cart_third_xxy_i;
      third_derivs[jr][0][2] = c * cart_third_xxz_r - s * cart_third_xxz_i;
      third_derivs[jr][0][3] = c * cart_third_xxy_r - s * cart_third_xxy_i;
      third_derivs[jr][0][4] = c * cart_third_xyy_r - s * cart_third_xyy_i;
      third_derivs[jr][0][5] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[jr][0][6] = c * cart_third_xxz_r - s * cart_third_xxz_i;
      third_derivs[jr][0][7] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[jr][0][8] = c * cart_third_xzz_r - s * cart_third_xzz_i;

      third_derivs[jr][1][0] = c * cart_third_xxy_r - s * cart_third_xxy_i;
      third_derivs[jr][1][1] = c * cart_third_xyy_r - s * cart_third_xyy_i;
      third_derivs[jr][1][2] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[jr][1][3] = c * cart_third_xyy_r - s * cart_third_xyy_i;
      third_derivs[jr][1][4] = c * cart_third_yyy_r - s * cart_third_yyy_i;
      third_derivs[jr][1][5] = c * cart_third_yyz_r - s * cart_third_yyz_i;
      third_derivs[jr][1][6] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[jr][1][7] = c * cart_third_yyz_r - s * cart_third_yyz_i;
      third_derivs[jr][1][8] = c * cart_third_yzz_r - s * cart_third_yzz_i;

      third_derivs[jr][2][0] = c * cart_third_xxz_r - s * cart_third_xxz_i;
      third_derivs[jr][2][1] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[jr][2][2] = c * cart_third_xzz_r - s * cart_third_xzz_i;
      third_derivs[jr][2][3] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[jr][2][4] = c * cart_third_yyz_r - s * cart_third_yyz_i;
      third_derivs[jr][2][5] = c * cart_third_yzz_r - s * cart_third_yzz_i;
      third_derivs[jr][2][6] = c * cart_third_xzz_r - s * cart_third_xzz_i;
      third_derivs[jr][2][7] = c * cart_third_yzz_r - s * cart_third_yzz_i;
      third_derivs[jr][2][8] = c * cart_third_zzz_r - s * cart_third_zzz_i;
    }

    if (ji < wanted_orbital_count)
    {
      third_derivs[ji][0][0] = c * cart_third_xxx_i + s * cart_third_xxx_r;
      third_derivs[ji][0][1] = c * cart_third_xxy_i + s * cart_third_xxy_r;
      third_derivs[ji][0][2] = c * cart_third_xxz_i + s * cart_third_xxz_r;
      third_derivs[ji][0][3] = c * cart_third_xxy_i + s * cart_third_xxy_r;
      third_derivs[ji][0][4] = c * cart_third_xyy_i + s * cart_third_xyy_r;
      third_derivs[ji][0][5] = c * cart_third_xyz_i + s * cart_third_xyz_r;
      third_derivs[ji][0][6] = c * cart_third_xxz_i + s * cart_third_xxz_r;
      third_derivs[ji][0][7] = c * cart_third_xyz_i + s * cart_third_xyz_r;
      third_derivs[ji][0][8] = c * cart_third_xzz_i + s * cart_third_xzz_r;

      third_derivs[ji][1][0] = c * cart_third_xxy_i + s * cart_third_xxy_r;
      third_derivs[ji][1][1] = c * cart_third_xyy_i + s * cart_third_xyy_r;
      third_derivs[ji][1][2] = c * cart_third_xyz_i + s * cart_third_xyz_r;
      third_derivs[ji][1][3] = c * cart_third_xyy_i + s * cart_third_xyy_r;
      third_derivs[ji][1][4] = c * cart_third_yyy_i + s * cart_third_yyy_r;
      third_derivs[ji][1][5] = c * cart_third_yyz_i + s * cart_third_yyz_r;
      third_derivs[ji][1][6] = c * cart_third_xyz_i + s * cart_third_xyz_r;
      third_derivs[ji][1][7] = c * cart_third_yyz_i + s * cart_third_yyz_r;
      third_derivs[ji][1][8] = c * cart_third_yzz_i + s * cart_third_yzz_r;

      third_derivs[ji][2][0] = c * cart_third_xxz_i + s * cart_third_xxz_r;
      third_derivs[ji][2][1] = c * cart_third_xyz_i + s * cart_third_xyz_r;
      third_derivs[ji][2][2] = c * cart_third_xzz_i + s * cart_third_xzz_r;
      third_derivs[ji][2][3] = c * cart_third_xyz_i + s * cart_third_xyz_r;
      third_derivs[ji][2][4] = c * cart_third_yyz_i + s * cart_third_yyz_r;
      third_derivs[ji][2][5] = c * cart_third_yzz_i + s * cart_third_yzz_r;
      third_derivs[ji][2][6] = c * cart_third_xzz_i + s * cart_third_xzz_r;
      third_derivs[ji][2][7] = c * cart_third_yzz_i + s * cart_third_yzz_r;
      third_derivs[ji][2][8] = c * cart_third_zzz_i + s * cart_third_zzz_r;
    }
  }
#pragma omp simd
  for (size_t j = std::max(complexBandCount, first); j < last; j++)
  {
    int jr = j << 1;
    int ji = jr + 1;

    const ST kX    = k0[j];
    const ST kY    = k1[j];
    const ST kZ    = k2[j];
    const ST val_real = myV[jr];
    const ST val_imag = myV[ji];

    ST s, c;
    device_math::sincos(-(x * kX + y * kY + z * kZ), &s, &c);

    const ST dx_real = g00 * g0[jr] + g01 * g1[jr] + g02 * g2[jr];
    const ST dy_real = g10 * g0[jr] + g11 * g1[jr] + g12 * g2[jr];
    const ST dz_real = g20 * g0[jr] + g21 * g1[jr] + g22 * g2[jr];

    const ST dx_imag = g00 * g0[ji] + g01 * g1[ji] + g02 * g2[ji];
    const ST dy_imag = g10 * g0[ji] + g11 * g1[ji] + g12 * g2[ji];
    const ST dz_imag = g20 * g0[ji] + g21 * g1[ji] + g22 * g2[ji];

    const ST gx_real = dx_real + val_imag * kX;
    const ST gy_real = dy_real + val_imag * kY;
    const ST gz_real = dz_real + val_imag * kZ;
    const ST gx_imag = dx_imag - val_real * kX;
    const ST gy_imag = dy_imag - val_real * kY;
    const ST gz_imag = dz_imag - val_real * kZ;

    if (const size_t psiOutIndex = complexBandCount + j; psiOutIndex < wanted_orbital_count)
    {
      psi[psiOutIndex]     = c * val_real - s * val_imag;
      grad_psi[psiOutIndex][0] = c * gx_real - s * gx_imag;
      grad_psi[psiOutIndex][1] = c * gy_real - s * gy_imag;
      grad_psi[psiOutIndex][2] = c * gz_real - s * gz_imag;

      const ST recip_hess_xx_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g00, g01, g02);
      const ST recip_hess_xy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g10, g11, g12);
      const ST recip_hess_xz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g00, g01, g02, g20, g21, g22);
      const ST recip_hess_yy_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g10, g11, g12);
      const ST recip_hess_yz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g10, g11, g12, g20, g21, g22);
      const ST recip_hess_zz_r = bilinear_form(h00[jr], h01[jr], h02[jr], h11[jr], h12[jr], h22[jr], g20, g21, g22, g20, g21, g22);

      const ST recip_hess_xx_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g00, g01, g02);
      const ST recip_hess_xy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g10, g11, g12);
      const ST recip_hess_xz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g00, g01, g02, g20, g21, g22);
      const ST recip_hess_yy_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g10, g11, g12);
      const ST recip_hess_yz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g10, g11, g12, g20, g21, g22);
      const ST recip_hess_zz_i = bilinear_form(h00[ji], h01[ji], h02[ji], h11[ji], h12[ji], h22[ji], g20, g21, g22, g20, g21, g22);

      const ST cart_hess_xx_r = recip_hess_xx_r + 2 * kX * dx_imag - kX * kX * val_real;
      const ST cart_hess_xy_r = recip_hess_xy_r + (kX * dy_imag + kY * dx_imag) - kX * kY * val_real;
      const ST cart_hess_xz_r = recip_hess_xz_r + (kX * dz_imag + kZ * dx_imag) - kX * kZ * val_real;
      const ST cart_hess_yy_r = recip_hess_yy_r + 2 * kY * dy_imag - kY * kY * val_real;
      const ST cart_hess_yz_r = recip_hess_yz_r + (kY * dz_imag + kZ * dy_imag) - kY * kZ * val_real;
      const ST cart_hess_zz_r = recip_hess_zz_r + 2 * kZ * dz_imag - kZ * kZ * val_real;

      const ST cart_hess_xx_i = recip_hess_xx_i - 2 * kX * dx_real - kX * kX * val_imag;
      const ST cart_hess_xy_i = recip_hess_xy_i - (kX * dy_real + kY * dx_real) - kX * kY * val_imag;
      const ST cart_hess_xz_i = recip_hess_xz_i - (kX * dz_real + kZ * dx_real) - kX * kZ * val_imag;
      const ST cart_hess_yy_i = recip_hess_yy_i - 2 * kY * dy_real - kY * kY * val_imag;
      const ST cart_hess_yz_i = recip_hess_yz_i - (kZ * dy_real + kY * dz_real) - kZ * kY * val_imag;
      const ST cart_hess_zz_i = recip_hess_zz_i - 2 * kZ * dz_real - kZ * kZ * val_imag;

      hessians_out[psiOutIndex][0] = c * cart_hess_xx_r - s * cart_hess_xx_i;
      hessians_out[psiOutIndex][1] = c * cart_hess_xy_r - s * cart_hess_xy_i;
      hessians_out[psiOutIndex][2] = c * cart_hess_xz_r - s * cart_hess_xz_i;
      hessians_out[psiOutIndex][3] = c * cart_hess_xy_r - s * cart_hess_xy_i;
      hessians_out[psiOutIndex][4] = c * cart_hess_yy_r - s * cart_hess_yy_i;
      hessians_out[psiOutIndex][5] = c * cart_hess_yz_r - s * cart_hess_yz_i;
      hessians_out[psiOutIndex][6] = c * cart_hess_xz_r - s * cart_hess_xz_i;
      hessians_out[psiOutIndex][7] = c * cart_hess_yz_r - s * cart_hess_yz_i;
      hessians_out[psiOutIndex][8] = c * cart_hess_zz_r - s * cart_hess_zz_i;


      const ST recip_third_xxx_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g00, g01, g02, g00, g01, g02);
      const ST recip_third_xxy_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g00, g01, g02, g10, g11, g12);
      const ST recip_third_xxz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g00, g01, g02, g20, g21, g22);
      const ST recip_third_xyy_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g10, g11, g12, g10, g11, g12);
      const ST recip_third_xyz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g10, g11, g12, g20, g21, g22);
      const ST recip_third_xzz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g00, g01, g02, g20, g21, g22, g20, g21, g22);
      const ST recip_third_yyy_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g10, g11, g12, g10, g11, g12, g10, g11, g12);
      const ST recip_third_yyz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g10, g11, g12, g10, g11, g12, g20, g21, g22);
      const ST recip_third_yzz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g10, g11, g12, g20, g21, g22, g20, g21, g22);
      const ST recip_third_zzz_r = contract_third(gradhess000[jr], gradhess001[jr], gradhess002[jr], gradhess011[jr], gradhess012[jr], gradhess022[jr], gradhess111[jr],
                                      gradhess112[jr], gradhess122[jr], gradhess222[jr], g20, g21, g22, g20, g21, g22, g20, g21, g22);

      const ST recip_third_xxx_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g00, g01, g02, g00, g01, g02);
      const ST recip_third_xxy_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g00, g01, g02, g10, g11, g12);
      const ST recip_third_xxz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g00, g01, g02, g20, g21, g22);
      const ST recip_third_xyy_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g10, g11, g12, g10, g11, g12);
      const ST recip_third_xyz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g10, g11, g12, g20, g21, g22);
      const ST recip_third_xzz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g00, g01, g02, g20, g21, g22, g20, g21, g22);
      const ST recip_third_yyy_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g10, g11, g12, g10, g11, g12, g10, g11, g12);
      const ST recip_third_yyz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g10, g11, g12, g10, g11, g12, g20, g21, g22);
      const ST recip_third_yzz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g10, g11, g12, g20, g21, g22, g20, g21, g22);
      const ST recip_third_zzz_i = contract_third(gradhess000[ji], gradhess001[ji], gradhess002[ji], gradhess011[ji], gradhess012[ji], gradhess022[ji], gradhess111[ji],
                                      gradhess112[ji], gradhess122[ji], gradhess222[ji], g20, g21, g22, g20, g21, g22, g20, g21, g22);

      const ST cart_third_xxx_r = recip_third_xxx_r + 3 * kX * recip_hess_xx_i - 3 * kX * kX * dx_real - kX * kX * kX * val_imag;
      const ST cart_third_xxx_i = recip_third_xxx_i - 3 * kX * recip_hess_xx_r - 3 * kX * kX * dx_imag + kX * kX * kX * val_real;
      const ST cart_third_xxy_r =
          recip_third_xxy_r + (kY * recip_hess_xx_i + 2 * kX * recip_hess_xy_i) - (kX * kX * dy_real + 2 * kX * kY * dx_real) - kX * kX * kY * val_imag;
      const ST cart_third_xxy_i =
          recip_third_xxy_i - (kY * recip_hess_xx_r + 2 * kX * recip_hess_xy_r) - (kX * kX * dy_imag + 2 * kX * kY * dx_imag) + kX * kX * kY * val_real;
      const ST cart_third_xxz_r =
          recip_third_xxz_r + (kZ * recip_hess_xx_i + 2 * kX * recip_hess_xz_i) - (kX * kX * dz_real + 2 * kX * kZ * dx_real) - kX * kX * kZ * val_imag;
      const ST cart_third_xxz_i =
          recip_third_xxz_i - (kZ * recip_hess_xx_r + 2 * kX * recip_hess_xz_r) - (kX * kX * dz_imag + 2 * kX * kZ * dx_imag) + kX * kX * kZ * val_real;
      const ST cart_third_xyy_r =
          recip_third_xyy_r + (2 * kY * recip_hess_xy_i + kX * recip_hess_yy_i) - (2 * kX * kY * dy_real + kY * kY * dx_real) - kX * kY * kY * val_imag;
      const ST cart_third_xyy_i =
          recip_third_xyy_i - (2 * kY * recip_hess_xy_r + kX * recip_hess_yy_r) - (2 * kX * kY * dy_imag + kY * kY * dx_imag) + kX * kY * kY * val_real;
      const ST cart_third_xyz_r = recip_third_xyz_r + (kX * recip_hess_yz_i + kY * recip_hess_xz_i + kZ * recip_hess_xy_i) -
          (kX * kY * dz_real + kY * kZ * dx_real + kZ * kX * dy_real) - kX * kY * kZ * val_imag;
      const ST cart_third_xyz_i = recip_third_xyz_i - (kX * recip_hess_yz_r + kY * recip_hess_xz_r + kZ * recip_hess_xy_r) -
          (kX * kY * dz_imag + kY * kZ * dx_imag + kZ * kX * dy_imag) + kX * kY * kZ * val_real;
      const ST cart_third_xzz_r =
          recip_third_xzz_r + (2 * kZ * recip_hess_xz_i + kX * recip_hess_zz_i) - (2 * kX * kZ * dz_real + kZ * kZ * dx_real) - kX * kZ * kZ * val_imag;
      const ST cart_third_xzz_i =
          recip_third_xzz_i - (2 * kZ * recip_hess_xz_r + kX * recip_hess_zz_r) - (2 * kX * kZ * dz_imag + kZ * kZ * dx_imag) + kX * kZ * kZ * val_real;
      const ST cart_third_yyy_r = recip_third_yyy_r + 3 * kY * recip_hess_yy_i - 3 * kY * kY * dy_real - kY * kY * kY * val_imag;
      const ST cart_third_yyy_i = recip_third_yyy_i - 3 * kY * recip_hess_yy_r - 3 * kY * kY * dy_imag + kY * kY * kY * val_real;
      const ST cart_third_yyz_r =
          recip_third_yyz_r + (kZ * recip_hess_yy_i + 2 * kY * recip_hess_yz_i) - (kY * kY * dz_real + 2 * kY * kZ * dy_real) - kY * kY * kZ * val_imag;
      const ST cart_third_yyz_i =
          recip_third_yyz_i - (kZ * recip_hess_yy_r + 2 * kY * recip_hess_yz_r) - (kY * kY * dz_imag + 2 * kY * kZ * dy_imag) + kY * kY * kZ * val_real;
      const ST cart_third_yzz_r =
          recip_third_yzz_r + (2 * kZ * recip_hess_yz_i + kY * recip_hess_zz_i) - (2 * kY * kZ * dz_real + kZ * kZ * dy_real) - kY * kZ * kZ * val_imag;
      const ST cart_third_yzz_i =
          recip_third_yzz_i - (2 * kZ * recip_hess_yz_r + kY * recip_hess_zz_r) - (2 * kY * kZ * dz_imag + kZ * kZ * dy_imag) + kY * kZ * kZ * val_real;
      const ST cart_third_zzz_r = recip_third_zzz_r + 3 * kZ * recip_hess_zz_i - 3 * kZ * kZ * dz_real - kZ * kZ * kZ * val_imag;
      const ST cart_third_zzz_i = recip_third_zzz_i - 3 * kZ * recip_hess_zz_r - 3 * kZ * kZ * dz_imag + kZ * kZ * kZ * val_real;
      third_derivs[psiOutIndex][0][0] = c * cart_third_xxx_r - s * cart_third_xxx_i;
      third_derivs[psiOutIndex][0][1] = c * cart_third_xxy_r - s * cart_third_xxy_i;
      third_derivs[psiOutIndex][0][2] = c * cart_third_xxz_r - s * cart_third_xxz_i;
      third_derivs[psiOutIndex][0][3] = c * cart_third_xxy_r - s * cart_third_xxy_i;
      third_derivs[psiOutIndex][0][4] = c * cart_third_xyy_r - s * cart_third_xyy_i;
      third_derivs[psiOutIndex][0][5] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[psiOutIndex][0][6] = c * cart_third_xxz_r - s * cart_third_xxz_i;
      third_derivs[psiOutIndex][0][7] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[psiOutIndex][0][8] = c * cart_third_xzz_r - s * cart_third_xzz_i;

      third_derivs[psiOutIndex][1][0] = c * cart_third_xxy_r - s * cart_third_xxy_i;
      third_derivs[psiOutIndex][1][1] = c * cart_third_xyy_r - s * cart_third_xyy_i;
      third_derivs[psiOutIndex][1][2] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[psiOutIndex][1][3] = c * cart_third_xyy_r - s * cart_third_xyy_i;
      third_derivs[psiOutIndex][1][4] = c * cart_third_yyy_r - s * cart_third_yyy_i;
      third_derivs[psiOutIndex][1][5] = c * cart_third_yyz_r - s * cart_third_yyz_i;
      third_derivs[psiOutIndex][1][6] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[psiOutIndex][1][7] = c * cart_third_yyz_r - s * cart_third_yyz_i;
      third_derivs[psiOutIndex][1][8] = c * cart_third_yzz_r - s * cart_third_yzz_i;

      third_derivs[psiOutIndex][2][0] = c * cart_third_xxz_r - s * cart_third_xxz_i;
      third_derivs[psiOutIndex][2][1] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[psiOutIndex][2][2] = c * cart_third_xzz_r - s * cart_third_xzz_i;
      third_derivs[psiOutIndex][2][3] = c * cart_third_xyz_r - s * cart_third_xyz_i;
      third_derivs[psiOutIndex][2][4] = c * cart_third_yyz_r - s * cart_third_yyz_i;
      third_derivs[psiOutIndex][2][5] = c * cart_third_yzz_r - s * cart_third_yzz_i;
      third_derivs[psiOutIndex][2][6] = c * cart_third_xzz_r - s * cart_third_xzz_i;
      third_derivs[psiOutIndex][2][7] = c * cart_third_yzz_r - s * cart_third_yzz_i;
      third_derivs[psiOutIndex][2][8] = c * cart_third_zzz_r - s * cart_third_zzz_i;
    }
  }
}

template class SplineComplexToReal<float>;
template class SplineComplexToReal<double>;

}
