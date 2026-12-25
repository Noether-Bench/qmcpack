

#include "SplineCoefficientReader.h"
#include "OrbitalFftSpline.hpp"
#include "MiscTools/SplitEvenly.h"
#include <StopWatch.h>
#if defined(MC_COMPLEX)
#include "SplineComplexComplex.h"
#else
#include "SplineRealToReal.h"
#include "SplineComplexToReal.h"
#endif
#include "Transport/CollectiveOps.h"
#include "spline_kernels/SplineTableIO.h"
#include "spline_kernels/SplineBlock.hpp"
#include "spline_kernels/MultiUsplineSetter.hpp"
#include "spline_kernels/MultiUsplineOffloadMapper.hpp"


namespace simlib
{
template<typename ST>
SplineCoefficientReader<ST>::SplineCoefficientReader(UsplineSetBuilder* e, bool use_complex_tables)
    : SplineCoefReader(e, use_complex_tables)
{}

template<typename ST>
std::unique_ptr<ORBITALSet> SplineCoefficientReader<ST>::build_orbital_set(const std::string& buffer_label,
                                                               int spin_component,
                                                               const SplineMemLayout& mem_layout,
                                                               const OrbitalRecordGroup& band_bundle)
{
  if (offload_enabled)
    run_summary() << "    Running OmpSupport offload code path." << std::endl;
  else
    run_summary() << "    Running on CPU." << std::endl;

  auto [spread_ranks, host_group_size, device_group_size] = mem_layout;

  if (offload_enabled)
  {
    if (spread_ranks > 1)
      run_warning() << "CCL is not enabled; GPU memory will replicate all " << spread_ranks
                    << " host-distributed spline blocks on each rank." << std::endl;
    if (device_group_size > 1)
      run_warning() << "CCL is not enabled; sharing device memory of spline control values across ranks "
                       "is not supported. Overriding device_group_size to 1."
                    << std::endl;
    device_group_size = 1;
  }

  auto host_distributed_comm_ptr =
      std::make_unique<MpiContext>(mpiContext.splitIntoGroups(mpiContext.size() / (spread_ranks * host_group_size)));

  run_log() << "  Using " << (use_complex_tables_ ? "complex" : "real") << " uspline table." << std::endl;
  if (spread_ranks > 1)
    run_log() << "  Distributed across " << spread_ranks << " MPI ranks." << std::endl;
  if (host_group_size > 1)
    run_log() << "  Host memory shared across " << host_group_size << " MPI ranks." << std::endl;
  if (offload_enabled && device_group_size > 1)
    run_log() << "  Device memory shared across " << device_group_size << " MPI ranks." << std::endl;

  const FixedVector<int, 3> half_shift = use_complex_tables_
      ? FixedVector<int, 3>(0, 0, 0)
      : computeGridShift(parent_builder->TargetParticle.cellLattice().periodic_dims, parent_builder->unit_cell_kpoints,
                     band_bundle.myRecords[0].KpointIndex);

  UniformAxis axis_grid[3];
  typename spline_storage_traits<ST, 3>::BoundaryKind axis_bc[3];
  configure_grid(parent_builder->GridExtent, half_shift, axis_grid, axis_bc);

  const int N              = band_bundle.getRecordCount();
  const size_t aligned_spline_count = paddedElemCount<ST>(use_complex_tables_ ? N * 2 : N);
  std::unique_ptr<SplineBlockBase<ST>> grid_store_ptr;
  std::unique_ptr<MultiUsplineOffloadMapperBase<ST>> device_mirror;
    grid_store_ptr = std::make_unique<SplineBlock<ST>>(axis_grid, axis_bc, aligned_spline_count);

  auto& grid_store(*grid_store_ptr);
  run_log() << "MEMORY " << grid_store.footprintBytes() / (1 << 20) << " MB allocated "
            << "for the control values in 3D spline orbital representation" << std::endl;

  if (offload_enabled && !device_mirror)
    device_mirror = std::make_unique<MultiUsplineOffloadMapper<ST>>(*grid_store_ptr);

  std::unique_ptr<SplineOrbitalSet> cubicspline;
#if defined(MC_COMPLEX)
  cubicspline = std::make_unique<SplineComplexComplex<ST>>(buffer_label, band_bundle.getGroupOrbitalTotal(), parent_builder->BaseCell,
                                            std::move(grid_store_ptr), std::move(device_mirror));
#else
  if (use_complex_tables_)
    cubicspline = std::make_unique<SplineComplexToReal<ST>>(buffer_label, band_bundle.getGroupOrbitalTotal(), parent_builder->BaseCell,
                                              std::move(grid_store_ptr), std::move(device_mirror));
  else
    cubicspline = std::make_unique<SplineRealToReal<ST>>(buffer_label, band_bundle.getGroupOrbitalTotal(), parent_builder->BaseCell,
                                              std::move(grid_store_ptr), std::move(device_mirror));
#endif

  run_log() << "  HandlerName = " << cubicspline->classIdentifier() << std::endl;

  cubicspline->reserveBandStorage(N);

  cubicspline->GridShift = half_shift;

  if (use_complex_tables_)
  {
    validate_twists(*cubicspline, band_bundle);
  }

  bool dump_file_found = probeDumpFile(band_bundle, cubicspline->getTypeTag(), sizeof(ST));
  if (dump_file_found && mpiContext.rank() == 0)
  {
    StopWatch now;
    h5io_store h5f;
    const auto grid_file = getCoefDumpName(band_bundle);
    h5f.open(grid_file, H5F_ACC_RDONLY);
    dump_file_found = SplineTableIO<ST>::read(grid_store, h5f);
    if (dump_file_found)
      run_log() << "  Successfully restored 3D B-spline control values from " << grid_file << ". The reading time is "
                << now.elapsed() << " sec." << std::endl;
  }

  MpiContext host_local_comm(mpiContext.splitIntoGroups(mpiContext.size() / host_group_size));
  auto& inter_group_comm = host_local_comm.getCrossGroupComm();
  MpiContext distributed_comm(inter_group_comm.splitIntoGroups(inter_group_comm.size() / spread_ranks));

  if (!dump_file_found)
  {
    if (host_local_comm.isGroupHead())
    {
      grid_store.zero_denormals(distributed_comm.rank());
      StopWatch now;
      initialize_spline_collective_read(spin_component, band_bundle, half_shift, cubicspline->BandSourceIndex, grid_store, distributed_comm);
      run_log() << "  SplineCoefficientReader initialize_spline_pio " << now.elapsed() << " sec" << std::endl;
    }

    if (persistSplineCoefs && mpiContext.rank() == 0)
    {
      StopWatch now;
      const std::string grid_file(getCoefDumpName(band_bundle));
      h5io_store h5f;
      h5f.create(grid_file);
      std::string impl_class_name = cubicspline->classIdentifier();
      h5f.write(impl_class_name, "impl_type_name");
      int elemBytes = sizeof(ST);
      h5f.write(elemBytes, "sizeof");
      SplineTableIO<ST>::write(grid_store, h5f);
      h5f.close();
      run_log() << "  Stored spline control values in " << grid_file << " for potential reuse. The writing time is "
                << now.elapsed() << " sec." << std::endl;
    }
  }

  {
    mpiContext.syncRanks();
    StopWatch now;
    if (host_local_comm.isGroupHead())
      SplineTableIO<ST>::broadcastFromRoot(grid_store, distributed_comm.rank(), distributed_comm.getCrossGroupComm());
    mpiContext.syncRanks();
    run_log() << "  Time to broadcast the table = " << now.elapsed() << std::endl;
  }

  return cubicspline;
}

template<typename ST>
void SplineCoefficientReader<ST>::initialize_spline_collective_read(const int spin_component,
                                                       const OrbitalRecordGroup& band_bundle,
                                                       const FixedVector<int, 3>& half_shift,
                                                       const simd_vector<int>& orbital_of_band,
                                                       SplineBlockBase<ST>& grid_store,
                                                       MpiContext& distributed_comm) const
{
  const auto& block_starts = grid_store.getBlockStarts();
  const size_t block_rank       = distributed_comm.rank();
  auto& comm                = distributed_comm.getCrossGroupComm();
  const int orb_range_start = use_complex_tables_ ? block_starts[block_rank] / 2 : block_starts[block_rank];
  const int orb_range_end   = use_complex_tables_ ? block_starts[block_rank + 1] / 2 : block_starts[block_rank + 1];
  const int DistinctOrbitalTotal          = std::min(orb_range_end, band_bundle.getRecordCount()) - orb_range_start;
  const int CommRankTotal          = comm.size();
  const int band_group_count     = DistinctOrbitalTotal > 0 ? std::min(DistinctOrbitalTotal, CommRankTotal) : 1;

  MpiContext band_subcomm(comm.splitIntoGroups(band_group_count));
  std::vector<int> band_bounds(band_group_count + 1, 0);
  SplitEvenlyLow(DistinctOrbitalTotal, band_group_count, band_bounds);
  const int orb_lo = orb_range_start + band_bounds[band_subcomm.getGroupIndex()];
  const int orb_hi  = orb_range_start + band_bounds[band_subcomm.getGroupIndex() + 1];

  run_log() << "Start transforming plane waves to 3D B-Splines." << std::endl;
  OrbitalFftSpline band_transform(parent_builder->GridExtent, half_shift, use_complex_tables_);
  Vector<std::complex<double>> cG(parent_builder->GVectorList[0].size());
  const std::vector<OrbitalRecord>& active_bands = band_bundle.myRecords;
  if (band_subcomm.isGroupHead())
  {
    auto& group_head_comm = band_subcomm.getCrossGroupComm();
    h5io_store h5f;
    h5f.open(parent_builder->OrbitalFilePath, H5F_ACC_RDONLY);
    {
      const size_t grids_per_orbital = use_complex_tables_ ? 2 : 1;
      MultiUsplineSetter<ST> spline_setter(grid_store, (orb_hi - orb_lo) * grids_per_orbital);
      for (int orbital_index = orb_lo; orbital_index < orb_hi; orbital_index++)
      {
        const auto& active_band = active_bands[orbital_of_band[orbital_index]];
        const int ti         = active_band.KpointIndex;
        fetchOrbitalCoefficients(coef_dataset_path(ti, spin_component, active_band.OrbitalNumber), h5f, cG);
        band_transform.fft_spline(cG, parent_builder->GVectorList[0], parent_builder->unit_cell_kpoints[ti], rotate);
        if (use_complex_tables_)
        {
          spline_setter.storeOrbitalGrid(band_transform.fetch_grid_re(), orbital_index * 2);
          spline_setter.storeOrbitalGrid(band_transform.fetch_grid_im(), orbital_index * 2 + 1);
        }
        else
          spline_setter.storeOrbitalGrid(band_transform.fetch_grid_re(), orbital_index);
      }
    }

    {
      group_head_comm.syncRanks();
      StopWatch now;
      if (use_complex_tables_)
      {
        std::vector<int> offset(band_bounds.size());
        for (int i = 0; i < offset.size(); i++)
          offset[i] = band_bounds[i] * 2;
        SplineTableIO<ST>::collectVarToRoot(grid_store, block_rank, offset, group_head_comm);
      }
      else
        SplineTableIO<ST>::collectVarToRoot(grid_store, block_rank, band_bounds, group_head_comm);
      run_log() << "  Time to gather the table = " << now.elapsed() << std::endl;
    }
  }
}

template class SplineCoefficientReader<float>;
template class SplineCoefficientReader<double>;
}
