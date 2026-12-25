


#include "BlendRepSetLoader.h"
#include "MathKernels/Angular/SphereRule.h"
#include "MathKernels/Angular/SphericalJl.h"
#include "CoreData/AttributeCollection.h"
#include "CPU/math.hpp"
#include "Threading/OmpSupport.h"
#include <StopWatch.h>
#if defined(MC_COMPLEX)
#include "SplineComplexComplex.h"
#else
#include "SplineRealToReal.h"
#include "BlendRepReal.h"
#include "SplineComplexToReal.h"
#endif
#include "BlendRepCplx.h"
#include "OrbitalFftSpline.hpp"
#include "spline_kernels/SplineTableIO.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "spline_kernels/SplineBlock.hpp"
#include "spline_kernels/MultiUsplineSetter.hpp"
#include "MiscTools/SplitEvenly.h"

namespace simlib
{
template<typename ST, typename LT>
struct PlaneWaveBlock
{
  using PointVec   = FixedVector<ST, 3>;
  using ValueType = std::complex<ST>;

  const LT& PeriodicCell;
  std::vector<PointVec> gcart_list;
  std::vector<ST> grad_magnitude;
  const size_t gvec_block_size;

  PlaneWaveBlock(const std::vector<FixedVector<int, 3>>& gvec_input,
           const LT& unit_cell_in,
           const FixedVector<int, 3>& GridShift,
           size_t first,
           size_t last)
      : PeriodicCell(unit_cell_in), gvec_block_size(last - first)
  {
    gcart_list.resize(gvec_block_size);
    grad_magnitude.resize(gvec_block_size);
#pragma omp parallel for
    for (size_t ig = 0; ig < gvec_block_size; ig++)
    {
      FixedVector<ST, 3> shifted_gvec;
      shifted_gvec     = gvec_input[ig + first] + GridShift * 0.5;
      gcart_list[ig] = PeriodicCell.frac_k_to_cart(shifted_gvec);
      grad_magnitude[ig]       = std::sqrt(dot(gcart_list[ig], gcart_list[ig]));
    }
  }

  template<typename HARMONIC_ENGINE, typename VVT>
  void calc_harmonics_G(const size_t ig, HARMONIC_ENGINE& Ylm, VVT& HarmonicsG) const
  {
    PointVec UnitGvec(0.0, 0.0, 1.0);
    if (grad_magnitude[ig] > 0)
      UnitGvec = gcart_list[ig] / grad_magnitude[ig];
    Ylm.sumPairValues(UnitGvec[0], UnitGvec[1], UnitGvec[2], HarmonicsG.data());
  }

  template<typename VVT>
  inline void calc_bessel_G(const int max_l, ST& r, const size_t ig, VVT& bessel_lm) const
  {
    fill_spherical_jl_cpu(max_l, grad_magnitude[ig] * r, bessel_lm.data());
    for (size_t l = max_l; l > 0; l--)
      for (size_t lm = l * l; lm < (l + 1) * (l + 1); lm++)
        bessel_lm[lm] = bessel_lm[l];
  }

  template<typename PT, typename VT>
  inline void calc_site_phase(const PT& PosSoa, const size_t ig, VT& site_phase_real, VT& site_phase_imag) const
  {
    const ST* restrict px = PosSoa.data(0);
    const ST* restrict py = PosSoa.data(1);
    const ST* restrict pz = PosSoa.data(2);
    ST* restrict v_r      = site_phase_real.data();
    ST* restrict v_i      = site_phase_imag.data();
    const ST& gcart_x        = gcart_list[ig][0];
    const ST& gcart_y        = gcart_list[ig][1];
    const ST& gcart_z        = gcart_list[ig][2];

#pragma omp simd aligned(px, py, pz, v_r, v_i : MC_SIMD_ALIGNMENT)
    for (size_t iat = 0; iat < PosSoa.size(); iat++)
      simlib::sincos(px[iat] * gcart_x + py[iat] * gcart_y + pz[iat] * gcart_z, v_i + iat, v_r + iat);
  }

  double compute_kinetic_energy(const Vector<std::complex<double>>& cG)
  {
    assert(cG.size() == gvec_block_size);
    double KE = 0;
    for (size_t ig = 0; ig < gvec_block_size; ig++)
      KE += dot(gcart_list[ig], gcart_list[ig]) * (cG[ig].real() * cG[ig].real() + cG[ig].imag() * cG[ig].imag());
    return KE / 2.0;
  }

  template<typename PT>
  ValueType orbital_at_position(const Vector<std::complex<double>>& cG, const PT& pos)
  {
    assert(cG.size() == gvec_block_size);
    std::complex<ST> val(0.0, 0.0);
    for (size_t ig = 0; ig < gvec_block_size; ig++)
    {
      ST s, c;
      simlib::sincos(dot(gcart_list[ig], pos), &s, &c);
      ValueType pw0(c, s);
      val += cG[ig] * pw0;
    }
    return val;
  }

  template<typename PT>
  void orbital_at_position(const Vector<std::complex<double>>& cG, const PT& pos, ValueType& phi, ValueType& laplacian_val)
  {
    assert(cG.size() == gvec_block_size);
    laplacian_val = phi = 0.0;
    for (size_t ig = 0; ig < gvec_block_size; ig++)
    {
      ST s, c;
      simlib::sincos(dot(gcart_list[ig], pos), &s, &c);
      ValueType pw0(c, s);
      phi += cG[ig] * pw0;
      laplacian_val += cG[ig] * pw0 * (-dot(gcart_list[ig], gcart_list[ig]));
    }
  }
};

template<typename ST>
BlendRepSetLoader<ST>::BlendRepSetLoader(UsplineSetBuilder* e, bool use_complex_tables)
    : SplineCoefReader(e, use_complex_tables)
{}

template<typename ST>
std::unique_ptr<ORBITALSet> BlendRepSetLoader<ST>::build_orbital_set(const std::string& buffer_label,
                                                                  int spin_component,
                                                                  const SplineMemLayout& mem_layout,
                                                                  const OrbitalRecordGroup& band_bundle)
{
  if (offload_enabled)
    run_summary() << "    Hybrid representation doesn't support OmpSupport offload. Request ignored." << std::endl;

  if (use_complex_tables_)
    run_log() << "  Using complex uspline table" << std::endl;
  else
    run_log() << "  Using real uspline table" << std::endl;
  const FixedVector<int, 3> half_shift = use_complex_tables_
      ? FixedVector<int, 3>(0, 0, 0)
      : computeGridShift(parent_builder->TargetParticle.cellLattice().periodic_dims, parent_builder->unit_cell_kpoints,
                     band_bundle.myRecords[0].KpointIndex);

  UniformAxis axis_grid[3];
  typename spline_storage_traits<ST, 3>::BoundaryKind axis_bc[3];
  configure_grid(parent_builder->GridExtent, half_shift, axis_grid, axis_bc);

  const int N              = band_bundle.getRecordCount();
  const size_t aligned_spline_count = paddedElemCount<ST>(use_complex_tables_ ? N * 2 : N);
  auto grid_store_ptr   = std::make_unique<SplineBlock<ST>>(axis_grid, axis_bc, aligned_spline_count);

  auto& grid_store(*grid_store_ptr);
  run_log() << "MEMORY " << grid_store.footprintBytes() / (1 << 20) << " MB allocated "
            << "for the control values in 3D spline orbital representation" << std::endl;

  std::unique_ptr<SplineOrbitalSet> cubicspline;
  NullableRef<AtomOrbitalStore> atom_orbital_ref;
#if defined(MC_COMPLEX)
  auto ptr      = std::make_unique<BlendRepCplx<SplineComplexComplex<ST>>>(buffer_label, band_bundle.getGroupOrbitalTotal(), parent_builder->BaseCell,
                                                                 std::move(grid_store_ptr));
  atom_orbital_ref = makeNullableRef<AtomOrbitalStore>(ptr->getBlendBase());
  cubicspline       = std::move(ptr);
#else
  if (use_complex_tables_)
  {
    auto ptr      = std::make_unique<BlendRepCplx<SplineComplexToReal<ST>>>(buffer_label, band_bundle.getGroupOrbitalTotal(), parent_builder->BaseCell,
                                                                   std::move(grid_store_ptr));
    atom_orbital_ref = makeNullableRef<AtomOrbitalStore>(ptr->getBlendBase());
    cubicspline       = std::move(ptr);
  }
  else
  {
    auto ptr      = std::make_unique<BlendRepReal<SplineRealToReal<ST>>>(buffer_label, band_bundle.getGroupOrbitalTotal(), parent_builder->BaseCell,
                                                                   std::move(grid_store_ptr));
    atom_orbital_ref = makeNullableRef<AtomOrbitalStore>(ptr->getBlendBase());
    cubicspline       = std::move(ptr);
  }
#endif

  run_log() << "  HandlerName = " << cubicspline->classIdentifier() << std::endl;

  cubicspline->reserveBandStorage(N);

  cubicspline->GridShift = half_shift;
  if (use_complex_tables_)
  {
    validate_twists(*cubicspline, band_bundle);
  }

  AtomOrbitalStore& atom_orbital_set(atom_orbital_ref.value());
  init_atom_centers(atom_orbital_set);
  bool dump_file_found = probeDumpFile(band_bundle, cubicspline->getTypeTag(), sizeof(ST));
  atom_orbital_set.reserveBandStorage(aligned_spline_count);
  if (dump_file_found && mpiContext.rank() == 0)
  {
    StopWatch now;
    h5io_store h5f;
    const auto grid_file = getCoefDumpName(band_bundle);
    h5f.open(grid_file, H5F_ACC_RDONLY);
    dump_file_found = SplineTableIO<ST>::read(grid_store, h5f) && atom_orbital_set.load_center_splines(h5f);
    if (dump_file_found)
      run_log() << "  Successfully restored 3D B-spline control values from " << grid_file << ". The reading time is "
                << now.elapsed() << " sec." << std::endl;
  }

  if (!dump_file_found)
  {
    grid_store.zero_denormals();
    atom_orbital_set.zero_denormals();
    gather_bands_into_stores(spin_component, band_bundle, half_shift, cubicspline->BandSourceIndex, atom_orbital_set, grid_store);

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
      atom_orbital_set.save_center_splines(h5f);
      h5f.close();
      run_log() << "  Stored spline control values in " << grid_file << " for potential reuse. The writing time is "
                << now.elapsed() << " sec." << std::endl;
    }
  }

  {
    StopWatch now;
    SplineTableIO<ST>::broadcastFromRoot(grid_store, 0, mpiContext);
    atom_orbital_set.bcast_center_tables(mpiContext);
    run_log() << "  Time to broadcast the table = " << now.elapsed() << std::endl;
  }
  return cubicspline;
}

template<typename ST>
void BlendRepSetLoader<ST>::init_atom_centers(AtomOrbitalStore& cubicspline) const
{
  CoreAttributeSet a;
  std::string smooth_scheme_name("Consistent");
  std::string smooth_func_name("TANH_SHAPE");
  a.add(smooth_scheme_name, "smoothing_scheme");
  a.add(smooth_func_name, "smoothing_function");
  a.put(parent_builder->ConfigNode);
  if (smooth_scheme_name == "Consistent")
    cubicspline.blend_scheme = AtomOrbitalStore::blend_schemes::BLEND_MATCHED;
  else if (smooth_scheme_name == "SmoothAll")
    cubicspline.blend_scheme = AtomOrbitalStore::blend_schemes::BLEND_ALL;
  else if (smooth_scheme_name == "SmoothPartial")
    cubicspline.blend_scheme = AtomOrbitalStore::blend_schemes::BLEND_PARTIAL;
  else
    RUN_ABORT("init_atom_centers wrong smoothing_scheme name! Only allows Consistent, SmoothAll or "
              "SmoothPartial.");

  if (smooth_func_name == "TANH_SHAPE")
    cubicspline.blend_func_id = taper_shapes::TANH_SHAPE;
  else if (smooth_func_name == "coscos")
    cubicspline.blend_func_id = taper_shapes::NESTED_COS;
  else if (smooth_func_name == "linear")
    cubicspline.blend_func_id = taper_shapes::LINEAR_RAMP;
  else
    RUN_ABORT(
        "init_atom_centers wrong smoothing_function name! Only allows TANH_SHAPE, coscos or linear.");
  run_log() << "Hybrid orbital representation uses " << smooth_scheme_name << " smoothing scheme and " << smooth_func_name
            << " smoothing function." << std::endl;

  cubicspline.set_site_params(*(parent_builder->SourceParticle), parent_builder->TargetParticle, parent_builder->Tiled2Unit);
  auto& atom_list = cubicspline.CenterBlocks;
  auto& CenterInfoRef  = parent_builder->AtomCenterData;
  if (atom_list.size() == 0)
  {
    bool result_ok = true;
    std::ostringstream failure_report;
    run_log() << "Reading atomic center info for hybrid representation" << std::endl;
    for (int atom_index = 0; atom_index < CenterInfoRef.CenterCount; atom_index++)
    {
      const int my_species = CenterInfoRef.SpeciesIndex[atom_index];
      if (CenterInfoRef.min_spacing[atom_index] < 0)
      {
        failure_report << "Hybrid orbital representation needs parameter 'cutoff_distance' for atom " << atom_index
                  << std::endl;
        result_ok = false;
      }

      if (CenterInfoRef.smooth_start_radius[atom_index] < 0)
      {
        const double smooth_start_radius = std::max(CenterInfoRef.min_spacing[atom_index] - 0.3, 0.0);
        run_log() << "Hybrid orbital representation setting 'smooth_start_radius' to " << smooth_start_radius << " for group "
                  << my_species << " as atom " << atom_index << std::endl;
        for (int id = 0; id < CenterInfoRef.CenterCount; id++)
          if (my_species == CenterInfoRef.SpeciesIndex[id])
            CenterInfoRef.smooth_start_radius[id] = smooth_start_radius;
      }
      else if (CenterInfoRef.smooth_start_radius[atom_index] > CenterInfoRef.min_spacing[atom_index])
      {
        failure_report << "Hybrid orbital representation 'smooth_start_radius' must be smaller than 'spline_radius' for atom "
                  << atom_index << std::endl;
        result_ok = false;
      }

      if (CenterInfoRef.min_spacing[atom_index] > 0)
      {
        if (CenterInfoRef.max_l[atom_index] < 0)
        {
          failure_report << "Hybrid orbital representation needs parameter 'max_l' for atom " << atom_index << std::endl;
          result_ok = false;
        }

        if (CenterInfoRef.spline_radius[atom_index] < 0 && CenterInfoRef.spline_npoints[atom_index] < 0)
        {
          run_log() << "Parameters 'spline_radius' and 'spline_npoints' for group " << my_species << " as atom "
                    << atom_index << " are not specified." << std::endl;
          const double delta     = std::min(0.02, CenterInfoRef.min_spacing[atom_index] / 4.0);
          const int radial_point_count = std::ceil((CenterInfoRef.min_spacing[atom_index] + 1e-4) / delta) + 3;
          for (int id = 0; id < CenterInfoRef.CenterCount; id++)
            if (my_species == CenterInfoRef.SpeciesIndex[id])
            {
              CenterInfoRef.spline_npoints[id] = radial_point_count;
              CenterInfoRef.spline_radius[id]  = (radial_point_count - 1) * delta;
            }
          run_log() << "  Based on default grid point distance " << delta << std::endl;
          run_log() << "  Setting 'spline_npoints' to " << CenterInfoRef.spline_npoints[atom_index] << std::endl;
          run_log() << "  Setting 'spline_radius' to " << CenterInfoRef.spline_radius[atom_index] << std::endl;
        }
        else
        {
          if (CenterInfoRef.spline_radius[atom_index] < 0)
          {
            failure_report << "Hybrid orbital representation needs parameter 'spline_radius' for atom " << atom_index
                      << std::endl;
            result_ok = false;
          }

          if (CenterInfoRef.spline_npoints[atom_index] < 0)
          {
            failure_report << "Hybrid orbital representation needs parameter 'spline_npoints' for atom " << atom_index
                      << std::endl;
            result_ok = false;
          }
        }

        double max_valid_radius = CenterInfoRef.spline_radius[atom_index] -
            2.0 * CenterInfoRef.spline_radius[atom_index] / (CenterInfoRef.spline_npoints[atom_index] - 1);
        if (result_ok && CenterInfoRef.min_spacing[atom_index] > max_valid_radius)
        {
          failure_report << "Hybrid orbital representation requires cutoff_distance<=" << max_valid_radius
                    << " calculated by spline_radius-2*spline_radius/(spline_npoints-1) for atom " << atom_index
                    << std::endl;
          result_ok = false;
        }
      }
      else
      {
        CenterInfoRef.spline_radius[atom_index]  = 0.0;
        CenterInfoRef.spline_npoints[atom_index] = 0;
        CenterInfoRef.max_l[atom_index]           = 0;
      }
    }

    if (!result_ok)
      throw UniformAbortError("init_atom_centers Failed to initialize atomic centers "
                                    "in hybrid orbital representation!\n" +
                                    failure_report.str());

    for (int atom_index = 0; atom_index < CenterInfoRef.CenterCount; atom_index++)
    {
      CenterSplineBlock<ST> singleAtom(CenterInfoRef.max_l[atom_index]);
      singleAtom.set_site_params(CenterInfoRef.ion_coords[atom_index], CenterInfoRef.min_spacing[atom_index], CenterInfoRef.smooth_start_radius[atom_index],
                         CenterInfoRef.spline_radius[atom_index], CenterInfoRef.exclusive_radius[atom_index],
                         CenterInfoRef.spline_npoints[atom_index]);
      atom_list.push_back(singleAtom);
    }
  }
}

template<typename ST>
void BlendRepSetLoader<ST>::gather_bands_into_stores(const int spin_component,
                                                          const OrbitalRecordGroup& band_bundle,
                                                          const FixedVector<int, 3>& half_shift,
                                                          const simd_vector<int>& orbital_of_band,
                                                          AtomOrbitalStore& atom_store,
                                                          SplineBlockBase<ST>& grid_store) const
{
  int DistinctOrbitalTotal            = band_bundle.getRecordCount();
  const int CommRankTotal      = mpiContext.size();
  const int band_group_count = std::min(DistinctOrbitalTotal, CommRankTotal);
  MpiContext band_subcomm(mpiContext.splitIntoGroups(band_group_count));
  std::vector<int> band_bounds(band_group_count + 1, 0);
  SplitEvenlyLow(DistinctOrbitalTotal, band_group_count, band_bounds);
  int orb_lo = band_bounds[band_subcomm.getGroupIndex()];
  int orb_hi  = band_bounds[band_subcomm.getGroupIndex() + 1];

  run_log() << "Start transforming plane waves to 3D B-splines and atomic radial orbital 1D B-splines." << std::endl;
  OrbitalFftSpline band_transform(parent_builder->GridExtent, half_shift, use_complex_tables_);
  h5io_store h5f;
  Vector<std::complex<double>> cG(parent_builder->GVectorList[0].size());
  const std::vector<OrbitalRecord>& active_bands = band_bundle.myRecords;
  if (band_subcomm.isGroupHead())
    h5f.open(parent_builder->OrbitalFilePath, H5F_ACC_RDONLY);
  {
    const size_t grids_per_orbital = use_complex_tables_ ? 2 : 1;
    MultiUsplineSetter<ST> spline_setter(grid_store,
                                         band_subcomm.isGroupHead() ? (orb_hi - orb_lo) * grids_per_orbital
                                                                         : 0);
    for (int orbital_index = orb_lo; orbital_index < orb_hi; orbital_index++)
    {
      if (band_subcomm.isGroupHead())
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
      band_subcomm.broadcastFromRoot(cG);
      fill_radial_from_gspace(cG, band_subcomm, orbital_index, band_transform.getPhaseOffset(), half_shift, atom_store);
    }
  }

  mpiContext.syncRanks();
  if (band_subcomm.isGroupHead())
  {
    auto& group_head_comm = band_subcomm.getCrossGroupComm();
    StopWatch now;
    if (use_complex_tables_)
    {
      std::vector<int> offset(band_bounds.size());
      for (int i = 0; i < offset.size(); i++)
        offset[i] = band_bounds[i] * 2;
      SplineTableIO<ST>::collectVarToRoot(grid_store, 0, offset, group_head_comm);
      atom_store.gather_center_tables(group_head_comm, offset);
    }
    else
    {
      SplineTableIO<ST>::collectVarToRoot(grid_store, 0, band_bounds, group_head_comm);
      atom_store.gather_center_tables(group_head_comm, band_bounds);
    }

    run_log() << "  Time to gather the table = " << now.elapsed() << std::endl;
  }
}

template<typename ST>
void BlendRepSetLoader<ST>::fill_radial_from_gspace(const Vector<std::complex<double>>& cG,
                                                          MpiContext& band_subcomm,
                                                          const int orbital_index,
                                                          const std::complex<double>& phase_offset,
                                                          const FixedVector<int, 3>& half_shift,
                                                          AtomOrbitalStore& atom_store) const
{
  double phase_offset_re = phase_offset.real();
  double phase_offset_im = phase_offset.imag();

  band_subcomm.broadcastFromRoot(phase_offset_re);
  band_subcomm.broadcastFromRoot(phase_offset_im);
  const int ReciprocalTotal      = parent_builder->GVectorList[0].size();
  const int CommRankTotal      = band_subcomm.size();
  const int gvec_group_count = std::min(ReciprocalTotal, CommRankTotal);
  MpiContext gvec_subcomm(band_subcomm.splitIntoGroups(gvec_group_count));
  std::vector<int> gvec_bounds(gvec_group_count + 1, 0);
  SplitEvenlyLow(ReciprocalTotal, gvec_group_count, gvec_bounds);
  const int gvec_lo = gvec_bounds[gvec_subcomm.getGroupIndex()];
  const int gvec_hi  = gvec_bounds[gvec_subcomm.getGroupIndex() + 1];

  using CellLatticeType = typename UsplineSetBuilder::CellLatticeType;
  PlaneWaveBlock<double, CellLatticeType> GVectorList(parent_builder->GVectorList[0], parent_builder->BaseCell, half_shift, gvec_lo, gvec_hi);

  std::vector<CenterSplineBlock<ST>>& atom_list = atom_store.CenterBlocks;
  run_log() << "Transforming band " << orbital_index << " on Rank 0" << std::endl;
  std::vector<int> distinct_species;
  for (int atom_index = 0; atom_index < atom_list.size(); atom_index++)
  {
    auto& CenterInfoRef         = parent_builder->AtomCenterData;
    const int my_species = CenterInfoRef.SpeciesIndex[atom_index];
    int species_slot        = -1;
    for (size_t idx = 0; idx < distinct_species.size(); idx++)
      if (my_species == distinct_species[idx])
      {
        species_slot = idx;
        break;
      }
    if (species_slot < 0)
      distinct_species.push_back(my_species);
  }
  std::vector<std::vector<int>> species_center_map(distinct_species.size());
  for (int atom_index = 0; atom_index < atom_list.size(); atom_index++)
  {
    auto& CenterInfoRef         = parent_builder->AtomCenterData;
    const int my_species = CenterInfoRef.SpeciesIndex[atom_index];
    for (size_t idx = 0; idx < distinct_species.size(); idx++)
      if (my_species == distinct_species[idx])
      {
        species_center_map[idx].push_back(atom_index);
        break;
      }
  }

  for (int group_pos = 0; group_pos < species_center_map.size(); group_pos++)
  {
    const auto& species_atoms        = species_center_map[group_pos];
    const double spline_radius = atom_list[species_atoms[0]].getGridRadius();
    const int spline_npoints   = atom_list[species_atoms[0]].getGridCount();
    const int max_l             = atom_list[species_atoms[0]].getMaxAngMom();
    const double delta         = spline_radius / static_cast<double>(spline_npoints - 1);
    const int lm_count           = (max_l + 1) * (max_l + 1);
    const size_t atom_count        = species_atoms.size();
    const int policy           = lm_count > atom_count ? 0 : 1;

    std::vector<std::complex<double>> lm_phase(lm_count);
    std::complex<double> running_phase(phase_offset_re, phase_offset_im);
    for (size_t l = 0; l <= max_l; l++)
    {
      for (size_t lm = l * l; lm < (l + 1) * (l + 1); lm++)
        lm_phase[lm] = running_phase;
      running_phase *= std::complex<double>(0.0, 1.0);
    }

    std::vector<Table2D<double>> per_atom_vals(atom_count);
    std::vector<std::vector<simd_vector<double>>> thread_buffers(spline_npoints * omp_get_max_threads());
    SoaStorage<double, 3> atom_pos_soa(atom_count);
    for (size_t idx = 0; idx < atom_count; idx++)
    {
      per_atom_vals[idx].resize(spline_npoints, lm_count * 2);
      per_atom_vals[idx] = 0.0;
      atom_pos_soa(idx)   = atom_list[species_atoms[idx]].getSitePos();
    }

#pragma omp parallel
    {
      const size_t tid = omp_get_thread_num();
      const size_t nt  = omp_get_num_threads();

      for (int ip = 0; ip < spline_npoints; ip++)
      {
        const size_t thread_point_slot = tid * spline_npoints + ip;
        if (policy == 1)
        {
          thread_buffers[thread_point_slot].resize(lm_count * 2);
          for (size_t lm = 0; lm < lm_count * 2; lm++)
          {
            auto& out_values = thread_buffers[thread_point_slot][lm];
            out_values.resize(atom_count);
            std::fill(out_values.begin(), out_values.end(), 0.0);
          }
        }
        else
        {
          thread_buffers[thread_point_slot].resize(atom_count * 2);
          for (size_t iat = 0; iat < atom_count * 2; iat++)
          {
            auto& out_values = thread_buffers[thread_point_slot][iat];
            out_values.resize(lm_count);
            std::fill(out_values.begin(), out_values.end(), 0.0);
          }
        }
      }

      const size_t tile_size = 32;
      const size_t plane_wave_tile_total = (GVectorList.gvec_block_size + tile_size - 1) / tile_size;
      simd_vector<double> bessel_lm(lm_count, 0.0);
      std::vector<simd_vector<double>> site_phase_re(tile_size);
      std::vector<simd_vector<double>> site_phase_im(tile_size);
      std::vector<simd_vector<double>> HarmonicsG(tile_size);
      for (size_t ig = 0; ig < tile_size; ig++)
      {
        site_phase_re[ig].resize(atom_count);
        site_phase_im[ig].resize(atom_count);
        HarmonicsG[ig].resize(lm_count);
      }
      SphHarmTensor<double> Ylm(max_l);

#pragma omp for
      for (size_t tile_index = 0; tile_index < plane_wave_tile_total; tile_index++)
      {
        const size_t tile_lo = tile_index * tile_size;
        const size_t tile_hi  = std::min((tile_index + 1) * tile_size, GVectorList.gvec_block_size);
        for (size_t ig = tile_lo; ig < tile_hi; ig++)
        {
          const size_t tile_local = ig - tile_lo;
          GVectorList.calc_site_phase(atom_pos_soa, ig, site_phase_re[tile_local], site_phase_im[tile_local]);
          GVectorList.calc_harmonics_G(ig, Ylm, HarmonicsG[tile_local]);
        }

        for (int ip = 0; ip < spline_npoints; ip++)
        {
          double r            = delta * static_cast<double>(ip);
          const size_t thread_point_slot = tid * spline_npoints + ip;

          for (size_t ig = tile_lo; ig < tile_hi; ig++)
          {
            const size_t tile_local = ig - tile_lo;
            GVectorList.calc_bessel_G(max_l, r, ig, bessel_lm);
            for (size_t lm = 0; lm < lm_count; lm++)
              bessel_lm[lm] *= HarmonicsG[tile_local][lm];

            const double gcoef_re = cG[ig + gvec_lo].real();
            const double gcoef_im = cG[ig + gvec_lo].imag();
            if (policy == 1)
            {
              for (size_t lm = 0; lm < lm_count; lm++)
              {
                double* restrict accum_re         = thread_buffers[thread_point_slot][lm * 2].data();
                double* restrict accum_im         = thread_buffers[thread_point_slot][lm * 2 + 1].data();
                const double* restrict site_ph_re_ptr = site_phase_re[tile_local].data();
                const double* restrict site_ph_im_ptr = site_phase_im[tile_local].data();
                double gcoef_lm_re                   = gcoef_re * bessel_lm[lm];
                double gcoef_lm_im                   = gcoef_im * bessel_lm[lm];
#pragma omp simd aligned(accum_re, accum_im, site_ph_re_ptr, site_ph_im_ptr : MC_SIMD_ALIGNMENT)
                for (size_t idx = 0; idx < atom_count; idx++)
                {
                  const double site_ph_re = site_ph_re_ptr[idx];
                  const double site_ph_im = site_ph_im_ptr[idx];
                  accum_re[idx] += gcoef_lm_re * site_ph_re - gcoef_lm_im * site_ph_im;
                  accum_im[idx] += gcoef_lm_im * site_ph_re + gcoef_lm_re * site_ph_im;
                }
              }
            }
            else
            {
              for (size_t idx = 0; idx < atom_count; idx++)
              {
                double* restrict accum_re           = thread_buffers[thread_point_slot][idx * 2].data();
                double* restrict accum_im           = thread_buffers[thread_point_slot][idx * 2 + 1].data();
                const double* restrict bessel_lm_ptr = bessel_lm.data();
                double gcoef_site_re = gcoef_re * site_phase_re[tile_local][idx] - gcoef_im * site_phase_im[tile_local][idx];
                double gcoef_site_im = gcoef_im * site_phase_re[tile_local][idx] + gcoef_re * site_phase_im[tile_local][idx];
#pragma omp simd aligned(accum_re, accum_im, bessel_lm_ptr : MC_SIMD_ALIGNMENT)
                for (size_t lm = 0; lm < lm_count; lm++)
                {
                  const double jlm = bessel_lm_ptr[lm];
                  accum_re[lm] += gcoef_site_re * jlm;
                  accum_im[lm] += gcoef_site_im * jlm;
                }
              }
            }
          }
        }
      }

#pragma omp for collapse(2)
      for (int ip = 0; ip < spline_npoints; ip++)
        for (size_t idx = 0; idx < atom_count; idx++)
        {
          double* out_values = per_atom_vals[idx][ip];
          for (size_t tid = 0; tid < nt; tid++)
            for (size_t lm = 0; lm < lm_count; lm++)
            {
              double thread_re, thread_im;
              const size_t thread_point_slot = tid * spline_npoints + ip;
              if (policy == 1)
              {
                thread_re = thread_buffers[thread_point_slot][lm * 2][idx];
                thread_im = thread_buffers[thread_point_slot][lm * 2 + 1][idx];
              }
              else
              {
                thread_re = thread_buffers[thread_point_slot][idx * 2][lm];
                thread_im = thread_buffers[thread_point_slot][idx * 2 + 1][lm];
              }
              const double real_tmp = 4.0 * M_PI * lm_phase[lm].real();
              const double imag_factor = 4.0 * M_PI * lm_phase[lm].imag();
              out_values[lm] += thread_re * real_tmp - thread_im * imag_factor;
              out_values[lm + lm_count] += thread_im * real_tmp + thread_re * imag_factor;
            }
        }
    }

    for (size_t idx = 0; idx < atom_count; idx++)
    {
      band_subcomm.reduceToRootInPlace(per_atom_vals[idx].data(), per_atom_vals[idx].size());
      if (!band_subcomm.isGroupHead())
        continue;
#pragma omp parallel for
      for (int lm = 0; lm < lm_count; lm++)
      {
        auto& my_atom = atom_list[species_atoms[idx]];
        simd_vector<double> spline_samples_re(spline_npoints);
        UniformSpline_1d_d* radial_spline_re = nullptr;
        for (size_t ip = 0; ip < spline_npoints; ip++)
          spline_samples_re[ip] = per_atom_vals[idx][ip][lm];
        radial_spline_re = uspline::make_uniform_1d_d(0.0, spline_radius, spline_npoints, spline_samples_re.data(),
                                                          ((lm == 0) || (lm > 3)));
        if (!use_complex_tables_)
        {
          my_atom.set_spline(radial_spline_re, lm, orbital_index);
          uspline::destroy(radial_spline_re);
        }
        else
        {
          simd_vector<double> spline_samples_im(spline_npoints);
          UniformSpline_1d_d* radial_spline_im = nullptr;
          for (size_t ip = 0; ip < spline_npoints; ip++)
            spline_samples_im[ip] = per_atom_vals[idx][ip][lm + lm_count];
          radial_spline_im = uspline::make_uniform_1d_d(0.0, spline_radius, spline_npoints, spline_samples_im.data(),
                                                            ((lm == 0) || (lm > 3)));
          my_atom.set_spline(radial_spline_re, lm, orbital_index * 2);
          my_atom.set_spline(radial_spline_im, lm, orbital_index * 2 + 1);
          uspline::destroy(radial_spline_re);
          uspline::destroy(radial_spline_im);
        }
      }
    }
  }
}

template class BlendRepSetLoader<float>;
template class BlendRepSetLoader<double>;
}
