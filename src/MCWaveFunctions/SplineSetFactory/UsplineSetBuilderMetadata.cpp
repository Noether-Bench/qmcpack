

#include "UsplineSetBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSorting.h"
#include "Distances/SeparationTable.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/StopWatch.h"
#include "MiscTools/StringHelpers.hpp"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "ParticleCommon/RandomFiller.h"
#include "SpatialSets/Distances/DistanceTableFactory.h"
#include "MiscTools/mc_run_state.h"


namespace simlib
{
void UsplineSetBuilder::LoadOrbitalMetadata(bool bypassValidation)
{
  if (!OrbitalFile.open(OrbitalFilePath, H5F_ACC_RDONLY))
    throw std::runtime_error("Could not open HDF5 file \"" + std::string(OrbitalFilePath) +
                             "\" in UsplineSetBuilder::LoadOrbitalMetadata.\n");

  {
    std::string format;
    OrbitalFile.read(format, "/format");
    if (format.find("ES") == std::string::npos)
      throw std::runtime_error(
          "Format string input \"" + format +
          "\" doesn't contain \"ES\" keyword. h5 file format is too old or it is not a cubicspline orbital file!");
    OrbitalFile.read(FormatVersion, "/version");
    run_log() << "  HDF5 orbital file version " << FormatVersion[0] << "." << FormatVersion[1] << "." << FormatVersion[2] << std::endl;
  }

  LoadOrbitalMetadata_Hdf5(bypassValidation);
}

template<typename MillerList, typename TilingMatrix>
static int foldMillerIndices(MillerList& miller_indices, const TilingMatrix& tile)
{
  const int recip_count = miller_indices.size();
#pragma omp parallel for
  for (int iG = 0; iG < recip_count; iG++)
    miller_indices[iG] = -1 * dot(tile, miller_indices[iG]);
  return recip_count;
}

void UsplineSetBuilder::LoadOrbitalMetadata_Hdf5(bool bypassValidation)
{
  run_log() << "  Reading orbital file in the orbital HDF5 layout.\n";
  OrbitalFile.read(FormatVersion, "/version");
  run_log() << "  Orbital file version " << FormatVersion[0] << "." << FormatVersion[1] << "." << FormatVersion[2] << std::endl;
  OrbitalFile.read(PeriodicCell, "/expanded_cell/base_axes");
  ReciprocalVectors = 2.0 * M_PI * invert_tensor(PeriodicCell);
  TiledLattice = dot(TileTransform, PeriodicCell);
  const auto lattice_text = [](const char* name, const auto& sim_cell) {
    return renderFormatted("  %s = \n    [ %9.6f %9.6f %9.6f\n"
                        "      %9.6f %9.6f %9.6f\n"
                        "      %9.6f %9.6f %9.6f ]\n",
                        name, sim_cell(0, 0), sim_cell(0, 1), sim_cell(0, 2), sim_cell(1, 0), sim_cell(1, 1), sim_cell(1, 2),
                        sim_cell(2, 0), sim_cell(2, 1), sim_cell(2, 2));
  };
  run_log() << lattice_text("PeriodicCell", PeriodicCell) << lattice_text("TiledLattice", TiledLattice) << std::endl;
  if (!VerifySupercellMatch())
    throw std::runtime_error("VerifySupercellMatch failed");
  BaseCell.set(PeriodicCell);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      CellInverse(i, j) = ReciprocalVectors(i, j) / (2.0 * M_PI);
  int has_gradients = false;
  NumKvecs = SpinCount = BandCount = 0;
  ElectronTotal                    = TargetParticle.particleCount();
  OrbitalFile.read(BandCount, "/electron_data/bloch_0/spin_0/num_band_states");
  OrbitalFile.loadValue(SpinCount, "/electron_data/spin_count");
  OrbitalFile.read(NumKvecs, "/electron_data/kpoint_total");
  OrbitalFile.loadValue(has_gradients, "/electron_data/has_gradients");
  DerivsAvailable = has_gradients;
  run_log() << "band_list=" << BandCount << ", electron_particle_set=" << ElectronTotal << ", spin_moves=" << SpinCount << ", twists=" << NumKvecs
            << std::endl;
  Vector<int> species_of_ion;
  OrbitalFile.read(species_of_ion, "/ion_block/species_of_ion");
  int species_tally;
  OrbitalFile.read(species_tally, "/ion_block/species_count");
  std::vector<int> species_atomic_nums(species_tally);
  for (int isp = 0; isp < species_tally; isp++)
  {
    std::ostringstream name;
    name << "/ion_block/species_set_" << isp << "/nuclear_z";
    OrbitalFile.loadValue(species_atomic_nums[isp], name.str());
  }
  AtomTypes.resize(species_of_ion.size());
  for (int i = 0; i < species_of_ion.size(); i++)
    AtomTypes[i] = species_atomic_nums[species_of_ion[i]];
  OrbitalFile.read(AtomPositions, "/ion_block/position_keys");
  for (int i = 0; i < AtomTypes.size(); i++)
    run_log() << "Atom type(" << i << ") = " << AtomTypes[i] << std::endl;
  if (Tiled2Unit.size() == 0)
  {
    Tiled2Unit.resize(SourceParticle->R.size(), -1);
    std::vector<int> cell_atom_tally;
    cell_atom_tally.resize(AtomPositions.size(), 0);
    for (int i = 0; i < SourceParticle->R.size(); i++)
    {
      PointVec ref = BaseCell.toLatticeWrapped(SourceParticle->R[i]);
      for (int j = 0; j < AtomPositions.size(); j++)
      {
        PointVec dr = BaseCell.toLatticeWrapped(AtomPositions[j]) - ref;
        for (int k = 0; k < CORE_DIM; k++)
          dr[k] -= round(dr[k]);
        if (dot(dr, dr) < MatchTolerance)
        {
          if (Tiled2Unit[i] < 0)
          {
            Tiled2Unit[i] = j;
            cell_atom_tally[j]++;
          }
          else
          {
            run_error_stream() << "Supercell ion " << i << " at " << SourceParticle->R[j]
                        << " was found twice in the primitive cell as ion " << Tiled2Unit[i] << " and " << j
                        << std::endl;
            if (!bypassValidation)
              abort();
          }
        }
      }
      if (Tiled2Unit[i] < 0)
      {
        run_error_stream() << "Supercell ion " << i << " not found in the primitive cell" << std::endl;
        if (!bypassValidation)
          abort();
      }
      else
      {
      }
    }
    const int supercell_cell_count = std::abs(det(TileTransform));
    for (int i = 0; i < AtomPositions.size(); i++)
      if (cell_atom_tally[i] != supercell_cell_count)
      {
        run_error_stream() << "Primitive cell ion " << i << " was found only " << cell_atom_tally[i]
                    << " times in the supercell rather than " << supercell_cell_count << std::endl;
        if (!bypassValidation)
          abort();
      }
    AtomCenterData.resize(AtomPositions.size());
    for (int i = 0; i < AtomPositions.size(); i++)
      AtomCenterData.ion_coords[i] = AtomPositions[i];
    const auto& src_species_set = SourceParticle->speciesRegistry();
    int AtomicNumIdx                   = src_species_set.lookupAttributeIndex("element_z");

    std::ostream silent_stream(nullptr);
    auto ion_table           = buildSelfDistanceTableAA(*SourceParticle, silent_stream);
    const auto& ion_pair_dists = *ion_table;

    for (int i = 0; i < AtomPositions.size(); i++)
    {
      AtomCenterData.exclusive_radius[i] = std::numeric_limits<WorkFloatType>::max();
      if (Tiled2Unit.size() == 1)
        continue;
      for (int j = 0; j < Tiled2Unit.size(); j++)
        if (Tiled2Unit[j] == i)
        {
          if ((AtomicNumIdx < 0) || (src_species_set(AtomicNumIdx, SourceParticle->SpeciesIndex[j]) == AtomTypes[i]))
            AtomCenterData.SpeciesIndex[i] = SourceParticle->SpeciesIndex[j];
          else
          {
            run_error_stream() << "Primitive cell ion " << i << " vs supercell ion " << j
                        << " atomic ordinal not matching: " << AtomTypes[i] << " vs "
                        << src_species_set(AtomicNumIdx, SourceParticle->SpeciesIndex[j]) << std::endl;
            if (!bypassValidation)
              abort();
          }
          WorkFloatType r(0);
          PointVec dr;
          ion_pair_dists.find_closest_source(j, r, dr, false);
          if (r < 1e-3)
            throw UniformAbortError("UsplineSetBuilder::LoadOrbitalMetadata_Hdf5 too close ions <1e-3 Bohr!");
          AtomCenterData.exclusive_radius[i] = 0.5 * r;
          break;
        }
    }

    const int inner_radius_attr   = src_species_set.lookupAttributeIndex("smooth_start_radius");
    const int outer_radius_attr  = src_species_set.lookupAttributeIndex("cutoff_distance");
    const int spline_radius_ind  = src_species_set.lookupAttributeIndex("spline_radius");
    const int spline_npoints_ind = src_species_set.lookupAttributeIndex("spline_npoints");
    const int max_angmom_attr           = src_species_set.lookupAttributeIndex("max_l");

    for (int atom_index = 0; atom_index < AtomCenterData.CenterCount; atom_index++)
    {
      const int my_species = AtomCenterData.SpeciesIndex[atom_index];
      auto copySpeciesValue = [&](int attr_index, auto& center_values) {
        if (attr_index >= 0)
          center_values[atom_index] = src_species_set(attr_index, my_species);
      };
      copySpeciesValue(inner_radius_attr, AtomCenterData.smooth_start_radius);
      copySpeciesValue(outer_radius_attr, AtomCenterData.min_spacing);
      copySpeciesValue(spline_radius_ind, AtomCenterData.spline_radius);
      copySpeciesValue(spline_npoints_ind, AtomCenterData.spline_npoints);
      copySpeciesValue(max_angmom_attr, AtomCenterData.max_l);
    }
  }
  unit_cell_kpoints.resize(NumKvecs);
  for (int ti = 0; ti < NumKvecs; ti++)
  {
    std::ostringstream path;
    path << "/electron_data/bloch_" << ti << "/fractional_kpoint";
    FixedVector<double, CORE_DIM> cell_kvec_DP;
    OrbitalFile.read(cell_kvec_DP, path.str());
    unit_cell_kpoints[ti] = cell_kvec_DP;
  }
  if (mc_run_state.build_from_density)
  {
    if (TargetParticle.cellLattice().periodicity_kind == SUPERCELL_PERIODIC)
    {
      if (TargetParticle.Density_Fourier.empty())
      {
        NdArray<double, CORE_DIM> DensityGrid_DP;
        FixedVector<int, 3> fft_shape;
        OrbitalFile.read(TargetParticle.DensityMillerIndices, "/electron_data/charge_density/reciprocal_vectors");
        const int recip_count = foldMillerIndices(TargetParticle.DensityMillerIndices, TileTransform);
        run_log() << "  Read " << recip_count << " density G-vectors.\n";
        for (int spin_channel = 0; spin_channel < SpinCount; spin_channel++)
        {
          std::ostringstream density_grid_path, density_coefs_path;
          density_grid_path << "/electron_data/charge_density/spin_" << spin_channel << "/density_r";
          density_coefs_path << "/electron_data/charge_density/spin_" << spin_channel << "/charge_density_g";
          OrbitalFile.loadValue(DensityGrid_DP, density_grid_path.str());
          TargetParticle.Density_Grid = DensityGrid_DP;
          if (TargetParticle.DensityMillerIndices.size())
          {
            run_log() << "  UsplineSetBuilder found density in the HDF5 file.\n";
            std::vector<ComplexNum> density_coefs;
            std::vector<std::complex<double>> DensityCoefs_DP;
            OrbitalFile.read(DensityCoefs_DP, density_coefs_path.str());
            density_coefs.assign(DensityCoefs_DP.begin(), DensityCoefs_DP.end());
            if (!density_coefs.size())
            {
              run_error_stream() << "  Density reduced G-vectors defined, but not the" << " charge_density.\n";
              abort();
            }
            else
            {
              if (spin_channel == 0)
                TargetParticle.Density_Fourier = density_coefs;
              else
                for (int iG = 0; iG < density_coefs.size(); iG++)
                  TargetParticle.Density_Fourier[iG] += density_coefs[iG];
            }
          }
        }
      }
      if (!TargetParticle.Hxc_Grid[0].size())
      {
        FixedVector<int, 3> fft_shape;
        OrbitalFile.loadValue(TargetParticle.HxcMillerIndices, "/electron_data/VHXC/reciprocal_vectors");
        const int recip_count = foldMillerIndices(TargetParticle.HxcMillerIndices, TileTransform);
        run_log() << "  Read " << recip_count << " VHXC G-vectors.\n";
        for (int spin_channel = 0; spin_channel < SpinCount; spin_channel++)
        {
          NdArray<double, CORE_DIM> PotentialGrid_DP;
          std::ostringstream potential_grid_path, potential_coefs_path;
          potential_grid_path << "/electron_data/VHXC/spin_" << spin_channel << "/Hxc_Grid";
          potential_coefs_path << "/electron_data/VHXC/spin_" << spin_channel << "/VHXC_g";
          OrbitalFile.loadValue(PotentialGrid_DP, potential_grid_path.str());
          TargetParticle.Hxc_Grid[spin_channel] = PotentialGrid_DP;
          if (TargetParticle.HxcMillerIndices.size())
          {
            run_log() << "  UsplineSetBuilder found VHXC in the HDF5 file.\n";
            std::vector<std::complex<double>> POT_RECIP_DP;
            std::vector<ComplexNum> POT_RECIP;
            OrbitalFile.read(POT_RECIP_DP, potential_coefs_path.str());
            POT_RECIP.assign(POT_RECIP_DP.begin(), POT_RECIP_DP.end());
            if (!POT_RECIP.size())
            {
              run_error_stream() << "  VHXC reduced G-vectors defined, but not the" << " VHXC.\n";
              abort();
            }
            else
              TargetParticle.POT_RECIP[spin_channel] = POT_RECIP;
          }
        }
      }
    }
  }
  else
    run_log() << "   Skip initialization of the density" << std::endl;
}

bool UsplineSetBuilder::LoadGvecs_Hdf5()
{
  bool root = mpiContext.rank() == 0;
  GridExtent    = 0;
  int hasMeshEntry = 1;
  if (root)
  {
    OrbitalFile.loadValue(GridExtent, "/electron_data/psi_r_mesh");
    OrbitalFile.loadValue(GridExtent, "/electron_data/fft_shape");
  }
  mpiContext.broadcastFromRoot(GridExtent);
  hasMeshEntry = (GridExtent[0] == 0);
  if (hasMeshEntry)
  {
    int n_fft_sizes  = 257;
    int fft_mesh_sizes[] = {72,    75,    80,    81,    90,    96,    100,   108,   120,   125,   128,   135,   144,   150,
                     160,   162,   180,   192,   200,   216,   225,   240,   243,   250,   256,   270,   288,   300,
                     320,   324,   360,   375,   384,   400,   405,   432,   450,   480,   486,   500,   512,   540,
                     576,   600,   625,   640,   648,   675,   720,   729,   750,   768,   800,   810,   864,   900,
                     960,   972,   1000,  1024,  1080,  1125,  1152,  1200,  1215,  1250,  1280,  1296,  1350,  1440,
                     1458,  1500,  1536,  1600,  1620,  1728,  1800,  1875,  1920,  1944,  2000,  2025,  2048,  2160,
                     2187,  2250,  2304,  2400,  2430,  2500,  2560,  2592,  2700,  2880,  2916,  3000,  3072,  3125,
                     3200,  3240,  3375,  3456,  3600,  3645,  3750,  3840,  3888,  4000,  4050,  4096,  4320,  4374,
                     4500,  4608,  4800,  4860,  5000,  5120,  5184,  5400,  5625,  5760,  5832,  6000,  6075,  6144,
                     6250,  6400,  6480,  6561,  6750,  6912,  7200,  7290,  7500,  7680,  7776,  8000,  8100,  8192,
                     8640,  8748,  9000,  9216,  9375,  9600,  9720,  10000, 10125, 10240, 10368, 10800, 10935, 11250,
                     11520, 11664, 12000, 12150, 12288, 12500, 12800, 12960, 13122, 13500, 13824, 14400, 14580, 15000,
                     15360, 15552, 15625, 16000, 16200, 16384, 16875, 17280, 17496, 18000, 18225, 18432, 18750, 19200,
                     19440, 19683, 20000, 20250, 20480, 20736, 21600, 21870, 22500, 23040, 23328, 24000, 24300, 24576,
                     25000, 25600, 25920, 26244, 27000, 27648, 28125, 28800, 29160, 30000, 30375, 30720, 31104, 31250,
                     32000, 32400, 32768, 32805, 33750, 34560, 34992, 36000, 36450, 36864, 37500, 38400, 38880, 39366,
                     40000, 40500, 40960, 41472, 43200, 43740, 45000, 46080, 46656, 46875, 48000, 48600, 49152, 50000,
                     50625, 51200, 51840, 52488, 54000, 54675, 55296, 56250, 57600, 58320, 59049, 60000, 60750, 61440,
                     62208, 62500, 64000, 64800, 65536};
    MaxGvecCount   = 0;
    FixedVector<int, 3> gvecExtent(0, 0, 0);
    GVectorList.resize(NumKvecs);
    {
      int gvec_total = 0;
      if (root)
      {
        std::ostringstream GvecPath;
        GvecPath << "/electron_data/bloch_0/reciprocal_vectors";
        OrbitalFile.read(GVectorList[0], GvecPath.str());
        gvec_total = GVectorList[0].size();
      }
      mpiContext.broadcastFromRoot(gvec_total);
      if (!root)
        GVectorList[0].resize(gvec_total);
      mpiContext.broadcastFromRoot(GVectorList[0]);
      MaxGvecCount = GVectorList[0].size();
      for (int ig = 0; ig < GVectorList[0].size(); ig++)
      {
        gvecExtent[0] = std::max(gvecExtent[0], std::abs(GVectorList[0][ig][0]));
        gvecExtent[1] = std::max(gvecExtent[1], std::abs(GVectorList[0][ig][1]));
        gvecExtent[2] = std::max(gvecExtent[2], std::abs(GVectorList[0][ig][2]));
      }
    }
    GridExtent[0] = (int)std::ceil(4.0 * GridScale * gvecExtent[0]);
    GridExtent[1] = (int)std::ceil(4.0 * GridScale * gvecExtent[1]);
    GridExtent[2] = (int)std::ceil(4.0 * GridScale * gvecExtent[2]);
    int* ix     = std::lower_bound(fft_mesh_sizes, fft_mesh_sizes + n_fft_sizes, GridExtent[0]);
    int* iy     = std::lower_bound(fft_mesh_sizes, fft_mesh_sizes + n_fft_sizes, GridExtent[1]);
    int* iz     = std::lower_bound(fft_mesh_sizes, fft_mesh_sizes + n_fft_sizes, GridExtent[2]);
    GridExtent[0] = (GridExtent[0] > 128) ? *ix : (GridExtent[0] + GridExtent[0] % 2);
    GridExtent[1] = (!((GridExtent[1] > 128)) ? ((GridExtent[1] + GridExtent[1] % 2)) : (*iy));
    GridExtent[2] = (!((GridExtent[2] > 128)) ? ((GridExtent[2] + GridExtent[2] % 2)) : (*iz));
    if (FormatVersion[0] < 2)
    {
      run_log() << "  Orbital file format version " << FormatVersion << std::endl;
      run_log() << "  Assumes distinct GVectorList set for different twists. Regenerate orbital files using updated QE."
                << std::endl;
      for (int k = 0; k < UniqueTwists.size(); ++k)
      {
        int ik = UniqueTwists[k];
        if (ik == 0)
          continue;
        int gvec_total = 0;
        if (root)
        {
          std::ostringstream GvecPath;
          GvecPath << "/electron_data/bloch_" << ik << "/reciprocal_vectors";
          OrbitalFile.read(GVectorList[ik], GvecPath.str());
          gvec_total = GVectorList[ik].size();
        }
        mpiContext.broadcastFromRoot(gvec_total);
        if (gvec_total == 0)
        {
          GVectorList[ik] = GVectorList[0];
        }
        else
        {
          if (gvec_total != MaxGvecCount)
          {
            std::ostringstream o;
            o << "Twist " << ik << ": The number of GVectorList is different from bloch_0."
              << " This is not supported anymore. Rerun pw2mcsim.x or equivalent";
            RUN_ABORT(o.str());
          }
          if (!root)
            GVectorList[ik].resize(gvec_total);
          mpiContext.broadcastFromRoot(GVectorList[ik]);
        }
      }
    }
  }
  run_log() << "B-spline mesh factor is " << GridScale << std::endl;
  run_log() << "B-spline mesh size is (" << GridExtent[0] << ", " << GridExtent[1] << ", " << GridExtent[2] << ")\n";
  run_log() << "Maxmimum number of GVectorList " << MaxGvecCount << std::endl;
  run_log().flush();
  return hasMeshEntry;
}

int UsplineSetBuilder::AssignBandOccupation_Hdf5(h5io_store& h5,
                                           int spin_component,
                                           int bandOrdering,
                                           int orbitalPerSet,
                                           std::vector<OrbitalRecord>& bandmeta_set) const
{
  std::vector<OrbitalRecord>& OrderedBands(bandmeta_set);
  OrderedBands.clear();
  int orbCapacity(0);
  for (int ti = 0; ti < UniqueTwists.size(); ti++)
  {
    int kvec_index = UniqueTwists[ti];
    std::ostringstream eigvalPath;
    eigvalPath << "/electron_data/bloch_" << kvec_index << "/spin_" << spin_component << "/band_energies";
    std::vector<double> level_energies;
    h5.read(level_energies, eigvalPath.str());
    for (int bi = 0; bi < BandCount; bi++)
    {
      OrbitalRecord band_entry;
      band_entry.KpointIndex    = kvec_index;
      band_entry.OrbitalNumber     = bi;
      band_entry.NeedsPairCopy = NeedsPairCopy[ti];
      band_entry.MeanEnergy        = level_energies[bi];
      if (band_entry.MeanEnergy > -1.0e100)
        OrderedBands.push_back(band_entry);
      if (NeedsPairCopy[ti])
        orbCapacity += 2;
      else
        orbCapacity++;
    }
  }

  run_log() << OrderedBands.size() << " complex-valued orbitals supplied by h5 can be expanded up to " << orbCapacity
            << " SPOs." << std::endl;

  if (orbCapacity < orbitalPerSet)
    throw std::runtime_error("UsplineSetBuilder::AssignBandOccupation_Hdf5 user input requests "
                             "more orbitals than what the h5 file supplies.\n");

  if (bandOrdering == 2)
  {
    run_log() << "Sorting the bands by index:\n";
  }
  else if (bandOrdering == 1)
  {
    run_log() << "Sorting the bands by energy_unit_set:\n";
  }
  sortOrbitalRecords(&OrbitalRecord::MeanEnergy, &OrbitalRecord::KpointIndex, &OrbitalRecord::OrbitalNumber, bandOrdering, OrderedBands);

  std::vector<int> groundOcc(orbCapacity);
  int N_ground_orbs = orbitalPerSet;
  int occupiedCount(0);
  for (int ti = 0; ti < OrderedBands.size(); ti++)
  {
    if (occupiedCount < N_ground_orbs)
    {
      if (OrderedBands[ti].NeedsPairCopy && (N_ground_orbs - occupiedCount > 1))
      {
        occupiedCount += 2;
        groundOcc[ti] = 2;
      }
      else if ((OrderedBands[ti].NeedsPairCopy && (N_ground_orbs - occupiedCount == 1)) || !OrderedBands[ti].NeedsPairCopy)
      {
        occupiedCount += 1;
        groundOcc[ti] = 1;
      }
    }
  }
  if (occupancy_mode == "energy_unit_set")
  {
    run_log() << "  Occupying bands based on energy in mode " << (Occ.size() > 0 ? "\"raised_fill\"" : "\"lowest_fill\"")
              << std::endl;
    std::vector<int> VacatedOrbs(0, 0);
    std::vector<int> NewlyOccupied(0, 0);
    for (int ien = 0; ien < Occ.size(); ien++)
    {
      if (Occ[ien] < 0)
        VacatedOrbs.push_back(-Occ[ien]);
      else if (Occ[ien] > 0)
        NewlyOccupied.push_back(Occ[ien]);
    }
    if (NewlyOccupied.size() - VacatedOrbs.size() != 0)
    {
      run_log() << "need to add and remove same number of orbitals. " << NewlyOccupied.size() << " " << VacatedOrbs.size()
                << std::endl;
      RUN_ABORT("ChangedOccupations");
    }
    std::vector<int> OccChange(orbCapacity, 0);
    for (int i = 0; i < VacatedOrbs.size(); i++)
      OccChange[VacatedOrbs[i] - 1] -= 1;
    for (int i = 0; i < NewlyOccupied.size(); i++)
      OccChange[NewlyOccupied[i] - 1] += 1;
    std::vector<int> FinalOcc(OrderedBands.size(), 0);
    int doi(0);
    for (int i = 0; i < FinalOcc.size(); i++)
    {
      if (OrderedBands[i].NeedsPairCopy)
      {
        FinalOcc[i] = groundOcc[i] + OccChange[doi++];
        FinalOcc[i] += OccChange[doi++];
      }
      else
        FinalOcc[i] = groundOcc[i] + OccChange[doi++];
    }
    std::vector<OrbitalRecord> PermutedBands;
    std::vector<OrbitalRecord> DroppedBands;
    for (int i = 0; i < FinalOcc.size(); i++)
    {
      if (FinalOcc[i] == 2)
      {
        OrderedBands[i].NeedsPairCopy = true;
        PermutedBands.push_back(OrderedBands[i]);
      }
      else if (FinalOcc[i] == 1)
      {
        OrderedBands[i].NeedsPairCopy = false;
        PermutedBands.push_back(OrderedBands[i]);
      }
      else if (FinalOcc[i] == 0)
      {
        OrderedBands[i].NeedsPairCopy = false;
        DroppedBands.push_back(OrderedBands[i]);
      }
      else
      {
        run_log() << " Trying to add the same orbital (" << i << ") less than zero or more than 2 times." << std::endl;
        RUN_ABORT("Sorting Excitation");
      }
    }
    PermutedBands.insert(PermutedBands.end(), DroppedBands.begin(), DroppedBands.end());
    OrderedBands = PermutedBands;
  }
  else if (occupancy_mode == "band_entry")
  {
    run_log() << "  Occupying bands based on (ti,bi) data." << std::endl;
    if (Occ.size() != hole_pair_count * 4)
    {
      run_log() << " Need Occ = pairs*4. Occ is (ti,bi) of removed, then added." << std::endl;
      run_log() << Occ.size() << " " << hole_pair_count << std::endl;
      RUN_ABORT("ChangedOccupations");
    }
    int cnt(0);
    for (int ien = 0; ien < OrderedBands.size(); ien++)
    {
      if ((Occ[cnt] == OrderedBands[ien].KpointIndex) && (Occ[cnt + 1] == OrderedBands[ien].OrbitalNumber))
      {
        if (!(cnt < hole_pair_count * 2)) {
          groundOcc[ien] += 1;
          run_log() << "adding orbital " << ien << std::endl;
          cnt += 2;
        } else {
          groundOcc[ien] -= 1;
          cnt += 2;
          run_log() << "removing orbital " << ien << std::endl;
        }
      }
    }
    std::vector<OrbitalRecord> PermutedBands;
    std::vector<OrbitalRecord> DroppedBands;
    for (int i = 0; i < OrderedBands.size(); i++)
    {
      if (groundOcc[i] == 2)
      {
        OrderedBands[i].NeedsPairCopy = true;
        PermutedBands.push_back(OrderedBands[i]);
      }
      else if (groundOcc[i] == 1)
      {
        OrderedBands[i].NeedsPairCopy = false;
        PermutedBands.push_back(OrderedBands[i]);
      }
      else if (groundOcc[i] == 0)
      {
        OrderedBands[i].NeedsPairCopy = false;
        DroppedBands.push_back(OrderedBands[i]);
      }
      else
      {
        run_log() << " Trying to add the same orbital (" << i << ") less than zero or more than 2 times." << std::endl;
        RUN_ABORT("Sorting Excitation");
      }
    }
    PermutedBands.insert(PermutedBands.end(), DroppedBands.begin(), DroppedBands.end());
    OrderedBands = PermutedBands;
  }
  int orbCursor        = 0;
  int orbs_filled = 0;
  while (orbs_filled < orbitalPerSet)
  {
    if (OrderedBands[orbCursor].NeedsPairCopy)
      orbs_filled += 2;
    else
      orbs_filled++;
    orbCursor++;
  }
  run_log() << "We will read " << orbCursor << " distinct complex-valued orbitals from h5." << std::endl;
  return orbCursor;
}

}
