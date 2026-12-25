#include "UsplineSetBuilder.h"
#include "MiscTools/StringHelpers.hpp"
#include <array>
#include <string_view>
#include "CoreData/AttributeCollection.h"
#include "Transport/CollectiveOps.h"
#include <Transport/UniformAbortError.h>
#include "MCWaveFunctions/SplineSetFactory/SplineCoefReader.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include <PlatformChooser.hpp>
#include "CPU/unit_phase.h"
#include "CPU/VECTORIZED/vector_math.hpp"
#include "MiscTools/StopWatch.h"
#include "ParticleCommon/RandomFiller.h"
#include "uspline_helper.hpp"
#include "SplineOrbitalSet.h"
#include "SplineCoefficientReader.h"
#include "BlendRepSetLoader.h"
#include <array>
#include <string_view>

namespace simlib
{

UsplineSetBuilder::UsplineSetBuilder(ParticleSystem& p, const ParticleSetDict& walker_particle_sets, MpiContext& comm, xmlNodePtr cur)
    : OrbitalSetBuilder("spline", comm, "UsplineSetBuilder"),
      ParticleSetRegistry(walker_particle_sets),
      TargetParticle(p),
      ConfigNode(cur),
      BandCount(0),
      ElectronTotal(0),
      SpinCount(0),
      NumKvecs(0),
      GridScale(1.0),
      GridExtent(0, 0, 0),
      current_twist_(-1),
      PrevSpinSet(-1),
      ReadOrbitalCount(-1),
      applyRotations(false)
{
  MatchTolerance = 10 * std::numeric_limits<float>::epsilon();
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      TileTransform(i, j) = 0;

  orbital_info_store.clear();
  orbital_info_store.resize(p.species_total());

  SpinBandLists.resize(p.species_total());
}

template<typename T>
inline FixedVector<T, 3> NearestLatticeShift(const FixedVector<T, 3>& k_twist)
{ return FixedVector<T, 3>(round(k_twist[0] - 1.0e-6), round(k_twist[1] - 1.0e-6), round(k_twist[2] - 1.0e-6)); }

template<typename T>
inline FixedVector<T, 3> WrapToUnitCell(const FixedVector<T, 3>& k_twist)
{ return k_twist - NearestLatticeShift(k_twist); }


UsplineSetBuilder::~UsplineSetBuilder() { TRACE_MEMORY("UsplineSetBuilder::~UsplineSetBuilder"); }


bool UsplineSetBuilder::VerifySupercellMatch()
{
  double gauss_step = 0.0;
  for (int i = 0; i < CORE_DIM; i++)
    for (int j = 0; j < CORE_DIM; j++)
    {
      double largest_mag =
          std::max(std::abs(TiledLattice(i, j)), static_cast<double>(std::abs(TargetParticle.cellLattice().R(i, j))));
      if (largest_mag > MatchTolerance)
        gauss_step = std::max(gauss_step, std::abs(TiledLattice(i, j) - TargetParticle.cellLattice().R(i, j)) / largest_mag);
    }

  if (gauss_step > MatchTolerance)
  {
    std::ostringstream o;
    o.setf(std::ios::scientific, std::ios::floatfield);
    o.precision(6);
    o << "UsplineSetBuilder::LoadOrbitalMetadata_Hdf5 \n" << "Mismatched supercell lattices.\n";
    o << " Lattice in the orbital file " << std::endl;
    o << TiledLattice << std::endl;
    o << " Lattice in xml" << std::endl;
    o << TargetParticle.cellLattice().R << std::endl;
    o << " Difference " << std::endl;
    o << TiledLattice - TargetParticle.cellLattice().R << std::endl;
    o << " Max relative error = " << gauss_step << std::endl;
    o << " Tolerance      = " << MatchTolerance << std::endl;
    run_error_stream() << o.str();
    return false;
  }
  return true;
}

void UsplineSetBuilder::ShareOrbitalMetadata()
{
  if (mpiContext.size() == 1)
    return;
  int ionTypeTotal         = AtomTypes.size();
  int densityGvecCount = TargetParticle.DensityMillerIndices.size();
  PackedBuffer<double> latticereal;
  PackedBuffer<int> scalarint;
  scalarint.add(FormatVersion.begin(), FormatVersion.end());
  latticereal.add(PeriodicCell.begin(), PeriodicCell.end());
  latticereal.add(ReciprocalVectors.begin(), ReciprocalVectors.end());
  latticereal.add(TiledLattice.begin(), TiledLattice.end());
  latticereal.add(CellInverse.begin(), CellInverse.end());
  scalarint.add(BandCount);
  scalarint.add(ElectronTotal);
  scalarint.add(SpinCount);
  scalarint.add(NumKvecs);
  scalarint.add(ionTypeTotal);
  scalarint.add(densityGvecCount);
  scalarint.add(DerivsAvailable);
  mpiContext.broadcastFromRoot(latticereal);
  mpiContext.broadcastFromRoot(scalarint);
  if (mpiContext.rank())
  {
    latticereal.rewind();
    scalarint.rewind();
    scalarint.get(FormatVersion.begin(), FormatVersion.end());
    latticereal.get(PeriodicCell.begin(), PeriodicCell.end());
    latticereal.get(ReciprocalVectors.begin(), ReciprocalVectors.end());
    latticereal.get(TiledLattice.begin(), TiledLattice.end());
    latticereal.get(CellInverse.begin(), CellInverse.end());
    scalarint.get(BandCount);
    scalarint.get(ElectronTotal);
    scalarint.get(SpinCount);
    scalarint.get(NumKvecs);
    scalarint.get(ionTypeTotal);
    scalarint.get(densityGvecCount);
    scalarint.get(DerivsAvailable);
    TargetParticle.DensityMillerIndices.resize(densityGvecCount);
    TargetParticle.Density_Fourier.resize(densityGvecCount);
  }
  if (AtomTypes.size() != ionTypeTotal)
  {
    AtomTypes.resize(ionTypeTotal);
    AtomPositions.resize(ionTypeTotal);
  }
  PackedBuffer<double> ionreal;
  PackedBuffer<int> ionint;
  for (int i = 0; i < ionTypeTotal; ++i)
    ionint.add(AtomTypes[i]);
  ionreal.add(&AtomPositions[0][0], &AtomPositions[0][0] + CORE_DIM * ionTypeTotal);
  if (unit_cell_kpoints.size() != NumKvecs)
    unit_cell_kpoints.resize(NumKvecs);
  ionreal.add(&unit_cell_kpoints[0][0], &unit_cell_kpoints[0][0] + CORE_DIM * NumKvecs);

  assert(densityGvecCount == TargetParticle.DensityMillerIndices.size());
  assert(densityGvecCount == TargetParticle.Density_Fourier.size());
  if (densityGvecCount > 0)
  {
    ionint.add(&(TargetParticle.DensityMillerIndices[0][0]),
                 &(TargetParticle.DensityMillerIndices[0][0]) + densityGvecCount * CORE_DIM);
    ionreal.add(&(TargetParticle.Density_Fourier[0]), &(TargetParticle.Density_Fourier[0]) + densityGvecCount);
  }
  mpiContext.broadcastFromRoot(ionreal);
  mpiContext.broadcastFromRoot(ionint);
  if (mpiContext.rank())
  {
    ionreal.rewind();
    ionint.rewind();
    for (int i = 0; i < ionTypeTotal; ++i)
      ionint.get(AtomTypes[i]);
    ionreal.get(&AtomPositions[0][0], &AtomPositions[0][0] + CORE_DIM * ionTypeTotal);
    ionreal.get(&unit_cell_kpoints[0][0], &unit_cell_kpoints[0][0] + CORE_DIM * NumKvecs);
    if (densityGvecCount > 0)
    {
      ionint.get(&(TargetParticle.DensityMillerIndices[0][0]),
                   &(TargetParticle.DensityMillerIndices[0][0]) + densityGvecCount * CORE_DIM);
      ionreal.get(&(TargetParticle.Density_Fourier[0]), &(TargetParticle.Density_Fourier[0]) + densityGvecCount);
    }
  }
  PackedBuffer<double> contentBytes;
  PackedBuffer<int> centerint;
  mpiContext.broadcastFromRoot(contentBytes);
  mpiContext.broadcastFromRoot(centerint);
  AtomCenterData.resize(ionTypeTotal);
  Tiled2Unit.resize(SourceParticle->R.size());
  contentBytes.add(AtomCenterData.smooth_start_radius.begin(), AtomCenterData.smooth_start_radius.end());
  contentBytes.add(AtomCenterData.exclusive_radius.begin(), AtomCenterData.exclusive_radius.end());
  contentBytes.add(AtomCenterData.min_spacing.begin(), AtomCenterData.min_spacing.end());
  contentBytes.add(AtomCenterData.spline_radius.begin(), AtomCenterData.spline_radius.end());
  centerint.add(Tiled2Unit.begin(), Tiled2Unit.end());
  centerint.add(AtomCenterData.max_l.begin(), AtomCenterData.max_l.end());
  centerint.add(AtomCenterData.SpeciesIndex.begin(), AtomCenterData.SpeciesIndex.end());
  centerint.add(AtomCenterData.spline_npoints.begin(), AtomCenterData.spline_npoints.end());
  mpiContext.broadcastFromRoot(contentBytes);
  mpiContext.broadcastFromRoot(centerint);
  if (mpiContext.rank())
  {
    contentBytes.rewind();
    centerint.rewind();
    contentBytes.get(AtomCenterData.smooth_start_radius.begin(), AtomCenterData.smooth_start_radius.end());
    contentBytes.get(AtomCenterData.exclusive_radius.begin(), AtomCenterData.exclusive_radius.end());
    contentBytes.get(AtomCenterData.min_spacing.begin(), AtomCenterData.min_spacing.end());
    contentBytes.get(AtomCenterData.spline_radius.begin(), AtomCenterData.spline_radius.end());
    centerint.get(Tiled2Unit.begin(), Tiled2Unit.end());
    centerint.get(AtomCenterData.max_l.begin(), AtomCenterData.max_l.end());
    centerint.get(AtomCenterData.SpeciesIndex.begin(), AtomCenterData.SpeciesIndex.end());
    centerint.get(AtomCenterData.spline_npoints.begin(), AtomCenterData.spline_npoints.end());
    for (int i = 0; i < ionTypeTotal; i++)
      AtomCenterData.ion_coords[i] = AtomPositions[i];
  }
}


void UsplineSetBuilder::ReplicateIonsInCell()
{
  SourceParticle->getUnitCellLattice().set(PeriodicCell);

  for (int j = 0; j < AtomPositions.size(); ++j)
    AtomPositions[j] = WrapToUnitCell(SourceParticle->getUnitCellLattice().toLattice(AtomPositions[j]));

  AtomPositions.resize(SourceParticle->particleCount());
  AtomTypes.resize(SourceParticle->particleCount());
  std::copy(SourceParticle->R.begin(), SourceParticle->R.end(), AtomPositions.begin());
  std::copy(SourceParticle->SpeciesIndex.begin(), SourceParticle->SpeciesIndex.end(), AtomTypes.begin());


}


bool UsplineSetBuilder::AreKvecsPaired(PointVec a, PointVec b) const
{
  bool pair = true;
  for (int n = 0; n < CORE_DIM; n++)
  {
    double d = a[n] + b[n];
    if (std::abs(d - round(d)) > MatchTolerance)
      pair = false;
  }
  return pair;
}

void UsplineSetBuilder::GroupTwistsBySupercell(const int requested_twist_index, const FixedVector<double, CORE_DIM>& twist_request)
{
  FullTensor<double, 3> S;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      S(i, j) = (double)TileTransform(i, j);

  const int num_prim_kvecs = unit_cell_kpoints.size();

  std::vector<PointVec> superCellFracs;
  std::vector<int>
      superGroupMap;
  {
    for (int ki = 0; ki < num_prim_kvecs; ki++)
    {
      PointVec cellKvec  = unit_cell_kpoints[ki];
      PointVec superKvec = dot(S, cellKvec);
      PointVec kp         = BaseCell.frac_k_to_cart(cellKvec);
      PointVec ks         = TiledCell.frac_k_to_cart(superKvec);
      if (dot(ks - kp, ks - kp) > 1.0e-6)
      {
        run_error_stream() << "Primitive and super k-anchor_points do not agree.  Error in coding.\n";
        RUN_ABORT("UsplineSetBuilder::GroupTwistsBySupercell");
      }
      PointVec scale_factor = WrapToUnitCell(superKvec);
      bool found = false;
      for (int j = 0; j < superCellFracs.size(); j++)
      {
        PointVec gauss_step = scale_factor - superCellFracs[j];
        if (dot(gauss_step, gauss_step) < 1.0e-6)
        {
          found = true;
          superGroupMap.push_back(j);
        }
      }
      if (!found)
      {
        superGroupMap.push_back(superCellFracs.size());
        superCellFracs.push_back(scale_factor);
      }
    }
    assert(superGroupMap.size() == num_prim_kvecs);
  }

  const int numSuperKvecs = superCellFracs.size();
  {
    run_log() << "Found " << numSuperKvecs << " distinct supercell twist" << (numSuperKvecs > 1 ? "s" : "")
              << " based on " << num_prim_kvecs << " primitive cell k-point" << (num_prim_kvecs > 1 ? "s" : "")
              << std::endl;
    if (mpiContext.rank() == 0)
    {
      int irred_kvec_total(0);
      for (int si = 0; si < numSuperKvecs; si++)
      {
        std::array<char, 1000> buf;
        int length = std::snprintf(buf.data(), buf.size(), "Super k_twist #%d:  [ %9.5f %9.5f %9.5f ]\n", si,
                                   superCellFracs[si][0], superCellFracs[si][1], superCellFracs[si][2]);
        if (length < 0)
          throw std::runtime_error("Error converting Super twist to a string");
        run_log() << std::string_view(buf.data(), length);
        run_log().flush();
      }
    }
  }

  std::vector<std::vector<int>> superGroups;
  {
    superGroups.resize(numSuperKvecs);
    for (int ki = 0; ki < num_prim_kvecs; ki++)
      superGroups[superGroupMap[ki]].push_back(ki);
  }

  {
    std::function lookup_super_kvec = [&](const FixedVector<double, CORE_DIM>& k_twist) {
      int match_slot  = -1;
      PointVec targetFrac = WrapToUnitCell(k_twist);
      float eps      = 1e-5;
      for (int si = 0; si < numSuperKvecs; si++)
      {
        PointVec fracDelta = targetFrac - superCellFracs[si];
        if (dot(fracDelta, fracDelta) < eps)
          match_slot = si;
      }

      if (match_slot < 0)
      {
        throw UniformAbortError(renderFormatted("GroupTwistsBySupercell. Input twist [ %9.5f %9.5f %9.5f] not found in the "
                                                   "list of super twists above.\n",
                                                   k_twist[0], k_twist[1], k_twist[2]));
      }
      return match_slot;
    };

    if (twist_request[0] > TWIST_UNSET || twist_request[1] > TWIST_UNSET || twist_request[2] > TWIST_UNSET)
    {
      if (requested_twist_index != TWISTNUM_UNSET)
        run_warning() << "twist attribute exists. phase_index attribute ignored. "
                         "To prevent this message, remove phase_index from input."
                      << std::endl;

      current_twist_ = lookup_super_kvec(twist_request);
    }
    else if (requested_twist_index != TWISTNUM_UNSET)
    {
      run_warning() << "twist attribute does't exist but phase_index attribute was found. "
                    << "This is potentially ambiguous. Specifying twist attribute is preferred." << std::endl;
      if (requested_twist_index < 0 || requested_twist_index >= numSuperKvecs)
      {
        std::ostringstream msg;
        msg << "GroupTwistsBySupercell. phase_index input value " << requested_twist_index << " is outside the acceptable range [0, "
            << numSuperKvecs << ")." << std::endl;
        throw UniformAbortError(msg.str());
      }
      current_twist_ = requested_twist_index;
    }
    else
    {
      run_log() << "twist attribte does't exist. Set Gamma point." << std::endl;
      current_twist_ = lookup_super_kvec({0, 0, 0});
    }

    assert(current_twist_ >= 0 && current_twist_ < numSuperKvecs);

    std::array<char, 1000> buf;
    int length = std::snprintf(buf.data(), buf.size(), "  Using supercell twist %d:  [ %9.5f %9.5f %9.5f]", current_twist_,
                               superCellFracs[current_twist_][0], superCellFracs[current_twist_][1], superCellFracs[current_twist_][2]);
    if (length < 0)
      throw std::runtime_error("Error converting supercell twist to a string");
    run_log() << std::string_view(buf.data(), length) << std::endl;
  }

  TargetParticle.setTwistVector(superCellFracs[current_twist_]);
#ifndef MC_COMPLEX
  for (int dim = 0; dim < CORE_DIM; dim++)
  {
    double t = 2.0 * superCellFracs[current_twist_][dim];
    if (std::abs(t - round(t)) > MatchTolerance * 100)
    {
      run_error_stream() << "Cannot use this super twist with real wavefunctions.\n"
                  << "Please recompile with MC_COMPLEX=1.\n";
      RUN_ABORT("UsplineSetBuilder::GroupTwistsBySupercell");
    }
  }
#endif
  const int numKvecsNeeded = std::abs(det(TileTransform));
  for (int si = 0; si < numSuperKvecs; si++)
  {
    if (superGroups[si].size() != numKvecsNeeded)
    {
      std::array<char, 1000> buf;
      int length = std::snprintf(buf.data(), buf.size(), "Super twist %d should own %d k-anchor_points, but owns %d.\n", si,
                                 numKvecsNeeded, static_cast<int>(superGroups[si].size()));
      if (length < 0)
        throw std::runtime_error("Error generating Super twist string");
      run_error_stream() << std::string_view(buf.data(), length);
      if (si != current_twist_)
        continue;
      RUN_ABORT("UsplineSetBuilder::GroupTwistsBySupercell");
    }
    int N = superGroups[si].size();
    for (int i = 0; i < N; i++)
    {
      PointVec cellKvec_i  = unit_cell_kpoints[superGroups[si][i]];
      PointVec superKvec_i = dot(S, cellKvec_i);
      PointVec superShift_i   = NearestLatticeShift(superKvec_i);
      for (int j = i + 1; j < N; j++)
      {
        PointVec cellKvec_j  = unit_cell_kpoints[superGroups[si][j]];
        PointVec superKvec_j = dot(S, cellKvec_j);
        PointVec superShift_j   = NearestLatticeShift(superKvec_j);
        if (dot(superShift_i - superShift_j, superShift_i - superShift_j) < 1.0e-6)
        {
          run_error_stream() << "Identical k-anchor_points detected in super twist set " << si << std::endl;
          RUN_ABORT_TRACE(__FILE__, __LINE__, "GroupTwistsBySupercell");
        }
      }
    }
  }
  run_log().flush();
  SelectedTwists.clear();
  for (int i = 0; i < superGroups[current_twist_].size(); i++)
    SelectedTwists.push_back(superGroups[current_twist_][i]);
  UniqueTwists.clear();
#ifndef MC_COMPLEX
  std::vector<int> duplicateIdx;
  for (int i = 0; i < SelectedTwists.size(); i++)
  {
    int ti          = SelectedTwists[i];
    PointVec kvec_i = unit_cell_kpoints[ti];
    bool is_unique   = true;
    for (int j = i + 1; j < SelectedTwists.size(); j++)
    {
      int tj          = SelectedTwists[j];
      PointVec kvec_j = unit_cell_kpoints[tj];
      PointVec sum     = kvec_i + kvec_j;
      PointVec gauss_step    = kvec_i - kvec_j;
      if (AreKvecsPaired(kvec_i, kvec_j))
        is_unique = false;
    }
    if (is_unique)
      UniqueTwists.push_back(ti);
    else
      duplicateIdx.push_back(ti);
  }
  NeedsPairCopy.resize(UniqueTwists.size());
  for (int i = 0; i < UniqueTwists.size(); i++)
  {
    NeedsPairCopy[i] = false;
    int ti           = UniqueTwists[i];
    PointVec kvec_i  = unit_cell_kpoints[ti];
    for (int j = 0; j < duplicateIdx.size(); j++)
    {
      int tj          = duplicateIdx[j];
      PointVec kvec_j = unit_cell_kpoints[tj];
      if (AreKvecsPaired(kvec_i, kvec_j))
        NeedsPairCopy[i] = true;
    }
    if (mpiContext.rank() == 0)
    {
      std::array<char, 1000> buf;
      int length = std::snprintf(buf.data(), buf.size(), "Using %d copies of twist angle [%6.3f, %6.3f, %6.3f]\n",
                                 NeedsPairCopy[i] ? 2 : 1, kvec_i[0], kvec_i[1], kvec_i[2]);
      if (length < 0)
        throw std::runtime_error("Error generating string");
      run_log() << std::string_view(buf.data(), length);
      run_log().flush();
    }
  }
  use_real_tables_ = true;
  for (int i = 0; i < UniqueTwists.size(); i++)
  {
    int ti        = UniqueTwists[i];
    PointVec k_twist = unit_cell_kpoints[ti];
    for (int j = 0; j < CORE_DIM; j++)
      if (std::abs(k_twist[j] - 0.0) > MatchTolerance && std::abs(k_twist[j] - 0.5) > MatchTolerance &&
          std::abs(k_twist[j] + 0.5) > MatchTolerance)
        use_real_tables_ = false;
  }
  if (use_real_tables_ && (UniqueTwists.size() > 1))
  {
    run_log() << "***** Use of real orbitals is possible, but not currently implemented\n"
              << "      with more than one twist angle.\n";
    use_real_tables_ = false;
  }
  if (use_real_tables_)
    run_log() << "Using real splines.\n";
  else
    run_log() << "Using complex splines.\n";
#else
  UniqueTwists.resize(SelectedTwists.size());
  NeedsPairCopy.resize(SelectedTwists.size());
  for (int i = 0; i < SelectedTwists.size(); i++)
  {
    UniqueTwists[i] = SelectedTwists[i];
    NeedsPairCopy[i]  = false;
  }
  use_real_tables_ = false;
#endif
}


void UsplineSetBuilder::AssignBandOccupation(int spin_component, int bandOrdering, int orbitalPerSet, bool bypassValidation)
{
  if (spin_component >= SpinCount && !bypassValidation)
  {
    std::ostringstream msg;
    msg << "To developer: User is requesting for orbitals in an invalid spin group " << spin_component
        << ". WritePos h5 file only contains spin groups " << "[0.." << SpinCount - 1 << "]." << std::endl;
    msg << "To user: Orbital H5 file contains no spin down data and is appropriate only for spin unpolarized "
           "calculations. "
        << "If this is your intent, please replace 'spin_slot=1' with 'spin_slot=0' in the input file."
        << std::endl;
    throw UniformAbortError(msg.str());
  }

  std::string caught_exception_text;
  try
  {
    if (mpiContext.rank() == 0)
      UniqueOrbitalCount = AssignBandOccupation_Hdf5(OrbitalFile, spin_component, bandOrdering, orbitalPerSet, *SpinBandLists[spin_component]);
  }
  catch (std::exception& e)
  {
    UniqueOrbitalCount = 0;
    caught_exception_text       = e.what();
  }

  mpiContext.broadcastFromRoot(UniqueOrbitalCount);
  if (UniqueOrbitalCount == 0)
  {
    mpiContext.broadcastFromRoot(caught_exception_text);
    throw UniformAbortError(caught_exception_text);
  }

  shareBandList(*SpinBandLists[spin_component]);
}

void UsplineSetBuilder::shareBandList(std::vector<OrbitalRecord>& ordered_bands) const
{
  const bool root = mpiContext.rank() == 0;
  int band_quantity      = ordered_bands.size();
  mpiContext.broadcastFromRoot(band_quantity);

  PackedBuffer<CORE_PRECISION_FULL> bandpack(band_quantity * 4);

  if (root)
  {
    bandpack.rewind();
    for (int i = 0; i < ordered_bands.size(); ++i)
    {
      bandpack.put(ordered_bands[i].KpointIndex);
      bandpack.put(ordered_bands[i].OrbitalNumber);
      bandpack.put(ordered_bands[i].MeanEnergy);
      bandpack.put(ordered_bands[i].NeedsPairCopy);
    }
  }

  mpiContext.broadcastFromRoot(bandpack);

  if (!root)
  {
    ordered_bands.resize(band_quantity);
    bandpack.rewind();
    for (int i = 0; i < ordered_bands.size(); ++i)
    {
      bandpack.get(ordered_bands[i].KpointIndex);
      bandpack.get(ordered_bands[i].OrbitalNumber);
      bandpack.get(ordered_bands[i].MeanEnergy);
      bandpack.get(ordered_bands[i].NeedsPairCopy);
    }
  }
}

}

namespace simlib
{
std::unique_ptr<ORBITALSet> UsplineSetBuilder::createOrbitalSetFromXML(const xmlNodePtr cur)
{
  std::string orbital_set_name;
  int orbitalPerSet = 0;
  int bandOrdering(1);
  int spinChannelIndex       = 0;
  bool bypassValidation   = false;
  int requested_twist_index = TWISTNUM_UNSET;
  FixedVector<double, CORE_DIM> twist_request(TWIST_UNSET);

  std::string ionSetLabel;
  std::string orbital_precision("double");
  std::string truncate("no");
  std::string hybrid_mode;
  std::string skip_validation("no");

  ScopedWallTimer orbital_timer_scope(allocGlobalTimer("uspline::CreateSPOSetFromXML", timer_level_mid));

  {
    FixedVector<int, CORE_DIM> Legacy_tile_dims;
    CoreAttributeSet root_attrs;
    root_attrs.add(OrbitalFilePath, "href");
    root_attrs.add(Legacy_tile_dims, "tile", {}, TagPolicy::RETIRED);
    root_attrs.add(bandOrdering, "sort");
    root_attrs.add(TileTransform, "cell_tiling");
    root_attrs.add(requested_twist_index, "phase_index");
    root_attrs.add(twist_request, "k_twist");
    root_attrs.add(ionSetLabel, "emitter");
    root_attrs.add(GridScale, "grid_scale");
    root_attrs.add(hybrid_mode, "hybridrep", {"no", "yes"});
    root_attrs.add(orbital_precision, "precision");
    root_attrs.add(truncate, "truncate");
    root_attrs.add(skip_validation, "skip_validation");
    root_attrs.put(ConfigNode);

    CoreAttributeSet a;
    a.add(orbitalPerSet, "orbitals_in_set", {0}, TagPolicy::RETIRED);
    a.add(orbitalPerSet, "size");
    a.add(spinChannelIndex, "spin_slot");
    a.add(spinChannelIndex, "group");
    a.add(orbital_set_name, "name");
    a.add(orbital_set_name, "id", {}, TagPolicy::OBSOLETE);
    a.put(cur);
  }

  if (skip_validation == "yes")
    bypassValidation = true;

  if (orbitalPerSet < 1)
    throw UniformAbortError("Non-positive orbital set size! Please correct attribute \"size\".");

  auto pit(ParticleSetRegistry.find(ionSetLabel));
  if (pit == ParticleSetRegistry.end())
    throw UniformAbortError("Uspline needs the emitter particle set");
  else
    SourceParticle = pit->second.get();

  const std::vector<int> prev_occupation(Occ);
  Occ.resize(0, 0);

  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "orbital_fill_mode")
    {
      std::string occ_scheme("lowest_fill");
      occupancy_mode          = "energy_unit_set";
      hole_pair_count = 0;
      CoreAttributeSet attributeReader;
      attributeReader.add(occ_scheme, "mode");
      attributeReader.add(spinChannelIndex, "spin_slot");
      attributeReader.add(occupancy_mode, "format");
      attributeReader.add(hole_pair_count, "index_pairs");
      attributeReader.put(xml_element_node);
      if (occ_scheme == "raised_fill")
        loadArrayContent(Occ, xml_element_node);
      else if (occ_scheme != "lowest_fill")
        throw UniformAbortError("UsplineSetBuilder::createOrbitalSet Only ground state occupation "
                                      "currently supported in UsplineSetBuilder.");
    }
  });

  if (OrbitalSetTable.size() == 0 && spinChannelIndex != 0)
    throw UniformAbortError("The first SPO set must have spin_slot=\"0\"");

  if (spinChannelIndex >= TargetParticle.species_total() || spinChannelIndex < 0)
    throw UniformAbortError(
        "spin_slot must be non-negative and smaller than number of groups in target particle set.");

  OrbitalSetKey orbSetKey(OrbitalFilePath, spinChannelIndex, orbitalPerSet);
  const auto iter = OrbitalSetTable.find(orbSetKey);
  if ((iter != OrbitalSetTable.end()) && (Occ == prev_occupation))
    run_warning() << "!!!!!!! Identical SPOSets are detected by UsplineSetBuilder! "
                     "Implicit sharing one ORBITALSet for spin-up and spin-down electrons has been removed. "
                     "Each determinant creates its own ORBITALSet with dedicated memory for spline control values. "
                     "To avoid increasing the memory footprint of spline control values, "
                     "create a single SPOset outside the determinant set using 'orbitalset_collection' "
                     "and reference it by name on the determinant line."
                  << std::endl;

  if (SpinBandLists[spinChannelIndex] == 0)
    SpinBandLists[spinChannelIndex] = std::make_unique<std::vector<OrbitalRecord>>();

  if (spinChannelIndex == 0)
    configure_orbital_meta(orbitalPerSet, requested_twist_index, twist_request, bypassValidation);

  StopWatch stage_timer;
  stage_timer.reset_clock();
  AssignBandOccupation(spinChannelIndex, bandOrdering, orbitalPerSet, bypassValidation);
  if (spinChannelIndex == 0)
    ReplicateIonsInCell();

  if (!LoadGvecs_Hdf5())
    throw UniformAbortError("Failed to load g-vectors.");

  const bool use_float_coefs = (orbital_precision == "source_spline" || orbital_precision == "float");
  run_summary() << "    Using " << (use_float_coefs ? "source_spline" : "double") << " precision B-spline control values."
                << std::endl;

  const bool use_hybrid_mode = hybrid_mode == "yes";
  run_summary() << "    Using " << (use_hybrid_mode ? "hybrid" : "regular 3D cublic B-spline")
                << " orbital representation." << std::endl;

  if (truncate == "yes")
    throw UniformAbortError(
        "The 'truncate' feature of spline SPO has been removed. Please use hybrid orbital representation.");

  if (!MixedSplineLoader)
  {
    if (use_hybrid_mode)
      if (use_float_coefs)
        MixedSplineLoader = std::make_unique<BlendRepSetLoader<float>>(this, !use_real_tables_);
      else
        MixedSplineLoader = std::make_unique<BlendRepSetLoader<double>>(this, !use_real_tables_);
    else if (use_float_coefs)
      MixedSplineLoader = std::make_unique<SplineCoefficientReader<float>>(this, !use_real_tables_);
    else
      MixedSplineLoader = std::make_unique<SplineCoefficientReader<double>>(this, !use_real_tables_);
  }

  MixedSplineLoader->applyCommonOptions(ConfigNode);
  auto OrbitalSplineSet =
      MixedSplineLoader->build_orbital_set(orbital_set_name, spinChannelIndex, readPlacementAttrs(cur), orbitalPerSet);
  if (!OrbitalSplineSet)
    throw UniformAbortError("Failed to create ORBITALSet*");
  run_log() << "Time spent in creating B-spline SPOs " << stage_timer.elapsed() << " sec" << std::endl;
  OrbitalSplineSet->finishConstruction();
  OrbitalSetTable[orbSetKey] = OrbitalSplineSet.get();
  return OrbitalSplineSet;
}

std::unique_ptr<ORBITALSet> UsplineSetBuilder::createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& set_input_spec)
{
  if (MixedSplineLoader == 0)
    throw UniformAbortError("UsplineSetExtended<T> cannot create a ORBITALSet");

  std::string orbital_set_name;
  int spinChannelIndex(0);
  CoreAttributeSet a;
  a.add(spinChannelIndex, "spin_slot");
  a.add(spinChannelIndex, "group");
  a.add(orbital_set_name, "name");
  a.add(orbital_set_name, "id", {}, TagPolicy::OBSOLETE);

  a.put(cur);

  int orbital_total = set_input_spec.top_index();
  OrbitalSetKey orbSetKey(OrbitalFilePath, spinChannelIndex, orbital_total);

  auto spline_handle =
      MixedSplineLoader->build_orbital_set(orbital_set_name, spinChannelIndex, readPlacementAttrs(cur), set_input_spec);
  if (spline_handle)
    OrbitalSetTable[orbSetKey] = spline_handle.get();
  return spline_handle;
}

SplineMemLayout UsplineSetBuilder::readPlacementAttrs(const xmlNodePtr cur) const
{
  SplineMemLayout pair_separation;
  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "coefs_mem")
    {
      CoreAttributeSet placement_attrs;
      placement_attrs.add(pair_separation.spread_ranks, "spread_ranks");
      placement_attrs.add(pair_separation.host_group_size, "shared_ranks");
      placement_attrs.add(pair_separation.device_group_size, "device_group_size");
      placement_attrs.put(xml_element_node);
    }
  });

  if (pair_separation.spread_ranks < 1)
    pair_separation.spread_ranks = 1;

  if (pair_separation.host_group_size < 1)
    pair_separation.host_group_size = 1;

  if (pair_separation.device_group_size < 1)
    pair_separation.device_group_size = 1;

  const int group_ranks = mpiContext.getRanksPerVirtualNode();
  if (group_ranks % (pair_separation.spread_ranks * pair_separation.host_group_size) > 0)
    throw std::runtime_error("The virtual node rank count (" + std::to_string(group_ranks) +
                             ") is not divisible by the matmul of spread_ranks (" +
                             std::to_string(pair_separation.spread_ranks) + ") and shared_ranks (" +
                             std::to_string(pair_separation.host_group_size) +
                             ") = " + std::to_string(pair_separation.spread_ranks * pair_separation.host_group_size) + ".");
  if (group_ranks % (pair_separation.spread_ranks * pair_separation.device_group_size) > 0)
    throw std::runtime_error("The virtual node rank count (" + std::to_string(group_ranks) +
                             ") is not divisible by the matmul of spread_ranks (" +
                             std::to_string(pair_separation.spread_ranks) + ") and device_group_size (" +
                             std::to_string(pair_separation.device_group_size) +
                             ") = " + std::to_string(pair_separation.spread_ranks * pair_separation.device_group_size) + ".");

  if (pair_separation.spread_ranks * pair_separation.host_group_size > 1 || pair_separation.spread_ranks * pair_separation.device_group_size > 1)
    run_log() << "  Virtual node rank count: " << group_ranks << std::endl;

  return pair_separation;
}

void UsplineSetBuilder::configure_orbital_meta(int orbitalPerSet,
                                       int requested_twist_index,
                                       const FixedVector<double, CORE_DIM>& twist_request,
                                       bool bypassValidation)
{

  StopWatch meta_timer;
  bool tileUnset = true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      tileUnset = tileUnset && (TileTransform(i, j) == 0);
  if (tileUnset)
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        TileTransform(i, j) = (i == j) ? 1 : 0;
  if (mpiContext.rank() == 0)
  {
    std::array<char, 1000> msg_buffer;
    int length =
        std::snprintf(msg_buffer.data(), msg_buffer.size(), "  TileTransform = \n [ %2d %2d %2d\n   %2d %2d %2d\n   %2d %2d %2d ]\n",
                      TileTransform(0, 0), TileTransform(0, 1), TileTransform(0, 2), TileTransform(1, 0), TileTransform(1, 1),
                      TileTransform(1, 2), TileTransform(2, 0), TileTransform(2, 1), TileTransform(2, 2));
    if (length < 0)
      throw std::runtime_error("Error converting TileTransform to a string");
    run_log() << std::string_view(msg_buffer.data(), length);
  }
  if (orbitalPerSet == 0)
    throw UniformAbortError(
        "UsplineSetBuilder::createOrbitalSet You must specify the number of orbitals in the input file.");
  else
    run_log() << "  Reading " << orbitalPerSet << " orbitals from HDF5 file.\n";

  meta_timer.reset_clock();
  if (mpiContext.rank() == 0)
    LoadOrbitalMetadata(bypassValidation);
  run_log() << "STOPWATCH  UsplineSetBuilder::LoadOrbitalMetadata " << meta_timer.elapsed() << std::endl;
  mpiContext.syncRanks();

  meta_timer.reset_clock();
  ShareOrbitalMetadata();
  run_log() << "STOPWATCH  UsplineSetBuilder::ShareOrbitalMetadata " << meta_timer.elapsed() << std::endl;
  run_log().flush();

  BaseCell.set(PeriodicCell);
  TiledCell.set(TiledLattice);

  GroupTwistsBySupercell(requested_twist_index, twist_request);
}

}

