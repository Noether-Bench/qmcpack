

#ifndef SIMLIB_USPLINE_SET_BUILDER_H
#define SIMLIB_USPLINE_SET_BUILDER_H

#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilder.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalRecord.h"
#include <filesystem>
#include <map>

#define COEFF_NORM_TOLERANCE 1e-6

class MpiContext;

namespace simlib
{
class SplineCoefReader;

struct SplineMemLayout
{
  int spread_ranks   = 1;
  int host_group_size   = 1;
  int device_group_size = 1;
};

struct Index3Compare
{
  bool operator()(const FixedVector<int, 3>& a, const FixedVector<int, 3>& b) const
  {
    if (a[0] > b[0])
      return false;
    if (a[0] < b[0])
      return true;
    if (a[1] > b[1])
      return false;
    if (a[1] < b[1])
      return true;
    if (a[2] > b[2])
      return false;
    if (a[2] < b[2])
      return true;
    return false;
  }
};
struct Index4Compare
{
  bool operator()(const FixedVector<int, 4>& a, const FixedVector<int, 4>& b) const
  {
    for (int i = 0; i < 4; i++)
    {
      if (a[i] > b[i])
        return false;
      if (a[i] < b[i])
        return true;
    }
    return false;
  }
};


struct OrbitalSetKey
{
  int SpinIndex;
  int FileOrbitalCount;
  std::filesystem::path FilePath;
  bool operator()(const OrbitalSetKey& a, const OrbitalSetKey& b) const
  {
    if (a.FilePath == b.FilePath)
    {
      if (a.SpinIndex == b.SpinIndex)
        return a.FileOrbitalCount < b.FileOrbitalCount;
      else
        return a.SpinIndex < b.SpinIndex;
    }
    else
      return a.FilePath < b.FilePath;
  }

  OrbitalSetKey(std::filesystem::path name, int spinChannelIndex, int orbitalPerSet)
      : SpinIndex(spinChannelIndex), FileOrbitalCount(orbitalPerSet), FilePath(std::move(name))
  {}
  OrbitalSetKey() = default;
};

class UsplineSetBuilder : public OrbitalSetBuilder
{
public:
  using ParticleSetDict      = std::map<std::string, const std::unique_ptr<ParticleSystem>>;
  using CellLatticeType = BravaisCell<ParticleSystem::ScalarReal, DIM>;

  const ParticleSetDict& ParticleSetRegistry;
  ParticleSystem& TargetParticle;
  ParticleSystem* SourceParticle;

  std::vector<std::unique_ptr<std::vector<OrbitalRecord>>> SpinBandLists;

  std::unique_ptr<SplineCoefReader> MixedSplineLoader;

  bool DerivsAvailable;
  xmlNodePtr ConfigNode;

  std::map<OrbitalSetKey, ORBITALSet*, OrbitalSetKey> OrbitalSetTable;

  UsplineSetBuilder(ParticleSystem& p, const ParticleSetDict& walker_particle_sets, MpiContext& comm, xmlNodePtr cur);

  ~UsplineSetBuilder() override;

  std::unique_ptr<ORBITALSet> createOrbitalSetFromXML(xmlNodePtr cur) override;

  std::unique_ptr<ORBITALSet> createOrbitalSet(xmlNodePtr cur, OrbitalSetInputInfo& set_input_spec) override;

  h5io_store OrbitalFile;
  std::filesystem::path OrbitalFilePath;
  FixedVector<int, 3> FormatVersion;
  std::string settingsGroup, atomsGroup, stateGroup;
  std::vector<int> Occ;
  void LoadOrbitalMetadata(bool bypassValidation = false);
  void LoadOrbitalMetadata_Hdf5(bool bypassValidation = false);
  void ShareOrbitalMetadata();
  bool VerifySupercellMatch();

  bool LoadGvecs_Hdf5();

  FullTensor<double, CORE_DIM> PeriodicCell, ReciprocalVectors, CellInverse, TiledLattice;
  CellLatticeType TiledCell, BaseCell, UnitCellInv;
  int BandCount, ElectronTotal, SpinCount, NumKvecs;
  int MaxGvecCount;
  double GridScale;
  WorkFloatType MatchTolerance;
  FixedVector<int, 3> GridExtent;
  std::vector<std::vector<FixedVector<int, 3>>> GVectorList;

  Vector<int> AtomTypes;
  Vector<FixedVector<double, CORE_DIM>> AtomPositions;
  std::vector<int> Tiled2Unit;

  int current_twist_;
  std::vector<FixedVector<double, CORE_DIM>> unit_cell_kpoints;
  FullTensor<int, CORE_DIM> TileTransform;
  std::vector<FixedVector<int, CORE_DIM>> EnabledTwists;
  std::vector<int> SelectedTwists, UniqueTwists;
  bool use_real_tables_;
  int UniqueOrbitalCount;
  std::vector<bool> NeedsPairCopy;
  std::map<FixedVector<int, CORE_DIM>, int, Index3Compare> TwistLookup;

  bool AreKvecsPaired(PointVec a, PointVec b) const;
  void ReplicateIonsInCell();
  void AssignBandOccupation(int spin_component, int bandOrdering, int orbitalPerSet, bool bypassValidation = false);

  struct CenterParams
  {
    std::vector<int> max_l, spline_npoints, SpeciesIndex;
    std::vector<double> spline_radius, min_spacing, smooth_start_radius, exclusive_radius;
    std::vector<FixedVector<double, CORE_DIM>> ion_coords;
    int CenterCount;

    CenterParams() : CenterCount(0) {};

    void resize(int centercount)
    {
      CenterCount = centercount;
      max_l.resize(centercount, -1);
      spline_npoints.resize(centercount, -1);
      SpeciesIndex.resize(centercount, 0);
      spline_radius.resize(centercount, -1.0);
      smooth_start_radius.resize(centercount, -1.0);
      exclusive_radius.resize(centercount, -1.0);
      min_spacing.resize(centercount, -1.0);
      ion_coords.resize(centercount);
    }
  } AtomCenterData;

  std::string OrbitalFileLocation(int ti, int bi);

  int PrevSpinSet, ReadOrbitalCount;

  std::string occupancy_mode;
  int hole_pair_count;
  bool applyRotations;

protected:
  void configure_orbital_meta(int orbitalPerSet,
                    int requested_twist_index,
                    const FixedVector<double, CORE_DIM>& twist_request,
                    bool bypassValidation = false);

  SplineMemLayout readPlacementAttrs(xmlNodePtr cur) const;

  void GroupTwistsBySupercell(const int requested_twist_index, const FixedVector<double, CORE_DIM>& twist_request);

  static constexpr int TWISTNUM_UNSET = -9999;
  static constexpr double TWIST_UNSET = -9999;

private:
  int AssignBandOccupation_Hdf5(h5io_store& h5,
                        int spin_component,
                        int bandOrdering,
                        int orbitalPerSet,
                        std::vector<OrbitalRecord>& bandmeta_set) const;

  void shareBandList(std::vector<OrbitalRecord>& ordered_bands) const;
};

}


#endif
