

#ifndef SIMLIB_PARTICLESYSTEM_H
#define SIMLIB_PARTICLESYSTEM_H

#include <memory>
#include <ConfigDefs.h>
#include "ParticleKeys.h"
#include "PositionStore.h"
#include "Walkers/Replica.h"
#include "WorkspaceHandle.h"
#include "SpeciesRegistry.h"
#include "Arenas/PackedBuffer.h"
#include "CoreContainers/CoreArray.h"
#include "MiscTools/TimerRegistry.h"
#include "CoreSoA/SoaStorage.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "type_traits/template_kinds.hpp"
#include "CellGeometry.h"
#include "MoveOffsets.hpp"
#include "Distances/DistTableMode.h"

namespace simlib
{
class SeparationTable;
class SeparationTableAA;
class SeparationTableAB;
class WorkspacePool;
class FourierDensity;
struct ParticleBatchBuffers;

class ParticleSystem : public MCTraits, public CoreElementBase, public ParticleOnLatticeTraits
{
public:
  using SampleConfig_t = Replica<MCTraits, ParticleOnLatticeTraits>;
  using PropertyTable_t = SampleConfig_t::PropertyTable_t;
  using FlatBuffer_t = PackedBuffer<WorkFloatType>;

  enum domain_kinds
  {
    unassigned_domain = 0,
    classical_domain,
    dynamic_domain
  };

  domain_kinds domain_class;

  ParticleIntList SpeciesIndex;
  ParticleCoordList R;
  ParticleRealList spin_moves;
  ParticleDerivVec G;
  ParticleSecondDeriv L;
  ParticleRealList Z;

  IntIndex activeReplica;
  IntIndex direction;

  std::vector<FixedVector<int, CORE_DIM>> DensityMillerIndices;
  std::vector<ComplexNum> Density_Fourier;
  NdArray<WorkFloatType, CORE_DIM> Density_Grid;

  std::vector<FixedVector<int, CORE_DIM>> HxcMillerIndices;
  std::vector<ComplexNum> POT_RECIP[2];
  NdArray<WorkFloatType, CORE_DIM> Hxc_Grid[2];

  PropertyRecord PropertyTable;

  PropertyTable_t PropertyStore;

  FlatBuffer_t CollectedValues;


  int step_counter{0};

  ParticleSystem(const CellGeometry& cell_spec, const PositionStoreKind kind = PositionStoreKind::POSITION_HOST);

  ParticleSystem(const ParticleSystem& p);

  ~ParticleSystem() override;

  void create(const std::vector<int>& group_counts);

  void print(std::ostream& os, const size_t print_limit = 0) const;

  bool get(std::ostream& os) const override;
  bool put(std::istream&) override;
  void reset() override;

  bool put(xmlNodePtr cur) override;

  void assignDomain(domain_kinds new_domain);

  inline bool isValidDomain(domain_kinds new_domain) const { return new_domain != unassigned_domain; }

  inline bool isValidDomain() const { return isValidDomain(domain_class); }

  void mark_quantum() { domain_class = dynamic_domain; }

  inline bool in_classical_domain() const { return domain_class == classical_domain; }

  inline bool in_quantum_domain() const { return domain_class == dynamic_domain; }

  int attachDistTable(const ParticleSystem& table_source_set, DistTableMode modes = DistTableMode::NO_MODES);

  inline auto& distanceTableFor(int table_index) const { return *PairwiseTables[table_index]; }
  const SeparationTableAA& getSelfDistTable(int table_index) const;
  const SeparationTableAB& getCrossDistTable(int table_index) const;

  inline void resetCollectedValues() { std::fill(CollectedValues.begin(), CollectedValues.end(), 0.0); }

  void update(bool skipFourier = false);

  static void batch_refresh(const RefListWithHead<ParticleSystem>& particle_sets, bool skipFourier = false);

  void createStructFactor();

  bool hasStructFactor() const { return bool(struct_factor_ptr_); }

  const FourierDensity& getStructFactor() const
  {
    assert(struct_factor_ptr_);
    return *struct_factor_ptr_;
  };


  inline void setLabel(const std::string& attribute_name)
  {
    objectLabel = attribute_name;
    if (ParentLabel == "0")
    {
      ParentLabel = attribute_name;
    }
  }
  inline SpeciesRegistry& speciesRegistry() { return species_table_; }
  inline const SpeciesRegistry& speciesRegistry() const { return species_table_; }
  inline const std::string& sourceSetName() const { return ParentLabel; }

  inline const auto& get_group_masses() const { return group_masses_; }

  inline const PositionStore& getPosStore() const { return *position_store_; }

  void rebuildGroups();

  const auto& getSystemCell() const { return supercell_; }
  const auto& cellLattice() const { return supercell_.cellLattice(); }
  auto& getUnitCellLattice() const { return const_cast<PeriodicCell&>(supercell_.getUnitLattice()); }
  const auto& getLongRangeBox() const { return supercell_.getLongRangeBox(); }

  inline void setSpinorMode(bool spinor_mode) { spinor_mode_ = spinor_mode; }
  inline bool hasUniformMass() const { return uniform_mass_; }
  inline IntIndex getActiveParticle() const { return active_particle_; }
  inline const PointVec& getActivePosition() const { return active_position_; }
  inline ScalarReal getActiveSpinValue() const { return active_spin_value_; }
  inline bool usesSpinor() const { return spinor_mode_; }
  inline const PointVec& effectivePos(int iat) const
  {
    return (active_particle_ == iat) ? active_position_ : R[iat];
  }
  inline const ScalarReal& effectiveSpin(int iat) const
  {
    return (!((active_particle_ == iat)) ? (spin_moves[iat]) : (active_spin_value_));
  }

  void proposeMove(IntIndex iat, const ParticlePoint& pair_displacements, bool may_commit = true);
  void proposeSpinMove(IntIndex iat, const ParticlePoint& pair_displacements, const ScalarReal& spin_move_amount);

  template<OffsetKind CT>
  static void batch_proposeMove(const RefListWithHead<ParticleSystem>& particle_sets,
                          int iat,
                          const MoveOffsets<CT>& step_offsets,
                          NullableRef<std::vector<bool>> move_valid_flags = std::nullopt);

  static void batch_proposeMove(const RefListWithHead<ParticleSystem>& particle_sets,
                          int iat,
                          const std::vector<ParticlePoint>& step_offsets,
                          NullableRef<std::vector<bool>> move_valid_flags = std::nullopt);

  static void batch_stageSpinMove(const RefListWithHead<ParticleSystem>& particle_sets,
                              int iat,
                              const std::vector<ScalarReal>& spin_steps);

  template<OffsetKind CT>
  static void batch_proposeFullMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                      const MoveOffsets<CT>& move_offsets,
                                      std::vector<bool>& move_valid_flags);

  bool proposeCheckedMove(IntIndex iat, const ParticlePoint& pair_displacements);
  bool proposeCheckedSpinMove(IntIndex iat, const ParticlePoint& pair_displacements, const ScalarReal& spin_move_amount);

  void proposeVirtualMove(const ParticlePoint& proposal_pos);

  bool proposeFullMove(const SampleConfig_t& current_walker, const ParticleCoordList& diffusion_displ, WorkFloatType dt);

  bool proposeFullMove(const SampleConfig_t& current_walker, const ParticleCoordList& diffusion_displ, const std::vector<WorkFloatType>& dt);

  bool proposeFullMoveWithDrift(const SampleConfig_t& current_walker,
                                     const ParticleCoordList& log_grad,
                                     const ParticleCoordList& diffusion_displ,
                                     WorkFloatType dt);

  bool proposeFullMoveWithDrift(const SampleConfig_t& current_walker,
                                     const ParticleCoordList& log_grad,
                                     const ParticleCoordList& diffusion_displ,
                                     const std::vector<WorkFloatType>& dt);

  void commitOrRevertMove(IntIndex iat, bool accept_flags);

  void commitMove(IntIndex iat);

  void discardMove(IntIndex iat);

  template<OffsetKind CT>
  static void batch_commitOrRevertMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                   IntIndex iat,
                                   const std::vector<bool>& accepted_flags);

  static void batch_commitOrRevertMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                   IntIndex iat,
                                   const std::vector<bool>& accepted_flags);

  static void batch_commitOrRevertSpinMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                       IntIndex iat,
                                       const std::vector<bool>& accepted_flags);

  static void batch_commitOrRevertFullMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                               const std::vector<bool>& accept_flags);

  void setupPropertyNames();
  inline int appendProperty(const std::string& entry_name) { return PropertyTable.add(entry_name.c_str()); }

  void transformCoords(const ParticleCoordList& pin, ParticleCoordList& pos_out);
  void toLatticeUnits(const ParticleCoordList& pin, ParticleCoordList& pos_out);
  void toCartesian(const ParticleCoordList& pin, ParticleCoordList& pos_out);
  void toLatticeUnits(ParticleCoordList& pos_out);
  void toCartesian(ParticleCoordList& pos_out);
  void toLatticeInBox(const ParticleCoordList& pos_input, ParticleCoordList& pos_out);


  void enforceBoundary(const ParticleCoordList& pin, ParticleCoordList& pos_out);
  void enforceBoundary(ParticleCoordList& pos);
  void enforceBoundary(const ParticleCoordList& pin, ParticleCoordList& pos_out, int first, int last);
  void minImageWrap(ParticleCoordList& positions_inplace) const;

  void restoreWalker(SampleConfig_t& current_walker, bool single_move);
  static void batch_restoreWalker(const RefListWithHead<ParticleSystem>& particle_sets,
                            const RefList<SampleConfig_t>& walker_list,
                            const std::vector<bool>& rebuild_state,
                            bool single_move);

  void storeWalker(SampleConfig_t& current_walker);

  static void batch_storeWalker(const RefListWithHead<ParticleSystem>& walker_particle_sets, const RefList<SampleConfig_t>& walker_list);

  void endSingleMoves(bool skipFourier = false);
  static void batch_endSingleMoves(const RefListWithHead<ParticleSystem>& particle_sets, bool skipFourier = false);

  inline void setTwistVector(const ParticlePoint& t) { myTwistVector = t; }

  inline FullReal* restrict getPropertyData() { return PropertyStore.data(); }

  inline const FullReal* restrict getPropertyData() const { return PropertyStore.data(); }

  inline FullReal* restrict getPropertyData(int i) { return PropertyStore[i]; }

  inline const FullReal* restrict getPropertyData(int i) const { return PropertyStore[i]; }

  inline const ParticlePoint& getTwistVector() const { return myTwistVector; }

  void scatterAroundSource(const ParticleSystem& src);

  inline void clear()
  {
    TotalCount = 0;

    R.clear();
    spin_moves.clear();
    SpeciesIndex.clear();
    G.clear();
    L.clear();
    Z.clear();

    position_store_->resize(0);
  }

  template<typename AttribSet>
  inline void registerAttributes(AttribSet& AttribRegistry)
  {
    R.setLabel(ParticleKeys::location_tag);
    spin_moves.setLabel(ParticleKeys::spin_values_tag);
    SpeciesIndex.setLabel(ParticleKeys::ion_group_tag);
    AttribRegistry.add(R);
    AttribRegistry.add(spin_moves);
    AttribRegistry.add(SpeciesIndex);

    Z.setLabel("charge_unit_set");
    AttribRegistry.add(Z);
  }

  inline void setStorageToInputOrder(const std::vector<int>& order_map) { storage_to_input_order_ = order_map; }

  inline int getGroupIndex(int iat) const
  {
    assert(iat >= 0 && iat < TotalCount);
    return SpeciesIndex[iat];
  }

  inline const std::vector<int>& get_storage_to_input_order() const { return storage_to_input_order_; }

  inline const std::string& species_name_of(int i) { return species_table_.speciesLabelList[SpeciesIndex[i]]; }

  inline size_t particleCount() const { return TotalCount; }

  inline int species_total() const { return group_bounds_->size() - 1; }

  inline int first(int group_number) const { return (*group_bounds_)[group_number]; }

  inline int last(int group_number) const { return (*group_bounds_)[group_number + 1]; }

  inline int species_population(int group_number) const { return (*group_bounds_)[group_number + 1] - (*group_bounds_)[group_number]; }

  inline int countDistTables() const { return PairwiseTables.size(); }

  inline auto& get_group_bounds() const { return *group_bounds_; }

  void registerResources(WorkspacePool& resource_bundle) const;
  static void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ParticleSystem>& particle_sets);
  static void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ParticleSystem>& particle_sets);

  static RefListWithHead<SeparationTable> gatherDistTableRefs(const RefListWithHead<ParticleSystem>& particle_sets, int id);
  static RefListWithHead<PositionStore> gatherCoordsRefs(const RefListWithHead<ParticleSystem>& particle_sets);
  static RefListWithHead<FourierDensity> gatherStructFactorRefs(const RefListWithHead<ParticleSystem>& particle_sets);

protected:
  const CellGeometry& supercell_;

  bool uniform_mass_;
  bool spinor_mode_;
  IntIndex active_particle_;
  ParticlePoint active_position_;
  ScalarReal active_spin_value_;

  std::vector<int> storage_to_input_order_;

  SpeciesRegistry species_table_;

  std::unique_ptr<FourierDensity> struct_factor_ptr_;

  WorkspaceHandle<ParticleBatchBuffers> batch_mem_handle_;

  std::map<std::string, int> myPairwiseTableMap;

  std::vector<std::unique_ptr<SeparationTable>> PairwiseTables;

  std::vector<std::string> pairwiseTableDescriptions;

  TimerGroup_t myTimerSet;

  ParticlePoint myTwistVector;

  std::string ParentLabel;

  size_t TotalCount;

  std::shared_ptr<Vector<int, MappedAllocator<int>>> group_bounds_;

  Vector<ScalarReal> group_masses_;

  std::unique_ptr<PositionStore> position_store_;

  void proposeDistTables(IntIndex iat, const ParticlePoint& proposal_pos, bool may_commit = true);


  static void batch_proposeDistTables(const RefListWithHead<ParticleSystem>& particle_sets,
                                         const std::vector<ParticlePoint>& candidate_positions,
                                         IntIndex iat,
                                         bool may_commit = true);

  inline void resize(size_t numParticle)
  {
    TotalCount = numParticle;

    R.resize(numParticle);
    spin_moves.resize(numParticle);
    SpeciesIndex.resize(numParticle);
    G.resize(numParticle);
    L.resize(numParticle);
    Z.resize(numParticle);

    position_store_->resize(numParticle);
  }
};

}
#endif
