

#ifndef SIMLIB_PSEUDO_SPECIES_ASSEMBLER_H
#define SIMLIB_PSEUDO_SPECIES_ASSEMBLER_H
#include "SpatialSets/Distances/SeparationTable.h"
#include "MCHamiltonians/Pseudo/LocalCorePotential.h"
#include "MCHamiltonians/Pseudo/PseudoCoreOperator.h"
#include "MCHamiltonians/Pseudo/SpinOrbitComponent.h"
#include "MCHamiltonians/AngMomSqPotential.h"
#include <fstream>
#include <memory>
#include <vector>

namespace simlib
{
struct PseudoSpeciesAssembler : public MpiContextHolder, public MCTraits
{
  using GridBaseAlias            = LocalCorePotential::GridBaseAlias;
  using fullPrecisionReal           = ParticleSystem::ScalarReal;
  using scalarRadialGrid           = Grid1DBase<fullPrecisionReal>;
  using RadialSplinePotential = LocalCorePotential::RadialSplinePotential;

  int NonlocalChannelCount;
  int MaxAngular, LocalAngMom, AngularQuad, SpinQuad;
  int NumSpinOrbit;
  int LmaxSpinOrbit;
  int ProtonCount;
  WorkFloatType EffectiveCharge;
  WorkFloatType MaxCutoffRadius;
  std::string ElementSymbol;
  std::unique_ptr<scalarRadialGrid> shared_grid;
  std::unique_ptr<RadialSplinePotential> pp_local;
  std::unique_ptr<PseudoCoreComponent> pp_nonlocal;
  std::unique_ptr<SpinOrbitComponent> pp_spin_orbit;
  std::unique_ptr<AngMomRadialPotential> pp_l_squared;
  std::map<std::string, int> momentumMap;

  PseudoSpeciesAssembler(const std::string& attribute_name, MpiContext& c, int angular_quad = -1, int local_ang_mom = -1, int spin_quad = 8);

  bool read_arguments(const std::string& shard_path, xmlNodePtr cur);
  bool put(xmlNodePtr cur);
  void appendAngularChannel(xmlNodePtr cur);
  void emitLocalChannel(xmlNodePtr cur);
  void buildChannelsAndLocal(std::vector<xmlNodePtr>& semiLocalNodes);
  void buildLSquared(xmlNodePtr cur);

  bool parseAsciiTable(const std::string& shard_path, xmlNodePtr cur);
  void ApplyQuadratureGrid(int rule_id);

  std::unique_ptr<scalarRadialGrid> buildGridFromXml(xmlNodePtr cur, bool forceLinearGrid = false);
  RadialSplinePotential* createRadialFromBasis(xmlNodePtr cur, scalarRadialGrid* built_grid);

  void decomposeChannels(const std::vector<int>& channelAngMoms,
                 const Table2D<fullPrecisionReal>& vnn,
                 WorkFloatType outermost_radius,
                 fullPrecisionReal EnergyUnitFactor = 1.0);

  void buildSpinOrbit(const std::vector<int>& channelAngMoms,
               const Table2D<fullPrecisionReal>& spinOrbitVals,
               WorkFloatType outermost_radius,
               fullPrecisionReal EnergyUnitFactor = 1.0);

  void printPseudoTable();
  bool load_pseudo_file(const std::string& shard_path);
};


class FileContentBuffer
{
  std::vector<char> contentBytes;
  std::unique_ptr<std::ifstream> fin;
  MpiContext& mpiContext;
  int count_file_bytes(std::ifstream* f) const;

public:
  bool is_open;
  int length;
  FileContentBuffer(MpiContext& c) : mpiContext(c), is_open(false), length(0) {}
  bool attach_file(const std::string& shard_path);
  bool load_buffer();
  char* fileText() { return contentBytes.data(); }
  void reset();
};


}
#endif
