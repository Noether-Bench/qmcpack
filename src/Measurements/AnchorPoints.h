
#ifndef SIMLIB_ANCHOR_POINTS_H
#define SIMLIB_ANCHOR_POINTS_H


#include <ConfigDefs.h>
#include "CoreData/CoreElementBase.h"
#include "SpatialSets/ParticleSystem.h"
#include "MCHamiltonians/ObservableWriter.h"
#include "CoreContainers/FullTensor.h"
#include "Inputs/AnchorSetInput.h"

namespace simlib
{

class AnchorPoints
{
public:
  using WorkFloat   = MCTraits::FullReal;
  using AxisTensor   = FullTensor<WorkFloat, CORE_DIM>;
  using SpacePoint  = FixedVector<WorkFloat, CORE_DIM>;
  using LabeledPoints = std::map<std::string, SpacePoint>;
  using PointFrame  = typename AnchorSetInput::PointFrame;
  AnchorPoints(const AnchorSetInput& points_spec, const ParticleSystem& particle_set, RefList<ParticleSystem>& ref_particle_sets);
  AnchorPoints(const AnchorPoints& other_anchors) = default;

  void print_summary(std::ostream& os, const std::string& indent) const;

  void write(h5io_store& file) const;

  const LabeledPoints& anchorPoints() const { return anchor_map_; }

protected:
  LabeledPoints anchor_map_;
private:
  void recordParticleSetPoints(const ParticleSystem& P, RefList<ParticleSystem>& ParticleSetRefVec);
  AxisTensor cell_tensor;
  AnchorSetInput input_settings;
};

std::ostream& operator<<(std::ostream& out, const AnchorPoints& rhs);

}
#endif
