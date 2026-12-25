

#include "AnchorPoints.h"
#include "MiscTools/text_helpers.h"
#include "CoreData/AttributeCollection.h"
#include "MCHamiltonians/ObservableWriter.h"

namespace simlib
{

AnchorPoints::AnchorPoints(const AnchorSetInput& points_spec,
                                     const ParticleSystem& particle_set,
                                     RefList<ParticleSystem>& ref_particle_sets)
    : input_settings(points_spec)
{
  recordParticleSetPoints(particle_set, ref_particle_sets);
  for (int i = 0; i < CORE_DIM; i++)
    for (int d = 0; d < CORE_DIM; d++)
      cell_tensor(d, i) = particle_set.cellLattice().a(i)[d];
  AxisTensor crd;
  switch (input_settings.get_frame_kind())
  {
  case PointFrame::FRACTIONAL:
    crd = cell_tensor;
    break;
  case PointFrame::ABSOLUTE:
    for (int i = 0; i < CORE_DIM; i++)
      for (int d = 0; d < CORE_DIM; d++)
        if (d == i)
          crd(i, i) = 1.0;
        else
          crd(d, i) = 0.0;
    break;
  }

  for (const auto& [key, value] : input_settings.anchorPoints())
    anchor_map_[key] = dot(crd, value);
}

void AnchorPoints::recordParticleSetPoints(const ParticleSystem& P, RefList<ParticleSystem>& ParticleSetRefList)
{
  anchor_map_["zero"] = 0 * P.cellLattice().a(0);
  anchor_map_["a1"]   = P.cellLattice().a(0);
  anchor_map_["a2"]   = P.cellLattice().a(1);
  anchor_map_["a3"]   = P.cellLattice().a(2);
  anchor_map_["f1p"] = anchor_map_["zero"] + .5 * anchor_map_["a1"];
  anchor_map_["f1m"] = anchor_map_["zero"] - .5 * anchor_map_["a1"];
  anchor_map_["f2p"] = anchor_map_["zero"] + .5 * anchor_map_["a2"];
  anchor_map_["f2m"] = anchor_map_["zero"] - .5 * anchor_map_["a2"];
  anchor_map_["f3p"] = anchor_map_["zero"] + .5 * anchor_map_["a3"];
  anchor_map_["f3m"] = anchor_map_["zero"] - .5 * anchor_map_["a3"];
  anchor_map_["cmmm"] = anchor_map_["zero"] + .5 * (-1 * anchor_map_["a1"] - anchor_map_["a2"] - anchor_map_["a3"]);
  anchor_map_["cpmm"] = anchor_map_["zero"] + .5 * (anchor_map_["a1"] - anchor_map_["a2"] - anchor_map_["a3"]);
  anchor_map_["cmpm"] = anchor_map_["zero"] + .5 * (-1 * anchor_map_["a1"] + anchor_map_["a2"] - anchor_map_["a3"]);
  anchor_map_["cmmp"] = anchor_map_["zero"] + .5 * (-1 * anchor_map_["a1"] - anchor_map_["a2"] + anchor_map_["a3"]);
  anchor_map_["cmpp"] = anchor_map_["zero"] + .5 * (-1 * anchor_map_["a1"] + anchor_map_["a2"] + anchor_map_["a3"]);
  anchor_map_["cpmp"] = anchor_map_["zero"] + .5 * (anchor_map_["a1"] - anchor_map_["a2"] + anchor_map_["a3"]);
  anchor_map_["cppm"] = anchor_map_["zero"] + .5 * (anchor_map_["a1"] + anchor_map_["a2"] - anchor_map_["a3"]);
  anchor_map_["cppp"] = anchor_map_["zero"] + .5 * (anchor_map_["a1"] + anchor_map_["a2"] + anchor_map_["a3"]);
  int label_offset = 1;
  for (ParticleSystem& particle_set : ParticleSetRefList)
  {
    for (int p = 0; p < particle_set.particleCount(); p++)
    {
      std::stringstream ss;
      ss << p + label_offset;
      anchor_map_[particle_set.displayName() + ss.str()] = particle_set.R[p];
    }
  }
}

void AnchorPoints::print_summary(std::ostream& os, const std::string& indent) const
{
  os << indent + "reference_points" << std::endl;
  std::map<std::string, SpacePoint>::const_iterator it, end = anchor_map_.end();
  for (it = anchor_map_.begin(); it != end; ++it)
  {
    os << indent + "  " << it->first << ": " << it->second << std::endl;
  }
  os << indent + "end reference_points" << std::endl;
  return;
}

void AnchorPoints::write(h5io_store& file) const
{
  file.push(std::string_view("reference_points"));
  for (auto it = anchor_map_.cbegin(); it != anchor_map_.cend(); ++it)
    file.write(it->second, it->first);
  file.pop();
}

std::ostream& operator<<(std::ostream& out, const AnchorPoints& rhs)
{
  rhs.print_summary(out, "");
  return out;
}

}
