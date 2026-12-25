
#include "KSpaceCorrelatorInput.h"

namespace simlib
{

KSpaceCorrelatorInput::KSpaceCorrelatorInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);

  auto setIfPresent = [&](auto& var, const std::string& tag) -> bool { return xml_section_.setIfPresent(var, tag); };
  setIfPresent(tally_label_, "name");
  setIfPresent(h5_output_, "writehdf5");
  setIfPresent(dump_density_, "writerho");
  setIfPresent(dump_ion_pairs_, "writeionion");
  setIfPresent(source_pset_, "emitter");
  setIfPresent(target_pset_, "target");
}

void KSpaceCorrelatorInput::KSpaceCorrelatorInputSection::validateSectionFields()
{
  const std::string message_context{"StructureFactor input: "};
  if (has("writerho"))
    if (get<bool>("writerho"))
      if (!(has("emitter") && has("target")))
        throw UniformAbortError(message_context + " writerho requires explicit emitter and target definition!");

  if (has("writeionion"))
    if (get<bool>("writeionion"))
      if (!(has("emitter") && has("target")))
        throw UniformAbortError(message_context + " writerionion requires explicit emitter and target definition!");
}

}
