

#ifndef SIMLIB_RADIAL_GRID_FACTORY_H
#define SIMLIB_RADIAL_GRID_FACTORY_H
#include "ConfigDefs.h"
#include "MathKernels/Radial/RadialGridFunctor.h"

namespace simlib
{
namespace RadialGridFactory
{
using WorkFloatType = MCTraits::WorkFloatType;
using IndexInteger  = MCTraits::IndexInteger;
using GridBaseAlias = Grid1DBase<WorkFloatType>;

std::unique_ptr<GridBaseAlias> buildGridFromXml(xmlNodePtr cur);
} // namespace RadialGridFactory
}
#endif
