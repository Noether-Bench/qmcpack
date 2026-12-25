

#include "RadialGridFactory.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{
std::unique_ptr<RadialGridFactory::GridBaseAlias> RadialGridFactory::buildGridFromXml(xmlNodePtr cur)
{
  std::unique_ptr<GridBaseAlias> built_grid;
  WorkFloatType ri     = 1e-5;
  WorkFloatType rf     = 100.0;
  WorkFloatType log_scale = -1.0e0;
  WorkFloatType spacing_log  = 1.25e-2;
  IndexInteger grid_point_total  = 1001;
  std::string gridKind("log");
  CoreAttributeSet radialAttrs;
  radialAttrs.add(gridKind, "type");
  radialAttrs.add(grid_point_total, "grid_point_total");
  radialAttrs.add(ri, "ri");
  radialAttrs.add(rf, "rf");
  radialAttrs.add(log_scale, "log_scale");
  radialAttrs.add(spacing_log, "spacing_log");
  radialAttrs.add(log_scale, "scale");
  radialAttrs.add(spacing_log, "sample_step");
  if (cur != NULL)
    radialAttrs.put(cur);
  if (gridKind == "log")
  {
    if (!(log_scale > 0.0)) {
      simlib::run_log() << "Using log grid with default values: ri = " << ri << " rf = " << rf
                             << " grid_point_total = " << grid_point_total << std::endl;
      if (ri < std::numeric_limits<WorkFloatType>::epsilon())
      {
        ri = std::numeric_limits<WorkFloatType>::epsilon();
        run_error_stream() << "   GeometricGrid cannot allow r=0 for the initial point. Using ri=" << ri << std::endl;
      }
      built_grid = std::make_unique<GeometricGrid<WorkFloatType>>();
      built_grid->set(ri, rf, grid_point_total);
    } else {
      simlib::run_log() << "Using log grid with default values: scale = " << log_scale << " sample_step = " << spacing_log
                             << " grid_point_total = " << grid_point_total << std::endl;
      built_grid = std::make_unique<GeometricOriginGrid<WorkFloatType>>();
      built_grid->set(spacing_log, log_scale, grid_point_total);
    }
  }
  else if (!(gridKind == "linear")) {
    throw UniformAbortError("Unknown grid_kind. Feasible settings are \"log\" and \"linear\"\n");
  } else {
    simlib::run_log() << "Using linear grid with default values: ri = " << ri << " rf = " << rf
                           << " grid_point_total = " << grid_point_total << std::endl;
    built_grid = std::make_unique<UniformGrid<WorkFloatType>>();
    built_grid->set(ri, rf, grid_point_total);
  }
  return built_grid;
}
}
