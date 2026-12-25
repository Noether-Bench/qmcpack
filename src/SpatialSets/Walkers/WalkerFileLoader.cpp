

#include "WalkerFileLoader.h"
#include "CoreData/AttributeCollection.h"
#include "SpatialSets/Walkers/WalkerCheckpointReader.h"
#include "Transport/MpiContext.h"
#include "Transport/UniformAbortError.h"
#include "hdf/WalkerFileFormat.h"

namespace simlib
{
WalkerFileLoader::WalkerFileLoader(ReplicaConfigurations& walker_store, size_t particles_per_walker, MpiContext& c)
    : walker_configs_(walker_store), num_particles_held_(particles_per_walker), mpiContext(c)
{}

WalkerFileLoader::~WalkerFileLoader() {}

bool WalkerFileLoader::put(xmlNodePtr cur)
{
  WalkerFileFormat min_supported_version(0, 4);
  int pid = mpiContext.rank();
  std::string walker_file_prefix("0"), active_file("0");
  int writer_count = 1;
  WalkerFileFormat file_version(0, 4);
  CoreAttributeSet xml_attrs;
  xml_attrs.add(active_file, "href");
  xml_attrs.add(walker_file_prefix, "file_prefix");
  xml_attrs.add(writer_count, "writer_count");
  xml_attrs.add(file_version, "version");
  xml_attrs.put(cur);
  bool result_ok = false;
  if (file_version >= min_supported_version)
  {
    HDFWalkerLoader_0_4 win(walker_configs_, num_particles_held_, mpiContext, file_version);
    result_ok = win.put(cur);
    active_file   = win.base_file_path;
  }
  else
    throw UniformAbortError("Outdated restart file!");
  if (result_ok)
    last_loaded_root = active_file;
  return result_ok;
}
}
