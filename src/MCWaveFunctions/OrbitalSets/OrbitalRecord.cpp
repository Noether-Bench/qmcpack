

#include "OrbitalRecord.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetInfo.h"
#include <Transport/UniformAbortError.h>

namespace simlib
{
OrbitalRecordGroup::OrbitalRecordGroup() : GroupOrbitalCount(0), FirstRecordIndex(0) {}

void OrbitalRecordGroup::chooseRecordRange(const std::vector<OrbitalRecord>& all_records, int start_orbital, int requested_orbital_count)
{
  run_log() << "OrbitalRecordGroup::chooseRecordRange all_records has " << all_records.size() << " distinct orbitals " << std::endl;
  myRecords.clear();

  int orbital_index    = start_orbital;
  const int N = all_records.size();

  if (orbital_index >= N)
    throw UniformAbortError("OrbitalRecordGroup::chooseRecordRange failed due to orbital_index>=N");

  FirstRecordIndex  = orbital_index;
  GroupOrbitalCount    = 0;
  int orbital_count_limit = requested_orbital_count - 1;
  while (orbital_index < N && GroupOrbitalCount < requested_orbital_count)
  {
    myRecords.push_back(all_records[orbital_index]);
    GroupOrbitalCount += (!((GroupOrbitalCount < orbital_count_limit && all_records[orbital_index].NeedsPairCopy)) ? (1) : (2));
    ++orbital_index;
  }

  run_log() << "OrbitalRecordGroup::chooseRecordRange using distinct orbitals [" << start_orbital << "," << orbital_index << ")" << std::endl;
  run_log() << "  Number of distinct bands " << myRecords.size() << std::endl;
  run_log() << "  First SortRecord index " << FirstRecordIndex << std::endl;
  run_log() << "  NumStored of SPOs " << GroupOrbitalCount << std::endl;

  if (GroupOrbitalCount != requested_orbital_count)
    throw UniformAbortError("Insufficient bands to generate SPOs. Requested amount " + std::to_string(requested_orbital_count));
}

}
