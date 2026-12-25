

#ifndef SIMLIB_ORBITAL_RECORD_H
#define SIMLIB_ORBITAL_RECORD_H
#include <ConfigDefs.h>

namespace simlib
{
class OrbitalSetInfo;

struct OrbitalRecord
{
  int KpointIndex;
  int OrbitalNumber;
  int BandClusterId;
  int SpinChannel;
  double MeanEnergy;
  bool NeedsPairCopy;
  OrbitalRecord() : KpointIndex(0), OrbitalNumber(-1), BandClusterId(0), SpinChannel(0), MeanEnergy(1e9), NeedsPairCopy(false) {}
};

struct OrbitalRecordGroup
{
  int SpeciesIndex;
  int GroupOrbitalCount;
  int FirstRecordIndex;
  std::vector<OrbitalRecord> myRecords;
  std::string objectLabel;
  OrbitalRecordGroup();
  inline int getRecordCount() const { return myRecords.size(); }
  inline int getGroupOrbitalTotal() const { return GroupOrbitalCount; }

  void chooseRecordRange(const std::vector<OrbitalRecord>& all_records, int start_orbital, int requested_orbital_count);
};

}

#endif
