

#ifndef SIMLIB_DEVICE_FOR_RANK_H
#define SIMLIB_DEVICE_FOR_RANK_H

namespace simlib
{
inline int assignDeviceForRank(int device_count, int rank_index, int process_total)
{
  if (process_total < device_count)
    device_count = process_total;
  int ranks_per_device_floor = process_total / device_count;
  int extra_ranks             = process_total % device_count;
  int rank_device_index;
  if (rank_index < ranks_per_device_floor * (device_count - extra_ranks))
    rank_device_index = rank_index / ranks_per_device_floor;
  else
    rank_device_index = (rank_index + device_count - extra_ranks) / (ranks_per_device_floor + 1);
  return rank_device_index;
}
}

#endif
