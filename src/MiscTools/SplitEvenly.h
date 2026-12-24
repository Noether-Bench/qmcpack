

#include <cstdlib>
#include <algorithm>

#ifndef SPLITEVENLY_H
#define SPLITEVENLY_H

template<class IV>
inline void SplitEvenly(int component_total, int num_parts, IV& part_offsets)
{
  if (part_offsets.size() != num_parts + 1)
    part_offsets.resize(num_parts + 1);
  int bat     = component_total / num_parts;
  int remainder_units = component_total % num_parts;
  part_offsets[0]    = 0;
  for (int i = 1; i < num_parts; i++)
  {
    if (i < remainder_units)
      part_offsets[i] = part_offsets[i - 1] + bat + 1;
    else
      part_offsets[i] = part_offsets[i - 1] + bat;
  }
  part_offsets[num_parts] = component_total;
}

template<class IV>
std::vector<IV> splitEvenly(IV component_total, IV num_parts)
{
  IV bat     = component_total / num_parts;
  IV remainder_units = component_total % num_parts;
  std::vector<IV> part_sizes(num_parts, 0);
  std::fill_n(part_sizes.begin(), remainder_units, bat + 1);
  std::fill_n(part_sizes.begin() + remainder_units, num_parts - remainder_units, bat);
  return part_sizes;
}

template<typename I>
inline void SplitEvenlyAligned(const I component_total, const I base, const I num_parts, const I me, I& first, I& last)
{
  const I block_extent = (((component_total + num_parts - 1) / num_parts + base - 1) / base) * base;
  first               = me * block_extent;
  last                = std::min((me + 1) * block_extent, component_total);
  if (first > last)
    first = last;
}

template<class IV>
inline IV SplitEvenlyAligned(const int component_total, const int base, const int num_parts)
{
  IV part_offsets(num_parts + 1, 0);
  const size_t aligned_block_total((component_total + base - 1)/ base);
  const size_t remainder_units = aligned_block_total % num_parts;
  const size_t blocks_per_part = (aligned_block_total - remainder_units ) / num_parts;
  for (size_t i = 0; i < num_parts; i++)
  {
    part_offsets[i + 1] = part_offsets[i] + (blocks_per_part + (i < remainder_units ? 1 : 0)) * base;
    part_offsets[i + 1] = part_offsets[i + 1] > component_total ? component_total : part_offsets[i + 1];
  }
  return part_offsets;
}

template<class IV>
inline void SplitEvenlyLow(int component_total, int num_parts, IV& part_offsets)
{
  if (part_offsets.size() != num_parts + 1)
    part_offsets.resize(num_parts + 1);
  int bat     = component_total / num_parts;
  int remainder_units = num_parts - component_total % num_parts;
  part_offsets[0]    = 0;
  for (int i = 0; i < num_parts; i++)
  {
    if (i < remainder_units)
      part_offsets[i + 1] = part_offsets[i] + bat;
    else
      part_offsets[i + 1] = part_offsets[i] + bat + 1;
  }
}

template<class IV>
inline int SplitEvenlyHigh(int me, int component_total, int num_parts, IV& part_offsets)
{
  if (part_offsets.size() != num_parts + 1)
    part_offsets.resize(num_parts + 1);
  int bat     = component_total / num_parts;
  int remainder_units = component_total % num_parts;
  int own_part  = 0;
  part_offsets[0]    = 0;
  for (int i = 1; i < num_parts; i++)
  {
    if (i < remainder_units)
      part_offsets[i] = part_offsets[i - 1] + bat + 1;
    else
      part_offsets[i] = part_offsets[i - 1] + bat;
    if (me >= part_offsets[i] && me < part_offsets[i + 1])
      own_part = i;
  }
  part_offsets[num_parts] = component_total;
  return own_part;
}

template<class IV>
inline int SplitEvenlyLow(int me, int component_total, int num_parts, IV& part_offsets)
{
  if (part_offsets.size() != num_parts + 1)
    part_offsets.resize(num_parts + 1);
  int bat     = component_total / num_parts;
  int remainder_units = num_parts - component_total % num_parts;
  int own_part  = 0;
  part_offsets[0]    = 0;
  for (int i = 0; i < num_parts; i++)
  {
    if (i < remainder_units)
      part_offsets[i + 1] = part_offsets[i] + bat;
    else
      part_offsets[i + 1] = part_offsets[i] + bat + 1;
    if (me >= part_offsets[i] && me < part_offsets[i + 1])
      own_part = i;
  }
  return own_part;
}

#endif
