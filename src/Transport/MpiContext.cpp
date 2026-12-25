

#include "MpiContext.h"
#include <iostream>
#include <sstream>
#include <string>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <numeric>
#include <cassert>
#include "config.h"
#include "MiscTools/SplitEvenly.h"



std::unique_ptr<MpiContext> CORE::GlobalMpiContext = std::make_unique<MpiContext>();

MpiContext::MpiContext() : worldCommHandle(NULL_NATIVE_HANDLE), d_this_rank(0), d_rank_count(1), d_group_index(0), d_group_count(1) {}

MpiContext::~MpiContext() = default;
MpiContext::MpiContext(MpiContext&&) = default;


MpiContext MpiContext::makeNodeComm() const
{
  return MpiContext{};
}

int MpiContext::getEvenNodeRankCount() const
{
  return 1;
}

std::pair<int, int> MpiContext::getNodeRankRange() const
{
  return {1, 1};
}

MpiContext& MpiContext::getCrossGroupComm() const
{
  if (!cross_group_comm_)
    throw std::runtime_error("MpiContext::getCrossGroupComm(): cross_group_comm_ is not initialized.");
  return *cross_group_comm_;
}

void MpiContext::abort() const { std::_Exit(EXIT_FAILURE); }

void MpiContext::syncRanks() const {}

MpiContext MpiContext::splitIntoGroups(int part_count, int multiple) const
{
  assert(multiple >= 1);
  assert(ranks_per_virtual_node_ % multiple == 0);
  assert(size() >= part_count * multiple);
  MpiContext sub_comm;
  sub_comm.d_group_count         = part_count;
  sub_comm.cross_group_comm_ = std::make_unique<MpiContext>();
  return sub_comm;
}

void MpiContext::syncAndAbort(const std::string& msg) const
{
  if (!rank())
    std::cerr << "Fatal Error. Aborting at " << msg << std::endl;
  MpiContext::syncRanks();
  MpiContext::abort();
}
