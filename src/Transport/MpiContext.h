

#ifndef CORE_MPI_CONTEXT_H
#define CORE_MPI_CONTEXT_H

#include "config.h"


struct MpiContextTraits
{
  using native_handle_type            = int;
  static const int NULL_NATIVE_HANDLE = 0;
};

#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <unistd.h>

#include "Transport/RunAbort.h"

class MpiContext : public MpiContextTraits
{
public:
  MpiContext();


  ~MpiContext();

  MpiContext(const MpiContext&) = delete;

  MpiContext(MpiContext&&);

  MpiContext splitIntoGroups(int part_count, int multiple = 1) const;

  MpiContext makeNodeComm() const;


  int getEvenNodeRankCount() const;

  std::pair<int, int> getNodeRankRange() const;

  int getRanksPerVirtualNode() const noexcept { return ranks_per_virtual_node_; }

  void syncRanks() const;
  void abort() const;
  void syncAndAbort(const std::string& msg) const;
  void bind_world_handle();


  native_handle_type getNativeHandle() const { return worldCommHandle; }

  int getGroupIndex() const { return d_group_index; }

  int getGroupCount() const { return d_group_count; }

  int rank() const { return d_this_rank; }

  int size() const { return d_rank_count; }
  MpiContext& getCrossGroupComm() const;

  bool isGroupHead() { return d_this_rank == 0; }



  template<typename T>
  void reduce_across_ranks(T&);
  template<typename T>
  void reduce(T&, int dest = 0);
  template<typename T>
  void reduce(const T* sb, T* rb, int n, int dest = 0);
  template<typename T>
  void reduceToRootInPlace(T*, int n, int dest = 0);
  template<typename T>
  void broadcastFromRoot(T&, int root = 0);
  template<typename T>
  void broadcastFromRoot(T*, int n, int root = 0);
  template<typename T>
  void collectToRoot(T& sb, T& rb, int dest = 0);
  template<typename T, typename IT>
  void collectVarToRoot(T& sb, T& rb, IT& per_rank_sizes, IT& pair_displacements, int dest = 0);
  template<typename T>
  void distributeFromRoot(T& sb, T& rb, int dest = 0);
  template<typename T, typename IT>
  void distributeVarFromRoot(T& sb, T& rb, IT& per_rank_sizes, IT& pair_displacements, int emitter = 0);
  template<typename T, typename IT>
  void collectVarToRoot(T* sb, T* rb, int n, IT& per_rank_sizes, IT& pair_displacements, int dest = 0);
  template<typename T, typename MSG_DTYPE, typename IT>
  void collectVarInPlace(T* buf, const MSG_DTYPE& elem_type, IT& per_rank_sizes, IT& pair_displacements, int dest = 0);
  template<typename T>
  void gatherToAll(T& sb, T& rb);
  template<typename T>
  void gatherToAll(const T* sb, T* rb, int count);


private:

  native_handle_type worldCommHandle;
  int d_this_rank;
  int d_rank_count;
  int d_group_index;
  int d_group_count;
  std::unique_ptr<MpiContext> cross_group_comm_;
  const int ranks_per_virtual_node_{1};
};


namespace CORE
{
#include <memory>
extern std::unique_ptr<MpiContext> GlobalMpiContext;
}


#endif
