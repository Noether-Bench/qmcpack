
#include "WorkspacePool.h"
#include <iostream>
#include <CpuBackend/OutputRouter.h>

namespace simlib
{
WorkspacePool::WorkspacePool(const std::string& name) : tally_label_(name), borrow_index_(0) {}

WorkspacePool::WorkspacePool(const WorkspacePool& ref) : tally_label_(ref.displayName()), borrow_index_(0)
{
  for (auto& res : ref.pool_items_)
    registerWorkspace(std::unique_ptr<ReusableObject>(res->makeReplica()), true);
}

void WorkspacePool::listWorkspaces(std::ostream& os) const
{
  os << "list resources in " << displayName() << std::endl;
  os << "-------------------------------" << std::endl;
  for (int i = 0; i < pool_items_.size(); i++)
    os << "resource " << i << "    name: " << pool_items_[i]->displayName() << "    address: " << pool_items_[i].get()
       << std::endl;
  os << "-------------------------------" << std::endl << std::endl;
}

size_t WorkspacePool::registerWorkspace(std::unique_ptr<ReusableObject>&& res, bool quiet)
{
  size_t index              = pool_items_.size();
  res->slot_index_ = index;
  if (!quiet)
    run_debug_stream() << "Multi walker shared resource \"" << res->displayName() << "\" created in resource collection \""
                       << tally_label_ << "\" index " << index << std::endl;
  pool_items_.emplace_back(std::move(res));
  return index;
}

ReusableObject& WorkspacePool::borrowWorkspaceImpl()
{
  if (borrow_index_ >= pool_items_.size())
    throw std::runtime_error("WorkspacePool::borrowWorkspace BUG no more resource to lend.");
  if (borrow_index_ != pool_items_[borrow_index_]->slot_index_)
    throw std::runtime_error(
        "WorkspacePool::borrowWorkspace BUG mismatched cursor index and recorded index in the resource.");
  return *pool_items_[borrow_index_++];
}

void WorkspacePool::returnWorkspaceImpl(ReusableObject& res)
{
  if (borrow_index_ >= pool_items_.size())
    throw std::runtime_error("WorkspacePool::returnWorkspace BUG cannot take back resources more than owned.");
  if (borrow_index_ != res.slot_index_)
    throw std::runtime_error(
        "WorkspacePool::returnWorkspace BUG mismatched cursor index and recorded index in the resource.");
  if (&res != pool_items_[borrow_index_++].get())
    throw std::runtime_error(
        "WorkspacePool::returnWorkspace BUG the resource taken back mismatches the one lent.");
}

}
