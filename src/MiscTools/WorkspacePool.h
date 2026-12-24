
#ifndef SIMLIB_WORKSPACEPOOL_H
#define SIMLIB_WORKSPACEPOOL_H

#include <string>
#include <memory>
#include <cstddef>
#include <vector>
#include "ReusableObject.h"
#include "WorkspaceHandle.h"
#include "type_traits/RefListWithHead.h"

namespace simlib
{
class WorkspacePool
{
public:
  WorkspacePool(const std::string& name);
  WorkspacePool(const WorkspacePool&);

  const std::string& displayName() const { return tally_label_; }

  size_t size() const { return pool_items_.size(); }
  bool empty() const { return pool_items_.size() == 0; }

  size_t registerWorkspace(std::unique_ptr<ReusableObject>&& res, bool quiet = false);
  void listWorkspaces(std::ostream& os) const;

  template<class RS>
  WorkspaceHandle<RS> borrowWorkspace()
  { return dynamic_cast<RS&>(borrowWorkspaceImpl()); }

  template<class RS>
  void returnWorkspace(WorkspaceHandle<RS>& work_handle)
  { returnWorkspaceImpl(work_handle.release()); }

  void rewind(size_t borrow_pos = 0) { borrow_index_ = borrow_pos; }

private:
  ReusableObject& borrowWorkspaceImpl();
  void returnWorkspaceImpl(ReusableObject& res);

  const std::string tally_label_;
  size_t borrow_index_;
  std::vector<std::unique_ptr<ReusableObject>> pool_items_;
};

template<class CLIENT>
class WorkspaceTeamLock
{
public:
  WorkspaceTeamLock(WorkspacePool& pool_ref,
                             const RefListWithHead<CLIENT>& sharers_ref,
                             size_t borrow_pos = 0)
      : resource(pool_ref), sharers(sharers_ref), borrow_begin_(borrow_pos), active(!pool_ref.empty())
  {
    if (active)
    {
      resource.rewind(borrow_begin_);
      sharers.getHead().borrowResource(resource, sharers);
    }
  }

  ~WorkspaceTeamLock()
  {
    if (active)
    {
      resource.rewind(borrow_begin_);
      sharers.getHead().returnResource(resource, sharers);
    }
  }

  WorkspaceTeamLock(const WorkspaceTeamLock&) = delete;
  WorkspaceTeamLock(WorkspaceTeamLock&&)      = delete;

private:
  WorkspacePool& resource;
  const RefListWithHead<CLIENT>& sharers;
  const size_t borrow_begin_;
  const bool active;
};

}
#endif
