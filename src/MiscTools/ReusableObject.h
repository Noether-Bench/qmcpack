
#ifndef SIMLIB_WORKSPACE_H
#define SIMLIB_WORKSPACE_H

#include <string>
#include <memory>

namespace simlib
{
class ReusableObject
{
public:
  ReusableObject(const std::string& name) : tally_label_(name) {}
  virtual ~ReusableObject()                                 = default;
  virtual std::unique_ptr<ReusableObject> makeReplica() const = 0;
  const std::string& displayName() const { return tally_label_; }

private:
  const std::string tally_label_;
  int slot_index_ = -1;
  friend class WorkspacePool;
};

class NullWorkspace : public ReusableObject
{
public:
  NullWorkspace() : ReusableObject("Dummy") {}
  NullWorkspace(const std::string& name) : ReusableObject(name) {}
  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<NullWorkspace>(*this); }
};
}
#endif
