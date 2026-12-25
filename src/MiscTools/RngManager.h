
#ifndef CORE_RNGMANAGER_H__
#define CORE_RNGMANAGER_H__

#include "ConfigDefs.h"
#include "CoreData/CoreElementBase.h"
#include "MiscTools/DefaultRng.h"
#include "MiscTools/PrimeTable.h"
#include "hdf/h5io_store.h"
#include "type_traits/template_kinds.hpp"

#include <libxml/xpath.h>

#include <memory>

class MpiContext;

namespace simlib
{
class RngManager : public CoreElementBase
{
public:
  using RngEngine = RngInterface<MCTraits::FullReal>;
  using state_word_type = RngEngine::state_word_type;
  static PrimeTable<state_word_type> SeedPrimes;
  static OwnedPtrList<RngEngine> ChildRngs;

  RngManager(const char* attribute_name = "random");

  static OwnedPtrList<RngEngine>& getChildRngs();
  static RefList<RngEngine> getChildRngRefs();

  bool get(std::ostream& os) const override;
  bool put(std::istream& is) override;
  bool put(xmlNodePtr cur) override;
  void reset() override;

  static void derive_seeds();
  static void spawn_child_rngs();

  xmlNodePtr initialize(xmlXPathContextPtr);

  static void read(const std::string& shard_path, MpiContext& comm);
  static void write(const std::string& shard_path, MpiContext& comm);
  static void write(const RefList<RngEngine>& rng, const std::string& shard_path, MpiContext& comm);
  static void load_per_rank(h5io_store& hin, MpiContext& comm);
  static void store_per_rank(const RefList<RngEngine>& rng, h5io_store& output_archive, MpiContext& comm);
  static void load_on_root(h5io_store& hin, MpiContext& comm);
  static void store_on_root(const RefList<RngEngine>& rng, h5io_store& output_archive, MpiContext& comm);

private:
  bool NeedsInit;
  xmlNodePtr savedNode;
  static state_word_type SeedOffset;
};
}

#endif
