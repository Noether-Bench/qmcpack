

#include <ConfigDefs.h>
#include "Threading/OmpSupport.h"
#include "CoreData/AttributeCollection.h"
#include "RngManager.h"
#include "MiscTools/StopWatch.h"
#include "hdf/WalkerFileFormat.h"
#include "hdf/h5io_store.h"
#include "Transport/CollectiveOps.h"
#include "MiscTools/WordTokenizer.h"
#include "CoreData/XmlDocWrapper.h"

namespace simlib
{
PrimeTable<RngManager::state_word_type> RngManager::SeedPrimes;
OwnedPtrList<RngManager::RngEngine> RngManager::ChildRngs;
RngInterface<MCTraits::FullReal>::state_word_type RngManager::SeedOffset = 11u;

RngManager::RngManager(const char* attribute_name)
    : CoreElementBase(attribute_name), NeedsInit(true), savedNode(NULL)
{}

OwnedPtrList<RngManager::RngEngine>& RngManager::getChildRngs()
{
  if (ChildRngs.size() == 0)
  {
    run_warning() << "  Initializing global RngManager! "
                  << "This message should not be seen in production code but only in units tests." << std::endl;
    derive_seeds();
  }
  return ChildRngs;
}

RefList<RngManager::RngEngine> RngManager::getChildRngRefs()
{
  auto& child_gens = getChildRngs();
  RefList<RngEngine> rng_handles;
  for (auto& child : child_gens)
    rng_handles.push_back(*child);
  return rng_handles;
}

bool RngManager::get(std::ostream& os) const
{
  if (omp_get_max_threads() > 1)
  {
    for (int ip = 0; ip < omp_get_max_threads(); ip++)
    {
      ChildRngs[ip]->write(os);
      os << std::endl;
    }
  }
  else
  {
    GlobalRng.write(os);
  }
  return true;
}

bool RngManager::put(std::istream& is) { return true; }

void RngManager::reset() { derive_seeds(); }

void RngManager::derive_seeds()
{
  int pid         = CORE::GlobalMpiContext->rank();
  int writer_count      = CORE::GlobalMpiContext->size();
  state_word_type init_seed = static_cast<state_word_type>(std::time(0)) % 1024;
  CORE::GlobalMpiContext->broadcastFromRoot(init_seed);
  SeedOffset = init_seed;
  std::vector<state_word_type> rankSeeds;
  RngManager::SeedPrimes.get(SeedOffset, writer_count * (omp_get_max_threads() + 2), rankSeeds);
  GlobalRng.init(rankSeeds[pid]);
  spawn_child_rngs();
}

void RngManager::spawn_child_rngs()
{
  int nthreads = omp_get_max_threads();
  int n        = nthreads - ChildRngs.size();
  while (n)
  {
    ChildRngs.push_back(std::make_unique<DefaultRng>());
    n--;
  }
  int rank       = CORE::GlobalMpiContext->rank();
  int writer_count     = CORE::GlobalMpiContext->size();
  int seed_base = SeedOffset + writer_count + nthreads * rank;
  std::vector<state_word_type> local_primes;
  SeedPrimes.get(seed_base, nthreads, local_primes);
  for (int ip = 0; ip < nthreads; ip++)
    ChildRngs[ip]->init(local_primes[ip]);
}

xmlNodePtr RngManager::initialize(xmlXPathContextPtr xpathContext)
{
  CoreXPathObject rng_query("//random", xpathContext);
  put(rng_query[0]);
  return savedNode;
}

bool RngManager::put(xmlNodePtr cur)
{
  if (NeedsInit)
  {
    bool use_mpi = true;
    int seed_request = -1;
    if (cur != NULL)
    {
      std::string entry_name("yes");
      CoreAttributeSet attributeReader;
      attributeReader.add(entry_name, "parallel");
      attributeReader.add(seed_request, "seed");
      attributeReader.put(cur);
      if (entry_name == "0" || entry_name == "false" || entry_name == "no")
        use_mpi = false;
    }
    int writer_count = 1;
    int pid    = 0;
    if (use_mpi)
    {
      pid    = CORE::GlobalMpiContext->rank();
      writer_count = CORE::GlobalMpiContext->size();
    }

    run_summary() << std::endl;
    run_summary() << " GlobalRng Number" << std::endl;
    run_summary() << " -------------" << std::endl;
    if (seed_request < 0)
    {
      seed_request = static_cast<int>(static_cast<state_word_type>(std::time(0)) % 1024);
      run_summary() << "  Offset for the random ordinal seeds based on time: " << seed_request << std::endl;
      CORE::GlobalMpiContext->broadcastFromRoot(seed_request);
    }
    else
    {
      seed_request %= 1024;
      run_summary() << "  Offset for the random ordinal seeds from input file (mod 1024): " << seed_request << std::endl;
    }
    run_summary() << std::endl;
    SeedOffset = seed_request;
    std::vector<state_word_type> rankSeeds;
    SeedPrimes.get(SeedOffset, writer_count * (omp_get_max_threads() + 2), rankSeeds);
    GlobalRng.init(rankSeeds[pid]);
    run_log() << "  Range of prime numbers to use as seeds over processors and threads = " << rankSeeds[0] << "-"
              << rankSeeds[writer_count * omp_get_max_threads()] << std::endl;
    run_log() << std::endl;

    spawn_child_rngs();
    NeedsInit = false;
  }
  else
    reset();
  return true;
}

void RngManager::read(const std::string& shard_path, MpiContext& comm)
{
  std::string hdf_file_path = shard_path + ".random.h5";
  h5io_store hin;
  if (comm.rank() == 0 && !hin.open(hdf_file_path, H5F_ACC_RDONLY))
    throw std::runtime_error("RngManager::read cannot open " + hdf_file_path);
  load_on_root(hin, comm);
}

void RngManager::write(const std::string& shard_path, MpiContext& comm)
{ write(ownedAsRefList(ChildRngs), shard_path, comm); }

void RngManager::write(const RefList<RngEngine>& rng, const std::string& shard_path, MpiContext& comm)
{
  std::string hdf_file_path = shard_path + ".random.h5";
  h5io_store output_archive;
  if (comm.rank() == 0 && !output_archive.create(hdf_file_path))
    throw std::runtime_error("RngManager::write cannot create " + hdf_file_path);
  store_on_root(rng, output_archive, comm);
}

void RngManager::load_per_rank(h5io_store& hin, MpiContext& comm)
{
  const size_t nthreads  = static_cast<size_t>(omp_get_max_threads());
  const size_t team_size = static_cast<size_t>(comm.size());
  const size_t proc_rank = static_cast<size_t>(comm.rank());

  std::vector<state_word_type> vt, mt;
  FixedVector<int, 3> current_shape(comm.size(), nthreads, GlobalRng.state_size());
  FixedVector<int, 3> saved_shape(3, 0);

  hin.push(hdf::primary_state);
  hin.read(saved_shape, "nprocs_nthreads_statesize");

  if (saved_shape[0] != current_shape[0] || saved_shape[1] != current_shape[1] || saved_shape[2] != current_shape[2])
  {
    run_log() << "Mismatched random ordinal generators."
              << "\n  Number of procs in streams : old=" << saved_shape[0] << " new= " << current_shape[0]
              << "\n  Number of threads in streams : old=" << saved_shape[1] << " new= " << current_shape[1]
              << "\n  State size per stream : old=" << saved_shape[2] << " new= " << current_shape[2]
              << "\n  Using the random streams generated at the initialization.\n";
    return;
  }
  run_log() << "  Restart from the random ordinal streams from the earlier configuration.\n";

  vt.resize(nthreads * GlobalRng.state_size());
  mt.resize(GlobalRng.state_size());

  std::array<size_t, 2> dataset_extent{team_size * nthreads, GlobalRng.state_size()};
  std::array<size_t, 2> per_rank_sizes{nthreads, GlobalRng.state_size()};
  std::array<size_t, 2> offsets{proc_rank * nthreads, 0};

  hin.push("random");
  h5io_slab_view<std::vector<state_word_type>, 2> block_view(vt, dataset_extent, per_rank_sizes, offsets);
  hin.read(block_view, GlobalRng.EngineLabel);

  hin.pop();
  hin.push("random_master");
  dataset_extent[0]   = comm.size();
  per_rank_sizes[0]  = 1;
  offsets[0] = comm.rank();
  h5io_slab_view<std::vector<state_word_type>, 2> slab_view(mt, dataset_extent, per_rank_sizes, offsets);
  hin.read(slab_view, GlobalRng.EngineLabel);
  hin.close();

  std::vector<state_word_type>::iterator state_it(vt.begin());
  for (int ip = 0; ip < nthreads; ip++, state_it += dataset_extent[1])
  {
    std::vector<state_word_type> c(state_it, state_it + dataset_extent[1]);
    ChildRngs[ip]->load(c);
  }
  GlobalRng.load(mt);
}

void RngManager::store_per_rank(const RefList<RngEngine>& rng, h5io_store& output_archive, MpiContext& comm)
{
  const size_t nthreads  = static_cast<size_t>(omp_get_max_threads());
  const size_t team_size = static_cast<size_t>(comm.size());
  const size_t proc_rank = static_cast<size_t>(comm.rank());

  std::vector<state_word_type> vt, mt;
  FixedVector<int, 3> saved_shape(comm.size(), nthreads, GlobalRng.state_size());
  vt.reserve(nthreads * GlobalRng.state_size());
  mt.reserve(GlobalRng.state_size());

  std::vector<state_word_type> c;
  for (int ip = 0; ip < nthreads; ++ip)
  {
    rng[ip].get().keep_samples(c);
    vt.insert(vt.end(), c.begin(), c.end());
  }
  GlobalRng.keep_samples(mt);

  std::array<size_t, 2> dataset_extent{team_size * nthreads, GlobalRng.state_size()};
  std::array<size_t, 2> per_rank_sizes{nthreads, GlobalRng.state_size()};
  std::array<size_t, 2> offsets{proc_rank * nthreads, 0};

  output_archive.push(hdf::primary_state);
  output_archive.write(saved_shape, "nprocs_nthreads_statesize");

  output_archive.push("random");
  h5io_slab_view<std::vector<state_word_type>, 2> block_view(vt, dataset_extent, per_rank_sizes, offsets);
  output_archive.write(block_view, GlobalRng.EngineLabel);
  output_archive.pop();

  dataset_extent[0]   = comm.size();
  per_rank_sizes[0]  = 1;
  offsets[0] = comm.rank();
  output_archive.push("random_master");
  h5io_slab_view<std::vector<state_word_type>, 2> slab_view(mt, dataset_extent, per_rank_sizes, offsets);
  output_archive.write(slab_view, GlobalRng.EngineLabel);
  output_archive.close();
}

void RngManager::load_on_root(h5io_store& hin, MpiContext& comm)
{
  const size_t nthreads  = static_cast<size_t>(omp_get_max_threads());
  const size_t team_size = static_cast<size_t>(comm.size());
  const size_t proc_rank = static_cast<size_t>(comm.rank());

  std::vector<state_word_type> vt, states_all, mt, master_all;
  FixedVector<size_t, 3> current_shape(team_size, nthreads, GlobalRng.state_size());
  FixedVector<size_t, 3> saved_shape;
  std::array<size_t, 2> dataset_extent{team_size * nthreads, GlobalRng.state_size()};

  if (comm.rank() == 0)
  {
    hin.push(hdf::primary_state);
    hin.read(saved_shape, "nprocs_nthreads_statesize");
  }

  comm.broadcastFromRoot(saved_shape);

  if (saved_shape[0] != current_shape[0] || saved_shape[1] != current_shape[1] || saved_shape[2] != current_shape[2])
  {
    run_log() << "Mismatched random ordinal generators."
              << "\n  Number of procs in streams : old=" << saved_shape[0] << " new= " << current_shape[0]
              << "\n  Number of threads in streams : old=" << saved_shape[1] << " new= " << current_shape[1]
              << "\n  State size per stream : old=" << saved_shape[2] << " new= " << current_shape[2]
              << "\n  Using the random streams generated at the initialization.\n";
    return;
  }
  run_log() << "  Restart from the random ordinal streams from the earlier configuration.\n";

  vt.resize(nthreads * GlobalRng.state_size());
  mt.resize(GlobalRng.state_size());

  if (comm.rank() == 0)
  {
    hin.push("random");
    states_all.resize(nthreads * GlobalRng.state_size() * comm.size());
    hin.loadReshapedBlock(states_all, dataset_extent, GlobalRng.EngineLabel);
    hin.pop();

    dataset_extent[0] = comm.size();
    master_all.resize(GlobalRng.state_size() * comm.size());
    hin.push("random_master");
    hin.loadReshapedBlock(master_all, dataset_extent, GlobalRng.EngineLabel);
    hin.close();
  }

  if (!(comm.size() > 1)) {
    copy(states_all.begin(), states_all.end(), vt.begin());
    copy(master_all.begin(), master_all.end(), mt.begin());
  } else {
    comm.distributeFromRoot(states_all, vt);
    comm.distributeFromRoot(master_all, mt);
  }

  std::vector<state_word_type>::iterator state_it(vt.begin());
  for (int i = 0; i < nthreads; i++, state_it += dataset_extent[1])
  {
    std::vector<state_word_type> c(state_it, state_it + dataset_extent[1]);
    ChildRngs[i]->load(c);
  }
  GlobalRng.load(mt);
}

void RngManager::store_on_root(const RefList<RngEngine>& rng, h5io_store& output_archive, MpiContext& comm)
{
  const size_t nthreads  = static_cast<size_t>(omp_get_max_threads());
  const size_t team_size = static_cast<size_t>(comm.size());
  const size_t proc_rank = static_cast<size_t>(comm.rank());

  std::vector<state_word_type> vt, states_all, mt, master_all;
  std::array<size_t, 2> dataset_extent{team_size * nthreads, GlobalRng.state_size()};
  FixedVector<size_t, 3> saved_shape(team_size, nthreads, GlobalRng.state_size());
  vt.reserve(nthreads * GlobalRng.state_size());
  mt.reserve(GlobalRng.state_size());

  for (int i = 0; i < nthreads; ++i)
  {
    std::vector<state_word_type> c;
    rng[i].get().keep_samples(c);
    vt.insert(vt.end(), c.begin(), c.end());
  }
  GlobalRng.keep_samples(mt);

  if (!(comm.size() > 1)) {
    states_all = vt;
    master_all = mt;
  } else {
    states_all.resize(vt.size() * comm.size());
    master_all.resize(mt.size() * comm.size());
    comm.collectToRoot(vt, states_all);
    comm.collectToRoot(mt, master_all);
  }

  if (comm.rank() == 0)
  {
    output_archive.push(hdf::primary_state);
    output_archive.write(saved_shape, "nprocs_nthreads_statesize");

    output_archive.push("random");
    output_archive.storeReshapedBlock(states_all, dataset_extent, GlobalRng.EngineLabel);
    output_archive.pop();

    dataset_extent[0] = comm.size();
    output_archive.push("random_master");
    output_archive.storeReshapedBlock(master_all, dataset_extent, GlobalRng.EngineLabel);
    output_archive.close();
  }
}
}
