

#ifndef SIMLIB_REPLICA_H
#define SIMLIB_REPLICA_H

#include "CoreContainers/CoreMatrix.h"
#include "MinimalCollections/BoundedMatrix.hpp"
#include "Arenas/PackedBuffer.h"
#include "Arenas/ArenaBuffer.h"
#include "MCDrivers/Population/WalkerSlots.h"

namespace simlib
{
template<typename value_traits, typename particle_traits>
class Replica
{
public:
  using WP = WalkerSlots::SlotIndex;
  enum
  {
    DIM = value_traits::DIM
  };
  using WorkFloatType = typename value_traits::WorkFloatType;
  using FullReal = typename value_traits::FullReal;
  using ValueType = typename value_traits::ValueType;
  using ParticleCoordList = typename particle_traits::ParticleCoordList;
  using ParticleRealList = typename particle_traits::ParticleRealList;
  using ParticleDerivVec = typename particle_traits::ParticleDerivVec;
  using ParticleSecondDeriv = typename particle_traits::ParticleSecondDeriv;
  using ParticleValue = typename particle_traits::ParticleValue;

  using PropertyTable_t = BoundedMatrix<FullReal, std::allocator<FullReal>>;

  using WfStorage_t = ArenaBuffer<FullReal>;
  using FlatBuffer_t   = PackedBuffer<WorkFloatType>;

private:
  long replica_serial_ = 0;
  long source_serial_ = 0;

public:
  int LineageDepth = 0;
  int Age = 0;
  FullReal BranchWeight = 1.0;
  FullReal CopyCount = 1.0;
  bool TransferBusy;

  bool isModified = true;

  ParticleCoordList R;

  ParticleRealList spin_moves;
  ParticleDerivVec G;
  ParticleSecondDeriv L;
  PropertyTable_t PropertyStore;

  WfStorage_t WfStorage;
  size_t block_limit, scalar_limit;

#ifndef NDEBUG
private:
  bool was_transferred_ = false;

public:
  bool get_was_transferred() const { return was_transferred_; }

#endif

  inline explicit Replica(int particle_tally = 0) : PropertyStore(1, WP::PROPERTY_COUNT, 1, WP::PROPERTY_CAP)
  {
    if (particle_tally > 0)
      resize(particle_tally);
  }

  Replica(const Replica& a) : PropertyStore(1, WP::PROPERTY_COUNT, 1, WP::PROPERTY_CAP) { copyStateFrom(a); }

  Replica(const Replica& a, long walker_serial, long parent_id) : PropertyStore(1, WP::PROPERTY_COUNT, 1, WP::PROPERTY_CAP)
  {
    copyStateFrom(a);
    replica_serial_ = walker_serial;
    source_serial_ = parent_id;
  }

  inline explicit Replica(long walker_serial, long parent_id, int particle_tally = 0)
      : replica_serial_(walker_serial), source_serial_(parent_id), PropertyStore(1, WP::PROPERTY_COUNT, 1, WP::PROPERTY_CAP)
  {
    if (particle_tally > 0)
      resize(particle_tally);
  }

  inline Replica& operator=(const Replica& a)
  {
    if (this != &a)
      copyStateFrom(a);
    return *this;
  }

  inline void copyStateFrom(const Replica& a)
  {
    replica_serial_   = a.replica_serial_;
    source_serial_   = a.source_serial_;
    LineageDepth   = a.LineageDepth;
    Age          = a.Age;
    BranchWeight       = a.BranchWeight;
    CopyCount = a.CopyCount;
    if (R.size() != a.R.size())
      resize(a.R.size());
    R = a.R;
    if (spin_moves.size() != a.spin_moves.size())
      resize(a.spin_moves.size());
    spin_moves = a.spin_moves;
    G = a.G;
    L = a.L;
    PropertyStore.copy(a.PropertyStore);
    WfStorage    = a.WfStorage;
    block_limit  = a.block_limit;
    scalar_limit = a.scalar_limit;
  }

  void setReplicaSerial(long walker_serial) { replica_serial_ = walker_serial; }

  void setSourceSerial(long parent_id) { source_serial_ = parent_id; }

  inline void resize(int particle_tally)
  {
    R.resize(particle_tally);
    spin_moves.resize(particle_tally);
    G.resize(particle_tally);
    L.resize(particle_tally);
  }

  inline void reset()
  {
    Age          = 0;
    CopyCount = 1.0e0;
    BranchWeight       = 1.0e0;
  }

  long getSourceSerial() const { return source_serial_; }

  inline FullReal* getPropertyData() { return PropertyStore.data(); }

  inline const FullReal* getPropertyData() const { return PropertyStore.data(); }

  inline FullReal* getPropertyData(int i) { return PropertyStore[i]; }

  inline const FullReal* getPropertyData(int i) const { return PropertyStore[i]; }

  void declareWalkerFields()
  {
    assert(WfStorage.size() == 0);
    WfStorage.add(replica_serial_);
    WfStorage.add(source_serial_);
    WfStorage.add(LineageDepth);
    WfStorage.add(Age);
    assert(R.size() != 0);
    WfStorage.add(R.head_ptr(), R.tail_ptr());
    assert(spin_moves.size() != 0);
    WfStorage.add(spin_moves.head_ptr(), spin_moves.tail_ptr());
    assert(G.size() != 0);
    WfStorage.add(G.head_ptr(), G.tail_ptr());
    assert(L.size() != 0);
    WfStorage.add(L.head_ptr(), L.tail_ptr());
    WfStorage.add(PropertyStore.data(), PropertyStore.data() + PropertyStore.capacity());

    block_limit  = WfStorage.current();
    scalar_limit = WfStorage.get_scalar_cursor();
  }

  void readStateFromBuffer()
  {
    assert(WfStorage.size() != 0);
    WfStorage.rewind();
    WfStorage >> replica_serial_ >> source_serial_ >> LineageDepth >> Age;
    assert(R.size() != 0);
    WfStorage.get(R.head_ptr(), R.tail_ptr());
    assert(spin_moves.size() != 0);
    WfStorage.get(spin_moves.head_ptr(), spin_moves.tail_ptr());
    assert(G.size() != 0);
    WfStorage.get(G.head_ptr(), G.tail_ptr());
    assert(L.size() != 0);
    WfStorage.get(L.head_ptr(), L.tail_ptr());
    WfStorage.get(PropertyStore.data(), PropertyStore.data() + PropertyStore.capacity());
    assert(block_limit == WfStorage.current());
    assert(scalar_limit == WfStorage.get_scalar_cursor());
  }

  void packToBuffer()
  {
    WfStorage.rewind();
    WfStorage << replica_serial_ << source_serial_ << LineageDepth << Age;
    WfStorage.put(R.head_ptr(), R.tail_ptr());
    WfStorage.put(spin_moves.head_ptr(), spin_moves.tail_ptr());
    WfStorage.put(G.head_ptr(), G.tail_ptr());
    WfStorage.put(L.head_ptr(), L.tail_ptr());
    WfStorage.put(PropertyStore.data(), PropertyStore.data() + PropertyStore.capacity());
    assert(block_limit == WfStorage.current());
    assert(scalar_limit == WfStorage.get_scalar_cursor());
  }

  template<class Msg>
  inline Msg& getFromMessage(Msg& m)
  {
    if (!WfStorage.size())
    {
      declareWalkerFields();
      WfStorage.allocate();
    }
    m.unpackFrom(WfStorage.data(), WfStorage.size());
    readStateFromBuffer();
    return m;
  }

  long fetchWalkerId() const { return replica_serial_; }

  inline int size() const { return R.size(); }

  inline void refreshObservables(FullReal log_amplitude, FullReal phase_value, FullReal ene)
  {
    Age = 0;
    PropertyStore(WP::LOG_WAVEFUNC)      = log_amplitude;
    PropertyStore(WP::PSI_SIGN)        = phase_value;
    PropertyStore(WP::LOCAL_ENERGY_PROP) = ene;
  }

  inline void refreshObservables(FullReal log_amplitude,
                            FullReal phase_value,
                            FullReal ene,
                            FullReal r2a,
                            FullReal r2p,
                            FullReal vq)
  {
    Age                         = 0;
    PropertyStore(WP::LOG_WAVEFUNC)      = log_amplitude;
    PropertyStore(WP::PSI_SIGN)        = phase_value;
    PropertyStore(WP::LOCAL_ENERGY_PROP) = ene;
    PropertyStore(WP::SQ_DISP_ACCEPTED)  = r2a;
    PropertyStore(WP::SQ_DISP_PROPOSED)  = r2p;
    PropertyStore(WP::DRIFT_FACTOR)  = vq;
  }

  inline void markForRemoval()
  {
    CopyCount = 0;
    BranchWeight       = 0.0;
  }

  inline void reshapeProps(int n, int m) { PropertyStore.resize(n, m); }

  inline size_t memoryFootprint()
  {
    if (!WfStorage.size())
    {
      declareWalkerFields();
      WfStorage.allocate();
    }
    return WfStorage.memoryFootprint();
  }

  template<class Msg>
  inline Msg& putIntoMessage(Msg& m)
  {
    if (!WfStorage.size())
    {
      declareWalkerFields();
      WfStorage.allocate();
    }
    packToBuffer();
    m.packInto(WfStorage.data(), WfStorage.size());
    return m;
  }
};

template<class WorkFloatType, class PA>
std::ostream& operator<<(std::ostream& out, const Replica<WorkFloatType, PA>& rhs)
{
  copy(rhs.PropertyStore.begin(), rhs.PropertyStore.end(), std::ostream_iterator<double>(out, " "));
  out << std::endl;
  out << rhs.R;
  return out;
}
}

#endif
