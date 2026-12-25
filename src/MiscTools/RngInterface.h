
#ifndef SIMLIB_RNGINTERFACE_H
#define SIMLIB_RNGINTERFACE_H

#include <cstdint>
#include <istream>
#include <memory>
#include <ostream>
#include <vector>

namespace simlib
{
template<typename T>
class RngInterface
{
public:
  using result_type                                         = T;
  using state_word_type                                           = std::uint_fast32_t;
  virtual ~RngInterface()                                     = default;
  virtual void init(int start_seed)                           = 0;
  virtual void seed(state_word_type seed_value)                        = 0;
  virtual T operator()()                                    = 0;
  virtual void write(std::ostream& tail_cutoff) const              = 0;
  virtual void read(std::istream& rin)                      = 0;
  virtual void load(const std::vector<state_word_type>& state_in) = 0;
  virtual void keep_samples(std::vector<state_word_type>& state_out) const = 0;
  virtual size_t state_size() const                         = 0;
  virtual std::unique_ptr<RngInterface<T>> makeReplica() const  = 0;
  virtual RngInterface& operator=(const RngInterface& other) { return *this; }

protected:
  RngInterface()                  = default;
  RngInterface(const RngInterface&) = default;
};

}
#endif
