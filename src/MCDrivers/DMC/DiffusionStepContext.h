
#include <Pseudo/TmoveOperator.h>
#include "TensorDiffusion.h"

namespace simlib
{
class DiffusionBatched::DiffusionStepContext : public StepRngHolder
{
public:
  DiffusionStepContext(RngInterface<FullReal>& rng_source, TmoveOperator&& nonlocal_operator, bool use_second_order_move)
      : StepRngHolder(rng_source),
        nonlocal_operator(nonlocal_operator),
        second_order_workspace(use_second_order_move ? std::make_unique<TensorDiffusion::MoveScratch>() : nullptr)
  {}

  TmoveOperator nonlocal_operator;
  std::unique_ptr<TensorDiffusion::MoveScratch> second_order_workspace;
};
}
