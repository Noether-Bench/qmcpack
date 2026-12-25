

#ifndef SIMLIB_TMOVEOPERATOR_H
#define SIMLIB_TMOVEOPERATOR_H

#include "NonlocalMoveMode.h"
#include "TmoveRecord.h"

namespace simlib
{
class TmoveOperator
{
public:
  using WorkFloatType = TmoveRecord::WorkFloatType;
  using PointVec  = TmoveRecord::PointVec;

  TmoveOperator();
  TmoveOperator(const NonlocalMoveMode tmove_kind, const double tau, const double alpha, const double gamma);

  NonlocalMoveMode nonlocalMoveMode() const { return move_policy_; }

  void put(xmlNodePtr cur);

  const TmoveRecord* pickTmove(WorkFloatType rand_draw, const std::vector<TmoveRecord>& txy);

  inline const TmoveRecord* pickTmove(WorkFloatType rand_draw, int iel) { return pickTmove(rand_draw, moves_per_elec_[iel]); }

  void bucketByElec(size_t electron_bucket_total, const std::vector<TmoveRecord>& txy);

private:
  NonlocalMoveMode move_policy_;
  WorkFloatType time_step_;
  WorkFloatType damping_coef_;
  WorkFloatType limit_coef_;
  WorkFloatType posScale;
  WorkFloatType negScale;
  std::vector<WorkFloatType> cum_weights_;
  std::vector<std::vector<TmoveRecord>> moves_per_elec_;
};

}
#endif
