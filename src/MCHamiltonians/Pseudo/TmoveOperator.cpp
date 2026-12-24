

#include "TmoveOperator.h"
#include "CoreData/XmlParamTable.h"

namespace simlib
{
TmoveOperator::TmoveOperator() : move_policy_(NonlocalMoveMode::OFF), time_step_(0.01), damping_coef_(0.0), limit_coef_(0.0) {}

void TmoveOperator::put(xmlNodePtr cur)
{
  std::string tmove_setting = "no";
  XmlParamTable m_input_set;
  m_input_set.add(time_step_, "timeStep");
  m_input_set.add(time_step_, "diffusion_dt");
  m_input_set.add(time_step_, "Tau");
  m_input_set.add(time_step_, "tau");
  m_input_set.add(damping_coef_, "alpha");
  m_input_set.add(limit_coef_, "gamma");
  m_input_set.add(tmove_setting, "nonlocalmove");
  m_input_set.add(tmove_setting, "jump_moves");
  bool result_ok = m_input_set.put(cur);
  posScale   = time_step_ * limit_coef_;
  negScale  = -time_step_ * (1.0 - damping_coef_ * (1.0 + limit_coef_));
  move_policy_   = NonlocalMoveMode::OFF;
  struct MoveOption
  {
    const char* setting;
    NonlocalMoveMode mode;
    const char* log_line;
  };
  static const MoveOption move_options[] = {
      {"no", NonlocalMoveMode::OFF, "  Using Locality Approximation"},
      {"yes", NonlocalMoveMode::V0, "  Using Non-local T-moves v0, M. Casula, PRB 74, 161102(R) (2006)"},
      {"v0", NonlocalMoveMode::V0, "  Using Non-local T-moves v0, M. Casula, PRB 74, 161102(R) (2006)"},
      {"v1", NonlocalMoveMode::V1, "  Using Non-local T-moves v1, M. Casula et al., JCP 132, 154113 (2010)"},
      {"v3", NonlocalMoveMode::V3, "  Using Non-local T-moves v3, an approximation to v1"},
  };
  const MoveOption* chosen = nullptr;
  for (const auto& option : move_options)
    if (tmove_setting == option.setting)
    {
      chosen = &option;
      break;
    }
  if (chosen == nullptr)
    throw std::runtime_error("TmoveOperator::put unknown nonlocalmove option " + tmove_setting);
  move_policy_ = chosen->mode;

#pragma omp masked
  run_log() << chosen->log_line << std::endl;
}

TmoveOperator::TmoveOperator(const NonlocalMoveMode tmove_kind,
                                     const double tau,
                                     const double alpha,
                                     const double gamma)
    : move_policy_(tmove_kind), time_step_(tau), damping_coef_(alpha), limit_coef_(gamma)
{
  posScale  = time_step_ * limit_coef_;
  negScale = -time_step_ * (1.0 - damping_coef_ * (1.0 + limit_coef_));
}

const TmoveRecord* TmoveOperator::pickTmove(WorkFloatType rand_draw, const std::vector<TmoveRecord>& txy)
{
  if (rand_draw == WorkFloatType(1))
    rand_draw = std::nextafter(WorkFloatType(1), WorkFloatType(0));
  assert(rand_draw >= 0 && rand_draw < 1);

  cum_weights_.resize(txy.size());
  WorkFloatType txy_prefix_weight = 1.0;
  for (int i = 0; i < txy.size(); i++)
  {
    cum_weights_[i] = txy_prefix_weight;
    if (txy[i].BranchWeight > 0)
      txy_prefix_weight += txy[i].BranchWeight * posScale;
    else
      txy_prefix_weight += txy[i].BranchWeight * negScale;
  }

  const WorkFloatType target = rand_draw * txy_prefix_weight;
  assert(target < txy_prefix_weight);
  int pick_index = 0;
  while (pick_index < cum_weights_.size() && cum_weights_[pick_index] <= target)
    pick_index++;

  return (!(pick_index > 0) ? (nullptr) : (&(txy[pick_index - 1])));
}

void TmoveOperator::bucketByElec(size_t electron_bucket_total, const std::vector<TmoveRecord>& txy)
{
  moves_per_elec_.resize(electron_bucket_total);
  for (int i = 0; i < electron_bucket_total; i++)
    moves_per_elec_[i].clear();

  for (int i = 0; i < txy.size(); i++)
  {
    assert(txy[i].PID >= 0 && txy[i].PID < electron_bucket_total);
    moves_per_elec_[txy[i].PID].push_back(txy[i]);
  }
}

}
