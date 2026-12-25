

#ifndef SIMLIB_PARAMOBJECTIVE_H
#define SIMLIB_PARAMOBJECTIVE_H

#include "ConfigDefs.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include "Transport/MpiContextHolder.h"
#include "libxml/xpath.h"
#include "BackendHandle.h"

#include <memory>

namespace simlib
{
class ParamObjectiveCohortData;
class SampleStore;

namespace test_hooks
{
class LinearStepSolverTestSupport;
}

class ParamObjective : public MpiContextHolder, public MCTraits
{
public:
  enum RecordField_OPT
  {
    LOGPSI_BASELINE = 0,
    LOGPSI_OPTIMIZED  = 1,
    ENERGY_FULL   = 2,
    ENERGY_BASELINE = 3,
    ENERGY_CURRENT   = 4,
    SAMPLE_WEIGHT     = 5
  };
  enum SumSlot_OPT
  {
    SUM_ENERGY_RAW = 0,
    SUM_ENERGY_SQ_RAW,
    SUM_ABS_ENERGY_RAW,
    SUM_ENERGY_WEIGHTED,
    SUM_ENERGY_SQ_WEIGHTED,
    SUM_ABS_ENERGY_WEIGHTED,
    SUM_WEIGHT,
    SUM_WEIGHT_SQ,
    SUM_SLOT_COUNT
  };

  using Result_t  = simlib::MCTraits::ValueType;
  using ResultReal = simlib::MCTraits::WorkFloatType;

  using ReweightSum  = MCTraits::FullTypes::WorkFloatType;
  using FullReal = MCTraits::FullReal;

  ParamObjective(ParticleSystem& w,
                  TrialWF& psi,
                  MCHamiltonian& h,
                  SampleStore& draw_total,
                  const std::vector<int>& walkers_per_cohort,
                  MpiContext& comm);

  virtual ~ParamObjective();

  bool put(xmlNodePtr cur);
  void resetCostSettings(std::vector<xmlNodePtr>& cset);
  bool h5DumpEnabled;
  bool CI_CoeffsSaved;
  std::string h5outpath;
  int getParamKind(int i) const { return tunable_params.getParamKind(i); }
  ResultReal& TunableAt(int i) { return tunable_params[i]; }
  Result_t TunableAt(int i) const { return tunable_params[i]; }

  ResultReal evaluateTotalCost();
  void logEstimates();
  virtual void EvalCostGrad(std::vector<ResultReal>& ParamGradient,
                        const std::vector<ResultReal>& PM,
                        ResultReal FiniteDiffStep = 0);
  inline int queryParamCount() const { return tunable_params.size(); }
  inline void setSampleCount(int newSampleCount) { ReplicaCount = newSampleCount; }
  inline int getSampleCount() const { return ReplicaCount; }
  virtual void syncPsiParams(bool finishing_reset = false);

  virtual ReweightSum reweightSamples(bool wantGradient = true);

  bool isEffectiveSampleFractionOk(ReweightSum effective_sample_fraction) const;

  inline void queryParamKinds(std::vector<int>& types) const { return tunable_params.collectParamKinds(types); }

  void writeParamReport();

  void writeParamReportH5();

  void setWaveFunctionElement(xmlNodePtr cur) { m_wfRoot = cur; }

  void assignEnergyTarget(ResultReal et);

  void setOutputPrefix(const std::string& fileRootName) { OutputPrefix = fileRootName; }

  void setOutputTarget(std::ostream* os) { log_stream = os; }

  void registerCoefficientVars(xmlXPathContextPtr xpathContext, const char* cname);

  void printJastrowParams(xmlNodePtr cur, std::string& real_attr_names);

  void registerJastrowVars(xmlXPathContextPtr xpathContext, const char* cname);

  virtual ResultReal fillOverlapEnergyMatrices(Table2D<ResultReal>& LhsOperand, Table2D<ResultReal>& RhsOperand);

  virtual ResultReal buildEnergyVec(std::vector<ResultReal>& ham);
  virtual void applyOverlapMatrix(const std::vector<ResultReal>& param, std::vector<ResultReal>& overlapProduct);

  virtual void loadSampleConfigs(const std::string& fileRootName);

  virtual void evaluateSampleStatistics(BackendHandle& handle);
  virtual void evaluateSampleStatisticsSR(BackendHandle& handle);

  void bindRandomGens(RefList<RngInterface<FullReal>> r);

  inline void setGradRequested(bool tf) { wantGradients = tf; }

  inline bool getGradRequested() const { return wantGradients; }

  inline const TunableParamSet& getTunableParams() const { return tunable_params; }

  inline ResultReal getSpreadMeasure() const
  {
    return SlotSums[SUM_ENERGY_SQ_WEIGHTED] / SlotSums[SUM_WEIGHT] -
        (SlotSums[SUM_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT]) * (SlotSums[SUM_ENERGY_WEIGHTED] / SlotSums[SUM_WEIGHT]);
  }

protected:
  ParticleSystem& W;

  TrialWF& Psi;

  MCHamiltonian& H;

  int ErrPower;
  int ReplicaCount;
  ResultReal energy_term_wt, variance_cost_weight, abs_cost_weight, w_w;
  ResultReal WeightedCostTotal;
  ResultReal EnergyTarget;
  ResultReal EnergyTargetEff;
  ResultReal MinWalkerFrac;
  ResultReal WeightCap;
  ResultReal meanEnergyRaw;
  ResultReal varianceRaw;
  ResultReal mean_energy_weighted;
  ResultReal variance_weighted;
  ResultReal mean_abs_energy_weighted;

  ResultReal weight_mix;
  ResultReal sampler_scale;
  bool wantGradients;
  std::string excitedStateStr;
  bool isExcitedState;
  double level_shift;

  TunableParamSet tunable_params;
  TunableParamSet InitialParams;

  std::ostream* log_stream;
  xmlNodePtr m_wfRoot;
  xmlDocPtr m_out_doc;
  std::map<std::string, xmlNodePtr> paramXmlMap;
  std::map<std::string, xmlNodePtr> coeffXmlMap;
  std::map<std::string, std::pair<xmlNodePtr, std::string>> attrNodeMap;
  std::string OutputPrefix;

  OwnedPtrList<RngInterface<FullReal>> RngBackup;
  std::vector<RngInterface<FullReal>*> MoverRandomGens;

  std::vector<std::string> optimized_param_names;

  std::vector<ResultReal> SlotSums;
  Table2D<ResultReal> RecordTable;

  Table2D<ResultReal> RecordTableLocal_;

  Table2D<Result_t> DerivTable_;
  Table2D<ResultReal> HDerivTable_;

  SampleStore& draw_count_;

  int rank_sample_count_;

  std::vector<int> walkers_per_cohort_;

  WallTimer& config_validate_timer_;
  WallTimer& reweight_timer_;
  WallTimer& overlap_build_timer_;

  using ParticleDerivVec  = ParticleSystem::ParticleDerivVec;
  using ParticleSecondDeriv = ParticleSystem::ParticleSecondDeriv;
  std::vector<ParticleDerivVec*> paramLogDeriv;
  std::vector<ParticleSecondDeriv*> logPsiLaplacians;

  void refreshXmlNodes();

  bool overwrite_vp_out;

  UniqueTunableRefs gatherTunableObjects(TrialWF& psi) const;

  void resetTunableObjects(TrialWF& psi, const TunableParamSet& tunable_variables) const;

  friend test_hooks::LinearStepSolverTestSupport;
};
}
#endif
