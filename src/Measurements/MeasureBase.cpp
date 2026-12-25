
#include "Transport/MpiContext.h"
#include "MeasureBase.h"
#include "MCHamiltonians/MCHamiltonian.h"

namespace simlib
{
using WorkFloat = MeasureBase::WorkFloat;

MeasureBase::MeasureBase(DataScope storage_scope, const std::string& name, const std::string& type)
    : storage_scope_(storage_scope), estimator_name_(name), type_tag_(type), accumulated_weight_(0)
{}

MeasureBase::MeasureBase(const MeasureBase& oth)
    : storage_scope_(oth.storage_scope_), estimator_name_(oth.estimator_name_), type_tag_(oth.type_tag_), accumulated_weight_(0)
{}

void MeasureBase::write(h5io_store& file)
{
  if (hdf_descriptors_.empty())
    return;
  for (auto& h5d : hdf_descriptors_)
    h5d.write(storage_.data(), file);
  file.pop();
}

void MeasureBase::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  for (MeasureBase& cohort_est : erased_operator_list)
  {
    std::transform(storage_.begin(), storage_.end(), cohort_est.tallyData().begin(), storage_.begin(), std::plus<>{});
    accumulated_weight_ += cohort_est.accumulated_weight_;
  }
}

void MeasureBase::zero(RefList<MeasureBase>& erased_operator_list)
{
  for (MeasureBase& cohort_est : erased_operator_list)
    cohort_est.zero();
}

void MeasureBase::scaleByWeight(MCTRAITS::WorkFloatType invTotalWeight)
{
  for (MCTRAITS::WorkFloatType& elem : storage_)
    elem *= invTotalWeight;
}

void MeasureBase::serializeToBuffer(PackedBuffer<WorkFloat>& buffer) const { buffer.add(storage_.begin(), storage_.end()); }

void MeasureBase::deserializeFromBuffer(PackedBuffer<WorkFloat>& buffer) { buffer.get(storage_.begin(), storage_.end()); }

void MeasureBase::zero(RefList<MeasureBase>& erased_operator_list) const
{
  for (MeasureBase& cohort_est : erased_operator_list)
    cohort_est.zero();
}

void MeasureBase::zero()
{
  if (storage_scope_ == DataScope::rank || storage_scope_ == DataScope::cohort)
    std::fill(storage_.begin(), storage_.end(), 0.0);
  else
    storage_.clear();
  accumulated_weight_ = 0;
}

}
