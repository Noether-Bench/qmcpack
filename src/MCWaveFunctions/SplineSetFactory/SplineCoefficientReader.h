

#ifndef SIMLIB_SPLINESET_READER_H
#define SIMLIB_SPLINESET_READER_H

#include "SplineCoefReader.h"

namespace simlib
{

template<typename ST>
class SplineBlockBase;

template<typename ST>
class SplineCoefficientReader : public SplineCoefReader
{
  std::unique_ptr<ORBITALSet> build_orbital_set(const std::string& buffer_label,
                                            int spin_component,
                                            const SplineMemLayout& mem_layout,
                                            const OrbitalRecordGroup& band_bundle) override;

public:
  SplineCoefficientReader(UsplineSetBuilder* e, bool use_complex_tables);

  void initialize_spline_collective_read(const int spin_component,
                                    const OrbitalRecordGroup& band_bundle,
                                    const FixedVector<int, 3>& half_shift,
                                    const simd_vector<int>& orbital_of_band,
                                    SplineBlockBase<ST>& grid_store,
                                    MpiContext& distributed_comm) const;
};

extern template class SplineCoefficientReader<float>;
extern template class SplineCoefficientReader<double>;

}
#endif
