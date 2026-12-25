


#ifndef SIMLIB_ATOM_ORBITAL_READER_H
#define SIMLIB_ATOM_ORBITAL_READER_H

#include "SplineCoefReader.h"

namespace simlib
{
template<typename ST>
class SplineBlockBase;
template<typename ST>
class AtomCenteredSplines;

template<typename ST>
class BlendRepSetLoader : public SplineCoefReader
{
  using AtomOrbitalStore = AtomCenteredSplines<ST>;

  std::unique_ptr<ORBITALSet> build_orbital_set(const std::string& buffer_label,
                                            int spin_component,
                                            const SplineMemLayout& mem_layout,
                                            const OrbitalRecordGroup& band_bundle) override;

public:
  BlendRepSetLoader(UsplineSetBuilder* e, bool use_complex_tables);

  void init_atom_centers(AtomOrbitalStore& atom_store) const;

  inline void fill_radial_from_gspace(const Vector<std::complex<double>>& cG,
                                           MpiContext& band_subcomm,
                                           const int orbital_index,
                                           const std::complex<double>& phase_offset,
                                           const FixedVector<int, 3>& half_shift,
                                           AtomOrbitalStore& atom_store) const;

  void gather_bands_into_stores(const int spin_component,
                                    const OrbitalRecordGroup& band_bundle,
                                    const FixedVector<int, 3>& half_shift,
                                    const simd_vector<int>& orbital_of_band,
                                    AtomOrbitalStore& atom_store,
                                    SplineBlockBase<ST>& grid_store) const;
};

extern template class BlendRepSetLoader<float>;
extern template class BlendRepSetLoader<double>;
}
#endif
