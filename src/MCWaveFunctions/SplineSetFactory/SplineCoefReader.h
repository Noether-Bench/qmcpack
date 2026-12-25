

#ifndef SIMLIB_SPLINE_SET_LOADER_H
#define SIMLIB_SPLINE_SET_LOADER_H

#include <vector>
#include <uspline/spline_base.h>
#include <OrbitalSets/OrbitalRecord.h>
#include "UsplineSetBuilder.h"
#include "SplineOrbitalSet.h"

namespace simlib
{
struct OrbitalSetInputInfo;

class SplineCoefReader
{
  virtual std::unique_ptr<ORBITALSet> build_orbital_set(const std::string& buffer_label,
                                                    int spin_component,
                                                    const SplineMemLayout& mem_layout,
                                                    const OrbitalRecordGroup& band_bundle) = 0;

  void initialize_orbital2band(const std::string& orbital_name,
                           int spin_component,
                           const std::vector<OrbitalRecord>& all_records,
                           OrbitalSetInfo& orbitalset,
                           std::vector<int>& band2orbital);

public:
  SplineCoefReader(UsplineSetBuilder* e, bool use_complex_tables);

  virtual ~SplineCoefReader();

  void applyCommonOptions(xmlNodePtr cur);

  std::unique_ptr<ORBITALSet> build_orbital_set(const std::string& orbital_name,
                                            int spin_component,
                                            const SplineMemLayout& mem_layout,
                                            OrbitalSetInputInfo& set_input_spec);

  std::unique_ptr<ORBITALSet> build_orbital_set(const std::string& orbital_name,
                                            int spin_component,
                                            const SplineMemLayout& mem_layout,
                                            const size_t size);

  inline void setNormAudit(bool new_norm_audit) { normAudit = new_norm_audit; };

  inline void setRotationEnabled(bool rotation_enabled) { rotate = rotation_enabled; };

  UsplineSetBuilder* parent_builder;
  MpiContext& mpiContext;

protected:
  bool normAudit;
  bool persistSplineCoefs;
  bool rotate;
  std::vector<std::vector<int>> orbital2band;
  const bool use_complex_tables_;
  bool offload_enabled;

  std::string getCoefDumpName(const OrbitalRecordGroup& band_bundle) const
  {
    auto& GridExtent = parent_builder->GridExtent;
    std::ostringstream oo;
    oo << band_bundle.objectLabel << ".g" << GridExtent[0] << "x" << GridExtent[1] << "x" << GridExtent[2] << ".h5";
    return oo.str();
  }

  template<typename GT, typename BCT>
  static void configure_grid(const FixedVector<int, 3>& grid_extents, const FixedVector<int, 3>& half_grid_flags, GT (&axis_grid)[3], BCT (&axis_bc)[3])
  {
    for (int j = 0; j < 3; ++j)
    {
      axis_grid[j].start = 0.0;
      axis_grid[j].end   = 1.0;
      axis_grid[j].num   = grid_extents[j];

      if (half_grid_flags[j])
      {
        axis_bc[j].left_kind = SIGN_FLIP_PERIODIC;
        axis_bc[j].rBoundCode = SIGN_FLIP_PERIODIC;
      }
      else
      {
        axis_bc[j].left_kind = CYCLIC;
        axis_bc[j].rBoundCode = CYCLIC;
      }

      axis_bc[j].left_value = 0.0;
      axis_bc[j].rightVal = 0.0;
    }
  }

  inline void validate_twists(SplineOrbitalSet& cubicspline, const OrbitalRecordGroup& band_bundle) const
  {
    const int N       = band_bundle.getRecordCount();
    const int orbitalPerSet = band_bundle.getGroupOrbitalTotal();

    const std::vector<OrbitalRecord>& active_bands = band_bundle.myRecords;
    for (int orbital_index = 0, num = 0; orbital_index < N; orbital_index++)
    {
      int ti                      = active_bands[orbital_index].KpointIndex;
      cubicspline.kCartList[orbital_index]       = parent_builder->BaseCell.frac_k_to_cart(-parent_builder->unit_cell_kpoints[ti]);
      cubicspline.NeedsPairCopy[orbital_index] = (num < (orbitalPerSet - 1)) && active_bands[orbital_index].NeedsPairCopy;
      num += cubicspline.NeedsPairCopy[orbital_index] ? 2 : 1;
    }

    cubicspline.resize_kpoint_storage();
    run_log() << "UniqueOrbitalCount " << N << " orbitalPerSet = " << orbitalPerSet << std::endl;
  }

  static FixedVector<int, 3> computeGridShift(const FixedVector<int, CORE_DIM>& pbc_flags,
                                         const std::vector<FixedVector<double, CORE_DIM>>& unit_cell_kpoints,
                                         size_t ref_twist_index)
  {
    FixedVector<int, 3> gridShift;
    const auto& ref_twist = unit_cell_kpoints[ref_twist_index];
    run_log() << "  KpointIndex = " << ref_twist_index << " TwistAngle " << ref_twist << std::endl;
    for (int i = 0; i < 3; i++)
      if (pbc_flags[i] && ((std::abs(std::abs(ref_twist[i]) - 0.5) < 1.0e-8)))
        gridShift[i] = 1;
      else
        gridShift[i] = 0;
    run_log() << "   GridShift = " << gridShift << std::endl;
    return gridShift;
  }

  inline std::string coef_dataset_path(int ti, int spin_component, int ib) const
  {
    std::ostringstream path;
    path << "/electron_data/bloch_" << ti << "/spin_" << spin_component << "/state_" << ib << "/plane_coeffs";
    return path.str();
  }

  bool probeDumpFile(const OrbitalRecordGroup& band_bundle,
                                 const std::string& search_tag,
                                 size_t element_bytes) const;

  void fetchOrbitalCoefficients(const std::string& s, h5io_store& h5f, Vector<std::complex<double>>& cG) const;
};

}
#endif
