

#ifndef SIMLIB_SPLINE_ORBITAL_SET_H
#define SIMLIB_SPLINE_ORBITAL_SET_H

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"

namespace simlib
{

template<class ST>
class SplineCoefficientReader;
template<class ST>
class BlendRepSetLoader;

class SplineOrbitalSet : public ORBITALSet
{
protected:
  static const int D = DIM;
  const PeriodicCell cell_lattice_;
  FixedVector<int, D> GridShift;
  std::vector<bool> NeedsPairCopy;
  std::vector<ORBITALSet::PointVec> kCartList;
  simd_vector<int> BandSourceIndex;

public:
  SplineOrbitalSet(const std::string& buffer_label, size_t size, const PeriodicCell& unit_lattice)
      : ORBITALSet(buffer_label, size), cell_lattice_(unit_lattice)
  {}

  virtual std::string getTypeTag() const = 0;

  auto& getGridShift() const { return GridShift; }

  inline void size_kpoint_arrays(int n)
  {
    kCartList.resize(n);
    NeedsPairCopy.resize(n);
    BandSourceIndex.resize(n);
    for (int i = 0; i < n; i++)
      BandSourceIndex[i] = i;
  }

  virtual void reserveBandStorage(size_t n) = 0;

  virtual void resize_kpoint_storage() {}

  int partition_kpoints()
  {
    std::vector<ORBITALSet::PointVec> kpoints_backup(kCartList);
    const int nk = kCartList.size();
    int nCB      = 0;
    for (int i = 0; i < nk; ++i)
    {
      if (NeedsPairCopy[i])
      {
        kCartList[nCB]        = kpoints_backup[i];
        BandSourceIndex[nCB++] = i;
      }
    }
    int realBandCount = nCB;
    for (int i = 0; i < nk; ++i)
    {
      if (!NeedsPairCopy[i])
      {
        kCartList[realBandCount]        = kpoints_backup[i];
        BandSourceIndex[realBandCount++] = i;
      }
    }
    return nCB;
  }

  using ORBITALSet::computeDetRatios;
  using ORBITALSet::evaluateValuesOnly;
  using ORBITALSet::evaluateVDH;
  using ORBITALSet::evaluateVDHDH;
  using ORBITALSet::evaluateVdl;
  using ORBITALSet::finishConstruction;
  using ORBITALSet::batch_computeDetRatios;
  using ORBITALSet::batch_evaluateVDL;
  using ORBITALSet::batch_evaluateVDLandDetRatioGrads;

  using ORBITALSet::borrowResource;
  using ORBITALSet::registerResources;
  using ORBITALSet::returnResource;

  std::unique_ptr<ORBITALSet> makeReplica() const override = 0;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) override
  {
    using value_type = OrbitalValueTable::value_type;
    using gradient_elem_type  = OrbitalGradTable::value_type;
    for (int iat = first, i = 0; iat < last; ++iat, ++i)
    {
      OrbitalValues v(log_slater_value[i], log_slater_value.cols());
      OrbitalGradients g(grad_logdet[i], grad_logdet.cols());
      OrbitalValues l(laplacian_logdet[i], laplacian_logdet.cols());
      evaluateVdl(P, iat, v, g, l);
    }
  }

  void batch_evaluate_untransposed(const RefListWithHead<ORBITALSet>& orbital_list,
                               const RefListWithHead<ParticleSystem>& particle_list,
                               int first,
                               int last,
                               const RefList<OrbitalValueTable>& ln_det_list,
                               const RefList<OrbitalGradTable>& grad_ln_det_list,
                               const RefList<OrbitalValueTable>& hess_ln_det_list) const override
  {
    assert(this == &orbital_list.getHead());
    using value_type = OrbitalValueTable::value_type;
    using gradient_elem_type  = OrbitalGradTable::value_type;

    const size_t nw = orbital_list.size();
    std::vector<OrbitalValues> batch_psi_v;
    std::vector<OrbitalGradients> batch_dpsi_v;
    std::vector<OrbitalValues> batch_d2psi_v;
    RefList<OrbitalValues> value_vec_list;
    RefList<OrbitalGradients> psi_gradient_refs;
    RefList<OrbitalValues> hess_vec_list;
    batch_psi_v.reserve(nw);
    batch_dpsi_v.reserve(nw);
    batch_d2psi_v.reserve(nw);
    value_vec_list.reserve(nw);
    psi_gradient_refs.reserve(nw);
    hess_vec_list.reserve(nw);

    for (int iat = first, i = 0; iat < last; ++iat, ++i)
    {
      batch_psi_v.clear();
      batch_dpsi_v.clear();
      batch_d2psi_v.clear();
      value_vec_list.clear();
      psi_gradient_refs.clear();
      hess_vec_list.clear();

      for (int iw = 0; iw < nw; iw++)
      {
        batch_psi_v.emplace_back(ln_det_list[iw].get()[i], ln_det_list[iw].get().cols());
        batch_dpsi_v.emplace_back(grad_ln_det_list[iw].get()[i], grad_ln_det_list[iw].get().cols());
        batch_d2psi_v.emplace_back(hess_ln_det_list[iw].get()[i], hess_ln_det_list[iw].get().cols());
        value_vec_list.push_back(batch_psi_v.back());
        psi_gradient_refs.push_back(batch_dpsi_v.back());
        hess_vec_list.push_back(batch_d2psi_v.back());
      }

      batch_evaluateVDL(orbital_list, particle_list, iat, value_vec_list, psi_gradient_refs, hess_vec_list);
    }
  }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& hess_logdet) override
  {
    for (int iat = first, i = 0; iat < last; ++iat, ++i)
    {
      OrbitalValues v(log_slater_value[i], log_slater_value.cols());
      OrbitalGradients g(grad_logdet[i], grad_logdet.cols());
      SecondDerivVector h(hess_logdet[i], hess_logdet.cols());
      evaluateVDH(P, iat, v, g, h);
    }
  }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& hess_logdet,
                            TripleDerivMatrix& third_logdet) override
  {
    for (int iat = first, i = 0; iat < last; ++iat, ++i)
    {
      OrbitalValues v(log_slater_value[i], log_slater_value.cols());
      OrbitalGradients g(grad_logdet[i], grad_logdet.cols());
      SecondDerivVector h(hess_logdet[i], hess_logdet.cols());
      TripleDerivVector gh(third_logdet[i], third_logdet.cols());
      evaluateVDHDH(P, iat, v, g, h, gh);
    }
  }

  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& orbital_grad_vec) override
  {
  }

  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& src_grads,
                          SecondDerivMatrix& src_hessians,
                          OrbitalGradTable& src_lapl_grads) override
  {
  }

  template<class ST>
  friend class SplineCoefficientReader;
  template<class ST>
  friend class BlendRepSetLoader;
  friend class SplineCoefReader;
};

}
#endif
