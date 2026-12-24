#ifndef SIMLIB_PAIRKINETICCORRECTION_H
#define SIMLIB_PAIRKINETICCORRECTION_H

#include <cmath>
#include <vector>
#include <ParticleSystem.h>
#include "RadialEvaluator.h"

namespace simlib
{
template<typename RT>
class PairKineticCorrection
{
  size_t group_count_;
  std::vector<size_t> group_elec_counts_;
  RT elec_total_;
  RT vol;
  RT minKMag;
  const std::vector<RadialEvaluator<RT>*>& F_;
  bool structFactorEnabled;

public:
  PairKineticCorrection(const ParticleSystem& targetParticle, const std::vector<RadialEvaluator<RT>*>& F)
      : group_count_(targetParticle.species_total()),
        elec_total_(targetParticle.particleCount()),
        vol(targetParticle.cellLattice().CellMeasure),
        F_(F),
        structFactorEnabled(targetParticle.hasStructFactor())
  {
    group_elec_counts_.reserve(3);
    for (int i = 0; i < group_count_; i++)
      group_elec_counts_.push_back(targetParticle.last(i) - targetParticle.first(i));

    if (structFactorEnabled)
      minKMag = std::sqrt(targetParticle.getSystemCell().getKVectors().getKMagSquared()[0]);
  }

  RT computeKineticCorr()
  {
    if (!structFactorEnabled)
      return 0;

    const int fitGridPoints = 1000;
    RT uk               = 0.0;
    RT a                = 1.0;

    for (int i = 0; i < group_count_; i++)
    {
      int Ni = group_elec_counts_[i];
      for (int j = 0; j < group_count_; j++)
      {
        int Nj = group_elec_counts_[j];
        if (F_[i * group_count_ + j])
        {
          RadialEvaluator<RT>& pairProfile = *(F_[i * group_count_ + j]);
          RT reach_dist = pairProfile.cutoff_distance;
          RT k      = minKMag;
          RT dr     = reach_dist / (RT)(fitGridPoints - 1);
          for (int ir = 0; ir < fitGridPoints; ir++)
          {
            RT r = dr * (RT)ir;
            RT u = pairProfile.tally_walker_energies(r);
            uk += 0.5 * 4.0 * M_PI * r * std::sin(k * r) / k * u * dr * (RT)Nj / (RT)(Ni + Nj);
          }
        }
      }
    }
    for (int iter = 0; iter < 20; iter++)
      a = uk / (4.0 * M_PI * (1.0 / (minKMag * minKMag) - 1.0 / (minKMag * minKMag + 1.0 / a)));
    return 4.0 * M_PI * a / (4.0 * vol) * elec_total_;
  }
};
}
#endif
