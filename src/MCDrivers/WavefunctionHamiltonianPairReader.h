
#ifndef SIMLIB_WAVEFUNCTION_HAMILTONIAN_PAIR_READER_H
#define SIMLIB_WAVEFUNCTION_HAMILTONIAN_PAIR_READER_H

#include <string>
#include <vector>
#include <optional>
#include "CoreData/xml_helpers.h"

namespace simlib
{
class WavefunctionHamiltonianPairReader
{
public:
  using WavefunctionHamiltonianPair = std::pair<std::string, std::string>;

  static std::optional<WavefunctionHamiltonianPair> readAtMostOnePair(xmlNodePtr cur);
  static std::vector<WavefunctionHamiltonianPair> readAtLeastTwoPairs(xmlNodePtr cur);

private:
  static std::vector<WavefunctionHamiltonianPair> collectPairs(xmlNodePtr cur);
};

}

#endif
