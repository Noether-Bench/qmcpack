
#include "WavefunctionHamiltonianPairReader.h"
#include "CoreData/AttributeCollection.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{
using WavefunctionHamiltonianPair = typename WavefunctionHamiltonianPairReader::WavefunctionHamiltonianPair;

std::optional<WavefunctionHamiltonianPair> WavefunctionHamiltonianPairReader::readAtMostOnePair(xmlNodePtr cur)
{
  std::vector<WavefunctionHamiltonianPair> parsed_pairs = collectPairs(cur);
  if (parsed_pairs.size() > 1)
    throw UniformAbortError(
        "Found more than one \"mcsystem\" node in the XML file but can only take one. Please fix the XML input!");
  else if (parsed_pairs.size() == 1)
    return parsed_pairs.front();
  else
    return std::nullopt;
}

std::vector<WavefunctionHamiltonianPair> WavefunctionHamiltonianPairReader::readAtLeastTwoPairs(xmlNodePtr cur)
{
  std::vector<WavefunctionHamiltonianPair> parsed_pairs = collectPairs(cur);
  if (parsed_pairs.size() < 2)
    throw UniformAbortError(
        "Found fewer than \"two mcsystem\" nodes in the XML file but requires two or more. Please fix the XML input!");
  return parsed_pairs;
}

std::vector<WavefunctionHamiltonianPair> WavefunctionHamiltonianPairReader::collectPairs(xmlNodePtr cur)
{
  std::string psi, ham;
  CoreAttributeSet attrib;
  attrib.add(psi, "psi_setup");
  attrib.add(ham, "walker_hamiltonian");
  std::vector<WavefunctionHamiltonianPair> parsed_pairs;
  forEachChild(cur, [&](const std::string& cname, const xmlNodePtr xml_element_node) {
    if (cname == "mcsystem")
    {
      psi = "";
      ham = "";
      attrib.put(xml_element_node);
      parsed_pairs.emplace_back(psi, ham);
    }
  });
  return parsed_pairs;
}

}
