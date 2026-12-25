

#include "OptimizableParams.h"
#include "io/hdf/h5io_store.h"
#include "CpuBackend/hostinfo.h"
#include <map>
#include <stdexcept>
#include <iomanip>
#include <ios>
#include <algorithm>

using std::setw;

namespace optimize
{
void OptimizableParams::clear()
{
  active_variable_total = 0;
  ActiveSlots.clear();
  NamedValues.clear();
  ParamKinds.clear();
}

void OptimizableParams::setSlotsIdentity()
{
  for (int i = 0; i < ActiveSlots.size(); ++i)
    ActiveSlots[i] = i;
}

void OptimizableParams::print(std::ostream& os, int indentWidth, bool showHeaderRow) const
{
  std::string gap_spaces = std::string(indentWidth, ' ');
  int longest_label_len    = 0;
  if (NamedValues.size() > 0)
    longest_label_len =
        std::max_element(NamedValues.begin(), NamedValues.end(), [](const pair_type& e1, const pair_type& e2) {
          return e1.first.length() < e2.first.length();
        })->first.length();

  int max_numeric_len = 28;
  int max_kind_len  = 1;
  int max_enabled_len   = 3;
  int max_slot_len = 1;
  if (showHeaderRow)
  {
    longest_label_len  = std::max(longest_label_len, 4);
    max_kind_len  = 4;
    max_slot_len = 5;
    os << gap_spaces << setw(longest_label_len) << "Name"
       << " " << setw(max_numeric_len) << "NumScalar"
       << " " << setw(max_kind_len) << "Type"
       << " " << setw(max_enabled_len) << "Use"
       << " " << setw(max_slot_len) << "ActiveSlots" << std::endl;
    os << gap_spaces << std::setfill('-') << setw(longest_label_len) << ""
       << " " << setw(max_numeric_len) << ""
       << " " << setw(max_kind_len) << ""
       << " " << setw(max_enabled_len) << ""
       << " " << setw(max_slot_len) << "" << std::endl;
    os << std::setfill(' ');
  }

  for (int i = 0; i < NamedValues.size(); ++i)
  {
    os << gap_spaces << setw(longest_label_len) << NamedValues[i].first << " " << std::setprecision(6) << std::scientific
       << setw(max_numeric_len) << NamedValues[i].second << " " << setw(max_kind_len) << ParamKinds[i].second << " "
       << std::defaultfloat;

    if (ActiveSlots[i] < 0)
      os << setw(max_enabled_len) << "OFF" << std::endl;
    else
      os << setw(max_enabled_len) << "ON"
         << " " << setw(max_slot_len) << ActiveSlots[i] << std::endl;
  }
}

void OptimizableParams::saveToArchive(const std::string& filename, simlib::h5io_store& output_archive) const
{
  output_archive.create(filename);

  std::vector<int> param_file_version{1, 1, 0};
  output_archive.write(param_file_version, "version");

  std::string creation_stamp(currentTimestamp("%Y-%m-%d %H:%M:%S %Z"));
  output_archive.write(creation_stamp, "creation_stamp");

  output_archive.push("name_value_lists");

  std::vector<simlib::MCTraits::WorkFloatType> param_scalars;
  std::vector<std::string> param_labels;
  for (auto& [name, value] : NamedValues)
  {
    param_labels.push_back(name);
    param_scalars.push_back(value);
  }

  output_archive.write(param_labels, "parameter_names");
  output_archive.write(param_scalars, "parameter_values");
  output_archive.pop();
}

void OptimizableParams::loadFromArchive(const std::string& filename, simlib::h5io_store& hin)
{
  if (!hin.open(filename, H5F_ACC_RDONLY))
  {
    std::ostringstream failure_message;
    failure_message << "Unable to open VP file: " << filename;
    throw std::runtime_error(failure_message.str());
  }

  try
  {
    hin.push("name_value_lists", false);
  }
  catch (std::runtime_error&)
  {
    std::ostringstream failure_message;
    failure_message << "The group name_value_lists in not present in file: " << filename;
    throw std::runtime_error(failure_message.str());
  }

  std::vector<simlib::MCTraits::WorkFloatType> param_scalars;
  hin.read(param_scalars, "parameter_values");

  std::vector<std::string> param_labels;
  hin.read(param_labels, "parameter_names");

  for (int i = 0; i < param_labels.size(); i++)
  {
    std::string& cur_param_name = param_labels[i];
    if (find(cur_param_name) != end())
      (*this)[cur_param_name] = param_scalars[i];
  }

  hin.pop();
}

void OptimizableParams::mergeFrom(const OptimizableParams& input)
{
  for (int i = 0; i < input.size(); ++i)
  {
    iterator loc = find(input.name(i));
    if (loc == NamedValues.end())
    {
      ActiveSlots.push_back(input.ActiveSlots[i]);
      NamedValues.push_back(input.NamedValues[i]);
      ParamKinds.push_back(input.ParamKinds[i]);
    }
    else
      (*loc).second = input.NamedValues[i].second;
  }
  active_variable_total = input.active_variable_total;
}

void OptimizableParams::renumberSlots()
{
  active_variable_total = 0;
  for (int i = 0; i < ActiveSlots.size(); ++i)
  {
    ActiveSlots[i] = (!((ActiveSlots[i] < 0)) ? (active_variable_total++) : (-1));
  }
}

void OptimizableParams::resolveSlot(const OptimizableParams& var_subset)
{
  active_variable_total = 0;
  for (int i = 0; i < NamedValues.size(); ++i)
  {
    ActiveSlots[i] = var_subset.resolveSlot(NamedValues[i].first);
    if (ActiveSlots[i] >= 0)
      active_variable_total++;
  }
}

int OptimizableParams::locateFirstSlotIn(const OptimizableParams& var_subset) const
{
  if (NamedValues.size())
    return var_subset.resolveSlot(NamedValues[0].first);
  return -1;
}

int OptimizableParams::resolveSlot(const std::string& param_name) const
{
  int loc = 0;
  while (loc != NamedValues.size())
  {
    if (NamedValues[loc].first == param_name)
      return ActiveSlots[loc];
    ++loc;
  }
  return -1;
}


}
