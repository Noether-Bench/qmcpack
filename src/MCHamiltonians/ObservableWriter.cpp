

#include "ObservableWriter.h"

namespace simlib
{
ObservableWriter::ObservableWriter(h5io_group_path section_caption) : group_name(std::move(section_caption)) {}

ObservableWriter::~ObservableWriter() = default;

void ObservableWriter::set_shape(const std::vector<int>& dims, int first)
{
  hsize_t rank = dims.size() + 1;
  dataset_shape.resize(rank, 1);
  if (!dims.empty())
    copy(dims.begin(), dims.end(), dataset_shape.begin() + 1);
  offsets.resize(rank, 0);
  lower_bound = first;
}

void ObservableWriter::appendProperty(float& p, const std::string& entry_name, h5io_store& file)
{
  double p_double(p);
  file.push(group_name, true);
  file.write(p_double, entry_name);
  file.pop();
}

void ObservableWriter::appendProperty(FullTensor<float, CORE_DIM>& p, const std::string& entry_name, h5io_store& file)
{
  FullTensor<double, CORE_DIM> p_double(p);
  file.push(group_name, true);
  file.write(p_double, entry_name);
  file.pop();
}

void ObservableWriter::appendProperty(Table2D<float>& p, const std::string& entry_name, h5io_store& file)
{
  Table2D<double> p_double;
  p_double = p;
  file.push(group_name, true);
  file.write(p_double, entry_name);
  file.pop();
}

void ObservableWriter::appendProperty(FixedVector<float, CORE_DIM>& p, const std::string& entry_name, h5io_store& file)
{
  FixedVector<double, CORE_DIM> p_double(p);
  file.push(group_name, true);
  file.write(p_double, entry_name);
  file.pop();
}

void ObservableWriter::appendProperty(std::vector<float>& p, const std::string& entry_name, h5io_store& file)
{
  std::vector<double> p_double;
  p_double.assign(p.begin(), p.end());
  file.push(group_name, true);
  file.write(p_double, entry_name);
  file.pop();
}

void ObservableWriter::appendProperty(std::vector<FixedVector<float, CORE_DIM>>& p,
                                   const std::string& entry_name,
                                   h5io_store& file)
{
  std::vector<FixedVector<double, CORE_DIM>> p_double;
  p_double.assign(p.begin(), p.end());
  file.push(group_name, true);
  file.write(p_double, entry_name);
  file.pop();
}

void ObservableWriter::write(const value_type* const value_begin, h5io_store& file)
{
  hsize_t rank = dataset_shape.size();
  if (rank)
  {
    file.push(group_name, true);
    dataset_append(file.top(), "value", current, rank, dataset_shape.data(), value_begin + lower_bound);
    file.pop();
  }
}

}
