

#ifndef SIMLIB_OBSERVABLEWRITER_H
#define SIMLIB_OBSERVABLEWRITER_H

#include "ConfigDefs.h"
#include "hdf/h5io_store.h"
#include "hdf/h5io_group_path.h"

namespace simlib
{
using value_type = MCTraits::FullReal;

class ObservableWriter
{
public:
  ObservableWriter(h5io_group_path section_caption);

  ObservableWriter(const ObservableWriter&)            = delete;
  ObservableWriter& operator=(const ObservableWriter&) = delete;

  ObservableWriter(ObservableWriter&&) noexcept            = default;
  ObservableWriter& operator=(ObservableWriter&&) noexcept = default;

  ~ObservableWriter();

  void set_shape(const std::vector<int>& dims, int first);

  template<typename T>
  inline void appendProperty(T& p, const std::string& entry_name, h5io_store& file)
  {
    file.push(group_name, true);
    file.write(p, entry_name);
    file.pop();
  }

  void appendProperty(float& p, const std::string& entry_name, h5io_store& file);
  void appendProperty(FullTensor<float, CORE_DIM>& p, const std::string& entry_name, h5io_store& file);
  void appendProperty(Table2D<float>& p, const std::string& entry_name, h5io_store& file);
  void appendProperty(FixedVector<float, CORE_DIM>& p, const std::string& entry_name, h5io_store& file);
  void appendProperty(std::vector<float>& p, const std::string& entry_name, h5io_store& file);
  void appendProperty(std::vector<FixedVector<float, CORE_DIM>>& p, const std::string& entry_name, h5io_store& file);

  void write(const value_type* const value_begin, h5io_store& file);

  hsize_t lower_bound = 0;

private:
  hsize_t current = 0;
  h5io_group_path group_name;
  std::vector<hsize_t> dataset_shape;
  std::vector<hsize_t> offsets;
};
}
#endif
