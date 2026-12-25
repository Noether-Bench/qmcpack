

#ifndef SIMLIB_H5IO_GROUP_PATH_H
#define SIMLIB_H5IO_GROUP_PATH_H

#include <initializer_list>
#include <string>
#include <string_view>

namespace simlib
{
class h5io_group_path
{
public:
  h5io_group_path();
  h5io_group_path(std::string_view p);
  h5io_group_path& append(std::string_view p);
  h5io_group_path& append(const h5io_group_path& p);
  h5io_group_path& concat(std::string_view p);
  h5io_group_path& concat(const h5io_group_path& p);
  h5io_group_path& operator/=(std::string_view p);
  h5io_group_path& operator/=(const h5io_group_path& p);
  h5io_group_path& operator+=(std::string_view p);
  h5io_group_path& operator+=(const h5io_group_path& p);
  h5io_group_path& drop_leaf();
  h5io_group_path& swap_leaf(std::string_view p);
  const std::string& string() const { return path_text_; }
  bool has_root_directory() const;

private:
  std::string path_text_;
};

h5io_group_path operator/(const h5io_group_path& lhs, const h5io_group_path& rhs);
h5io_group_path operator/(const h5io_group_path& lhs, const std::string& rhs);
h5io_group_path operator/(const h5io_group_path& lhs, const char* rhs);
bool operator==(const h5io_group_path& lhs, const h5io_group_path& rhs) noexcept;

}
#endif
