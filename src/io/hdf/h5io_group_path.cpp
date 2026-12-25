
#include "h5io_group_path.h"

namespace simlib
{
h5io_group_path::h5io_group_path() = default;

h5io_group_path::h5io_group_path(std::string_view p) : path_text_{p} {};

h5io_group_path& h5io_group_path::append(std::string_view p) { return append(h5io_group_path(p)); }

h5io_group_path& h5io_group_path::append(const h5io_group_path& p)
{
  if (p.has_root_directory())
    path_text_.clear();
  else if (!path_text_.empty() && path_text_.back() != '/')
    path_text_.push_back('/');
  return concat(p);
}

h5io_group_path& h5io_group_path::concat(std::string_view p)
{
  path_text_.append(p);
  return *this;
}

h5io_group_path& h5io_group_path::concat(const h5io_group_path& p) { return concat(p.string()); }

h5io_group_path& h5io_group_path::operator/=(std::string_view p) { return append(p); }

h5io_group_path& h5io_group_path::operator/=(const h5io_group_path& p) { return append(p); }

h5io_group_path& h5io_group_path::operator+=(std::string_view p) { return concat(p); }

h5io_group_path& h5io_group_path::operator+=(const h5io_group_path& p) { return concat(p); }

h5io_group_path& h5io_group_path::drop_leaf()
{
  if (path_text_.size() == 1 && has_root_directory())
    return *this;

  auto pos = path_text_.find_last_of('/');

  if (pos == 0 && has_root_directory())
    pos++;

  if (pos == std::string::npos)
    path_text_.clear();
  else
    path_text_.erase(pos, std::string::npos);
  return *this;
}

h5io_group_path& h5io_group_path::swap_leaf(std::string_view p)
{
  drop_leaf();
  return append(p);
}

bool h5io_group_path::has_root_directory() const { return (!path_text_.empty() && path_text_[0] == '/'); }

h5io_group_path operator/(const h5io_group_path& lhs, const h5io_group_path& rhs) { return h5io_group_path(lhs) /= rhs; }

h5io_group_path operator/(const h5io_group_path& lhs, const std::string& rhs) { return h5io_group_path(lhs) /= std::string_view(rhs); }

h5io_group_path operator/(const h5io_group_path& lhs, const char* rhs) { return h5io_group_path(lhs) /= std::string_view(rhs); }

bool operator==(const h5io_group_path& lhs, const h5io_group_path& rhs) noexcept { return lhs.string() == rhs.string(); }

}
