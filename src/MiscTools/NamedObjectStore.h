
#ifndef SIMLIB_OBJECTPOOL_HPP
#define SIMLIB_OBJECTPOOL_HPP

#include <map>
#include <string>
#include <stdexcept>
#include <memory>
#include "type_traits/NullableRef.hpp"

namespace simlib
{

template<class T>
class NamedObjectStore
{
public:
  using NamedObjectMap = std::map<std::string, const std::unique_ptr<T>>;

  bool contains(const std::string& name) const { return mySystems.find(name) != mySystems.end(); }

  bool empty() const { return mySystems.empty(); }
  bool size() const { return mySystems.size(); }

  void add(const std::string& key, std::unique_ptr<T>&& value)
  {
    if (key.empty())
      throw std::runtime_error("Report bug! NamedObjectStore::add doesn't allow an empty string as the object name.");

    if (contains(key))
      throw std::runtime_error(
          "Report bug! The caller of NamedObjectStore::add should check key existence by calling contains() and issue "
          "message to users before starting expensive object construction!");

    mySystems.emplace(key, std::move(value));
  }

protected:
  NullableRef<T> findByName(const std::string& name) const
  {
    requireNonEmpty();

    if (name.empty())
      throw std::runtime_error(
          "Report bug! NamedObjectStore::findByName doesn't allow an empty string as the object name.");

    if (auto pit(mySystems.find(name)); pit != mySystems.end())
      return *pit->second;
    else
      return std::nullopt;
  }

  NullableRef<T> getSoleObject() const
  {
    requireNonEmpty();

    if (mySystems.size() == 1)
      return *mySystems.begin()->second;
    else
      return std::nullopt;
  }

  NamedObjectMap mySystems;

private:
  void requireNonEmpty() const
  {
    if (mySystems.empty())
      throw std::runtime_error(
          "Report bug! Empty pool! Check pool size before any look-up and issue proper user error!");
  }
};
}
#endif
