
#ifndef SIMLIB_REFLISTWITHHEAD_H
#define SIMLIB_REFLISTWITHHEAD_H

#include <cassert>
#include <vector>
#include <memory>

namespace simlib
{
template<typename T>
class RefListWithHead : public std::vector<std::reference_wrapper<T>>
{
public:
  using RefSequence = std::vector<std::reference_wrapper<T>>;

  RefListWithHead(T& lead_member) : head_ref_(lead_member) {}

  RefListWithHead(T& lead_member, const RefSequence& vec) : head_ref_(lead_member)
  {
    for (T& xml_element_node : vec)
      this->push_back(xml_element_node);
  }

  RefListWithHead(T& lead_member, RefSequence&& vec) : RefSequence(std::move(vec)), head_ref_(lead_member) {}

  T& getHead() const { return head_ref_; }

  T& operator[](size_t i) const { return RefSequence::operator[](i).get(); }

  template<typename DERIVED>
  DERIVED& getDowncastHead() const
  {
    static_assert(std::is_const<T>::value == std::is_const<DERIVED>::value, "Unmatched const type qualifier!");
    assert(dynamic_cast<DERIVED*>(&head_ref_.get()) != nullptr);
    return static_cast<DERIVED&>(head_ref_.get());
  }

  template<typename DERIVED>
  DERIVED& getDowncastElement(size_t i) const
  {
    static_assert(std::is_const<T>::value == std::is_const<DERIVED>::value, "Unmatched const type qualifier!");
    assert(dynamic_cast<DERIVED*>(&(*this)[i]) != nullptr);
    return static_cast<DERIVED&>((*this)[i]);
  }

private:
  std::reference_wrapper<T> head_ref_;
};
}

#endif
