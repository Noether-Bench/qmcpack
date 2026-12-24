
#ifndef EXPR_CONSTANT_LEAF_H
#define EXPR_CONSTANT_LEAF_H



template<class T>
class ConstantLeaf
{
public:

  inline ConstantLeaf() {}


  inline ConstantLeaf(const T& t) : constant_value_m(t) {}

  template<class T1>
  inline explicit ConstantLeaf(const T1& t) : constant_value_m(t)
  {}


  template<class Arg>
  inline ConstantLeaf(const ConstantLeaf<T>& s, const Arg&) : constant_value_m(s.constant_value_m)
  {}

  template<class Arg1, class Arg2>
  inline ConstantLeaf(const ConstantLeaf<T>& s, const Arg1&, const Arg2&) : constant_value_m(s.constant_value_m)
  {}


  inline ConstantLeaf(const ConstantLeaf<T>& s) : constant_value_m(s.constant_value_m) {}


  inline const T& value() const { return constant_value_m; }


  inline ConstantLeaf<T>& operator=(const ConstantLeaf<T>& rhs)
  {
    constant_value_m = rhs.constant_value_m;
    return *this;
  }

  inline ConstantLeaf<T>& operator=(const T& rhs)
  {
    constant_value_m = rhs;
    return *this;
  }

private:

  T constant_value_m;
};


#endif

