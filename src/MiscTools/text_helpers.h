

#ifndef TEXT_HELPERS_H
#define TEXT_HELPERS_H


#include <cstdio>
#include <sstream>
#include <typeinfo>
#include <stdexcept>
#include <vector>

namespace simlib
{
inline std::string trimWhitespace(const std::string& s)
{
  std::string::size_type start = s.length();
  std::string::size_type end   = 0;
  std::string::size_type i;
  for (i = 0; i < s.length(); i++)
  {
    if (s[i] != ' ' && s[i] != '\n' && s[i] != '\t')
    {
      start = i;
      break;
    }
  }
  for (i = s.length() - 1; i > 0; i--)
  {
    if (s[i] != ' ' && s[i] != '\n' && s[i] != '\t')
    {
      end = i;
      break;
    }
  }
  return s.substr(start, end - start + 1);
}


inline bool is_blank_char(char c) { return (c == ' ' || c == '\n' || c == '\t'); }


inline std::vector<std::string> splitIntoGroups(const std::string& s)
{
  std::vector<std::string> axis_tokens;
  std::string::size_type i = 0;
  while (i < s.length())
  {
    while (i < s.length() && is_blank_char(s[i]))
      i++;
    std::string::size_type start = i;
    while (i < s.length() && !is_blank_char(s[i]))
      i++;
    std::string::size_type end = i;
    std::string::size_type len = end - start;
    if (len > 0)
      axis_tokens.push_back(s.substr(start, len));
  }
  return axis_tokens;
}


inline std::vector<std::string> splitIntoGroups(const std::string& s, const std::string& pattern)
{
  std::string::size_type token_start = 0;
  std::string::size_type match_pos;
  std::string::size_type delim_len = pattern.length();
  std::string ss;
  std::vector<std::string> axis_tokens;
  while (true)
  {
    match_pos = s.find(pattern, token_start);
    if (!(match_pos != std::string::npos)) {
      match_pos = s.length();
      ss   = s.substr(token_start, match_pos - token_start);
      if (ss != "")
      {
        axis_tokens.push_back(ss);
      }
      break;
    } else {
      ss = s.substr(token_start, match_pos - token_start);
      if (ss != "")
      {
        axis_tokens.push_back(ss);
      }
      token_start = match_pos + delim_len;
    }
  }
  return axis_tokens;
}

inline int text_to_int(const std::string& s) { return atoi(s.c_str()); }

inline double text_to_real(const std::string& s) { return atof(s.c_str()); }

inline std::string int_to_text(const int& i)
{
  std::stringstream ss;
  ss << i;
  return ss.str();
}


template<class T>
inline std::vector<T> parseTokenList(const std::string& s)
{
  std::istringstream stream(s);
  std::vector<T> b;
  while (!stream.eof())
  {
    if (T t; stream >> t)
      b.push_back(t);
    else if (!stream.eof() && stream.fail())
    {
      std::ostringstream msg;
      msg << "Error parsing string '" << s << "' for type (type_info::name) " << typeid(T).name() << "." << std::endl;
      throw std::runtime_error(msg.str());
    }
  }
  return b;
}


struct textvalue
{
  std::string s;
};

inline std::istream& operator>>(std::istream& is, textvalue& rhs) { return std::getline(is, rhs.s); }

inline std::ostream& operator<<(std::ostream& os, const textvalue& rhs)
{
  os << rhs.s << std::endl;
  return os;
}

inline bool operator==(const textvalue& lhs, const textvalue& rhs) { return lhs.s == rhs.s; }
}

#endif
