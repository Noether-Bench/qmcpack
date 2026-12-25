

#ifndef CORE_WORDTOKENIZER_H
#define CORE_WORDTOKENIZER_H

#include <cstdlib>
#include <string>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <list>
#include <sstream>
#include <stdexcept>

char* fillLineBuffer(char* s, int max, std::istream& fp);

int fetchWords(std::vector<std::string>& src_tokens, std::istream& fp, int unused_pad = 0, const std::string& extra_delims = "");
int fetchWords(std::vector<std::string>& src_tokens, std::istream& fp, std::string& line_text);
int fetchWords(std::vector<std::string>& src_tokens, std::istream& fpos, const char* field, const char* terminate);


unsigned splitWords(const char* input_cstr, std::vector<std::string>& src_tokens, const std::string& extra_delims = "");
unsigned splitWords(const char* input_cstr, std::list<std::string>& src_tokens);


struct CoreAsciiParser
{
  std::vector<std::string> currentTokens;

  inline void discardLines(std::istream& is, int n)
  {
    std::string line;
    while (n > 0)
    {
      if (!std::getline(is, line))
        throw std::runtime_error("Unexpected end of input while skipping lines");
      --n;
    }
  }
  template<class T>
  inline void valueAt(std::istream& is, T& assigned_value)
  {
    std::string line;
    if (!std::getline(is, line))
      throw std::runtime_error("Could not read input line");
    std::istringstream a(line);
    if (!(a >> assigned_value))
      throw std::runtime_error("Could not read value from input line");
  }

  template<class T1, class T2>
  inline void valueAt(std::istream& is, T1& assigned_value, T2& second_out)
  {
    std::string line;
    if (!std::getline(is, line))
      throw std::runtime_error("Could not read input line");
    std::istringstream a(line);
    if (!(a >> assigned_value >> second_out))
      throw std::runtime_error("Could not read values from input line");
  }

  template<class IT>
  inline void readValues(std::istream& is, IT first, IT last)
  {
    std::string line;
    while (first != last)
    {
      if (!std::getline(is, line))
        throw std::runtime_error("Unexpected end of input while reading values");
      std::istringstream a(line);
      while (first != last && a >> *first)
      {
        first++;
      }
    }
  }

  int search(std::istream& is, const std::string& search_tag)
  {
    auto keep_scanning = true;
    while (keep_scanning)
    {
      std::string line_text;
      getline(is, line_text, '\n');
      if (!is)
      {
        std::cout << "KEYWORD " << search_tag << " : NOT FOUND. " << std::endl;
        abort();
      }
      if (line_text.find(search_tag) < line_text.size())
      {
        keep_scanning = false;
      }
    }
    return 1;
  }

  int search(std::istream& is, const std::string& search_tag, std::string& matched_line)
  {
    auto keep_scanning = true;
    while (keep_scanning)
    {
      std::string line_text;
      getline(is, line_text, '\n');
      if (!is)
      {
        std::cout << "KEYWORD " << search_tag << " : NOT FOUND. " << std::endl;
        abort();
      }
      if (line_text.find(search_tag) < line_text.size())
      {
        keep_scanning = false;
        matched_line = line_text;
      }
    }
    return 1;
  }

  bool seekKeyword(std::istream& is, const std::string& search_tag)
  {
    auto keep_scanning = true;
    while (keep_scanning)
    {
      std::string line_text;
      getline(is, line_text, '\n');
      if (line_text.find(search_tag) != std::string::npos)
      {
        keep_scanning = false;
      }
      if (is.eof())
      {
        return false;
      }
    }
    return true;
  }

  bool seekKeyword(std::istream& is, const std::string& search_tag, std::string& matched_line)
  {
    bool keep_scanning = true;
    while (keep_scanning)
    {
      std::string line_text;
      getline(is, line_text, '\n');
      if (line_text.find(search_tag) != std::string::npos)
      {
        keep_scanning = false;
        matched_line = line_text;
      }
      if (is.eof())
      {
        return false;
      }
    }
    return true;
  }
};

#endif
