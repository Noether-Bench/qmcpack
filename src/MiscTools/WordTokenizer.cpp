

#include <cstring>
#include <iterator>
#include <string>

#include "WordTokenizer.h"
#include <algorithm>

namespace
{
template<typename CharSink>
bool readStatement(std::istream& fp, CharSink append)
{
  char ch = '\0';
  while (fp.get(ch) && !(ch == '\n' || ch == ';'))
  {
    if (ch == '\\')
    {
      fp.get(ch);
      if (ch == '\n')
      {
      }
      else
      {
        append('\\');
        append(ch);
      }
    }
    else
    {
      append(ch);
    }
  }
  return ch == '\n' || ch == ';';
}
}

char* fillLineBuffer(char* s, int max, std::istream& fp)
{
  int i               = 0;
  const bool all_covered = readStatement(fp, [&](char ch) {
    if (max > 0 && i < max - 1)
      s[i++] = ch;
  });
  if (max > 0)
    s[i] = '\0';
  return all_covered ? s : nullptr;
}


unsigned splitWords(const char* input_cstr, std::vector<std::string>& src_tokens, const std::string& extra_delims  )
{
  std::string token = "=, \t\n\"";
  token.append(extra_delims);

  std::string workcopy(input_cstr);
  src_tokens.clear();
  int num      = 0;
  char* cur_token = strtok(workcopy.data(), token.c_str());
  while (cur_token && cur_token[0] != '#')
  {
    num++;
    src_tokens.push_back(std::string(cur_token));
    cur_token = strtok(nullptr, token.c_str());
  }
  return num;
}

unsigned splitWords(const char* input_cstr, std::list<std::string>& src_tokens)
{
  const char* token = "=, \t\n";
  std::string workcopy(input_cstr);
  src_tokens.clear();
  unsigned num = 0;
  char* cur_token = strtok(workcopy.data(), token);
  while (cur_token && cur_token[0] != '#')
  {
    num++;
    src_tokens.push_back(std::string(cur_token));
    cur_token = strtok(nullptr, token);
  }
  return num;
}

int fetchWords(std::vector<std::string>& src_tokens, std::istream& fp, std::string& line_text)
{
  std::string line;
  if (readStatement(fp, [&](char ch) { line += ch; }))
  {
    line_text = std::move(line);
    return splitWords(line_text.c_str(), src_tokens);
  }
  else
    return -1;
}


int fetchWords(std::vector<std::string>& src_tokens,
             std::istream& fp,
             int unused_pad  ,
             const std::string& extra_delims  )
{
  std::string line;
  if (readStatement(fp, [&](char ch) { line += ch; }))
    return splitWords(line.c_str(), src_tokens, extra_delims);
  else
    return -1;
}

int fetchWords(std::vector<std::string>& src_tokens, std::istream& fpos, const char* field, const char* terminate)
{
  src_tokens.clear();
  const std::string closing_tag = std::string("</") + field + ">";

  std::vector<std::string> word_buf;
  while (true)
  {
    const int count = fetchWords(word_buf, fpos);
    if (count < 0)
      throw std::runtime_error("Unexpected end of input while looking for " + closing_tag);
    if (count == 0)
      continue;
    if (word_buf[0] == terminate || word_buf[0] == closing_tag)
      break;
    src_tokens.insert(src_tokens.end(), std::make_move_iterator(word_buf.begin()), std::make_move_iterator(word_buf.end()));
  };
  return src_tokens.size();
}
