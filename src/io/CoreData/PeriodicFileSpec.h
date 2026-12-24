

#ifndef CORE_LOG_SINK_H__
#define CORE_LOG_SINK_H__

#include "CoreData/CoreElementBase.h"
#include <algorithm>
#include <optional>
#include <vector>
#include <string>
#include <fstream>

struct PeriodicFileSpec
{
  int stride;
  std::string FilePath;
  PeriodicFileSpec() : stride(-1), FilePath("default") {}

  virtual ~PeriodicFileSpec() {}
  virtual void reset(const char* file_prefix, bool append = false) = 0;
  virtual void print_report(int i)                                    = 0;
  virtual void closeOutBlock()                                       = 0;
  virtual bool put(xmlNodePtr cur)                              = 0;
};


class LogSinkList
{
public:
  using SinkList_t = std::vector<PeriodicFileSpec*>;

  LogSinkList() {}
  virtual ~LogSinkList() { clear(); }

  inline void addSink(PeriodicFileSpec* a) { PropertyStore.push_back(a); }

  inline void setinterval(int n)
  {
    SinkList_t::iterator it = PropertyStore.begin();
    while (it != PropertyStore.end())
    {
      (*it)->stride = n;
      it++;
    }
  }

  inline void print_report(int iter)
  {
    SinkList_t::iterator it = PropertyStore.begin();
    while (it != PropertyStore.end())
    {
      (*it)->print_report(iter);
      it++;
    }
  }

  inline void closeOutBlock()
  {
    SinkList_t::iterator it = PropertyStore.begin();
    while (it != PropertyStore.end())
    {
      (*it)->closeOutBlock();
      it++;
    }
  }
  inline void clear()
  {
    std::vector<PeriodicFileSpec*>::iterator it = PropertyStore.begin();
    while (it != PropertyStore.end())
    {
      delete (*it);
      it++;
    }
    PropertyStore.clear();
  }

protected:
  std::vector<PeriodicFileSpec*> PropertyStore;
};


template<class T>
struct NamedLogSink : public PeriodicFileSpec
{
  std::optional<std::ofstream> OutFile;
  std::vector<T> Entries;
  std::vector<std::string> Labels;

  NamedLogSink()
  {
    Entries.reserve(20);
    Labels.reserve(20);
  }

  explicit NamedLogSink(int n)
  {
    Entries.resize(n, T());
    Labels.resize(n);
  }

  NamedLogSink(const NamedLogSink<T>& a) : OutFile(), Entries(a.Entries), Labels(a.Labels) {}

  void clear()
  {
    Labels.clear();
    Entries.clear();
  }

  inline T operator[](int i) const { return Entries[i]; }
  inline T& operator[](int i) { return Entries[i]; }

  inline typename std::vector<T>::iterator begin() { return Entries.begin(); }
  inline typename std::vector<T>::iterator end() { return Entries.end(); }
  inline typename std::vector<T>::const_iterator begin() const { return Entries.begin(); }
  inline typename std::vector<T>::const_iterator end() const { return Entries.end(); }

  inline int add(const std::string& attribute_name)
  {
    int i = 0;
    while (i < Labels.size())
    {
      if (Labels[i] == attribute_name)
        return i;
      i++;
    }
    Labels.push_back(attribute_name);
    Entries.push_back(T());
    return Labels.size() - 1;
  }

  inline int append(const std::string& fileRootName, int first, int last)
  {
    for (int i = first; i < last; ++i)
    {
      std::ostringstream o;
      o << fileRootName << i;
      Labels.push_back(o.str());
      Entries.push_back(T());
    }
    return Entries.size();
  }

  inline int size() const { return Labels.size(); }

  inline void fillEntries(T v)
  {
    for (int i = 0; i < Entries.size(); i++)
      Entries[i] = v;
  }

  inline void resize(int n)
  {
    std::vector<T> a           = Entries;
    std::vector<std::string> b = Labels;
    Entries.resize(n, T());
    for (int i = 0; i < a.size(); i++)
      Entries[i] = a[i];
    Labels.resize(n);
    for (int i = 0; i < a.size(); i++)
      Labels[i] = b[i];
  }

  inline void reset(const char* file_prefix, bool append = false) override
  {
    if (append)
    {
      OutFile = std::ofstream(file_prefix, std::ios_base::app);
    }
    else
    {
      OutFile = std::ofstream(file_prefix);
    }
    if (!append)
    {
      OutFile->setf(std::ios::left, std::ios::adjustfield);
      *OutFile << "#   ";
      for (int i = 0; i < Labels.size(); i++)
        (*OutFile) << std::setw(15) << Labels[i].c_str();
      (*OutFile) << std::endl;
    }
    OutFile->setf(std::ios::scientific, std::ios::floatfield);
    OutFile->setf(std::ios::right, std::ios::adjustfield);
  }

  inline void print_report(int iter) override
  {
    if (stride && iter % stride == 0)
    {
      for (int i = 0; i < Entries.size(); i++)
        (*OutFile) << std::setw(15) << Entries[i];
      (*OutFile) << std::endl;
    }
  }

  void closeOutBlock() override {}
  bool put(xmlNodePtr cur) override;
};

template<class T>
bool NamedLogSink<T>::put(xmlNodePtr cur)
{
  xmlAttrPtr att = cur->properties;
  while (att != NULL)
  {
    std::string attribute_name((const char*)(att->name));
    if (attribute_name == "stride")
    {
      stride = atoi((const char*)(att->children->content));
    }
    att = att->next;
  }
  return true;
}
#endif
