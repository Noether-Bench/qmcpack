

#ifndef CORE_ELEMENT_BASE_H
#define CORE_ELEMENT_BASE_H
#include "config.h"

#include "CoreData/xml_helpers.h"

class CoreElementBase
{
public:
  enum
  {
    backendXmlDom = 0,
    backendXmlWrap,
    backendText
  };

  CoreElementBase(const char* attribute_name = "none") : myBackend(backendXmlDom), objectLabel(attribute_name) {}

  virtual ~CoreElementBase() {}

  inline const std::string& displayName() const { return objectLabel; }

  inline void setLabel(const std::string& attribute_name) { objectLabel = attribute_name; }

  inline void setBackend(int backendId) { myBackend = backendId; }

  virtual bool get(std::ostream&) const = 0;

  virtual bool put(std::istream&) = 0;

  virtual bool put(xmlNodePtr cur) = 0;

  virtual void reset() = 0;

  virtual bool add(xmlNodePtr parent) { return true; }

  void put(const std::string& s)
  {
    std::istringstream stream(s);
    put(stream);
  }

  virtual void open_element(std::ostream& os) const {}

  virtual void close_element(std::ostream& os) const {}

protected:
  int myBackend;

  std::string objectLabel;
};

#endif
