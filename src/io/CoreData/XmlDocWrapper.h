

#ifndef XML_DOC_WRAPPER_H
#define XML_DOC_WRAPPER_H

#include <libxml/xpath.h>
#include <string>
#include <string_view>
#include "xml_helpers.h"

struct CoreXPathObject
{
  CoreXPathObject();

  CoreXPathObject(const char* expression, xmlXPathContextPtr context);

  CoreXPathObject(const char* expression, xmlNodePtr cur);

  ~CoreXPathObject();

  void put(const char* expression, xmlXPathContextPtr context);

  inline bool empty() { return ResultCount == 0; }

  inline int size() { return ResultCount; }

  inline xmlNodePtr operator[](int i)
  {
    if (result != NULL && i < ResultCount)
    {
      return result->nodesetval->nodeTab[i];
    }
    else
    {
      return NULL;
    }
  }

  int ResultCount;
  xmlXPathObjectPtr result;
  xmlXPathContextPtr validation_xpath;
};

struct XmlDocument
{
  XmlDocument();
  XmlDocument(const std::string& shard_path);
  ~XmlDocument();

  void createDoc(const std::string& topTag);

  bool read_arguments(const std::string& shard_path);
  bool parseBuffer(const std::string_view data);

  inline xmlDocPtr rawDocument() { return m_xml_document; }
  inline xmlNodePtr getRootElement() { return m_top_node; }
  xmlXPathContextPtr ensureXpathCtx();

  void write_walkers(const std::string& opt_xml_path);
  void appendNode(xmlNodePtr newChild);

  void appendNode(const std::string& expression, xmlNodePtr newChild);


  xmlNodePtr appendNode(xmlNodePtr parent, const std::string& radialNodeTag);

  xmlNodePtr appendNode(xmlNodePtr parent, const std::string& radialNodeTag, const bool& value)
  {
    std::string s   = value ? "true" : "false";
    xmlNodePtr node = xmlNewChild(parent, NULL, BAD_CAST radialNodeTag.c_str(), BAD_CAST s.c_str());
    return node;
  }

  template<typename T>
  xmlNodePtr appendNode(xmlNodePtr parent, const std::string& radialNodeTag, const T& value)
  {
    std::stringstream s;
    s << value;
    xmlNodePtr node = xmlNewChild(parent, NULL, BAD_CAST radialNodeTag.c_str(), BAD_CAST s.str().c_str());
    return node;
  }

  xmlDocPtr m_xml_document;
  xmlNodePtr m_top_node;
  xmlXPathContextPtr validation_xpath;
  std::string SourceStem;
};

#endif
