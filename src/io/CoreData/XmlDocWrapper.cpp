

#include "XmlDocWrapper.h"
#include "MiscTools/StopWatch.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

CoreXPathObject::CoreXPathObject() : ResultCount(0), result(NULL), validation_xpath(NULL) {}

CoreXPathObject::CoreXPathObject(const char* expression, xmlXPathContextPtr context)
    : ResultCount(0), result(NULL), validation_xpath(NULL)
{ put(expression, context); }

CoreXPathObject::CoreXPathObject(const char* expression, xmlNodePtr cur)
    : ResultCount(0), result(NULL), validation_xpath(NULL)
{
  std::unique_ptr<xmlXPathContext, decltype(&xmlXPathFreeContext)> context(xmlXPathNewContext(cur->doc),
                                                                           xmlXPathFreeContext);
  if (!context)
    throw std::runtime_error("Could not create XPath context");
  context->node = cur;

  if (expression[0] == '.')
    put(expression, context.get());
  else
  {
    const std::string relative_expr = std::string(".") + expression;
    put(relative_expr.c_str(), context.get());
  }
  validation_xpath = context.release();
}

CoreXPathObject::~CoreXPathObject()
{
  if (result != NULL)
  {
    xmlXPathFreeObject(result);
  }

  if (validation_xpath != NULL)
  {
    xmlXPathFreeContext(validation_xpath);
  }
}

void CoreXPathObject::put(const char* expression, xmlXPathContextPtr context)
{
  auto* matchSet = xmlXPathEvalExpression((const xmlChar*)expression, context);
  if (!matchSet)
    throw std::runtime_error(std::string("Could not evaluate XPath expression: ") + expression);
  if (result != NULL)
    xmlXPathFreeObject(result);
  result = matchSet;
  if (xmlXPathNodeSetIsEmpty(result->nodesetval))
  {
    ResultCount = 0;
  }
  else
  {
    ResultCount = result->nodesetval->nodeNr;
  }
}


XmlDocument::XmlDocument() : m_xml_document(NULL), m_top_node(NULL), validation_xpath(NULL) {}

XmlDocument::XmlDocument(const std::string& sourcepath) : m_xml_document(NULL), m_top_node(NULL), validation_xpath(NULL)
{ read_arguments(sourcepath); }

XmlDocument::~XmlDocument()
{
  if (validation_xpath != NULL)
    xmlXPathFreeContext(validation_xpath);
  if (m_xml_document != NULL)
    xmlFreeDoc(m_xml_document);
}

void XmlDocument::createDoc(const std::string& topTag)
{
  m_xml_document  = xmlNewDoc(BAD_CAST "1.0");
  m_top_node = xmlNewNode(NULL, BAD_CAST topTag.c_str());
  xmlDocSetRootElement(m_xml_document, m_top_node);
}

xmlXPathContextPtr XmlDocument::ensureXpathCtx()
{
  if (validation_xpath == NULL && m_xml_document != NULL)
  {
    validation_xpath = xmlXPathNewContext(m_xml_document);
  }
  return validation_xpath;
}

void XmlDocument::write_walkers(const std::string& opt_xml_path) { xmlSaveFormatFile(opt_xml_path.c_str(), m_xml_document, 1); }

void XmlDocument::appendNode(xmlNodePtr newChild) { xmlAddChild(m_top_node, newChild); }

void XmlDocument::appendNode(const std::string& expression, xmlNodePtr newChild)
{
  xmlXPathContextPtr xpathContext = ensureXpathCtx();
  CoreXPathObject res(expression.c_str(), xpathContext);
  if (res.size())
  {
    xmlAddChild(res[0], newChild);
  }
}

xmlNodePtr XmlDocument::appendNode(xmlNodePtr parent, const std::string& radialNodeTag)
{
  xmlNodePtr node = xmlNewChild(parent, NULL, BAD_CAST radialNodeTag.c_str(), NULL);
  return node;
}


bool XmlDocument::read_arguments(const std::string& sourcepath)
{
  if (m_xml_document != NULL)
    xmlFreeDoc(m_xml_document);

  m_xml_document = xmlReadFile(sourcepath.c_str(), NULL, XML_PARSE_HUGE);

  if (m_xml_document == NULL)
  {
    return false;
  }
  m_top_node = xmlDocGetRootElement(m_xml_document);
  if (m_top_node == NULL)
  {
    return false;
  }
  SourceStem = std::string(sourcepath, 0, sourcepath.size() - 4);
  return true;
}

bool XmlDocument::parseBuffer(const std::string_view data)
{
  if (m_xml_document != NULL)
    xmlFreeDoc(m_xml_document);

  m_xml_document = xmlReadMemory(data.data(), data.length(), NULL, NULL, XML_PARSE_HUGE);

  if (m_xml_document == NULL)
  {
    return false;
  }
  m_top_node = xmlDocGetRootElement(m_xml_document);
  if (m_top_node == NULL)
  {
    return false;
  }
  SourceStem = std::string("string");
  return true;
}

