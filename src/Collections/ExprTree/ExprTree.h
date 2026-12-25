
#ifndef EXPR_ENGINE_H
#define EXPR_ENGINE_H


#if EXPR_MAKE_EMPTY_CONSTRUCTORS

#define EXPR_EMPTY_CONSTRUCTORS(TYPE_NAME) \
  TYPE_NAME() {}                           \
  TYPE_NAME(const TYPE_NAME&) {}               \
  TYPE_NAME& operator=(const TYPE_NAME&) { return *this; }

#define EXPR_EMPTY_CONSTRUCTORS_TEMPLATE(TYPE_NAME, ARG) \
  TYPE_NAME() {}                                         \
  TYPE_NAME(const TYPE_NAME<ARG>&) {}                        \
  TYPE_NAME& operator=(const TYPE_NAME<ARG>&) { return *this; }

#else

#define EXPR_EMPTY_CONSTRUCTORS(TYPE_NAME)
#define EXPR_EMPTY_CONSTRUCTORS_TEMPLATE(TYPE_NAME, ARG)

#endif

#include "ExprTree/ConstantLeaf.h"
#include "ExprTree/ResultTraits.h"
#include "ExprTree/ExprTerms.h"
#include "ExprTree/OperatorKinds.h"
#include "ExprTree/ExprLeafOps.h"
#include "ExprTree/Mergers.h"
#include "ExprTree/TreeVisit.h"
#include "ExprTree/TermFactory.h"


#define EXPR_MAJOR_VERSION 2
#define EXPR_MINOR_VERSION 1
#define EXPR_PATCH_LEVEL 1
#define EXPR_VERSION_STRING "ExprTree 2.1.1"
#define EXPR_VERSION_NUM_STRING "2.1.1"

#endif

