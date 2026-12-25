
#include "RunAbort.h"
#include <iostream>
#include "config.h"


void breakableRunAbort(const std::string& message_text)
{
  std::cerr << message_text << '\n';
  exit(1);
}
