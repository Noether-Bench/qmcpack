

#ifndef CORE_HOSTINFO_H
#define CORE_HOSTINFO_H

#include <string>

std::string localNodeName();

std::string currentTimestamp();

std::string currentTimestamp(const char* format);

size_t availablememory();

size_t peakresidentkb();

#endif
