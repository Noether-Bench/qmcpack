

#ifndef SIMLIB_MEMORY_REPORT_H
#define SIMLIB_MEMORY_REPORT_H

#include <iostream>
#include <string>

namespace simlib
{

void write_memory_report(const std::string& section_caption, std::ostream& log);

}
#endif
