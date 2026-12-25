// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal's table of what a device can do with a pixel format asks the device questions ("are you of family Apple1?") that are not
// about one format. To say yes for a few formats only, the device has to know which format is meant, and that shows in the place
// the question comes from: the table has its own code for each format. nm_format_places finds the places by letting the table
// ask about every format once. Pure, shared by the front end and its host test.
#ifndef NM_FORMAT_PLACES_H
#define NM_FORMAT_PLACES_H

#include <stdint.h>

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <vector>

// While the table is asked about one format: the answer to every question, and where they came from.
struct NmFormatAsk {
    bool answer;
    std::vector<const void *> places;
};

// The places where the table asks only about `formats`, sorted. table(format, ask) asks about one format, 1 up to `end`. The yes
// opens questions that a no hides, and the other way round; a place that any other format comes by is left out.
template <class Table>
static std::vector<const void *> nm_format_places(std::initializer_list<uint32_t> formats, uint32_t end, Table table) {
    NmFormatAsk own{true, {}}, others{true, {}};
    for (uint32_t f : formats) table(f, own);
    for (bool answer : {true, false}) {
        others.answer = answer;
        for (uint32_t f = 1; f < end; ++f) {
            if (std::find(formats.begin(), formats.end(), f) == formats.end()) table(f, others);
        }
    }
    std::sort(own.places.begin(), own.places.end());
    std::sort(others.places.begin(), others.places.end());
    own.places.erase(std::unique(own.places.begin(), own.places.end()), own.places.end());
    std::vector<const void *> only;
    std::set_difference(own.places.begin(), own.places.end(), others.places.begin(), others.places.end(),
                        std::back_inserter(only));
    return only;
}

#endif  // NM_FORMAT_PLACES_H
