// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of nm_format_places.h with a table made like Metal's. Build and run:
//   c++ -std=c++20 -Wall -Wextra tests/nm_format_places_test.cpp -o /tmp/nm_format_places_test && /tmp/nm_format_places_test
#include "../nm_format_places.h"

#include <cstdio>
#include <functional>

static int failures = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

static const char place[16] = {};
using Question = std::function<bool(int)>;  // a question from place n: is it one of the families?

// What the device can do with a format: bit 0 valid, bit 1 write.
static int table(uint32_t format, const Question &apple) {
    int flags = 0;
    switch (format) {
        case 71:
        case 81:  // one piece of code for both, a second question behind the yes, another one behind the no
            flags = apple(0) ? (apple(1) ? 3 : 1) : (apple(2) ? 0 : 1);
            break;
        case 11:  // comes by a place that format 12 uses too
            flags = apple(3) && apple(4) ? 3 : 0;
            break;
        case 12:
            flags = apple(5) ? 1 : (apple(4) ? 3 : 1);
            break;
        case 40:
            flags = apple(6) ? 1 : 0;
            break;
        default:
            return 0;
    }
    apple(7);  // asked about all of them
    return flags;
}

int main() {
    const auto record = [](uint32_t format, NmFormatAsk &ask) {
        table(format, [&](int n) {
            ask.places.push_back(place + n);
            return ask.answer;
        });
    };
    const auto flags = [](uint32_t format, const std::vector<const void *> &yes) {
        return table(format, [&](int n) { return std::binary_search(yes.begin(), yes.end(), (const void *)(place + n)); });
    };
    const std::vector<const void *> none, srgb = nm_format_places({71, 81}, 100, record);
    check(srgb == std::vector<const void *>{place + 0, place + 1}, "the places of 71 and 81, without the common one");
    check(flags(71, none) == 1 && flags(81, none) == 1, "not writable at first");
    check(flags(71, srgb) == 3 && flags(81, srgb) == 3, "writable with the yes");
    for (uint32_t f = 1; f < 100; ++f)
        if (f != 71 && f != 81) check(flags(f, srgb) == flags(f, none), "no other format changes");

    // 12 asks at place 4 only after a no; 11 cannot have it then, and stays as it is.
    const std::vector<const void *> with11 = nm_format_places({11, 71, 81}, 100, record);
    check(with11 == std::vector<const void *>{place + 0, place + 1, place + 3}, "a place that another format comes by");
    check(flags(11, with11) == flags(11, none) && flags(12, with11) == flags(12, none), "neither of them changes");

    check(nm_format_places({200}, 100, record).empty(), "a format the table does not know");
    if (failures) return std::fprintf(stderr, "nm_format_places_test: %d failures\n", failures), 1;
    std::printf("nm_format_places_test: PASS\n");
    return 0;
}
