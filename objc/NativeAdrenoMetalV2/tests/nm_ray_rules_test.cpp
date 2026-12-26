// SPDX-License-Identifier: MIT
// Host test of nm_ray_rules.h. Build and run:
//   c++ -std=c++20 -Wall -Wextra tests/nm_ray_rules_test.cpp -o /tmp/nm_ray_rules_test && /tmp/nm_ray_rules_test
#include "../nm_ray_rules.h"

#include <cstdio>
#include <set>
#include <string>
#include <thread>

static int g_failed = 0;
static void check(bool ok, const std::string &what) {
    if (!ok && ++g_failed) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

static void test_numbers() {
    struct Function { bool intersection; const char *name; uint8_t code[32], constants[32]; };
    const auto function = [](const char *name, uint8_t code, uint8_t constants, bool intersection = true) {
        Function f{intersection, name, {}, {}};
        f.code[31] = code, f.constants[31] = constants;
        return f;
    };
    const auto of = [](const Function &f) { return NmRayFunction{&f, f.intersection, f.name, f.code, f.constants}; };
    const Function linked[] = {function("leaf", 1, 0), function("ball", 2, 0), function("ball", 2, 1), function("ball", 3, 0), function("other", 1, 0, false), function("ball", 2, 1)};
    const auto number = [&](const NmRayFunction &wanted) { return nm_ray_function_number(6, [&](uint32_t i) { return of(linked[i]); }, wanted); };
    for (uint32_t i = 0; i < 6; ++i) check(number(of(linked[i])) == (i == 4 ? 0 : i + 1), "the function of place " + std::to_string(i));
    check(number(of(function("ball", 2, 1))) == 3 && number(of(function("ball", 3, 0))) == 4 && number(of(function("leaf", 1, 0))) == 1, "the same function made again");
    check(number(of(function("ball", 9, 0))) == 0, "the name of a linked function, but other code");
    check(number(of(function("ball", 2, 7))) == 0, "the name and the code of a linked function, but other constants");
    check(number(of(function("bat", 2, 0))) == 0, "the code of a linked function, but another name");
    check(number(of(function("ball", 2, 0, false))) == 0, "no intersection function");
    check(number(of(function(nullptr, 2, 0))) == 0 && number({}) == 0, "a function without a name, and none");
    check(nm_ray_function_number(0, [&](uint32_t) { return NmRayFunction{}; }, of(linked[0])) == 0, "a pipeline without functions");
}

static void test_usage() {
    // The numbers of Metal: MTLResourceUsageRead 1, MTLResourceUsageWrite 2
    check(nm_ray_table_buffer_usage(false) == 3 && nm_ray_table_buffer_usage(true) == 1, "the usage of a buffer in a table");
}

// What a GPU may still read has to be alive: with a list of numbers for each list of structures, the test follows by hand who needs what.
static void test_parts() {
    using List = std::shared_ptr<const std::set<int>>;
    using Parts = NmRayParts<List>;
    const auto list = [](std::set<int> s) { return std::make_shared<const std::set<int>>(std::move(s)); };
    const auto needs = [](Parts &p) {
        std::set<int> r;
        for (const List &l : p.all()) r.insert(l->begin(), l->end());
        return r;
    };
    const auto parts = std::make_shared<Parts>();
    check(needs(*parts).empty() && !parts->now(), "nothing was built");
    std::weak_ptr<const std::set<int>> first, second;
    {
        List a = list({1, 2});
        first = a;
        auto build = Parts::encode(parts, {a});
        a.reset();
        check(needs(*parts) == std::set<int>{1, 2} && !parts->now(), "encoded: whoever comes behind it needs them");
        build->done(list({2})); // It has instances of one of them only
        check(needs(*parts) == std::set<int>{2} && first.expired(), "built: only what it has instances of");
    }
    check(needs(*parts) == std::set<int>{2}, "the command buffer goes, the parts stay");
    {
        const auto build = Parts::encode(parts, {list({3})});
        check(needs(*parts) == std::set<int>{2, 3} && *parts->now() == std::set<int>{2}, "encoded again: until it runs, the old ones are read, and behind it the new ones");
        const auto next = Parts::encode(parts, {list({4}), nullptr, list({5})});
        check(needs(*parts) == std::set<int>{2, 3, 4, 5}, "two builds on their way");
        build->done(list({3}));
        check(needs(*parts) == std::set<int>{3, 4, 5}, "the first one has run");
        next->done(list({4, 5})), next->done(list({5})); // A copy that is refitted then
        check(needs(*parts) == std::set<int>{5}, "the second one has run");
    }
    {
        List never = list({6});
        second = never;
        const auto build = Parts::encode(parts, {std::move(never)});
        check(needs(*parts) == std::set<int>{5, 6}, "a build that will not run");
    }
    check(needs(*parts) == std::set<int>{5} && second.expired(), "a command buffer that was never committed, or a build that failed, changes nothing");
    {
        const auto build = Parts::encode(parts, {});
        build->done(nullptr);
        check(needs(*parts).empty(), "a structure of triangles has no parts");
    }
    // A build may outlive the structure
    auto lonely = std::make_shared<Parts>();
    const auto build = Parts::encode(lonely, {list({1})});
    lonely.reset();
    build->done(list({1}));
    // And several threads encode, use and build at the same time (the sanitizer looks)
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) threads.emplace_back([&] {
        for (int i = 0; i < 500; ++i) {
            const auto one = Parts::encode(parts, {list({i})});
            check(needs(*parts).count(i), "what was just encoded is needed");
            if (i % 3) one->done(list({i}));
        }
    });
    for (std::thread &t : threads) t.join();
    check(parts->all().size() == 1, "only one list is left");
}

int main() {
    test_numbers();
    test_usage();
    test_parts();
    if (g_failed) return std::fprintf(stderr, "nm_ray_rules_test: %d failures\n", g_failed), 1;
    std::printf("nm_ray_rules_test: PASS\n");
}
