// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// Host test of the nm-gpubench scanoutubwc verdict (scanout_verdict.h): the cases that must give "not measured", the
// measured yes and no, the two-ratio rule, the block rule and the spread rule.
#include <cmath>
#include <cstdio>
#include <string>

#include "../scanout_verdict.h"

namespace {
int g_fail = 0;
int g_checks = 0;
void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

ScanRunFacts goodPlain(double ff, double fetch) {
    ScanRunFacts f;
    f.present = true;
    f.envForceSysmem = "1";
    f.ratio[0] = ff;
    f.ratio[1] = fetch;
    for (int b = 0; b < 2; ++b) {
        for (int t = 0; t < 2; ++t) {
            f.path[b][t] = "system memory";
            f.ubwcPasses[b][t] = t == 0 ? 1 : 0;
        }
    }
    f.emptyPath[0] = f.emptyPath[1] = "system memory";
    f.imagesAgree = true;
    f.blocksStable = true;
    f.blocksQuiet = true;
    return f;
}
ScanRunFacts goodSecond() {
    ScanRunFacts f = goodPlain(1.0, 0.98);
    f.envDisableUbwc = "1";
    f.ubwcPasses[0][0] = f.ubwcPasses[1][0] = 0;
    return f;
}
ScanVerdict v1(const ScanRunFacts &p) {
    std::string why;
    return scanVerdict(p, nullptr, why);
}
ScanVerdict v2(const ScanRunFacts &p, const ScanRunFacts &s) {
    std::string why;
    return scanVerdict(p, &s, why);
}
}  // namespace

int main() {
    // blocks
    check(scanBlocksAgree(1.0, 1.09) && scanBlocksAgree(1.09, 1.0) && !scanBlocksAgree(1.0, 1.11) &&
              !scanBlocksAgree(4.6, 6.3) && !scanBlocksAgree(NAN, 1.0) && !scanBlocksAgree(0.0, 0.0),
          "two block medians agree within 10 % only");
    check(scanBlockQuiet(0.96, 1.0, 1.05) && scanBlockQuiet(1.0, 1.0, 1.0) && !scanBlockQuiet(0.9, 1.0, 1.11) &&
              !scanBlockQuiet(NAN, 1.0, 1.0) && !scanBlockQuiet(0.0, 0.0, 0.0) && !scanBlockQuiet(1.05, 1.0, 0.96) &&
              !scanBlockQuiet(1.0, 1.0, INFINITY),
          "a content block is quiet only with p75 - p25 within 10 % of its median");
    check(scanBlockTime(4.0, 5.0) == 4.5 && std::isnan(scanBlockTime(NAN, 1.0)), "block time is the mean of both");

    // measured answers
    check(v1(goodPlain(0.40, 0.45)) == SCAN_VERDICT_YES, "both ratios at most 0.5: yes");
    check(v1(goodPlain(0.50, 0.50)) == SCAN_VERDICT_YES, "0.5 is still yes");
    check(v1(goodPlain(0.51, 0.40)) == SCAN_VERDICT_NO && v1(goodPlain(0.40, 0.51)) == SCAN_VERDICT_NO &&
              v1(goodPlain(0.51, 0.51)) == SCAN_VERDICT_NO,
          "0.51 is no");
    check(v1(goodPlain(0.45, 0.75)) == SCAN_VERDICT_NO, "fetch gains too little: no");
    check(v1(goodPlain(0.75, 0.45)) == SCAN_VERDICT_NO, "fixed-function gains too little: no");
    check(v1(goodPlain(0.975, 0.98)) == SCAN_VERDICT_NO, "compressed (passes 1 vs 0) with a 2.5 % gain: a measured no");
    check(v2(goodPlain(0.40, 0.45), goodSecond()) == SCAN_VERDICT_YES, "with a good second run: yes");
    check(v2(goodPlain(0.40, 0.65), goodSecond()) == SCAN_VERDICT_NO, "with a good second run: no");

    // not measured
    ScanRunFacts p;
    p = goodPlain(0.4, 0.4); p.path[0][0] = "path unknown";
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "path unknown");
    p = goodPlain(0.4, 0.4); p.path[1][1] = "tile (GMEM)";
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "a content frame in tile memory");
    p = goodPlain(0.4, 0.4); p.emptyPath[0] = "tile (GMEM)";
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "an empty frame on another path");
    p = goodPlain(0.4, 0.4); p.imagesAgree = false; p.path[0][0] = "path unknown";
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "wrong picture with unknown path");
    p = goodPlain(0.4, 0.4); p.imagesAgree = false;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "wrong picture");
    p = goodPlain(0.4, 0.4); p.ubwcPasses[0][0] = 0;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "0 against 0 compressed passes");
    p = goodPlain(0.4, 0.4); p.ubwcPasses[1][0] = -1;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "pass counter unknown");
    p = goodPlain(0.4, 0.4); p.ubwcPasses[0][1] = 1;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "the IOSurface target compressed");
    p = goodPlain(0.4, 0.4); p.blocksStable = false;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "blocks differ by more than 10 %");
    p = goodPlain(NAN, 0.4);
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "ratio missing (content minus empty frame <= 0)");
    p = goodPlain(0.4, 0.4); p.envDisableUbwc = "1";
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "plain run with the off switch");
    p = goodPlain(0.4, 0.4); p.present = false;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "no facts");
    ScanRunFacts s = goodSecond(); s.envDisableUbwc = "";
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run without the off switch");
    s = goodSecond(); s.ratio[0] = 0.55;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run's own ratio 0.55");
    s = goodSecond(); s.ubwcPasses[0][0] = 1;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run still compressed");
    s = goodSecond(); s.path[1][0] = "tile (GMEM)";
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run in tile memory");
    s = goodSecond(); s.imagesAgree = false;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run with a wrong picture");
    s = goodSecond(); s.blocksStable = false;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run with unstable blocks");
    s = goodSecond(); s.blocksQuiet = false;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run with a spread content block");
    s = goodSecond(); s.ratio[1] = 0.55;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run's own fetch ratio 0.55");
    s = goodSecond(); s.ratio[1] = 1.2;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run's own fetch ratio 1.2");
    s = goodSecond(); s.ratio[0] = 1.2;
    check(v2(goodPlain(0.4, 0.4), s) == SCAN_VERDICT_NOT_MEASURED, "second run's own fixed-function ratio 1.2");
    p = goodPlain(INFINITY, 0.4);
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "fixed-function ratio infinite");
    p = goodPlain(0.4, INFINITY);
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "fetch ratio infinite");
    p = goodPlain(0.0, 0.4);
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "fixed-function ratio 0");
    p = goodPlain(0.4, 0.0);
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "fetch ratio 0");
    p = goodPlain(0.4, 0.4); p.emptyPath[1] = "tile (GMEM)";
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "the IOSurface target's empty frame in tile memory");
    p = goodPlain(0.4, 0.4); p.blocksQuiet = false;
    check(v1(p) == SCAN_VERDICT_NOT_MEASURED, "a content block spreads more than 10 % (something else was drawing)");
    {
        std::string why;
        ScanRunFacts q = goodPlain(0.4, 0.4);
        q.path[0][0] = "path unknown";
        q.imagesAgree = false;
        q.blocksStable = false;
        q.blocksQuiet = false;
        scanVerdict(q, nullptr, why);
        check(why.find("system memory") != std::string::npos && why.find("pictures differ") != std::string::npos &&
                  why.find("10 %") != std::string::npos && why.find("something else was drawing") != std::string::npos,
              "every reason is listed");
        check(std::string(scanVerdictText(SCAN_VERDICT_NOT_MEASURED)) == "not measured" &&
                  std::string(scanVerdictText(SCAN_VERDICT_YES)) == "yes" &&
                  std::string(scanVerdictText(SCAN_VERDICT_NO)) == "no",
              "verdict words");
    }
    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d of %d check(s)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: nm-gpubench scanoutubwc verdict: %d checks (yes only with both ratios <= 0.5 in system memory, "
                "pass counter 1/0, same pictures, stable and quiet blocks; above 0.5 no; every other case not "
                "measured)\n",
                g_checks);
    return 0;
}
