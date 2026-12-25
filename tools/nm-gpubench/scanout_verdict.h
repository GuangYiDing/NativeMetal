// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// nm-gpubench scanoutubwc: the one verdict rule, used by the single run and by --scanout-compare (with the second,
// NATIVE_METAL_DISABLE_UBWC=1 run). Pure C++, shared with its host test.
//
// The question is whether WindowServer's screen buffers would gain from compression. WindowServer draws in system
// memory, and nearly all of its passes read their target (framebuffer fetch or a loaded target). So a verdict is given
// only when every frame that the ratios use ran in system memory (run the scene with NATIVE_METAL_FORCE_SYSMEM=1), and
// the answer is yes only when the fixed-function AND the framebuffer-fetch ratio are both at most 0.5. Above 0.5 it is
// no. It is "not measured", with every reason that applies, unless all of these hold:
//   - the plain run has NATIVE_METAL_DISABLE_UBWC unset (or 0); the second run, if given, has it at 1;
//   - the desktop content frames (fixed-function and fetch) and the empty frame of the compressed and the IOSurface
//     target all report "system memory";
//   - the plug-in's UBWC pass counter is known: 1 for the compressed target and 0 for the IOSurface target in the plain
//     run, 0 for both in the second run (the counter is direct proof, so no timing rule decides compression);
//   - the pictures of all targets agree;
//   - each target was timed in two blocks whose medians differ by at most 10 % (blocks of the same target);
//   - in every desktop content block of the compressed and the IOSurface target, p75 minus p25 is at most 10 % of the
//     block's median (a wider spread means something else was drawing: run the bench with nothing else on the screen);
//   - both ratios are finite and above 0; the second run's own ratios lie within 0.9 to 1.1 (both targets linear).
#ifndef NM_GPUBENCH_SCANOUT_VERDICT_H
#define NM_GPUBENCH_SCANOUT_VERDICT_H

#include <cmath>
#include <string>

static constexpr double kScanBlockTolerance = 0.10;   // two block medians of one target may differ by this much
static constexpr double kScanBlockSpread = 0.10;      // p75 - p25 of one content block, at most this part of its median
static constexpr double kScanWorthRatio = 0.5;        // compressed / iosurface at most this: worth it
static constexpr double kScanControlLow = 0.9, kScanControlHigh = 1.1;   // the second run's own ratio

enum ScanVerdict { SCAN_VERDICT_YES = 0, SCAN_VERDICT_NO = 1, SCAN_VERDICT_NOT_MEASURED = 2 };

static inline const char *scanVerdictText(ScanVerdict v) {
    return v == SCAN_VERDICT_YES ? "yes" : (v == SCAN_VERDICT_NO ? "no" : "not measured");
}

// Two block medians of one target agree (both finite, above 0, within kScanBlockTolerance of the smaller one).
static inline bool scanBlocksAgree(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b) || a <= 0 || b <= 0) return false;
    const double lo = a < b ? a : b, hi = a < b ? b : a;
    return hi - lo <= kScanBlockTolerance * lo;
}
// One content block is quiet: p75 - p25 at most kScanBlockSpread of its median (all finite, median above 0).
static inline bool scanBlockQuiet(double p25, double p50, double p75) {
    if (!std::isfinite(p25) || !std::isfinite(p50) || !std::isfinite(p75) || p50 <= 0 || p75 < p25) return false;
    return p75 - p25 <= kScanBlockSpread * p50;
}
// The time of a target from its two block medians (their mean), NaN when either is missing.
static inline double scanBlockTime(double a, double b) {
    return (std::isfinite(a) && std::isfinite(b)) ? 0.5 * (a + b) : NAN;
}

// What one run of the scene reports; index b: 0 fixed-function, 1 framebuffer fetch (desktop content); index t: 0 the
// compressed target, 1 the IOSurface target.
struct ScanRunFacts {
    bool present = false;              // the run's facts were found (the scene ran, the keys are in the JSON)
    std::string envDisableUbwc;        // NATIVE_METAL_DISABLE_UBWC as set, "" when unset
    std::string envForceSysmem;        // NATIVE_METAL_FORCE_SYSMEM as set, "" when unset (recorded, not decisive)
    double ratio[2] = {NAN, NAN};      // compressed / iosurface, each minus its empty frame
    std::string path[2][2];            // content frame path of [b][t]: "system memory", "tile (GMEM)", ...
    std::string emptyPath[2];          // empty frame path of [t]
    long long ubwcPasses[2][2] = {{-1, -1}, {-1, -1}};   // UBWC passes in the probe frame of [b][t], -1 unknown
    bool imagesAgree = false;          // all targets drew the same picture (every content and blend)
    bool blocksStable = false;         // every block pair the ratios use agrees (scanBlocksAgree)
    bool blocksQuiet = false;          // every desktop content block of both targets is quiet (scanBlockQuiet)
};

static inline void scanWhy(std::string &why, const std::string &prefix, const char *text) {
    if (!why.empty()) why += "; ";
    why += prefix + text;
}

// The facts of one run; `second` marks the NATIVE_METAL_DISABLE_UBWC=1 run.
static inline void scanCheckRun(const ScanRunFacts &f, bool second, std::string &why) {
    const std::string pre = second ? "second run: " : "";
    if (!f.present) { scanWhy(why, pre, "no scanoutubwc facts"); return; }
    const bool ubwcOff = f.envDisableUbwc == "1";
    const bool ubwcDefault = f.envDisableUbwc.empty() || f.envDisableUbwc == "0";
    if (second ? !ubwcOff : !ubwcDefault)
        scanWhy(why, pre, second ? "NATIVE_METAL_DISABLE_UBWC is not 1" : "NATIVE_METAL_DISABLE_UBWC is set");
    bool sys = true, passes = true;
    for (int b = 0; b < 2; ++b) {
        for (int t = 0; t < 2; ++t) {
            if (f.path[b][t] != "system memory") sys = false;
            const long long want = (!second && t == 0) ? 1 : 0;
            if (f.ubwcPasses[b][t] != want) passes = false;
        }
    }
    for (int t = 0; t < 2; ++t)
        if (f.emptyPath[t] != "system memory") sys = false;
    if (!sys) scanWhy(why, pre, "not every content and empty frame ran in system memory (NATIVE_METAL_FORCE_SYSMEM=1?)");
    if (!passes)
        scanWhy(why, pre, second ? "UBWC passes not 0 for both targets (or unknown)"
                                 : "UBWC passes not 1 for the compressed and 0 for the IOSurface target (or unknown)");
    if (!f.imagesAgree) scanWhy(why, pre, "pictures differ");
    if (!f.blocksStable) scanWhy(why, pre, "two blocks of one target differ by more than 10 %");
    if (!f.blocksQuiet)
        scanWhy(why, pre, "a desktop content block spreads more than 10 % of its median (p75 - p25): something "
                          "else was drawing");
    for (int b = 0; b < 2; ++b) {
        const double r = f.ratio[b];
        if (!std::isfinite(r) || r <= 0) {
            scanWhy(why, pre, b == 0 ? "fixed-function ratio missing" : "framebuffer-fetch ratio missing");
        } else if (second && (r < kScanControlLow || r > kScanControlHigh)) {
            scanWhy(why, pre, b == 0 ? "own fixed-function ratio outside 0.9-1.1"
                                     : "own framebuffer-fetch ratio outside 0.9-1.1");
        }
    }
}

// The verdict from the plain run, checked against the second run when one is given. `why` lists every reason for
// "not measured".
static inline ScanVerdict scanVerdict(const ScanRunFacts &plain, const ScanRunFacts *second, std::string &why) {
    why.clear();
    scanCheckRun(plain, false, why);
    if (second) scanCheckRun(*second, true, why);
    if (!why.empty()) return SCAN_VERDICT_NOT_MEASURED;
    return (plain.ratio[0] <= kScanWorthRatio && plain.ratio[1] <= kScanWorthRatio) ? SCAN_VERDICT_YES
                                                                                    : SCAN_VERDICT_NO;
}

#endif  // NM_GPUBENCH_SCANOUT_VERDICT_H
