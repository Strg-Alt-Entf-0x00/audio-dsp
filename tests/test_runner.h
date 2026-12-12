#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace audio_dsp::test {

struct TestStats {
    int passed = 0;
    int failed = 0;
};

inline TestStats& stats() {
    static TestStats s;
    return s;
}

inline void recordCheck(bool cond, const char* expr, const char* file, int line, const std::string& detail = {}) {
    if (cond) {
        ++stats().passed;
    } else {
        ++stats().failed;
        std::cerr << "[FAIL] " << file << ":" << line << " - " << expr;
        if (!detail.empty()) {
            std::cerr << " (" << detail << ")";
        }
        std::cerr << "\n";
    }
}

inline int finishSuite(const char* suiteName) {
    const auto& s = stats();
    if (s.failed == 0) {
        std::cout << "[PASS] " << suiteName << " (" << s.passed << " assertions passed)\n";
        return 0;
    }
    std::cerr << "[FAIL] " << suiteName << " (" << s.passed << " passed, " << s.failed << " failed)\n";
    return 1;
}

} // namespace audio_dsp::test

#define CHECK(expr) \
    ::audio_dsp::test::recordCheck(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

#define CHECK_NEAR(actual, expected, tol)                                                \
    do {                                                                                 \
        const double _a = static_cast<double>(actual);                                   \
        const double _e = static_cast<double>(expected);                                 \
        const double _t = static_cast<double>(tol);                                      \
        std::ostringstream _oss;                                                         \
        _oss << "actual=" << _a << ", expected=" << _e << ", tol=" << _t;                \
        ::audio_dsp::test::recordCheck(                                                   \
            std::isfinite(_a) && std::abs(_a - _e) <= _t,                                \
            #actual " ~= " #expected, __FILE__, __LINE__, _oss.str());                   \
    } while (0)
