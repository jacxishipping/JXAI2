// Qualification-only exhaustive observation of the pinned Unicode functions.
#include "unicode.h"
#include <cstdint>
#include <iostream>
int main() {
    uint64_t flags_hash = 14695981039346656037ULL;
    uint64_t lower_hash = flags_hash;
    for (uint32_t cp = 0; cp < 0x110000; ++cp) {
        if (0xd800 <= cp && cp <= 0xdfff) continue;
        const auto f = unicode_cpt_flags_from_cpt(cp);
        flags_hash = (flags_hash ^ (f.is_letter | (f.is_number << 1) | (f.is_whitespace << 2))) * 1099511628211ULL;
        const auto lower = unicode_tolower(cp);
        const bool relevant = lower == 's' || lower == 't' || lower == 'r' || lower == 'v' || lower == 'e' || lower == 'm' || lower == 'l' || lower == 'd';
        const uint32_t value = relevant ? lower : cp;
        for (int shift = 0; shift < 32; shift += 8) lower_hash = (lower_hash ^ ((value >> shift) & 255)) * 1099511628211ULL;
    }
    std::cout << "{\"flags_fnv1a64\":" << flags_hash << ",\"contraction_lower_fnv1a64\":" << lower_hash << "}\n";
}
