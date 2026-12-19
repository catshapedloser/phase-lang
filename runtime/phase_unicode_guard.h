#ifndef PHASE_UNICODE_GUARD_H
#define PHASE_UNICODE_GUARD_H

#include <stddef.h>

/* Shared zero-alloc UTF-8 spoofing/injection detector used by both
 * phase_llm_tools.c and phase_gui_agent.c.
 *
 * Returns 1 if s contains any known invisible, BiDi, filler, variation
 * selector, line/paragraph separator, ideographic space, replacement char,
 * or Unicode TAG ASCII-smuggling codepoint; 0 otherwise (including NULL).
 */
static inline int phase_unicode_has_spoof(const char *s) {
    if (!s) return 0;
    const unsigned char *u = (const unsigned char *)s;
    for (size_t i = 0u; u[i] != 0u; ++i) {
        /* 2-byte invisible spoofing marks: U+00AD (SHY), U+034F (CGJ) */
        if (u[i + 1u] != 0u &&
            ((u[i] == 0xC2u && u[i + 1u] == 0xADu) ||
             (u[i] == 0xCDu && u[i + 1u] == 0x8Fu))) {
            return 1;
        }
        if (u[i + 1u] != 0u && u[i + 2u] != 0u) {
            /* Invisible fillers & variation selectors (U+180E, U+2800, U+3164, U+FE00..FE0F) */
            if ((u[i] == 0xE1u && u[i + 1u] == 0xA0u && u[i + 2u] == 0x8Eu) ||
                (u[i] == 0xE2u && u[i + 1u] == 0xA0u && u[i + 2u] == 0x80u) ||
                (u[i] == 0xE3u && u[i + 1u] == 0x85u && u[i + 2u] == 0xA4u) ||
                (u[i] == 0xEFu && u[i + 1u] == 0xB8u && (u[i + 2u] >= 0x80u && u[i + 2u] <= 0x8Fu))) {
                return 1;
            }
            /* Line/paragraph sep, ideographic space, replacement chars (U+2028, U+2029, U+3000, U+FFFC, U+FFFD) */
            if ((u[i] == 0xE2u && u[i + 1u] == 0x80u && (u[i + 2u] == 0xA8u || u[i + 2u] == 0xA9u)) ||
                (u[i] == 0xE3u && u[i + 1u] == 0x80u && u[i + 2u] == 0x80u) ||
                (u[i] == 0xEFu && u[i + 1u] == 0xBFu && (u[i + 2u] == 0xBCu || u[i + 2u] == 0xBDu))) {
                return 1;
            }
            /* BiDi overrides/isolates (CVE-2021-42574: U+202A..202E, U+2066..2069) */
            if ((u[i] == 0xE2u && u[i + 1u] == 0x80u && (u[i + 2u] >= 0xAAu && u[i + 2u] <= 0xAEu)) ||
                (u[i] == 0xE2u && u[i + 1u] == 0x81u && (u[i + 2u] >= 0xA6u && u[i + 2u] <= 0xA9u))) {
                return 1;
            }
            /* Zero-width / format marks (U+200B..200F), word joiner (U+2060), BOM (U+FEFF) */
            if ((u[i] == 0xE2u && u[i + 1u] == 0x80u && (u[i + 2u] >= 0x8Bu && u[i + 2u] <= 0x8Fu)) ||
                (u[i] == 0xE2u && u[i + 1u] == 0x81u && u[i + 2u] == 0xA0u) ||
                (u[i] == 0xEFu && u[i + 1u] == 0xBBu && u[i + 2u] == 0xBFu)) {
                return 1;
            }
            /* Unicode TAG ASCII-smuggling (U+E0001..U+E007F) */
            if (u[i] == 0xF3u && u[i + 1u] == 0xA0u && u[i + 3u] != 0u &&
                ((u[i + 2u] == 0x80u && u[i + 3u] >= 0x81u && u[i + 3u] <= 0xBFu) ||
                 (u[i + 2u] == 0x81u && u[i + 3u] >= 0x80u && u[i + 3u] <= 0xBFu))) {
                return 1;
            }
        }
    }
    return 0;
}

#endif /* PHASE_UNICODE_GUARD_H */
