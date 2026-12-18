#!/usr/bin/env python3
import numpy as np


def scan_json_csv_structural(buf: np.ndarray) -> int:
    # Vectorized structural detection (simdjson-style quote/escape mask in NumPy)
    # Identify quotes not preceded by an unescaped backslash (single-backslash escape handling)
    is_bs = buf == 92
    # Handle runs of consecutive backslashes if any exist; for general inputs, check parity
    # Fast path: no consecutive backslashes
    escaped = np.zeros(buf.shape[0], dtype=np.bool_)
    if np.any(is_bs):
        bs_prev = np.empty_like(is_bs)
        bs_prev[0] = False
        bs_prev[1:] = is_bs[:-1]
        if not np.any(is_bs & bs_prev):
            escaped[1:] = is_bs[:-1]
        else:
            esc = False
            for idx in np.flatnonzero(is_bs):
                if esc:
                    esc = False
                else:
                    esc = True
                    if idx + 1 < buf.shape[0]:
                        escaped[idx + 1] = True

    real_quote = (buf == 34) & (~escaped)
    # Cumulative parity of real quotes: 1 means inside string (including opening quote, excluding closing quote)
    quote_cumsum = np.cumsum(real_quote, dtype=np.int32)
    in_str_after = (quote_cumsum & 1).astype(np.bool_)
    closing_quote = real_quote & (~in_str_after)
    outside = (~in_str_after) & (~real_quote)

    is_delim = outside & (
        (buf == 123) | (buf == 125) | (buf == 91) | (buf == 93) | (buf == 58) | (buf == 44)
    )
    is_nl = outside & (buf == 10)

    quote_count = int(np.count_nonzero(real_quote))
    line_count = int(np.count_nonzero(is_nl))
    structural_count = int(np.count_nonzero(is_delim)) + line_count

    # Extract exact ordered hash events: closing_quote -> (i & 0xFF), delim -> b, nl -> 10
    event_mask = closing_quote | is_delim | is_nl
    event_idx = np.flatnonzero(event_mask)
    event_vals = np.where(closing_quote[event_idx], event_idx & 0xFF, buf[event_idx]).tolist()

    h = 14695981039346656037
    prime = 1099511628211
    mask64 = 0xFFFFFFFFFFFFFFFF
    for v in event_vals:
        h = ((h ^ v) * prime) & mask64

    return (h & 0x3FFFFFFF) + structural_count + quote_count + line_count


def main() -> None:
    n = 33554432
    pat = np.empty(64, dtype=np.uint8)
    for m in range(64):
        if m == 0:
            v = 123
        elif m in (1, 4, 11, 13, 15, 20, 23, 25, 29, 31, 37):
            v = 34
        elif m == 2:
            v = 105
        elif m == 3:
            v = 100
        elif m in (5, 14, 30, 56):
            v = 58
        elif m in (10, 24, 33, 35, 38, 47, 49, 52):
            v = 44
        elif m == 12:
            v = 107
        elif m == 19:
            v = 92
        elif m == 45:
            v = 91
        elif m == 51:
            v = 93
        elif m == 62:
            v = 125
        elif m == 63:
            v = 10
        else:
            v = 97 + (m % 26)
        pat[m] = v
    buf = np.tile(pat, n // 64)
    print(scan_json_csv_structural(buf))


if __name__ == "__main__":
    main()
