#include "phase_net_io.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
#define PHASE_HAVE_KQUEUE 1
#include <sys/event.h>
#include <sys/time.h>
#elif defined(__linux__)
#define PHASE_HAVE_EPOLL 1
#include <sys/epoll.h>
#else
#define PHASE_HAVE_POLL 1
#include <poll.h>
#endif

/* -------- Zero-Copy Fixed-Slot Buffer Pool -------- */

void phase_net_pool_init(PhaseNetBufPool *pool) {
    if (!pool) return;
    memset(pool->in_use, 0, sizeof(pool->in_use));
    for (uint32_t i = 0; i < PHASE_NET_POOL_SLOTS; ++i) {
        pool->free_stack[i] = (PHASE_NET_POOL_SLOTS - 1u) - i;
    }
    pool->free_top = PHASE_NET_POOL_SLOTS;
    pool->alloc_count = 0;
    pool->release_count = 0;
}

PhaseNetStatus phase_net_pool_acquire(PhaseNetBufPool *pool, PhaseNetSlice *out_slice) {
    if (!pool || !out_slice) return PHASE_NET_ERR_ARGS;
    if (pool->free_top == 0) return PHASE_NET_ERR_NOMEM;
    uint32_t slot = pool->free_stack[--pool->free_top];
    if (slot >= PHASE_NET_POOL_SLOTS || pool->in_use[slot]) {
        return PHASE_NET_ERR_STATE;
    }
    pool->in_use[slot] = 1;
    pool->alloc_count++;
    out_slice->slot_id = slot;
    out_slice->len = PHASE_NET_SLOT_BYTES;
    out_slice->ptr = pool->storage[slot];
    return PHASE_NET_OK;
}

PhaseNetStatus phase_net_pool_release(PhaseNetBufPool *pool, PhaseNetSlice *slice) {
    if (!pool || !slice) return PHASE_NET_ERR_ARGS;
    uint32_t slot = slice->slot_id;
    if (slot >= PHASE_NET_POOL_SLOTS || !pool->in_use[slot]) {
        return PHASE_NET_ERR_STATE;
    }
    if (pool->free_top >= PHASE_NET_POOL_SLOTS) {
        return PHASE_NET_ERR_STATE;
    }
    pool->in_use[slot] = 0;
    pool->free_stack[pool->free_top++] = slot;
    pool->release_count++;
    slice->ptr = NULL;
    slice->len = 0;
    return PHASE_NET_OK;
}

uint32_t phase_net_pool_available(const PhaseNetBufPool *pool) {
    if (!pool) return 0;
    return pool->free_top;
}

/* -------- Backpressured Async Stream Window -------- */

void phase_stream_window_init(PhaseAsyncStreamWindow *w, uint32_t initial_window) {
    if (!w) return;
    w->send_window = initial_window;
    w->recv_window = initial_window;
    w->initial_window = initial_window;
    w->bytes_sent = 0;
    w->bytes_recvd = 0;
    w->backpressure_stalls = 0;
}

PhaseNetStatus phase_stream_window_consume_send(PhaseAsyncStreamWindow *w, uint32_t nbytes) {
    if (!w) return PHASE_NET_ERR_ARGS;
    if (nbytes > w->send_window) {
        w->backpressure_stalls++;
        return PHASE_NET_ERR_BACKPRESSURE;
    }
    w->send_window -= nbytes;
    w->bytes_sent += nbytes;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_stream_window_credit_send(PhaseAsyncStreamWindow *w, uint32_t delta) {
    if (!w || delta == 0) return PHASE_NET_ERR_ARGS;
    if (delta > (0x7FFFFFFFu - w->send_window)) return PHASE_NET_ERR_PROTO;
    w->send_window += delta;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_stream_window_consume_recv(PhaseAsyncStreamWindow *w, uint32_t nbytes) {
    if (!w) return PHASE_NET_ERR_ARGS;
    if (nbytes > w->recv_window) {
        w->backpressure_stalls++;
        return PHASE_NET_ERR_BACKPRESSURE;
    }
    w->recv_window -= nbytes;
    w->bytes_recvd += nbytes;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_stream_window_credit_recv(PhaseAsyncStreamWindow *w, uint32_t delta) {
    if (!w || delta == 0) return PHASE_NET_ERR_ARGS;
    if (delta > (0x7FFFFFFFu - w->recv_window)) return PHASE_NET_ERR_PROTO;
    w->recv_window += delta;
    return PHASE_NET_OK;
}

/* -------- RFC 9113 HTTP/2 9-Byte Frame Codec -------- */

PhaseNetStatus phase_h2_encode_frame(
    uint8_t *out,
    size_t out_cap,
    uint8_t type,
    uint8_t flags,
    uint32_t stream_id,
    const uint8_t *payload,
    uint32_t payload_len,
    uint32_t max_frame_size,
    size_t *out_written) {
    if (!out || !out_written) return PHASE_NET_ERR_ARGS;
    if (payload_len > 0 && !payload) return PHASE_NET_ERR_ARGS;
    if (max_frame_size == 0) max_frame_size = PHASE_H2_DEFAULT_MAX_FRAME_SIZE;
    if (max_frame_size > PHASE_H2_HARD_MAX_FRAME_SIZE) max_frame_size = PHASE_H2_HARD_MAX_FRAME_SIZE;
    if (payload_len > max_frame_size) return PHASE_NET_ERR_PROTO;
    if (stream_id > PHASE_H2_STREAM_ID_MASK) return PHASE_NET_ERR_PROTO;

    /* RFC 9113 stream ID rules for connection-level frames */
    if ((type == PHASE_H2_SETTINGS || type == PHASE_H2_PING || type == PHASE_H2_GOAWAY) && stream_id != 0) {
        return PHASE_NET_ERR_PROTO;
    }
    if ((type == PHASE_H2_DATA || type == PHASE_H2_HEADERS || type == PHASE_H2_RST_STREAM ||
         type == PHASE_H2_CONTINUATION || type == PHASE_H2_PRIORITY) && stream_id == 0) {
        return PHASE_NET_ERR_PROTO;
    }
    if (type == PHASE_H2_PING && payload_len != 8u) return PHASE_NET_ERR_PROTO;
    if (type == PHASE_H2_WINDOW_UPDATE && payload_len != 4u) return PHASE_NET_ERR_PROTO;
    if (type == PHASE_H2_RST_STREAM && payload_len != 4u) return PHASE_NET_ERR_PROTO;

    size_t total = PHASE_H2_HEADER_LEN + (size_t)payload_len;
    if (total > out_cap) return PHASE_NET_ERR_BOUNDS;

    out[0] = (uint8_t)((payload_len >> 16) & 0xFFu);
    out[1] = (uint8_t)((payload_len >> 8) & 0xFFu);
    out[2] = (uint8_t)(payload_len & 0xFFu);
    out[3] = type;
    out[4] = flags;
    out[5] = (uint8_t)((stream_id >> 24) & 0x7Fu);
    out[6] = (uint8_t)((stream_id >> 16) & 0xFFu);
    out[7] = (uint8_t)((stream_id >> 8) & 0xFFu);
    out[8] = (uint8_t)(stream_id & 0xFFu);
    if (payload_len > 0) {
        memcpy(out + PHASE_H2_HEADER_LEN, payload, payload_len);
    }
    *out_written = total;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_decode_frame(
    const uint8_t *in,
    size_t in_len,
    uint32_t max_frame_size,
    PhaseH2Frame *out_frame,
    size_t *out_consumed) {
    if (!in || !out_frame || !out_consumed) return PHASE_NET_ERR_ARGS;
    if (in_len < PHASE_H2_HEADER_LEN) return PHASE_NET_ERR_BOUNDS;
    if (max_frame_size == 0) max_frame_size = PHASE_H2_DEFAULT_MAX_FRAME_SIZE;
    if (max_frame_size > PHASE_H2_HARD_MAX_FRAME_SIZE) max_frame_size = PHASE_H2_HARD_MAX_FRAME_SIZE;

    uint32_t length = ((uint32_t)in[0] << 16) | ((uint32_t)in[1] << 8) | (uint32_t)in[2];
    uint8_t type = in[3];
    uint8_t flags = in[4];
    uint32_t stream_id = (((uint32_t)in[5] << 24) | ((uint32_t)in[6] << 16) |
                          ((uint32_t)in[7] << 8) | (uint32_t)in[8]) & PHASE_H2_STREAM_ID_MASK;

    if (type > PHASE_H2_CONTINUATION) return PHASE_NET_ERR_PROTO;
    if (length > max_frame_size) return PHASE_NET_ERR_PROTO;
    if ((type == PHASE_H2_SETTINGS || type == PHASE_H2_PING || type == PHASE_H2_GOAWAY) && stream_id != 0) {
        return PHASE_NET_ERR_PROTO;
    }
    if ((type == PHASE_H2_DATA || type == PHASE_H2_HEADERS || type == PHASE_H2_RST_STREAM ||
         type == PHASE_H2_CONTINUATION || type == PHASE_H2_PRIORITY) && stream_id == 0) {
        return PHASE_NET_ERR_PROTO;
    }
    if (type == PHASE_H2_PING && length != 8u) return PHASE_NET_ERR_PROTO;
    if (type == PHASE_H2_WINDOW_UPDATE && length != 4u) return PHASE_NET_ERR_PROTO;
    if (type == PHASE_H2_RST_STREAM && length != 4u) return PHASE_NET_ERR_PROTO;

    size_t total = PHASE_H2_HEADER_LEN + (size_t)length;
    if (total > in_len) return PHASE_NET_ERR_BOUNDS;

    out_frame->length = length;
    out_frame->type = type;
    out_frame->flags = flags;
    out_frame->stream_id = stream_id;
    out_frame->payload = (length > 0) ? (in + PHASE_H2_HEADER_LEN) : NULL;
    *out_consumed = total;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_stream_step(
    PhaseH2StreamState *state,
    uint8_t frame_type,
    uint8_t flags,
    int is_outbound) {
    if (!state) return PHASE_NET_ERR_ARGS;
    if (frame_type == PHASE_H2_RST_STREAM) {
        if (*state == PHASE_H2_STREAM_IDLE) return PHASE_NET_ERR_STATE;
        *state = PHASE_H2_STREAM_CLOSED;
        return PHASE_NET_OK;
    }
    switch (*state) {
        case PHASE_H2_STREAM_IDLE:
            if (frame_type == PHASE_H2_HEADERS) {
                if (flags & PHASE_H2_FLAG_END_STREAM) {
                    *state = is_outbound ? PHASE_H2_STREAM_HALF_CLOSED_LOCAL : PHASE_H2_STREAM_HALF_CLOSED_REMOTE;
                } else {
                    *state = PHASE_H2_STREAM_OPEN;
                }
                return PHASE_NET_OK;
            }
            return PHASE_NET_ERR_STATE;
        case PHASE_H2_STREAM_OPEN:
            if (frame_type == PHASE_H2_DATA || frame_type == PHASE_H2_HEADERS) {
                if (flags & PHASE_H2_FLAG_END_STREAM) {
                    *state = is_outbound ? PHASE_H2_STREAM_HALF_CLOSED_LOCAL : PHASE_H2_STREAM_HALF_CLOSED_REMOTE;
                }
                return PHASE_NET_OK;
            }
            if (frame_type == PHASE_H2_WINDOW_UPDATE || frame_type == PHASE_H2_PRIORITY || frame_type == PHASE_H2_CONTINUATION) {
                return PHASE_NET_OK;
            }
            return PHASE_NET_ERR_STATE;
        case PHASE_H2_STREAM_HALF_CLOSED_LOCAL:
            if (!is_outbound && (frame_type == PHASE_H2_DATA || frame_type == PHASE_H2_HEADERS)) {
                if (flags & PHASE_H2_FLAG_END_STREAM) *state = PHASE_H2_STREAM_CLOSED;
                return PHASE_NET_OK;
            }
            if (frame_type == PHASE_H2_WINDOW_UPDATE || frame_type == PHASE_H2_PRIORITY) return PHASE_NET_OK;
            return PHASE_NET_ERR_STATE;
        case PHASE_H2_STREAM_HALF_CLOSED_REMOTE:
            if (is_outbound && (frame_type == PHASE_H2_DATA || frame_type == PHASE_H2_HEADERS)) {
                if (flags & PHASE_H2_FLAG_END_STREAM) *state = PHASE_H2_STREAM_CLOSED;
                return PHASE_NET_OK;
            }
            if (frame_type == PHASE_H2_WINDOW_UPDATE || frame_type == PHASE_H2_PRIORITY) return PHASE_NET_OK;
            return PHASE_NET_ERR_STATE;
        case PHASE_H2_STREAM_CLOSED:
        default:
            return PHASE_NET_ERR_STATE;
    }
}

PhaseNetStatus phase_h2_encode_window_update(
    uint8_t *out,
    size_t out_cap,
    uint32_t stream_id,
    uint32_t increment,
    size_t *out_written) {
    if (!out || !out_written) return PHASE_NET_ERR_ARGS;
    if (increment == 0u || (increment & 0x80000000u) != 0u) return PHASE_NET_ERR_PROTO;
    uint8_t payload[4];
    payload[0] = (uint8_t)((increment >> 24) & 0x7Fu);
    payload[1] = (uint8_t)((increment >> 16) & 0xFFu);
    payload[2] = (uint8_t)((increment >> 8) & 0xFFu);
    payload[3] = (uint8_t)(increment & 0xFFu);
    return phase_h2_encode_frame(
        out, out_cap, (uint8_t)PHASE_H2_WINDOW_UPDATE, 0u,
        stream_id, payload, 4u, PHASE_H2_DEFAULT_MAX_FRAME_SIZE, out_written);
}

PhaseNetStatus phase_h2_decode_window_update(
    const PhaseH2Frame *frame,
    uint32_t *out_increment) {
    if (!frame || !out_increment) return PHASE_NET_ERR_ARGS;
    if (frame->type != (uint8_t)PHASE_H2_WINDOW_UPDATE || frame->length != 4u || !frame->payload) {
        return PHASE_NET_ERR_PROTO;
    }
    uint32_t inc = ((uint32_t)(frame->payload[0] & 0x7Fu) << 24)
                 | ((uint32_t)frame->payload[1] << 16)
                 | ((uint32_t)frame->payload[2] << 8)
                 | ((uint32_t)frame->payload[3]);
    if (inc == 0u) return PHASE_NET_ERR_PROTO;
    *out_increment = inc;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_encode_rst_stream(
    uint8_t *out,
    size_t out_cap,
    uint32_t stream_id,
    uint32_t error_code,
    size_t *out_written) {
    if (stream_id == 0u || stream_id > PHASE_H2_STREAM_ID_MASK) return PHASE_NET_ERR_PROTO;
    uint8_t payload[4];
    payload[0] = (uint8_t)((error_code >> 24) & 0xFFu);
    payload[1] = (uint8_t)((error_code >> 16) & 0xFFu);
    payload[2] = (uint8_t)((error_code >> 8) & 0xFFu);
    payload[3] = (uint8_t)(error_code & 0xFFu);
    return phase_h2_encode_frame(
        out, out_cap, (uint8_t)PHASE_H2_RST_STREAM, 0u,
        stream_id, payload, 4u, PHASE_H2_DEFAULT_MAX_FRAME_SIZE, out_written);
}

PhaseNetStatus phase_h2_decode_rst_stream(
    const PhaseH2Frame *frame,
    uint32_t *out_error_code) {
    if (!frame || !out_error_code) return PHASE_NET_ERR_ARGS;
    if (frame->type != (uint8_t)PHASE_H2_RST_STREAM || frame->length != 4u ||
        frame->stream_id == 0u || !frame->payload) {
        return PHASE_NET_ERR_PROTO;
    }
    *out_error_code = ((uint32_t)frame->payload[0] << 24) |
                      ((uint32_t)frame->payload[1] << 16) |
                      ((uint32_t)frame->payload[2] << 8) |
                      (uint32_t)frame->payload[3];
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_encode_ping(
    uint8_t *out,
    size_t out_cap,
    int is_ack,
    const uint8_t opaque[8],
    size_t *out_written) {
    if (!opaque) return PHASE_NET_ERR_ARGS;
    uint8_t flags = is_ack ? PHASE_H2_FLAG_ACK : 0u;
    return phase_h2_encode_frame(
        out, out_cap, (uint8_t)PHASE_H2_PING, flags,
        0u, opaque, 8u, PHASE_H2_DEFAULT_MAX_FRAME_SIZE, out_written);
}

PhaseNetStatus phase_h2_decode_ping(
    const PhaseH2Frame *frame,
    int *out_is_ack,
    uint8_t out_opaque[8]) {
    if (!frame || !out_is_ack || !out_opaque) return PHASE_NET_ERR_ARGS;
    if (frame->type != (uint8_t)PHASE_H2_PING || frame->length != 8u ||
        frame->stream_id != 0u || !frame->payload) {
        return PHASE_NET_ERR_PROTO;
    }
    *out_is_ack = (frame->flags & PHASE_H2_FLAG_ACK) ? 1 : 0;
    memcpy(out_opaque, frame->payload, 8u);
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_encode_goaway(
    uint8_t *out,
    size_t out_cap,
    uint32_t last_stream_id,
    uint32_t error_code,
    const uint8_t *debug_data,
    size_t debug_len,
    size_t *out_written) {
    if (!out || !out_written) return PHASE_NET_ERR_ARGS;
    if (debug_len > 0u && !debug_data) return PHASE_NET_ERR_ARGS;
    if (last_stream_id > 0x7FFFFFFFu) return PHASE_NET_ERR_PROTO;
    if (debug_len > (size_t)PHASE_H2_DEFAULT_MAX_FRAME_SIZE - 8u) return PHASE_NET_ERR_PROTO;
    uint32_t payload_len = (uint32_t)(8u + debug_len);
    size_t total = 9u + (size_t)payload_len;
    if (out_cap < total) return PHASE_NET_ERR_NOMEM;
    out[0] = (uint8_t)((payload_len >> 16) & 0xFFu);
    out[1] = (uint8_t)((payload_len >> 8) & 0xFFu);
    out[2] = (uint8_t)(payload_len & 0xFFu);
    out[3] = (uint8_t)PHASE_H2_GOAWAY;
    out[4] = 0u;
    out[5] = 0u; out[6] = 0u; out[7] = 0u; out[8] = 0u;
    uint32_t lsid = last_stream_id & 0x7FFFFFFFu;
    out[9]  = (uint8_t)((lsid >> 24) & 0xFFu);
    out[10] = (uint8_t)((lsid >> 16) & 0xFFu);
    out[11] = (uint8_t)((lsid >> 8) & 0xFFu);
    out[12] = (uint8_t)(lsid & 0xFFu);
    out[13] = (uint8_t)((error_code >> 24) & 0xFFu);
    out[14] = (uint8_t)((error_code >> 16) & 0xFFu);
    out[15] = (uint8_t)((error_code >> 8) & 0xFFu);
    out[16] = (uint8_t)(error_code & 0xFFu);
    if (debug_len > 0u) memcpy(out + 17u, debug_data, debug_len);
    *out_written = total;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_decode_goaway(
    const PhaseH2Frame *frame,
    uint32_t *out_last_stream_id,
    uint32_t *out_error_code,
    const uint8_t **out_debug_data,
    size_t *out_debug_len) {
    if (!frame || !out_last_stream_id || !out_error_code || !out_debug_data || !out_debug_len) {
        return PHASE_NET_ERR_ARGS;
    }
    if (frame->type != (uint8_t)PHASE_H2_GOAWAY || frame->stream_id != 0u ||
        frame->length < 8u || !frame->payload) {
        return PHASE_NET_ERR_PROTO;
    }
    *out_last_stream_id = (((uint32_t)frame->payload[0] & 0x7Fu) << 24) |
                          ((uint32_t)frame->payload[1] << 16) |
                          ((uint32_t)frame->payload[2] << 8) |
                          (uint32_t)frame->payload[3];
    *out_error_code = ((uint32_t)frame->payload[4] << 24) |
                      ((uint32_t)frame->payload[5] << 16) |
                      ((uint32_t)frame->payload[6] << 8) |
                      (uint32_t)frame->payload[7];
    *out_debug_len = (size_t)frame->length - 8u;
    *out_debug_data = (*out_debug_len > 0u) ? (frame->payload + 8u) : NULL;
    return PHASE_NET_OK;
}

void phase_h2_settings_init(PhaseH2Settings *s) {
    if (!s) return;
    s->header_table_size = 4096u;
    s->enable_push = 1u;
    s->max_concurrent_streams = 0xFFFFFFFFu;
    s->initial_window_size = 65535u;
    s->max_frame_size = PHASE_H2_DEFAULT_MAX_FRAME_SIZE;
    s->max_header_list_size = 0xFFFFFFFFu;
    s->pending_ack = 0u;
}

PhaseNetStatus phase_h2_encode_settings_ack(uint8_t *out, size_t out_cap, size_t *out_written) {
    if (!out || !out_written) return PHASE_NET_ERR_ARGS;
    if (out_cap < 9u) return PHASE_NET_ERR_NOMEM;
    out[0] = 0u; out[1] = 0u; out[2] = 0u;
    out[3] = (uint8_t)PHASE_H2_SETTINGS;
    out[4] = (uint8_t)PHASE_H2_FLAG_ACK;
    out[5] = 0u; out[6] = 0u; out[7] = 0u; out[8] = 0u;
    *out_written = 9u;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_apply_settings_frame(
    PhaseH2Settings *s,
    const PhaseH2Frame *frame,
    int *out_need_ack) {
    if (!s || !frame || !out_need_ack) return PHASE_NET_ERR_ARGS;
    if (frame->type != (uint8_t)PHASE_H2_SETTINGS || frame->stream_id != 0u) {
        return PHASE_NET_ERR_PROTO;
    }
    if (frame->flags & PHASE_H2_FLAG_ACK) {
        if (frame->length != 0u || s->pending_ack == 0u) return PHASE_NET_ERR_PROTO;
        s->pending_ack -= 1u;
        *out_need_ack = 0;
        return PHASE_NET_OK;
    }
    if ((frame->length % 6u) != 0u) return PHASE_NET_ERR_PROTO;
    if (frame->length > 0u && !frame->payload) return PHASE_NET_ERR_PROTO;

    /* Atomic pass 1: validate all parameters before mutating state */
    PhaseH2Settings next = *s;
    for (uint32_t off = 0u; off < frame->length; off += 6u) {
        uint16_t id = (uint16_t)(((uint16_t)frame->payload[off] << 8) | (uint16_t)frame->payload[off + 1u]);
        uint32_t val = ((uint32_t)frame->payload[off + 2u] << 24) |
                       ((uint32_t)frame->payload[off + 3u] << 16) |
                       ((uint32_t)frame->payload[off + 4u] << 8) |
                       (uint32_t)frame->payload[off + 5u];
        switch (id) {
            case 0x01u: next.header_table_size = val; break;
            case 0x02u:
                if (val > 1u) return PHASE_NET_ERR_PROTO;
                next.enable_push = val;
                break;
            case 0x03u: next.max_concurrent_streams = val; break;
            case 0x04u:
                if (val > 0x7FFFFFFFu) return PHASE_NET_ERR_PROTO;
                next.initial_window_size = val;
                break;
            case 0x05u:
                if (val < 16384u || val > 16777215u) return PHASE_NET_ERR_PROTO;
                next.max_frame_size = val;
                break;
            case 0x06u: next.max_header_list_size = val; break;
            default: break; /* RFC 9113 s6.5.2: ignore unknown settings */
        }
    }
    *s = next;
    *out_need_ack = 1;
    return PHASE_NET_OK;
}

/* -------- RFC 9000 QUIC Variable-Length Integer Codec -------- */

PhaseNetStatus phase_quic_varint_encode(
    uint64_t value,
    uint8_t *out,
    size_t out_cap,
    size_t *out_written) {
    if (!out || !out_written) return PHASE_NET_ERR_ARGS;
    if (value > PHASE_QUIC_VARINT_MAX) return PHASE_NET_ERR_PROTO;

    if (value <= 63ULL) {
        if (out_cap < 1u) return PHASE_NET_ERR_BOUNDS;
        out[0] = (uint8_t)value;
        *out_written = 1u;
        return PHASE_NET_OK;
    }
    if (value <= 16383ULL) {
        if (out_cap < 2u) return PHASE_NET_ERR_BOUNDS;
        out[0] = (uint8_t)(0x40u | ((value >> 8) & 0x3Fu));
        out[1] = (uint8_t)(value & 0xFFu);
        *out_written = 2u;
        return PHASE_NET_OK;
    }
    if (value <= 1073741823ULL) {
        if (out_cap < 4u) return PHASE_NET_ERR_BOUNDS;
        out[0] = (uint8_t)(0x80u | ((value >> 24) & 0x3Fu));
        out[1] = (uint8_t)((value >> 16) & 0xFFu);
        out[2] = (uint8_t)((value >> 8) & 0xFFu);
        out[3] = (uint8_t)(value & 0xFFu);
        *out_written = 4u;
        return PHASE_NET_OK;
    }
    if (out_cap < 8u) return PHASE_NET_ERR_BOUNDS;
    out[0] = (uint8_t)(0xC0u | ((value >> 56) & 0x3Fu));
    out[1] = (uint8_t)((value >> 48) & 0xFFu);
    out[2] = (uint8_t)((value >> 40) & 0xFFu);
    out[3] = (uint8_t)((value >> 32) & 0xFFu);
    out[4] = (uint8_t)((value >> 24) & 0xFFu);
    out[5] = (uint8_t)((value >> 16) & 0xFFu);
    out[6] = (uint8_t)((value >> 8) & 0xFFu);
    out[7] = (uint8_t)(value & 0xFFu);
    *out_written = 8u;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_quic_varint_decode(
    const uint8_t *in,
    size_t in_len,
    uint64_t *out_value,
    size_t *out_consumed) {
    if (!in || !out_value || !out_consumed) return PHASE_NET_ERR_ARGS;
    if (in_len < 1u) return PHASE_NET_ERR_BOUNDS;

    uint8_t prefix = (uint8_t)(in[0] >> 6);
    size_t need = (size_t)1u << prefix;
    if (in_len < need) return PHASE_NET_ERR_BOUNDS;

    uint64_t v = (uint64_t)(in[0] & 0x3Fu);
    for (size_t i = 1; i < need; ++i) {
        v = (v << 8) | (uint64_t)in[i];
    }
    *out_value = v;
    *out_consumed = need;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_quic_parse_header_view(
    const uint8_t *pkt,
    size_t pkt_len,
    PhaseQuicHeaderView *out_hdr) {
    if (!pkt || !out_hdr) return PHASE_NET_ERR_ARGS;
    if (pkt_len < 1u) return PHASE_NET_ERR_BOUNDS;

    memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->first_byte = pkt[0];
    if ((pkt[0] & 0x40u) == 0) {
        /* RFC 9000 Fixed Bit must be 1 for QUIC v1 packets. */
        return PHASE_NET_ERR_PROTO;
    }

    if ((pkt[0] & 0x80u) == 0) {
        /* Short header */
        out_hdr->is_long_header = 0;
        return PHASE_NET_OK;
    }

    /* Long header: 1 byte flags + 4 bytes version + 1 byte dcid_len + dcid + 1 byte scid_len + scid */
    if (pkt_len < 7u) return PHASE_NET_ERR_BOUNDS;
    uint32_t ver = ((uint32_t)pkt[1] << 24) | ((uint32_t)pkt[2] << 16) |
                   ((uint32_t)pkt[3] << 8) | (uint32_t)pkt[4];
    uint8_t dlen = pkt[5];
    if (dlen > 20u) return PHASE_NET_ERR_PROTO;
    if (6u + (size_t)dlen + 1u > pkt_len) return PHASE_NET_ERR_BOUNDS;
    uint8_t slen = pkt[6u + dlen];
    if (slen > 20u) return PHASE_NET_ERR_PROTO;
    if (7u + (size_t)dlen + (size_t)slen > pkt_len) return PHASE_NET_ERR_BOUNDS;

    out_hdr->is_long_header = 1;
    out_hdr->version = ver;
    out_hdr->dcid_len = dlen;
    out_hdr->dcid = (dlen > 0) ? (pkt + 6u) : NULL;
    out_hdr->scid_len = slen;
    out_hdr->scid = (slen > 0) ? (pkt + 7u + dlen) : NULL;
    return PHASE_NET_OK;
}

uint64_t phase_net_fnv1a64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    if (!data) return h;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* -------- Platform Reactor (macOS kqueue / Linux epoll) -------- */

PhaseNetStatus phase_reactor_init(PhaseReactor *r) {
    if (!r) return PHASE_NET_ERR_ARGS;
    r->backend_fd = -1;
    r->is_kqueue = 0;
#ifdef PHASE_HAVE_KQUEUE
    int kq = kqueue();
    if (kq < 0) return PHASE_NET_ERR_SYS;
    r->backend_fd = kq;
    r->is_kqueue = 1;
    return PHASE_NET_OK;
#elif defined(PHASE_HAVE_EPOLL)
    int ep = epoll_create1(EPOLL_CLOEXEC);
    if (ep < 0) return PHASE_NET_ERR_SYS;
    r->backend_fd = ep;
    r->is_kqueue = 0;
    return PHASE_NET_OK;
#else
    return PHASE_NET_ERR_SYS;
#endif
}

void phase_reactor_close(PhaseReactor *r) {
    if (!r || r->backend_fd < 0) return;
    close(r->backend_fd);
    r->backend_fd = -1;
}

PhaseNetStatus phase_reactor_add(PhaseReactor *r, int fd, uint32_t events, void *user_data) {
    if (!r || r->backend_fd < 0 || fd < 0) return PHASE_NET_ERR_ARGS;
#ifdef PHASE_HAVE_KQUEUE
    struct kevent kev[2];
    int n = 0;
    if (events & PHASE_EV_READ) {
        EV_SET(&kev[n++], (uintptr_t)fd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, user_data);
    }
    if (events & PHASE_EV_WRITE) {
        EV_SET(&kev[n++], (uintptr_t)fd, EVFILT_WRITE, EV_ADD | EV_ENABLE, 0, 0, user_data);
    }
    if (n == 0) return PHASE_NET_ERR_ARGS;
    if (kevent(r->backend_fd, kev, n, NULL, 0, NULL) < 0) return PHASE_NET_ERR_SYS;
    return PHASE_NET_OK;
#elif defined(PHASE_HAVE_EPOLL)
    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    if (events & PHASE_EV_READ) ev.events |= EPOLLIN;
    if (events & PHASE_EV_WRITE) ev.events |= EPOLLOUT;
    ev.data.ptr = user_data;
    if (epoll_ctl(r->backend_fd, EPOLL_CTL_ADD, fd, &ev) < 0) return PHASE_NET_ERR_SYS;
    return PHASE_NET_OK;
#else
    (void)events;
    (void)user_data;
    return PHASE_NET_ERR_SYS;
#endif
}

PhaseNetStatus phase_reactor_del(PhaseReactor *r, int fd, uint32_t events) {
    if (!r || r->backend_fd < 0 || fd < 0) return PHASE_NET_ERR_ARGS;
#ifdef PHASE_HAVE_KQUEUE
    struct kevent kev[2];
    int n = 0;
    if (events & PHASE_EV_READ) {
        EV_SET(&kev[n++], (uintptr_t)fd, EVFILT_READ, EV_DELETE, 0, 0, NULL);
    }
    if (events & PHASE_EV_WRITE) {
        EV_SET(&kev[n++], (uintptr_t)fd, EVFILT_WRITE, EV_DELETE, 0, 0, NULL);
    }
    if (n == 0) return PHASE_NET_ERR_ARGS;
    if (kevent(r->backend_fd, kev, n, NULL, 0, NULL) < 0) return PHASE_NET_ERR_SYS;
    return PHASE_NET_OK;
#elif defined(PHASE_HAVE_EPOLL)
    (void)events;
    if (epoll_ctl(r->backend_fd, EPOLL_CTL_DEL, fd, NULL) < 0) return PHASE_NET_ERR_SYS;
    return PHASE_NET_OK;
#else
    (void)events;
    return PHASE_NET_ERR_SYS;
#endif
}

int phase_reactor_wait(PhaseReactor *r, PhaseReactorEvent *out_events, int max_events, int timeout_ms) {
    if (!r || r->backend_fd < 0 || !out_events || max_events <= 0) return -1;
    if (max_events > 64) max_events = 64;
#ifdef PHASE_HAVE_KQUEUE
    struct kevent kev[64];
    struct timespec ts;
    struct timespec *tsp = NULL;
    if (timeout_ms >= 0) {
        ts.tv_sec = timeout_ms / 1000;
        ts.tv_nsec = (long)(timeout_ms % 1000) * 1000000L;
        tsp = &ts;
    }
    int n = kevent(r->backend_fd, NULL, 0, kev, max_events, tsp);
    if (n < 0) {
        if (errno == EINTR) return 0;
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        out_events[i].fd = (int)kev[i].ident;
        out_events[i].events = 0;
        if (kev[i].filter == EVFILT_READ) out_events[i].events |= PHASE_EV_READ;
        if (kev[i].filter == EVFILT_WRITE) out_events[i].events |= PHASE_EV_WRITE;
        out_events[i].user_data = kev[i].udata;
    }
    return n;
#elif defined(PHASE_HAVE_EPOLL)
    struct epoll_event eev[64];
    int n = epoll_wait(r->backend_fd, eev, max_events, timeout_ms);
    if (n < 0) {
        if (errno == EINTR) return 0;
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        out_events[i].fd = -1;
        out_events[i].events = 0;
        if (eev[i].events & EPOLLIN) out_events[i].events |= PHASE_EV_READ;
        if (eev[i].events & EPOLLOUT) out_events[i].events |= PHASE_EV_WRITE;
        out_events[i].user_data = eev[i].data.ptr;
    }
    return n;
#else
    (void)timeout_ms;
    return -1;
#endif
}

/* -------- Non-Blocking TCP Loopback Helpers -------- */

PhaseNetStatus phase_net_set_nonblocking(int fd) {
    if (fd < 0) return PHASE_NET_ERR_ARGS;
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return PHASE_NET_ERR_SYS;
    if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) return PHASE_NET_ERR_SYS;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_net_tcp_loopback_pair(int *out_listen_fd, int *out_server_fd, int *out_client_fd, uint16_t *out_port) {
    if (!out_listen_fd || !out_server_fd || !out_client_fd || !out_port) return PHASE_NET_ERR_ARGS;
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return PHASE_NET_ERR_SYS;

    int yes = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;

    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(lfd, 8) < 0) {
        close(lfd);
        return PHASE_NET_ERR_SYS;
    }

    socklen_t alen = sizeof(addr);
    if (getsockname(lfd, (struct sockaddr *)&addr, &alen) < 0) {
        close(lfd);
        return PHASE_NET_ERR_SYS;
    }

    int cfd = socket(AF_INET, SOCK_STREAM, 0);
    if (cfd < 0) {
        close(lfd);
        return PHASE_NET_ERR_SYS;
    }
    if (connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(cfd);
        close(lfd);
        return PHASE_NET_ERR_SYS;
    }

    int sfd = accept(lfd, NULL, NULL);
    if (sfd < 0) {
        close(cfd);
        close(lfd);
        return PHASE_NET_ERR_SYS;
    }

    (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    (void)setsockopt(sfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    (void)phase_net_set_nonblocking(cfd);
    (void)phase_net_set_nonblocking(sfd);

    *out_listen_fd = lfd;
    *out_server_fd = sfd;
    *out_client_fd = cfd;
    *out_port = ntohs(addr.sin_port);
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_parse_headers_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2HeadersView *out_view
) {
    if (!out_view || (payload_len > 0u && !payload)) {
        return PHASE_NET_ERR_ARGS;
    }
    if ((stream_id & 0x7FFFFFFFu) == 0u) {
        return PHASE_NET_ERR_PROTO; /* RFC 9113 s6.2: HEADERS stream_id MUST be non-zero */
    }
    size_t off = 0u;
    size_t pad_len = 0u;
    if (flags & PHASE_H2_FLAG_PADDED) {
        if (payload_len < 1u) return PHASE_NET_ERR_PROTO;
        pad_len = (size_t)payload[0];
        off = 1u;
    }
    int exclusive = 0;
    uint32_t stream_dep = 0u;
    uint8_t weight = 0u;
    if (flags & PHASE_H2_FLAG_PRIORITY) {
        if (payload_len - off < 5u) return PHASE_NET_ERR_PROTO;
        uint32_t raw_dep = ((uint32_t)payload[off] << 24) |
                           ((uint32_t)payload[off + 1u] << 16) |
                           ((uint32_t)payload[off + 2u] << 8) |
                           (uint32_t)payload[off + 3u];
        exclusive = (raw_dep & 0x80000000u) ? 1 : 0;
        stream_dep = raw_dep & 0x7FFFFFFFu;
        weight = payload[off + 4u];
        off += 5u;
    }
    if (pad_len > payload_len - off) {
        return PHASE_NET_ERR_PROTO; /* RFC 9113 s6.2: pad >= remaining payload */
    }
    out_view->stream_id = stream_id & 0x7FFFFFFFu;
    out_view->flags = flags;
    out_view->exclusive = exclusive;
    out_view->stream_dep = stream_dep;
    out_view->weight = weight;
    out_view->header_block = (payload_len - off - pad_len > 0u) ? (payload + off) : NULL;
    out_view->header_block_len = payload_len - off - pad_len;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_parse_data_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2DataView *out_view
) {
    if (!out_view || (!payload && payload_len > 0u)) return PHASE_NET_ERR_ARGS;
    if (stream_id == 0u) return PHASE_NET_ERR_PROTO;
    uint8_t pad_len = 0u;
    size_t offset = 0u;
    if (flags & PHASE_H2_FLAG_PADDED) {
        if (payload_len < 1u) return PHASE_NET_ERR_PROTO;
        pad_len = payload[0];
        offset = 1u;
        if ((size_t)pad_len >= payload_len) return PHASE_NET_ERR_PROTO;
    }
    out_view->stream_id = stream_id;
    out_view->end_stream = (flags & PHASE_H2_FLAG_END_STREAM) ? 1 : 0;
    out_view->pad_len = pad_len;
    out_view->data = (payload && payload_len > offset + (size_t)pad_len) ? (payload + offset) : payload;
    out_view->data_len = payload_len - offset - (size_t)pad_len;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_parse_priority_payload(
    uint32_t stream_id,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2PriorityView *out_view
) {
    if (!out_view || !payload) return PHASE_NET_ERR_ARGS;
    if (stream_id == 0u || payload_len != 5u) return PHASE_NET_ERR_PROTO;
    uint32_t raw_dep = ((uint32_t)payload[0] << 24) |
                       ((uint32_t)payload[1] << 16) |
                       ((uint32_t)payload[2] << 8)  |
                       ((uint32_t)payload[3]);
    out_view->stream_id = stream_id;
    out_view->exclusive = (raw_dep & 0x80000000u) ? 1 : 0;
    out_view->stream_dep = raw_dep & 0x7FFFFFFFu;
    out_view->weight = payload[4];
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_parse_push_promise_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2PushPromiseView *out_view
) {
    if (!out_view || (stream_id & PHASE_H2_STREAM_ID_MASK) == 0u) return PHASE_NET_ERR_PROTO;
    if (!payload && payload_len > 0u) return PHASE_NET_ERR_ARGS;
    size_t off = 0u;
    size_t pad = 0u;
    if ((flags & PHASE_H2_FLAG_PADDED) != 0u) {
        if (payload_len < 1u) return PHASE_NET_ERR_PROTO;
        pad = (size_t)payload[0];
        off = 1u;
    }
    if (off + 4u > payload_len) return PHASE_NET_ERR_PROTO;
    uint32_t promised = (((uint32_t)payload[off]     << 24) |
                         ((uint32_t)payload[off + 1] << 16) |
                         ((uint32_t)payload[off + 2] <<  8) |
                         ((uint32_t)payload[off + 3])) & PHASE_H2_STREAM_ID_MASK;
    off += 4u;
    if (promised == 0u) return PHASE_NET_ERR_PROTO;
    if (off + pad > payload_len) return PHASE_NET_ERR_PROTO;
    out_view->stream_id = stream_id & PHASE_H2_STREAM_ID_MASK;
    out_view->promised_stream_id = promised;
    out_view->end_headers = ((flags & PHASE_H2_FLAG_END_HEADERS) != 0u) ? 1 : 0;
    out_view->pad_len = (uint8_t)pad;
    out_view->header_block = payload + off;
    out_view->header_block_len = payload_len - off - pad;
    return PHASE_NET_OK;
}

/* RFC 9113 s6.10 zero-copy CONTINUATION frame payload parser. */
PhaseNetStatus phase_h2_parse_continuation_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2ContinuationView *out_view
) {
    if (!out_view || (payload_len > 0u && !payload)) {
        return PHASE_NET_ERR_ARGS;
    }
    uint32_t sid = stream_id & PHASE_H2_STREAM_ID_MASK;
    if (sid == 0u) {
        return PHASE_NET_ERR_PROTO;
    }
    out_view->stream_id = sid;
    out_view->end_headers = (flags & PHASE_H2_FLAG_END_HEADERS) ? 1 : 0;
    out_view->header_fragment = payload_len > 0u ? payload : NULL;
    out_view->header_fragment_len = payload_len;
    return PHASE_NET_OK;
}

PhaseNetStatus phase_h2_validate_connection_preface(const uint8_t *buf, size_t buf_len) {
    static const uint8_t k_preface[PHASE_H2_PREFACE_LEN] = {
        'P','R','I',' ','*',' ','H','T','T','P','/','2','.','0','\r','\n','\r','\n','S','M','\r','\n','\r','\n'
    };
    if (!buf) return PHASE_NET_ERR_ARGS;
    if (buf_len < PHASE_H2_PREFACE_LEN) return PHASE_NET_ERR_BOUNDS;
    uint8_t diff = 0u;
    for (size_t i = 0u; i < PHASE_H2_PREFACE_LEN; ++i) {
        diff |= (uint8_t)(buf[i] ^ k_preface[i]);
    }
    return (diff == 0u) ? PHASE_NET_OK : PHASE_NET_ERR_PROTO;
}
