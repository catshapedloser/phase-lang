#ifndef PHASE_NET_IO_H
#define PHASE_NET_IO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Error codes for zero-copy networking and async IO. */
typedef enum {
    PHASE_NET_OK = 0,
    PHASE_NET_ERR_ARGS = -1,
    PHASE_NET_ERR_NOMEM = -2,
    PHASE_NET_ERR_BOUNDS = -3,
    PHASE_NET_ERR_PROTO = -4,
    PHASE_NET_ERR_WOULDBLOCK = -5,
    PHASE_NET_ERR_BACKPRESSURE = -6,
    PHASE_NET_ERR_SYS = -7,
    PHASE_NET_ERR_CLOSED = -8,
    PHASE_NET_ERR_STATE = -9
} PhaseNetStatus;

/* Zero-copy fixed-slot buffer pool (no malloc in hot path). */
#define PHASE_NET_POOL_SLOTS 256u
#define PHASE_NET_SLOT_BYTES 4096u

typedef struct {
    uint8_t storage[PHASE_NET_POOL_SLOTS][PHASE_NET_SLOT_BYTES];
    uint8_t in_use[PHASE_NET_POOL_SLOTS];
    uint32_t free_stack[PHASE_NET_POOL_SLOTS];
    uint32_t free_top;
    uint32_t alloc_count;
    uint32_t release_count;
} PhaseNetBufPool;

typedef struct {
    uint32_t slot_id;
    uint32_t len;
    uint8_t *ptr;
} PhaseNetSlice;

void phase_net_pool_init(PhaseNetBufPool *pool);
PhaseNetStatus phase_net_pool_acquire(PhaseNetBufPool *pool, PhaseNetSlice *out_slice);
PhaseNetStatus phase_net_pool_release(PhaseNetBufPool *pool, PhaseNetSlice *slice);
uint32_t phase_net_pool_available(const PhaseNetBufPool *pool);

/* Backpressured credit/window async stream tracker (RFC 9113 flow-control style). */
typedef struct {
    uint32_t send_window;
    uint32_t recv_window;
    uint32_t initial_window;
    uint64_t bytes_sent;
    uint64_t bytes_recvd;
    uint32_t backpressure_stalls;
} PhaseAsyncStreamWindow;

void phase_stream_window_init(PhaseAsyncStreamWindow *w, uint32_t initial_window);
PhaseNetStatus phase_stream_window_consume_send(PhaseAsyncStreamWindow *w, uint32_t nbytes);
PhaseNetStatus phase_stream_window_credit_send(PhaseAsyncStreamWindow *w, uint32_t delta);
PhaseNetStatus phase_stream_window_consume_recv(PhaseAsyncStreamWindow *w, uint32_t nbytes);
PhaseNetStatus phase_stream_window_credit_recv(PhaseAsyncStreamWindow *w, uint32_t delta);

/* RFC 9113 HTTP/2 9-byte frame codec (zero-copy payload view). */
#define PHASE_H2_HEADER_LEN 9u
#define PHASE_H2_DEFAULT_MAX_FRAME_SIZE 16384u
#define PHASE_H2_HARD_MAX_FRAME_SIZE 16777215u
#define PHASE_H2_STREAM_ID_MASK 0x7FFFFFFFu

typedef enum {
    PHASE_H2_DATA = 0x0,
    PHASE_H2_HEADERS = 0x1,
    PHASE_H2_PRIORITY = 0x2,
    PHASE_H2_RST_STREAM = 0x3,
    PHASE_H2_SETTINGS = 0x4,
    PHASE_H2_PUSH_PROMISE = 0x5,
    PHASE_H2_PING = 0x6,
    PHASE_H2_GOAWAY = 0x7,
    PHASE_H2_WINDOW_UPDATE = 0x8,
    PHASE_H2_CONTINUATION = 0x9
} PhaseH2FrameType;

typedef enum {
    PHASE_H2_STREAM_IDLE = 0,
    PHASE_H2_STREAM_OPEN = 1,
    PHASE_H2_STREAM_HALF_CLOSED_LOCAL = 2,
    PHASE_H2_STREAM_HALF_CLOSED_REMOTE = 3,
    PHASE_H2_STREAM_CLOSED = 4
} PhaseH2StreamState;

typedef struct {
    uint32_t length;       /* 24-bit unsigned payload length */
    uint8_t type;          /* PhaseH2FrameType */
    uint8_t flags;         /* Frame-type specific flags */
    uint32_t stream_id;    /* 31-bit stream identifier */
    const uint8_t *payload;/* Zero-copy view into input buffer */
} PhaseH2Frame;

#define PHASE_H2_FLAG_END_STREAM 0x01u
#define PHASE_H2_FLAG_ACK 0x01u
#define PHASE_H2_FLAG_END_HEADERS 0x04u

PhaseNetStatus phase_h2_encode_frame(
    uint8_t *out,
    size_t out_cap,
    uint8_t type,
    uint8_t flags,
    uint32_t stream_id,
    const uint8_t *payload,
    uint32_t payload_len,
    uint32_t max_frame_size,
    size_t *out_written);

PhaseNetStatus phase_h2_decode_frame(
    const uint8_t *in,
    size_t in_len,
    uint32_t max_frame_size,
    PhaseH2Frame *out_frame,
    size_t *out_consumed);

PhaseNetStatus phase_h2_stream_step(
    PhaseH2StreamState *state,
    uint8_t frame_type,
    uint8_t flags,
    int is_outbound);

/* RFC 9113 Section 6.9 WINDOW_UPDATE frame helpers (increment in [1, 0x7FFFFFFF]). */
PhaseNetStatus phase_h2_encode_window_update(
    uint8_t *out,
    size_t out_cap,
    uint32_t stream_id,
    uint32_t increment,
    size_t *out_written);

PhaseNetStatus phase_h2_decode_window_update(
    const PhaseH2Frame *frame,
    uint32_t *out_increment);

/* RFC 9113 Section 6.4 RST_STREAM & Section 6.7 PING helpers. */
PhaseNetStatus phase_h2_encode_rst_stream(
    uint8_t *out,
    size_t out_cap,
    uint32_t stream_id,
    uint32_t error_code,
    size_t *out_written);

PhaseNetStatus phase_h2_decode_rst_stream(
    const PhaseH2Frame *frame,
    uint32_t *out_error_code);

PhaseNetStatus phase_h2_encode_ping(
    uint8_t *out,
    size_t out_cap,
    int is_ack,
    const uint8_t opaque[8],
    size_t *out_written);

PhaseNetStatus phase_h2_decode_ping(
    const PhaseH2Frame *frame,
    int *out_is_ack,
    uint8_t out_opaque[8]);

/* RFC 9113 Section 6.8 GOAWAY helper (zero-copy debug view on decode). */
PhaseNetStatus phase_h2_encode_goaway(
    uint8_t *out,
    size_t out_cap,
    uint32_t last_stream_id,
    uint32_t error_code,
    const uint8_t *debug_data,
    size_t debug_len,
    size_t *out_written);

PhaseNetStatus phase_h2_decode_goaway(
    const PhaseH2Frame *frame,
    uint32_t *out_last_stream_id,
    uint32_t *out_error_code,
    const uint8_t **out_debug_data,
    size_t *out_debug_len);

/* RFC 9113 Section 6.5 SETTINGS validation & ACK state tracker. */
typedef struct {
    uint32_t header_table_size;
    uint32_t enable_push;
    uint32_t max_concurrent_streams;
    uint32_t initial_window_size;
    uint32_t max_frame_size;
    uint32_t max_header_list_size;
    uint32_t pending_ack;
} PhaseH2Settings;

void phase_h2_settings_init(PhaseH2Settings *s);
PhaseNetStatus phase_h2_encode_settings_ack(uint8_t *out, size_t out_cap, size_t *out_written);
PhaseNetStatus phase_h2_apply_settings_frame(
    PhaseH2Settings *s,
    const PhaseH2Frame *frame,
    int *out_need_ack);

/* RFC 9000 QUIC variable-length integer codec (1, 2, 4, or 8 bytes). */
#define PHASE_QUIC_VARINT_MAX 4611686018427387903ULL /* (1ULL << 62) - 1 */

PhaseNetStatus phase_quic_varint_encode(
    uint64_t value,
    uint8_t *out,
    size_t out_cap,
    size_t *out_written);

PhaseNetStatus phase_quic_varint_decode(
    const uint8_t *in,
    size_t in_len,
    uint64_t *out_value,
    size_t *out_consumed);

/* RFC 9000 QUIC packet header classifier (zero-copy view). */
typedef struct {
    int is_long_header;
    uint32_t version;      /* valid when is_long_header == 1 */
    uint8_t dcid_len;      /* valid when is_long_header == 1 */
    const uint8_t *dcid;   /* zero-copy pointer into packet */
    uint8_t scid_len;      /* valid when is_long_header == 1 */
    const uint8_t *scid;   /* zero-copy pointer into packet */
    uint8_t first_byte;
} PhaseQuicHeaderView;

PhaseNetStatus phase_quic_parse_header_view(
    const uint8_t *pkt,
    size_t pkt_len,
    PhaseQuicHeaderView *out_hdr);

/* Deterministic FNV-1a 64-bit checksum for framing & loopback parity. */
uint64_t phase_net_fnv1a64(const uint8_t *data, size_t len);

/* Platform reactor (macOS kqueue live; Linux epoll/poll portable fallback). */
#define PHASE_EV_READ 0x01u
#define PHASE_EV_WRITE 0x02u

typedef struct {
    int fd;
    uint32_t events;
    void *user_data;
} PhaseReactorEvent;

typedef struct {
    int backend_fd;
    int is_kqueue;
} PhaseReactor;

PhaseNetStatus phase_reactor_init(PhaseReactor *r);
void phase_reactor_close(PhaseReactor *r);
PhaseNetStatus phase_reactor_add(PhaseReactor *r, int fd, uint32_t events, void *user_data);
PhaseNetStatus phase_reactor_del(PhaseReactor *r, int fd, uint32_t events);
int phase_reactor_wait(PhaseReactor *r, PhaseReactorEvent *out_events, int max_events, int timeout_ms);

/* Non-blocking socket helper & loopback TCP pair helper for testing. */
PhaseNetStatus phase_net_set_nonblocking(int fd);
PhaseNetStatus phase_net_tcp_loopback_pair(int *out_listen_fd, int *out_server_fd, int *out_client_fd, uint16_t *out_port);


/* RFC 9113 s6.2 zero-copy HEADERS frame view (supports PADDED + PRIORITY flags). */
#define PHASE_H2_FLAG_END_STREAM  0x01u
#define PHASE_H2_FLAG_END_HEADERS 0x04u
#define PHASE_H2_FLAG_PADDED      0x08u
#define PHASE_H2_FLAG_PRIORITY    0x20u

typedef struct {
    uint32_t stream_id;
    uint8_t  flags;
    int      exclusive;
    uint32_t stream_dep;
    uint8_t  weight;
    const uint8_t *header_block;
    size_t   header_block_len;
} PhaseH2HeadersView;

PhaseNetStatus phase_h2_parse_headers_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2HeadersView *out_view
);


/* RFC 9113 s6.1 zero-copy DATA frame payload parser (supports PADDED flag). */
typedef struct {
    uint32_t       stream_id;
    int            end_stream;
    uint8_t        pad_len;
    const uint8_t *data;
    size_t         data_len;
} PhaseH2DataView;

PhaseNetStatus phase_h2_parse_data_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2DataView *out_view
);

/* RFC 9113 s6.3 PRIORITY frame payload parser (exact 5-byte payload, stream_id != 0). */
typedef struct {
    uint32_t stream_id;
    int      exclusive;
    uint32_t stream_dep;
    uint8_t  weight; /* Raw wire byte; RFC weight is weight + 1 (1..256). */
} PhaseH2PriorityView;

PhaseNetStatus phase_h2_parse_priority_payload(
    uint32_t stream_id,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2PriorityView *out_view
);


/* RFC 9113 s6.6 zero-copy PUSH_PROMISE frame payload parser (supports PADDED flag). */
typedef struct {
    uint32_t       stream_id;
    uint32_t       promised_stream_id; /* 31-bit masked promised stream ID (must be != 0) */
    int            end_headers;
    uint8_t        pad_len;
    const uint8_t *header_block;
    size_t         header_block_len;
} PhaseH2PushPromiseView;

PhaseNetStatus phase_h2_parse_push_promise_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2PushPromiseView *out_view
);


/* RFC 9113 s6.10 zero-copy CONTINUATION frame payload parser (completes 10/10 H2 frame types). */
typedef struct {
    uint32_t       stream_id;       /* Must be != 0 */
    int            end_headers;     /* PHASE_H2_FLAG_END_HEADERS set */
    const uint8_t *header_fragment; /* Zero-copy pointer into payload */
    size_t         header_fragment_len;
} PhaseH2ContinuationView;

PhaseNetStatus phase_h2_parse_continuation_payload(
    uint32_t stream_id,
    uint8_t flags,
    const uint8_t *payload,
    size_t payload_len,
    PhaseH2ContinuationView *out_view
);


/* RFC 9113 s3.4 HTTP/2 client connection preface ("PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n", 24 bytes). */
#define PHASE_H2_PREFACE_LEN 24u

PhaseNetStatus phase_h2_validate_connection_preface(const uint8_t *buf, size_t buf_len);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_NET_IO_H */
