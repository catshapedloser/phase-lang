#include "phase_net_io.h"

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void test_pool(void) {
    PhaseNetBufPool pool;
    phase_net_pool_init(&pool);
    assert(phase_net_pool_available(&pool) == PHASE_NET_POOL_SLOTS);

    PhaseNetSlice slices[PHASE_NET_POOL_SLOTS];
    for (uint32_t i = 0; i < PHASE_NET_POOL_SLOTS; ++i) {
        assert(phase_net_pool_acquire(&pool, &slices[i]) == PHASE_NET_OK);
        assert(slices[i].ptr != NULL);
        slices[i].ptr[0] = (uint8_t)(i & 0xFFu);
    }
    assert(phase_net_pool_available(&pool) == 0);

    PhaseNetSlice extra;
    assert(phase_net_pool_acquire(&pool, &extra) == PHASE_NET_ERR_NOMEM);

    PhaseNetSlice dup = slices[0];
    assert(phase_net_pool_release(&pool, &slices[0]) == PHASE_NET_OK);
    assert(phase_net_pool_release(&pool, &dup) == PHASE_NET_ERR_STATE);

    for (uint32_t i = 1; i < PHASE_NET_POOL_SLOTS; ++i) {
        assert(phase_net_pool_release(&pool, &slices[i]) == PHASE_NET_OK);
    }
    assert(phase_net_pool_available(&pool) == PHASE_NET_POOL_SLOTS);
    printf("TEST pool: PASS (slots=%u, double-release caught)\n", PHASE_NET_POOL_SLOTS);
}

static void test_backpressure_window(void) {
    PhaseAsyncStreamWindow w;
    phase_stream_window_init(&w, 65535u);
    assert(phase_stream_window_consume_send(&w, 60000u) == PHASE_NET_OK);
    assert(w.send_window == 5535u);
    assert(phase_stream_window_consume_send(&w, 6000u) == PHASE_NET_ERR_BACKPRESSURE);
    assert(w.backpressure_stalls == 1u);
    assert(phase_stream_window_credit_send(&w, 10000u) == PHASE_NET_OK);
    assert(phase_stream_window_consume_send(&w, 6000u) == PHASE_NET_OK);
    assert(phase_stream_window_credit_send(&w, 0x7FFFFFFFu) == PHASE_NET_ERR_PROTO);

    assert(phase_stream_window_consume_recv(&w, 65535u) == PHASE_NET_OK);
    assert(phase_stream_window_consume_recv(&w, 1u) == PHASE_NET_ERR_BACKPRESSURE);
    assert(phase_stream_window_credit_recv(&w, 1024u) == PHASE_NET_OK);
    assert(phase_stream_window_consume_recv(&w, 1024u) == PHASE_NET_OK);
    printf("TEST backpressure_window: PASS (stalls=%u, sent=%llu, recvd=%llu)\n",
           w.backpressure_stalls,
           (unsigned long long)w.bytes_sent,
           (unsigned long long)w.bytes_recvd);
}

static void test_h2_codec_and_fsm(void) {
    uint8_t buf[256];
    const uint8_t payload[] = "hello-phase-http2-zero-copy";
    size_t written = 0;

    assert(phase_h2_encode_frame(buf, sizeof(buf), PHASE_H2_DATA, PHASE_H2_FLAG_END_STREAM,
                                 3u, payload, (uint32_t)sizeof(payload) - 1u, 16384u, &written) == PHASE_NET_OK);
    assert(written == PHASE_H2_HEADER_LEN + sizeof(payload) - 1u);

    PhaseH2Frame f;
    size_t consumed = 0;
    assert(phase_h2_decode_frame(buf, written, 16384u, &f, &consumed) == PHASE_NET_OK);
    assert(consumed == written);
    assert(f.type == PHASE_H2_DATA);
    assert(f.stream_id == 3u);
    assert(f.flags == PHASE_H2_FLAG_END_STREAM);
    assert(f.length == sizeof(payload) - 1u);
    assert(memcmp(f.payload, payload, f.length) == 0);
    assert(f.payload == buf + PHASE_H2_HEADER_LEN); /* zero-copy view check */

    /* RFC 9113 invalid cases */
    assert(phase_h2_encode_frame(buf, sizeof(buf), PHASE_H2_DATA, 0, 0u, payload, 4u, 16384u, &written) == PHASE_NET_ERR_PROTO);
    assert(phase_h2_encode_frame(buf, sizeof(buf), PHASE_H2_SETTINGS, 0, 1u, NULL, 0u, 16384u, &written) == PHASE_NET_ERR_PROTO);
    assert(phase_h2_encode_frame(buf, sizeof(buf), PHASE_H2_PING, 0, 0u, payload, 7u, 16384u, &written) == PHASE_NET_ERR_PROTO);
    assert(phase_h2_encode_frame(buf, sizeof(buf), PHASE_H2_PING, 0, 0u, payload, 8u, 16384u, &written) == PHASE_NET_OK);
    assert(phase_h2_decode_frame(buf, 5u, 16384u, &f, &consumed) == PHASE_NET_ERR_BOUNDS);

    /* Stream FSM lifecycle */
    PhaseH2StreamState st = PHASE_H2_STREAM_IDLE;
    assert(phase_h2_stream_step(&st, PHASE_H2_DATA, 0, 1) == PHASE_NET_ERR_STATE);
    assert(phase_h2_stream_step(&st, PHASE_H2_HEADERS, PHASE_H2_FLAG_END_HEADERS, 1) == PHASE_NET_OK);
    assert(st == PHASE_H2_STREAM_OPEN);
    assert(phase_h2_stream_step(&st, PHASE_H2_DATA, PHASE_H2_FLAG_END_STREAM, 1) == PHASE_NET_OK);
    assert(st == PHASE_H2_STREAM_HALF_CLOSED_LOCAL);
    assert(phase_h2_stream_step(&st, PHASE_H2_DATA, 0, 1) == PHASE_NET_ERR_STATE);
    assert(phase_h2_stream_step(&st, PHASE_H2_DATA, PHASE_H2_FLAG_END_STREAM, 0) == PHASE_NET_OK);
    assert(st == PHASE_H2_STREAM_CLOSED);

    printf("TEST h2_codec_and_fsm: PASS (zero-copy view verified)\n");
}

static void test_quic_varint_and_header(void) {
    const uint64_t cases[] = {
        0ULL, 1ULL, 63ULL, 64ULL, 16383ULL, 16384ULL,
        1073741823ULL, 1073741824ULL, PHASE_QUIC_VARINT_MAX
    };
    const size_t expected_len[] = {1, 1, 1, 2, 2, 4, 4, 8, 8};

    uint8_t buf[16];
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        size_t w = 0, c = 0;
        uint64_t out = 0;
        assert(phase_quic_varint_encode(cases[i], buf, sizeof(buf), &w) == PHASE_NET_OK);
        assert(w == expected_len[i]);
        assert(phase_quic_varint_decode(buf, w, &out, &c) == PHASE_NET_OK);
        assert(c == w && out == cases[i]);
        if (w > 1) {
            assert(phase_quic_varint_decode(buf, w - 1, &out, &c) == PHASE_NET_ERR_BOUNDS);
        }
    }
    size_t w = 0;
    assert(phase_quic_varint_encode(PHASE_QUIC_VARINT_MAX + 1ULL, buf, sizeof(buf), &w) == PHASE_NET_ERR_PROTO);

    /* QUIC v1 Long Header */
    const uint8_t pkt_long[] = {
        0xC0, 0x00, 0x00, 0x00, 0x01,
        4, 0xAA, 0xBB, 0xCC, 0xDD,
        2, 0x11, 0x22
    };
    PhaseQuicHeaderView hv;
    assert(phase_quic_parse_header_view(pkt_long, sizeof(pkt_long), &hv) == PHASE_NET_OK);
    assert(hv.is_long_header == 1 && hv.version == 1u);
    assert(hv.dcid_len == 4 && hv.dcid[0] == 0xAA);
    assert(hv.scid_len == 2 && hv.scid[1] == 0x22);

    /* QUIC v1 Short Header */
    const uint8_t pkt_short[] = {0x40, 0x01, 0x02};
    assert(phase_quic_parse_header_view(pkt_short, sizeof(pkt_short), &hv) == PHASE_NET_OK);
    assert(hv.is_long_header == 0);

    /* Invalid fixed bit */
    const uint8_t pkt_bad[] = {0x00, 0x01};
    assert(phase_quic_parse_header_view(pkt_bad, sizeof(pkt_bad), &hv) == PHASE_NET_ERR_PROTO);

    printf("TEST quic_varint_and_header: PASS (9/9 boundary round-trips)\n");
}

static void test_fuzz_malformed(void) {
    uint64_t rng = 0xDEADBEEFCAFE1234ULL;
    uint32_t h2_accepted = 0;
    uint32_t quic_accepted = 0;
    uint8_t buf[64];

    for (uint32_t i = 0; i < 10000u; ++i) {
        size_t len = (size_t)(xorshift64(&rng) % sizeof(buf));
        for (size_t j = 0; j < len; ++j) {
            buf[j] = (uint8_t)(xorshift64(&rng) & 0xFFu);
        }
        PhaseH2Frame f;
        size_t consumed = 0;
        if (phase_h2_decode_frame(buf, len, 16384u, &f, &consumed) == PHASE_NET_OK) {
            assert(consumed <= len);
            h2_accepted++;
        }
        PhaseQuicHeaderView hv;
        if (phase_quic_parse_header_view(buf, len, &hv) == PHASE_NET_OK) {
            quic_accepted++;
        }
    }
    printf("TEST fuzz_malformed: PASS (10000 random bufs, h2_ok=%u, quic_ok=%u, 0 crashes)\n",
           h2_accepted, quic_accepted);
}

static int send_all_nb(PhaseReactor *r, int fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n > 0) {
            sent += (size_t)n;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            PhaseReactorEvent ev[4];
            if (phase_reactor_wait(r, ev, 4, 1000) < 0) return -1;
        } else {
            return -1;
        }
    }
    {
        /* RFC 9113 s3.4 constant-time 24-byte connection preface validator + guards */
        const uint8_t good[29] = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\nDATA";
        uint8_t bad[24];
        memcpy(bad, good, 24u);
        bad[23] ^= 0x01u;
        assert(phase_h2_validate_connection_preface(good, 24u) == PHASE_NET_OK);
        assert(phase_h2_validate_connection_preface(good, 28u) == PHASE_NET_OK);
        assert(phase_h2_validate_connection_preface(good, 23u) == PHASE_NET_ERR_BOUNDS);
        assert(phase_h2_validate_connection_preface(good, 0u) == PHASE_NET_ERR_BOUNDS);
        assert(phase_h2_validate_connection_preface(bad, 24u) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_validate_connection_preface(NULL, 24u) == PHASE_NET_ERR_ARGS);
        printf("[PASS] h2_connection_preface (RFC 9113 s3.4): valid/trailing/short/bad/NULL=6/6 OK\n");
    }
    return 0;
}

static int recv_all_nb(PhaseReactor *r, int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n > 0) {
            got += (size_t)n;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            PhaseReactorEvent ev[4];
            if (phase_reactor_wait(r, ev, 4, 1000) < 0) return -1;
        } else {
            return -1;
        }
    }
    return 0;
}

static void test_kqueue_loopback_h2_echo(void) {
    const uint32_t N = 20000u;
    const uint32_t PAYLOAD_LEN = 64u;
    const size_t FRAME_LEN = PHASE_H2_HEADER_LEN + PAYLOAD_LEN;

    int lfd = -1, sfd = -1, cfd = -1;
    uint16_t port = 0;
    assert(phase_net_tcp_loopback_pair(&lfd, &sfd, &cfd, &port) == PHASE_NET_OK);

    PhaseReactor r;
    assert(phase_reactor_init(&r) == PHASE_NET_OK);
    assert(phase_reactor_add(&r, sfd, PHASE_EV_READ, &sfd) == PHASE_NET_OK);
    assert(phase_reactor_add(&r, cfd, PHASE_EV_READ, &cfd) == PHASE_NET_OK);

    PhaseNetBufPool pool;
    phase_net_pool_init(&pool);
    PhaseNetSlice tx_slice, rx_slice;
    assert(phase_net_pool_acquire(&pool, &tx_slice) == PHASE_NET_OK);
    assert(phase_net_pool_acquire(&pool, &rx_slice) == PHASE_NET_OK);

    double *lat_us = (double *)malloc((size_t)N * sizeof(double));
    assert(lat_us != NULL);

    uint8_t payload[64];
    uint64_t expected_chk = 14695981039346656037ULL;
    uint64_t actual_chk = 14695981039346656037ULL;

    double t_start = now_us();
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t k = 0; k < PAYLOAD_LEN; ++k) {
            payload[k] = (uint8_t)((i * 31u + k * 17u + 7u) & 0xFFu);
        }
        uint64_t ph = phase_net_fnv1a64(payload, PAYLOAD_LEN);
        expected_chk ^= ph;
        expected_chk *= 1099511628211ULL;

        size_t written = 0;
        assert(phase_h2_encode_frame(tx_slice.ptr, tx_slice.len, PHASE_H2_DATA, 0,
                                     1u, payload, PAYLOAD_LEN, 16384u, &written) == PHASE_NET_OK);
        assert(written == FRAME_LEN);

        double rt0 = now_us();
        assert(send_all_nb(&r, cfd, tx_slice.ptr, FRAME_LEN) == 0);
        assert(recv_all_nb(&r, sfd, rx_slice.ptr, FRAME_LEN) == 0);

        PhaseH2Frame srv_f;
        size_t consumed = 0;
        assert(phase_h2_decode_frame(rx_slice.ptr, FRAME_LEN, 16384u, &srv_f, &consumed) == PHASE_NET_OK);
        assert(consumed == FRAME_LEN && srv_f.type == PHASE_H2_DATA && srv_f.length == PAYLOAD_LEN);

        /* Echo back from server to client */
        assert(send_all_nb(&r, sfd, rx_slice.ptr, FRAME_LEN) == 0);
        assert(recv_all_nb(&r, cfd, rx_slice.ptr, FRAME_LEN) == 0);

        PhaseH2Frame cli_f;
        assert(phase_h2_decode_frame(rx_slice.ptr, FRAME_LEN, 16384u, &cli_f, &consumed) == PHASE_NET_OK);
        assert(consumed == FRAME_LEN && cli_f.length == PAYLOAD_LEN);
        lat_us[i] = now_us() - rt0;

        uint64_t rh = phase_net_fnv1a64(cli_f.payload, cli_f.length);
        actual_chk ^= rh;
        actual_chk *= 1099511628211ULL;
    }
    double total_ms = (now_us() - t_start) / 1000.0;
    assert(expected_chk == actual_chk);

    qsort(lat_us, N, sizeof(double), cmp_double);
    double p50 = lat_us[N / 2];
    double p95 = lat_us[(size_t)((double)N * 0.95)];
    double p99 = lat_us[(size_t)((double)N * 0.99)];
    double fps = (double)N / (total_ms / 1000.0);

    printf("TEST kqueue_loopback_h2_echo: PASS (port=%u, backend=%s, frames=%u, total=%.3f ms, %.0f rtt/s, p50=%.2f us, p95=%.2f us, p99=%.2f us, chk=0x%016llx)\n",
           port, r.is_kqueue ? "kqueue" : "epoll", N, total_ms, fps, p50, p95, p99,
           (unsigned long long)actual_chk);

    free(lat_us);
    assert(phase_net_pool_release(&pool, &tx_slice) == PHASE_NET_OK);
    assert(phase_net_pool_release(&pool, &rx_slice) == PHASE_NET_OK);
    phase_reactor_close(&r);
    close(cfd);
    close(sfd);
    close(lfd);
}

int main(void) {
    test_pool();
    test_backpressure_window();
    test_h2_codec_and_fsm();
    test_quic_varint_and_header();
    test_fuzz_malformed();
    test_kqueue_loopback_h2_echo();
    {
        uint8_t wu_buf[32];
        size_t wu_w = 0u, wu_c = 0u;
        assert(phase_h2_encode_window_update(wu_buf, sizeof(wu_buf), 3u, 0u, &wu_w) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_encode_window_update(wu_buf, sizeof(wu_buf), 3u, 0x80000001u, &wu_w) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_encode_window_update(wu_buf, sizeof(wu_buf), 3u, 65535u, &wu_w) == PHASE_NET_OK);
        assert(wu_w == 13u);
        PhaseH2Frame wu_fr;
        uint32_t wu_inc = 0u;
        assert(phase_h2_decode_frame(wu_buf, wu_w, PHASE_H2_DEFAULT_MAX_FRAME_SIZE, &wu_fr, &wu_c) == PHASE_NET_OK);
        assert(phase_h2_decode_window_update(&wu_fr, &wu_inc) == PHASE_NET_OK && wu_inc == 65535u);
        wu_buf[9] = 0u; wu_buf[10] = 0u; wu_buf[11] = 0u; wu_buf[12] = 0u;
        assert(phase_h2_decode_window_update(&wu_fr, &wu_inc) == PHASE_NET_ERR_PROTO);
        printf("TEST h2_window_update: PASS (RFC 9113 s6.9 zero/high-bit/round-trip verified)\n");
    }
    {
        uint8_t buf[32];
        size_t written = 0u, consumed = 0u;
        PhaseH2Frame fr;
        /* RST_STREAM stream_id=0 rejected */
        assert(phase_h2_encode_rst_stream(buf, sizeof(buf), 0u, 0x08u, &written) == PHASE_NET_ERR_PROTO);
        /* RST_STREAM round-trip (CANCEL=0x08) */
        assert(phase_h2_encode_rst_stream(buf, sizeof(buf), 7u, 0x08u, &written) == PHASE_NET_OK);
        assert(written == 13u);
        assert(phase_h2_decode_frame(buf, written, 0u, &fr, &consumed) == PHASE_NET_OK);
        uint32_t errc = 0u;
        assert(phase_h2_decode_rst_stream(&fr, &errc) == PHASE_NET_OK && errc == 0x08u);
        /* PING + ACK round-trip */
        const uint8_t opaque[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
        uint8_t got[8] = {0};
        int ack = 0;
        assert(phase_h2_encode_ping(buf, sizeof(buf), 1, opaque, &written) == PHASE_NET_OK);
        assert(written == 17u);
        assert(phase_h2_decode_frame(buf, written, 0u, &fr, &consumed) == PHASE_NET_OK);
        assert(phase_h2_decode_ping(&fr, &ack, got) == PHASE_NET_OK && ack == 1 && memcmp(opaque, got, 8u) == 0);
        printf("TEST h2_rst_stream_and_ping: PASS (RFC 9113 s6.4/s6.7 round-trip + guard verified)\n");
    }
    {
        uint8_t buf[64];
        size_t written = 0u, consumed = 0u;
        PhaseH2Frame fr;
        const uint8_t dbg[] = "shutdown";
        uint32_t lsid = 0u, errc = 0u;
        const uint8_t *got_dbg = NULL;
        size_t got_len = 0u;
        /* Reserved high bit on last_stream_id rejected on encode */
        assert(phase_h2_encode_goaway(buf, sizeof(buf), 0x80000001u, 0u, dbg, 8u, &written) == PHASE_NET_ERR_PROTO);
        /* Valid GOAWAY round-trip + zero-copy debug view */
        assert(phase_h2_encode_goaway(buf, sizeof(buf), 41u, 0x02u, dbg, 8u, &written) == PHASE_NET_OK);
        assert(written == 25u);
        assert(phase_h2_decode_frame(buf, written, 0u, &fr, &consumed) == PHASE_NET_OK);
        assert(phase_h2_decode_goaway(&fr, &lsid, &errc, &got_dbg, &got_len) == PHASE_NET_OK);
        assert(lsid == 41u && errc == 0x02u && got_len == 8u && got_dbg == fr.payload + 8u);
        assert(memcmp(got_dbg, dbg, 8u) == 0);
        /* Reserved high bit masked on decode */
        buf[9] |= 0x80u;
        assert(phase_h2_decode_frame(buf, written, 0u, &fr, &consumed) == PHASE_NET_OK);
        assert(phase_h2_decode_goaway(&fr, &lsid, &errc, &got_dbg, &got_len) == PHASE_NET_OK && lsid == 41u);
        /* Short payload (<8) rejected */
        fr.length = 7u;
        assert(phase_h2_decode_goaway(&fr, &lsid, &errc, &got_dbg, &got_len) == PHASE_NET_ERR_PROTO);
        printf("TEST h2_goaway: PASS (RFC 9113 s6.8 zero-copy debug + high-bit mask + short-len guard)\n");
    }
    {
        PhaseH2Settings cfg;
        phase_h2_settings_init(&cfg);
        assert(cfg.header_table_size == 4096u && cfg.enable_push == 1u &&
               cfg.initial_window_size == 65535u && cfg.max_frame_size == 16384u);
        uint8_t ack_buf[16];
        size_t written = 0u, consumed = 0u;
        assert(phase_h2_encode_settings_ack(ack_buf, sizeof(ack_buf), &written) == PHASE_NET_OK && written == 9u);
        PhaseH2Frame fr;
        assert(phase_h2_decode_frame(ack_buf, written, 0u, &fr, &consumed) == PHASE_NET_OK);
        int need_ack = -1;
        /* Unexpected ACK with pending_ack=0 rejected */
        assert(phase_h2_apply_settings_frame(&cfg, &fr, &need_ack) == PHASE_NET_ERR_PROTO);
        cfg.pending_ack = 1u;
        assert(phase_h2_apply_settings_frame(&cfg, &fr, &need_ack) == PHASE_NET_OK && need_ack == 0 && cfg.pending_ack == 0u);
        /* Valid parameter batch + unknown ID ignored */
        uint8_t pld[24] = {
            0x00, 0x02, 0x00, 0x00, 0x00, 0x00, /* ENABLE_PUSH = 0 */
            0x00, 0x04, 0x00, 0x02, 0x00, 0x00, /* INITIAL_WINDOW_SIZE = 131072 */
            0x00, 0x05, 0x00, 0x00, 0x80, 0x00, /* MAX_FRAME_SIZE = 32768 */
            0x00, 0x99, 0xDE, 0xAD, 0xBE, 0xEF  /* unknown -> ignored */
        };
        PhaseH2Frame sfr = { 24u, (uint8_t)PHASE_H2_SETTINGS, 0u, 0u, pld };
        assert(phase_h2_apply_settings_frame(&cfg, &sfr, &need_ack) == PHASE_NET_OK && need_ack == 1);
        assert(cfg.enable_push == 0u && cfg.initial_window_size == 131072u && cfg.max_frame_size == 32768u);
        /* Invalid ENABLE_PUSH=2 rejected atomically */
        pld[5] = 2u;
        pld[17] = 0x40u;
        assert(phase_h2_apply_settings_frame(&cfg, &sfr, &need_ack) == PHASE_NET_ERR_PROTO);
        assert(cfg.max_frame_size == 32768u); /* unchanged on failure */
        /* Invalid MAX_FRAME_SIZE=16383 rejected */
        pld[5] = 0u;
        pld[15] = 0x00u; pld[16] = 0x3Fu; pld[17] = 0xFFu;
        assert(phase_h2_apply_settings_frame(&cfg, &sfr, &need_ack) == PHASE_NET_ERR_PROTO);
        printf("TEST h2_settings_ack: PASS (RFC 9113 s6.5 atomic validate + ACK FSM + unknown-ignore)\n");
    }
    {
        /* RFC 9113 s6.2 zero-copy HEADERS frame payload parser */
        const uint8_t payload[] = {
            3u,                               /* pad_len = 3 */
            0x80u, 0x00u, 0x00u, 0x05u, 15u,  /* E=1, dep=5, weight=15 */
            0x82u, 0x86u, 0x41u,              /* 3-byte HPACK block */
            0x00u, 0x00u, 0x00u               /* 3 padding bytes */
        };
        PhaseH2HeadersView hv;
        uint8_t flags = PHASE_H2_FLAG_END_STREAM | PHASE_H2_FLAG_END_HEADERS |
                        PHASE_H2_FLAG_PADDED | PHASE_H2_FLAG_PRIORITY;
        assert(phase_h2_parse_headers_payload(7u, flags, payload, sizeof(payload), &hv) == PHASE_NET_OK);
        assert(hv.stream_id == 7u && hv.exclusive == 1 && hv.stream_dep == 5u && hv.weight == 15u);
        assert(hv.header_block_len == 3u && hv.header_block == payload + 6u);
        /* stream_id == 0 rejected */
        assert(phase_h2_parse_headers_payload(0u, flags, payload, sizeof(payload), &hv) == PHASE_NET_ERR_PROTO);
        /* pad_len overflowing remaining payload rejected */
        const uint8_t bad_pad[] = { 9u, 0x82u };
        assert(phase_h2_parse_headers_payload(7u, PHASE_H2_FLAG_PADDED, bad_pad, sizeof(bad_pad), &hv) == PHASE_NET_ERR_PROTO);
        /* truncated PRIORITY rejected */
        const uint8_t short_prio[] = { 0x80u, 0x00u, 0x00u };
        assert(phase_h2_parse_headers_payload(7u, PHASE_H2_FLAG_PRIORITY, short_prio, sizeof(short_prio), &hv) == PHASE_NET_ERR_PROTO);
        printf("TEST h2_headers_frame: PASS (RFC 9113 s6.2 zero-copy PADDED+PRIORITY + guards)\n");
    }
    {
        /* RFC 9113 s6.1 DATA (PADDED + guards) & s6.3 PRIORITY (exact 5B + guards) */
        const uint8_t data_padded[] = { 3u, 'h', 'i', '!', 0u, 0u, 0u };
        PhaseH2DataView dv;
        assert(phase_h2_parse_data_payload(1u, PHASE_H2_FLAG_PADDED | PHASE_H2_FLAG_END_STREAM,
                                           data_padded, sizeof(data_padded), &dv) == PHASE_NET_OK);
        assert(dv.stream_id == 1u && dv.end_stream == 1 && dv.pad_len == 3u && dv.data_len == 3u);
        assert(memcmp(dv.data, "hi!", 3u) == 0);
        /* stream_id=0 and pad_len>=payload_len must fail PROTO */
        assert(phase_h2_parse_data_payload(0u, 0u, data_padded, sizeof(data_padded), &dv) == PHASE_NET_ERR_PROTO);
        const uint8_t bad_pad[] = { 5u, 0u, 0u };
        assert(phase_h2_parse_data_payload(1u, PHASE_H2_FLAG_PADDED, bad_pad, sizeof(bad_pad), &dv) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_parse_data_payload(1u, PHASE_H2_FLAG_PADDED, bad_pad, 0u, &dv) == PHASE_NET_ERR_PROTO);

        const uint8_t prio_wire[5] = { 0x80u, 0x00u, 0x00u, 0x05u, 15u };
        PhaseH2PriorityView pv;
        assert(phase_h2_parse_priority_payload(3u, prio_wire, sizeof(prio_wire), &pv) == PHASE_NET_OK);
        assert(pv.stream_id == 3u && pv.exclusive == 1 && pv.stream_dep == 5u && pv.weight == 15u);
        assert(phase_h2_parse_priority_payload(0u, prio_wire, 5u, &pv) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_parse_priority_payload(3u, prio_wire, 4u, &pv) == PHASE_NET_ERR_PROTO);
        printf("TEST h2_data_and_priority: PASS (RFC 9113 s6.1/s6.3 zero-copy PADDED + guards)\n");
    }
    {
        /* RFC 9113 s6.6 zero-copy PUSH_PROMISE frame parser + PADDED + guards */
        const uint8_t pp_padded[] = {
            2u,                         /* pad_len = 2 */
            0x80, 0x00, 0x00, 0x04,     /* promised_stream_id = 4 (high reserved bit set) */
            0x82, 0x86, 0x41,           /* header block fragment (3 bytes) */
            0x00, 0x00                  /* 2 pad bytes */
        };
        PhaseH2PushPromiseView v;
        assert(phase_h2_parse_push_promise_payload(
                   1u, PHASE_H2_FLAG_PADDED | PHASE_H2_FLAG_END_HEADERS,
                   pp_padded, sizeof(pp_padded), &v) == PHASE_NET_OK);
        assert(v.stream_id == 1u);
        assert(v.promised_stream_id == 4u);
        assert(v.end_headers == 1);
        assert(v.pad_len == 2u);
        assert(v.header_block_len == 3u);
        assert(v.header_block == pp_padded + 5u);
        /* Reject stream_id == 0, promised == 0, truncated, and pad overflow */
        assert(phase_h2_parse_push_promise_payload(0u, 0u, pp_padded + 1u, 7u, &v) == PHASE_NET_ERR_PROTO);
        const uint8_t pp_zero[] = {0x00, 0x00, 0x00, 0x00, 0x82};
        assert(phase_h2_parse_push_promise_payload(1u, 0u, pp_zero, sizeof(pp_zero), &v) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_parse_push_promise_payload(1u, 0u, pp_zero, 3u, &v) == PHASE_NET_ERR_PROTO);
        const uint8_t pp_badpad[] = {9u, 0x00, 0x00, 0x00, 0x02, 0x82};
        assert(phase_h2_parse_push_promise_payload(1u, PHASE_H2_FLAG_PADDED, pp_badpad, sizeof(pp_badpad), &v) == PHASE_NET_ERR_PROTO);
        printf("TEST h2_push_promise: PASS (RFC 9113 s6.6 zero-copy PADDED + high-bit + 4/4 guards)\n");
    }
    {
        /* RFC 9113 s6.10 CONTINUATION frame zero-copy parser + guards (10/10 H2 frame types) */
        const uint8_t frag[6] = { 0x82u, 0x86u, 0x41u, 0x8au, 0x0bu, 0xe2u };
        PhaseH2ContinuationView cv;
        assert(phase_h2_parse_continuation_payload(3u, PHASE_H2_FLAG_END_HEADERS, frag, sizeof(frag), &cv) == PHASE_NET_OK);
        assert(cv.stream_id == 3u && cv.end_headers == 1);
        assert(cv.header_fragment == frag && cv.header_fragment_len == sizeof(frag));
        /* High reserved bit masked */
        assert(phase_h2_parse_continuation_payload(0x80000005u, 0u, frag, sizeof(frag), &cv) == PHASE_NET_OK);
        assert(cv.stream_id == 5u && cv.end_headers == 0);
        /* Empty fragment allowed with NULL or non-NULL payload */
        assert(phase_h2_parse_continuation_payload(7u, PHASE_H2_FLAG_END_HEADERS, NULL, 0u, &cv) == PHASE_NET_OK);
        assert(cv.header_fragment == NULL && cv.header_fragment_len == 0u);
        /* Guards: stream_id==0 -> PROTO, NULL out_view / NULL non-empty payload -> ARGS */
        assert(phase_h2_parse_continuation_payload(0u, 0u, frag, sizeof(frag), &cv) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_parse_continuation_payload(0x80000000u, 0u, frag, sizeof(frag), &cv) == PHASE_NET_ERR_PROTO);
        assert(phase_h2_parse_continuation_payload(1u, 0u, NULL, 4u, &cv) == PHASE_NET_ERR_ARGS);
        assert(phase_h2_parse_continuation_payload(1u, 0u, frag, sizeof(frag), NULL) == PHASE_NET_ERR_ARGS);
        printf("TEST h2_continuation: PASS (RFC 9113 s6.10 zero-copy + 10/10 H2 frame types + 4/4 guards)\n");
    }
    printf("ALL phase_net_io TESTS PASSED\n");
    return 0;
}
