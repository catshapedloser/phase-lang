#ifndef PHASE_LLM_TOK_V2_H
#define PHASE_LLM_TOK_V2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Language - Multimodal AST/Proof-Aware Byte-Level BPE Tokenizer v2
 *
 * Pure C11, zero external dependencies, 100% lossless round-trip (zero <unk>).
 *
 * Vocabulary Layout:
 *   0..255     : Raw byte fallback (exact binary/UTF-8 losslessness)
 *   256..279   : Multimodal framing & special sentinel tokens
 *   280..327   : Phase AST, proof-contract, type, and QASM/ZX atomic tokens
 *   328..V-1   : Corpus-trained byte-level BPE merge tokens (up to V=4096)
 */

#define PHASE_TOK_V2_MAX_VOCAB      4096u
#define PHASE_TOK_V2_BYTE_BASE      0u
#define PHASE_TOK_V2_SPECIAL_BASE   256u
#define PHASE_TOK_V2_SPECIAL_COUNT  24u
#define PHASE_TOK_V2_AST_BASE       280u
#define PHASE_TOK_V2_AST_COUNT      48u
#define PHASE_TOK_V2_BPE_BASE       328u
#define PHASE_TOK_V2_MAX_MERGES     (PHASE_TOK_V2_MAX_VOCAB - PHASE_TOK_V2_BPE_BASE)
#define PHASE_TOK_V2_MAX_TOK_BYTES  128u

/* Special multimodal framing token IDs */
enum {
    PHASE_TOK_BOS        = 256,
    PHASE_TOK_EOS        = 257,
    PHASE_TOK_PAD        = 258,
    PHASE_TOK_TEXT       = 259,
    PHASE_TOK_PHASE      = 260,
    PHASE_TOK_PROOF      = 261,
    PHASE_TOK_QASM       = 262,
    PHASE_TOK_IMG_OPEN   = 263,
    PHASE_TOK_IMG_CLOSE  = 264,
    PHASE_TOK_AUD_OPEN   = 265,
    PHASE_TOK_AUD_CLOSE  = 266,
    PHASE_TOK_VID_OPEN   = 267,
    PHASE_TOK_VID_CLOSE  = 268,
    PHASE_TOK_S3D_OPEN   = 269,
    PHASE_TOK_S3D_CLOSE  = 270,
    PHASE_TOK_ROB_OPEN   = 271,
    PHASE_TOK_ROB_CLOSE  = 272,
    PHASE_TOK_GUI_OPEN   = 273,
    PHASE_TOK_GUI_CLOSE  = 274,
    PHASE_TOK_TOOL_CALL  = 275,
    PHASE_TOK_TOOL_CLOSE = 276,
    PHASE_TOK_TOOL_RES   = 277,
    PHASE_TOK_TRES_CLOSE = 278,
    PHASE_TOK_THINK      = 279
};

typedef struct {
    uint16_t left;
    uint16_t right;
    uint16_t merged;
} PhaseTokV2Merge;

typedef struct {
    uint32_t vocab_size;
    uint32_t num_merges;
    uint16_t tok_len[PHASE_TOK_V2_MAX_VOCAB];
    uint8_t  tok_bytes[PHASE_TOK_V2_MAX_VOCAB][PHASE_TOK_V2_MAX_TOK_BYTES];
    PhaseTokV2Merge merges[PHASE_TOK_V2_MAX_MERGES];
    uint8_t  is_special[PHASE_TOK_V2_MAX_VOCAB];
} PhaseTokV2;

/* Initializes base vocab (256 raw bytes + 24 multimodal sentinels + 48 AST/proof tokens). */
void phase_tok_v2_init(PhaseTokV2 *tok);

/*
 * Trains up to (target_vocab_size - PHASE_TOK_V2_BPE_BASE) byte-level BPE merges
 * directly on the supplied raw training corpus.
 * Returns number of merges learned, or -1 on invalid args / OOM.
 */
int phase_tok_v2_train_bpe(
    PhaseTokV2 *tok,
    const uint8_t *corpus,
    size_t corpus_len,
    uint32_t target_vocab_size
);

/*
 * Encodes raw bytes into token IDs (recognizing multimodal sentinels, Phase AST/proof
 * atomic tokens, and learned BPE merges). Lossless for all byte sequences.
 * Returns number of output tokens written, or -1 if out_cap is insufficient.
 */
int phase_tok_v2_encode(
    const PhaseTokV2 *tok,
    const uint8_t *input,
    size_t input_len,
    uint16_t *out_ids,
    size_t out_cap
);

/*
 * Decodes token IDs back into the exact original byte stream.
 * Returns number of output bytes written, or -1 on invalid token ID / overflow.
 */
int phase_tok_v2_decode(
    const PhaseTokV2 *tok,
    const uint16_t *ids,
    size_t num_ids,
    uint8_t *out_bytes,
    size_t out_cap
);

/* Computes deterministic FNV-1a64 fingerprint of vocabulary + merge table. */
uint64_t phase_tok_v2_vocab_checksum(const PhaseTokV2 *tok);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_TOK_V2_H */
