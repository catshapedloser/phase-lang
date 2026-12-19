#ifndef PHASE_LLM_TOOLS_H
#define PHASE_LLM_TOOLS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase-Native LLM Tool Use, Constrained JSON Decoding, and Sandbox Dispatcher
 * (pure C11, zero Python/PyTorch, zero external dependencies).
 */

#define PHASE_JSON_MAX_DEPTH  64u
#define PHASE_TOOL_MAX_REG    32u
#define PHASE_TOOL_MAX_NAME   48u
#define PHASE_TOOL_MAX_ARGS   512u
#define PHASE_TOOL_MAX_OUT    1024u

typedef enum phase_json_state {
    PHASE_JSON_EXPECT_OBJ_OPEN = 0,
    PHASE_JSON_EXPECT_KEY_OR_CLOSE,
    PHASE_JSON_IN_KEY,
    PHASE_JSON_IN_KEY_ESC,
    PHASE_JSON_EXPECT_COLON,
    PHASE_JSON_EXPECT_VALUE,
    PHASE_JSON_IN_STR,
    PHASE_JSON_IN_STR_ESC,
    PHASE_JSON_IN_NUM,
    PHASE_JSON_EXPECT_COMMA_OR_CLOSE,
    PHASE_JSON_DONE,
    PHASE_JSON_ERROR
} phase_json_state_t;

typedef struct phase_json_fsm {
    phase_json_state_t state;
    uint32_t depth;
} phase_json_fsm_t;

typedef struct phase_tool_call {
    char name[PHASE_TOOL_MAX_NAME];
    char args[PHASE_TOOL_MAX_ARGS];
} phase_tool_call_t;

typedef enum phase_tool_status {
    PHASE_TOOL_OK              = 0,
    PHASE_TOOL_BAD_FRAME       = 1,
    PHASE_TOOL_NOT_ALLOWED     = 2,
    PHASE_TOOL_SANDBOX_BLOCKED = 3,
    PHASE_TOOL_BUF_OVERFLOW    = 4
} phase_tool_status_t;

typedef bool (*phase_tool_fn_t)(const char *args, char *out_buf, size_t out_cap);

typedef struct phase_tool_entry {
    char name[PHASE_TOOL_MAX_NAME];
    phase_tool_fn_t fn;
} phase_tool_entry_t;

typedef struct phase_tool_registry {
    phase_tool_entry_t entries[PHASE_TOOL_MAX_REG];
    size_t count;
} phase_tool_registry_t;

/* 1. Byte-level JSON object FSM + logit masking */
void phase_json_fsm_init(phase_json_fsm_t *fsm);
bool phase_json_fsm_allow_byte(const phase_json_fsm_t *fsm, uint8_t b);
bool phase_json_fsm_step(phase_json_fsm_t *fsm, uint8_t b);
void phase_json_fsm_apply_mask(const phase_json_fsm_t *fsm, float *logits_256);

/* 2. Tool frame parser, sandbox guard & registry dispatcher */
void phase_tool_reg_init(phase_tool_registry_t *reg);
bool phase_tool_reg_add(phase_tool_registry_t *reg, const char *name, phase_tool_fn_t fn);
bool phase_tool_args_safe(const char *args);
phase_tool_status_t phase_tool_parse_frame(const char *text, phase_tool_call_t *out_call);
phase_tool_status_t phase_tool_dispatch(
    const phase_tool_registry_t *reg,
    const phase_tool_call_t *call,
    char *wrapped_out,
    size_t wrapped_cap
);

/* 3. Bounded exponential retry/backoff guard */
uint32_t phase_tool_backoff_ms(uint32_t attempt, uint32_t base_ms, uint32_t max_ms);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_LLM_TOOLS_H */
