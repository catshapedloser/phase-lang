#include "phase_hotreload.h"

#include <pthread.h>
#include <string.h>

/* Compiler-emitted per-dylib descriptor populator (defined in emitted LLVM IR
 * whenever `phasec build --dylib` compiles a Phase plugin module). */
extern void __phase_plugin_fill_descriptor(PhasePluginDescriptor *out);

static pthread_once_t        g_phase_plugin_once = PTHREAD_ONCE_INIT;
static PhasePluginDescriptor g_phase_plugin_desc;

static void phase_plugin_init_once_cb(void) {
    memset(&g_phase_plugin_desc, 0, sizeof(g_phase_plugin_desc));
    __phase_plugin_fill_descriptor(&g_phase_plugin_desc);
    (void)phase_hotreload_finalize_manifest(
        &g_phase_plugin_desc.abi,
        g_phase_plugin_desc.fields,
        g_phase_plugin_desc.abi.field_count
    );
}

__attribute__((visibility("default")))
const PhasePluginDescriptor *phase_plugin_describe(void) {
    pthread_once(&g_phase_plugin_once, phase_plugin_init_once_cb);
    return &g_phase_plugin_desc;
}
