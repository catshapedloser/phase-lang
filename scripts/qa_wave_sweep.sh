#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
PHASEC_BIN="${PHASEC:-$REPO_ROOT/target/release/phasec}"

echo "=== 1. PHASE DOCTOR ==="
python3 scripts/phase_doctor.py

echo "=== 2. CODING AGENT LOOP ==="
python3 scripts/phase_coding_agent_loop.py

echo "=== 3. SYNTHETIC PROOFS ==="
PHASEC="$PHASEC_BIN" python3 scripts/gen_synthetic_proofs.py /tmp/qa_wave_proofs.jsonl
rm -f /tmp/qa_wave_proofs.jsonl

echo "=== 4. ASAN + UBSAN (9 C11 RUNTIMES) ==="
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_embedded_rtos.c runtime/test_phase_embedded_rtos.c -o /tmp/qa_rtos -lm
/tmp/qa_rtos
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_hft_db.c runtime/test_phase_hft_db.c -o /tmp/qa_hft -lpthread -lm
/tmp/qa_hft
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_llm_safety.c runtime/test_phase_llm_safety.c -o /tmp/qa_safe -lm
/tmp/qa_safe
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_llm_coder.c runtime/test_phase_llm_coder.c -o /tmp/qa_coder -lm
/tmp/qa_coder
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_dbg_prof_lsp.c runtime/test_phase_dbg_prof_lsp.c -o /tmp/qa_lsp -lm
/tmp/qa_lsp
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_llm_moe.c runtime/test_phase_llm_moe.c -o /tmp/qa_moe -lm
/tmp/qa_moe
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_gui_agent.c runtime/test_phase_gui_agent.c -o /tmp/qa_gui -lm
/tmp/qa_gui
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_net_io.c runtime/test_phase_net_io.c -o /tmp/qa_net -lm
/tmp/qa_net
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_dist_raft.c runtime/test_phase_dist_raft.c -o /tmp/qa_dist -lm
/tmp/qa_dist
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_dbg_prof_lsp.c runtime/test_phase_dbg_prof_lsp.c -o /tmp/qa_lsp -lm
/tmp/qa_lsp
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_llm_moe.c runtime/test_phase_llm_moe.c -o /tmp/qa_moe -lm
/tmp/qa_moe
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_gui_agent.c runtime/test_phase_gui_agent.c -o /tmp/qa_gui -lm
/tmp/qa_gui
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_net_io.c runtime/test_phase_net_io.c -o /tmp/qa_net -lm
/tmp/qa_net
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_dist_raft.c runtime/test_phase_dist_raft.c -o /tmp/qa_dist -lm
/tmp/qa_dist
rm -f /tmp/qa_rtos /tmp/qa_hft /tmp/qa_safe /tmp/qa_coder /tmp/qa_lsp /tmp/qa_moe /tmp/qa_gui /tmp/qa_net /tmp/qa_dist /tmp/qa_lsp /tmp/qa_moe /tmp/qa_gui /tmp/qa_net /tmp/qa_dist

echo "=== 5. BARE-METAL CROSS-COMPILE CHECK ==="
clang -std=c11 -O3 -Wall -Wextra -Werror -ffreestanding -nostdlib -target thumbv7em-none-eabihf -c runtime/phase_embedded_rtos.c -o /tmp/qa_cm4.o
clang -std=c11 -O3 -Wall -Wextra -Werror -ffreestanding -nostdlib -target arm64-none-elf -c runtime/phase_embedded_rtos.c -o /tmp/qa_a64.o
clang -std=c11 -O3 -Wall -Wextra -Werror -ffreestanding -nostdlib -target x86_64-none-elf -c runtime/phase_embedded_rtos.c -o /tmp/qa_x64.o
clang -std=c11 -O3 -Wall -Wextra -Werror -ffreestanding -nostdlib -target wasm32-unknown-unknown -c runtime/phase_embedded_rtos.c -o /tmp/qa_wasm.o
rm -f /tmp/qa_cm4.o /tmp/qa_a64.o /tmp/qa_x64.o /tmp/qa_wasm.o

echo "=== 6. SME2 BITNET REGRESSION (IF FEAT_SME2=1) ==="
if sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null | grep -q '^1$'; then
  clang -std=c11 -O3 -mcpu=native+sme2 -Wall -Wextra -Werror runtime/phase_bitnet.c runtime/test_phase_bitnet_cpu.c -o /tmp/qa_bn -lm
  /tmp/qa_bn | tail -n 6
  rm -f /tmp/qa_bn
fi

echo "=== 7. DIAGNOSTICS UX AUDIT ==="
python3 scripts/audit_diagnostics_ux.py

echo "=== 8. SELF-HOSTED BOOTSTRAP ==="
bash bootstrap/verify_bootstrap.sh | tail -n 8

echo "=== 7. DIAGNOSTICS UX AUDIT ==="
python3 scripts/audit_diagnostics_ux.py

echo "=== 8. SELF-HOSTED BOOTSTRAP ==="
bash bootstrap/verify_bootstrap.sh | tail -n 8

echo "ALL_QA_SWEEP_CHECKS=PASS"
