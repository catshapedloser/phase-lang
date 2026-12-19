#!/usr/bin/env bash
set -euo pipefail
# One-command verification gate for both Phase GUI Agent and GUI Planner suites
# (links phase_audio_ui.c for phase_ui_layout / native UI bridge).
# Runs both -O3 -Wall -Wextra -Werror and ASan + UBSan.

echo "=== [1/4] test_phase_gui_agent (-O3) ==="
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_gui_agent.c runtime/test_phase_gui_agent.c -o /tmp/t_gui -lm
/tmp/t_gui

echo "=== [2/4] test_phase_gui_agent (ASan+UBSan) ==="
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_gui_agent.c runtime/test_phase_gui_agent.c -o /tmp/t_gui_s -lm
/tmp/t_gui_s

echo "=== [3/4] test_phase_gui_planner (-O3) ==="
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_gui_agent.c runtime/phase_audio_ui.c runtime/phase_gui_planner.c runtime/test_phase_gui_planner.c -o /tmp/t_guip -lm
/tmp/t_guip

echo "=== [4/4] test_phase_gui_planner (ASan+UBSan) ==="
clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer runtime/phase_gui_agent.c runtime/phase_audio_ui.c runtime/phase_gui_planner.c runtime/test_phase_gui_planner.c -o /tmp/t_guip_s -lm
/tmp/t_guip_s

rm -f /tmp/t_gui /tmp/t_gui_s /tmp/t_guip /tmp/t_guip_s
echo "GUI_AGENT_AND_PLANNER_GATE=PASS"
