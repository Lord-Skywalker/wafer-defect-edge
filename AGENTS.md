Keep code simple, clean, and modular. Only build the single step I ask for.

Dataset is WM-811K (data/LSWMD.pkl) with 9 defect classes.

Always pad wafer maps to a square first, convert values (0, 1, 2) into 3 binary channels, and preserve thin 1-pixel scratches when resizing.

Always split train, val, and test using StratifiedGroupKFold grouped strictly by lotName so no factory batch leaks.

Use a single GAP -> Linear head on models so we can compute Forward-Pass CAM directly in C++ (no Grad-CAM in edge runtime).

Always report Macro-F1 and per-class Recall, never raw accuracy alone.

All ML/training/evaluation Python commands must run inside WSL2 (Ubuntu-24.04) using ~/wafer-venv/bin/python from /mnt/d/agy2-projects/wafer-defect-edge. Do not use the Windows .venv (blocked by Smart App Control).
