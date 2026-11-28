# Tool versions

The versions behind the results in this repo. Newer versions will probably work; these are the ones that were checked.

| Tool | Version | Used for | Source of the version |
|---|---|---|---|
| Gowin EDA | V1.9.11.03 Education (build 81398) | synthesis, place & route, bitstream (`gowin/`) | header of `gowin/nanokvCache.fs`, `results/nanokvCache.rpt.html` |
| Board | Sipeed Tang Nano 9K, GW1NR-LV9QN88PC6/I5, 27 MHz oscillator | all board results | `results/` |
| Python (host tools and PPL eval) | 3.12.10 (Windows) | `sw/` | `.venv-ppl/pyvenv.cfg` |
| Python packages, host tools | numpy, pyserial | `sw/requirements.txt` | |
| Python packages, PPL eval | torch 2.14.1+cu126, transformers 5.24.1, datasets 5.2.0, accelerate 1.16.0, numpy 2.5.5 | `sw/requirements-ppl.txt` | `.venv-ppl` site-packages |
| GPU for the PPL eval | NVIDIA GTX 1650 Ti, CUDA 12.6 torch build, `--dtype float16` | `sw/PPL_RESULTS.md` | `sw/PPL_RESULTS.md` |
| Verilator | 5.020 | `make run/full-rate/pycheck/lint` | DESIGN.md |
| Icarus Verilog | 12 | `make smoke/board/bench` | DESIGN.md |
| Yosys | 0.33 | `make synth` (resource estimate only) | DESIGN.md |
| nextpnr-gowin | 0.6 | `make pnr` (open-source timing check only) | DESIGN.md |
| GNU make | any | `sim/Makefile` | |

## On Windows

The board tools (`sw/nanokv_uart.py` etc.) and the PPL eval run from plain Windows Python.
The simulation needs `make`, Verilator and Icarus, which Windows does not have: use WSL (Ubuntu), see README "Simulation".
Ubuntu's packaged Verilator may be older than 5.x; build 5.020 or later from source if the Verilator targets fail.

## Hugging Face access

Qwen/Qwen2.5-0.5B is public. meta-llama/Llama-3.2-1B is gated: accept the Llama 3.2 Community License on its
Hugging Face model page with your account, create a read token, and run `huggingface-cli login` (or set `HF_TOKEN`)
before the first run. Access is granted per account.
