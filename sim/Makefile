# NanoKV-Comp simulation / lint / synthesis helpers
#   make            build and run the Verilator testbench (random KV data)
#   make full-rate  same with no throttling, reports peak throughput
#   make pycheck    Python golden file -> RTL, compare compressed bytes with Python
#   make smoke      Icarus self-check of the decompressor alone (arbitrary headers, corner cases)
#   make pytest     Python: RTL algorithms vs golden model (scale_calculator.py selftest)
#   make board      Icarus sim of nanokv_top through its UART pins (both modes; needs pycheck first)
#   make bench      Icarus sim of bench mode (on-chip throughput test), report checked in Python
#   make lint       verilator -Wall on all RTL
#   make trace      run with a VCD dump (wave.vcd)
#   make synth      Yosys synth_gowin resource report
#   make pnr        open-source GW1NR-9 place & route + timing check (yosys/nextpnr-gowin)
RTL    := ../rtl
SW     := ../sw
CORES  := $(RTL)/kv_cache_compressor.v $(RTL)/kv_cache_decompressor.v
BOARD  := $(RTL)/uart_rx.v $(RTL)/uart_tx.v $(RTL)/nanokv_top.v
VFLAGS := --cc --exe --build -j 0 -Wno-fatal -O2 --top-module nanokv_tb_top
FRAMES ?= 2000
SEED   ?= 1
PY     ?= python3
BUILD  := build

.PHONY: all run full-rate pycheck smoke pytest board bench lint trace synth pnr clean
all: run

obj_dir/Vnanokv_tb_top: nanokv_tb_top.sv tb_kv_decompressor.cpp $(CORES)
	verilator $(VFLAGS) $(CORES) nanokv_tb_top.sv tb_kv_decompressor.cpp

obj_trace/Vnanokv_tb_top: nanokv_tb_top.sv tb_kv_decompressor.cpp $(CORES)
	verilator $(VFLAGS) --trace -Mdir obj_trace $(CORES) nanokv_tb_top.sv tb_kv_decompressor.cpp

run: obj_dir/Vnanokv_tb_top
	mkdir -p $(BUILD) && ./obj_dir/Vnanokv_tb_top --frames $(FRAMES) --seed $(SEED) --dump $(BUILD)

full-rate: obj_dir/Vnanokv_tb_top
	./obj_dir/Vnanokv_tb_top --frames $(FRAMES) --seed $(SEED) --stall 0

trace: obj_trace/Vnanokv_tb_top
	./obj_trace/Vnanokv_tb_top --frames 20 --trace wave.vcd

pycheck: obj_dir/Vnanokv_tb_top
	mkdir -p $(BUILD)
	$(PY) $(SW)/scale_calculator.py gen $(BUILD)/kv.f16 --layers 1 --kv-heads 4 --tokens 128
	$(PY) $(SW)/scale_calculator.py compress $(BUILD)/kv.f16 $(BUILD)/kv_tok.nkv --k-group token --v-group token --window 0
	$(PY) $(SW)/scale_calculator.py decompress $(BUILD)/kv_tok.nkv $(BUILD)/kv_tok_py.f16
	# the RTL sees the stream in block order, which for token groups is file order
	./obj_dir/Vnanokv_tb_top --in $(BUILD)/kv.f16 --dump $(BUILD)
	cmp $(BUILD)/kv_tok.nkv $(BUILD)/compressed_rtl.bin && echo "compressed stream: RTL == Python"
	cmp $(BUILD)/kv_tok_py.f16 $(BUILD)/decompressed_rtl.f16 && echo "decompressed stream: RTL == Python"

smoke:
	mkdir -p $(BUILD)/smoke
	cd $(BUILD)/smoke && $(PY) ../../gen_vectors.py 400 . && \
	  iverilog -g2012 -o sim.vvp ../../tb_decomp_smoke.sv ../../$(RTL)/kv_cache_decompressor.v 2>/dev/null && vvp -n sim.vvp | grep -E 'values|TEST'

pytest:
	$(PY) $(SW)/scale_calculator.py selftest

board: pycheck
	cd $(BUILD) && $(PY) -c "import numpy as n; w=lambda f,b: open(f,'w').write(''.join('%02x\\n'%x for x in b)); c=n.fromfile('kv_tok.nkv',n.uint8); f=n.fromfile('kv_tok_py.f16',n.uint8); r=n.fromfile('kv.f16',n.uint8); w('cmp.hex',c[:216]); w('f16.hex',f[:768]); w('raw.hex',r[1280:1792]); w('rawc.hex',c[360:504])"
	cd $(BUILD) && iverilog -g2012 -o top.vvp ../tb_nanokv_top_uart.sv $(addprefix ../,$(CORES) $(BOARD)) 2>/dev/null && vvp -n top.vvp | grep -E 'mode|TEST|phase'

bench:
	mkdir -p $(BUILD)
	cd $(BUILD) && iverilog -g2012 -o bench.vvp ../tb_bench.sv $(addprefix ../,$(CORES) $(BOARD)) 2>/dev/null && vvp -n bench.vvp | grep -E 'report|TIMEOUT'
	cd $(SW) && $(PY) -c "import sys, types; sys.modules['serial'] = types.ModuleType('serial'); import nanokv_uart as u; \
	  ok = u.bench_report(bytes.fromhex(open('../sim/$(BUILD)/bench_rep.hex').read()), 1); print('TEST PASSED' if ok else 'TEST FAILED')"

lint:
	verilator --lint-only -Wall $(RTL)/kv_cache_decompressor.v
	verilator --lint-only -Wall $(RTL)/kv_cache_compressor.v
	verilator --lint-only -Wall --top-module nanokv_top $(CORES) $(BOARD)

synth:
	mkdir -p $(BUILD)
	for m in kv_cache_decompressor kv_cache_compressor; do \
	  yosys -q -p "read_verilog -sv $(CORES); synth_gowin -top $$m; tee -o $(BUILD)/$$m.stat stat" >/dev/null && \
	  echo "== $$m" && grep -E 'LUT[1-4]|ALU|DFF|RAM|SDP|MULT' $(BUILD)/$$m.stat; done

# Open-source flow check. nextpnr-gowin 0.6 cannot place BSRAM on GW1N-9C, so the
# buffers are forced to LUT-RAM here; Gowin EDA maps them to BSRAM (syn_ramstyle).
pnr:
	mkdir -p $(BUILD)
	yosys -q -p "read_verilog -sv $(CORES) $(BOARD); hierarchy -top nanokv_top; \
	  setattr -set ram_style \"distributed\" */vmem */dmem; synth_gowin -top nanokv_top -json $(BUILD)/nanokv.json"
	nextpnr-gowin --json $(BUILD)/nanokv.json --write $(BUILD)/nanokv_pnr.json --device GW1NR-LV9QN88PC6/I5 \
	  --family GW1N-9C --cst ../board/tang_nano_9k.cst --freq 27 > $(BUILD)/pnr.log 2>&1
	grep -E 'SLICE:|IOB:|RAMW:|Max frequency' $(BUILD)/pnr.log | tail -5
# Build the bitstream with Gowin EDA (see README). gowin_pack needs a matching
# nextpnr-himbaechel + apycula pair, which the distro nextpnr-gowin 0.6 is not.

clean:
	rm -rf obj_dir obj_trace $(BUILD) wave.vcd
