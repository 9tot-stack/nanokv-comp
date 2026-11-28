// =============================================================================
// NanoKV-Comp demo top for Sipeed Tang Nano 9K (GW1NR-LV9QN88PC6/I5)
// -----------------------------------------------------------------------------
// UART (BL702 USB bridge) <-> NanoKV cores. The UART stands in for the PSRAM
// loader: on a real system the same AXI-Stream ports would sit on the
// PSRAM/DMA side and the NPU side.
//
//   mode 0 (LED0 off, LED5 off) DECOMPRESS: host sends 36-byte asym64 frames
//          (9 x 32-bit little-endian words: {zp, scale}, 64 x UINT4), board
//          returns 64 x FP16 = 128 B.
//   mode 1 (LED0 on)             COMPRESS: host sends 64 x FP16 = 128 B,
//          board returns one 36-byte frame.
//   mode 2 (LED5 on)             ECHO (debug): every 16-bit value exactly as
//          the compressor input would see it is sent straight back.
//   mode 3 (LED0 and LED5 on)    BENCH: one byte U starts the on-chip throughput
//          test (nanokv_bench below): U*1024 generated blocks through each core
//          at full rate, then a 44-byte report (clock counts and checksums).
//   Mode button steps 0 -> 1 -> 2 -> 3 -> 0 and resets both cores.
//
// UART has no flow control, so the host must keep at most 2 frames in flight
// (the decompressor buffers 2 frames, the compressor 4 blocks). LED (active low on the board):
//   0 mode   1 decompressor frame_err   2 compressor frame_err
//   3 RX overrun / framing error (sticky)   4 RX activity or bench running
//   5 echo or bench mode
// Reset button clears the sticky flags.
// =============================================================================
module nanokv_top #(
    parameter int CLK_HZ   = 27_000_000,
    parameter int BAUD     = 115_200,
    parameter int DEBOUNCE = 270_000          // 10 ms at 27 MHz
) (
    input  logic       sys_clk,
    input  logic       btn_rst_n,            // active low
    input  logic       btn_mode_n,           // active low
    input  logic       uart_rx,
    output logic       uart_tx,
    output logic [5:0] led                   // active low
);
    localparam int CPB = (CLK_HZ + BAUD / 2) / BAUD;

    // ---------------- reset: power-on counter + synchronised button ----------
    logic [3:0] por = 4'd0;
    logic [1:0] rsync = 2'b00;
    logic       rst_n;
    always_ff @(posedge sys_clk) begin
        rsync <= {rsync[0], btn_rst_n};
        if (!rsync[1])       por <= 4'd0;
        else if (por != 4'hF) por <= por + 4'd1;
        rst_n <= (por == 4'hF);
    end

    // ---------------- mode button: debounce, toggle, core reset pulse --------
    localparam int DW = $clog2(DEBOUNCE + 1);
    logic [1:0]    msync;
    logic [DW-1:0] mcnt;
    logic          mstate;
    logic [1:0]    mode_r;
    logic [3:0]    core_rst_cnt;
    always_ff @(posedge sys_clk) begin
        msync <= {msync[0], ~btn_mode_n};
        if (!rst_n) begin
            mcnt <= '0; mstate <= 1'b0; mode_r <= 2'd0; core_rst_cnt <= 4'd0;
        end else begin
            if (msync[1] == mstate) mcnt <= '0;
            else if (mcnt == DW'(DEBOUNCE)) begin
                mstate <= msync[1]; mcnt <= '0;
                if (msync[1]) begin
                    mode_r <= mode_r + 2'd1;
                    core_rst_cnt <= 4'd0;
                end
            end else mcnt <= mcnt + 1'b1;
            if (core_rst_cnt != 4'hF) core_rst_cnt <= core_rst_cnt + 4'd1;
        end
    end
    wire core_rst_n = rst_n & (core_rst_cnt == 4'hF);
    // decoded mode flags: separate registers, one always block each
    logic dec, mode, echo, bench;
    always_ff @(posedge sys_clk) dec   <= (mode_r == 2'd0);   // decompress
    always_ff @(posedge sys_clk) mode  <= (mode_r == 2'd1);   // compress
    always_ff @(posedge sys_clk) echo  <= (mode_r == 2'd2);   // echo (16-bit, like compress)
    always_ff @(posedge sys_clk) bench <= (mode_r == 2'd3);   // on-chip throughput test
    wire w16  = mode | echo;              // 16-bit input words

    // ---------------- UART RX -> 16/32-bit word packer -------------------------
    logic [7:0] rx_byte; logic rx_valid, rx_bad;
    uart_rx #(.CLKS_PER_BIT(CPB)) u_rx (.clk(sys_clk), .rst_n, .rx(uart_rx),
                                        .data(rx_byte), .valid(rx_valid), .frame_bad(rx_bad));

    logic [31:0] pk_word; logic [1:0] pk_cnt; logic pk_valid, overrun;
    logic d_s_ready, c_s_ready;
    logic ser_idle;
    wire  pk_ready = bench | (echo ? ser_idle : (mode ? c_s_ready : d_s_ready));
    wire  pk_last  = w16 ? (pk_cnt == 2'd1) : (pk_cnt == 2'd3);
    always_ff @(posedge sys_clk) begin
        if (!core_rst_n) begin
            pk_cnt <= 2'd0; pk_valid <= 1'b0;
        end else begin
            if (pk_valid && pk_ready) pk_valid <= 1'b0;
            if (rx_valid) begin
                pk_word <= w16 ? {16'd0, rx_byte, pk_word[15:8]} : {rx_byte, pk_word[31:8]};
                pk_cnt  <= pk_last ? 2'd0 : pk_cnt + 2'd1;
                if (pk_last) pk_valid <= 1'b1;   // previous word lost if still pending
            end
        end
    end
    always_ff @(posedge sys_clk)
        if (!rst_n) overrun <= 1'b0;
        else if ((rx_valid && pk_last && pk_valid && !pk_ready) || rx_bad) overrun <= 1'b1;

    // ---------------- cores ----------------------------------------------------
    logic [15:0] d_m_data; logic d_m_valid, d_m_ready, d_m_last, d_err;
    logic [31:0] c_m_data; logic c_m_valid, c_m_ready, c_m_last, c_err;

    // bench generators (mode 3); in the other modes the UART drives the cores
    logic [15:0] g_a_data; logic g_a_valid;
    logic [31:0] g_b_data; logic g_b_valid;
    logic [31:0] rep_data; logic rep_valid, bench_busy;
    wire  [15:0] c_s_data  = bench ? g_a_data  : pk_word[15:0];
    wire         c_s_valid = bench ? g_a_valid : (pk_valid & mode);
    wire  [31:0] d_s_data  = bench ? g_b_data  : pk_word;
    wire         d_s_valid = bench ? g_b_valid : (pk_valid & dec);

    nanokv_bench u_bench (
        .clk(sys_clk), .rst_n(core_rst_n),
        .start(bench & rx_valid), .units(rx_byte),
        .a_data(g_a_data), .a_valid(g_a_valid), .a_ready(c_s_ready),
        .a_m_data(c_m_data), .a_m_valid(c_m_valid),
        .b_data(g_b_data), .b_valid(g_b_valid), .b_ready(d_s_ready),
        .b_m_data(d_m_data), .b_m_valid(d_m_valid),
        .c_err(c_err), .d_err(d_err), .busy(bench_busy),
        .rep_data(rep_data), .rep_valid(rep_valid), .rep_take(ser_idle & bench));

    kv_cache_decompressor u_decomp (
        .clk(sys_clk), .rst_n(core_rst_n),
        .s_axis_tdata(d_s_data), .s_axis_tvalid(d_s_valid), .s_axis_tready(d_s_ready), .s_axis_tlast(1'b0),
        .m_axis_tdata(d_m_data), .m_axis_tvalid(d_m_valid), .m_axis_tready(d_m_ready), .m_axis_tlast(d_m_last),
        .frame_err(d_err));

    kv_cache_compressor u_comp (
        .clk(sys_clk), .rst_n(core_rst_n),
        .s_axis_tdata(c_s_data), .s_axis_tvalid(c_s_valid), .s_axis_tready(c_s_ready), .s_axis_tlast(1'b0),
        .m_axis_tdata(c_m_data), .m_axis_tvalid(c_m_valid), .m_axis_tready(c_m_ready), .m_axis_tlast(c_m_last),
        .frame_err(c_err));

    // ---------------- output serializer -> UART TX (little endian) ---------------
    logic [31:0] ser; logic [2:0] ser_left; logic tx_busy, tx_start;
    assign ser_idle  = (ser_left == 3'd0);
    assign d_m_ready = bench | (ser_idle & dec);
    assign c_m_ready = bench | (ser_idle & mode);
    assign tx_start  = ~ser_idle & ~tx_busy;
    always_ff @(posedge sys_clk) begin
        if (!core_rst_n) ser_left <= 3'd0;
        else if (ser_idle) begin
            if (d_m_valid &&  dec) begin ser <= {16'd0, d_m_data};      ser_left <= 3'd2; end
            if (c_m_valid &&  mode) begin ser <= c_m_data;               ser_left <= 3'd4; end
            if (pk_valid  &&  echo) begin ser <= {16'd0, pk_word[15:0]}; ser_left <= 3'd2; end
            if (rep_valid && bench) begin ser <= rep_data;               ser_left <= 3'd4; end
        end else if (tx_start) begin
            ser <= {8'd0, ser[31:8]}; ser_left <= ser_left - 3'd1;
        end
    end
    uart_tx #(.CLKS_PER_BIT(CPB)) u_tx (.clk(sys_clk), .rst_n, .data(ser[7:0]), .start(tx_start),
                                        .busy(tx_busy), .tx(uart_tx));

    // ---------------- LEDs ---------------------------------------------------
    logic [21:0] act = 22'd0; logic [24:0] hb = 25'd0;
    always_ff @(posedge sys_clk) begin
        hb  <= hb + 1'b1;
        act <= (rx_valid | bench_busy) ? '1 : (act != 0 ? act - 1'b1 : act);
    end
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused = d_m_last | c_m_last;
    /* verilator lint_on UNUSEDSIGNAL */
    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_hb = hb[24];
    /* verilator lint_on UNUSEDSIGNAL */
    assign led = ~{echo | bench, act != 0, overrun, c_err, d_err, mode | bench};
endmodule

// =============================================================================
// nanokv_bench: on-chip throughput test (mode 3, LED0 and LED5 on)
// -----------------------------------------------------------------------------
// A start command (one UART byte U) runs two independent tests at the same time:
//   A  pattern generator -> compressor   -> sink (tready = 1)
//   B  frame generator   -> decompressor -> sink (tready = 1)
// with N = U * 1024 blocks each (U = 0 means 256), so N * 64 values per core.
// The generators offer data every clock; the sinks never stall. Each test counts
// the clocks from the start until its last output word and the clocks its
// generator was held off by s_axis_tready = 0, and keeps a Fletcher-style sum
// (s1 += w; s2 += s1_old, mod 2^32) of every output word so the host can check
// the outputs bit-exactly against scale_calculator.py.
//   A value i : h = xs(i), blk = i / 64, b = blk[0]
//               x = {h[31], 1'b0, b, ~b, h[11:10], h[9:0]}    (FP16, |x| in [2^-11, 2^-4) or [2^-7, 2^0))
//   B word  j : h = xs(j ^ 32'h9E3779B9); word 0 of each frame is
//               {h[31], 2'b01, h[28:16], 1'b0, 2'b01, h[12:0]} = {zp, scale}, words 1..8 = h
//   xs(a) = xorshift32: a ^= a << 13; a ^= a >> 17; a ^= a << 5
// Report: 11 little-endian 32-bit words
//   0 magic "NKVB"  1 N  2 A clocks  3 A stall clocks  4 A s1  5 A s2
//   6 B clocks  7 B stall clocks  8 B s1  9 B s2  10 {30'd0, c_err, d_err}
// Coding: plain registers, one always block per register, no memories.
// =============================================================================
/* verilator lint_off DECLFILENAME */
module nanokv_bench (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,               // 1-clock pulse, ignored while busy
    input  logic [7:0]  units,
    output logic [15:0] a_data,              // -> compressor s_axis
    output logic        a_valid,
    input  logic        a_ready,
    input  logic [31:0] a_m_data,            // <- compressor m_axis (ready = 1)
    input  logic        a_m_valid,
    output logic [31:0] b_data,              // -> decompressor s_axis
    output logic        b_valid,
    input  logic        b_ready,
    input  logic [15:0] b_m_data,            // <- decompressor m_axis (ready = 1)
    input  logic        b_m_valid,
    input  logic        c_err,
    input  logic        d_err,
    output logic        busy,                // run or report in progress
    output logic [31:0] rep_data,
    output logic        rep_valid,
    input  logic        rep_take
);
    // ---------------- run length -------------------------------------------
    wire        uz   = (units == 8'd0);
    wire [31:0] nblk = {13'd0, uz, units, 10'd0};
    wire        go   = start & ~busy;

    logic [31:0] r_nb, r_n64, r_n9, r_n64m1, r_n9m1;
    always_ff @(posedge clk) if (go) r_nb    <= nblk;
    always_ff @(posedge clk) if (go) r_n64   <= {nblk[25:0], 6'd0};
    always_ff @(posedge clk) if (go) r_n9    <= {nblk[28:0], 3'd0} + nblk;
    always_ff @(posedge clk) if (go) r_n64m1 <= {nblk[25:0], 6'd0} - 32'd1;
    always_ff @(posedge clk) if (go) r_n9m1  <= {nblk[28:0], 3'd0} + nblk - 32'd1;

    // ---------------- test A: generator -> compressor ----------------------
    logic        a_run;
    logic [31:0] a_icnt, a_ocnt, a_cyc, a_stall, a_s1, a_s2;
    wire a_fire  = a_valid & a_ready;
    wire a_mfire = a_run & a_m_valid;
    wire a_end   = a_mfire & (a_ocnt == r_n9m1);
    assign a_valid = a_run & (a_icnt != r_n64);

    wire [31:0] a_x1 = a_icnt ^ {a_icnt[18:0], 13'd0};
    wire [31:0] a_x2 = a_x1 ^ {17'd0, a_x1[31:17]};
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] a_h  = a_x2 ^ {a_x2[26:0], 5'd0};
    /* verilator lint_on UNUSEDSIGNAL */
    wire        a_b  = a_icnt[6];
    assign a_data = {a_h[31], 1'b0, a_b, ~a_b, a_h[11:10], a_h[9:0]};

    always_ff @(posedge clk)
        if (!rst_n)      a_run <= 1'b0;
        else if (go)     a_run <= 1'b1;
        else if (a_end)  a_run <= 1'b0;
    always_ff @(posedge clk)
        if (go) a_icnt <= 32'd0; else if (a_fire) a_icnt <= a_icnt + 32'd1;
    always_ff @(posedge clk)
        if (go) a_ocnt <= 32'd0; else if (a_mfire) a_ocnt <= a_ocnt + 32'd1;
    always_ff @(posedge clk)
        if (go) a_cyc <= 32'd0; else if (a_run) a_cyc <= a_cyc + 32'd1;
    always_ff @(posedge clk)
        if (go) a_stall <= 32'd0; else if (a_valid && !a_ready) a_stall <= a_stall + 32'd1;
    always_ff @(posedge clk)
        if (go) a_s1 <= 32'd0; else if (a_mfire) a_s1 <= a_s1 + a_m_data;
    always_ff @(posedge clk)
        if (go) a_s2 <= 32'd0; else if (a_mfire) a_s2 <= a_s2 + a_s1;

    // ---------------- test B: frame generator -> decompressor --------------
    logic        b_run;
    logic [31:0] b_icnt, b_ocnt, b_cyc, b_stall, b_s1, b_s2;
    logic [3:0]  b_k;                       // word index in frame, 0..8
    wire b_fire  = b_valid & b_ready;
    wire b_mfire = b_run & b_m_valid;
    wire b_end   = b_mfire & (b_ocnt == r_n64m1);
    assign b_valid = b_run & (b_icnt != r_n9);

    wire [31:0] b_x0 = b_icnt ^ 32'h9E3779B9;
    wire [31:0] b_x1 = b_x0 ^ {b_x0[18:0], 13'd0};
    wire [31:0] b_x2 = b_x1 ^ {17'd0, b_x1[31:17]};
    wire [31:0] b_h  = b_x2 ^ {b_x2[26:0], 5'd0};
    assign b_data = (b_k == 4'd0) ? {b_h[31], 2'b01, b_h[28:16], 1'b0, 2'b01, b_h[12:0]} : b_h;

    always_ff @(posedge clk)
        if (!rst_n)      b_run <= 1'b0;
        else if (go)     b_run <= 1'b1;
        else if (b_end)  b_run <= 1'b0;
    always_ff @(posedge clk)
        if (go) b_icnt <= 32'd0; else if (b_fire) b_icnt <= b_icnt + 32'd1;
    always_ff @(posedge clk)
        if (go) b_k <= 4'd0; else if (b_fire) b_k <= (b_k == 4'd8) ? 4'd0 : b_k + 4'd1;
    always_ff @(posedge clk)
        if (go) b_ocnt <= 32'd0; else if (b_mfire) b_ocnt <= b_ocnt + 32'd1;
    always_ff @(posedge clk)
        if (go) b_cyc <= 32'd0; else if (b_run) b_cyc <= b_cyc + 32'd1;
    always_ff @(posedge clk)
        if (go) b_stall <= 32'd0; else if (b_valid && !b_ready) b_stall <= b_stall + 32'd1;
    always_ff @(posedge clk)
        if (go) b_s1 <= 32'd0; else if (b_mfire) b_s1 <= b_s1 + {16'd0, b_m_data};
    always_ff @(posedge clk)
        if (go) b_s2 <= 32'd0; else if (b_mfire) b_s2 <= b_s2 + b_s1;

    // ---------------- control and report -----------------------------------
    logic       run_any;                    // a run is in progress
    logic [3:0] rep_left;
    logic [351:0] rep;
    wire done = run_any & ~a_run & ~b_run;
    wire take = rep_take & rep_valid;
    assign rep_valid = (rep_left != 4'd0);
    assign rep_data  = rep[31:0];
    assign busy      = run_any | rep_valid;

    always_ff @(posedge clk)
        if (!rst_n)     run_any <= 1'b0;
        else if (go)    run_any <= 1'b1;
        else if (done)  run_any <= 1'b0;
    always_ff @(posedge clk)
        if (!rst_n)     rep_left <= 4'd0;
        else if (done)  rep_left <= 4'd11;
        else if (take)  rep_left <= rep_left - 4'd1;
    always_ff @(posedge clk)
        if (done) rep <= {30'd0, c_err, d_err, b_s2, b_s1, b_stall, b_cyc,
                          a_s2, a_s1, a_stall, a_cyc, r_nb, 32'h42564B4E};
        else if (take) rep <= {32'd0, rep[351:32]};
endmodule
