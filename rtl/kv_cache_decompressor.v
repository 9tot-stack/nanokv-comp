// =============================================================================
// NanoKV-Comp :: kv_cache_decompressor   (asym64: zero-point INT4, 64-value blocks)
// -----------------------------------------------------------------------------
// INT4 (asymmetric, one FP16 scale + one FP16 zero-point per 64 values) -> FP16.
//
// Input  : AXI4-Stream, 32-bit. One block = one 9-word frame:
//            word 0      : {zp[15:0], scale[15:0]}          (FP16, FP16)
//            word 1..8   : 64 x UINT4 q, value 8k+j in bits [4j+3:4j] of word 1+k
//          = 36 bytes per 64 values (4.5 bits/value, 3.56x vs FP16).
//          s_axis_tlast is optional; if used it must be on word 8. It is
//          forwarded to m_axis_tlast on the frame's last output value.
// Output : AXI4-Stream, 16-bit, one FP16 value per clock (values 0..63).
//
// Math   : y = fp16_rne(q * scale + zp), q in 0..15, computed exactly and rounded
//          once (round to nearest even). Bit-exact with dequantize_blocks() in
//          sw/scale_calculator.py. Rules:
//            * overflow saturates to +/-65504, an exact zero result is +0
//            * q == 0, or a zero/subnormal scale (flushed to 0): y = zp (-0 -> +0)
//            * Inf/NaN scale or zero-point: canonical qNaN 0x7E00 for the block
//          A negative scale is handled (the compressor never makes one).
// Datapath: P = q * Ms (shift/add, no DSP), then a small FP adder: normalise P
//          and Z, swap so |A| >= |B|, align B in a 20-bit window with a sticky
//          bit, add/sub, LZD (limited so subnormal results come out right), RNE.
//
// Pipeline: 11 register stages, one stall enable  adv = !m_tvalid | m_tready.
// Throughput: 1 value/clk while frames keep coming (>= 9 input words per 64
// output clocks; a 2-slot ping-pong buffer hides the frame load time).
//
// Coding: SystemVerilog-2012 subset (logic, always_ff/comb), no functions,
// no loops, no signed arithmetic, no block-local variables. In Gowin EDA set
// Synthesize > Verilog Language = SystemVerilog 2017. The buffer is inferred
// and maps to one BSRAM via syn_ramstyle.
// =============================================================================
module kv_cache_decompressor (
    input  logic        clk,
    input  logic        rst_n,         // synchronous, active low

    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,

    output logic [15:0] m_axis_tdata,
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic        m_axis_tlast,

    output logic        frame_err      // sticky: tlast seen before word 8
);
    // ------------------------------------------------------------------
    // Frame buffer: 2 slots x 8 data words (BSRAM) + 2 header words (FF)
    // ------------------------------------------------------------------
    (* syn_ramstyle = "block_ram" *)
    logic [31:0] dmem [0:15];
    logic [31:0] hdr_q0, hdr_q1;       // {zp, scale} per slot, plain registers (no RAM inference)
    logic [1:0]  full;                 // slot holds a complete frame
    logic [1:0]  slot_last;            // frame ended with s_axis_tlast

    // ---------------- write side ----------------
    logic       wslot;
    logic [3:0] wcnt;                  // 0 = header, 1..8 = data words

    assign s_axis_tready = ~full[wslot];
    wire   wr_fire   = s_axis_tvalid & s_axis_tready;
    wire   wr_header = (wcnt == 4'd0);
    wire   wr_done   = wr_fire & (wcnt == 4'd8);
    wire [2:0] waddr_lo = 3'(wcnt - 4'd1);

    always_ff @(posedge clk)
        if (wr_fire && !wr_header)
            dmem[{wslot, waddr_lo}] <= s_axis_tdata;

    always_ff @(posedge clk) begin
        if (wr_fire && wr_header && !wslot) hdr_q0 <= s_axis_tdata;
        if (wr_fire && wr_header &&  wslot) hdr_q1 <= s_axis_tdata;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wslot     <= 1'b0;
            wcnt      <= 4'd0;
            frame_err <= 1'b0;
        end else if (wr_fire) begin
            if (wr_done) begin
                wcnt  <= 4'd0;
                wslot <= ~wslot;
            end else if (s_axis_tlast) begin
                wcnt      <= 4'd0;     // resync on early tlast, drop partial
                frame_err <= 1'b1;
            end else begin
                wcnt <= wcnt + 4'd1;
            end
        end
    end

    // ---------------- read side / pipeline control ----------------
    logic       rslot;
    logic [5:0] ridx;                  // value index in frame, 0..63
    logic [11:1] v;                    // stage valid bits, v[11] = output valid

    wire adv     = ~v[11] | m_axis_tready;  // whole pipe moves together
    wire rd_fire = adv & full[rslot];
    wire rd_done = rd_fire & (ridx == 6'd63);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            full      <= 2'b00;
            slot_last <= 2'b00;
            rslot     <= 1'b0;
            ridx      <= 6'd0;
        end else begin
            if (wr_done) begin
                full[wslot]      <= 1'b1;
                slot_last[wslot] <= s_axis_tlast;
            end
            if (rd_fire) begin
                ridx <= ridx + 6'd1;
                if (rd_done) begin
                    full[rslot] <= 1'b0;   // wslot != rslot whenever both fire
                    rslot       <= ~rslot;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) v <= '0;
        else if (adv) v <= {v[10:1], rd_fire};
    end

    // Signals that travel down the whole pipe: tlast, special (NaN), bypass value.
    // (separate registers, one per stage: no vector is driven from more than one always block)
    logic lst_1, lst_2, lst_3, lst_4, lst_5, lst_6, lst_7, lst_8, lst_9, lst_10, lst_11;
    logic spc_2, spc_3, spc_4, spc_5, spc_6, spc_7, spc_8, spc_9, spc_10;

    // ================= S1: BSRAM read (registered, CE = adv) =================
    logic [31:0] s1_word;
    logic [2:0]  s1_sel;
    logic [31:0] s1_hdr;

    always_ff @(posedge clk)
        if (adv)
            s1_word <= dmem[{rslot, ridx[5:3]}];

    always_ff @(posedge clk)
        if (adv) begin
            s1_sel  <= ridx[2:0];
            s1_hdr  <= rslot ? hdr_q1 : hdr_q0;
            lst_1  <= rd_done & slot_last[rslot];
        end

    // ================= S2: nibble select, header decode, Z normalise =========
    wire [15:0] h_s = s1_hdr[15:0];
    wire [15:0] h_z = s1_hdr[31:16];
    wire [4:0]  h_es = h_s[14:10];
    wire [4:0]  h_ez = h_z[14:10];
    wire [10:0] h_mz = {(h_ez != 5'd0), h_z[9:0]};

    logic [3:0] h_lz;                  // leading zeros of the 11-bit Z mantissa
    always_comb begin
        casez (h_mz)
            11'b1??????????: h_lz = 4'd0;
            11'b01?????????: h_lz = 4'd1;
            11'b001????????: h_lz = 4'd2;
            11'b0001???????: h_lz = 4'd3;
            11'b00001??????: h_lz = 4'd4;
            11'b000001?????: h_lz = 4'd5;
            11'b0000001????: h_lz = 4'd6;
            11'b00000001???: h_lz = 4'd7;
            11'b000000001??: h_lz = 4'd8;
            11'b0000000001?: h_lz = 4'd9;
            default:         h_lz = 4'd10;   // 1 or 0
        endcase
    end
    wire [4:0] h_ez1 = (h_ez == 5'd0) ? 5'd1 : h_ez;

    logic [3:0]  s2_q;
    logic [10:0] s2_ms;
    logic [4:0]  s2_es;
    logic        s2_ss, s2_sz, s2_ftz;
    logic [10:0] s2_zn;                // normalised Z mantissa, MSB at bit 10
    logic [5:0]  s2_ezb;               // biased: Z = (zn << 4) * 2^(ezb - 41)
    logic [15:0] s2_zp;                // bypass value (-0 -> +0)

    always_ff @(posedge clk)
        if (adv) begin
            s2_q   <= s1_word[{s1_sel, 2'b00} +: 4];
            s2_ms  <= {1'b1, h_s[9:0]};
            s2_es  <= h_es;
            s2_ss  <= h_s[15];
            s2_sz  <= h_z[15];
            s2_ftz <= (h_es == 5'd0);
            s2_zn  <= h_mz << h_lz;
            s2_ezb <= (h_z[14:0] == 15'd0) ? 6'd0 : (6'(h_ez1) + 6'd12 - 6'(h_lz));
            s2_zp  <= (h_z == 16'h8000) ? 16'h0000 : h_z;
            spc_2 <= (h_es == 5'h1F) | (h_ez == 5'h1F);
            lst_2 <= lst_1;
        end

    // ================= S3: partial products q * Ms ===========================
    logic [13:0] s3_pa;                // q[0]*M + q[1]*2M
    logic [14:0] s3_pb;                // q[2]*4M + q[3]*8M
    logic [4:0]  s3_es;
    logic        s3_ss, s3_sz, s3_pz;
    logic [10:0] s3_zn;
    logic [5:0]  s3_ezb;
    logic [15:0] s3_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s3_pa  <= (s2_q[0] ? {3'd0, s2_ms} : 14'd0) + (s2_q[1] ? {2'd0, s2_ms, 1'b0} : 14'd0);
            s3_pb  <= (s2_q[2] ? {2'd0, s2_ms, 2'b0} : 15'd0) + (s2_q[3] ? {1'b0, s2_ms, 3'b0} : 15'd0);
            s3_pz  <= s2_ftz | (s2_q == 4'd0);
            s3_es  <= s2_es;
            s3_ss  <= s2_ss; s3_sz <= s2_sz;
            s3_zn  <= s2_zn; s3_ezb <= s2_ezb; s3_zp <= s2_zp;
            spc_3 <= spc_2; lst_3 <= lst_2;
        end

    // ================= S4: P = q * Ms (15 bits, >= 1024 unless P == 0) =======
    logic [14:0] s4_p;
    logic [4:0]  s4_es;
    logic        s4_ss, s4_sz, s4_pz;
    logic [10:0] s4_zn;
    logic [5:0]  s4_ezb;
    logic [15:0] s4_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s4_p   <= {1'b0, s3_pa} + s3_pb;
            s4_es  <= s3_es;
            s4_ss  <= s3_ss; s4_sz <= s3_sz; s4_pz <= s3_pz;
            s4_zn  <= s3_zn; s4_ezb <= s3_ezb; s4_zp <= s3_zp;
            spc_4 <= spc_3; lst_4 <= lst_3;
        end

    // ================= S5: normalise P (MSB at bit 14) =======================
    logic [2:0] lp;
    always_comb begin
        if      (s4_p[14]) lp = 3'd0;
        else if (s4_p[13]) lp = 3'd1;
        else if (s4_p[12]) lp = 3'd2;
        else if (s4_p[11]) lp = 3'd3;
        else               lp = 3'd4;
    end

    logic [14:0] s5_pn, s5_zw;
    logic [5:0]  s5_epb, s5_ezb;       // P = pn * 2^(epb - 41)
    logic        s5_ss, s5_sz, s5_pz;
    logic [15:0] s5_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s5_pn  <= s4_p << lp;
            s5_epb <= 6'(s4_es) + 6'd16 - 6'(lp);
            s5_zw  <= {s4_zn, 4'b0000};
            s5_ezb <= s4_ezb;
            s5_ss  <= s4_ss; s5_sz <= s4_sz; s5_pz <= s4_pz; s5_zp <= s4_zp;
            spc_5 <= spc_4; lst_5 <= lst_4;
        end

    // ================= S6: swap so |A| >= |B|, exponent difference ===========
    wire zbig = {s5_ezb, s5_zw} > {s5_epb, s5_pn};

    logic [14:0] s6_a, s6_b;
    logic [5:0]  s6_ea, s6_d;
    logic        s6_sa, s6_sub, s6_pz;
    logic [15:0] s6_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s6_a   <= zbig ? s5_zw  : s5_pn;
            s6_b   <= zbig ? s5_pn  : s5_zw;
            s6_ea  <= zbig ? s5_ezb : s5_epb;
            s6_d   <= zbig ? (s5_ezb - s5_epb) : (s5_epb - s5_ezb);
            s6_sa  <= zbig ? s5_sz : s5_ss;
            s6_sub <= s5_sz ^ s5_ss;
            s6_pz  <= s5_pz; s6_zp <= s5_zp;
            spc_6 <= spc_5; lst_6 <= lst_5;
        end

    // ================= S7: align B in the window, sticky bit =================
    // Window: A at bits 18..4 ({A, 4'b0}); B shifted right by d; bit 0 of the
    // result also holds the OR of every bit shifted below it.
    wire [18:0] bw    = {s6_b, 4'b0000};
    wire        dbig  = (s6_d >= 6'd20);
    wire [4:0]  d5    = s6_d[4:0];
    wire [18:0] bsh   = bw >> d5;
    wire [18:0] dmask = ~(19'h7FFFF << d5);           // ones below bit d
    wire        lost  = dbig ? (s6_b != 15'd0) : ((bw & dmask) != 19'd0);
    wire [18:0] bt    = dbig ? {18'd0, lost} : {bsh[18:1], bsh[0] | lost};

    logic [18:0] s7_aw, s7_bt;
    logic [5:0]  s7_ea;
    logic        s7_sa, s7_sub, s7_pz;
    logic [15:0] s7_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s7_aw  <= {s6_a, 4'b0000};
            s7_bt  <= bt;
            s7_ea  <= s6_ea;
            s7_sa  <= s6_sa; s7_sub <= s6_sub; s7_pz <= s6_pz; s7_zp <= s6_zp;
            spc_7 <= spc_6; lst_7 <= lst_6;
        end

    // ================= S8: add / subtract (|A| >= |B|, so R >= 0) ============
    logic [19:0] s8_r;
    logic [5:0]  s8_lim;               // largest left shift that keeps exp >= 1
    logic        s8_sa, s8_pz;
    logic [15:0] s8_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s8_r   <= s7_sub ? ({1'b0, s7_aw} - {1'b0, s7_bt}) : ({1'b0, s7_aw} + {1'b0, s7_bt});
            s8_lim <= s7_ea - 6'd12;
            s8_sa  <= s7_sa; s8_pz <= s7_pz; s8_zp <= s7_zp;
            spc_8 <= spc_7; lst_8 <= lst_7;
        end

    // ================= S9: leading zero count ================================
    logic [4:0] lzc;
    always_comb begin
        casez (s8_r)
            20'b1???????????????????: lzc = 5'd0;
            20'b01??????????????????: lzc = 5'd1;
            20'b001?????????????????: lzc = 5'd2;
            20'b0001????????????????: lzc = 5'd3;
            20'b00001???????????????: lzc = 5'd4;
            20'b000001??????????????: lzc = 5'd5;
            20'b0000001?????????????: lzc = 5'd6;
            20'b00000001????????????: lzc = 5'd7;
            20'b000000001???????????: lzc = 5'd8;
            20'b0000000001??????????: lzc = 5'd9;
            20'b00000000001?????????: lzc = 5'd10;
            20'b000000000001????????: lzc = 5'd11;
            20'b0000000000001???????: lzc = 5'd12;
            20'b00000000000001??????: lzc = 5'd13;
            20'b000000000000001?????: lzc = 5'd14;
            20'b0000000000000001????: lzc = 5'd15;
            20'b00000000000000001???: lzc = 5'd16;
            20'b000000000000000001??: lzc = 5'd17;
            20'b0000000000000000001?: lzc = 5'd18;
            default:                  lzc = 5'd19;
        endcase
    end

    logic [19:0] s9_r;
    logic [4:0]  s9_lzc;
    logic [5:0]  s9_lim;
    logic        s9_sa, s9_pz, s9_rz;
    logic [15:0] s9_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s9_r   <= s8_r;
            s9_lzc <= lzc;
            s9_lim <= s8_lim;
            s9_rz  <= (s8_r == 20'd0);
            s9_sa  <= s8_sa; s9_pz <= s8_pz; s9_zp <= s8_zp;
            spc_9 <= spc_8; lst_9 <= lst_8;
        end

    // ================= S10: normalise (subnormal-limited shift) ==============
    wire [5:0] sh = ({1'b0, s9_lzc} > s9_lim) ? s9_lim : {1'b0, s9_lzc};

    logic [19:0] s10_rn;
    logic [5:0]  s10_eb;               // biased exponent - 1 (hidden bit adds 1)
    logic        s10_sa, s10_pz, s10_rz;
    logic [15:0] s10_zp;

    always_ff @(posedge clk)
        if (adv) begin
            s10_rn  <= s9_r << sh[4:0];
            s10_eb  <= s9_lim - sh;
            s10_sa  <= s9_sa; s10_pz <= s9_pz; s10_rz <= s9_rz; s10_zp <= s9_zp;
            spc_10 <= spc_9; lst_10 <= lst_9;
        end

    // ================= S11: round to nearest even, saturate, output ==========
    wire        g_bit = s10_rn[8];
    wire        st_bit = (s10_rn[7:0] != 8'd0);
    wire        rnd   = g_bit & (st_bit | s10_rn[9]);
    wire [16:0] mag   = {1'b0, s10_eb, 10'd0} + {6'd0, s10_rn[19:9]} + {16'd0, rnd};
    wire [14:0] mag_s = (mag >= 17'h07C00) ? 15'h7BFF : mag[14:0];

    logic [15:0] y;
    always_comb begin
        if (spc_10)      y = 16'h7E00;
        else if (s10_pz)  y = s10_zp;
        else if (s10_rz)  y = 16'h0000;
        else              y = {s10_sa, mag_s};
    end

    always_ff @(posedge clk)
        if (adv) begin
            m_axis_tdata <= y;
            lst_11      <= lst_10 & v[10];
        end

    assign m_axis_tvalid = v[11];
    assign m_axis_tlast  = lst_11;

endmodule
