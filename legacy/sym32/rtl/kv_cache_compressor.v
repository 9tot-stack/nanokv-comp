// =============================================================================
// NanoKV-Comp :: kv_cache_compressor   (rev 2: Gowin-safe, deep pipeline)
// -----------------------------------------------------------------------------
// FP16 -> INT4 symmetric quantizer producing the frame format consumed by
// kv_cache_decompressor (see DESIGN.md section 2):
//   word 0   {scale_B, scale_A}   word 1..4 block A   word 5..8 block B
//
// Per 32-value block:
//   absmax = max |x|                    (Inf/NaN inputs are clamped to +/-65504)
//   scale  = fp16_rne(absmax / 7)       exact integer divide, clamped to
//            [2^-14, 9352] (0x0400..0x7091): never subnormal, 7*scale finite;
//            absmax == 0 gives scale = 0 and all q = 0
//   q      = clamp(round_half_even(x / scale), -7, 7), done by comparing
//            2|x|/scale against the exact thresholds 2k+1 (no divider)
// Bit-exact with sw/scale_calculator.py and sim/tb_kv_decompressor.cpp.
//
// Rev 2 vs rev 1 (rev 1 failed on hardware in compress mode only):
//   * every pipeline stage is at most one carry chain or ~4 LUT levels deep
//     (rev 1 had an ~18-level scale stage, the likely 27 MHz timing failure)
//   * plain Verilog-2001 style inside the SV: no block-local variables, no
//     signed locals, no functions with loops, no enums
//
// Input  : AXI4-Stream 16-bit FP16. s_axis_tlast optional (must be on value 63).
// Output : AXI4-Stream 32-bit, 9 words per 64 values.
// No DSPs. One BSRAM (64 x 32, simple dual port).
// =============================================================================
/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off DECLFILENAME */
module kv_cache_compressor (
    input  logic        clk,
    input  logic        rst_n,

    input  logic [15:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,

    output logic [31:0] m_axis_tdata,
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic        m_axis_tlast,

    output logic        frame_err
);
    // =====================================================================
    // Input side: clamp Inf/NaN, pair values into 32-bit words, absmax
    // =====================================================================
    (* syn_ramstyle = "block_ram" *)
    logic [31:0] vmem [0:63];            // {slot, idx[5:1]} = {x[odd], x[even]}
    logic [15:0] xeven;

    logic       wslot;
    logic [5:0] widx;
    logic [14:0] amax;
    logic [1:0] busy;                    // slot captured, not yet drained
    logic [1:0] full;                    // slot ready for the packer
    logic [1:0] slot_last;
    logic       rslot;
    logic       rd_done;

    wire [15:0] xin = (s_axis_tdata[14:10] == 5'h1F) ? {s_axis_tdata[15], 15'h7BFF}
                                                     : s_axis_tdata;
    assign s_axis_tready = ~busy[wslot];
    wire in_fire = s_axis_tvalid & s_axis_tready;
    wire blk_end = in_fire & (widx[4:0] == 5'd31);
    wire frm_end = in_fire & (widx == 6'd63);
    wire [14:0] amax_n = (widx[4:0] == 5'd0)  ? xin[14:0] :
                         (xin[14:0] > amax)   ? xin[14:0] : amax;

    always_ff @(posedge clk)
        if (in_fire && !widx[0]) xeven <= xin;

    always_ff @(posedge clk)
        if (in_fire && widx[0]) vmem[{wslot, widx[5:1]}] <= {xin, xeven};

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wslot <= 1'b0; widx <= 6'd0; amax <= 15'd0;
            busy  <= 2'b00; slot_last <= 2'b00; frame_err <= 1'b0;
        end else begin
            if (in_fire) begin
                amax <= amax_n;
                if (frm_end) begin
                    widx <= 6'd0; wslot <= ~wslot;
                    busy[wslot]      <= 1'b1;
                    slot_last[wslot] <= s_axis_tlast;
                end else if (s_axis_tlast) begin
                    widx <= 6'd0; frame_err <= 1'b1;   // drop partial frame
                end else
                    widx <= widx + 6'd1;
            end
            if (rd_done) busy[rslot] <= 1'b0;
        end
    end

    // =====================================================================
    // Scale pipeline (runs once per block, 10 clocks):
    //   S0 capture absmax | D1..D6 divide {Ma,13'b0} by 7, 4 bits per stage
    //   N1 normalise / guard / sticky | N2 round | N3 clamp -> scale_q
    // Tag = {slot, block, exp[4:0], exp==0, absmax!=0} = 9 bits
    // =====================================================================
    logic        s0_v;
    logic [8:0]  s0_tag;
    logic [10:0] s0_m;

    always_ff @(posedge clk) begin
        if (!rst_n) s0_v <= 1'b0;
        else        s0_v <= blk_end;
    end
    always_ff @(posedge clk) begin
        s0_tag <= {wslot, widx[5], amax_n[14:10], (amax_n[14:10] == 5'd0), (amax_n != 15'd0)};
        s0_m   <= {1'b1, amax_n[9:0]};
    end

    wire [2:0]  dv_r [0:6];
    wire [23:0] dv_d [0:6];
    wire [23:0] dv_q [0:6];
    wire [8:0]  dv_t [0:6];
    wire        dv_v [0:6];
    assign dv_v[0] = s0_v;
    assign dv_r[0] = 3'd0;
    assign dv_d[0] = {s0_m, 13'd0};
    assign dv_q[0] = 24'd0;
    assign dv_t[0] = s0_tag;

    genvar gi;
    generate
        for (gi = 0; gi < 6; gi = gi + 1) begin : g_div
            nanokv_div7_stage #(.TW(9)) u_stage (
                .clk(clk), .rst_n(rst_n),
                .v_i(dv_v[gi]),   .r_i(dv_r[gi]),   .d_i(dv_d[gi]),   .q_i(dv_q[gi]),   .tag_i(dv_t[gi]),
                .v_o(dv_v[gi+1]), .r_o(dv_r[gi+1]), .d_o(dv_d[gi+1]), .q_o(dv_q[gi+1]), .tag_o(dv_t[gi+1]));
        end
    endgenerate

    // Q = floor(Ma * 2^13 / 7); MSB is bit 21 or 20 for a normal absmax.
    // Biased result exponent = e - 2 (MSB 21) or e - 3 (MSB 20); carried
    // here as e3 = exponent + 3 so no signed arithmetic is needed.
    wire [23:0] dq   = dv_q[6];
    wire        dmsb = dq[21];
    wire [9:0]  n1_fr_c  = dmsb ? dq[20:11] : dq[19:10];
    wire        n1_g_c   = dmsb ? dq[10]    : dq[9];
    wire        n1_st_c  = (dmsb ? (|dq[9:0]) : (|dq[8:0])) | (dv_r[6] != 3'd0);
    wire [5:0]  n1_e3_c  = {1'b0, dv_t[6][6:2]} + {5'd0, dmsb};

    logic       n1_v, n2_v, n3_v;
    logic [9:0] n1_fr;
    logic       n1_rnd;
    logic [5:0] n1_e3;
    logic [3:0] n1_tag, n2_tag;          // {slot, block, exp==0, absmax!=0}
    logic [10:0] n2_frr;
    logic [5:0]  n2_e3;
    logic [15:0] n3_scale;
    logic [1:0]  n3_sb;                  // {slot, block}

    always_ff @(posedge clk) begin
        if (!rst_n) begin n1_v <= 1'b0; n2_v <= 1'b0; n3_v <= 1'b0; end
        else begin n1_v <= dv_v[6]; n2_v <= n1_v; n3_v <= n2_v; end
    end

    // N1: select mantissa, round bit
    always_ff @(posedge clk) begin
        n1_fr  <= n1_fr_c;
        n1_rnd <= n1_g_c & (n1_st_c | n1_fr_c[0]);
        n1_e3  <= n1_e3_c;
        n1_tag <= {dv_t[6][8:7], dv_t[6][1:0]};
    end

    // N2: round (carry may bump the exponent)
    wire [10:0] n2_frr_c = {1'b0, n1_fr} + {10'd0, n1_rnd};
    always_ff @(posedge clk) begin
        n2_frr <= n2_frr_c;
        n2_e3  <= n1_e3 + {5'd0, n2_frr_c[10]};
        n2_tag <= n1_tag;
    end

    // N3: special cases and clamps
    wire [4:0]  n3_e_c   = 5'(n2_e3 - 6'd3);
    wire [14:0] n3_cand  = {n3_e_c, n2_frr[9:0]};
    wire        n3_small = n2_tag[1] | (n2_e3 <= 6'd3);       // subnormal absmax or result exp <= 0
    always_ff @(posedge clk) begin
        if (!n2_tag[0])                n3_scale <= 16'h0000;
        else if (n3_small)             n3_scale <= 16'h0400;  // 2^-14
        else if (n3_cand > 15'h7091)   n3_scale <= 16'h7091;  // 7*scale <= 65504
        else                           n3_scale <= {1'b0, n3_cand};
        n3_sb <= n2_tag[3:2];
    end

    logic [15:0] scale_q [0:3];          // {slot, block}
    always_ff @(posedge clk)
        if (n3_v) scale_q[n3_sb] <= n3_scale;

    always_ff @(posedge clk) begin
        if (!rst_n) full <= 2'b00;
        else begin
            if (n3_v && n3_sb[0]) full[n3_sb[1]] <= 1'b1;
            if (rd_done)          full[rslot]    <= 1'b0;
        end
    end

    // =====================================================================
    // Packer: header, then 64 values -> 8 words. One stall enable (adv).
    //   R1 BSRAM | RA select x, thresholds 1..9 | RB align, thresholds 11, 13
    //   RC 7 compares | RD count + sign | R3 pack / output register
    // =====================================================================
    localparam logic [1:0] ST_IDLE = 2'd0, ST_HDR = 2'd1, ST_QNT = 2'd2, ST_DRAIN = 2'd3;
    logic [1:0] st;
    logic [5:0] ridx;
    wire adv      = ~m_axis_tvalid | m_axis_tready;
    wire hdr_fire = (st == ST_HDR) & adv;
    wire rd_fire  = (st == ST_QNT) & adv;
    assign rd_done = rd_fire & (ridx == 6'd63);

    logic r1_v, ra_v, rb_v, rc_v, rd_v;
    wire  pipe_busy = r1_v | ra_v | rb_v | rc_v | rd_v;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st <= ST_IDLE; rslot <= 1'b0; ridx <= 6'd0;
        end else begin
            case (st)
                ST_IDLE:  if (full[rslot]) st <= ST_HDR;
                ST_HDR:   if (hdr_fire) st <= ST_QNT;
                ST_QNT:   if (rd_fire) begin
                              ridx <= ridx + 6'd1;
                              if (ridx == 6'd63) begin st <= ST_DRAIN; rslot <= ~rslot; end
                          end
                default:  if (adv && !pipe_busy) st <= ST_IDLE;   // last word loaded
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            r1_v <= 1'b0; ra_v <= 1'b0; rb_v <= 1'b0; rc_v <= 1'b0; rd_v <= 1'b0;
        end else if (adv) begin
            r1_v <= rd_fire; ra_v <= r1_v; rb_v <= ra_v; rc_v <= rb_v; rd_v <= rc_v;
        end
    end

    // ---- R1: BSRAM read (registered, CE = adv) + per-value tags ----
    logic [31:0] r1_pair;
    logic        r1_odd;
    logic [15:0] r1_sc;
    logic [2:0]  r1_pos;
    logic        r1_tl;                  // value 63 of a frame that had tlast

    always_ff @(posedge clk)
        if (adv) r1_pair <= vmem[{rslot, ridx[5:1]}];

    always_ff @(posedge clk)
        if (adv) begin
            r1_odd <= ridx[0];
            r1_sc  <= scale_q[{rslot, ridx[5]}];
            r1_pos <= ridx[2:0];
            r1_tl  <= (ridx == 6'd63) & slot_last[rslot];
        end

    // ---- RA: pick the value; thresholds T = (2k+1) * Ms, first level ----
    wire [14:0] ms15 = {4'd0, 1'b1, r1_sc[9:0]};
    logic [15:0] ra_x;
    logic [4:0]  ra_es;
    logic        ra_sz;
    logic [14:0] ra_t1, ra_t3, ra_t5, ra_t7, ra_t9, ra_m8;
    logic [2:0]  ra_pos;
    logic        ra_tl;
    always_ff @(posedge clk)
        if (adv) begin
            ra_x   <= r1_odd ? r1_pair[31:16] : r1_pair[15:0];
            ra_es  <= r1_sc[14:10];
            ra_sz  <= (r1_sc[14:0] == 15'd0);
            ra_t1  <= ms15;
            ra_t3  <= ms15 + {ms15[13:0], 1'b0};
            ra_t5  <= ms15 + {ms15[12:0], 2'b0};
            ra_t7  <= {ms15[11:0], 3'b0} - ms15;
            ra_t9  <= {ms15[11:0], 3'b0} + ms15;
            ra_m8  <= {ms15[11:0], 3'b0};
            ra_pos <= r1_pos;
            ra_tl  <= r1_tl;
        end

    // ---- RB: V = Mx << d, d = Ex - Es + 1 (7-bit two's complement) ----
    wire [4:0]  rb_ex_c = (ra_x[14:10] == 5'd0) ? 5'd1 : ra_x[14:10];
    wire [10:0] rb_mx_c = {(ra_x[14:10] != 5'd0), ra_x[9:0]};
    wire [6:0]  rb_d_c  = {2'b00, rb_ex_c} + 7'd1 - {2'b00, ra_es};
    logic [14:0] rb_v15, rb_t1, rb_t3, rb_t5, rb_t7, rb_t9, rb_t11, rb_t13;
    logic        rb_zero, rb_sat, rb_sgn;
    logic [2:0]  rb_pos;
    logic        rb_tl;
    always_ff @(posedge clk)
        if (adv) begin
            rb_v15  <= {4'd0, rb_mx_c} << rb_d_c[2:0];
            rb_zero <= ra_sz | rb_d_c[6];                        // d < 0
            rb_sat  <= ~rb_d_c[6] & (rb_d_c[5:0] > 6'd4);        // d > 4
            rb_sgn  <= ra_x[15];
            rb_t1 <= ra_t1; rb_t3 <= ra_t3; rb_t5 <= ra_t5; rb_t7 <= ra_t7; rb_t9 <= ra_t9;
            rb_t11  <= ra_m8 + ra_t3;
            rb_t13  <= ra_m8 + ra_t5;
            rb_pos  <= ra_pos;
            rb_tl   <= ra_tl;
        end

    // ---- RC: compares. Even k strictly greater, odd k >= : round half to even ----
    logic [6:0] rc_c;
    logic       rc_zero, rc_sat, rc_sgn;
    logic [2:0] rc_pos;
    logic       rc_tl;
    always_ff @(posedge clk)
        if (adv) begin
            rc_c <= {rb_v15 >  rb_t13, rb_v15 >= rb_t11, rb_v15 >  rb_t9, rb_v15 >= rb_t7,
                     rb_v15 >  rb_t5,  rb_v15 >= rb_t3,  rb_v15 >  rb_t1};
            rc_zero <= rb_zero; rc_sat <= rb_sat; rc_sgn <= rb_sgn;
            rc_pos  <= rb_pos;  rc_tl  <= rb_tl;
        end

    // ---- RD: magnitude = number of thresholds passed, apply sign ----
    wire [2:0] rd_cnt_c = {2'b0, rc_c[0]} + {2'b0, rc_c[1]} + {2'b0, rc_c[2]} + {2'b0, rc_c[3]}
                        + {2'b0, rc_c[4]} + {2'b0, rc_c[5]} + {2'b0, rc_c[6]};
    wire [2:0] rd_mag_c = rc_zero ? 3'd0 : (rc_sat ? 3'd7 : rd_cnt_c);
    wire [3:0] rd_q_c   = rc_sgn ? (4'd0 - {1'b0, rd_mag_c}) : {1'b0, rd_mag_c};
    logic [3:0] rd_q;
    logic [2:0] rd_pos;
    logic       rd_tl;
    always_ff @(posedge clk)
        if (adv) begin
            rd_q   <= rd_q_c;
            rd_pos <= rc_pos;
            rd_tl  <= rc_tl;
        end

    // ---- R3: pack nibbles, drive the output register ----
    logic [27:0] acc;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
        end else if (adv) begin
            if (hdr_fire) begin
                m_axis_tdata  <= {scale_q[{rslot, 1'b1}], scale_q[{rslot, 1'b0}]};
                m_axis_tvalid <= 1'b1;
                m_axis_tlast  <= 1'b0;
            end else if (rd_v && rd_pos == 3'd7) begin
                m_axis_tdata  <= {rd_q, acc};
                m_axis_tvalid <= 1'b1;
                m_axis_tlast  <= rd_tl;
            end else
                m_axis_tvalid <= 1'b0;
        end
    end
    always_ff @(posedge clk)
        if (adv && rd_v && rd_pos != 3'd7)
            acc[{rd_pos, 2'b00} +: 4] <= rd_q;
endmodule

// -----------------------------------------------------------------------------
// 4 restoring-division steps by 7 per clock. d_i is the remaining dividend,
// MSB first; quotient bits are shifted into q.
// -----------------------------------------------------------------------------
module nanokv_div7_stage #(parameter int TW = 9) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          v_i,
    input  logic [2:0]    r_i,
    input  logic [23:0]   d_i,
    input  logic [23:0]   q_i,
    input  logic [TW-1:0] tag_i,
    output logic          v_o,
    output logic [2:0]    r_o,
    output logic [23:0]   d_o,
    output logic [23:0]   q_o,
    output logic [TW-1:0] tag_o
);
    wire [3:0] t0 = {r_i, d_i[23]};
    wire       g0 = (t0 >= 4'd7);
    wire [3:0] s0 = t0 - 4'd7;
    wire [2:0] r0 = g0 ? s0[2:0] : t0[2:0];
    wire [3:0] t1 = {r0, d_i[22]};
    wire       g1 = (t1 >= 4'd7);
    wire [3:0] s1 = t1 - 4'd7;
    wire [2:0] r1 = g1 ? s1[2:0] : t1[2:0];
    wire [3:0] t2 = {r1, d_i[21]};
    wire       g2 = (t2 >= 4'd7);
    wire [3:0] s2 = t2 - 4'd7;
    wire [2:0] r2 = g2 ? s2[2:0] : t2[2:0];
    wire [3:0] t3 = {r2, d_i[20]};
    wire       g3 = (t3 >= 4'd7);
    wire [3:0] s3 = t3 - 4'd7;
    wire [2:0] r3 = g3 ? s3[2:0] : t3[2:0];

    always_ff @(posedge clk) begin
        if (!rst_n) v_o <= 1'b0;
        else        v_o <= v_i;
    end
    always_ff @(posedge clk) begin
        r_o   <= r3;
        d_o   <= {d_i[19:0], 4'd0};
        q_o   <= {q_i[19:0], g0, g1, g2, g3};
        tag_o <= tag_i;
    end
endmodule
/* verilator lint_on DECLFILENAME */
/* verilator lint_on UNUSEDSIGNAL */
