// =============================================================================
// NanoKV-Comp :: kv_cache_compressor   (asym64: zero-point INT4, 64-value blocks)
// -----------------------------------------------------------------------------
// FP16 -> INT4 zero-point quantizer producing the frame format consumed by
// kv_cache_decompressor (see DESIGN.md section 2). One block = one frame:
//   word 0   {zp[15:0], scale[15:0]}      word 1..8   64 x UINT4 q
//
// Per 64-value block (bit-exact with quantize_blocks() in sw/scale_calculator.py):
//   x      Inf/NaN clamped to +/-65504, -0 -> +0
//   zp     = min(x)                         (FP16, stored as is)
//   scale  = fp16_rne((max - min) / 15)     exact: 42-bit fixed point, divide by 15,
//            raised to 2^-14 if smaller; 0 if max == min (then all q = 0)
//   q      = clamp(round_half_even((x - zp) / scale), 0, 15)
// q is found without a per-value divider: for k = 0..14 the engine computes the
// exact threshold t_k = zp + (k + 1/2) * scale and rounds it UP to FP16
// (strictly above t_k for even k, at or above for odd k: round half to even).
// q is then the number of thresholds x reaches, using 16-bit order-preserving
// key compares.
//
// Structure (blocks move in order through four stages):
//   FILL   64 values -> data slot (BSRAM, 4 slots), running min / max keys
//   ENGINE once per block, ~53 clocks: fp16->fixed, range, /15, scale,
//          15 thresholds through a shared fixed->fp16 rounding unit (4 stages)
//   PACK   64 compares -> header + 8 words, blocks back to back (two
//          threshold sets). One stall enable (adv).
// Throughput: 1 value/clk sustained (input bound).
//
// Input  : AXI4-Stream 16-bit FP16. s_axis_tlast optional (must be on value 63).
// Output : AXI4-Stream 32-bit, 9 words per 64 values.
// Coding : Gowin-safe SV subset (no functions, loops, signed, enums, block-local
//          variables); every stage is at most one carry chain or a mux tree.
// No DSPs. One BSRAM (128 x 32).
// =============================================================================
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
    // FILL: canonicalise, pair values into 32-bit words, min / max keys
    // =====================================================================
    (* syn_ramstyle = "block_ram" *)
    logic [31:0] vmem [0:127];           // {slot, idx[5:1]} = {x[odd], x[even]}
    logic [15:0] xeven;

    logic [1:0] wslot, rslot;
    logic [5:0] widx;
    logic [15:0] kmin, kmax;             // order-preserving keys
    logic [3:0] busy;                    // slot filled, not yet packed
    logic [3:0] slot_last;
    logic       mm_v;                    // min / max of a finished block waiting
    logic [15:0] mm_mn, mm_mx;           // ... as FP16 bits
    logic       rd_done;
    logic       pk_take;                 // packer takes thr_n / hdr_n this clock

    wire [15:0] xin = (s_axis_tdata[14:10] == 5'h1F) ? {s_axis_tdata[15], 15'h7BFF} :
                      ((s_axis_tdata == 16'h8000) ? 16'h0000 : s_axis_tdata);
    wire [15:0] kin = xin[15] ? ~xin : {1'b1, xin[14:0]};
    wire [15:0] kmin_n = ((widx == 6'd0) || (kin < kmin)) ? kin : kmin;
    wire [15:0] kmax_n = ((widx == 6'd0) || (kin > kmax)) ? kin : kmax;

    assign s_axis_tready = ~busy[wslot] & ~(mm_v & (widx == 6'd63));
    wire in_fire = s_axis_tvalid & s_axis_tready;
    wire frm_end = in_fire & (widx == 6'd63);
    logic e_take;                        // engine takes mm_* this clock

    always_ff @(posedge clk)
        if (in_fire && !widx[0]) xeven <= xin;

    always_ff @(posedge clk)
        if (in_fire && widx[0]) vmem[{wslot, widx[5:1]}] <= {xin, xeven};

    always_ff @(posedge clk)
        if (frm_end) begin
            mm_mn <= kmin_n[15] ? {1'b0, kmin_n[14:0]} : ~kmin_n;
            mm_mx <= kmax_n[15] ? {1'b0, kmax_n[14:0]} : ~kmax_n;
        end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wslot <= 2'd0; widx <= 6'd0; kmin <= 16'd0; kmax <= 16'd0;
            busy  <= 4'b0000; slot_last <= 4'b0000; frame_err <= 1'b0; mm_v <= 1'b0;
        end else begin
            if (e_take) mm_v <= 1'b0;
            if (in_fire) begin
                kmin <= kmin_n; kmax <= kmax_n;
                if (frm_end) begin
                    widx <= 6'd0; wslot <= wslot + 2'd1;
                    busy[wslot]      <= 1'b1;
                    slot_last[wslot] <= s_axis_tlast;
                    mm_v             <= 1'b1;
                end else if (s_axis_tlast) begin
                    widx <= 6'd0; frame_err <= 1'b1;   // drop partial frame
                end else
                    widx <= widx + 6'd1;
            end
            if (rd_done) busy[rslot] <= 1'b0;
        end
    end

    // =====================================================================
    // ENGINE: per-block scale and thresholds. Fixed point = signed integer
    // in units of 2^-25 (every FP16 value is exact, |v| < 2^42).
    // =====================================================================
    localparam logic [3:0] E_IDLE = 4'd0, E_CV0 = 4'd1, E_CV1 = 4'd2, E_CV2 = 4'd3,
                           E_RNG  = 4'd4, E_DIV = 4'd5, E_SC  = 4'd6, E_SCW = 4'd7,
                           E_FS0  = 4'd8, E_FS1 = 4'd9, E_TH  = 4'd10, E_THW = 4'd11;
    logic [3:0]  est;
    logic [4:0]  ecnt;
    logic [15:0] e_mn, e_mx, e_s;
    logic [42:0] fmx, fmn, acc, fs;
    logic        rng_z;
    logic [41:0] dv_d, dv_q;
    logic [3:0]  dv_r;
    logic        thr_v;                  // thr_n / hdr_n hold a finished block
    logic [15:0] thr_n [0:14];           // threshold keys, k = 0..14
    logic [31:0] hdr_n;
    logic        sz_n;                   // scale == 0
    logic [3:0]  tcnt;

    assign e_take = (est == E_IDLE) & mm_v & ~thr_v;

    // ---- shared fp16 -> fixed: magnitude shift (registered), then sign ----
    wire [15:0] hin    = (est == E_CV0) ? e_mx : ((est == E_CV1) ? e_mn : e_s);
    wire [4:0]  hin_e  = hin[14:10];
    wire [4:0]  hin_sh = (hin_e == 5'd0) ? 5'd1 : hin_e;
    logic [40:0] c_mag;
    logic        c_neg;
    always_ff @(posedge clk) begin
        c_mag <= {30'd0, (hin_e != 5'd0), hin[9:0]} << hin_sh;
        c_neg <= hin[15];
    end
    wire [42:0] c_fix = c_neg ? (43'd0 - {2'b00, c_mag}) : {2'b00, c_mag};

    // ---- divide by 15, two restoring steps per clock ----
    wire [4:0] dt0 = {dv_r, dv_d[41]};
    wire       dg0 = (dt0 >= 5'd15);
    wire [3:0] ds0 = 4'(dt0 - 5'd15);
    wire [3:0] dr0 = dg0 ? ds0 : dt0[3:0];
    wire [4:0] dt1 = {dr0, dv_d[40]};
    wire       dg1 = (dt1 >= 5'd15);
    wire [3:0] ds1 = 4'(dt1 - 5'd15);
    wire [3:0] dr1 = dg1 ? ds1 : dt1[3:0];

    // ---- shared fixed -> fp16 rounding unit (4 stages, see below) ----
    logic        cv_v, cv_thr;
    logic [42:0] cv_in;
    logic [1:0]  cv_mode;
    logic        cv_xst;
    logic        co_v, co_thr;
    logic [15:0] co_h;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            est <= E_IDLE; thr_v <= 1'b0; cv_v <= 1'b0;
        end else begin
            cv_v <= 1'b0;
            if (pk_take) thr_v <= 1'b0;
            case (est)
                E_IDLE: if (e_take) begin
                            e_mn <= mm_mn; e_mx <= mm_mx; est <= E_CV0;
                        end
                E_CV0:  est <= E_CV1;                      // c_mag <- |mx|
                E_CV1:  begin fmx <= c_fix; est <= E_CV2; end   // c_mag <- |mn|
                E_CV2:  begin fmn <= c_fix; est <= E_RNG; end
                E_RNG:  begin
                            dv_d  <= 42'(fmx - fmn);
                            rng_z <= (fmx == fmn);
                            dv_r  <= 4'd0; dv_q <= 42'd0; ecnt <= 5'd0;
                            est   <= E_DIV;
                        end
                E_DIV:  begin
                            dv_d <= {dv_d[39:0], 2'b00};
                            dv_q <= {dv_q[39:0], dg0, dg1};
                            dv_r <= dr1;
                            ecnt <= ecnt + 5'd1;
                            if (ecnt == 5'd20) est <= E_SC;
                        end
                E_SC:   begin                              // Q -> FP16, RNE, sticky = R != 0
                            cv_v <= 1'b1; cv_thr <= 1'b0; cv_in <= {1'b0, dv_q};
                            cv_mode <= 2'd0; cv_xst <= (dv_r != 4'd0);
                            est <= E_SCW;
                        end
                E_SCW:  if (co_v && !co_thr) begin
                            if (rng_z)                      e_s <= 16'h0000;
                            else if (dv_q[41:11] == 31'd0)  e_s <= 16'h0400;   // < 2^-14
                            else                            e_s <= co_h;
                            est <= E_FS0;
                        end
                E_FS0:  est <= E_FS1;                      // c_mag <- scale
                E_FS1:  begin
                            fs   <= {2'b00, c_mag};
                            acc  <= fmn + {3'b000, c_mag[40:1]};   // t_0 = zp + s/2
                            ecnt <= 5'd0; est <= E_TH;
                        end
                E_TH:   begin
                            cv_v <= 1'b1; cv_thr <= 1'b1; cv_in <= acc; cv_xst <= 1'b0;
                            cv_mode <= ecnt[0] ? 2'd1 : 2'd2;      // even k: strictly above
                            acc  <= acc + fs;
                            ecnt <= ecnt + 5'd1;
                            if (ecnt == 5'd14) est <= E_THW;
                        end
                default: if (tcnt == 4'd15) begin          // E_THW: all 15 collected
                            thr_v <= 1'b1;
                            hdr_n <= {e_mn, e_s};
                            sz_n  <= (e_s == 16'h0000);
                            est   <= E_IDLE;
                        end
            endcase
        end
    end

    // threshold keys shift in as they come out of the rounding unit
    always_ff @(posedge clk) begin
        if (!rst_n || est == E_FS1) tcnt <= 4'd0;
        else if (co_v && co_thr) tcnt <= tcnt + 4'd1;
    end
    always_ff @(posedge clk)
        if (co_v && co_thr) begin
            thr_n[0] <= thr_n[1];   thr_n[1] <= thr_n[2];   thr_n[2] <= thr_n[3];
            thr_n[3] <= thr_n[4];   thr_n[4] <= thr_n[5];   thr_n[5] <= thr_n[6];
            thr_n[6] <= thr_n[7];   thr_n[7] <= thr_n[8];   thr_n[8] <= thr_n[9];
            thr_n[9] <= thr_n[10];  thr_n[10] <= thr_n[11]; thr_n[11] <= thr_n[12];
            thr_n[12] <= thr_n[13]; thr_n[13] <= thr_n[14];
            thr_n[14] <= co_h[15] ? ~co_h : {1'b1, co_h[14:0]};
        end

    // ---- rounding unit: signed fixed (units 2^-25) -> FP16 ----
    // mode 0: round to nearest even (cv_xst = extra sticky)
    // mode 1: smallest FP16 >= t      mode 2: smallest FP16 > t
    // Ceil modes saturate at 0x7C00 (a threshold no finite input reaches).
    // C0: |t|
    logic        c0_v, c0_thr, c0_neg, c0_xst;
    logic [1:0]  c0_mode;
    logic [41:0] c0_a;
    always_ff @(posedge clk) begin
        c0_v <= cv_v & rst_n; c0_thr <= cv_thr; c0_mode <= cv_mode; c0_xst <= cv_xst;
        c0_neg <= cv_in[42];
        c0_a   <= cv_in[42] ? 42'(43'd0 - cv_in) : cv_in[41:0];
    end
    // C1: r = max(msb, 11) - 11  (right shift that leaves 12 bits: hidden, 10 frac, guard)
    logic [4:0] c1_r_c;
    always_comb begin
        casez (c0_a[41:11])
            31'b1??????????????????????????????: c1_r_c = 5'd30;
            31'b01?????????????????????????????: c1_r_c = 5'd29;
            31'b001????????????????????????????: c1_r_c = 5'd28;
            31'b0001???????????????????????????: c1_r_c = 5'd27;
            31'b00001??????????????????????????: c1_r_c = 5'd26;
            31'b000001?????????????????????????: c1_r_c = 5'd25;
            31'b0000001????????????????????????: c1_r_c = 5'd24;
            31'b00000001???????????????????????: c1_r_c = 5'd23;
            31'b000000001??????????????????????: c1_r_c = 5'd22;
            31'b0000000001?????????????????????: c1_r_c = 5'd21;
            31'b00000000001????????????????????: c1_r_c = 5'd20;
            31'b000000000001???????????????????: c1_r_c = 5'd19;
            31'b0000000000001??????????????????: c1_r_c = 5'd18;
            31'b00000000000001?????????????????: c1_r_c = 5'd17;
            31'b000000000000001????????????????: c1_r_c = 5'd16;
            31'b0000000000000001???????????????: c1_r_c = 5'd15;
            31'b00000000000000001??????????????: c1_r_c = 5'd14;
            31'b000000000000000001?????????????: c1_r_c = 5'd13;
            31'b0000000000000000001????????????: c1_r_c = 5'd12;
            31'b00000000000000000001???????????: c1_r_c = 5'd11;
            31'b000000000000000000001??????????: c1_r_c = 5'd10;
            31'b0000000000000000000001?????????: c1_r_c = 5'd9;
            31'b00000000000000000000001????????: c1_r_c = 5'd8;
            31'b000000000000000000000001???????: c1_r_c = 5'd7;
            31'b0000000000000000000000001??????: c1_r_c = 5'd6;
            31'b00000000000000000000000001?????: c1_r_c = 5'd5;
            31'b000000000000000000000000001????: c1_r_c = 5'd4;
            31'b0000000000000000000000000001???: c1_r_c = 5'd3;
            31'b00000000000000000000000000001??: c1_r_c = 5'd2;
            31'b000000000000000000000000000001?: c1_r_c = 5'd1;
            default:                             c1_r_c = 5'd0;
        endcase
    end
    logic        c1_v, c1_thr, c1_neg, c1_xst;
    logic [1:0]  c1_mode;
    logic [41:0] c1_a;
    logic [4:0]  c1_r;
    always_ff @(posedge clk) begin
        c1_v <= c0_v & rst_n; c1_thr <= c0_thr; c1_mode <= c0_mode; c1_xst <= c0_xst;
        c1_neg <= c0_neg; c1_a <= c0_a; c1_r <= c1_r_c;
    end
    // C2: window, sticky, truncated magnitude {r, 10'b0} + {hidden, frac}
    wire [11:0] c2_win  = 12'(c1_a >> c1_r);
    wire [41:0] c2_mask = ~(42'h3FF_FFFF_FFFF << c1_r);
    wire        c2_st   = ((c1_a & c2_mask) != 42'd0) | c1_xst;
    logic        c2_v, c2_thr, c2_neg, c2_g, c2_st_q;
    logic [1:0]  c2_mode;
    logic [15:0] c2_mag;
    always_ff @(posedge clk) begin
        c2_v <= c1_v & rst_n; c2_thr <= c1_thr; c2_mode <= c1_mode; c2_neg <= c1_neg;
        c2_mag  <= {1'b0, c1_r, 10'd0} + {5'd0, c2_win[11:1]};
        c2_g    <= c2_win[0];
        c2_st_q <= c2_st;
    end
    // C3: round / ceil, saturate, sign (zero is +0)
    wire        c3_inx = c2_g | c2_st_q;
    wire        c3_inc = (c2_mode == 2'd0) ? (c2_g & (c2_st_q | c2_mag[0])) :
                         ((c2_mode == 2'd1) ? (~c2_neg & c3_inx) : ~c2_neg);
    wire        c3_dec = (c2_mode == 2'd2) & c2_neg & ~c3_inx;
    wire [15:0] c3_res = c2_mag + {15'd0, c3_inc} - {15'd0, c3_dec};
    wire [14:0] c3_sat = (~c2_neg && c3_res >= 16'h7C00) ? 15'h7C00 : c3_res[14:0];
    always_ff @(posedge clk) begin
        co_v   <= c2_v & rst_n; co_thr <= c2_thr;
        co_h   <= (c3_sat == 15'd0) ? 16'h0000 : {c2_neg, c3_sat};
    end

    // =====================================================================
    // PACK: 64 values -> header + 8 words, blocks back to back (1 value/clk).
    //   R1 BSRAM | RA key | RB 15 compares | RC thermometer -> q | R3 pack
    // Threshold sets: thr_c (next block, from the engine) -> thr_b (block whose
    // values are in RA/RB), handed over when value 0 moves R1 -> RA. The header
    // travels with value 0 and leaves R3 when value 0 is in RC, a clock on which
    // no data word is due, so the previous block's last word is never blocked.
    // =====================================================================
    logic        c_full;                 // thr_c / hdr_c hold a block not yet read
    logic [5:0]  ridx;
    logic [15:0] thr_c [0:14];
    logic [15:0] thr_b [0:14];
    logic [31:0] hdr_c, hdr_b;
    logic        sz_c, sz_b;
    logic        r1_v, ra_v, rb_v, rc_v;
    logic        r1_f, ra_f, rb_f, rc_f; // value 0 of a block
    wire adv      = ~m_axis_tvalid | m_axis_tready;
    wire rd_fire  = adv & ((ridx != 6'd0) | c_full);
    wire xfer     = adv & r1_v & r1_f;   // thr_c -> thr_b
    assign pk_take = thr_v & ~c_full & ~(r1_v & r1_f);
    assign rd_done = rd_fire & (ridx == 6'd63);

    always_ff @(posedge clk)
        if (!rst_n)                         c_full <= 1'b0;
        else if (pk_take)                   c_full <= 1'b1;
        else if (rd_fire && ridx == 6'd0)   c_full <= 1'b0;
    always_ff @(posedge clk)
        if (!rst_n)        ridx <= 6'd0;
        else if (rd_fire)  ridx <= ridx + 6'd1;
    always_ff @(posedge clk)
        if (!rst_n)        rslot <= 2'd0;
        else if (rd_done)  rslot <= rslot + 2'd1;

    always_ff @(posedge clk)
        if (pk_take) begin
            thr_c[0] <= thr_n[0];   thr_c[1] <= thr_n[1];   thr_c[2] <= thr_n[2];
            thr_c[3] <= thr_n[3];   thr_c[4] <= thr_n[4];   thr_c[5] <= thr_n[5];
            thr_c[6] <= thr_n[6];   thr_c[7] <= thr_n[7];   thr_c[8] <= thr_n[8];
            thr_c[9] <= thr_n[9];   thr_c[10] <= thr_n[10]; thr_c[11] <= thr_n[11];
            thr_c[12] <= thr_n[12]; thr_c[13] <= thr_n[13]; thr_c[14] <= thr_n[14];
        end
    always_ff @(posedge clk) if (pk_take) hdr_c <= hdr_n;
    always_ff @(posedge clk) if (pk_take) sz_c  <= sz_n;

    always_ff @(posedge clk)
        if (xfer) begin
            thr_b[0] <= thr_c[0];   thr_b[1] <= thr_c[1];   thr_b[2] <= thr_c[2];
            thr_b[3] <= thr_c[3];   thr_b[4] <= thr_c[4];   thr_b[5] <= thr_c[5];
            thr_b[6] <= thr_c[6];   thr_b[7] <= thr_c[7];   thr_b[8] <= thr_c[8];
            thr_b[9] <= thr_c[9];   thr_b[10] <= thr_c[10]; thr_b[11] <= thr_c[11];
            thr_b[12] <= thr_c[12]; thr_b[13] <= thr_c[13]; thr_b[14] <= thr_c[14];
        end
    always_ff @(posedge clk) if (xfer) hdr_b <= hdr_c;
    always_ff @(posedge clk) if (xfer) sz_b  <= sz_c;

    always_ff @(posedge clk) if (!rst_n) r1_v <= 1'b0; else if (adv) r1_v <= rd_fire;
    always_ff @(posedge clk) if (!rst_n) ra_v <= 1'b0; else if (adv) ra_v <= r1_v;
    always_ff @(posedge clk) if (!rst_n) rb_v <= 1'b0; else if (adv) rb_v <= ra_v;
    always_ff @(posedge clk) if (!rst_n) rc_v <= 1'b0; else if (adv) rc_v <= rb_v;
    always_ff @(posedge clk) if (adv) r1_f <= (ridx == 6'd0);
    always_ff @(posedge clk) if (adv) ra_f <= r1_f;
    always_ff @(posedge clk) if (adv) rb_f <= ra_f;
    always_ff @(posedge clk) if (adv) rc_f <= rb_f;

    // ---- R1: BSRAM read (registered, CE = adv) + per-value tags ----
    logic [31:0] r1_pair;
    logic        r1_odd;
    logic [2:0]  r1_pos;
    logic        r1_tl;                  // value 63 of a frame that had tlast

    always_ff @(posedge clk)
        if (adv) r1_pair <= vmem[{rslot, ridx[5:1]}];

    always_ff @(posedge clk)
        if (adv) begin
            r1_odd <= ridx[0];
            r1_pos <= ridx[2:0];
            r1_tl  <= (ridx == 6'd63) & slot_last[rslot];
        end

    // ---- RA: pick the value, order-preserving key ----
    wire [15:0] ra_x_c = r1_odd ? r1_pair[31:16] : r1_pair[15:0];
    logic [15:0] ra_k;
    logic [2:0]  ra_pos;
    logic        ra_tl;
    always_ff @(posedge clk)
        if (adv) begin
            ra_k   <= ra_x_c[15] ? ~ra_x_c : {1'b1, ra_x_c[14:0]};
            ra_pos <= r1_pos;
            ra_tl  <= r1_tl;
        end

    // ---- RB: 15 compares (thermometer code, monotone in k) ----
    logic [14:0] rb_c;
    logic [2:0]  rb_pos;
    logic        rb_tl, rb_sz;
    always_ff @(posedge clk)
        if (adv) begin
            rb_c <= {ra_k >= thr_b[14], ra_k >= thr_b[13], ra_k >= thr_b[12], ra_k >= thr_b[11],
                     ra_k >= thr_b[10], ra_k >= thr_b[9],  ra_k >= thr_b[8],  ra_k >= thr_b[7],
                     ra_k >= thr_b[6],  ra_k >= thr_b[5],  ra_k >= thr_b[4],  ra_k >= thr_b[3],
                     ra_k >= thr_b[2],  ra_k >= thr_b[1],  ra_k >= thr_b[0]};
            rb_pos <= ra_pos;
            rb_tl  <= ra_tl;
        end
    always_ff @(posedge clk) if (adv) rb_sz <= sz_b;

    // ---- RC: thermometer -> binary (q = number of thresholds reached) ----
    wire [14:0] c = rb_c;
    wire [3:0]  rc_q_c = {c[7],
                          c[11] | (c[3] & ~c[7]),
                          c[13] | (c[9] & ~c[11]) | (c[5] & ~c[7]) | (c[1] & ~c[3]),
                          c[14] | (c[12] & ~c[13]) | (c[10] & ~c[11]) | (c[8] & ~c[9]) |
                          (c[6] & ~c[7]) | (c[4] & ~c[5]) | (c[2] & ~c[3]) | (c[0] & ~c[1])};
    logic [3:0] rc_q;
    logic [2:0] rc_pos;
    logic       rc_tl;
    always_ff @(posedge clk)
        if (adv) begin
            rc_q   <= rb_sz ? 4'd0 : rc_q_c;
            rc_pos <= rb_pos;
            rc_tl  <= rb_tl;
        end

    // ---- R3: header (with value 0) or packed word -> output register ----
    logic [27:0] acc28;
    always_ff @(posedge clk)
        if (!rst_n)    m_axis_tvalid <= 1'b0;
        else if (adv)  m_axis_tvalid <= rc_v & (rc_f | (rc_pos == 3'd7));
    always_ff @(posedge clk)
        if (!rst_n)    m_axis_tlast <= 1'b0;
        else if (adv)  m_axis_tlast <= rc_v & ~rc_f & (rc_pos == 3'd7) & rc_tl;
    always_ff @(posedge clk)
        if (adv && rc_v) m_axis_tdata <= rc_f ? hdr_b : {rc_q, acc28};
    always_ff @(posedge clk)
        if (adv && rc_v && rc_pos != 3'd7)
            acc28[{rc_pos, 2'b00} +: 4] <= rc_q;
endmodule
