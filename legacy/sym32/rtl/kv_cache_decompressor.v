// =============================================================================
// NanoKV-Comp :: kv_cache_decompressor
// -----------------------------------------------------------------------------
// INT4 (symmetric, per-32-value group scale) -> FP16 / BF16 dequantizer.
//
// Input  : AXI4-Stream, 32-bit. Data arrives as 9-word "frames":
//            word 0      : {scale_B[15:0], scale_A[15:0]}   (FP16 or BF16)
//            word 1..4   : block A, 32 x INT4 (value 8k+j in bits [4j+3:4j])
//            word 5..8   : block B, 32 x INT4
//          = 2 blocks x 18 bytes = 36 bytes = 64 values (4.5 bits/value).
//          s_axis_tlast is optional; if used it must be on word 8. It is
//          forwarded to m_axis_tlast on the frame's last output value.
// Output : AXI4-Stream, 16-bit, one FP16/BF16 value per clock (A0..A31, B0..B31).
//
// Math   : y = q * scale, q in [-8, 7] (compressor emits -7..7; -8 is decoded).
//          Result is correctly rounded (round-to-nearest-even), i.e. bit-exact
//          with IEEE  half(q) * half(scale), with these documented exceptions:
//            * zero / subnormal scale  -> flushed to signed zero (FTZ)
//            * q==0                    -> zero with sign = sign(scale)
//            * Inf scale               -> +/-Inf (q!=0) or NaN (q==0)
//            * NaN scale or Inf*0      -> canonical quiet NaN
//            * overflow                -> +/-Inf
// Multiply is 11b x 4b built from shifts/adds in LUTs: no DSP used.
//
// Pipeline (all stages stall together on m_axis_tready low):
//   S0 issue read -> S1 BRAM word -> S2 nibble+decode -> S3 mult -> S4 norm/round
// Throughput: 1 value/clk while frames keep coming (needs >=9 input words per
// 64 output clocks; a 2-slot ping-pong buffer hides the frame load time).
// Latency: 9 input beats to fill a slot + 4 clocks to the first output.
//
// Coding: SystemVerilog-2012 subset (logic, always_ff/comb). In Gowin EDA set
// Synthesize > Verilog Language = SystemVerilog 2017. No vendor IP; the
// buffer is inferred and maps to one BSRAM (SDPB) via syn_ramstyle.
// =============================================================================
module kv_cache_decompressor #(
    parameter bit BF16 = 1'b0          // 0: FP16 scale & output, 1: BF16
) (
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
    localparam int EW   = BF16 ? 8 : 5;          // exponent bits
    localparam int MW   = BF16 ? 7 : 10;         // stored mantissa bits
    localparam int PW   = MW + 4;                // product width (M * |q|<=8)
    localparam logic [EW-1:0]   EMAX  = '1;
    localparam logic [15:0]     QNAN  = BF16 ? 16'h7FC0 : 16'h7E00;

    // ------------------------------------------------------------------
    // Frame buffer: 2 slots x 8 data words (BSRAM) + 2 slots x 2 scales (FF)
    // ------------------------------------------------------------------
    (* syn_ramstyle = "block_ram" *)
    logic [31:0] dmem [0:15];
    logic [15:0] scale_q [0:3];        // index {slot, block}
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

    always_ff @(posedge clk)
        if (wr_fire && wr_header) begin
            scale_q[{wslot, 1'b0}] <= s_axis_tdata[15:0];
            scale_q[{wslot, 1'b1}] <= s_axis_tdata[31:16];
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
    logic       s1_v, s2_v, s3_v, s4_v;

    wire adv     = ~s4_v | m_axis_tready;   // whole pipe moves together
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

    // ---------------- S1: BSRAM read (registered, CE = adv) ----------------
    logic [31:0] s1_word;
    logic [2:0]  s1_sel;
    logic [15:0] s1_scale;
    logic        s1_last;

    always_ff @(posedge clk)
        if (adv)
            s1_word <= dmem[{rslot, ridx[5:3]}];

    always_ff @(posedge clk)
        if (adv) begin
            s1_sel   <= ridx[2:0];
            s1_scale <= scale_q[{rslot, ridx[5]}];
            s1_last  <= rd_done & slot_last[rslot];
        end

    // ---------------- S2: nibble select, |q|, scale decode ----------------
    logic [3:0] nib;
    logic [3:0] mag;
    always_comb begin
        nib = s1_word[{s1_sel, 2'b00} +: 4];
        mag = nib[3] ? 4'(-nib) : nib;     // -8 -> 4'b1000 (unsigned 8)
    end

    wire          sc_sgn = s1_scale[15];
    wire [EW-1:0] sc_exp = s1_scale[14 -: EW];
    wire [MW-1:0] sc_man = s1_scale[MW-1:0];
    wire          sc_ftz = (sc_exp == '0);           // zero or subnormal
    wire          sc_spc = (sc_exp == EMAX);         // Inf / NaN
    wire          q_zero = (mag == 4'd0);

    logic          s2_sgn, s2_zero, s2_inf, s2_nan, s2_last;
    logic [3:0]    s2_mag;
    logic [EW-1:0] s2_exp;
    logic [MW:0]   s2_man;                           // with hidden 1

    always_ff @(posedge clk)
        if (adv) begin
            s2_sgn  <= sc_sgn ^ nib[3];
            s2_mag  <= mag;
            s2_exp  <= sc_exp;
            s2_man  <= {1'b1, sc_man};
            s2_nan  <= sc_spc & ((sc_man != '0) | q_zero);
            s2_inf  <= sc_spc & (sc_man == '0) & ~q_zero;
            s2_zero <= ~sc_spc & (sc_ftz | q_zero);
            s2_last <= s1_last;
        end

    // ---------------- S3: P = M * |q| with shift/add (no DSP) ----------------
    // |q| == 8 only for q == -8, where the low three bits are zero, so the
    // product is either M<<3 or a 3-term sum.
    logic [PW-1:0] prod;
    always_comb begin
        if (s2_mag[3])
            prod = PW'(s2_man) << 3;
        else
            prod = (s2_mag[0] ? PW'(s2_man)       : '0)
                 + (s2_mag[1] ? PW'(s2_man) << 1  : '0)
                 + (s2_mag[2] ? PW'(s2_man) << 2  : '0);
    end

    logic [PW-1:0] s3_prod;
    logic          s3_sgn, s3_zero, s3_inf, s3_nan, s3_last;
    logic [EW-1:0] s3_exp;

    always_ff @(posedge clk)
        if (adv) begin
            s3_prod <= prod;
            s3_sgn  <= s2_sgn;
            s3_exp  <= s2_exp;
            s3_zero <= s2_zero;
            s3_inf  <= s2_inf;
            s3_nan  <= s2_nan;
            s3_last <= s2_last;
        end

    // ---------------- S4: normalise (MSB at bit MW..MW+3), RNE, pack ----------
    logic [1:0]    k;                 // MSB position - MW
    /* verilator lint_off UNUSEDSIGNAL */
    logic [PW-1:0] pn;                // product with MSB moved to bit PW-1 (MSB implicit)
    /* verilator lint_on UNUSEDSIGNAL */
    logic [MW-1:0] frac;
    logic          g, st, rnd;
    logic [MW:0]   frac_r;            // {carry, frac}
    logic [EW+1:0] e_res;             // wide enough to see overflow
    logic [15:0]   y;

    always_comb begin
        if      (s3_prod[PW-1]) k = 2'd3;
        else if (s3_prod[PW-2]) k = 2'd2;
        else if (s3_prod[PW-3]) k = 2'd1;
        else                    k = 2'd0;
        pn     = s3_prod << (2'd3 - k);
        frac   = pn[PW-2 -: MW];                    // bits below the MSB
        g      = pn[2];
        st     = pn[1] | pn[0];
        rnd    = g & (st | pn[3]);                  // round to nearest even
        frac_r = {1'b0, frac} + (MW+1)'(rnd);
        e_res  = (EW+2)'(s3_exp) + (EW+2)'(k) + (EW+2)'(frac_r[MW]);

        if (s3_nan)
            y = QNAN;
        else if (s3_zero)
            y = {s3_sgn, 15'd0};
        else if (s3_inf || e_res >= (EW+2)'(EMAX))
            y = {s3_sgn, EMAX, {MW{1'b0}}};
        else
            y = {s3_sgn, e_res[EW-1:0], frac_r[MW-1:0]};
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s1_v <= 1'b0; s2_v <= 1'b0; s3_v <= 1'b0; s4_v <= 1'b0;
        end else if (adv) begin
            s1_v <= rd_fire;
            s2_v <= s1_v;
            s3_v <= s2_v;
            s4_v <= s3_v;
        end
    end

    always_ff @(posedge clk)
        if (adv) begin
            m_axis_tdata <= y;
            m_axis_tlast <= s3_last & s3_v;
        end

    assign m_axis_tvalid = s4_v;

endmodule
