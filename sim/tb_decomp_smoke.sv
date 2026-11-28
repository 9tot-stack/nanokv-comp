// Decompressor smoke test: streams golden frames (gen_vectors.py) through the DUT
// with random tvalid/tready throttling, compares every output bit-exactly and checks
// tlast, then measures throughput with no throttling.
`timescale 1ns/1ps
module tb_decomp_smoke;
    parameter int NW   = 3600;   // words   = 9  * frames
    parameter int NV   = 25600;  // values  = 64 * frames
    logic clk = 0, rst_n = 0;
    always #18.5 clk = ~clk;     // 27 MHz

    logic [32:0] fr  [0:NW-1];
    logic [16:0] ex  [0:NV-1];
    logic [31:0] s_tdata; logic s_tvalid, s_tready, s_tlast;
    logic [15:0] m_tdata; logic m_tvalid, m_tready, m_tlast, ferr;

    kv_cache_decompressor dut (
        .clk, .rst_n,
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready), .s_axis_tlast(s_tlast),
        .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready), .m_axis_tlast(m_tlast),
        .frame_err(ferr));

    int wi, vi, errs, pass, t0, t1, cyc, nwi;
    bit throttle;
    always @(posedge clk) cyc <= cyc + 1;

    // source
    always @(posedge clk) begin
        if (!rst_n) begin wi <= 0; s_tvalid <= 0; end
        else begin
            if (s_tvalid && s_tready) wi <= wi + 1;
            if (!(s_tvalid && !s_tready)) begin   // may change only when not stalled
                nwi = wi + ((s_tvalid && s_tready) ? 1 : 0);
                if (nwi < NW && (!throttle || ($urandom % 4 != 0))) begin
                    s_tvalid <= 1; {s_tlast, s_tdata} <= fr[nwi];
                end else s_tvalid <= 0;
            end
        end
    end
    // sink
    always @(posedge clk) begin
        m_tready <= !throttle || ($urandom % 3 != 0);
        if (rst_n && m_tvalid && m_tready) begin
            if (vi == 0) t0 = cyc;
            t1 = cyc;
            if (m_tdata !== ex[vi][15:0] || m_tlast !== ex[vi][16]) begin
                if (errs < 10) $display("MISMATCH v%0d: got %h last=%b exp %h last=%b", vi, m_tdata, m_tlast, ex[vi][15:0], ex[vi][16]);
                errs++;
            end
            vi++;
        end
    end

    task automatic run(input bit thr);
        throttle = thr; errs = 0; vi = 0;
        rst_n = 0; repeat (4) @(posedge clk); rst_n = 1;
        wait (vi == NV); repeat (5) @(posedge clk);
        $display("[FP16] %s: %0d values, %0d errors, %0d cycles for %0d outputs (%.3f out/clk)%s",
                 thr ? "throttled" : "full-rate", vi, errs, t1 - t0 + 1, NV,
                 real'(NV) / real'(t1 - t0 + 1), ferr ? " FRAME_ERR" : "");
        if (errs == 0 && !ferr) pass++;
    endtask

    initial begin
        pass = 0; cyc = 0; m_tready = 0;
        $readmemh("frames.hex", fr); $readmemh("expected.hex", ex);
        run(1); run(0);
        if (pass == 2) $display("TEST PASSED"); else $display("TEST FAILED");
        $finish;
    end
endmodule
