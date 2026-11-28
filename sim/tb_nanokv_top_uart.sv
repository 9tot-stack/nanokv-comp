// Board-level sim: drives the real UART pins of nanokv_top.
// Phase 1 (decompress mode): send compressed frames, expect FP16 bytes back.
// Phase 2 (press mode button, compress mode): send FP16, expect frames back.
// Phase 3 (press again, echo mode): send FP16, expect the same bytes back.
// Keeps at most 2 frames in flight, like sw/nanokv_uart.py.
`timescale 1ns/1ps
module tb_nanokv_top_uart;
    localparam int CPB = 8;                       // fast UART for simulation
    localparam int NF_D = 6, NF_C = 4;            // frames per phase
    logic clk = 0; always #18.5 clk = ~clk;
    logic rst_n = 0, mode_n = 1, rx = 1; wire tx; wire [5:0] led;

    nanokv_top #(.CLK_HZ(27_000_000), .BAUD(27_000_000 / CPB), .DEBOUNCE(4)) dut (
        .sys_clk(clk), .btn_rst_n(rst_n), .btn_mode_n(mode_n), .uart_rx(rx), .uart_tx(tx), .led(led));

    logic [7:0] cmp_b [0:NF_D*36-1];      // compressed frames (Python)
    logic [7:0] f16_b [0:NF_D*128-1];     // matching decompressed FP16 (Python)
    logic [7:0] raw_b [0:NF_C*128-1];     // raw FP16 input for compress phase
    logic [7:0] rawc_b[0:NF_C*36-1];      // Python compression of raw_b

    // A real host at 115200 sends 2343.75 clk per byte; the board's TX takes
    // 2341, so echo keeps up. In this fast sim (CPB = 8) TX needs 81 clk per
    // byte, so echo bytes are sent with a slightly longer stop bit.
    int extra_stop = 0;
    task automatic send_byte(input logic [7:0] b);
        rx = 0; repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin rx = b[i]; repeat (CPB) @(posedge clk); end
        rx = 1; repeat (CPB + extra_stop) @(posedge clk);
    endtask

    // receiver
    int nrx = 0, errs = 0; int phase = 1;
    always begin
        logic [7:0] b;
        @(negedge tx);
        repeat (CPB + CPB/2) @(posedge clk);
        for (int i = 0; i < 8; i++) begin b[i] = tx; repeat (CPB) @(posedge clk); end
        if ((phase == 1 && b !== f16_b[nrx]) || (phase == 2 && b !== rawc_b[nrx]) || (phase == 3 && b !== raw_b[nrx])) begin
            if (errs < 8) $display("phase %0d RX byte %0d: got %02x", phase, nrx, b);
            errs++;
        end
        nrx++;
    end

    initial begin
        $readmemh("cmp.hex", cmp_b); $readmemh("f16.hex", f16_b);
        $readmemh("raw.hex", raw_b); $readmemh("rawc.hex", rawc_b);
        repeat (10) @(posedge clk); rst_n = 1; repeat (40) @(posedge clk);
        for (int f = 0; f < NF_D; f++) begin
            wait (nrx >= (f - 1) * 128);          // window of 2 frames
            for (int i = 0; i < 36; i++) send_byte(cmp_b[f*36 + i]);
        end
        wait (nrx == NF_D * 128);
        $display("decompress mode: %0d bytes in, %0d bytes out, %0d errors", NF_D*36, nrx, errs);
        repeat (50) @(posedge clk);
        phase = 2; nrx = 0;
        mode_n = 0; repeat (20) @(posedge clk); mode_n = 1; repeat (40) @(posedge clk);
        for (int f = 0; f < NF_C; f++) begin
            wait (nrx >= (f - 1) * 36);
            for (int i = 0; i < 128; i++) send_byte(raw_b[f*128 + i]);
        end
        wait (nrx == NF_C * 36);
        $display("compress mode:   %0d bytes in, %0d bytes out, %0d errors, led=%b", NF_C*128, nrx, errs, led);
        repeat (50) @(posedge clk);
        phase = 3; nrx = 0; extra_stop = 2;
        mode_n = 0; repeat (20) @(posedge clk); mode_n = 1; repeat (40) @(posedge clk);
        for (int i = 0; i < NF_C*128; i++) send_byte(raw_b[i]);
        wait (nrx == NF_C * 128);
        $display("echo mode:       %0d bytes in, %0d bytes out, %0d errors, led=%b", NF_C*128, nrx, errs, led);
        if (errs == 0 && led[3] && !led[5]) $display("TEST PASSED"); else $display("TEST FAILED");
        $finish;
    end
    initial begin #50ms; $display("TIMEOUT"); $finish; end
endmodule
