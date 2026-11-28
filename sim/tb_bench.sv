// Board-level sim of bench mode (mode 3): press the mode button 3 times, send
// one start byte (U = 1: 1024 blocks per core), capture the 44-byte report in
// bench_rep.hex; `make bench` then checks it with sw/nanokv_uart.py.
`timescale 1ns/1ps
module tb_bench;
    localparam int CPB = 8;
    logic clk = 0; always #18.5 clk = ~clk;
    logic rst_n = 0, mode_n = 1, rx = 1; wire tx; wire [5:0] led;

    nanokv_top #(.CLK_HZ(27_000_000), .BAUD(27_000_000 / CPB), .DEBOUNCE(4)) dut (
        .sys_clk(clk), .btn_rst_n(rst_n), .btn_mode_n(mode_n), .uart_rx(rx), .uart_tx(tx), .led(led));

    task automatic send_byte(input logic [7:0] b);
        rx = 0; repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin rx = b[i]; repeat (CPB) @(posedge clk); end
        rx = 1; repeat (CPB) @(posedge clk);
    endtask

    logic [7:0] rep [0:43]; int nrx = 0;
    always begin
        logic [7:0] b;
        @(negedge tx);
        repeat (CPB + CPB/2) @(posedge clk);
        for (int i = 0; i < 8; i++) begin b[i] = tx; repeat (CPB) @(posedge clk); end
        if (nrx < 44) rep[nrx] = b;
        nrx++;
    end

    int fd;
    initial begin
        repeat (10) @(posedge clk); rst_n = 1; repeat (40) @(posedge clk);
        repeat (3) begin mode_n = 0; repeat (20) @(posedge clk); mode_n = 1; repeat (40) @(posedge clk); end
        $display("bench mode: led=%b (LED0 and LED5 lit = bits 0 and 5 low)", led);
        send_byte(8'd1);
        wait (nrx == 44); repeat (2000) @(posedge clk);
        fd = $fopen("bench_rep.hex", "w");
        for (int i = 0; i < 44; i++) $fwrite(fd, "%02x", rep[i]);
        $fclose(fd);
        $display("report: %0d bytes, led=%b", nrx, led);
        $finish;
    end
    initial begin #200ms; $display("TIMEOUT"); $finish; end
endmodule
