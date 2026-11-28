// 8N1 UART receiver. CLKS_PER_BIT = f_clk / baud (234 for 27 MHz / 115200).
module uart_rx #(parameter int CLKS_PER_BIT = 234) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       rx,
    output logic [7:0] data,
    output logic       valid,       // 1-clock pulse per byte
    output logic       frame_bad    // 1-clock pulse: stop bit was 0
);
    localparam int CW = $clog2(CLKS_PER_BIT * 3 / 2 + 1);
    logic [2:0] sync;
    logic [CW-1:0] cnt;
    logic [3:0] bitn;
    logic busy;
    wire  rxs = sync[2];

    always_ff @(posedge clk) begin
        sync <= {sync[1:0], rx};
        valid <= 1'b0; frame_bad <= 1'b0;
        if (!rst_n) begin
            busy <= 1'b0; sync <= 3'b111;
        end else if (!busy) begin
            if (!rxs) begin                       // start bit edge
                busy <= 1'b1; bitn <= 4'd0;
                cnt  <= CW'(CLKS_PER_BIT * 3 / 2 - 1);   // to middle of bit 0
            end
        end else if (cnt != 0) begin
            cnt <= cnt - 1'b1;
        end else if (bitn < 4'd8) begin
            data <= {rxs, data[7:1]};
            bitn <= bitn + 4'd1;
            cnt  <= CW'(CLKS_PER_BIT - 1);
        end else begin                            // middle of stop bit
            busy <= 1'b0;
            if (rxs) valid <= 1'b1; else frame_bad <= 1'b1;
        end
    end
endmodule
