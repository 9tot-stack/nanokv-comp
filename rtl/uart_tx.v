// 8N1 UART transmitter.
module uart_tx #(parameter int CLKS_PER_BIT = 234) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] data,
    input  logic       start,       // accepted when !busy
    output logic       busy,
    output logic       tx
);
    localparam int CW = $clog2(CLKS_PER_BIT + 1);
    logic [CW-1:0] cnt;
    logic [3:0] bitn;
    logic [9:0] sh;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0; tx <= 1'b1;
        end else if (!busy) begin
            if (start) begin
                sh <= {1'b1, data, 1'b0}; busy <= 1'b1; bitn <= 4'd0; cnt <= CW'(CLKS_PER_BIT - 1);
                tx <= 1'b0;
            end
        end else if (cnt != 0) begin
            cnt <= cnt - 1'b1;
        end else if (bitn == 4'd9) begin
            busy <= 1'b0;
        end else begin
            bitn <= bitn + 4'd1;
            tx   <= sh[bitn + 4'd1];
            cnt  <= CW'(CLKS_PER_BIT - 1);
        end
    end
endmodule
