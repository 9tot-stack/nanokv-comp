// Simulation wrapper (Verilator top): compressor -> decompressor, with the compressed stream
// exposed so the C++ testbench can check both cores.
module nanokv_tb_top (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [15:0] in_tdata,
    input  logic        in_tvalid,
    output logic        in_tready,
    input  logic        in_tlast,
    output logic [31:0] mid_tdata,       // compressed stream (monitor)
    output logic        mid_tvalid,
    output logic        mid_tready,
    output logic        mid_tlast,
    output logic [15:0] out_tdata,
    output logic        out_tvalid,
    input  logic        out_tready,
    output logic        out_tlast,
    output logic        comp_err,
    output logic        decomp_err
);
    kv_cache_compressor u_comp (
        .clk, .rst_n,
        .s_axis_tdata(in_tdata), .s_axis_tvalid(in_tvalid), .s_axis_tready(in_tready), .s_axis_tlast(in_tlast),
        .m_axis_tdata(mid_tdata), .m_axis_tvalid(mid_tvalid), .m_axis_tready(mid_tready), .m_axis_tlast(mid_tlast),
        .frame_err(comp_err));
    kv_cache_decompressor u_decomp (
        .clk, .rst_n,
        .s_axis_tdata(mid_tdata), .s_axis_tvalid(mid_tvalid), .s_axis_tready(mid_tready), .s_axis_tlast(mid_tlast),
        .m_axis_tdata(out_tdata), .m_axis_tvalid(out_tvalid), .m_axis_tready(out_tready), .m_axis_tlast(out_tlast),
        .frame_err(decomp_err));
endmodule
