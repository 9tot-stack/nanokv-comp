// 27 MHz onboard oscillator
create_clock -name sys_clk -period 37.037 -waveform {0 18.518} [get_ports {sys_clk}]
