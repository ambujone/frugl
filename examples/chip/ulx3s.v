// The chip on a ULX3S board with an ECP5 45F or 85F. It writes text to
// the USB serial port at 115200 baud. A character typed there takes the
// place of the next one it would read. ulx3s.lpf names the pins.
`default_nettype none
module ulx3s (
  input  wire clk_25mhz,
  input  wire ftdi_txd,   // from the computer
  output reg  ftdi_rxd    // to the computer
);
  // 12.5 MHz, with the settings that `ecppll -i 25 -o 12.5` gives.
  wire clk, locked;
  (* FREQUENCY_PIN_CLKI="25" *) (* FREQUENCY_PIN_CLKOP="12.5" *)
  (* ICP_CURRENT="12" *) (* LPF_RESISTOR="8" *) (* MFG_ENABLE_FILTEROPAMP="1" *) (* MFG_GMCREF_SEL="2" *)
  EHXPLLL #(.PLLRST_ENA("DISABLED"), .INTFB_WAKE("DISABLED"), .STDBY_ENABLE("DISABLED"),
            .DPHASE_SOURCE("DISABLED"), .OUTDIVIDER_MUXA("DIVA"), .OUTDIVIDER_MUXB("DIVB"),
            .OUTDIVIDER_MUXC("DIVC"), .OUTDIVIDER_MUXD("DIVD"), .CLKI_DIV(2), .CLKOP_ENABLE("ENABLED"),
            .CLKOP_DIV(48), .CLKOP_CPHASE(23), .CLKOP_FPHASE(0), .FEEDBK_PATH("CLKOP"), .CLKFB_DIV(1))
    pll (.RST(1'b0), .STDBY(1'b0), .CLKI(clk_25mhz), .CLKOP(clk), .CLKFB(clk), .CLKINTFB(),
         .PHASESEL0(1'b0), .PHASESEL1(1'b0), .PHASEDIR(1'b1), .PHASESTEP(1'b1),
         .PHASELOADREG(1'b1), .PLLWAKESYNC(1'b0), .ENCLKOP(1'b0), .LOCK(locked));

  reg [7:0] boot = 0;
  wire rst = !boot[7];
  always @(posedge clk) if (rst && locked) boot <= boot + 1;

  localparam BIT = 108;  // clocks of one bit at 115200 baud
  reg [2:0]  sync = 3'b111;
  reg [7:0]  rx_wait, rx_byte, got;
  reg [3:0]  rx_bits;
  reg        has;
  reg [7:0]  tx_wait;
  reg [9:0]  tx;
  reg [3:0]  tx_bits;
  reg [6:0]  last;
  wire       out_valid, busy;
  wire [6:0] out_char;
  // A character takes 3,718 clocks and its 10 bits 1,080, so the port is
  // free when the next one comes.
  wire       go = !rst && !busy && !out_valid;
  chip chip (.clk(clk), .rst(rst), .in_valid(go), .in_char(has ? got[6:0] : last),
             .clear(1'b0), .loop(1'b0), .out_valid(out_valid), .out_char(out_char), .busy(busy));

  always @(posedge clk) begin
    sync <= {sync[1:0], ftdi_txd};
    if (rst) begin
      rx_bits <= 0;
      has <= 0;
      tx_bits <= 0;
      ftdi_rxd <= 1;
      last <= 7'd10;
    end else begin
      if (go) has <= 0;
      // Receive: wait half a bit after the start, then take 8 bits.
      if (rx_bits == 0) begin
        if (!sync[2]) begin rx_bits <= 1; rx_wait <= BIT / 2; end
      end else if (rx_wait != 0)
        rx_wait <= rx_wait - 1;
      else begin
        rx_wait <= BIT - 1;
        rx_bits <= rx_bits == 10 ? 4'd0 : rx_bits + 1;
        if (rx_bits == 1 && sync[2]) rx_bits <= 0;
        if (rx_bits >= 2 && rx_bits <= 9) rx_byte <= {sync[2], rx_byte[7:1]};
        if (rx_bits == 10 && sync[2]) begin got <= rx_byte; has <= 1; end
      end
      // Send each character that the chip writes.
      if (out_valid) begin
        last <= out_char;
        tx <= {1'b1, 1'b0, out_char, 1'b0};
        tx_bits <= 10;
        tx_wait <= 0;
      end else if (tx_bits != 0) begin
        if (tx_wait == 0) begin
          ftdi_rxd <= tx[0];
          tx <= tx >> 1;
          tx_bits <= tx_bits - 1;
          tx_wait <= BIT - 1;
        end else
          tx_wait <= tx_wait - 1;
      end else
        ftdi_rxd <= 1;
    end
  end
endmodule
