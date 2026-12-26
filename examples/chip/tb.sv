// Runs chip.v on the characters of in.hex, which `ref trace` writes, and
// then lets it write as many. Prints every number of each step in the
// format of ref.c, so that the two outputs must be the same.
`default_nettype none
module tb;
  reg clk = 0, rst = 1, in_valid = 0, clear = 0, loop = 0;
  reg [6:0] in_char = 0;
  wire out_valid, busy;
  wire [6:0] out_char;
  chip dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_char(in_char), .clear(clear),
            .loop(loop), .out_valid(out_valid), .out_char(out_char), .busy(busy));
  always #5 clk = !clk;

  reg [11:0] script [0:65535];
  integer x [0:63], h [0:191], logit [0:63];
  genvar g;
  for (g = 0; g < 16; g = g + 1) begin : copy
    always @* begin
      for (int k = 0; k < 4; k++) x[16 * k + g] = dut.lane[g].x[k];
      for (int k = 0; k < 12; k++) h[16 * k + g] = dut.lane[g].h[k];
    end
  end
  integer in_tok, n, steps = 0, clocks = 0, first = 0;
  always @(posedge clk) begin
    if (dut.phase == 3'd1 && dut.t == 0) begin
      in_tok = dut.tok;
      if (first == 0) first = clocks;
    end
    // The last logit is ready: print the step as ref.c does.
    if (dut.phase == 3'd5 && dut.ready) begin
      logit[dut.j[5:0]] = dut.acc;
      if (dut.j == 63) begin
        $write("%0d %0d", in_tok, dut.win);
        for (int i = 0; i < 64; i++) $write(" %0d", x[i]);
        for (int i = 0; i < 192; i++) $write(" %0d", h[i]);
        for (int i = 0; i < 64; i++) $write(" %0d", logit[i]);
        $write(" %0d\n", dut.seed_n);
        steps++;
      end
    end
    clocks++;
  end

  initial begin
    $readmemh("in.hex", script);
    repeat (3) @(posedge clk);
    rst = 0;
    for (n = 0; script[n] != 12'hfff; n++) begin
      @(negedge clk);
      in_valid = 1;
      in_char = script[n][6:0];
      clear = script[n][8];
      @(negedge clk);
      in_valid = 0;
      @(posedge out_valid);
    end
    @(negedge clk);
    in_valid = 1;
    loop = 1;
    in_char = out_char;
    @(negedge clk);
    in_valid = 0;
    while (steps < 2 * n) @(posedge clk);
    $fdisplay(32'h8000_0002, "%0d characters, %0d clocks for each", steps, (clocks - first) / steps);
    $finish;
  end
endmodule
