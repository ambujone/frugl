// Proofs that each kind of block of chip.v computes its definition in
// ref.c for every input. The definitions here use division where the
// blocks shift and wide numbers where the blocks have just enough bits.
// formal.sby runs one task for each.
`default_nettype none

module dot16_check (input wire [63:0] w, input wire [127:0] a);
  wire signed [15:0] s;
  dot16 dut (.w(w), .a(a), .s(s));
  integer i, sum;
  always @* begin
    sum = 0;
    for (i = 0; i < 16; i = i + 1)
      sum = sum + $signed(w[4*i +: 4]) * $signed(a[8*i +: 8]);
    assert (s == sum);
  end
endmodule

module act_check #(parameter W = 20, parameter SH = 10, parameter LIM = 1024) (
  input wire signed [W-1:0] v
);
  wire signed [7:0] a;
  act #(.W(W), .SH(SH), .LIM(LIM)) dut (.v(v), .a(a));
  longint c, m, half, def;
  always @* begin
    c = v > LIM ? LIM : v < -LIM ? -LIM : v;
    m = c * 127;
    half = 64'd1 << (SH - 1);
    def = m >= 0 ? (m + half) / (64'd1 << SH) : -((half - m) / (64'd1 << SH));
    assert (a == def);
  end
endmodule

module actx_check (input wire signed [19:0] v);
  act_check #(.W(20), .SH(10), .LIM(1024)) c (.v(v));
endmodule

module acth_check (input wire signed [15:0] v);
  act_check #(.W(16), .SH(15), .LIM(32767)) c (.v(v));
endmodule

module gate_check (input wire signed [19:0] p);
  wire [7:0] z;
  gate dut (.p(p), .z(z));
  longint q, def;
  always @* begin
    q = p;
    def = q > 2032 ? 255 : q < -2032 ? 1 : (q + 2056) / 16;
    assert (z == def);
  end
endmodule

// The memory stays within 127 * 256 of 0, so 16 bits hold it.
module remember_check (input wire signed [15:0] h, input wire [7:0] z, input wire signed [7:0] c);
  wire signed [15:0] n;
  remember dut (.h(h), .z(z), .c(c), .n(n));
  longint hh, zz, cc, e, def;
  always @* begin
    hh = h;
    zz = z;
    cc = c;
    assume (hh >= -32512 && hh <= 32512 && zz >= 1 && cc >= -127);
    e = zz * (cc * 256 - hh) + 128;
    def = hh + (e >= 0 ? e / 256 : -((255 - e) / 256));
    assert (n == def);
    assert (def >= -32512 && def <= 32512);
  end
endmodule
