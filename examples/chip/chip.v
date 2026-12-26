// A character model in hardware. Its weights are logic in rom.v, which
// chip.py writes. Each clock reads 16 weights of 4 bits and multiplies
// them with 16 values of 8 bits. A character takes 3,718 clocks. Every
// number is a whole number and ref.c defines each of them.
`default_nettype none

// The sum of 16 products of a weight from -7 to 7 and a value of 8 bits.
module dot16 (
  input  wire        [63:0]  w,
  input  wire        [127:0] a,
  output wire signed [15:0]  s
);
  wire signed [11:0] p [0:15];
  genvar i;
  for (i = 0; i < 16; i = i + 1) begin : g
    assign p[i] = $signed(w[4*i +: 4]) * $signed(a[8*i +: 8]);
  end
  wire signed [13:0] q0 = p[0] + p[1] + p[2] + p[3];
  wire signed [13:0] q1 = p[4] + p[5] + p[6] + p[7];
  wire signed [13:0] q2 = p[8] + p[9] + p[10] + p[11];
  wire signed [13:0] q3 = p[12] + p[13] + p[14] + p[15];
  assign s = q0 + q1 + q2 + q3;
endmodule

// round(clamp(v, -LIM, LIM) * 127 / 2^SH), halves away from zero.
module act #(parameter W = 20, parameter SH = 10, parameter LIM = 1024) (
  input  wire signed [W-1:0] v,
  output wire signed [7:0]   a
);
  wire signed [W-1:0] c = v > LIM ? LIM : v < -LIM ? -LIM : v;
  wire signed [W+7:0] m = c * 127;
  wire        [W+7:0] u = m < 0 ? -m : m;
  wire        [W+7:0] r = (u + (1 << (SH - 1))) >> SH;
  assign a = m < 0 ? -r[7:0] : r[7:0];
endmodule

// The gate: 128 + p / 16 rounded, from 1 to 255.
module gate (
  input  wire signed [19:0] p,
  output wire        [7:0]  z
);
  wire signed [19:0] q = (p + 2056) >>> 4;
  assign z = p > 2032 ? 8'd255 : p < -2032 ? 8'd1 : q[7:0];
endmodule

// The memory: h + z * (256 c - h) / 256, rounded half up.
module remember (
  input  wire signed [15:0] h,
  input  wire        [7:0]  z,
  input  wire signed [7:0]  c,
  output wire signed [15:0] n
);
  wire signed [17:0] d = $signed({c, 8'd0}) - h;
  wire signed [26:0] e = $signed({1'b0, z}) * d;
  wire signed [26:0] f = (e + 128) >>> 8;
  assign n = h + f[15:0];
endmodule

// The next state of the random numbers.
module xorshift (
  input  wire [31:0] s,
  output wire [31:0] n
);
  wire [31:0] a = s ^ (s << 13);
  wire [31:0] b = a ^ (a >> 17);
  assign n = b ^ (b << 5);
endmodule

module chip (
  input  wire       clk,
  input  wire       rst,
  input  wire       in_valid,   // read in_char, when idle
  input  wire [6:0] in_char,
  input  wire       clear,      // with in_valid: forget the text before
  input  wire       loop,       // read each written character
  output reg        out_valid,
  output reg  [6:0] out_char,
  output wire       busy
);
  localparam IDLE = 3'd0, EMB = 3'd1, ZD = 3'd2, CD = 3'd3, BD = 3'd4, HD = 3'd5;
  reg  [2:0]  phase;
  reg         l;
  reg  [6:0]  j;
  reg  [2:0]  t;
  reg  [5:0]  tok;
  reg  [7:0]  zq;
  reg  [31:0] seed;
  reg  signed [19:0] best;
  reg  [5:0]  bi;
  assign busy = phase != IDLE;

  // Words read for each dot product, and the clock where its sum is ready.
  wire [2:0] n = phase == BD ? 3'd6 : 3'd4;
  wire issue = busy && t < n;
  wire ready = busy && t == n + 1;

  reg  [11:0] addr;
  always @* begin
    case (phase)
      EMB: addr = {4'd0, tok, 2'd0} + t;
      ZD:  addr = 12'd256 + (l ? 12'd1152 : 12'd0) + {j, 3'd0} + t;
      CD:  addr = 12'd260 + (l ? 12'd1152 : 12'd0) + {j, 3'd0} + t;
      BD:  addr = 12'd1024 + (l ? 12'd1152 : 12'd0) + j * 6 + t;
      default: addr = 12'd2560 + {j, 2'd0} + t;
    endcase
  end
  wire [63:0] word;
  rom rom (.a(addr), .w(word));
  wire signed [10:0] b;
  bias bias (.a({l, phase == CD, j[6:0]}), .b(b));

  // The second stage: the word and the values it multiplies.
  reg  [63:0]  w2;
  reg  [127:0] a2;
  reg          on2, first2, emb2;
  reg  [1:0]   k2;
  reg  signed [19:0] acc;
  wire signed [15:0] s;
  dot16 dot (.w(w2), .a(a2), .s(s));

  wire signed [19:0] p = acc + 4 * b;
  wire [7:0] z;
  gate gz (.p(p), .z(z));
  wire signed [7:0] cq;
  act #(.W(20), .SH(10), .LIM(1024)) actc (.v(p), .a(cq));

  // Lane i holds x[16 k + i] and of each layer the memory h[16 k + i].
  wire [127:0] ax, ah;
  wire [255:0] hl;
  wire [3:0]   slot = l * 6 + j[6:4];
  wire signed [15:0] hj = hl[16 * j[3:0] +: 16];
  wire signed [15:0] hn;
  remember mem (.h(hj), .z(zq), .c(cq), .n(hn));
  wire clr = rst || (phase == IDLE && in_valid && clear);
  genvar i;
  for (i = 0; i < 16; i = i + 1) begin : lane
    reg signed [19:0] x [0:3];
    reg signed [15:0] h [0:11];
    wire mine = j[3:0] == i;
    assign hl[16*i +: 16] = h[slot];
    act #(.W(20), .SH(10), .LIM(1024)) actx (.v(x[t[1:0]]), .a(ax[8*i +: 8]));
    act #(.W(16), .SH(15), .LIM(32767)) acth (.v(t < 6 ? h[l * 6 + t] : 16'sd0), .a(ah[8*i +: 8]));
    integer q;
    always @(posedge clk) begin
      if (clr)
        for (q = 0; q < 12; q = q + 1) h[q] <= 0;
      else if (phase == CD && ready && mine)
        h[slot] <= hn;
      if (on2 && emb2)
        x[k2] <= $signed(w2[4*i +: 4]) * 128;
      else if (phase == BD && ready && mine)
        x[j[5:4]] <= x[j[5:4]] + acc;
    end
  end

  wire [31:0] seed_n;
  xorshift rng (.s(seed), .n(seed_n));
  wire signed [13:0] gn;
  gumbel gum (.r(seed_n[31:24]), .g(gn));
  wire signed [19:0] score = acc + gn;
  wire        take = j == 0 || score > best;
  wire [5:0]  win = take ? j[5:0] : bi;
  wire [5:0]  in_tok;
  wire [6:0]  win_char;
  chars chars (.c(in_char), .t(in_tok), .u(win), .d(win_char));

  always @(posedge clk) begin
    out_valid <= 0;
    on2 <= issue && !rst;
    first2 <= t == 0;
    emb2 <= phase == EMB;
    k2 <= t[1:0];
    w2 <= word;
    a2 <= phase == BD ? ah : ax;
    if (on2 && !emb2) acc <= (first2 ? 20'sd0 : acc) + s;
    if (rst) begin
      phase <= IDLE;
      seed <= 32'h2545f491;
    end else begin
      if (busy) t <= t + 1;
      case (phase)
        IDLE: if (in_valid) begin
          tok <= in_tok;
          phase <= EMB;
          t <= 0;
        end
        EMB: if (ready) begin phase <= ZD; l <= 0; j <= 0; t <= 0; end
        ZD:  if (ready) begin zq <= z; phase <= CD; t <= 0; end
        CD:  if (ready) begin
          phase <= j == 95 ? BD : ZD;
          j <= j == 95 ? 7'd0 : j + 1;
          t <= 0;
        end
        BD:  if (ready) begin
          if (j == 63) begin
            phase <= l ? HD : ZD;
            l <= !l;
            j <= 0;
          end else
            j <= j + 1;
          t <= 0;
        end
        HD:  if (ready) begin
          seed <= seed_n;
          best <= take ? score : best;
          bi <= win;
          j <= j + 1;
          t <= 0;
          if (j == 63) begin
            out_valid <= 1;
            out_char <= win_char;
            tok <= win;
            j <= 0;
            phase <= loop ? EMB : IDLE;
          end
        end
        default: phase <= IDLE;
      endcase
    end
  end
endmodule
