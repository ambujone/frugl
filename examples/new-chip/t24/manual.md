# Tarn T24 Tensor Coprocessor: Programmer's Manual

Revision 1.0. This manual describes the programming model, the machine code and the simulator `chipsim`.

## Contents

1. Overview
2. Conventions
3. Machine state
4. Memories
5. Number formats and arithmetic rules
6. Program flow
7. Instruction word and common fields
8. Sequencer instructions
9. Scalar instructions
10. Row pointer and scalar memory instructions
11. Transfer instructions
12. Vector instructions
13. Mask instructions
14. Faults
15. Clock model
16. The simulator
17. Worked examples
18. Quick reference
19. What the T24 does not have

---

## 1. Overview

The T24 is a single-core, in-order coprocessor for f32 and i32 work. Its parts are:

| Part | Size | Purpose |
|---|---|---|
| **Reel** | 2,097,152 words of 40 bits | Program store. Read by the sequencer only. |
| **Deep** | 134,217,728 words of 32 bits (512 MiB) | External memory. Reached by transfers, by single-word requests and by indexed vector access. |
| **Tray** | 18,432 words of 32 bits (72 KiB) = 768 rows of 24 words | On-chip memory. The vector unit loads and stores whole rows. |
| **Sequencer** | 12-entry stack | Forward skips, hardware loops, calls. There is no backward jump. |
| **Scalar unit** | 4 accumulators `w0..w3`, 128 cells `c0..c127`, 1 flag `T` | Addresses, counts, scalar arithmetic. |
| **Vector unit** | 16 registers of 24 lanes, 4 accumulating registers, 4 masks | f32 and i32 lane arithmetic. |
| **Slow unit** | 1 result register | Vector divide, square root, reciprocal. |
| **Transfer channels** | 2 (`x0`, `x1`) | 2D block moves between deep and tray, running beside the program. |

Points that differ from many other processors, in one place:

- The vector length is 24 lanes, not a power of two.
- The program store is played forwards. Repetition exists only as loops held by the sequencer.
- A scalar operation takes its first source from one of only four accumulators and its second from a cell or an
  immediate. The result goes to an accumulator. The cell file is a RAM with a single port, which is why no
  instruction names two cells.
- The vector registers lie in two banks (even and odd numbers) with one read port each. Two different source
  registers of one instruction must come from different banks.
- Deep and tray are addressed in 32-bit words. There are no byte or halfword accesses.
- A transfer *holds* its memory ranges until the program executes `xwait`. Touching a held range is a fault,
  not a race.
- The divide / square root result and the single-word deep reads are collected by a separate instruction.

## 2. Conventions

- Bit 0 is the least significant bit. `[h:l]` is the field from bit h down to bit l, both included.
- `sx(x)` is sign extension to 32 bits. `<<`, `>>` are logical shifts, `>>>` is the arithmetic right shift.
- All address and integer arithmetic is modulo 2^32 unless stated otherwise.
- `popcount(x)` is the number of one bits.
- *Issue* is the clock at which an instruction leaves the sequencer (chapter 15).
- A *fault* stops the machine for good (chapter 14). There are no traps or handlers.
- A *reserved* bit must be 0. A reserved bit that is 1 makes the instruction illegal (`E-ILLEGAL`).
- Mnemonics are those printed by the simulator. No assembler is supplied; programs are binary.

## 3. Machine state

All state is zero at start. The program starts at reel address 0.

| Name | Width | Description |
|---|---|---|
| `pc` | 21 bits | Reel address of the current instruction. |
| `w0..w3` | 32 | Accumulators. Hold i32 or f32 bit patterns; the instruction decides. |
| `c0..c123` | 32 | Cells. Written by `put` and `putk` only. |
| `c124..c127` | 32 | Read-only mirrors: reading `c124+k` gives the current value of `w`k. Encoding one as a destination is illegal. |
| `T` | 1 | Scalar condition flag. Written by `cmp` only. |
| `v0..v15` | 24 x 32 | Vector registers. Even bank: `v0, v2, ... v14`. Odd bank: `v1, v3, ... v15`. Lane 0 is at the lowest tray address. |
| `q0..q3` | 24 x 32 | Accumulating registers. Written by `v.fmac`, `v.fmacn`, `v.imac`, `qset`, `qclr`; read by `qget`. |
| `m0..m3` | 24 | Masks. Bit i belongs to lane i. |
| `p0..p7` | 2 x 32 | Row pointers. Each has a signed `row` and a signed `step`. |
| `x0, x1` | 6 x 32 | Parameters of the transfer channels, and an *outstanding* state (chapter 11). |
| fetch queue | 4 x 32 | Responses of `fetch`, first in first out. |
| slow result | 24 x 32 | Result of the slow unit and a *pending* state. |
| sequencer stack | 12 frames | Loop frames and call frames, shared. |

The mirrors make it possible to combine two accumulators, or to use an accumulator wherever a cell is accepted:
`add w0, w1, c126` computes `w0 = w1 + w2`. A mirror is read before the instruction writes its result.

## 4. Memories

### 4.1 Deep

Deep has 2^27 words. Deep word address A covers the bytes 4A to 4A+3 of the outside (host) view, least
significant byte first. The outside world numbers bytes; the T24 can only move whole words. To change one byte
or one 16-bit value, a program reads the word, merges and writes it back.

An address is a 32-bit unsigned number. Any value of 134,217,728 (`0x08000000`) or more is out of range (`E-DEEP`).

Deep is reached by

- `xin` / `xout` transfers to and from the tray (chapter 11),
- `fetch` / `recv` and `post`, one word at a time (chapter 10),
- `draw` and `strew`, one word per lane with a separate address for each lane (chapter 12).

All of these see each other in program order, provided the rules on held ranges (11.3) are obeyed. In particular, a `fetch` sees every `post`
and `strew` before it, and a `post` after a `fetch` does not change the value already requested.

### 4.2 Tray

The tray has 18,432 words, addresses 0 to 18431. Row r (0 to 767) is the 24 words 24r to 24r+23. Three units use
it with different granularity:

| User | Unit of address | Alignment |
|---|---|---|
| `v.ld`, `v.st` | row number, through a row pointer | always a whole row; there is no unaligned vector access |
| transfers | word address | multiple of 4 words at the start of each line; any length |
| `tget`, `tput` | word address | any word |

### 4.3 Reel

The reel has 2^21 = 2,097,152 words of 40 bits. It cannot be read or written by the program. A program may have
at most that many instructions. Reaching an address at or beyond the end of the loaded program is a fault
(`E-PC`); every program ends with `stop`.

## 5. Number formats and arithmetic rules

### 5.1 Integers

i32 is two's complement. Add, subtract and multiply wrap modulo 2^32; signed and unsigned give the same bits.
`umulh` gives the high 32 bits of the unsigned 64-bit product. Shift amounts use the low 5 bits of the second operand; the rest is ignored.
There is no integer divide.

### 5.2 Floating point

f32 is IEEE 754 binary32. The following holds in the scalar unit, the vector unit and the slow unit:

- Rounding is to nearest, ties to even. There is no other mode and there are no status flags or traps.
- Add, subtract, multiply, divide, square root and reciprocal are correctly rounded. (The reciprocal is exactly `1.0 / x`.)
- Subnormal numbers are kept, both as inputs and as results. Nothing is flushed.
- Overflow gives infinity. `x / 0` gives infinity with the sign of the quotient for x nonzero, `0 / 0` gives NaN. The square root of a
  negative nonzero number is NaN; the square root of -0 is -0.
- `x - x` is +0 for finite x.
- **NaN results are canonical.** Whenever an arithmetic operation gives NaN, the bits are `0x7FC00000`. Payload
  and sign of input NaNs are lost. Arithmetic here means: `fadd fsub frsub fmul fmin fmax ffloor fceil ftrunc fnear`,
  the f32 multiply-accumulates, the slow unit and the f32 reductions.
- Operations that only move or patch bits (`mov`, `fneg`, `fabs`, `sel`, `v.fill`, `v.slip`, `v.perm`, loads, stores, transfers,
  `qset`, `qget` ...) keep NaN bits as they are. `fneg` flips bit 31 and `fabs` clears bit 31, also of a NaN.

`fmin` and `fmax`: if either input is NaN the result is the canonical NaN. Otherwise the smaller (larger)
number, with -0 treated as smaller than +0.

### 5.3 Comparisons

f32 comparisons are IEEE: -0 equals +0; if an input is NaN, `fne` is true and all others are false.

### 5.4 Conversions

| Function | Result |
|---|---|
| `i2f` | signed i32 to f32, rounded to nearest even |
| `u2f` | unsigned 32-bit integer to f32, rounded to nearest even |
| `f2iz` | f32 to signed i32, rounded toward zero |
| `f2in` | f32 to signed i32, rounded to nearest, ties to even |

`f2iz` and `f2in` saturate: results above 2^31-1 (also +infinity) give `0x7FFFFFFF`, results below -2^31 (also -infinity) give
`0x80000000`, NaN gives 0. There is no f32 to unsigned conversion.

`ffloor`, `fceil`, `ftrunc`, `fnear` (ties to even) round to an integral f32. A zero result has the sign of the input
(`fceil(-0.5)` is -0). Infinities are returned unchanged.

### 5.5 Multiply-accumulate

`v.fmac` is **not** fused. The product is rounded to f32, then the sum is rounded to f32.

## 6. Program flow

The reel is read ahead in one direction, so there is no jump to a lower address. A program flows with:

- `skip`: go forward over n instructions, always or depending on `T`;
- `loop` / `loopx`: repeat the next n instructions;
- `leave`: end the innermost loop early;
- `call` / `ret`: subroutines at an absolute reel address (the only way to reach a lower address besides a loop).

### 6.1 Loop frames

`loop n, len` at address P has the *body* P+1 ... P+len and the *end* E = P+1+len, the first address after the body.
It pushes a frame (start P+1, end E, index 0, count n). Whenever the next instruction address
equals the end of the frame on top of the stack, in whatever way it was reached (falling through the last body instruction, a `skip`
to the end, a `ret` to the end, the end of an inner loop), the sequencer increments the index and

- goes back to the start if iterations remain, or
- removes the frame and goes on at E. If E is also the end of the frame now on top, the same rule
  is applied to that frame, and so on.

So inner and outer loops may end at the same address. Going back costs no clocks.

Rules:

- The body has at least one instruction (`len` = 0 is illegal).
- A count of zero, or a negative count, skips the body: execution continues at E and no frame is pushed.
- A loop started in the body of another loop (in the same routine) must end at or before the end of the outer one. Otherwise `E-SEQ`.
- A `skip` in a loop body may go to the loop's end (this starts the next iteration) but not beyond it (`E-SEQ`).
- The count is read once, when the loop starts.
- To leave two loops, set `T` and use `leave.t` after the inner loop.

### 6.2 Calls

`call` pushes a call frame, `ret` removes it. A routine entered by `call` cannot see the caller's loops: `leave`
and `lidx` work only on loops opened since the last `call`, and the skip and nesting rules above
apply only to these. `ret` is legal only when all loops the routine opened are closed; use `leave`, or skip to
the end, first. The end check of 6.1 is not made while a call frame is on top.

Loop frames and call frames share the 12 entries. Pushing a thirteenth is `E-SEQ`. Nothing is saved by `call`: all registers are shared.

## 7. Instruction word and common fields

An instruction is 40 bits. Bits [39:32] are the opcode, bits [31:0] depend on it. A program file holds the words in order,
5 bytes each, least significant byte first: the word `0x24_00400000` is stored as `00 00 40 00 24`.

In the encoding tables of this manual, `[h:l]=0` is not listed separately: **every bit of [31:0] that is not named in
the description of an instruction is reserved and must be 0.**

### 7.1 `OP16`: cell or 16-bit immediate

Many instructions have a second operand of this form. It has a selector bit K, at the position given with the instruction, and bits [15:0]:

- K = 0: the operand is the cell with number [6:0]. Bits [15:7] are reserved (0).
- K = 1: the operand is `sx([15:0])`, a number from -32768 to 32767.
- K = 1 in the f32 functions of the scalar unit (`alu` functions 16 to 21, `cmp` functions 0 to 5): the operand is the bit pattern
  `[15:0] << 16`. This gives every f32 whose low 16 bits are zero, for example `0x3F80` = 1.0, `0x4020` = 2.5,
  `0xBF00` = -0.5.

Disassembly: `c17` or `#-5` or `#0x3f800000(1)`.

### 7.2 `SRCB`: second vector operand

| Kind [19:18] | Operand | Fields | Disassembly |
|---|---|---|---|
| 0 | vector register | [3:0] register; [11:4] reserved | `v5` |
| 1 | one lane of a vector register, given to all 24 lanes | [3:0] register, [8:4] lane 0..23; [11:9] reserved | `v5[17]` |
| 2 | a cell, given to all 24 lanes | [6:0] cell (mirrors allowed); [11:7] reserved | `c17` |
| 3 | illegal | | |

A lane field above 23 is illegal. There is no immediate form.

### 7.3 `GUARD`: lane guard, bits [23:20]

| [23:20] | Meaning | Disassembly |
|---|---|---|
| `0000` | all lanes active | |
| `10mm` | lane i is active if bit i of mask `m`mm is 1 | `?m2` |
| `11mm` | lane i is active if bit i of mask `m`mm is 0 | `?!m2` |
| `0001` to `0111` | illegal | |

Inactive lanes of the destination keep their old value. (Exceptions: `v.cmp`, whose inactive mask bits become 0,
and `v.red`, where inactive lanes do not take part.)
A guarded register move `v.mov vd, va ?m1` is the select operation of the vector unit.

### 7.4 The bank rule

Even and odd vector registers are two register banks with one read port each. If an instruction reads two vector registers `va` and `vb`, then either

- `va` and `vb` are the same register (one read feeds both inputs), or
- one of them is even and the other odd.

Otherwise the fault is `E-BANK`. The rule applies to `SRCB` kinds 0 **and** 1, to `v.slip`, `v.perm` and `strew`
(value and index). It does not apply to the destination, to old values kept by a guard, to cells, or to `q` registers.
The destination may be any register, also one of the sources; sources are read before the destination is written.

## 8. Sequencer instructions

`COND` [31:30]: 0 always (no suffix), 1 if T = 1 (`.t`), 2 if T = 0 (`.f`), 3 illegal.

### 8.1 `stop #code`: opcode 0x01

`[7:0]` code.

Ends the program. Code 0 is success. Any other code ends the program with an error: no memory is given back (16.2).
`stop #0` with an outstanding transfer on a channel is a fault (`E-OPEN`), since its data cannot be relied on; execute `xwait` first. An uncollected
`fetch` or slow result does not matter.

### 8.2 `skip n`, `skip.t n`, `skip.f n`: opcode 0x02

`[31:30]` COND, `[20:0]` n (0 to 2097151).

```
if COND: next = pc + 1 + n        // n instructions are skipped; n = 0 does nothing
```
`E-SEQ` if taken and a loop is on top of the stack with next > its end.

### 8.3 `loop count, len`: opcode 0x03

`[31]` K, `[30:20]` count, `[19:0]` len (1 to 1048575; 0 is illegal).
K = 1: the count is the unsigned number [30:20], 0 to 2047. K = 0: the count is the signed value of the cell with number [26:20], and [30:27] are reserved.

```
E = pc + 1 + len
if a loop is on top of the stack and E > its end: fault E-SEQ
if count <= 0: next = E
else: push loop frame(start = pc + 1, end = E, index = 0, count)
```

### 8.4 `loopx len`: opcode 0x04

`[19:0]` len (1 to 1048575). As `loop`, without a count: the loop ends only by `leave`. The index wraps at 2^32.

### 8.5 `leave`, `leave.t`, `leave.f`: opcode 0x05

`[31:30]` COND.

```
if top of the stack is not a loop frame: fault E-SEQ      // checked even if COND is false
if COND: next = end of that loop; remove the frame
```
Like any arrival at an address, this then counts for an outer loop that ends at the same address.

### 8.6 `call target`: opcode 0x06

`[20:0]` absolute reel address. Pushes a call frame with return address pc + 1; next = target.

### 8.7 `ret`: opcode 0x07

`[31:0]` reserved. `E-SEQ` if the top of the stack is not a call frame. Removes it; next = return address.

### 8.8 `lidx wd, depth`: opcode 0x08

`[31:30]` wd, `[3:0]` depth.

`wd` = the index (0 for the first iteration) of the loop `depth` levels out: depth 0 is the innermost loop. `E-SEQ` if there are not that
many loops open in the current routine.

### 8.9 `idle`: opcode 0x09

`[31:0]` reserved. Does nothing for one clock.

## 9. Scalar instructions

### 9.1 `alu`: opcode 0x10

`[31:30]` wd, `[29:28]` wa, `[27]` K, `[26:21]` function, `[15:0]` OP16.
With a = wa and b = the OP16 operand: `wd = f(a, b)`.

| Function | Mnemonic | Result | | Function | Mnemonic | Result |
|---|---|---|---|---|---|---|
| 0 | `mov wd, b` | b; wa must be 0 | | 10 | `shr` | a >> (b & 31), logical |
| 1 | `add` | a + b | | 11 | `sar` | a >>> (b & 31), arithmetic |
| 2 | `sub` | a - b | | 12 | `min` | signed minimum |
| 3 | `rsub` | b - a | | 13 | `max` | signed maximum |
| 4 | `mul` | low 32 bits of a * b | | 14 | `sel` | T ? a : b |
| 5 | `umulh` | high 32 bits of unsigned a * b | | 16 | `fadd` | a + b, f32 |
| 6 | `and` | a & b | | 17 | `fsub` | a - b, f32 |
| 7 | `or` | a \| b | | 18 | `frsub` | b - a, f32 |
| 8 | `xor` | a ^ b | | 19 | `fmul` | a * b, f32 |
| 9 | `shl` | a << (b & 31) | | 20 / 21 | `fmin` / `fmax` | see 5.2 |

Other function codes are illegal. Functions 16 to 21 use the high-half immediate (7.1). In `mov`, `sel` and all integer functions the immediate is sign extended;
for `umulh` it is sign extended and then taken as unsigned.
Written `op wd, wa, b`, for example `sub w1, w0, #3`.

### 9.2 `cmp.f wa, b`: opcode 0x11

`[29:28]` wa, `[27]` K, `[26:21]` function, `[15:0]` OP16. `T = wa f b`.

| Function | Name | True if | | Function | Name | True if |
|---|---|---|---|---|---|---|
| 0 | `feq` | a = b | | 8 | `ieq` | a = b |
| 1 | `fne` | not (a = b), true for NaN | | 9 | `ine` | a != b |
| 2 | `flt` | a < b | | 10 | `ilt` | a < b signed |
| 3 | `fle` | a <= b | | 11 | `ile` | a <= b signed |
| 4 | `fgt` | a > b | | 12 | `igt` | a > b signed |
| 5 | `fge` | a >= b | | 13 | `ige` | a >= b signed |
| | | | | 14 | `ult` | a < b unsigned |
| | | | | 15 | `uge` | a >= b unsigned |

Codes 6, 7 and 16 to 63 are illegal. Functions 0 to 5 use the high-half immediate. For `ult` and `uge` the immediate is sign extended, then taken as unsigned.

### 9.3 `u.f wd, wa`: opcode 0x12

`[31:30]` wd, `[29:28]` wa, `[26:21]` function. Unary functions, the same table as for vectors (12.4):

| Function | Name | Result | | Function | Name | Result |
|---|---|---|---|---|---|---|
| 0 | `mov` | a | | 6 | `f2in` | f32 to i32, nearest even |
| 1 | `fneg` | a with bit 31 inverted | | 7 | `ffloor` | round down |
| 2 | `fabs` | a with bit 31 cleared | | 8 | `fceil` | round up |
| 3 | `i2f` | i32 to f32 | | 9 | `ftrunc` | round toward zero |
| 4 | `u2f` | unsigned to f32 | | 10 | `fnear` | round to nearest even |
| 5 | `f2iz` | f32 to i32, toward zero | | 11 | `clz` | number of leading zero bits, 32 for a = 0 |

Other codes are illegal. See 5.4 for the details.

### 9.4 `ldhi wd, #imm`: opcode 0x13

`[31:30]` wd, `[15:0]` imm. `wd = (imm << 16) | (wd & 0xFFFF)`. After `mov wd, #low` this makes any 32-bit constant.

### 9.5 `put cd, wa`: opcode 0x14

`[29:28]` wa, `[6:0]` cd (0 to 123; 124 to 127 are illegal). `cd = wa`.

### 9.6 `putk cd, #imm`, `putk.hi cd, #imm`: opcode 0x15

`[31:25]` cd (0 to 123), `[24]` H, `[23:0]` imm.

H = 0 (`putk`): `cd = sx(imm)`, a number from -8388608 to 8388607.
H = 1 (`putk.hi`): `cd = imm << 8`. The disassembly shows the shifted value.

### 9.7 `flag wd`: opcode 0x16

`[31:30]` wd. `wd = T` (0 or 1).

## 10. Row pointer and scalar memory instructions

### 10.1 `pset`, `pstep`, `padd`: opcode 0x20

`[31:29]` pointer p, `[28:27]` action, `[16]` K, `[15:0]` OP16.

| Action | Mnemonic | Operation |
|---|---|---|
| 0 | `pset p, b` | p.row = b |
| 1 | `pstep p, b` | p.step = b |
| 2 | `padd p, b` | p.row = p.row + b |
| 3 | illegal | |

Pointers hold any 32-bit number. The range is checked only when a row is accessed.

### 10.2 `pget wd, p`: opcode 0x21

`[31:30]` wd, `[29:27]` p. `wd = p.row`. The step cannot be read.

### 10.3 Address form of `tget`, `tput`, `fetch`, `post`

`[22]` A, `[29:23]` cell, `[15:0]` off.

```
A = 0:  address = cell value + sx(off)      // modulo 2^32; printed [c5+off]
A = 1:  address = sx(off)                   // [29:23] reserved; printed [#off]
```
The address counts 32-bit words. Mirrors are allowed as the cell, so an address may come from an accumulator.
Negative results are large unsigned numbers and thus out of range.

### 10.4 `tget wd, [address]`: opcode 0x22; `tput wa, [address]`: opcode 0x23

`[31:30]` wd or wa; address form 10.3.
`tget`: `wd = tray[address]`. `tput`: `tray[address] = wa`. `E-TRAY` if address > 18431; `E-BUSY` as in 11.3.

### 10.5 `fetch [address]`: opcode 0x24

Address form 10.3; `[31:30]` reserved. Requests one deep word and appends it to the fetch queue. The word is read from
deep at this point of the program. `E-DEEP` if out of range, `E-BUSY` as in 11.3, `E-FIFO` if four responses are already uncollected.

### 10.6 `recv wd`: opcode 0x25

`[31:30]` wd. Takes the oldest response from the fetch queue into `wd`, waiting until it has arrived.
`E-FIFO` if there is no uncollected fetch.

### 10.7 `post wa, [address]`: opcode 0x26

`[31:30]` wa; address form 10.3. `deep[address] = wa`. `E-DEEP`, `E-BUSY` as above. No instruction is needed to complete it.

## 11. Transfer instructions

A channel moves a block of *lines*. A line is `count` consecutive words in both memories; from line to line
the deep address advances by `dstep` and the tray address by `tstep`.

### 11.1 `xset x.field, b`: opcode 0x28

`[31]` channel, `[30:28]` field, `[27]` K, `[15:0]` OP16.

| Field | Name | Meaning | Limits |
|---|---|---|---|
| 0 | `deep` | deep word address of line 0 | unsigned, any word |
| 1 | `tray` | tray word address of line 0 | unsigned, multiple of 4 |
| 2 | `count` | words per line | unsigned, 0 to 18432 |
| 3 | `lines` | number of lines | unsigned, 0 to 4096 |
| 4 | `dstep` | deep step from line to line, in words | signed |
| 5 | `tstep` | tray step from line to line, in words | signed, multiple of 4 |
| 6, 7 | | illegal | |

Parameters are only checked by `xin` and `xout`. They keep their values after a transfer, so a following transfer needs to
set only what changes (including, if it matters, `dstep` and `tstep`). Setting a parameter while the
channel has an outstanding transfer is allowed and affects the next transfer only.

### 11.2 `xin x`, `xout x`: opcode 0x29

`[31]` channel, `[30]` direction: 0 `xin` (deep to tray), 1 `xout` (tray to deep).

```
if channel is outstanding:             fault E-CHAN
if count > 18432 or lines > 4096:      fault E-SIZE
if count != 0 and lines != 0:
    if tray % 4 != 0 or tstep % 4 != 0:            fault E-ALIGN     // tstep also if lines = 1
    if any word of any line lies outside deep:     fault E-DEEP      // addresses are not wrapped
    if any word of any line lies outside the tray: fault E-TRAY
    check held ranges (11.3):                      fault E-BUSY
    for j = 0 .. lines-1, in this order:
        for i = 0 .. count-1:
            xin:  tray[tray + j*tstep + i] = deep[deep + j*dstep + i]
            xout: deep[deep + j*dstep + i] = tray[tray + j*tstep + i]
channel becomes outstanding
```

Lines may overlap; later lines win. `count` = 0 or `lines` = 0 moves nothing, checks no address and holds
no range, but the channel still becomes outstanding.

### 11.3 Outstanding transfers and held ranges

A transfer is outstanding from `xin` / `xout` until `xwait` on that channel is executed. This is a property of the program order: it does not end by itself when enough clocks have passed.

An outstanding transfer holds two ranges, one in each memory. The *hull* of the lines in a memory is the range from the lowest word
to the highest word of all lines, **including the gaps between lines**.

| Outstanding | Tray hull | Deep hull |
|---|---|---|
| `xin` | no access | no writes (reads are allowed) |
| `xout` | no writes (reads are allowed) | no access |

Any forbidden access by `v.ld`, `v.st`, `tget`, `tput`, `fetch`, `post`, `draw`, `strew`, or by a transfer started on the other
channel, is the fault `E-BUSY`. For a transfer on the other channel its own hulls are compared: a second transfer reads its source hull and writes its destination hull.
A `v.st` counts as writing its whole row even if guarded; `draw` and `strew` count only active lanes.

### 11.4 `xwait x`: opcode 0x2A

`[31]` channel. Waits until the transfer of the channel is complete and ends the outstanding state. If the channel has
no outstanding transfer, nothing happens.

## 12. Vector instructions

Fields used throughout: `[31:28]` vd, `[27:24]` va, `[23:20]` GUARD, `[19:18]` kind, `[17:12]` function, `[11:0]` rest of SRCB.

### 12.1 `v.ld vd, [p+off]`, with `+`: opcode 0x30

`[31:28]` vd, `[27:25]` p, `[24]` U, `[7:0]` off (signed, -128 to 127, in rows).

```
r = p.row + sx(off)                    // computed without wrap
if r < 0 or r > 767: fault E-TRAY
vd = tray[24r .. 24r+23]
if U: p.row = p.row + p.step           // off is not added to the pointer
```
Printed `v.ld v3, [p1+0]+` when U = 1. Loads have no guard. `E-BUSY` as in 11.3.

### 12.2 `v.st va, [p+off]`, with `+`: opcode 0x31

`[31:28]` the register to store, `[27:25]` p, `[24]` U, `[23:20]` GUARD, `[7:0]` off.
As `v.ld`, but writes the active lanes to the row. Words of inactive lanes are left alone.

### 12.3 `v.f vd, va, b`: opcode 0x32

`[31:28]` vd, `[27:24]` va, `[23:20]` GUARD, `[19:18]` + `[11:0]` SRCB, `[17:12]` function. For each active lane i: `vd[i] = f(va[i], b[i])`. Bank rule.

| Function | Name | Result | | Function | Name | Result |
|---|---|---|---|---|---|---|
| 0 | `fadd` | a + b, f32 | | 11 | `imul` | low 32 bits of a * b |
| 1 | `fsub` | a - b, f32 | | 12 | `imin` | signed minimum |
| 2 | `frsub` | b - a, f32 | | 13 | `imax` | signed maximum |
| 3 | `fmul` | a * b, f32 | | 14 | `and` | a & b |
| 4 | `fmin` | see 5.2 | | 15 | `or` | a \| b |
| 5 | `fmax` | see 5.2 | | 16 | `xor` | a ^ b |
| 8 | `iadd` | a + b | | 17 | `shl` | a << (b & 31) |
| 9 | `isub` | a - b | | 18 | `shr` | a >> (b & 31), logical |
| 10 | `irsub` | b - a | | 19 | `sar` | a >>> (b & 31), arithmetic |

Codes 6, 7 and 20 to 63 are illegal. Note that these codes differ from the scalar `alu` codes.

### 12.4 `v.f vd, va`: opcode 0x34

`[31:28]` vd, `[27:24]` va, `[23:20]` GUARD, `[17:12]` function. For each active lane `vd[i] = f(va[i])`, with the functions of
table 9.3 (`v.mov`, `v.fneg`, `v.fabs`, `v.i2f`, `v.u2f`, `v.f2iz`, `v.f2in`, `v.ffloor`, `v.fceil`, `v.ftrunc`, `v.fnear`, `v.clz`).

### 12.5 `v.cmp.f md, va, b`: opcode 0x33

`[29:28]` md, `[27:24]` va, `[23:20]` GUARD, `[19:18]` + `[11:0]` SRCB, `[17:12]` function from table 9.2. Bank rule.

```
md[i] = lane i active ? (va[i] f b[i]) : 0      for i = 0..23
```
The guard mask may be md itself.

### 12.6 `v.fmac`, `v.fmacn`, `v.imac` `qd, va, b`: opcode 0x35

`[29:28]` qd, `[27:24]` va, `[23:20]` GUARD, `[19:18]` + `[11:0]` SRCB, `[17:12]` function. Bank rule for va and vb. For each active lane:

| Function | Name | Operation |
|---|---|---|
| 0 | `v.fmac` | qd[i] = qd[i] + (va[i] * b[i]), f32, two roundings |
| 1 | `v.fmacn` | qd[i] = qd[i] - (va[i] * b[i]), f32, two roundings |
| 2 | `v.imac` | qd[i] = qd[i] + va[i] * b[i], i32 wrapping |

Other codes are illegal.

### 12.7 `qclr qd`, `qset qd, va`: opcode 0x36

`[29:28]` qd, `[12]` S, `[27:24]` va if S = 1 (reserved if S = 0).
S = 0 (`qclr`): all lanes of qd become 0 (+0.0). S = 1 (`qset`): `qd = va`.

### 12.8 `qget vd, qa`: opcode 0x37

`[31:28]` vd, `[25:24]` qa. `vd = qa`. This is the only way to read a `q` register.

### 12.9 Slow unit: `slow.fdiv va, b`, `slow.fsqrt va`, `slow.frcp va`: opcode 0x38

`[27:24]` va, `[17:12]` function: 0 `fdiv`, 1 `fsqrt`, 2 `frcp`; others illegal.
`fdiv` has a second operand in `[19:18]` + `[11:0]` SRCB, with the bank rule; for `fsqrt` and `frcp` these bits are reserved.

Starts `va / b`, `sqrt(va)` or `1.0 / va` on all 24 lanes, correctly rounded. The operands are read at the start and may be overwritten afterwards.
The unit has one result register: starting again before the result was
collected is the fault `E-SLOW`.

### 12.10 `collect vd`: opcode 0x39

`[31:28]` vd, `[23:20]` GUARD. Waits for the slow unit and copies its result to the active lanes of vd. The unit is then
free again. `E-SLOW` if nothing was started since the last `collect`.

### 12.11 `v.fill vd, b`: opcode 0x3A; `v.iota vd, b`: opcode 0x3B

`[31:28]` vd, `[23:20]` GUARD, `[16]` K, `[15:0]` OP16 (integer immediate).
`v.fill`: `vd[i] = b`. `v.iota`: `vd[i] = b + i`, i32. Active lanes only; for `v.iota` i is always the lane number.

### 12.12 `v.slip vd, va, vb, n`: opcode 0x3C

`[31:28]` vd, `[27:24]` va, `[23:20]` vb, `[16]` K, `[15:0]` OP16 = n. Bank rule. No guard.

```
if n is not in 0..24: fault E-LANE
joined = va[0..23] followed by vb[0..23]
vd[i] = joined[i + n]
```
With va = vb this rotates by n lanes.

### 12.13 `v.perm vd, va, vb`: opcode 0x3D

`[31:28]` vd, `[27:24]` va, `[23:20]` vb. Bank rule. No guard. `vd[i] = va[vb[i]]` if vb[i], taken as unsigned, is below 24, otherwise 0.

### 12.14 `v.lane wd, va, n`: opcode 0x3E

`[31:30]` wd, `[27:24]` va, `[16]` K, `[15:0]` OP16 = n. `wd = va[n]`. `E-LANE` if n is not in 0..23.

### 12.15 `v.red.f wd, va`: opcode 0x3F

`[31:30]` wd, `[27:24]` va, `[23:20]` GUARD, `[17:12]` function. Combines the lanes to one scalar. An inactive lane is replaced by the neutral value.

| Function | Name | Result | Neutral value |
|---|---|---|---|
| 0 | `fsum` | f32 sum in the order below | -0.0 (`0x80000000`) |
| 1 | `fmin` | f32 minimum by 5.2 | +infinity |
| 2 | `fmax` | f32 maximum by 5.2 | -infinity |
| 3 | `isum` | i32 wrapping sum | 0 |
| 4 | `imin` | signed minimum | `0x7FFFFFFF` |
| 5 | `imax` | signed maximum | `0x80000000` |
| 6 | `ior` | bitwise or | 0 |

Other codes are illegal. With no active lane the result is the neutral value. `fsum` adds as a tree, with a rounding at each step:

```
a[i] = x[i] + x[i+12]     i = 0..11
b[i] = a[i] + a[i+6]      i = 0..5
c[i] = b[i] + b[i+3]      i = 0..2
result = (c[0] + c[1]) + c[2]
```

### 12.16 `draw vd, [c+vi]`: opcode 0x40

`[31:28]` vd, `[27:24]` index register vi, `[23:20]` GUARD, `[6:0]` cell c.

For each active lane, in the order 0 to 23: address = c + vi[i] (modulo 2^32); `E-DEEP` if out of range, `E-BUSY` as in 11.3; `vd[i] = deep[address]`.
vd may be vi.

### 12.17 `strew va, [c+vi]`: opcode 0x41

`[31:28]` value register va, `[27:24]` index register vi, `[23:20]` GUARD, `[6:0]` cell c. Bank rule for va and vi.

For each active lane, in the order 0 to 23: `deep[c + vi[i]] = va[i]`. If two lanes have the same address the higher lane wins. Faults as `draw`.
There is no indexed read-modify-write instruction.

## 13. Mask instructions

### 13.1 `m.f md, ma, mb`: opcode 0x42

`[29:28]` md, `[27:26]` ma, `[25:24]` mb, `[17:12]` function: 0 `and` (ma & mb), 1 `or` (ma | mb), 2 `xor` (ma ^ mb), 3 `andn` (ma & ~mb),
4 `not` (~ma; [25:24] reserved). Others illegal. Results have 24 bits.

### 13.2 `m.first md, b`: opcode 0x43

`[29:28]` md, `[16]` K, `[15:0]` OP16. Sets bits 0 to b-1 and clears the others; b is signed. b <= 0 gives no lanes, b >= 24 gives all.

### 13.3 `m.bits md, b`: opcode 0x44

`[29:28]` md, `[16]` K, `[15:0]` OP16. `md = b & 0xFFFFFF`.

### 13.4 `m.get wd, ma`, `m.count wd, ma`: opcode 0x45

`[31:30]` wd, `[29:28]` ma, `[12]` 0: `m.get`, `wd = ma` (zero extended); 1: `m.count`, `wd = popcount(ma)`.

## 14. Faults

A fault stops the machine at the faulting instruction. Nothing of deep is given back.
If an instruction breaks several rules, one of them is reported.

| Code | Cause |
|---|---|
| `E-ILLEGAL` | Undefined opcode or function, illegal field value, reserved bit set, mirror cell as destination. Raised only when the word is executed. |
| `E-BANK` | Two different source registers in the same bank (7.4). Raised only when executed. |
| `E-PC` | Execution reached an address at or beyond the end of the program. |
| `E-SEQ` | Stack overflow; skip or inner loop beyond the end of the loop; `leave` or `lidx` without such a loop; `ret` without call or in an open loop. |
| `E-TRAY` | Tray row or word address out of range. |
| `E-DEEP` | Deep word address out of range. |
| `E-ALIGN` | Transfer `tray` or `tstep` not a multiple of 4. |
| `E-SIZE` | Transfer `count` or `lines` too large. |
| `E-BUSY` | Access to a range held by an outstanding transfer (11.3). |
| `E-CHAN` | `xin` / `xout` on a channel with an outstanding transfer. |
| `E-OPEN` | `stop #0` with an outstanding transfer. |
| `E-FIFO` | Fifth uncollected `fetch`, or `recv` without `fetch`. |
| `E-SLOW` | Slow unit started again before `collect`, or `collect` without a start. |
| `E-LANE` | Lane number of `v.lane` or distance of `v.slip` out of range. |
| `E-LIMIT` | Instruction limit of the simulator reached (16.3). |

## 15. Clock model

The machine issues one instruction at a time, in order. Clocks matter for speed only, never for results: every early read
waits (is interlocked) or is a fault that depends on program order alone.

Let t be the clock at which an instruction arrives; t = 0 for the first. The instruction *waits* until all things listed under
"Waits for" are ready, which gives its issue clock s >= t. The next instruction arrives at s + *Occupancy*. Each vector register and `q` register has a clock at
which it is ready, all 0 at start; the instruction that writes it sets it to s + *Ready after* (replacing the old value).
Accumulators, cells, `T`, masks and pointers are always ready for the next instruction.

"Sources" are the vector registers read as va, vb (kinds 0 and 1), vi or the stored value. "Old vd" is waited for only if the instruction has a guard
other than `0000`. Other destinations are not waited for.

| Instruction | Waits for | Occupancy | Ready after |
|---|---|---|---|
| `stop`, `idle`, `lidx` | | 1 | |
| `skip`, `leave` | | 3 if taken, 1 if not | |
| `loop`, `loopx` | | 2, also for count <= 0 | |
| going back to the loop start, ending a loop | | 0 | |
| `call`, `ret` | | 3 | |
| `alu` functions 0 to 3, 6 to 14 | | 1 | |
| `mul`, `umulh` | | 2 | |
| `alu` f32 functions 16 to 21 | | 3 | |
| `cmp`, `ldhi`, `put`, `putk`, `flag` | | 1 | |
| `u.mov`, `u.fneg`, `u.fabs`, `u.clz` | | 1 | |
| other `u.` functions | | 3 | |
| `pset`, `pstep`, `padd`, `pget` | | 1 | |
| `tget` | | 2 | |
| `tput` | | 1 | |
| `fetch` | | 1 | response after 40 |
| `recv` | the response | 1 | |
| `post` | | 4 | |
| `xset` | | 1 | |
| `xin`, `xout` | | 1 | see below |
| `xwait` | end of the transfer, if outstanding | 1 | |
| `v.ld` | | 1 | vd 3 |
| `v.st` | source | 1 | |
| `v.` f32 functions 0 to 5, `v.imul` | sources, old vd | 1 | vd 4 |
| other two-operand functions of opcode 0x32 | sources, old vd | 1 | vd 2 |
| `v.mov`, `v.fneg`, `v.fabs`, `v.clz` | source, old vd | 1 | vd 2 |
| other functions of opcode 0x34 | source, old vd | 1 | vd 4 |
| `v.cmp` | sources | 2 | |
| `v.fmac`, `v.fmacn`, `v.imac` | sources (**not** the old qd) | 1 | qd 5 |
| `qclr` | | 1 | qd 1 |
| `qset` | source | 1 | qd 1 |
| `qget` | qa | 1 | vd 1 |
| `slow.fdiv` / `slow.fsqrt` / `slow.frcp` | sources | 1 | result 22 / 26 / 14 |
| `collect` | slow result, then old vd | 1 | vd 1 |
| `v.fill`, `v.iota` | old vd | 1 | vd 2 |
| `v.slip`, `v.perm` | sources | 1 | vd 3 |
| `v.lane` | source | 2 | |
| `v.red` | source | 8 | |
| `draw` with k active lanes | index, old vd | 40 + 2k | vd 40 + 2k |
| `strew` with k active lanes | sources | 4 + 4k | |
| mask instructions (chapter 13) | | 1 | |

The accumulating adders forward into themselves, so multiply-accumulates on the same `q` register can follow each other each clock.

**Transfers.** Both channels share one port to deep. A transfer issued at s begins at b = max(s + 2, end of the previously started transfer) and ends at

```
b + 30 + sum over all lines of (4 + 2 * B)
```

where B is the number of 16-word bursts the line touches in deep: `floor((a + count - 1) / 16) - floor(a / 16) + 1` for the line's deep address a. With `count` = 0
or `lines` = 0 the sum is 0. Long lines, and lines that start on a multiple of 16 words, are the cheapest. `fetch`, `post`, `draw` and `strew` do not compete for the port.

The total of a program is the clock after `stop`, whose occupancy is 1.

## 16. The simulator

### 16.1 Command line

```
chipsim PROGRAM MEMORY_IN MEMORY_OUT [options]
chipsim PROGRAM --disasm
```

- `PROGRAM`: machine code, 5 bytes per instruction, least significant byte first, first instruction at reel address 0. No header.
- `MEMORY_IN`: raw bytes, loaded into deep from byte 0. The rest of deep is zero. The file may have any length up to 512 MiB, also zero, and need not be a
  multiple of 4.
- `MEMORY_OUT`: after `stop #0`, the first N bytes of deep, where N is the length of `MEMORY_IN`. To get results back,
  `MEMORY_IN` must therefore be long enough to include them. It is written only on success.

### 16.2 Exit codes

| Code | Meaning |
|---|---|
| 0 | `stop #0`. `MEMORY_OUT` was written. |
| 1 | The host side failed: bad option, unreadable file, program length not a multiple of 5. One line on stderr. |
| 2 | `stop` with a code other than 0. `MEMORY_OUT` is not written. stderr: `stopped: pc=12 code=7`. |
| 3 | A fault. `MEMORY_OUT` is not written. One line on stderr. |

A fault line has the form

```
fault: pc=4 [v.fadd v0, v1, v3] E-BANK: v1 and v3 are in the same register bank
```

### 16.3 Options

| Option | Effect |
|---|---|
| `--stats` | After `stop`, print clocks and counts on stdout. |
| `--trace N` | Print the first N executed instructions with their results on stdout. |
| `--trace-from K` | With `--trace`: begin at executed instruction number K (counted from 0). |
| `--limit N` | Fault `E-LIMIT` when N instructions were executed without reaching `stop`. Default: practically unlimited. |
| `--disasm` | Print the program and exit with code 0. Nothing is executed and the memory files are not needed. |

Numbers may be decimal or `0x` hexadecimal. Options may stand anywhere on the command line.

**Statistics.** `clocks`, `instructions`, `stall clocks` (the sum of all waits s - t), then the executed instructions by class: `sequencer`
(opcodes 0x01 to 0x09), `scalar` (0x10 to 0x21 and the mask instructions), `scalar memory` (0x22 to 0x26), `transfer` (0x28 to 0x2A), `vector`
(0x30 to 0x41), then `words in` and `words out` moved by transfers. Statistics are not printed after a fault.

**Trace.** Each line has the number of the executed instruction, the clock t at which it arrived, the pc, the instruction and what it wrote:
accumulators and cells in hex, as i32 and as f32; vector and `q` registers as 24 hex words, lane 0 first; masks in hex; `z0` is the slow unit's result.
For `v.st`, `tput`, `post`, `strew`, `fetch` and transfers no data is shown (only the new pointer row of a stepped `v.st`).
The faulting instruction itself is not traced, only the fault line shows it.

**Disassembly.** Each line has the reel address, the word in hex and the mnemonic. Illegal words appear as `.word`
with the remark `; illegal`, breaches of the bank rule with `; bank conflict`.

## 17. Worked examples

The listings are the output of `--disasm`. All three examples were run with the simulator.

### 17.1 Adding two arrays with a run-time length

Deep word 0 holds the length n (up to 32 here because of where the arrays lie). x is at deep word 8, y at word 40, and the sum goes to word 72. In the tray, x uses rows 0-1,
y rows 2-3 and the result rows 4-5. The vector loop treats whole rows; the unused lanes of the last row hold zeros and their sums are
not transferred out.

```
      0  2400400000  fetch [#0]
      1  2500000000  recv w0
      2  1400000000  put c0, w0
      3  2808000008  xset x0.deep, #8
      4  2818000000  xset x0.tray, #0
      5  2820000000  xset x0.count, c0
      6  2838000001  xset x0.lines, #1
      7  2900000000  xin x0
      8  2888000028  xset x1.deep, #40
      9  2898000030  xset x1.tray, #48
     10  28a0000000  xset x1.count, c0
     11  28b8000001  xset x1.lines, #1
     12  2980000000  xin x1
     13  2000010000  pset p0, #0
     14  2008010001  pstep p0, #1
     15  2a00000000  xwait x0
     16  2a80000000  xwait x1
     17  0400000007  loopx 7
     18  1109600000  cmp.ile w0, #0
     19  0540000000  leave.t
     20  3000000000  v.ld v0, [p0+0]
     21  3010000002  v.ld v1, [p0+2]
     22  3220000001  v.fadd v2, v0, v1
     23  3121000004  v.st v2, [p0+4]+
     24  100820ffe8  add w0, w0, #-24
     25  2808000048  xset x0.deep, #72
     26  2818000060  xset x0.tray, #96
     27  2940000000  xout x0
     28  2a00000000  xwait x0
     29  0100000000  stop #0
```

Notes:

- 7: `count` of both channels comes from cell c0. `dstep` and `tstep` are still 0, which is fine with one line.
- 17-24: an endless loop with the exit test at the top; `w0` counts the remaining elements.
- 25-27: `count` and `lines` of x0 keep their values from the first transfer.

Input: a file of 104 words (416 bytes), all zero except word 0 = 30, x[i] = 0.5 i and y[i] = 100 - i, both f32, for i = 0 to 29. Output: words 72 to 101 hold
100 - 0.5 i, everything else is unchanged. Statistics:

```
clocks        205
instructions  39
stall clocks  163
sequencer     5
scalar        8
scalar memory 2
transfer      16
vector        8
words in      60
words out     30
```

The first part of the clock count in detail: `fetch` issues at clock 0, `recv` waits until 40, and `xin x0` issues at 46. This transfer begins at 48. It touches the bursts
0-15, 16-31 and 32-47 and thus takes 30 + 4 + 2*3 = 40 clocks, until 88. `xin x1` issues at 51 but its transfer must wait
for the port: it covers words 40 to 69, 3 bursts, and lasts from 88 to 128. The `xwait x1` issues at 128.

### 17.2 Changing one byte

Deep word 0 holds a byte address. The program adds 5 to that byte, modulo 256, without changing its neighbours.

```
      0  2400400000  fetch [#0]
      1  2500000000  recv w0
      2  1049400002  shr w1, w0, #2
      3  1008c00003  and w0, w0, #3
      4  1009200003  shl w0, w0, #3
      5  1400000001  put c1, w0
      6  243e800000  fetch [c125+0]
      7  2580000000  recv w2
      8  10c8000005  mov w3, #5
      9  10f1200001  shl w3, w3, c1
     10  10e020007f  add w3, w2, c127
     11  10f100007e  xor w3, w3, c126
     12  10080000ff  mov w0, #255
     13  1001200001  shl w0, w0, c1
     14  10f0c0007c  and w3, w3, c124
     15  10a100007f  xor w2, w2, c127
     16  26be800000  post w2, [c125+0]
     17  0100000000  stop #0
```

Notes:

- 2-5: the word address goes to `w1`, the bit position (8 times the low two address bits) to `c1`.
- 10-15: the sum's changed bits are found by xor, limited to the byte by the mask in `w0`, and applied to the old word. `c124..c127`
  are the accumulators themselves.

Input bytes: `0a 00 00 00 01 02 03 04 05 06 fe 08`. Output bytes: `0a 00 00 00 01 02 03 04 05 06 03 08`.
The run takes 99 clocks for 18 instructions. The first lines of `--trace 4`:

```
0 clk=0 pc=0  fetch [#0]
1 clk=1 pc=1  recv w0  w0=0x0000000a (10, 1.40129846e-44)
2 clk=41 pc=2  shr w1, w0, #2  w1=0x00000002 (2, 2.80259693e-45)
3 clk=42 pc=3  and w0, w0, #3  w0=0x00000002 (2, 2.80259693e-45)
```

### 17.3 A small matrix product

C = A B with A of 2 rows and 3 columns at deep word 0, B of 3 rows and 4 columns at word 6 and C of 2 rows and 4 columns at word 18, all f32 and row by row. Each matrix row gets its own tray
row: A in rows 0-1, B in rows 2-4, C in rows 8-9.

```
      0  2808000000  xset x0.deep, #0
      1  2818000000  xset x0.tray, #0
      2  2828000003  xset x0.count, #3
      3  2838000002  xset x0.lines, #2
      4  2848000003  xset x0.dstep, #3
      5  2858000018  xset x0.tstep, #24
      6  2900000000  xin x0
      7  2888000006  xset x1.deep, #6
      8  2898000030  xset x1.tray, #48
      9  28a8000004  xset x1.count, #4
     10  28b8000003  xset x1.lines, #3
     11  28c8000004  xset x1.dstep, #4
     12  28d8000018  xset x1.tstep, #24
     13  2980000000  xin x1
     14  2000010000  pset p0, #0
     15  2008010001  pstep p0, #1
     16  2a00000000  xwait x0
     17  2a80000000  xwait x1
     18  3010000002  v.ld v1, [p0+2]
     19  3030000003  v.ld v3, [p0+3]
     20  3050000004  v.ld v5, [p0+4]
     21  0380200007  loop #2, 7
     22  3000000000  v.ld v0, [p0+0]
     23  3600000000  qclr q0
     24  3501040000  v.fmac q0, v1, v0[0]
     25  3503040010  v.fmac q0, v3, v0[1]
     26  3505040020  v.fmac q0, v5, v0[2]
     27  3720000000  qget v2, q0
     28  3121000008  v.st v2, [p0+8]+
     29  2808000012  xset x0.deep, #18
     30  28180000c0  xset x0.tray, #192
     31  2828000004  xset x0.count, #4
     32  2848000004  xset x0.dstep, #4
     33  2940000000  xout x0
     34  2a00000000  xwait x0
     35  0100000000  stop #0
```

Notes:

- 18-20: the rows of B go to odd registers. A's row is in `v0`, so each multiply-accumulate reads one register of each bank.
- 22: the pointer advances by its step only in instruction 28, where U = 1. Both use p0, which works because the row of C is always 8 rows after the row of A.
- 24-26: each lane of `v0` in turn is given to all lanes.
- 32: `dstep` of x0 must be set anew, since it was 3 for loading A.

Input: 26 words. A = (1 2 3; 4 5 6), B = (-4 -3 -2 -1; 0 1 2 3; 4 5 6 7), C = 0. Output: C = (8 14 20 26; 8 23 38 53), in hex

```
41000000 41600000 41a00000 41d00000
41000000 41b80000 42180000 42540000
```

Statistics:

```
clocks        180
instructions  43
stall clocks  136
sequencer     2
scalar        2
scalar memory 0
transfer      22
vector        17
words in      18
words out     8
```

## 18. Quick reference

Bits [31:0]. `K:16` means an OP16 operand with its K bit at the position shown and the value in [15:0]. Unlisted bits are 0.

| Op | Mnemonic | Fields |
|---|---|---|
| 01 | `stop` | code 7:0 |
| 02 | `skip[.t/.f]` | cond 31:30, n 20:0 |
| 03 | `loop` | K 31, count 30:20 (cell 26:20), len 19:0 |
| 04 | `loopx` | len 19:0 |
| 05 | `leave[.t/.f]` | cond 31:30 |
| 06 | `call` | target 20:0 |
| 07 | `ret` | |
| 08 | `lidx` | wd 31:30, depth 3:0 |
| 09 | `idle` | |
| 10 | `alu` functions | wd 31:30, wa 29:28, K:16 at 27, fn 26:21 |
| 11 | `cmp.f` | wa 29:28, K:16 at 27, fn 26:21 |
| 12 | `u.f` | wd 31:30, wa 29:28, fn 26:21 |
| 13 | `ldhi` | wd 31:30, imm 15:0 |
| 14 | `put` | wa 29:28, cd 6:0 |
| 15 | `putk[.hi]` | cd 31:25, H 24, imm 23:0 |
| 16 | `flag` | wd 31:30 |
| 20 | `pset/pstep/padd` | p 31:29, action 28:27, K:16 at 16 |
| 21 | `pget` | wd 31:30, p 29:27 |
| 22 | `tget` | wd 31:30, cell 29:23, A 22, off 15:0 |
| 23 | `tput` | wa 31:30, cell 29:23, A 22, off 15:0 |
| 24 | `fetch` | cell 29:23, A 22, off 15:0 |
| 25 | `recv` | wd 31:30 |
| 26 | `post` | wa 31:30, cell 29:23, A 22, off 15:0 |
| 28 | `xset` | ch 31, field 30:28, K:16 at 27 |
| 29 | `xin/xout` | ch 31, direction 30 |
| 2a | `xwait` | ch 31 |
| 30 | `v.ld` | vd 31:28, p 27:25, U 24, off 7:0 |
| 31 | `v.st` | va 31:28, p 27:25, U 24, guard 23:20, off 7:0 |
| 32 | `v.f` two operands | vd 31:28, va 27:24, guard 23:20, kind 19:18, fn 17:12, b 8:0 |
| 33 | `v.cmp.f` | md 29:28, va 27:24, guard 23:20, kind 19:18, fn 17:12, b 8:0 |
| 34 | `v.f` one operand | vd 31:28, va 27:24, guard 23:20, fn 17:12 |
| 35 | `v.fmac/fmacn/imac` | qd 29:28, va 27:24, guard 23:20, kind 19:18, fn 17:12, b 8:0 |
| 36 | `qclr/qset` | qd 29:28, va 27:24 (qset), S 12 |
| 37 | `qget` | vd 31:28, qa 25:24 |
| 38 | `slow.f` | va 27:24, fn 17:12, for fdiv kind 19:18 and b 8:0 |
| 39 | `collect` | vd 31:28, guard 23:20 |
| 3a | `v.fill` | vd 31:28, guard 23:20, K:16 at 16 |
| 3b | `v.iota` | vd 31:28, guard 23:20, K:16 at 16 |
| 3c | `v.slip` | vd 31:28, va 27:24, vb 23:20, K:16 at 16 |
| 3d | `v.perm` | vd 31:28, va 27:24, vb 23:20 |
| 3e | `v.lane` | wd 31:30, va 27:24, K:16 at 16 |
| 3f | `v.red.f` | wd 31:30, va 27:24, guard 23:20, fn 17:12 |
| 40 | `draw` | vd 31:28, vi 27:24, guard 23:20, cell 6:0 |
| 41 | `strew` | va 31:28, vi 27:24, guard 23:20, cell 6:0 |
| 42 | `m.f` | md 29:28, ma 27:26, mb 25:24, fn 17:12 |
| 43 | `m.first` | md 29:28, K:16 at 16 |
| 44 | `m.bits` | md 29:28, K:16 at 16 |
| 45 | `m.get/m.count` | wd 31:30, ma 29:28, C 12 |

All other opcodes, including 0x00, are illegal. (An empty reel word is thus always caught.)

One encoded word for each opcode, for checking an encoder:

```
0100000007  stop #7
0240000003  skip.t 3
030090000c  loop c9, 12
0400000005  loopx 5
0580000000  leave.f
0600000064  call 100
0700000000  ret
0880000001  lidx w2, 1
0900000000  idle
104840fffd  sub w1, w0, #-3
1128403f80  cmp.flt w2, #0x3f800000(1)
12d0c00000  u.f2in w3, w1
134000abcd  ldhi w1, #0xabcd
1430000011  put c17, w3
1542fffff7  putk c33, #-9
15453dd000  putk.hi c34, #0x3dd00000
1680000000  flag w2
20a801fffe  pstep p5, #-2
2170000000  pget w1, p6
228280ffff  tget w2, [c5-1]
23404000c8  tput w1, [#200]
243f000004  fetch [c126+4]
25c0000000  recv w3
2644800000  post w1, [c9+0]
28c000000c  xset x1.dstep, c12
29c0000000  xout x1
2a80000000  xwait x1
30970000fe  v.ld v9, [p3-2]+
314ed00005  v.st v4, [p7+5] ?!m1
3263a43118  v.fmul v6, v3, v8[17] ?m2
331208d028  v.cmp.ige m1, v2, c40
34c5003000  v.i2f v12, v5
3531001002  v.fmacn q3, v1, v2
362b001000  qset q2, v11
37d1000000  qget v13, q1
3804000007  slow.fdiv v4, v7
39a0b00000  collect v10 ?m3
3a3001fff9  v.fill v3, #-7
3b80000002  v.iota v8, c2
3c12310005  v.slip v1, v2, v3, #5
3d45600000  v.perm v4, v5, v6
3e49010017  v.lane w1, v9, #23
3f8e002000  v.red.fmax w2, v14
4056800003  draw v5, [c3+v6] ?m0
4178000004  strew v7, [c4+v8]
421b003000  m.andn m1, m2, m3
432000007c  m.first m2, c124
44300100ff  m.bits m3, #255
4560001000  m.count w1, m2
```

## 19. What the T24 does not have

- No instructions for exponential, logarithm, sine, cosine, hyperbolic tangent or power.
- No integer divide or remainder, and no scalar f32 divide or square root (the slow unit works on vectors).
- No byte, halfword or 64-bit data and no f16 or f64 arithmetic.
- No fused multiply-add.
- No indirect access to cells, vector registers or the reel by a run-time number, and no indirect call.
- No indexed (per-lane) access to the tray; `tget` and `tput` take run-time addresses.
- No atomic or combining `strew`.
- No interrupts, threads or timers. The clock cannot be read by a program.
