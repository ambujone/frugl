# Your language model as a chip

Train a character model of 45,440 weights on any text. One command turns it
into the layout of a chip that writes 2,689 characters a second and into a
bitstream for an FPGA board.

```sh
examples/silicon/chip.sh stories.txt stories_val.txt out
```

![The layout](layout.png)

## What you get

- `out/chip.gds`: the layout on SkyWater 130 nm, 2.1 mm a side. The tools
  check its timing at 10 MHz in all nine corners, its design rules (DRC)
  and its wiring against the circuit (LVS).
- `out/chip.png`: a picture of the layout.
- `out/ulx3s.bit`: the same model on a ULX3S board with an ECP5 45F.
  Load it with `openFPGALoader -b ulx3s out/ulx3s.bit` and open the
  serial port at 115200 baud. It writes text and a key you type changes
  where it goes.
- `out/ref`: the model as whole numbers in C. `out/ref write 500` writes
  500 characters.

The model trains with the rounding of the chip: weights of 4 bits and
values of 8 bits. After 6,000 steps on children's stories it
writes:

> Lily and he was so happy them out on her. She curious he shoorn outside
> the bor and the prinked the stopped and the monster who loved the clear
> other tore to the best cars.

The same command on Shakespeare gives:

> PRINCE:
> Not great you repet gracious this heart.

## What the command checks

1. The chip and the C program give the same characters and numbers inside
   on 10,000 characters.
2. A solver proves that each kind of arithmetic block (the sums, the
   rounding, the gate and the memory) computes its definition for every
   input.
3. The layout meets its timing and passes DRC and LVS.

## Tools

One shell has all the free tools:

```sh
nix develop github:librelane/librelane/3.1.1 --command nix shell nixpkgs#nextpnr nixpkgs#trellis nixpkgs#bitwuzla
```

The layout takes a few hours on four cores.
